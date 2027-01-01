"""Analytical & topological-regime benchmarks for quantum.kitaev_chain_1d."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.quantum.kitaev_chain_1d import (
    KitaevChain1DSolver,
    KitaevEdgeWeightObservable,
    KitaevMajoranaSplittingObservable,
    KitaevZ2InvariantObservable,
    exact_kitaev_bulk_gap,
    exact_kitaev_z2_invariant,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_kitaev_sweet_spot_exact_majorana_zero_modes() -> None:
    """At the Kitaev sweet spot (mu = 0, Delta = t), E_0 = 0 and Majorana modes sit 100% on ends."""
    solver = KitaevChain1DSolver()
    res = solver.run(
        {"t": 1.0, "Delta": 1.0, "mu": 0.0, "edge_sites": 1},
        {"L": 24, "n_k": 256},
        seed=0,
    )
    audit = solver.audit(res, {})
    assert audit.passed, f"Sweet-spot audit failed: {audit.warnings}"

    z2 = KitaevZ2InvariantObservable().compute(res)
    e0 = KitaevMajoranaSplittingObservable().compute(res)
    w_edge = KitaevEdgeWeightObservable().compute(res)

    assert z2.value == pytest.approx(1.0, abs=1e-12)
    assert e0.value < 1e-13
    assert w_edge.value == pytest.approx(1.0, abs=1e-12)

    # With H_pair = +Delta (c_j^dag c_{j+1}^dag + h.c.), gamma_{1,B} and gamma_{L,A} are unpaired
    prob_a = res.data["majorana_a_prob"]
    prob_b = res.data["majorana_b_prob"]
    assert float(prob_b[0]) == pytest.approx(0.5, abs=1e-12)
    assert float(prob_a[-1]) == pytest.approx(0.5, abs=1e-12)
    assert float(prob_a[0]) < 1e-12
    assert float(prob_b[-1]) < 1e-12


def test_kitaev_topological_vs_trivial_phase_transition() -> None:
    """Crossing |mu| = 2t switches nu: 1 -> 0, opens E_0 >= Delta_bulk, and delocalizes modes."""
    solver = KitaevChain1DSolver()

    # Topological regime: |mu| = 1.0 < 2t
    res_topo = solver.run(
        {"t": 1.0, "Delta": 0.8, "mu": 1.0, "edge_sites": 3},
        {"L": 40, "n_k": 256},
        seed=0,
    )
    assert solver.audit(res_topo, {}).passed
    assert KitaevZ2InvariantObservable().compute(res_topo).value == pytest.approx(1.0)
    assert KitaevMajoranaSplittingObservable().compute(res_topo).value < 1e-4
    assert KitaevEdgeWeightObservable().compute(res_topo).value > 0.85

    # Trivial regime: |mu| = 3.0 > 2t
    res_triv = solver.run(
        {"t": 1.0, "Delta": 0.8, "mu": 3.0, "edge_sites": 3},
        {"L": 40, "n_k": 256},
        seed=0,
    )
    assert solver.audit(res_triv, {}).passed
    assert KitaevZ2InvariantObservable().compute(res_triv).value == pytest.approx(0.0)
    expected_gap = exact_kitaev_bulk_gap(mu=3.0, t=1.0, delta=0.8)
    assert KitaevMajoranaSplittingObservable().compute(res_triv).value >= expected_gap - 1e-3
    assert KitaevEdgeWeightObservable().compute(res_triv).value < 0.25


def test_kitaev_exponential_finite_size_splitting_decay() -> None:
    """In the topological phase (mu != 0), Majorana hybridization E_0(L) decays exponentially with L."""
    solver = KitaevChain1DSolver()
    lengths = [12, 20, 28]
    splittings: list[float] = []
    for length in lengths:
        res = solver.run(
            {"t": 1.0, "Delta": 0.6, "mu": 1.0, "edge_sites": 2},
            {"L": length, "n_k": 256},
            seed=0,
        )
        assert solver.audit(res, {}).passed
        splittings.append(KitaevMajoranaSplittingObservable().compute(res).value)

    assert splittings[0] > splittings[1] > splittings[2] > 0.0
    # Ratio across equal delta-L = 8 steps should be consistent with exponential decay
    ratio_1 = splittings[1] / splittings[0]
    ratio_2 = splittings[2] / splittings[1]
    assert ratio_1 < 0.25
    assert ratio_2 < 0.25


def test_kitaev_exact_bulk_gap_interior_minimum() -> None:
    """Verify exact bulk gap formula when t > |Delta| (interior k* minimum) and negative Delta."""
    assert exact_kitaev_z2_invariant(mu=0.5, t=1.0, delta=-0.5) == 1
    assert exact_kitaev_z2_invariant(mu=2.5, t=1.0, delta=-0.5) == 0

    k = np.linspace(-np.pi, np.pi, 4096, endpoint=False)
    for mu, delta in [(0.6, 0.4), (1.8, 0.4), (2.6, 0.4), (0.5, 1.3)]:
        gap_formula = exact_kitaev_bulk_gap(mu=mu, t=1.0, delta=delta)
        gap_grid = float(np.min(np.sqrt((mu + 2.0 * np.cos(k)) ** 2 + (2.0 * delta * np.sin(k)) ** 2)))
        assert gap_formula == pytest.approx(gap_grid, abs=1e-5)


def test_kitaev_reproduction_yaml_runner_end_to_end(tmp_path: Path) -> None:
    """Reference reproduction experiment.yaml validates and executes cleanly via DefaultExperimentRunner."""
    spec_path = REPO_ROOT / "reproductions" / "quantum_kitaev_chain_1d" / "experiment.yaml"
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    run = runner.run_single(spec_path, profile="web_preview")
    assert run.audit.passed
    assert run.observables["quantum.kitaev_z2_invariant"].value == pytest.approx(1.0)
    assert run.observables["quantum.kitaev_majorana_splitting"].value < 1e-6
    assert run.observables["quantum.kitaev_edge_weight"].value > 0.95
