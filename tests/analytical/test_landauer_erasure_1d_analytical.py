"""Analytical & stochastic-thermodynamics benchmarks for thermo.landauer_erasure_1d."""

from __future__ import annotations

from pathlib import Path

import pytest

from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.thermo.landauer_erasure_1d import (
    LN2,
    LandauerErasure1DSolver,
    LandauerErasureFidelityObservable,
    LandauerExcessDissipationObservable,
    LandauerMeanWorkObservable,
    exact_landauer_bound,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_exact_generalized_landauer_bound_formula() -> None:
    """Verify W_L(0.5) = 0 (no erasure) and W_L(1.0) = k_B T ln 2 (perfect erasure)."""
    assert exact_landauer_bound(0.5, kbt=1.0) == pytest.approx(0.0, abs=1e-12)
    assert exact_landauer_bound(1.0, kbt=1.0) == pytest.approx(LN2, abs=1e-12)
    assert exact_landauer_bound(1.0, kbt=2.5) == pytest.approx(2.5 * LN2, abs=1e-12)
    assert 0.0 < exact_landauer_bound(0.9, kbt=1.0) < LN2


def test_landauer_finite_time_dissipation_decreases_with_tau() -> None:
    """Faster erasure incurs higher excess work; slower erasure approaches k_B T ln 2 with high fidelity."""
    solver = LandauerErasure1DSolver()

    res_fast = solver.run(
        {"E_barrier": 6.0, "A_tilt": 4.0, "kT": 1.0, "gamma": 1.0, "tau": 1.5},
        {"n_steps": 300, "n_trajectories": 1200},
        seed=101,
    )
    assert solver.audit(res_fast, {}).passed

    res_slow = solver.run(
        {"E_barrier": 6.0, "A_tilt": 4.0, "kT": 1.0, "gamma": 1.0, "tau": 24.0},
        {"n_steps": 800, "n_trajectories": 1200},
        seed=102,
    )
    assert solver.audit(res_slow, {}).passed

    w_fast = LandauerMeanWorkObservable().compute(res_fast).value
    w_slow = LandauerMeanWorkObservable().compute(res_slow).value
    fid_slow = LandauerErasureFidelityObservable().compute(res_slow).value
    ex_fast = LandauerExcessDissipationObservable().compute(res_fast).value
    ex_slow = LandauerExcessDissipationObservable().compute(res_slow).value

    assert fid_slow > 0.96
    assert w_fast > w_slow >= LN2 - 0.08
    assert ex_fast > ex_slow >= -0.05
    assert ex_slow < 0.85
    assert ex_fast - ex_slow > 0.30


def test_landauer_reproduction_yaml_runner_end_to_end(tmp_path: Path) -> None:
    """Reference reproduction experiment.yaml validates and executes cleanly via DefaultExperimentRunner."""
    spec_path = REPO_ROOT / "reproductions" / "thermo_landauer_erasure_1d" / "experiment.yaml"
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    run = runner.run_single(spec_path, profile="web_preview")
    assert run.audit.passed
    assert run.observables["thermo.landauer_erasure_fidelity"].value > 0.95
    assert run.observables["thermo.landauer_mean_work"].value >= LN2 - 0.08
    assert run.observables["thermo.landauer_excess_dissipation"].value >= -0.08
