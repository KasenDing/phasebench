"""Analytical and end-to-end benchmarks for 2D square-lattice site percolation."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.statphys.percolation_2d import (
    CARDY_SQUARE_CROSSING_PROB,
    PERCOLATION_2D_DF,
    SITE_PERCOLATION_2D_PC,
    Percolation2DSolver,
    PercolationMeanClusterSizeObservable,
    PercolationSpanningProbObservable,
    PercolationStrengthObservable,
    exact_isolated_site_density,
    exact_percolation_2d_exponents,
    exact_site_percolation_2d_pc,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_percolation_2d_exact_constants_and_scaling_relations() -> None:
    """Exact 2D percolation critical exponents satisfy Rushbrooke, hyperscaling, and Fisher identities."""
    pc = exact_site_percolation_2d_pc()
    assert pc == pytest.approx(0.5927460508, abs=1e-9)

    exp = exact_percolation_2d_exponents()
    # Hyperscaling: 2*beta + gamma = d * nu (d = 2)
    assert 2.0 * exp["beta"] + exp["gamma"] == pytest.approx(2.0 * exp["nu"], rel=1e-12)
    # Fractal dimension: d_f = d - beta / nu
    assert exp["d_f"] == pytest.approx(2.0 - exp["beta"] / exp["nu"], rel=1e-12)
    # Fisher exponent: tau = 1 + d / d_f
    assert exp["tau"] == pytest.approx(1.0 + 2.0 / exp["d_f"], rel=1e-12)


def test_percolation_2d_exact_empty_and_full_limits() -> None:
    """At p=0 and p=1, percolation strength, spanning probability, and mass conservation are exact."""
    solver = Percolation2DSolver()

    res_zero = solver.run({"p": 0.0}, {"L": 16, "n_samples": 10}, seed=11)
    assert solver.audit(res_zero, {}).passed
    assert PercolationStrengthObservable().compute(res_zero).value == 0.0
    assert PercolationSpanningProbObservable().compute(res_zero).value == 0.0
    assert PercolationMeanClusterSizeObservable().compute(res_zero).value == 0.0

    res_one = solver.run({"p": 1.0}, {"L": 16, "n_samples": 10}, seed=12)
    assert solver.audit(res_one, {}).passed
    assert PercolationStrengthObservable().compute(res_one).value == pytest.approx(1.0, abs=1e-15)
    assert PercolationSpanningProbObservable().compute(res_one).value == pytest.approx(1.0, abs=1e-15)
    assert PercolationMeanClusterSizeObservable().compute(res_one).value == 0.0


def test_percolation_2d_isolated_site_density_matches_exact_polynomial() -> None:
    """Interior isolated-site cluster density matches exact n_1(p) = p * (1 - p)^4."""
    solver = Percolation2DSolver()
    p_val = 0.25
    res = solver.run({"p": p_val}, {"L": 32, "n_samples": 300}, seed=77)
    assert solver.audit(res, {}).passed

    exact_n1 = exact_isolated_site_density(p_val)
    assert exact_n1 == pytest.approx(0.25 * (0.75 ** 4), rel=1e-12)
    mc_n1 = float(np.mean(res.data["isolated_density_samples"]))
    assert mc_n1 == pytest.approx(exact_n1, rel=0.03)


def test_percolation_2d_cardy_crossing_and_fractal_scaling_at_pc() -> None:
    """At p_c, horizontal crossing matches Cardy R_h=0.5 and giant cluster scales as L^(d_f - 2)."""
    solver = Percolation2DSolver()
    p_inf_by_l: dict[int, float] = {}
    for lattice_size in (24, 48):
        res = solver.run(
            {"p": SITE_PERCOLATION_2D_PC},
            {"L": lattice_size, "n_samples": 400},
            seed=100 + lattice_size,
        )
        assert solver.audit(res, {}).passed
        r_h = PercolationSpanningProbObservable().compute(res)
        p_inf = PercolationStrengthObservable().compute(res)
        assert r_h.value == pytest.approx(CARDY_SQUARE_CROSSING_PROB, abs=0.06)
        p_inf_by_l[lattice_size] = float(p_inf.value)

    # P_inf(L) ~ L^(d_f - 2) => log(P_inf(48)/P_inf(24)) / log(2) approx d_f - 2 = -5/48 = -0.1042
    slope = math.log(p_inf_by_l[48] / p_inf_by_l[24]) / math.log(2.0)
    expected_slope = PERCOLATION_2D_DF - 2.0
    assert abs(slope - expected_slope) < 0.08


def test_percolation_2d_phase_transition_and_susceptibility_peak() -> None:
    """Sweeping p across p_c shows sharp crossing transition and susceptibility peak near p_c."""
    solver = Percolation2DSolver()
    p_grid = [0.40, 0.59274605079210, 0.78]
    r_vals = []
    chi_vals = []
    for idx, p_val in enumerate(p_grid):
        res = solver.run({"p": p_val}, {"L": 32, "n_samples": 250}, seed=200 + idx)
        assert solver.audit(res, {}).passed
        r_vals.append(float(PercolationSpanningProbObservable().compute(res).value))
        chi_vals.append(float(PercolationMeanClusterSizeObservable().compute(res).value))

    assert r_vals[0] < 0.05
    assert 0.40 < r_vals[1] < 0.60
    assert r_vals[2] > 0.95
    # Mean finite cluster size peaks at criticality p_c
    assert chi_vals[1] > chi_vals[0] * 3.0
    assert chi_vals[1] > chi_vals[2] * 3.0


def test_percolation_2d_validation_and_reproduction_end_to_end(tmp_path: Path) -> None:
    """Invalid parameters raise ValueError and standard experiment.yaml passes full runner audit."""
    solver = Percolation2DSolver()
    with pytest.raises(ValueError, match="Occupation probability"):
        solver.validate_config({"p": 1.2}, {"L": 16, "n_samples": 10})
    with pytest.raises(ValueError, match="Lattice size"):
        solver.validate_config({"p": 0.5}, {"L": 2, "n_samples": 10})

    spec_path = REPO_ROOT / "reproductions" / "statphys_percolation_2d" / "experiment.yaml"
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    artifact = runner.run_single(spec_path, profile="web_preview")
    assert artifact.audit.passed, f"Audit failed: {artifact.audit.warnings}"
    assert "statphys.percolation_strength" in artifact.observables
    assert "statphys.percolation_spanning_prob" in artifact.observables
    assert "statphys.percolation_mean_cluster_size" in artifact.observables
    assert artifact.observables["statphys.percolation_strength"].latex_macro == r"\PercStrength"
    assert artifact.observables["statphys.percolation_spanning_prob"].latex_macro == r"\PercSpanProb"
    assert artifact.observables["statphys.percolation_mean_cluster_size"].latex_macro == r"\PercMeanCluster"
