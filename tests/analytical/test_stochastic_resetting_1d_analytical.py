"""Analytical and end-to-end benchmarks for 1D Brownian stochastic resetting."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.thermo.stochastic_resetting_1d import (
    EVANS_MAJUMDAR_Z_STAR,
    ResettingCVObservable,
    ResettingMFPTObservable,
    ResettingNESSVarianceObservable,
    StochasticResetting1DSolver,
    laplace_ness_pdf,
    optimal_resetting_rate,
    solve_exact_stochastic_resetting,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_evans_majumdar_optimum_and_pal_reuveni_cv_identity() -> None:
    """At r* = D (z*)^2 / x0^2, d<T>/dr = 0 and CV(r*) = 1 identically."""
    D = 1.5
    x0 = 1.2
    r_star = optimal_resetting_rate(D=D, x0=x0)
    exact_star = solve_exact_stochastic_resetting(D=D, x0=x0, r=r_star)

    # Transcendental optimality condition z*/2 = 1 - exp(-z*)
    assert abs(0.5 * EVANS_MAJUMDAR_Z_STAR - (1.0 - math.exp(-EVANS_MAJUMDAR_Z_STAR))) < 1e-12
    # Pal-Reuveni universal CV = 1 criterion at r*
    assert abs(exact_star["fpt_cv_exact"] - 1.0) < 1e-10

    # Strict minimum: <T(r)> > <T(r*)> on both sides of r*
    left = solve_exact_stochastic_resetting(D=D, x0=x0, r=0.8 * r_star)
    right = solve_exact_stochastic_resetting(D=D, x0=x0, r=1.25 * r_star)
    assert exact_star["mfpt_exact"] < left["mfpt_exact"]
    assert exact_star["mfpt_exact"] < right["mfpt_exact"]
    # Pal-Reuveni sign: CV > 1 for r < r* (resetting helps), CV < 1 for r > r*
    assert left["fpt_cv_exact"] > 1.0
    assert right["fpt_cv_exact"] < 1.0


def test_laplace_ness_pdf_normalization_and_moments() -> None:
    """Exact Laplace NESS density integrates to 1 with mean x_r and variance 2D/r."""
    D, x_r, r = 1.0, 1.0, 2.5
    x = np.linspace(x_r - 20.0, x_r + 20.0, 20001)
    pdf = laplace_ness_pdf(x, x_r=x_r, D=D, r=r)
    area = float(np.trapezoid(pdf, x)) if hasattr(np, "trapezoid") else float(np.trapz(pdf, x))
    mean = float(np.trapezoid(x * pdf, x)) if hasattr(np, "trapezoid") else float(np.trapz(x * pdf, x))
    var = float(np.trapezoid((x - mean) ** 2 * pdf, x)) if hasattr(np, "trapezoid") else float(np.trapz((x - mean) ** 2 * pdf, x))
    assert abs(area - 1.0) < 1e-6
    assert abs(mean - x_r) < 1e-6
    assert abs(var - 2.0 * D / r) < 1e-5


def test_solver_matches_evans_majumdar_mfpt_and_ness_at_optimum() -> None:
    """Monte Carlo with Brownian-bridge hitting matches exact MFPT, CV=1, and NESS variance."""
    solver = StochasticResetting1DSolver()
    r_star = optimal_resetting_rate(D=1.0, x0=1.0)
    res = solver.run(
        physics_cfg={"D": 1.0, "x0": 1.0, "r": r_star},
        grid_cfg={
            "dt": 0.003,
            "n_fpt_trajectories": 3500,
            "n_ness_trajectories": 6000,
            "ness_steps": 1500,
            "max_fpt_time": 45.0,
        },
        seed=42,
    )
    audit = solver.audit(res, thresholds={})
    assert audit.passed, f"Audit failed: {audit.warnings}, residuals={audit.residuals}"

    mfpt_obs = ResettingMFPTObservable().compute(res)
    cv_obs = ResettingCVObservable().compute(res, n_bootstrap=100, bootstrap_seed=7)
    var_obs = ResettingNESSVarianceObservable().compute(res)

    assert abs(mfpt_obs.value - res.metadata["mfpt_exact"]) / res.metadata["mfpt_exact"] < 0.06
    assert abs(cv_obs.value - 1.0) < 0.08
    assert abs(var_obs.value - res.metadata["ness_var_exact"]) / res.metadata["ness_var_exact"] < 0.10


def test_mfpt_non_monotonic_u_shape_across_resetting_rates() -> None:
    """Empirical MFPT exhibits the Evans-Majumdar minimum near r*."""
    solver = StochasticResetting1DSolver()
    r_star = optimal_resetting_rate(D=1.0, x0=1.0)
    grid = {
        "dt": 0.004,
        "n_fpt_trajectories": 2000,
        "n_ness_trajectories": 1200,
        "ness_steps": 1000,
        "max_fpt_time": 60.0,
    }
    res_low = solver.run({"D": 1.0, "x0": 1.0, "r": 0.35}, grid, seed=11)
    res_opt = solver.run({"D": 1.0, "x0": 1.0, "r": r_star}, grid, seed=12)
    res_high = solver.run({"D": 1.0, "x0": 1.0, "r": 10.0}, grid, seed=13)

    assert res_opt.metadata["mfpt_mc"] < res_low.metadata["mfpt_mc"]
    assert res_opt.metadata["mfpt_mc"] < res_high.metadata["mfpt_mc"]


def test_validation_rejects_nonpositive_parameters() -> None:
    solver = StochasticResetting1DSolver()
    with pytest.raises(ValueError, match="D must be positive"):
        solver.validate_config({"D": 0.0, "x0": 1.0, "r": 1.0}, {})
    with pytest.raises(ValueError, match="x0 must be positive"):
        solver.validate_config({"D": 1.0, "x0": -0.5, "r": 1.0}, {})
    with pytest.raises(ValueError, match="r must be positive"):
        solver.validate_config({"D": 1.0, "x0": 1.0, "r": 0.0}, {})


def test_reproduction_yaml_runs_end_to_end(tmp_path: Path) -> None:
    spec_path = REPO_ROOT / "reproductions" / "thermo_stochastic_resetting_1d" / "experiment.yaml"
    assert spec_path.exists()
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    artifact = runner.run_single(spec_path, profile="web_preview")
    assert artifact.audit.passed, f"Audit failed: {artifact.audit.warnings}"
    assert "thermo.resetting_mfpt" in artifact.observables
    assert "thermo.resetting_cv" in artifact.observables
    assert "thermo.resetting_ness_variance" in artifact.observables
