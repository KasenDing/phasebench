"""Analytical verification tests for Crooks FT & BAR free-energy estimator."""

from __future__ import annotations

import numpy as np
import pytest

from phasebench.core.contracts import SimulationResult
from phasebench.domains.thermo.crooks_bar import (
    CrooksBARSolver,
    CrooksFreeEnergyObservable,
    _bar_delta_f,
    _jarzynski_delta_f,
)


def test_deterministic_replay() -> None:
    solver = CrooksBARSolver()
    physics = {
        "kBT": 1.0,
        "gamma": 1.0,
        "k_init": 1.0,
        "k_final": 4.0,
        "lambda_init": 0.0,
        "lambda_final": 1.0,
    }
    grid = {"n_forward": 500, "n_reverse": 500, "n_steps": 60, "dt": 0.01}

    res1 = solver.run(physics, grid, seed=123)
    res2 = solver.run(physics, grid, seed=123)

    np.testing.assert_array_equal(res1.data["work_forward"], res2.data["work_forward"])
    np.testing.assert_array_equal(res1.data["work_reverse"], res2.data["work_reverse"])
    assert res1.data["exact_delta_f"] == res2.data["exact_delta_f"]


def test_harmonic_stiffness_change_matches_exact_delta_f() -> None:
    solver = CrooksBARSolver()
    obs = CrooksFreeEnergyObservable()
    physics = {
        "kBT": 1.0,
        "gamma": 1.0,
        "k_init": 1.0,
        "k_final": 4.0,
        "lambda_init": 0.0,
        "lambda_final": 0.0,
    }
    grid = {"n_forward": 2500, "n_reverse": 2500, "n_steps": 150, "dt": 0.01}

    result = solver.run(physics, grid, seed=42)
    exact_df = float(0.5 * np.log(4.0))
    assert abs(float(result.data["exact_delta_f"]) - exact_df) < 1e-12

    df_est = obs.compute(result, n_bootstrap=100, bootstrap_seed=7)
    assert df_est.name == "thermo.crooks_free_energy"
    assert df_est.latex_macro == "DeltaFBAR"
    assert df_est.units == "kBT"
    assert df_est.stderr is not None and df_est.stderr > 0.0
    assert abs(float(df_est.value) - exact_df) <= 0.06


def test_bar_improves_over_unidirectional_jarzynski() -> None:
    solver = CrooksBARSolver()
    physics = {
        "kBT": 1.0,
        "gamma": 1.0,
        "k_init": 1.0,
        "k_final": 4.0,
        "lambda_init": 0.0,
        "lambda_final": 2.0,
    }
    grid = {"n_forward": 1500, "n_reverse": 1500, "n_steps": 80, "dt": 0.01}

    bar_errors: list[float] = []
    jarz_errors: list[float] = []
    exact_df = float(0.5 * np.log(4.0))

    for seed in range(5):
        res = solver.run(physics, grid, seed=100 + seed)
        w_f = np.asarray(res.data["work_forward"], dtype=np.float64)
        w_r = np.asarray(res.data["work_reverse"], dtype=np.float64)
        beta = float(res.data["beta"])

        df_bar = _bar_delta_f(w_f, w_r, beta)
        df_jarz = _jarzynski_delta_f(w_f, beta)
        bar_errors.append(abs(df_bar - exact_df))
        jarz_errors.append(abs(df_jarz - exact_df))

    assert float(np.mean(bar_errors)) <= float(np.mean(jarz_errors))
    assert float(np.std(bar_errors)) <= float(np.std(jarz_errors)) + 0.05


def test_audit_pass_and_fail() -> None:
    solver = CrooksBARSolver()
    physics = {
        "kBT": 1.0,
        "gamma": 1.0,
        "k_init": 1.0,
        "k_final": 4.0,
        "lambda_init": 0.0,
        "lambda_final": 0.0,
    }
    grid = {"n_forward": 2000, "n_reverse": 2000, "n_steps": 120, "dt": 0.01}
    result = solver.run(physics, grid, seed=99)

    pass_report = solver.audit(result, {"max_bar_error": 0.12})
    assert pass_report.passed is True
    assert pass_report.residuals["max_bar_error"] <= 0.12

    tight_fail_report = solver.audit(result, {"max_bar_error": 1e-6})
    assert tight_fail_report.passed is False
    assert len(tight_fail_report.warnings) > 0

    bad_work = np.array([1.0, np.nan, 2.0], dtype=np.float64)
    bad_result = SimulationResult(
        domain="thermo",
        solver_name=solver.name,
        data={
            "work_forward": bad_work,
            "work_reverse": np.array([0.0, 0.5], dtype=np.float64),
            "beta": np.float64(1.0),
            "kBT": np.float64(1.0),
            "exact_delta_f": np.float64(np.log(2.0)),
        },
        metadata={},
    )
    nan_report = solver.audit(bad_result, {"max_bar_error": 0.12})
    assert nan_report.passed is False
    assert np.isinf(nan_report.residuals["max_bar_error"])


def test_bar_unequal_sample_sizes() -> None:
    rng = np.random.default_rng(7)
    true_df = 1.2
    sigma = 1.0
    w_f = rng.normal(loc=true_df + 0.5 * sigma**2, scale=sigma, size=4000)
    w_r = rng.normal(loc=-true_df + 0.5 * sigma**2, scale=sigma, size=1000)
    est = _bar_delta_f(w_f, w_r, beta=1.0)
    assert est == pytest.approx(true_df, abs=0.08)
