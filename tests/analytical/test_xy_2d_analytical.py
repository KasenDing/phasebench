"""Analytical and contract tests for the 2D XY Monte Carlo solver."""

from __future__ import annotations

import numpy as np
import pytest

from phasebench.core.contracts import SimulationResult
from phasebench.domains.statphys.xy_2d import HelicityModulusObservable, XY2DSolver


def test_deterministic_replay_with_fixed_seed() -> None:
    solver = XY2DSolver()
    physics = {"J": 1.0, "kB": 1.0, "temperature": 0.9}
    grid = {
        "L": 8,
        "n_therm": 20,
        "n_sweeps": 40,
        "sample_every": 2,
        "delta_theta": 0.8,
        "init_mode": "random",
    }

    res1 = solver.run(physics, grid, seed=12345)
    res2 = solver.run(physics, grid, seed=12345)

    assert res1.domain == "statphys"
    assert res1.solver_name == "statphys.xy_2d_mc"
    assert np.array_equal(res1.data["final_angles"], res2.data["final_angles"])
    assert np.array_equal(res1.data["energies"], res2.data["energies"])
    assert np.array_equal(res1.data["cos_x"], res2.data["cos_x"])
    assert np.array_equal(res1.data["sin_x"], res2.data["sin_x"])

    obs = HelicityModulusObservable()
    val1 = obs.compute(res1, n_bootstrap=100, bootstrap_seed=7)
    val2 = obs.compute(res2, n_bootstrap=100, bootstrap_seed=7)
    assert val1.name == "statphys.helicity_modulus"
    assert val1.latex_macro == "Upsilon"
    assert val1.value == val2.value
    assert val1.stderr == val2.stderr


def test_high_temperature_disordered_limit() -> None:
    """At T = 2.5 J >> T_BKT, the helicity modulus must be close to 0."""
    solver = XY2DSolver()
    obs = HelicityModulusObservable()

    physics = {"J": 1.0, "kB": 1.0, "temperature": 2.5}
    grid = {
        "L": 12,
        "n_therm": 200,
        "n_sweeps": 600,
        "sample_every": 2,
        "delta_theta": 1.5,
        "init_mode": "random",
    }
    result = solver.run(physics, grid, seed=42)
    audit = solver.audit(result, {"max_thermalization_drift": 0.25})
    assert audit.passed

    upsilon = obs.compute(result, n_bootstrap=200, bootstrap_seed=7)
    assert abs(upsilon.value) < 0.08, f"Expected Upsilon ~ 0 at T=2.5J, got {upsilon.value:.4f}"


def test_low_temperature_spin_wave_stiffness() -> None:
    """At T = 0.25 J << T_BKT, Upsilon matches spin-wave stiffness J*(1 - T/(4J))."""
    solver = XY2DSolver()
    obs = HelicityModulusObservable()

    coupling_j = 1.0
    temperature = 0.25
    expected = coupling_j * (1.0 - temperature / (4.0 * coupling_j))

    physics = {"J": coupling_j, "kB": 1.0, "temperature": temperature}
    grid = {
        "L": 12,
        "n_therm": 200,
        "n_sweeps": 600,
        "sample_every": 2,
        "delta_theta": 0.5,
        "init_mode": "aligned",
    }
    result = solver.run(physics, grid, seed=99)
    audit = solver.audit(result, {"max_thermalization_drift": 0.1})
    assert audit.passed

    upsilon = obs.compute(result, n_bootstrap=200, bootstrap_seed=7)
    assert upsilon.latex_macro == "Upsilon"
    assert abs(upsilon.value - expected) < 0.08, (
        f"Expected Upsilon ~ {expected:.4f} at T=0.25J, got {upsilon.value:.4f}"
    )


def test_audit_pass_and_fail_behavior() -> None:
    solver = XY2DSolver()

    stable = SimulationResult(
        domain="statphys",
        solver_name="statphys.xy_2d_mc",
        data={
            "final_angles": np.zeros((4, 4), dtype=np.float64),
            "energies": np.full(20, -1.5, dtype=np.float64),
            "cos_x": np.full(20, 0.8, dtype=np.float64),
            "sin_x": np.zeros(20, dtype=np.float64),
            "J": np.float64(1.0),
            "temperature": np.float64(0.5),
            "kB": np.float64(1.0),
        },
        metadata={"L": 4},
    )
    ok_report = solver.audit(stable, {"max_thermalization_drift": 0.05})
    assert ok_report.passed
    assert ok_report.residuals["nonfinite_count"] == 0.0
    assert ok_report.residuals["thermalization_drift"] == pytest.approx(0.0)

    drifting = SimulationResult(
        domain="statphys",
        solver_name="statphys.xy_2d_mc",
        data={
            "final_angles": np.zeros((4, 4), dtype=np.float64),
            "energies": np.concatenate([np.full(10, -0.5), np.full(10, -1.5)]),
            "cos_x": np.full(20, 0.5, dtype=np.float64),
            "sin_x": np.zeros(20, dtype=np.float64),
            "J": np.float64(1.0),
            "temperature": np.float64(0.5),
            "kB": np.float64(1.0),
        },
        metadata={"L": 4},
    )
    drift_report = solver.audit(drifting, {"max_thermalization_drift": 0.05})
    assert not drift_report.passed
    assert drift_report.residuals["thermalization_drift"] > 0.05
    assert len(drift_report.warnings) > 0

    nonfinite = SimulationResult(
        domain="statphys",
        solver_name="statphys.xy_2d_mc",
        data={
            "final_angles": np.zeros((4, 4), dtype=np.float64),
            "energies": np.array([-1.0, float("nan"), -1.0, -1.0], dtype=np.float64),
            "cos_x": np.full(4, 0.5, dtype=np.float64),
            "sin_x": np.zeros(4, dtype=np.float64),
            "J": np.float64(1.0),
            "temperature": np.float64(0.5),
            "kB": np.float64(1.0),
        },
        metadata={"L": 4},
    )
    nan_report = solver.audit(nonfinite, {"max_thermalization_drift": 0.5})
    assert not nan_report.passed
    assert nan_report.residuals["nonfinite_count"] == 1.0
    assert nan_report.residuals["thermalization_drift"] == float("inf")
