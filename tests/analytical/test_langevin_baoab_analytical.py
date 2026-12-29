"""Analytical verification tests for the 1D underdamped Langevin BAOAB solver."""

from __future__ import annotations

import numpy as np
import pytest

from phasebench.domains.thermo.langevin_baoab import (
    KineticTemperatureObservable,
    LangevinBAOABSolver,
)


def test_harmonic_kinetic_and_potential_equipartition() -> None:
    """Harmonic oscillator obeys exact kinetic and potential equipartition <K> = <U> = kBT/2."""
    solver = LangevinBAOABSolver()
    obs = KineticTemperatureObservable()
    k_bt = 1.5
    result = solver.run(
        physics_cfg={"potential_type": "harmonic", "mass": 1.0, "kBT": k_bt, "gamma": 1.0, "k_spring": 2.0},
        grid_cfg={"n_trajectories": 2500, "n_therm": 200, "n_steps": 300, "dt": 0.05, "sample_every": 5},
        seed=42,
    )
    audit = solver.audit(result, {"max_kinetic_equipartition_error": 0.04, "max_potential_equipartition_error": 0.04})
    t_kin = obs.compute(result, n_bootstrap=200, bootstrap_seed=7)

    assert audit.passed, f"Audit failed: {audit.warnings}"
    assert audit.residuals["kinetic_equipartition_error"] < 0.03
    assert audit.residuals["potential_equipartition_error"] < 0.03
    assert t_kin.value == pytest.approx(k_bt, rel=0.03)
    assert t_kin.units == "kBT"
    assert t_kin.latex_macro == r"\KineticTemp"
    assert t_kin.stderr is not None and t_kin.stderr >= 0.0


def test_baoab_zero_configurational_timestep_error_harmonic() -> None:
    """BAOAB preserves exact harmonic configurational variance <q^2> = kBT/k even at large dt."""
    solver = LangevinBAOABSolver()
    k_bt = 1.0
    k_spring = 1.0
    result = solver.run(
        physics_cfg={"potential_type": "harmonic", "mass": 1.0, "kBT": k_bt, "gamma": 1.2, "k_spring": k_spring},
        grid_cfg={"n_trajectories": 4000, "n_therm": 150, "n_steps": 200, "dt": 0.25, "sample_every": 4},
        seed=101,
    )
    audit = solver.audit(result, {"max_kinetic_equipartition_error": 0.05, "max_potential_equipartition_error": 0.05})
    q_var = float(np.var(result.data["final_q"]))
    expected_var = k_bt / k_spring

    assert audit.passed, f"Audit failed: {audit.warnings}"
    assert q_var == pytest.approx(expected_var, rel=0.05)


def test_double_well_kinetic_equipartition_and_symmetry() -> None:
    """Anharmonic double-well satisfies kinetic equipartition and symmetric equilibrium mean."""
    solver = LangevinBAOABSolver()
    k_bt = 1.0
    result = solver.run(
        physics_cfg={"potential_type": "double_well", "mass": 1.0, "kBT": k_bt, "gamma": 1.5, "barrier_a": 0.5, "well_x0": 1.0},
        grid_cfg={"n_trajectories": 2500, "n_therm": 250, "n_steps": 300, "dt": 0.04, "sample_every": 5},
        seed=202,
    )
    audit = solver.audit(result, {"max_kinetic_equipartition_error": 0.04})
    assert audit.passed, f"Audit failed: {audit.warnings}"
    assert audit.residuals["kinetic_equipartition_error"] < 0.04
    assert abs(float(np.mean(result.data["final_q"]))) < 0.15


def test_reproducibility_and_config_validation() -> None:
    solver = LangevinBAOABSolver()
    physics = {"potential_type": "harmonic", "mass": 1.0, "kBT": 1.0, "gamma": 1.0, "k_spring": 1.0}
    grid = {"n_trajectories": 128, "n_therm": 20, "n_steps": 40, "dt": 0.05, "sample_every": 4}

    res1 = solver.run(physics, grid, seed=77)
    res2 = solver.run(physics, grid, seed=77)
    assert np.array_equal(res1.data["final_q"], res2.data["final_q"])
    assert np.array_equal(res1.data["final_p"], res2.data["final_p"])
    assert np.array_equal(res1.data["temperature_kin"], res2.data["temperature_kin"])

    with pytest.raises(ValueError, match="mass must be positive"):
        solver.validate_config({"mass": 0.0, "kBT": 1.0, "gamma": 1.0}, grid)
    with pytest.raises(ValueError, match="kBT must be positive"):
        solver.validate_config({"mass": 1.0, "kBT": -1.0, "gamma": 1.0}, grid)
    with pytest.raises(ValueError, match="gamma must be positive"):
        solver.validate_config({"mass": 1.0, "kBT": 1.0, "gamma": 0.0}, grid)
    with pytest.raises(ValueError, match="dt must be positive"):
        solver.validate_config(physics, {**grid, "dt": 0.0})


def test_audit_fails_on_unrealistic_tight_threshold() -> None:
    solver = LangevinBAOABSolver()
    result = solver.run(
        physics_cfg={"potential_type": "harmonic", "mass": 1.0, "kBT": 1.0, "gamma": 1.0, "k_spring": 1.0},
        grid_cfg={"n_trajectories": 200, "n_therm": 50, "n_steps": 60, "dt": 0.05, "sample_every": 5},
        seed=9,
    )
    audit = solver.audit(result, {"max_kinetic_equipartition_error": 1e-9})
    assert audit.passed is False
    assert len(audit.warnings) >= 1
