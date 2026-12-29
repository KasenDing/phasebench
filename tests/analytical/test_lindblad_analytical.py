"""Analytical and contract verification tests for LindbladRK4Solver."""

from __future__ import annotations

import numpy as np
import pytest

from phasebench.core.contracts import SimulationResult
from phasebench.domains.quantum.lindblad_rk4 import (
    FinalExcitedPopObservable,
    FinalPurityObservable,
    LindbladRK4Solver,
)


def test_amplitude_damping_t1_decay() -> None:
    """Verify exact T1 population decay rho_11(t) = exp(-gamma_1 * t) to < 1e-6."""
    solver = LindbladRK4Solver()
    gamma_1 = 0.5
    physics_cfg = {
        "omega": 1.2,
        "drive": 0.0,
        "gamma_1": gamma_1,
        "gamma_phi": 0.0,
        "initial_state": "excited",
    }
    grid_cfg = {
        "dt": 0.01,
        "n_steps": 600,
        "record_every": 10,
    }

    result = solver.run(physics_cfg, grid_cfg, seed=0)
    times = result.data["times"]
    pop_excited = result.data["pop_excited"]
    exact_pop = np.exp(-gamma_1 * times)

    max_err = float(np.max(np.abs(pop_excited - exact_pop)))
    assert max_err < 1e-6, f"T1 decay max error {max_err:.3e} >= 1e-6"

    report = solver.audit(result, {})
    assert report.passed, f"Audit failed: {report.warnings}"

    obs_pop = FinalExcitedPopObservable().compute(result)
    assert obs_pop.name == "quantum.excited_population"
    assert obs_pop.latex_macro == "PExc"
    assert obs_pop.units == "1"
    assert abs(obs_pop.value - exact_pop[-1]) < 1e-6

    obs_pur = FinalPurityObservable().compute(result)
    assert obs_pur.name == "quantum.purity"
    assert obs_pur.latex_macro == "Purity"
    assert obs_pur.units == "1"
    expected_purity = exact_pop[-1] ** 2 + (1.0 - exact_pop[-1]) ** 2
    assert abs(obs_pur.value - expected_purity) < 1e-6


def test_pure_dephasing_t2_coherence_decay() -> None:
    """Verify exact T2 coherence decay |rho_01(t)| = 0.5 * exp(-(gamma_1/2 + gamma_phi) * t) to < 1e-6."""
    solver = LindbladRK4Solver()
    gamma_1 = 0.4
    gamma_phi = 0.6
    physics_cfg = {
        "omega": 2.0,
        "drive": 0.0,
        "gamma_1": gamma_1,
        "gamma_phi": gamma_phi,
        "initial_state": "superposition",
    }
    grid_cfg = {
        "dt": 0.005,
        "n_steps": 1000,
        "record_every": 10,
    }

    result = solver.run(physics_cfg, grid_cfg, seed=7)
    times = result.data["times"]
    coherence_abs = result.data["coherence_abs"]
    exact_coherence = 0.5 * np.exp(-(0.5 * gamma_1 + gamma_phi) * times)

    max_err = float(np.max(np.abs(coherence_abs - exact_coherence)))
    assert max_err < 1e-6, f"T2 coherence decay max error {max_err:.3e} >= 1e-6"

    report = solver.audit(result, {})
    assert report.passed, f"Audit failed: {report.warnings}"


def test_invariants_and_audit_pass_fail() -> None:
    """Verify trace, Hermiticity, positivity invariants and audit() pass/fail paths."""
    solver = LindbladRK4Solver()
    physics_cfg = {
        "omega": 1.5,
        "drive": 1.0,
        "gamma_1": 0.2,
        "gamma_phi": 0.3,
        "initial_state": "ground",
    }
    grid_cfg = {
        "dt": 0.01,
        "n_steps": 400,
        "record_every": 5,
    }

    step_calls: list[int] = []
    result = solver.run(
        physics_cfg,
        grid_cfg,
        seed=42,
        on_step=lambda step, metrics: step_calls.append(step),
    )
    assert len(step_calls) == len(result.data["times"]) - 1

    assert np.max(result.data["trace_errors"]) < 1e-12
    assert np.max(result.data["hermiticity_errors"]) < 1e-12
    assert np.min(result.data["min_eigenvalues"]) >= -1e-12

    report_pass = solver.audit(result, {})
    assert report_pass.passed
    assert set(report_pass.thresholds.keys()) == {
        "max_trace_error",
        "max_hermiticity_error",
        "max_negativity",
    }

    bad_trace = SimulationResult(
        domain=result.domain,
        solver_name=result.solver_name,
        data={**result.data, "trace_errors": np.array([1e-5])},
        metadata=result.metadata,
    )
    report_trace = solver.audit(bad_trace, {})
    assert not report_trace.passed
    assert any("max_trace_error" in w for w in report_trace.warnings)

    bad_herm = SimulationResult(
        domain=result.domain,
        solver_name=result.solver_name,
        data={**result.data, "hermiticity_errors": np.array([1e-4])},
        metadata=result.metadata,
    )
    report_herm = solver.audit(bad_herm, {})
    assert not report_herm.passed
    assert any("max_hermiticity_error" in w for w in report_herm.warnings)

    bad_pos = SimulationResult(
        domain=result.domain,
        solver_name=result.solver_name,
        data={**result.data, "min_eigenvalues": np.array([-1e-4])},
        metadata=result.metadata,
    )
    report_pos = solver.audit(bad_pos, {})
    assert not report_pos.passed
    assert any("max_negativity" in w for w in report_pos.warnings)

    empty = SimulationResult(
        domain=result.domain,
        solver_name=result.solver_name,
        data={
            **result.data,
            "trace_errors": np.array([]),
            "hermiticity_errors": np.array([]),
            "min_eigenvalues": np.array([]),
        },
        metadata=result.metadata,
    )
    assert not solver.audit(empty, {}).passed


def test_validate_config_rejects_invalid_inputs() -> None:
    """Verify validate_config raises ValueError on invalid physics or grid parameters."""
    solver = LindbladRK4Solver()
    with pytest.raises(ValueError, match="gamma_1"):
        solver.validate_config({"gamma_1": -0.1}, {})
    with pytest.raises(ValueError, match="gamma_phi"):
        solver.validate_config({"gamma_phi": -0.1}, {})
    with pytest.raises(ValueError, match="initial_state"):
        solver.validate_config({"initial_state": "invalid"}, {})
    with pytest.raises(ValueError, match="dt"):
        solver.validate_config({}, {"dt": 0.0})
    with pytest.raises(ValueError, match="n_steps"):
        solver.validate_config({}, {"n_steps": 0})
