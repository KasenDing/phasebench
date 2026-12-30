"""Analytical benchmark tests for 1D overdamped flashing Brownian ratchet."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.thermo.flashing_ratchet import (
    FlashingRatchet1DSolver,
    RatchetDriftVelocityObservable,
    RatchetStokesEfficiencyObservable,
    exact_free_diffusion_drift,
    exact_free_diffusion_variance,
    exact_ratchet_barrier,
    ratchet_force,
    ratchet_potential,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_ratchet_potential_force_and_barrier_identities() -> None:
    """Analytical force matches finite-difference derivative and exact barrier matches dense grid."""
    u0 = 2.5
    period = 1.2
    alpha = 1.0
    xs = np.linspace(0.0, period, 10001)
    u_vals = ratchet_potential(xs, u0, period, alpha)
    f_vals = ratchet_force(xs, u0, period, alpha)

    # Central finite difference check away from endpoints
    dx = xs[1] - xs[0]
    f_num = -(u_vals[2:] - u_vals[:-2]) / (2.0 * dx)
    assert np.max(np.abs(f_vals[1:-1] - f_num)) < 1e-4

    # Exact barrier vs dense grid peak-to-trough
    grid_barrier = float(np.max(u_vals) - np.min(u_vals))
    assert exact_ratchet_barrier(u0, alpha) == pytest.approx(grid_barrier, rel=1e-6)
    assert exact_ratchet_barrier(u0, 0.0) == pytest.approx(2.0 * u0, rel=1e-12)


def test_free_diffusion_limit_matches_exact_drift_and_variance() -> None:
    """With potential OFF (duty_cycle=0.0), drift and variance match exact free-diffusion formulas."""
    solver = FlashingRatchet1DSolver()
    physics = {
        "barrier_height": 2.5,
        "period": 1.0,
        "asymmetry": 1.0,
        "kBT": 0.6,
        "gamma": 1.2,
        "flash_period": 0.4,
        "duty_cycle": 0.0,
        "external_force": 0.9,
    }
    grid = {
        "dt": 0.002,
        "warmup_time": 0.0,
        "measure_time": 4.0,
        "n_trajectories": 2500,
        "record_every": 100,
    }
    res = solver.run(physics, grid, seed=101)
    audit = solver.audit(res, {})
    assert audit.passed

    v_obs = RatchetDriftVelocityObservable().compute(res)
    v_exact = exact_free_diffusion_drift(physics["external_force"], physics["gamma"])
    assert abs(v_obs.value - v_exact) < 3.5 * v_obs.stderr

    var_exact = exact_free_diffusion_variance(physics["kBT"], physics["gamma"], float(res.data["measure_time"]))
    var_emp = float(np.var(res.data["displacements"], ddof=1))
    assert var_emp == pytest.approx(var_exact, rel=0.08)
    assert float(res.data["input_power"]) == pytest.approx(0.0, abs=1e-12)


def test_second_law_zero_current_for_static_and_symmetric_limits() -> None:
    """Detailed balance forbids net current at F_ext=0 for static (duty=1) or symmetric (alpha=0) ratchets."""
    solver = FlashingRatchet1DSolver()
    v_obs = RatchetDriftVelocityObservable()
    grid = {
        "dt": 0.0015,
        "warmup_time": 1.5,
        "measure_time": 6.0,
        "n_trajectories": 1000,
        "record_every": 100,
    }

    # Case 1: Static asymmetric potential (duty_cycle=1.0)
    res_static = solver.run(
        {
            "barrier_height": 2.0,
            "period": 1.0,
            "asymmetry": 1.0,
            "kBT": 0.5,
            "gamma": 1.0,
            "flash_period": 0.4,
            "duty_cycle": 1.0,
            "external_force": 0.0,
        },
        grid,
        seed=202,
    )
    v_static = v_obs.compute(res_static)
    assert abs(v_static.value) < max(3.5 * v_static.stderr, 0.03)
    assert float(res_static.data["input_power"]) == pytest.approx(0.0, abs=1e-12)

    # Case 2: Flashing symmetric potential (asymmetry=0.0)
    res_sym = solver.run(
        {
            "barrier_height": 2.0,
            "period": 1.0,
            "asymmetry": 0.0,
            "kBT": 0.5,
            "gamma": 1.0,
            "flash_period": 0.4,
            "duty_cycle": 0.5,
            "external_force": 0.0,
        },
        grid,
        seed=203,
    )
    v_sym = v_obs.compute(res_sym)
    assert abs(v_sym.value) < max(3.5 * v_sym.stderr, 0.03)
    assert float(res_sym.data["input_power"]) > 0.0


def test_flashing_ratchet_parity_reversal_and_stokes_efficiency() -> None:
    """Inverting asymmetry reverses drift velocity; active flashing has P_in > 0 and 0 < eta_Stokes <= 1."""
    solver = FlashingRatchet1DSolver()
    v_obs = RatchetDriftVelocityObservable()
    eta_obs = RatchetStokesEfficiencyObservable()
    grid = {
        "dt": 0.0015,
        "warmup_time": 1.5,
        "measure_time": 8.0,
        "n_trajectories": 1200,
        "record_every": 100,
    }
    base_physics = {
        "barrier_height": 2.5,
        "period": 1.0,
        "kBT": 0.4,
        "gamma": 1.0,
        "flash_period": 0.4,
        "duty_cycle": 0.5,
        "external_force": 0.0,
    }

    res_pos = solver.run({**base_physics, "asymmetry": 1.0}, grid, seed=301)
    res_neg = solver.run({**base_physics, "asymmetry": -1.0}, grid, seed=302)

    v_pos = v_obs.compute(res_pos)
    v_neg = v_obs.compute(res_neg)
    eta_pos = eta_obs.compute(res_pos, n_bootstrap=100, bootstrap_seed=7)

    assert v_pos.value > 0.1
    assert v_neg.value < -0.1
    combined_se = math.sqrt(v_pos.stderr**2 + v_neg.stderr**2)
    assert abs(v_pos.value + v_neg.value) < max(4.0 * combined_se, 0.05)

    assert float(res_pos.data["input_power"]) > 0.5
    assert 0.0 < eta_pos.value <= 1.0
    assert eta_pos.stderr >= 0.0


def test_resonant_current_peak_across_flash_periods() -> None:
    """Directed ratchet velocity peaks at intermediate flash_period and decays at fast/slow extremes."""
    solver = FlashingRatchet1DSolver()
    v_obs = RatchetDriftVelocityObservable()
    grid = {
        "dt": 0.0015,
        "warmup_time": 1.5,
        "measure_time": 6.0,
        "n_trajectories": 800,
        "record_every": 100,
    }
    base_physics = {
        "barrier_height": 2.5,
        "period": 1.0,
        "asymmetry": 1.0,
        "kBT": 0.4,
        "gamma": 1.0,
        "duty_cycle": 0.5,
        "external_force": 0.0,
    }

    v_fast = v_obs.compute(solver.run({**base_physics, "flash_period": 0.015}, grid, seed=401)).value
    v_mid = v_obs.compute(solver.run({**base_physics, "flash_period": 0.4}, grid, seed=402)).value
    v_slow = v_obs.compute(solver.run({**base_physics, "flash_period": 6.0}, grid, seed=403)).value

    assert v_mid > v_fast
    assert v_mid > v_slow
    assert v_mid > 0.1


def test_flashing_ratchet_config_validation_and_audit_guards() -> None:
    """Invalid parameters raise ValueError and oversized time steps fail stability audit."""
    solver = FlashingRatchet1DSolver()
    with pytest.raises(ValueError, match="barrier_height"):
        solver.validate_config({"barrier_height": -0.5}, {})
    with pytest.raises(ValueError, match="duty_cycle"):
        solver.validate_config({"duty_cycle": 1.5}, {})
    with pytest.raises(ValueError, match="flash_period"):
        solver.validate_config({"flash_period": 0.0}, {})

    res_coarse = solver.run(
        {"barrier_height": 2.5, "period": 1.0, "asymmetry": 1.0, "kBT": 0.5, "gamma": 1.0},
        {"dt": 0.01, "warmup_time": 0.1, "measure_time": 0.5, "n_trajectories": 50, "record_every": 10},
        seed=501,
    )
    audit_coarse = solver.audit(res_coarse, {"max_stability_number": 0.6})
    assert not audit_coarse.passed
    assert any("stability_number" in w for w in audit_coarse.warnings)


def test_flashing_ratchet_reproduction_end_to_end(tmp_path: Path) -> None:
    """Standard reproduction YAML runs cleanly end-to-end via DefaultExperimentRunner."""
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = REPO_ROOT / "reproductions" / "thermo_flashing_ratchet" / "experiment.yaml"
    run = runner.run_single(spec, profile="web_preview")
    assert run.audit.passed, f"Runner audit failed: {run.audit.warnings}"
    assert "thermo.ratchet_drift_velocity" in run.observables
    assert "thermo.ratchet_stokes_efficiency" in run.observables
    assert run.observables["thermo.ratchet_drift_velocity"].value > 0.0
    assert 0.0 < run.observables["thermo.ratchet_stokes_efficiency"].value <= 1.0
