"""Analytical benchmark tests for 1D Gross-Pitaevskii BEC bright & dark soliton solver."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.quantum.gpe_1d import (
    GPE1DSolver,
    GPEEnergyObservable,
    GPESolitonFidelityObservable,
    exact_bright_soliton_energy,
    exact_dark_soliton_params,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_bright_soliton_exact_propagation_and_energy() -> None:
    """Attractive bright soliton preserves sech shape, exact velocity, norm, and GPE energy."""
    solver = GPE1DSolver()
    physics = {
        "hbar": 1.0,
        "mass": 1.0,
        "g": -2.0,
        "initial_state": "bright_soliton",
        "potential_type": "free",
        "norm": 2.0,
        "x0": -5.0,
        "soliton_velocity": 1.5,
    }
    grid = {
        "nx": 512,
        "x_min": -25.0,
        "x_max": 25.0,
        "dt": 0.004,
        "n_steps": 1500,
        "record_every": 50,
    }
    res = solver.run(physics, grid, seed=1)
    audit = solver.audit(res, {"max_norm_error": 1e-11, "max_energy_drift": 1e-4})
    assert audit.passed, f"Bright soliton audit failed: {audit.warnings}"

    fid = GPESolitonFidelityObservable().compute(res)
    assert fid.value > 0.9995

    e_obs = GPEEnergyObservable().compute(res)
    e_exact = exact_bright_soliton_energy(
        g=physics["g"], norm=physics["norm"], velocity=physics["soliton_velocity"]
    )
    assert e_obs.value == pytest.approx(e_exact, rel=1e-4)

    t_final = float(res.data["t_final"])
    com_final = float(res.data["com_history"][-1])
    assert com_final == pytest.approx(physics["x0"] + physics["soliton_velocity"] * t_final, abs=2e-3)


def test_dark_and_gray_soliton_pair_exact_propagation() -> None:
    """Repulsive black (v=0) and gray (v=0.5*c_s) soliton pairs match analytical profiles."""
    solver = GPE1DSolver()
    grid = {
        "nx": 512,
        "x_min": -24.0,
        "x_max": 24.0,
        "dt": 0.004,
        "n_steps": 800,
        "record_every": 40,
    }

    # Case 1: Stationary black soliton pair (v = 0, core density -> 0)
    res_black = solver.run(
        {
            "g": 1.0,
            "initial_state": "dark_soliton_pair",
            "potential_type": "free",
            "background_density": 1.0,
            "x_sep": 20.0,
            "soliton_velocity": 0.0,
        },
        grid,
        seed=2,
    )
    assert solver.audit(res_black, {}).passed
    fid_black = GPESolitonFidelityObservable().compute(res_black)
    assert fid_black.value > 0.999
    assert float(np.min(np.abs(res_black.data["psi"]) ** 2)) < 5e-3

    # Case 2: Moving gray soliton pair (v = 0.5 * c_s, core density -> 0.25 * n0)
    _, c_s, _ = exact_dark_soliton_params(g=1.5, n0=1.2)
    v_gray = 0.5 * c_s
    res_gray = solver.run(
        {
            "g": 1.5,
            "initial_state": "dark_soliton_pair",
            "potential_type": "free",
            "background_density": 1.2,
            "x_sep": 20.0,
            "soliton_velocity": v_gray,
        },
        grid,
        seed=3,
    )
    assert solver.audit(res_gray, {}).passed
    fid_gray = GPESolitonFidelityObservable().compute(res_gray)
    assert fid_gray.value > 0.995
    min_dens = float(np.min(np.abs(res_gray.data["psi"]) ** 2))
    assert min_dens == pytest.approx(1.2 * 0.25, rel=0.05)


def test_bright_soliton_elastic_collision_conserves_invariants() -> None:
    """Two counter-propagating bright solitons collide elastically and re-emerge intact."""
    solver = GPE1DSolver()
    physics = {
        "g": -2.0,
        "initial_state": "bright_collision",
        "potential_type": "free",
        "norm": 2.0,
        "x_sep": 10.0,
        "soliton_velocity": 2.0,
        "relative_phase": 0.0,
    }
    grid = {
        "nx": 512,
        "x_min": -24.0,
        "x_max": 24.0,
        "dt": 0.002,
        "n_steps": 2500,  # t_final = 5.0 -> solitons pass through x=0 at t=2.5 and reach +/-5.0
        "record_every": 100,
    }
    res = solver.run(physics, grid, seed=4)
    audit = solver.audit(res, {"max_norm_error": 1e-10, "max_energy_drift": 5e-4})
    assert audit.passed, f"Collision audit failed: {audit.warnings}"

    dens0 = np.abs(res.data["psi0"]) ** 2
    dens_f = np.abs(res.data["psi"]) ** 2
    assert float(np.max(dens_f)) == pytest.approx(float(np.max(dens0)), rel=0.05)


def test_kohn_dipole_oscillation_in_harmonic_trap() -> None:
    """Displaced nonlinear BEC in harmonic trap oscillates at exact trap frequency (Kohn theorem)."""
    solver = GPE1DSolver()
    omega = 0.8
    x0 = 2.0
    physics = {
        "hbar": 1.0,
        "mass": 1.0,
        "g": -1.5,
        "initial_state": "bright_soliton",
        "potential_type": "harmonic",
        "omega": omega,
        "norm": 1.5,
        "x0": x0,
        "soliton_velocity": 0.0,
    }
    grid = {
        "nx": 512,
        "x_min": -16.0,
        "x_max": 16.0,
        "dt": 0.005,
        "n_steps": 1200,
        "record_every": 20,
    }
    res = solver.run(physics, grid, seed=5)
    assert solver.audit(res, {"max_norm_error": 1e-10, "max_energy_drift": 5e-4}).passed

    times = np.asarray(res.data["times"], dtype=np.float64)
    com = np.asarray(res.data["com_history"], dtype=np.float64)
    com_exact = x0 * np.cos(omega * times)
    assert float(np.max(np.abs(com - com_exact))) < 5e-3


def test_gpe_1d_config_validation_and_audit_guards() -> None:
    """Invalid parameters raise ValueError and oversized time steps fail energy drift audit."""
    solver = GPE1DSolver()
    with pytest.raises(ValueError, match="attractive"):
        solver.validate_config({"initial_state": "bright_soliton", "g": 1.0}, {})
    with pytest.raises(ValueError, match="repulsive"):
        solver.validate_config({"initial_state": "dark_soliton_pair", "g": -1.0}, {})
    with pytest.raises(ValueError, match="sound speed"):
        solver.validate_config(
            {"initial_state": "dark_soliton_pair", "g": 1.0, "background_density": 1.0, "soliton_velocity": 1.2},
            {},
        )
    with pytest.raises(ValueError, match="power of 2"):
        solver.validate_config({}, {"nx": 300})

    res_coarse = solver.run(
        {"g": -2.0, "initial_state": "bright_soliton", "norm": 2.0, "x0": -2.0, "soliton_velocity": 2.0},
        {"nx": 256, "x_min": -16.0, "x_max": 16.0, "dt": 0.15, "n_steps": 40, "record_every": 5},
        seed=6,
    )
    audit_coarse = solver.audit(res_coarse, {"max_energy_drift": 1e-4})
    assert not audit_coarse.passed
    assert any("energy_drift" in w for w in audit_coarse.warnings)


def test_gpe_1d_reproduction_end_to_end(tmp_path: Path) -> None:
    """Standard reproduction YAML runs cleanly end-to-end via DefaultExperimentRunner."""
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = REPO_ROOT / "reproductions" / "quantum_gpe_soliton" / "experiment.yaml"
    run = runner.run_single(spec, profile="web_preview")
    assert run.audit.passed, f"Runner audit failed: {run.audit.warnings}"
    assert "quantum.gpe_soliton_fidelity" in run.observables
    assert "quantum.gpe_energy" in run.observables
    assert run.observables["quantum.gpe_soliton_fidelity"].value > 0.999
    assert math.isfinite(run.observables["quantum.gpe_energy"].value)
