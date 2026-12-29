"""Analytical verification tests for the 2D Split-Step FFT TDSE solver."""

from __future__ import annotations

import numpy as np
import pytest

from phasebench.domains.quantum.tdse_2d import TDSE2DSolver, Transmission2DObservable


def test_free_gaussian_analytical_width_and_centroid() -> None:
    """Free 2D Gaussian wavepacket matches exact analytical width and centroid."""
    solver = TDSE2DSolver()
    hbar = 1.0
    mass = 1.2
    sigma0 = 1.5
    x0 = -4.0
    y0 = 1.0
    kx0 = 2.0
    ky0 = -0.5

    dt = 0.02
    n_steps = 150
    t_final = dt * n_steps

    physics_cfg = {
        "potential_type": "free",
        "hbar": hbar,
        "mass": mass,
        "sigma0": sigma0,
        "x0": x0,
        "y0": y0,
        "kx0": kx0,
        "ky0": ky0,
        "cap_strength": 0.0,
    }
    grid_cfg = {
        "nx": 128,
        "ny": 128,
        "x_min": -24.0,
        "x_max": 24.0,
        "y_min": -24.0,
        "y_max": 24.0,
        "dt": dt,
        "n_steps": n_steps,
        "record_every": 10,
    }

    result = solver.run(physics_cfg, grid_cfg, seed=0)
    x = result.data["x"]
    y = result.data["y"]
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])
    prob = np.abs(result.data["psi"]) ** 2

    xx, yy = np.meshgrid(x, y, indexing="ij")
    mean_x = float(np.sum(xx * prob) * dx * dy)
    mean_y = float(np.sum(yy * prob) * dx * dy)
    var_x = float(np.sum(((xx - mean_x) ** 2) * prob) * dx * dy)
    sigma_x_num = np.sqrt(var_x)

    expected_x = x0 + (hbar * kx0 / mass) * t_final
    expected_y = y0 + (hbar * ky0 / mass) * t_final
    expected_sigma_x = sigma0 * np.sqrt(1.0 + (hbar * t_final / (2.0 * mass * sigma0**2)) ** 2)

    assert mean_x == pytest.approx(expected_x, abs=1e-3)
    assert mean_y == pytest.approx(expected_y, abs=1e-3)
    assert sigma_x_num == pytest.approx(expected_sigma_x, rel=1e-3)


def test_harmonic_2d_ground_state_stationary_and_energy() -> None:
    """2D isotropic harmonic oscillator ground state stays stationary with E0 = hbar * omega."""
    solver = TDSE2DSolver()
    hbar = 1.0
    mass = 1.0
    omega = 1.5
    sigma0 = np.sqrt(hbar / (2.0 * mass * omega))

    physics_cfg = {
        "potential_type": "harmonic",
        "hbar": hbar,
        "mass": mass,
        "omega": omega,
        "sigma0": sigma0,
        "x0": 0.0,
        "y0": 0.0,
        "kx0": 0.0,
        "ky0": 0.0,
        "cap_strength": 0.0,
    }
    grid_cfg = {
        "nx": 64,
        "ny": 64,
        "x_min": -8.0,
        "x_max": 8.0,
        "y_min": -8.0,
        "y_max": 8.0,
        "dt": 0.01,
        "n_steps": 200,
        "record_every": 10,
    }

    result = solver.run(physics_cfg, grid_cfg, seed=0)
    prob0 = np.abs(result.data["psi0"]) ** 2
    prob_final = np.abs(result.data["psi"]) ** 2
    max_density_diff = float(np.max(np.abs(prob_final - prob0)))
    expected_energy = hbar * omega

    assert max_density_diff < 1e-4
    assert float(result.data["energies"][0]) == pytest.approx(expected_energy, rel=1e-4)
    assert float(np.max(np.abs(result.data["energies"] - expected_energy))) < 1e-3


def test_unitary_norm_conservation_and_audit_pass() -> None:
    """Without CAP, Split-Step FFT conserves norm to < 1e-12 and passes audit."""
    solver = TDSE2DSolver()
    physics_cfg = {
        "potential_type": "double_slit",
        "hbar": 1.0,
        "mass": 1.0,
        "x0": -6.0,
        "y0": 0.0,
        "kx0": 3.0,
        "ky0": 0.0,
        "sigma0": 1.5,
        "barrier_x": 0.0,
        "barrier_width": 1.5,
        "barrier_height": 12.0,
        "slit_sep": 6.0,
        "slit_width": 2.0,
        "cap_strength": 0.0,
    }
    grid_cfg = {
        "nx": 64,
        "ny": 64,
        "x_min": -16.0,
        "x_max": 16.0,
        "y_min": -16.0,
        "y_max": 16.0,
        "dt": 0.01,
        "n_steps": 150,
        "record_every": 10,
    }

    result = solver.run(physics_cfg, grid_cfg, seed=0)
    report = solver.audit(result, {"max_norm_error": 1e-8, "max_energy_drift": 5e-2})

    assert report.residuals["max_norm_error"] < 1e-12
    assert report.passed is True


def test_cap_absorption_and_monotonic_norm_decay() -> None:
    """With CAP enabled, outgoing wavepacket is absorbed monotonically and passes audit."""
    solver = TDSE2DSolver()
    physics_cfg = {
        "potential_type": "free",
        "hbar": 1.0,
        "mass": 1.0,
        "x0": 4.0,
        "y0": 0.0,
        "kx0": 4.0,
        "ky0": 0.0,
        "sigma0": 1.2,
        "cap_width": 4.0,
        "cap_strength": 5.0,
    }
    grid_cfg = {
        "nx": 64,
        "ny": 64,
        "x_min": -16.0,
        "x_max": 16.0,
        "y_min": -16.0,
        "y_max": 16.0,
        "dt": 0.02,
        "n_steps": 250,
        "record_every": 10,
    }

    result = solver.run(physics_cfg, grid_cfg, seed=0)
    report = solver.audit(result, {"max_norm_increase": 1e-10})

    assert report.residuals["final_norm"] < 0.7
    assert report.residuals["max_norm_increase"] <= 1e-10
    assert report.passed is True


def test_double_slit_y_symmetry_and_transmission() -> None:
    """Double-slit scattering preserves y -> -y density symmetry with transmission in (0, 1)."""
    solver = TDSE2DSolver()
    obs = Transmission2DObservable()

    physics_cfg = {
        "potential_type": "double_slit",
        "hbar": 1.0,
        "mass": 1.0,
        "x0": -6.0,
        "y0": 0.0,
        "kx0": 4.0,
        "ky0": 0.0,
        "sigma0": 2.5,
        "barrier_x": 0.0,
        "barrier_width": 1.5,
        "barrier_height": 12.0,
        "slit_sep": 6.0,
        "slit_width": 2.0,
        "cap_width": 4.0,
        "cap_strength": 2.5,
    }
    grid_cfg = {
        "nx": 64,
        "ny": 64,
        "x_min": -16.0,
        "x_max": 16.0,
        "y_min": -16.0,
        "y_max": 16.0,
        "dt": 0.02,
        "n_steps": 160,
        "record_every": 10,
    }

    result = solver.run(physics_cfg, grid_cfg, seed=42)
    prob = np.abs(result.data["psi"]) ** 2
    # Exclude index 0 (unpaired endpoint y = y_min on periodic endpoint=False FFT grid).
    interior_prob = prob[:, 1:]
    sym_diff = float(np.max(np.abs(interior_prob - interior_prob[:, ::-1])))
    assert sym_diff < 1e-12

    transmission = obs.compute(result, x_split=2.0)
    assert transmission.name == "quantum.transmission_2d"
    assert transmission.units == "1"
    assert transmission.latex_macro == "\\TransmissionTwoD"
    assert 0.0 < float(transmission.value) < 1.0
