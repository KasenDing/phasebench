"""Analytical and end-to-end benchmarks for 2D Gross-Pitaevskii quantized vortex dynamics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.quantum.gpe_2d_vortex import (
    GPE2DAngularMomentumObservable,
    GPE2DVortexChargeObservable,
    GPE2DVortexPrecessionObservable,
    GPE2DVortexSolver,
    thomas_fermi_2d_params,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_thomas_fermi_2d_analytical_baselines() -> None:
    """Exact 2D harmonic Thomas-Fermi chemical potential, radius, healing length, and energy."""
    mu_tf, r_tf, xi_0, e_tf = thomas_fermi_2d_params(g=120.0, norm=1.0, omega=1.0)
    expected_mu = float(np.sqrt(120.0 / np.pi))
    assert mu_tf == pytest.approx(expected_mu, rel=1e-12)
    assert r_tf == pytest.approx(np.sqrt(2.0 * expected_mu), rel=1e-12)
    assert xi_0 == pytest.approx(1.0 / np.sqrt(2.0 * expected_mu), rel=1e-12)
    assert e_tf == pytest.approx((2.0 / 3.0) * expected_mu, rel=1e-12)


def test_single_centered_vortex_exact_quantized_angular_momentum() -> None:
    """A centered q=+1 vortex carries exact <L_z> / (hbar N) = +1 and conserves norm/energy/Q."""
    solver = GPE2DVortexSolver()
    res = solver.run(
        {"g": 120.0, "omega": 1.0, "norm": 1.0, "vortex_config": "single_vortex", "vortex_charge": 1},
        {"n_grid": 64, "box_half": 7.0, "dt": 0.008, "n_steps": 150, "n_imag_steps": 60, "record_every": 15},
        seed=42,
    )
    audit = solver.audit(res, {})
    assert audit.passed, f"Audit failed: {audit.warnings}"
    assert audit.residuals["norm_error"] < 1e-12
    assert audit.residuals["topological_charge_error"] == 0.0

    lz_obs = GPE2DAngularMomentumObservable().compute(res)
    q_obs = GPE2DVortexChargeObservable().compute(res)
    assert lz_obs.value == pytest.approx(1.0, abs=0.03)
    assert q_obs.value == pytest.approx(1.0, abs=1e-9)
    assert lz_obs.latex_macro == r"\GPEAngularMomentum"
    assert q_obs.latex_macro == r"\GPEVortexCharge"


def test_corotating_vortex_pair_precession_and_separation_scaling() -> None:
    """Co-rotating (+1, +1) vortex pair conserves Q=+2 and orbits faster at smaller separation."""
    solver = GPE2DVortexSolver()
    grid = {"n_grid": 64, "box_half": 7.0, "dt": 0.008, "n_steps": 220, "n_imag_steps": 60, "record_every": 10}

    res_close = solver.run(
        {"g": 120.0, "omega": 1.0, "norm": 1.0, "vortex_config": "vortex_pair", "vortex_sep": 1.8},
        grid,
        seed=42,
    )
    res_wide = solver.run(
        {"g": 120.0, "omega": 1.0, "norm": 1.0, "vortex_config": "vortex_pair", "vortex_sep": 3.0},
        grid,
        seed=42,
    )
    assert solver.audit(res_close, {}).passed
    assert solver.audit(res_wide, {}).passed

    q_close = GPE2DVortexChargeObservable().compute(res_close).value
    omega_close = GPE2DVortexPrecessionObservable().compute(res_close).value
    omega_wide = GPE2DVortexPrecessionObservable().compute(res_wide).value

    assert q_close == pytest.approx(2.0, abs=1e-9)
    assert omega_close > 0.15
    assert omega_close > omega_wide


def test_vortex_dipole_zero_net_charge_and_zero_angular_momentum() -> None:
    """Vortex-antivortex dipole (+1, -1) conserves Q_net=0 and <L_z>=0."""
    solver = GPE2DVortexSolver()
    res = solver.run(
        {"g": 120.0, "omega": 1.0, "norm": 1.0, "vortex_config": "vortex_dipole", "vortex_sep": 2.4},
        {"n_grid": 64, "box_half": 7.0, "dt": 0.008, "n_steps": 120, "n_imag_steps": 60, "record_every": 12},
        seed=42,
    )
    audit = solver.audit(res, {})
    assert audit.passed, f"Audit failed: {audit.warnings}"
    assert GPE2DVortexChargeObservable().compute(res).value == pytest.approx(0.0, abs=1e-9)
    assert GPE2DAngularMomentumObservable().compute(res).value == pytest.approx(0.0, abs=0.05)
    assert int(res.data["vortex_count_history"][-1]) == 2


def test_gpe_2d_vortex_validation_rejects_invalid_configs() -> None:
    """Invalid g, omega, vortex_config, vortex_charge, or n_grid raise ValueError."""
    solver = GPE2DVortexSolver()
    with pytest.raises(ValueError, match="g"):
        solver.validate_config({"g": -5.0}, {})
    with pytest.raises(ValueError, match="omega"):
        solver.validate_config({"omega": 0.0}, {})
    with pytest.raises(ValueError, match="vortex_config"):
        solver.validate_config({"vortex_config": "quadrupole"}, {})
    with pytest.raises(ValueError, match="vortex_charge"):
        solver.validate_config({"vortex_config": "single_vortex", "vortex_charge": 2}, {})
    with pytest.raises(ValueError, match="n_grid"):
        solver.validate_config({}, {"n_grid": 16})


def test_gpe_2d_vortex_reproduction_end_to_end(tmp_path: Path) -> None:
    """Standard reproduction experiment.yaml validates and passes end-to-end runner audit."""
    spec_path = REPO_ROOT / "reproductions" / "quantum_gpe_2d_vortex" / "experiment.yaml"
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    artifact = runner.run_single(spec_path, profile="web_preview")
    assert artifact.audit.passed, f"Audit failed: {artifact.audit.warnings}"
    assert artifact.observables["quantum.gpe_2d_vortex_charge"].value == pytest.approx(2.0, abs=1e-9)
    assert artifact.observables["quantum.gpe_2d_angular_momentum"].value > 0.5
    assert artifact.observables["quantum.gpe_2d_vortex_precession"].value > 0.1
