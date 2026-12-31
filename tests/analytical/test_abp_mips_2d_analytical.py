"""Analytical and end-to-end benchmarks for 2D Active Brownian Particles (MIPS)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.thermo.abp_mips_2d import (
    ABPMIPS2DSolver,
    GiantNumberFluctExpObservable,
    MIPSDensityBimodalityObservable,
    SwimPressureObservable,
    abp_dilute_msd,
    abp_effective_diffusivity,
    abp_ideal_swim_pressure,
    abp_orientation_autocorr_exact,
    abp_peclet_number,
    wca_pair_forces,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_dilute_abp_msd_ballistic_and_diffusive_asymptotics() -> None:
    """Exact Howse-ten Hagen ABP MSD matches short-time ballistic and long-time diffusive limits."""
    v0, Dt, Dr = 3.0, 0.2, 0.5
    # Short-time limit: 4 Dt t + v0^2 t^2
    t_small = 1.0e-5
    msd_small = float(abp_dilute_msd(t_small, v0=v0, Dt=Dt, Dr=Dr))
    expected_small = 4.0 * Dt * t_small + (v0 * t_small) ** 2
    assert abs(msd_small - expected_small) / expected_small < 1e-5

    # Long-time limit: MSD(t) / (4 t) -> D_eff = Dt + v0^2 / (2 Dr)
    t_large = 1.0e5
    d_eff_exact = abp_effective_diffusivity(v0=v0, Dt=Dt, Dr=Dr)
    d_eff_asymp = float(abp_dilute_msd(t_large, v0=v0, Dt=Dt, Dr=Dr)) / (4.0 * t_large)
    assert abs(d_eff_asymp - d_eff_exact) / d_eff_exact < 1e-4

    # Passive limit (v0 = 0): exact 4 Dt t
    t_grid = np.array([0.1, 1.0, 10.0])
    assert np.allclose(abp_dilute_msd(t_grid, v0=0.0, Dt=Dt, Dr=Dr), 4.0 * Dt * t_grid, rtol=1e-12)


def test_ideal_abp_gas_matches_exact_msd_swim_pressure_and_orient_autocorr() -> None:
    """Non-interacting ABP gas (eps=0) reproduces exact Howse MSD, P_swim^(0), and C_e(tau)."""
    solver = ABPMIPS2DSolver()
    res = solver.run(
        physics_cfg={
            "phi": 0.20,
            "v0": 4.0,
            "Dt": 0.1,
            "Dr": 1.0,
            "eps": 0.0,
            "sigma": 1.0,
            "mobility": 1.0,
        },
        grid_cfg={
            "N": 400,
            "dt": 2.0e-3,
            "n_steps": 1000,
            "warmup_frac": 0.2,
            "sample_every": 20,
            "field_grid": 12,
        },
        seed=42,
    )
    audit = solver.audit(res, thresholds={})
    assert audit.passed, f"Ideal ABP audit failed: {audit.warnings}, residuals={audit.residuals}"

    # Ideal swim pressure must match Takatori-Yan-Brady formula to machine precision when eps = 0
    rho = res.metadata["rho"]
    p_ideal = abp_ideal_swim_pressure(rho=rho, v0=4.0, Dr=1.0, mobility=1.0)
    swim_obs = SwimPressureObservable().compute(res)
    assert abs(swim_obs.value - p_ideal) / p_ideal < 1e-12
    assert res.metadata["p_vir_mean"] == 0.0

    # Empirical MSD at final time matches exact Howse-ten Hagen analytical MSD within ~12%
    msd_num = float(res.data["msd_values"][-1])
    msd_exact = float(res.data["msd_dilute_exact"][-1])
    assert abs(msd_num - msd_exact) / msd_exact < 0.12

    # Orientational autocorrelation C_e(tau) matches exp(-Dr tau)
    assert res.metadata["orient_autocorr_mae"] < 0.08


def test_wca_pair_forces_newton_third_law_and_repulsive_virial() -> None:
    """WCA pairwise forces satisfy exact Newton's 3rd law and strictly positive virial."""
    rng = np.random.default_rng(7)
    L = 8.0
    pos = rng.uniform(0.0, L, size=(40, 2))
    forces, virial, newton_res, _ = wca_pair_forces(pos, L=L, eps=1.5, sigma=1.0)
    assert forces.shape == (40, 2)
    assert newton_res < 1e-12
    assert virial >= 0.0

    # Two particles separated by r < 2^(1/6) sigma repel along separation vector
    pair = np.array([[1.0, 1.0], [1.95, 1.0]], dtype=np.float64)
    f_pair, vir_pair, res_pair, clamp_pair = wca_pair_forces(pair, L=10.0, eps=1.0, sigma=1.0)
    assert res_pair < 1e-14
    assert clamp_pair == 0.0
    assert f_pair[0, 0] < 0.0 and f_pair[1, 0] > 0.0
    assert abs(f_pair[0, 0] + f_pair[1, 0]) < 1e-14
    assert vir_pair > 0.0


def test_zero_activity_passive_fluid_limit() -> None:
    """At v0 = 0 (Pe = 0), swim pressure vanishes identically and fluid stays homogeneous."""
    solver = ABPMIPS2DSolver()
    res = solver.run(
        physics_cfg={"phi": 0.45, "v0": 0.0, "Dt": 0.1, "Dr": 1.0, "eps": 1.0, "sigma": 1.0},
        grid_cfg={"N": 100, "dt": 5.0e-4, "n_steps": 1500, "warmup_frac": 0.5, "sample_every": 25},
        seed=11,
    )
    audit = solver.audit(res, thresholds={})
    assert audit.passed, f"Passive audit failed: {audit.warnings}"
    assert abp_peclet_number(0.0, 1.0) == 0.0
    assert res.metadata["p_swim_mean"] == 0.0
    assert res.metadata["p_vir_mean"] >= 0.0
    assert res.metadata["largest_cluster_frac"] < 0.35


def test_high_peclet_mips_triggers_clustering_and_swim_pressure_suppression() -> None:
    """High-Pe WCA ABP exhibits strong clustering, enhanced density contrast, and swim-pressure drop."""
    solver = ABPMIPS2DSolver()
    grid = {
        "N": 120,
        "dt": 5.0e-4,
        "n_steps": 5000,
        "warmup_frac": 0.55,
        "sample_every": 25,
        "field_grid": 20,
    }
    res_passive = solver.run(
        {"phi": 0.45, "v0": 0.0, "Dt": 0.05, "Dr": 0.20, "eps": 1.0, "sigma": 1.0},
        grid,
        seed=21,
    )
    res_mips = solver.run(
        {"phi": 0.45, "v0": 20.0, "Dt": 0.05, "Dr": 0.20, "eps": 1.0, "sigma": 1.0},
        grid,
        seed=21,
    )
    audit_mips = solver.audit(res_mips, thresholds={})
    assert audit_mips.passed, f"MIPS audit failed: {audit_mips.warnings}"

    bimod_passive = MIPSDensityBimodalityObservable().compute(res_passive).value
    bimod_mips = MIPSDensityBimodalityObservable().compute(res_mips).value
    swim_mips = SwimPressureObservable().compute(res_mips).value
    gnf_mips = GiantNumberFluctExpObservable().compute(res_mips).value

    # Active MIPS shows clear clustering & higher local density contrast than passive fluid
    assert res_mips.metadata["largest_cluster_frac"] > res_passive.metadata["largest_cluster_frac"] + 0.25
    assert bimod_mips > bimod_passive
    # Collisions with cluster walls strongly suppress swim pressure below ideal value P_swim^(0)
    assert swim_mips < 0.75 * res_mips.metadata["p_swim_ideal"]
    # Giant number fluctuation exponent is finite and positive
    assert 0.3 < gnf_mips < 1.2


def test_validation_rejects_invalid_parameters() -> None:
    solver = ABPMIPS2DSolver()
    with pytest.raises(ValueError, match="Packing fraction phi"):
        solver.validate_config({"phi": 0.0}, {})
    with pytest.raises(ValueError, match="Self-propulsion speed v0"):
        solver.validate_config({"v0": -1.0}, {})
    with pytest.raises(ValueError, match="Rotational diffusivity Dr"):
        solver.validate_config({"Dr": 0.0}, {})
    with pytest.raises(ValueError, match="Number of particles N"):
        solver.validate_config({}, {"N": 8})


def test_reproduction_yaml_runs_end_to_end(tmp_path: Path) -> None:
    spec_path = REPO_ROOT / "reproductions" / "thermo_abp_mips_2d" / "experiment.yaml"
    assert spec_path.exists()
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    artifact = runner.run_single(spec_path, profile="web_preview")
    assert artifact.audit.passed, f"Audit failed: {artifact.audit.warnings}"
    assert "thermo.mips_density_bimodality" in artifact.observables
    assert "thermo.swim_pressure" in artifact.observables
    assert "thermo.giant_number_fluct_exp" in artifact.observables
    assert math.isfinite(artifact.observables["thermo.swim_pressure"].value)
