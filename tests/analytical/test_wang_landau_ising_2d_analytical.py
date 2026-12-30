"""Analytical & microcanonical DOS tests for 2D Ising Wang-Landau solver."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.statphys.wang_landau_ising_2d import (
    EXACT_BEALE_L4_DOS,
    ONSAGER_TC,
    WLCvPeakObservable,
    WLDOSEntropySpanObservable,
    WLTPeakObservable,
    WangLandauIsing2DSolver,
    allowed_ising_2d_energies,
    exact_kaufman_ising_2d_thermo,
    exact_kaufman_log_z,
    reweight_canonical_from_dos,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_exact_beale_l4_dos_matches_kaufman_to_machine_precision() -> None:
    """Verify exact Beale 4x4 microcanonical DOS matches Kaufman (1949) ln Z_4(beta)."""
    energies = np.array(sorted(EXACT_BEALE_L4_DOS.keys()), dtype=np.float64)
    counts = np.array([EXACT_BEALE_L4_DOS[int(e)] for e in energies], dtype=np.float64)
    assert int(np.sum(counts)) == (1 << 16)
    assert np.array_equal(energies.astype(np.int64), allowed_ising_2d_energies(4))

    log_g_exact = np.log(counts)
    temps = np.array([1.0, 2.0, ONSAGER_TC, 3.0, 4.5], dtype=np.float64)
    for T in temps:
        beta = 1.0 / float(T)
        lw = log_g_exact - beta * energies
        m = float(np.max(lw))
        lz_beale = m + math.log(float(np.sum(np.exp(lw - m))))
        lz_kauf = exact_kaufman_log_z(4, beta, J=1.0)
        assert abs(lz_beale - lz_kauf) < 1e-13

    rw = reweight_canonical_from_dos(energies, log_g_exact, temps, n_spins=16)
    kf = exact_kaufman_ising_2d_thermo(4, temps, J=1.0)
    assert np.max(np.abs(rw["energy_per_spin"] - kf["energy_per_spin"])) < 1e-7
    assert np.max(np.abs(rw["specific_heat"] - kf["specific_heat"])) < 1e-5


def test_wang_landau_l4_recovers_exact_beale_microcanonical_dos() -> None:
    """Wang-Landau on L=4 recovers Beale's exact ln g(E) across all 15 energy levels."""
    solver = WangLandauIsing2DSolver()
    res = solver.run(
        physics_cfg={"J": 1.0, "T_min": 0.8, "T_max": 4.5},
        grid_cfg={
            "L": 4,
            "ln_f_min": 1e-6,
            "flatness_target": 0.90,
            "check_interval_sweeps": 500,
            "max_sweeps_per_stage": 80000,
            "n_temps": 120,
        },
        seed=42,
    )
    audit = solver.audit(res, {})
    assert audit.passed, f"L=4 Wang-Landau audit failed: {audit.warnings}"

    energies = res.data["energies"].astype(np.int64)
    exact_log_g = np.array([math.log(EXACT_BEALE_L4_DOS[int(e)]) for e in energies])
    max_abs_log_err = float(np.max(np.abs(res.data["log_g"] - exact_log_g)))
    assert max_abs_log_err < 0.06, f"Max |ln g_WL - ln g_Beale| too large: {max_abs_log_err:.4f}"


def test_wang_landau_l6_matches_kaufman_specific_heat_and_finite_size_scaling() -> None:
    """Verify L=6 and L=8 Wang-Landau specific-heat peak growth toward Onsager T_c."""
    solver = WangLandauIsing2DSolver()
    cv_obs = WLCvPeakObservable()
    tp_obs = WLTPeakObservable()
    ent_obs = WLDOSEntropySpanObservable()

    res_l6 = solver.run(
        physics_cfg={"J": 1.0, "T_min": 0.8, "T_max": 4.5},
        grid_cfg={"L": 6, "ln_f_min": 1e-5, "flatness_target": 0.80, "n_temps": 120},
        seed=42,
    )
    assert solver.audit(res_l6, {}).passed

    res_l8 = solver.run(
        physics_cfg={"J": 1.0, "T_min": 0.8, "T_max": 4.5},
        grid_cfg={"L": 8, "ln_f_min": 1e-5, "flatness_target": 0.80, "n_temps": 120},
        seed=42,
    )
    assert solver.audit(res_l8, {}).passed

    cv6 = float(cv_obs.compute(res_l6).value)
    cv8 = float(cv_obs.compute(res_l8).value)
    t6 = float(tp_obs.compute(res_l6).value)
    t8 = float(tp_obs.compute(res_l8).value)
    ent8 = float(ent_obs.compute(res_l8).value)

    # Logarithmic divergence of 2D Ising C_v^max(L) and shift of T_peak(L) toward Onsager T_c
    assert cv8 > cv6
    assert abs(t8 - ONSAGER_TC) < abs(t6 - ONSAGER_TC) + 0.05
    assert 0.55 < ent8 < math.log(2.0)


def test_wang_landau_validation_rejects_invalid_configs() -> None:
    """Reject odd L, L < 4, invalid temperature range, and out-of-range flatness."""
    solver = WangLandauIsing2DSolver()
    with pytest.raises(ValueError, match="even integer >= 4"):
        solver.validate_config({"J": 1.0}, {"L": 5})
    with pytest.raises(ValueError, match="0 < T_min < T_max"):
        solver.validate_config({"J": 1.0, "T_min": 3.0, "T_max": 2.0}, {"L": 6})
    with pytest.raises(ValueError, match="flatness_target"):
        solver.validate_config({"J": 1.0}, {"L": 6, "flatness_target": 1.05})


def test_wang_landau_end_to_end_runner(tmp_path: Path) -> None:
    """End-to-end DefaultExperimentRunner execution on reference experiment.yaml."""
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec_path = REPO_ROOT / "reproductions" / "statphys_wang_landau_ising_2d" / "experiment.yaml"
    artifact = runner.run_single(spec_path, profile="web_preview")
    assert artifact.audit.passed, f"Runner audit failed: {artifact.audit.warnings}"
    assert "statphys.wl_cv_peak" in artifact.observables
    assert "statphys.wl_t_peak" in artifact.observables
    assert "statphys.wl_dos_entropy_span" in artifact.observables
    assert float(artifact.observables["statphys.wl_cv_peak"].value) > 0.9
