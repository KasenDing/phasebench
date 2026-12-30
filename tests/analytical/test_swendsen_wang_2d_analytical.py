"""Analytical and end-to-end benchmarks for 2D Swendsen-Wang multi-cluster Monte Carlo."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.statphys.swendsen_wang_2d import (
    ONSAGER_TC,
    SWAutocorrTimeObservable,
    SWFKSusceptibilityObservable,
    SWLargestClusterFracObservable,
    SwendsenWang2DSolver,
    onsager_exact_energy_per_site,
    onsager_exact_magnetization,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_onsager_exact_critical_energy_and_magnetization_baselines() -> None:
    """Exact Onsager energy at Tc is -sqrt(2) and spontaneous magnetization vanishes at Tc."""
    assert ONSAGER_TC == pytest.approx(2.2691853142, rel=1e-9)
    assert onsager_exact_energy_per_site(ONSAGER_TC) == pytest.approx(-np.sqrt(2.0), rel=1e-9)
    assert onsager_exact_magnetization(ONSAGER_TC) == 0.0
    assert onsager_exact_magnetization(3.0) == 0.0
    assert onsager_exact_magnetization(1.5) > 0.98


def test_fk_cluster_partition_and_susceptibility_identity_at_tc() -> None:
    """Swendsen-Wang satisfies exact cluster partition conservation and chi_FK == L^2 <m^2>."""
    solver = SwendsenWang2DSolver()
    result = solver.run(
        {"J": 1.0, "temperature": ONSAGER_TC, "kB": 1.0},
        {"L": 20, "n_therm": 150, "n_sweeps": 1200, "init_mode": "random"},
        seed=101,
    )
    audit = solver.audit(result, {})
    assert audit.passed, f"Audit failed: {audit.warnings}"
    assert audit.residuals["cluster_partition_residual"] == 0.0
    assert audit.residuals["fk_identity_rel_error"] < 0.08

    # Critical internal energy per spin agrees closely with Onsager -sqrt(2) (small finite-size shift)
    e_mean = float(np.mean(result.data["energy_per_spin"]))
    assert e_mean == pytest.approx(onsager_exact_energy_per_site(ONSAGER_TC), rel=0.05)


def test_ordered_and_disordered_fk_cluster_regimes() -> None:
    """Below Tc a giant FK cluster spans most of the lattice; above Tc clusters stay microscopic."""
    solver = SwendsenWang2DSolver()
    low_t = solver.run(
        {"J": 1.0, "temperature": 1.5, "kB": 1.0},
        {"L": 16, "n_therm": 80, "n_sweeps": 300},
        seed=7,
    )
    high_t = solver.run(
        {"J": 1.0, "temperature": 3.5, "kB": 1.0},
        {"L": 16, "n_therm": 80, "n_sweeps": 300},
        seed=7,
    )
    frac_low = SWLargestClusterFracObservable().compute(low_t).value
    frac_high = SWLargestClusterFracObservable().compute(high_t).value
    chi_low = SWFKSusceptibilityObservable().compute(low_t).value
    chi_high = SWFKSusceptibilityObservable().compute(high_t).value

    assert frac_low > 0.92
    assert frac_high < 0.12
    assert chi_low > 10.0 * chi_high


def test_critical_slowing_down_suppression_at_tc() -> None:
    """Swendsen-Wang keeps integrated autocorrelation time tau_int small (< 10 sweeps) at Tc."""
    solver = SwendsenWang2DSolver()
    res = solver.run(
        {"J": 1.0, "temperature": ONSAGER_TC, "kB": 1.0},
        {"L": 24, "n_therm": 120, "n_sweeps": 800},
        seed=42,
    )
    tau_obs = SWAutocorrTimeObservable().compute(res)
    chi_obs = SWFKSusceptibilityObservable().compute(res)
    frac_obs = SWLargestClusterFracObservable().compute(res)

    assert 0.5 <= tau_obs.value < 10.0
    assert tau_obs.latex_macro == r"\SWAutocorrTime"
    assert chi_obs.latex_macro == r"\SWFKSusceptibility"
    assert frac_obs.latex_macro == r"\SWLargestCluster"
    assert chi_obs.value > 20.0
    assert 0.25 < frac_obs.value < 0.85


def test_swendsen_wang_validation_rejects_invalid_configs() -> None:
    """Invalid coupling, temperature, lattice size, or init_mode raise ValueError."""
    solver = SwendsenWang2DSolver()
    with pytest.raises(ValueError, match="J"):
        solver.validate_config({"J": -1.0}, {})
    with pytest.raises(ValueError, match="temperature"):
        solver.validate_config({"temperature": 0.0}, {})
    with pytest.raises(ValueError, match="L"):
        solver.validate_config({}, {"L": 2})
    with pytest.raises(ValueError, match="init_mode"):
        solver.validate_config({}, {"init_mode": "checkerboard"})


def test_swendsen_wang_reproduction_end_to_end(tmp_path: Path) -> None:
    """Standard reproduction experiment.yaml validates and passes end-to-end runner audit."""
    spec_path = REPO_ROOT / "reproductions" / "statphys_swendsen_wang_2d" / "experiment.yaml"
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    artifact = runner.run_single(spec_path, profile="web_preview")
    assert artifact.audit.passed, f"Audit failed: {artifact.audit.warnings}"
    assert "statphys.sw_autocorr_time" in artifact.observables
    assert "statphys.sw_fk_susceptibility" in artifact.observables
    assert "statphys.sw_largest_cluster_frac" in artifact.observables
    assert artifact.observables["statphys.sw_autocorr_time"].value < 10.0
    assert artifact.observables["statphys.sw_fk_susceptibility"].value > 15.0
