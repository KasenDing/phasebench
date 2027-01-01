"""Analytical & universality-class benchmarks for statphys.kpz_1d_growth."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.statphys.kpz_1d_growth import (
    KPZ1DGrowthSolver,
    KPZGrowthExponentObservable,
    KPZHeightSkewnessObservable,
    KPZSaturationWidthObservable,
    KPZ_ALPHA,
    KPZ_BETA,
    RD_BETA,
    TW_GOE_SKEWNESS,
    exact_gaussian_pdf,
    exact_rd_roughness,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_analytical_helpers_normalize_and_scale_exactly() -> None:
    """Standard normal reference integrates to 1 and RD roughness scales as sqrt(t)."""
    z = np.linspace(-8.0, 8.0, 4001)
    assert abs(float(np.trapezoid(exact_gaussian_pdf(z), z)) - 1.0) < 1e-6

    w_rd = exact_rd_roughness(np.array([10.0, 40.0, 160.0]), p_deposit=0.5, n_sites=100)
    assert abs(float(w_rd[1] / w_rd[0]) - 2.0) < 1e-12
    assert abs(float(w_rd[2] / w_rd[0]) - 4.0) < 1e-12


def test_random_deposition_matches_exact_analytical_roughness_and_beta() -> None:
    """Unconstrained Random Deposition matches exact W_RD(t) and beta = 1/2."""
    solver = KPZ1DGrowthSolver()
    res = solver.run(
        physics_cfg={"model": "rd", "max_slope": 1, "p_deposit": 0.5},
        grid_cfg={"L": 128, "n_realizations": 96, "n_sweeps": 160, "fit_t_min": 10, "fit_t_max": 160},
        seed=17,
    )
    audit = solver.audit(res, {})
    assert audit.passed, f"RD audit failed: {audit.warnings}"

    times = res.data["times"]
    w_num = res.data["width_mean"]
    w_exact = exact_rd_roughness(times, p_deposit=0.5, n_sites=128)
    rel_err = float(np.mean(np.abs(w_num[20:] - w_exact[20:]) / w_exact[20:]))
    assert rel_err < 0.03

    beta_val = float(KPZGrowthExponentObservable().compute(res).value)
    assert abs(beta_val - RD_BETA) < 0.03


def test_rsos_kpz_growth_exponent_skewness_and_family_vicsek_alpha() -> None:
    """1D RSOS exhibits KPZ beta ~ 1/3, positive TW-GOE skewness, and alpha ~ 1/2."""
    solver = KPZ1DGrowthSolver()
    beta_obs = KPZGrowthExponentObservable()
    skew_obs = KPZHeightSkewnessObservable()
    sat_obs = KPZSaturationWidthObservable()

    # Large lattice in growth regime: measure beta ~ 1/3 and TW-GOE skewness ~ +0.2935
    res_grow = solver.run(
        physics_cfg={"model": "rsos", "max_slope": 1, "p_deposit": 0.5},
        grid_cfg={"L": 384, "n_realizations": 100, "n_sweeps": 400, "fit_t_min": 20, "fit_t_max": 320},
        seed=101,
    )
    audit_grow = solver.audit(res_grow, {})
    assert audit_grow.passed, f"RSOS growth audit failed: {audit_grow.warnings}"
    assert float(res_grow.data["max_rsos_slope_violation"]) == 0.0

    beta_val = float(beta_obs.compute(res_grow).value)
    skew_val = float(skew_obs.compute(res_grow).value)
    assert abs(beta_val - KPZ_BETA) < 0.06
    assert abs(skew_val - TW_GOE_SKEWNESS) < 0.12

    # Saturation scaling across L = 32, 64, 128: W_sat(L) ~ L^alpha with alpha = 1/2
    sizes = [32, 64, 128]
    sat_widths = []
    for size_l in sizes:
        n_sweeps = int(0.8 * (size_l ** 1.5))
        res_l = solver.run(
            physics_cfg={"model": "rsos", "max_slope": 1, "p_deposit": 0.5},
            grid_cfg={"L": size_l, "n_realizations": 64, "n_sweeps": n_sweeps},
            seed=200 + size_l,
        )
        assert solver.audit(res_l, {}).passed
        sat_widths.append(float(sat_obs.compute(res_l).value))

    alpha_est, _ = np.polyfit(np.log(sizes), np.log(sat_widths), 1)
    assert abs(float(alpha_est) - KPZ_ALPHA) < 0.10


def test_kpz_validation_rejects_invalid_configs() -> None:
    """Invalid model names, odd lattice sizes, or out-of-range p_deposit raise ValueError."""
    solver = KPZ1DGrowthSolver()
    with pytest.raises(ValueError):
        solver.validate_config({"model": "unknown"}, {"L": 64})
    with pytest.raises(ValueError):
        solver.validate_config({"model": "rsos", "p_deposit": 1.0}, {"L": 64})
    with pytest.raises(ValueError):
        solver.validate_config({"model": "rsos"}, {"L": 65})


def test_kpz_reference_reproduction_end_to_end(tmp_path: Path) -> None:
    """Reference experiment.yaml validates, passes all audits, and populates 3 observables."""
    spec_path = REPO_ROOT / "reproductions" / "statphys_kpz_1d_growth" / "experiment.yaml"
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    artifact = runner.run_single(spec_path, profile="web_preview")

    assert artifact.audit.passed, f"Audit failed: {artifact.audit.warnings}"
    assert "statphys.kpz_growth_exponent" in artifact.observables
    assert "statphys.kpz_saturation_width" in artifact.observables
    assert "statphys.kpz_height_skewness" in artifact.observables
    beta_val = float(artifact.observables["statphys.kpz_growth_exponent"].value)
    assert 0.24 < beta_val < 0.42
