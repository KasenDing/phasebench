"""Unit tests for finite-size scaling (FSS) data collapse and bootstrap bands."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from phasebench.viz.fss import (
    FSSCollapseResult,
    FSSCurve,
    bootstrap_curve_band,
    collapse_residual,
    fit_fss_collapse,
    plot_fss_collapse,
    scale_curve,
)
from phasebench.viz.qc import inspect_figure
from phasebench.viz.styles import JOURNAL_STYLES, apply_journal_style, mm_to_inches


def _synthetic_binder_curves(
    x_c: float = 2.269185,
    inv_nu: float = 1.0,
    noise_sigma: float = 0.0,
    seed: int = 123,
) -> list[FSSCurve]:
    """Generate synthetic 2D Ising-like Binder cumulant curves across L=16, 24, 32, 48."""
    rng = np.random.default_rng(seed)
    curves: list[FSSCurve] = []
    for L in (16.0, 24.0, 32.0, 48.0):
        u_grid = np.linspace(-3.0, 3.0, 21)
        x = x_c + u_grid / (L**inv_nu)
        # Smooth universal master function U4(u) = 0.61 - 0.25 * tanh(0.6 * u)
        y_true = 0.61 - 0.25 * np.tanh(0.6 * u_grid)
        if noise_sigma > 0.0:
            y = y_true + rng.normal(0.0, noise_sigma, size=y_true.size)
            yerr = np.full_like(y, noise_sigma)
        else:
            y = y_true
            yerr = None
        curves.append(FSSCurve(L=L, x=x, y=y, yerr=yerr))
    return curves


def test_fss_curve_validation() -> None:
    with pytest.raises(ValueError, match="positive"):
        FSSCurve(L=0.0, x=np.array([1.0, 2.0]), y=np.array([0.1, 0.2]))
    with pytest.raises(ValueError, match="share shape"):
        FSSCurve(L=16.0, x=np.array([1.0, 2.0]), y=np.array([0.1]))
    with pytest.raises(ValueError, match="non-negative"):
        FSSCurve(
            L=16.0,
            x=np.array([1.0, 2.0]),
            y=np.array([0.1, 0.2]),
            yerr=np.array([0.01, -0.02]),
        )


def test_scale_curve_and_exact_collapse_residual_minimum() -> None:
    tc_true = 2.269185
    curves = _synthetic_binder_curves(x_c=tc_true, inv_nu=1.0, noise_sigma=0.0)

    xs, ys, es = scale_curve(curves[0], x_c=tc_true, inv_nu=1.0, y_exp=0.0)
    assert es is None
    assert np.all(np.diff(xs) >= 0.0)
    assert np.allclose(ys, curves[0].y)

    s_true, n_ov = collapse_residual(curves, x_c=tc_true, inv_nu=1.0, y_exp=0.0)
    s_wrong, _ = collapse_residual(curves, x_c=tc_true + 0.05, inv_nu=1.35, y_exp=0.0)
    assert n_ov > 50
    assert s_true < 1e-4
    assert s_wrong > 10.0 * s_true


def test_fit_fss_collapse_recovers_exact_exponents_and_y_exp() -> None:
    tc_true = 2.269185
    inv_nu_true = 1.0
    beta_over_nu_true = 0.125

    curves: list[FSSCurve] = []
    for L in (16.0, 24.0, 32.0, 48.0):
        u_grid = np.linspace(-2.5, 2.5, 25)
        x = tc_true + u_grid / (L**inv_nu_true)
        # M(T, L) * L^(beta/nu) = F((T - Tc) * L^(1/nu))
        master = 0.85 / (1.0 + np.exp(0.9 * u_grid)) + 0.12
        y = master / (L**beta_over_nu_true)
        curves.append(FSSCurve(L=L, x=x, y=y))

    result = fit_fss_collapse(
        curves,
        x_c_init=2.24,
        inv_nu_init=0.85,
        y_exp_init=0.08,
        fit_y_exp=True,
        bounds=[(2.1, 2.4), (0.4, 2.0), (0.0, 0.5)],
    )
    assert isinstance(result, FSSCollapseResult)
    assert np.isclose(result.x_c, tc_true, atol=2e-3)
    assert np.isclose(result.inv_nu, inv_nu_true, atol=3e-2)
    assert np.isclose(result.y_exp, beta_over_nu_true, atol=1e-2)
    assert result.residual < 1e-3
    assert result.master_x is not None and result.master_y is not None


def test_fit_fss_collapse_bootstrap_confidence_band() -> None:
    tc_true = 2.269185
    curves = _synthetic_binder_curves(
        x_c=tc_true, inv_nu=1.0, noise_sigma=0.004, seed=7
    )
    result = fit_fss_collapse(
        curves,
        x_c_init=2.25,
        inv_nu_init=0.92,
        n_bootstrap=12,
        confidence=0.95,
        seed=42,
        n_master_grid=50,
    )
    assert np.isclose(result.x_c, tc_true, atol=5e-3)
    assert result.x_c_err is not None and result.x_c_err >= 0.0
    assert result.inv_nu_err is not None and result.inv_nu_err >= 0.0
    assert result.master_low is not None and result.master_high is not None
    valid = np.isfinite(result.master_low) & np.isfinite(result.master_high)
    assert np.any(valid)
    assert np.all(result.master_high[valid] >= result.master_low[valid])


def test_bootstrap_curve_band_quantiles() -> None:
    x_grid = np.linspace(0.0, 1.0, 10)
    rng = np.random.default_rng(0)
    samples = rng.normal(loc=2.0, scale=0.5, size=(400, 10))
    med, low, high = bootstrap_curve_band(x_grid, samples, confidence=0.68)
    assert med.shape == x_grid.shape
    assert np.all(high > med)
    assert np.all(med > low)
    assert np.allclose(med, 2.0, atol=0.15)


def test_plot_fss_collapse_passes_qc_under_ieee_style() -> None:
    apply_journal_style("ieee_single")
    curves = _synthetic_binder_curves(noise_sigma=0.004, seed=11)
    result = fit_fss_collapse(
        curves,
        x_c_init=2.26,
        inv_nu_init=0.95,
        n_bootstrap=8,
        confidence=0.68,
        seed=42,
        n_master_grid=40,
    )
    fig, ax = plt.subplots(
        figsize=(mm_to_inches(JOURNAL_STYLES["ieee_single"].width_mm), 2.5),
        dpi=150,
    )
    plot_fss_collapse(
        ax,
        curves,
        result,
        xlabel=r"$(T - T_c)\,L^{1/\nu}$",
        ylabel=r"Binder cumulant $U_4$",
    )
    fig.subplots_adjust(left=0.20, right=0.96, bottom=0.20, top=0.94)

    passed, issues = inspect_figure(fig)
    plt.close(fig)
    assert passed is True, f"Expected clean IEEE FSS plot, got issues: {issues}"
