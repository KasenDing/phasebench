"""Unit tests for the shared complex amplitude-phase dual-encoding primitive."""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phasebench.viz import (
    ComplexFieldArtists,
    add_complex_colorwheel,
    apply_journal_style,
    complex_to_rgb,
    inspect_figure,
    mm_to_inches,
    plot_complex_field,
    resolve_style,
)


def _vortex_wavefunction(n: int = 64, charge: int = 1) -> np.ndarray:
    grid = np.linspace(-3.0, 3.0, n)
    x, y = np.meshgrid(grid, grid)
    r = np.hypot(x, y)
    theta = np.arctan2(y, x)
    amp = (r / (1.0 + r)) * np.exp(-0.25 * r**2)
    return amp * np.exp(1j * charge * theta)


def test_complex_to_rgb_bounds_background_and_phase_periodicity() -> None:
    psi = _vortex_wavefunction(n=48, charge=1)
    rgb_dark = complex_to_rgb(psi, background="dark")
    rgb_light = complex_to_rgb(psi, background="light")

    assert rgb_dark.shape == (48, 48, 3)
    assert rgb_dark.dtype == np.float64
    assert 0.0 <= float(rgb_dark.min()) and float(rgb_dark.max()) <= 1.0
    assert 0.0 <= float(rgb_light.min()) and float(rgb_light.max()) <= 1.0

    # Zero-amplitude pixels map to exact black (dark) or exact white (light).
    zero_field = np.zeros((8, 8), dtype=np.complex128)
    assert np.allclose(complex_to_rgb(zero_field, background="dark"), 0.0)
    assert np.allclose(complex_to_rgb(zero_field, background="light"), 1.0)

    # 2*pi phase periodicity and phase_offset consistency.
    rgb_shifted_2pi = complex_to_rgb(psi, phase_offset=2.0 * np.pi, background="dark")
    assert np.allclose(rgb_dark, rgb_shifted_2pi, atol=1e-12)

    rgb_rot = complex_to_rgb(psi * np.exp(1j * 0.7), background="dark")
    rgb_off = complex_to_rgb(psi, phase_offset=0.7, background="dark")
    assert np.allclose(rgb_rot, rgb_off, atol=1e-12)


def test_complex_to_rgb_gamma_nonfinite_and_validation() -> None:
    # Mid-amplitude pixel brightens under gamma < 1 on dark background.
    z = np.array([[0.25 + 0.0j, 1.0 + 0.0j], [np.nan + 0.0j, np.inf + 1j]])
    rgb_lin = complex_to_rgb(z, vmax=1.0, gamma=1.0, background="dark")
    rgb_gam = complex_to_rgb(z, vmax=1.0, gamma=0.5, background="dark")
    assert float(np.mean(rgb_gam[0, 0])) > float(np.mean(rgb_lin[0, 0]))
    # Non-finite entries fall back cleanly to background color.
    assert np.allclose(rgb_lin[1, 0], 0.0)
    assert np.allclose(rgb_lin[1, 1], 0.0)

    with pytest.raises(ValueError, match="2D array"):
        complex_to_rgb(np.zeros(10, dtype=np.complex128))
    with pytest.raises(ValueError, match="background"):
        complex_to_rgb(z, background="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="gamma"):
        complex_to_rgb(z, gamma=0.0)
    with pytest.raises(ValueError, match="vmax"):
        complex_to_rgb(z, vmax=-1.0)


@pytest.mark.parametrize("loc", ["upper right", "upper left", "lower right", "lower left"])
def test_add_complex_colorwheel_corners_and_rgba_disk(loc: str) -> None:
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    try:
        wheel_ax = add_complex_colorwheel(ax, loc=loc, resolution=64)  # type: ignore[arg-type]
        assert len(wheel_ax.images) == 1
        rgba = np.asarray(wheel_ax.images[0].get_array())
        assert rgba.shape == (64, 64, 4)
        # Corner pixels outside the unit disk must be transparent; center must be opaque.
        assert float(rgba[0, 0, 3]) == 0.0
        assert float(rgba[32, 32, 3]) == 1.0
        assert len(wheel_ax.texts) == 4
    finally:
        plt.close(fig)


def test_plot_complex_field_artists_options_and_amp_bar() -> None:
    psi = _vortex_wavefunction(n=48, charge=2)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 3.0))
    try:
        art1 = plot_complex_field(
            ax1,
            psi,
            extent=(-3.0, 3.0, -3.0, 3.0),
            background="dark",
            gamma=0.75,
            colorwheel=True,
            amp_bar=True,
        )
        assert isinstance(art1, ComplexFieldArtists)
        assert art1.rgb.shape == (48, 48, 3)
        assert art1.vmax == pytest.approx(float(np.max(np.abs(psi))))
        assert art1.wheel_ax is not None
        assert art1.legend_ax is not None

        art2 = plot_complex_field(
            ax2,
            psi,
            background="light",
            colorwheel=False,
            amp_bar=False,
        )
        assert art2.wheel_ax is None
        assert art2.legend_ax is None
    finally:
        plt.close(fig)


@pytest.mark.parametrize("style_name", ["aps_prl_single", "ieee_single", "nature_double"])
def test_plot_complex_field_passes_visual_qc_at_journal_widths(style_name: str) -> None:
    style = resolve_style(style_name)
    apply_journal_style(style)
    width_in = mm_to_inches(style.width_mm)
    height_in = width_in * (0.45 if style.width_mm > 120.0 else 0.85)
    psi = _vortex_wavefunction(n=64, charge=1)

    fig, ax = plt.subplots(figsize=(width_in, height_in), constrained_layout=True)
    try:
        plot_complex_field(
            ax,
            psi,
            extent=(-3.0, 3.0, -3.0, 3.0),
            background="dark",
            gamma=0.8,
            colorwheel=True,
            wheel_loc="upper right",
            wheel_size=0.23,
            amp_bar=True,
        )
        ax.set_xlabel(r"$x / \xi$")
        ax.set_ylabel(r"$y / \xi$")
        ax.set_title(r"Quantized vortex $\psi(x, y)$")

        qc_passed, qc_issues = inspect_figure(fig)
        assert qc_passed, f"QC failed for {style_name}: {qc_issues}"
    finally:
        plt.close(fig)
