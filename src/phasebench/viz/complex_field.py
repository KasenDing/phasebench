"""Shared complex amplitude-phase dual-encoding primitive with cyclic phase color-wheel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import matplotlib
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import Colormap
from matplotlib.image import AxesImage
from matplotlib.patches import Circle

BackgroundMode = Literal["dark", "light"]
CornerLoc = Literal["upper right", "upper left", "lower right", "lower left"]

_CORNER_ANCHORS: dict[str, tuple[str, str]] = {
    "upper right": ("right", "top"),
    "upper left": ("left", "top"),
    "lower right": ("right", "bottom"),
    "lower left": ("left", "bottom"),
}


@dataclass(frozen=True)
class ComplexFieldArtists:
    """Matplotlib artists and encoding metadata returned by :func:`plot_complex_field`."""

    image: AxesImage
    rgb: np.ndarray
    vmax: float
    wheel_ax: Axes | None = None
    legend_ax: Axes | None = None


def _resolve_colormap(cmap: str | Colormap) -> Colormap:
    if isinstance(cmap, Colormap):
        return cmap
    return matplotlib.colormaps[cmap]


def _resolve_vmax(magnitude: np.ndarray, vmax: float | None) -> float:
    if vmax is not None:
        val = float(vmax)
        if not np.isfinite(val) or val <= 0.0:
            raise ValueError(f"vmax must be a finite positive number, got {vmax!r}")
        return val
    finite_mag = magnitude[np.isfinite(magnitude)]
    if finite_mag.size == 0:
        return 1.0
    peak = float(np.max(finite_mag))
    return peak if peak > 0.0 else 1.0


def complex_to_rgb(
    field: np.ndarray,
    *,
    cmap: str | Colormap = "twilight",
    background: BackgroundMode = "dark",
    vmax: float | None = None,
    gamma: float = 1.0,
    phase_offset: float = 0.0,
) -> np.ndarray:
    """Encode a 2D complex field into RGB using cyclic phase hue and magnitude luminance.

    Parameters
    ----------
    field:
        2D complex (or real) array of shape ``(Ny, Nx)``.
    cmap:
        Cyclic Matplotlib colormap mapping phase ``[-pi, pi]`` to hue (default: ``"twilight"``).
    background:
        ``"dark"`` blends zero amplitude to black ``(0, 0, 0)``; ``"light"`` blends
        zero amplitude to white ``(1, 1, 1)`` for print-friendly light figures.
    vmax:
        Amplitude normalization ceiling. Defaults to ``max(|field|)`` (or ``1.0`` if all-zero).
    gamma:
        Positive power-law exponent applied to normalized amplitude ``(|z|/vmax)**gamma``.
        Values ``< 1`` enhance low-amplitude features such as diffraction fringes or edge modes.
    phase_offset:
        Global phase rotation in radians added to ``arg(field)`` before colormap lookup.

    Returns
    -------
    np.ndarray
        Float64 RGB array of shape ``(Ny, Nx, 3)`` with values strictly in ``[0.0, 1.0]``.
    """
    arr = np.asarray(field)
    if arr.ndim != 2:
        raise ValueError(f"field must be a 2D array, got shape {arr.shape}")
    if background not in ("dark", "light"):
        raise ValueError(f"background must be 'dark' or 'light', got {background!r}")
    if not np.isfinite(gamma) or gamma <= 0.0:
        raise ValueError(f"gamma must be a finite positive number, got {gamma!r}")

    z = arr.astype(np.complex128, copy=False)
    finite_mask = np.isfinite(z.real) & np.isfinite(z.imag)
    safe_z = np.where(finite_mask, z, 0.0 + 0.0j)

    magnitude = np.abs(safe_z)
    resolved_vmax = _resolve_vmax(magnitude, vmax)
    norm_mag = np.clip(magnitude / resolved_vmax, 0.0, 1.0)
    if gamma != 1.0:
        norm_mag = np.power(norm_mag, float(gamma))

    # Shift phase by phase_offset and wrap into [-pi, pi] -> [0, 1]
    phase = np.angle(safe_z)
    if phase_offset != 0.0:
        phase = np.angle(np.exp(1j * (phase + float(phase_offset))))
    u = np.mod((phase + np.pi) / (2.0 * np.pi), 1.0)

    cm = _resolve_colormap(cmap)
    hue_rgb = np.asarray(cm(u)[..., :3], dtype=np.float64)

    bg_val = 0.0 if background == "dark" else 1.0
    rgb = (1.0 - norm_mag[..., None]) * bg_val + norm_mag[..., None] * hue_rgb
    rgb = np.where(finite_mask[..., None], rgb, bg_val)
    return np.clip(rgb, 0.0, 1.0)


def _compute_inset_bounds(
    loc: CornerLoc,
    size: float,
    pad: float,
) -> tuple[float, float, float, float]:
    if loc not in _CORNER_ANCHORS:
        raise ValueError(
            f"wheel_loc must be one of {tuple(_CORNER_ANCHORS.keys())}, got {loc!r}"
        )
    if not (0.05 <= size <= 0.6):
        raise ValueError(f"wheel_size must be in [0.05, 0.6], got {size!r}")
    if not (0.0 <= pad <= 0.25):
        raise ValueError(f"wheel_pad must be in [0.0, 0.25], got {pad!r}")
    h_align, v_align = _CORNER_ANCHORS[loc]
    x0 = pad if h_align == "left" else (1.0 - pad - size)
    y0 = pad if v_align == "bottom" else (1.0 - pad - size)
    return (x0, y0, size, size)


def add_complex_colorwheel(
    ax: Axes,
    *,
    cmap: str | Colormap = "twilight",
    background: BackgroundMode = "dark",
    gamma: float = 1.0,
    phase_offset: float = 0.0,
    loc: CornerLoc = "upper right",
    bounds: Sequence[float] | None = None,
    size: float = 0.24,
    pad: float = 0.03,
    resolution: int = 160,
    show_labels: bool = True,
    title: str | None = None,
    fontsize: float | None = None,
) -> Axes:
    """Attach a circular amplitude-phase color-wheel inset legend to ``ax``.

    Radius encodes normalized amplitude ``|psi| / vmax`` (center = 0, rim = 1)
    and polar angle encodes ``arg(psi)`` in ``[-pi, pi]``.
    """
    if resolution < 16:
        raise ValueError(f"resolution must be >= 16, got {resolution!r}")

    if bounds is not None:
        if len(bounds) != 4:
            raise ValueError(f"bounds must have 4 elements (x0, y0, w, h), got {bounds!r}")
        inset_bounds = tuple(float(v) for v in bounds)
    else:
        inset_bounds = _compute_inset_bounds(loc, size, pad)

    wheel_ax = ax.inset_axes(inset_bounds)
    wheel_ax.set_facecolor("none")
    wheel_ax.set_aspect("equal")
    for spine in wheel_ax.spines.values():
        spine.set_visible(False)
    wheel_ax.set_xticks([])
    wheel_ax.set_yticks([])

    coords = np.linspace(-1.0, 1.0, int(resolution))
    gx, gy = np.meshgrid(coords, coords)
    z_disk = gx + 1j * gy
    radius = np.abs(z_disk)
    inside = radius <= 1.0

    rgb = complex_to_rgb(
        z_disk,
        cmap=cmap,
        background=background,
        vmax=1.0,
        gamma=gamma,
        phase_offset=phase_offset,
    )
    rgba = np.zeros((resolution, resolution, 4), dtype=np.float64)
    rgba[..., :3] = rgb
    rgba[..., 3] = np.where(inside, 1.0, 0.0)

    wheel_ax.imshow(rgba, extent=(-1.0, 1.0, -1.0, 1.0), origin="lower", interpolation="bilinear")

    rim_color = "#E2E8F0" if background == "dark" else "#334155"
    label_color = "#F8FAFC" if background == "dark" else "#0F172A"
    wheel_ax.add_patch(
        Circle((0.0, 0.0), 1.0, fill=False, edgecolor=rim_color, linewidth=0.75, zorder=4)
    )

    if fontsize is None:
        base_pt = float(matplotlib.rcParams.get("font.size", 8.0))
        label_pt = max(5.2, base_pt - 1.8)
    else:
        label_pt = float(fontsize)

    if show_labels:
        # Place 4 cardinal phase markers cleanly outside the rim within inset limits.
        wheel_ax.set_xlim(-1.72, 1.72)
        wheel_ax.set_ylim(-1.62, 1.68 if title else 1.62)
        cardinals = [
            (1.16, 0.0, r"$0$", "left", "center"),
            (0.0, 1.14, r"$\frac{\pi}{2}$", "center", "bottom"),
            (-1.14, 0.0, r"$\pm\pi$", "right", "center"),
            (0.0, -1.14, r"$-\frac{\pi}{2}$", "center", "top"),
        ]
        for tx, ty, text, ha, va in cardinals:
            wheel_ax.text(
                tx,
                ty,
                text,
                color=label_color,
                fontsize=label_pt,
                ha=ha,
                va=va,
                clip_on=False,
                zorder=5,
            )
    else:
        wheel_ax.set_xlim(-1.12, 1.12)
        wheel_ax.set_ylim(-1.12, 1.28 if title else 1.12)

    if title:
        wheel_ax.set_title(title, color=label_color, fontsize=label_pt, pad=1.5)

    return wheel_ax


def _add_amplitude_legend(
    ax: Axes,
    *,
    vmax: float,
    cmap: str | Colormap,
    background: BackgroundMode,
    gamma: float,
    phase_offset: float,
    loc: CornerLoc,
    label: str | None = None,
    fontsize: float | None = None,
) -> Axes:
    """Attach a compact horizontal amplitude-luminance strip along phase=0."""
    # Place on the opposite horizontal side of the wheel to avoid overlap.
    h_align, v_align = _CORNER_ANCHORS[loc]
    bar_w, bar_h, pad = 0.28, 0.045, 0.04
    x0 = (1.0 - pad - bar_w) if h_align == "left" else pad
    y0 = (1.0 - pad - bar_h - 0.04) if v_align == "top" else (pad + 0.05)

    bar_ax = ax.inset_axes((x0, y0, bar_w, bar_h))
    ramp = np.linspace(0.0, vmax, 128)[None, :] + 0.0j
    rgb_bar = complex_to_rgb(
        ramp,
        cmap=cmap,
        background=background,
        vmax=vmax,
        gamma=gamma,
        phase_offset=phase_offset,
    )
    bar_ax.imshow(rgb_bar, extent=(0.0, vmax, 0.0, 1.0), origin="lower", aspect="auto")

    text_color = "#F8FAFC" if background == "dark" else "#0F172A"
    border_color = "#E2E8F0" if background == "dark" else "#334155"
    for spine in bar_ax.spines.values():
        spine.set_edgecolor(border_color)
        spine.set_linewidth(0.6)

    if fontsize is None:
        base_pt = float(matplotlib.rcParams.get("font.size", 8.0))
        tick_pt = max(5.2, base_pt - 2.0)
    else:
        tick_pt = float(fontsize)

    bar_ax.set_yticks([])
    bar_ax.set_xticks([0.0, vmax])
    bar_ax.set_xticklabels(["0", f"{vmax:.2g}"], fontsize=tick_pt, color=text_color)
    bar_ax.tick_params(axis="x", length=2.0, pad=1.5, colors=text_color)
    if label:
        bar_ax.set_title(label, fontsize=tick_pt, color=text_color, pad=1.5)
    return bar_ax


def plot_complex_field(
    ax: Axes,
    field: np.ndarray,
    *,
    extent: Sequence[float] | None = None,
    origin: Literal["upper", "lower"] = "lower",
    cmap: str | Colormap = "twilight",
    background: BackgroundMode = "dark",
    vmax: float | None = None,
    gamma: float = 1.0,
    phase_offset: float = 0.0,
    aspect: str | float = "equal",
    interpolation: str = "nearest",
    colorwheel: bool = True,
    wheel_loc: CornerLoc = "upper right",
    wheel_bounds: Sequence[float] | None = None,
    wheel_size: float = 0.24,
    wheel_pad: float = 0.03,
    wheel_labels: bool = True,
    wheel_title: str | None = None,
    amp_bar: bool = False,
    amp_label: str | None = r"$|\psi|$",
) -> ComplexFieldArtists:
    """Plot a 2D complex field with cyclic phase hue, magnitude luminance, and color-wheel.

    Designed as a shared publication primitive across 2D wavepacket (``tdse_2d``),
    quantized vortex (``gpe_2d_vortex``), and topological band (``chern_insulator_2d``)
    recipes.
    """
    arr = np.asarray(field)
    if arr.ndim != 2:
        raise ValueError(f"field must be a 2D array, got shape {arr.shape}")

    z = arr.astype(np.complex128, copy=False)
    finite_mask = np.isfinite(z.real) & np.isfinite(z.imag)
    resolved_vmax = _resolve_vmax(np.where(finite_mask, np.abs(z), 0.0), vmax)

    rgb = complex_to_rgb(
        z,
        cmap=cmap,
        background=background,
        vmax=resolved_vmax,
        gamma=gamma,
        phase_offset=phase_offset,
    )
    im = ax.imshow(
        rgb,
        extent=tuple(extent) if extent is not None else None,
        origin=origin,
        aspect=aspect,
        interpolation=interpolation,
    )

    wheel_ax: Axes | None = None
    if colorwheel:
        wheel_ax = add_complex_colorwheel(
            ax,
            cmap=cmap,
            background=background,
            gamma=gamma,
            phase_offset=phase_offset,
            loc=wheel_loc,
            bounds=wheel_bounds,
            size=wheel_size,
            pad=wheel_pad,
            show_labels=wheel_labels,
            title=wheel_title,
        )

    legend_ax: Axes | None = None
    if amp_bar:
        legend_ax = _add_amplitude_legend(
            ax,
            vmax=resolved_vmax,
            cmap=cmap,
            background=background,
            gamma=gamma,
            phase_offset=phase_offset,
            loc=wheel_loc,
            label=amp_label,
        )

    return ComplexFieldArtists(
        image=im,
        rgb=rgb,
        vmax=resolved_vmax,
        wheel_ax=wheel_ax,
        legend_ax=legend_ax,
    )
