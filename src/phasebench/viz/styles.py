"""1:1 physical print-width journal styles for publication figures."""

from __future__ import annotations

import matplotlib as mpl

from phasebench.core.contracts import JournalStyle

# Restrained academic palette anchored on PhaseBench brand colors.
DEFAULT_PALETTE: tuple[str, ...] = (
    "#162D4C",  # Oxford Navy (primary)
    "#0F766E",  # Muted Teal (accent / pass)
    "#9E2A2B",  # Burgundy Crimson (critical / highlight)
    "#475569",  # Slate (reference / secondary)
    "#B45309",  # Warm Ochre (auxiliary)
    "#3B6E8C",  # Steel Blue (extra series)
)

JOURNAL_STYLES: dict[str, JournalStyle] = {
    "aps_prl_single": JournalStyle(
        name="aps_prl_single",
        width_mm=86.0,
        font_size_pt=8.0,
        palette=DEFAULT_PALETTE,
    ),
    "aps_prl_double": JournalStyle(
        name="aps_prl_double",
        width_mm=178.0,
        font_size_pt=9.0,
        palette=DEFAULT_PALETTE,
    ),
    "nature_single": JournalStyle(
        name="nature_single",
        width_mm=89.0,
        font_size_pt=7.0,
        palette=DEFAULT_PALETTE,
    ),
    "nature_double": JournalStyle(
        name="nature_double",
        width_mm=183.0,
        font_size_pt=8.0,
        palette=DEFAULT_PALETTE,
    ),
}


def mm_to_inches(mm: float) -> float:
    """Convert physical millimeters to Matplotlib inches."""
    return mm / 25.4


def apply_journal_style(style: JournalStyle | str) -> JournalStyle:
    """Apply a JournalStyle to matplotlib.rcParams for 1:1 print reproduction.

    Parameters
    ----------
    style:
        A ``JournalStyle`` instance or a key in ``JOURNAL_STYLES``.

    Returns
    -------
    JournalStyle
        The resolved ``JournalStyle`` that was applied.
    """
    resolved = JOURNAL_STYLES[style] if isinstance(style, str) else style
    fs = resolved.font_size_pt
    is_aps = resolved.name.startswith("aps_")

    mpl.rcParams.update(
        {
            # Typography
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "Liberation Sans", "Noto Sans", "DejaVu Sans"],
            "font.size": fs,
            "axes.titlesize": fs + 1.0,
            "axes.titleweight": "bold",
            "axes.labelsize": fs + 0.5,
            "xtick.labelsize": max(fs - 0.5, 6.0),
            "ytick.labelsize": max(fs - 0.5, 6.0),
            "legend.fontsize": max(fs - 0.5, 6.0),
            "mathtext.fontset": "stix",
            # Vector font embedding
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            # Canvas & axes
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.75,
            "axes.spines.top": is_aps,
            "axes.spines.right": is_aps,
            "axes.grid": False,
            # Ticks
            "xtick.direction": "in" if is_aps else "out",
            "ytick.direction": "in" if is_aps else "out",
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.minor.width": 0.45,
            "ytick.minor.width": 0.45,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.top": is_aps,
            "ytick.right": is_aps,
            # Lines & legend
            "lines.linewidth": 1.35,
            "lines.markersize": 4.0,
            "legend.frameon": False,
            "legend.handlelength": 1.6,
            # Palette cycle
            "axes.prop_cycle": mpl.cycler(color=list(resolved.palette)),
        }
    )
    return resolved
