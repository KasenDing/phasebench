"""Unit tests for Track C publication styles, LaTeX macros, and visual QC."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from phasebench.core.contracts import JournalStyle, ObservableValue
from phasebench.viz.macros import export_tex_macros
from phasebench.viz.qc import inspect_figure
from phasebench.viz.styles import JOURNAL_STYLES, apply_journal_style, mm_to_inches


def test_journal_styles_contract_and_widths() -> None:
    expected = {
        "aps_prl_single": 86.0,
        "aps_prl_double": 178.0,
        "nature_single": 89.0,
        "nature_double": 183.0,
        "ieee_single": 88.9,
        "ieee_double": 181.864,
    }
    assert set(expected).issubset(JOURNAL_STYLES)
    for key, width_mm in expected.items():
        style = JOURNAL_STYLES[key]
        assert isinstance(style, JournalStyle)
        assert style.name == key
        assert style.width_mm == width_mm
        assert len(style.palette) >= 4
        assert np.isclose(mm_to_inches(width_mm), width_mm / 25.4)

    assert np.isclose(mm_to_inches(JOURNAL_STYLES["ieee_single"].width_mm), 3.5)
    assert np.isclose(mm_to_inches(JOURNAL_STYLES["ieee_double"].width_mm), 7.16)


def test_apply_journal_style_sets_rcparams() -> None:
    applied = apply_journal_style("nature_single")
    assert applied == JOURNAL_STYLES["nature_single"]
    assert matplotlib.rcParams["font.size"] == applied.font_size_pt
    assert matplotlib.rcParams["axes.spines.top"] is False
    assert matplotlib.rcParams["pdf.fonttype"] == 42

    aps = apply_journal_style(JOURNAL_STYLES["aps_prl_single"])
    assert matplotlib.rcParams["font.size"] == aps.font_size_pt
    assert matplotlib.rcParams["axes.spines.top"] is True
    assert matplotlib.rcParams["xtick.direction"] == "in"

    ieee = apply_journal_style("ieee_single")
    assert ieee == JOURNAL_STYLES["ieee_single"]
    assert matplotlib.rcParams["font.size"] == ieee.font_size_pt
    assert matplotlib.rcParams["axes.spines.top"] is True
    assert matplotlib.rcParams["axes.spines.right"] is True
    assert matplotlib.rcParams["xtick.direction"] == "in"
    assert matplotlib.rcParams["pdf.fonttype"] == 42


def test_export_tex_macros(tmp_path: Path) -> None:
    observables = {
        "tc": ObservableValue(
            name="critical_temp",
            value=2.269,
            stderr=0.004,
            units="J/k_B",
            latex_macro=r"\CriticalTemp",
        ),
        "norm_err": ObservableValue(
            name="norm_error",
            value=1.2e-9,
        ),
        "delta_f": ObservableValue(
            name="delta_free_energy",
            value=1.5,
            stderr=0.05,
        ),
    }
    out_file = tmp_path / "macros" / "results.tex"
    written = export_tex_macros(observables, out_file)
    assert written == out_file
    content = out_file.read_text(encoding="utf-8")

    assert r"\newcommand{\CriticalTemp}{2.269 \pm 0.004} % J/k_B" in content
    assert r"\newcommand{\NormError}{1.2 \times 10^{-9}}" in content
    assert r"\newcommand{\DeltaFreeEnergy}{1.5 \pm 0.05}" in content


def test_inspect_figure_passes_clean_plot() -> None:
    apply_journal_style("nature_double")
    fig, ax = plt.subplots(figsize=(mm_to_inches(183.0), 3.0), dpi=150)
    x = np.linspace(0.0, 2.0 * np.pi, 100)
    ax.plot(x, np.sin(x), label="sin(x)")
    ax.plot(x, np.cos(x), label="cos(x)")
    ax.set_xlabel("Phase (rad)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Clean Harmonic Signals")
    ax.legend(loc="upper right")
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.18, top=0.86)

    passed, issues = inspect_figure(fig)
    plt.close(fig)
    assert passed is True, f"Expected clean plot to pass, got issues: {issues}"
    assert issues == ()


def test_inspect_figure_catches_overlapping_text() -> None:
    fig, ax = plt.subplots(figsize=(4.0, 3.0), dpi=120)
    ax.plot([0, 1], [0, 1])
    ax.text(0.5, 0.5, "Overlapping Label A", fontsize=11, ha="center", va="center")
    ax.text(0.52, 0.5, "Overlapping Label B", fontsize=11, ha="center", va="center")
    fig.subplots_adjust(left=0.18, right=0.95, bottom=0.18, top=0.88)

    passed, issues = inspect_figure(fig)
    plt.close(fig)
    assert passed is False
    assert any("text_overlap" in issue for issue in issues)


def test_inspect_figure_catches_clipped_text() -> None:
    fig, ax = plt.subplots(figsize=(4.0, 3.0), dpi=120)
    ax.plot([0, 1], [0, 1])
    ax.set_title("This title intentionally sits past the edge", x=1.25)
    fig.subplots_adjust(left=0.18, right=0.95, bottom=0.18, top=0.88)

    passed, issues = inspect_figure(fig)
    plt.close(fig)
    assert passed is False
    assert any("clipped_text" in issue for issue in issues)


def test_inspect_figure_catches_legend_text_overlap() -> None:
    fig, ax = plt.subplots(figsize=(4.0, 3.0), dpi=120)
    ax.plot([0, 1], [0, 1], label="Reference Curve")
    ax.text(0.85, 0.88, "Colliding Note", transform=ax.transAxes, fontsize=10, ha="right")
    ax.legend(loc="upper right")
    fig.subplots_adjust(left=0.18, right=0.95, bottom=0.18, top=0.88)

    passed, issues = inspect_figure(fig)
    plt.close(fig)
    assert passed is False
    assert any("legend_overlap" in issue or "text_overlap" in issue for issue in issues)
