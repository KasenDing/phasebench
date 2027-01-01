"""1:1 publication-grade FigureRecipe for 1D disordered XXZ MBL & Anderson localization."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from phasebench.core.contracts import FigureArtifact, JournalStyle, RunArtifact
from phasebench.core.storage import load_run_data
from phasebench.domains.quantum.anderson_mbl_1d import (
    GOE_EXACT_MEAN_GAP_RATIO,
    POISSON_MEAN_GAP_RATIO,
    exact_goe_gap_ratio_pdf,
    exact_poisson_gap_ratio_pdf,
)
from phasebench.viz.macros import export_tex_macros
from phasebench.viz.qc import inspect_figure
from phasebench.viz.styles import apply_journal_style, mm_to_inches

_NAVY = "#162D4C"
_TEAL = "#0F766E"
_CRIMSON = "#9E2A2B"
_SLATE = "#475569"
_AMBER = "#B45309"


class AndersonMBL1DStatisticsRecipe:
    """Three-panel 1:1 figure: level-spacing statistics, quench S(t), and Neel imbalance."""

    name = "anderson_mbl_1d_statistics"
    supported_domains = ("quantum",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("AndersonMBL1DStatisticsRecipe requires at least one RunArtifact.")
        opts = options or {}
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        resolved = apply_journal_style(style)

        loaded: list[tuple[RunArtifact, dict[str, np.ndarray]]] = []
        for run in runs:
            loaded.append((run, load_run_data(run.data_h5_path)))
        loaded.sort(key=lambda item: float(item[1]["W"]))

        is_wide = resolved.width_mm >= 130.0
        multi_run = len(loaded) >= 2

        width_in = mm_to_inches(resolved.width_mm)
        height_in = float(opts.get("height_in", width_in * (0.37 if is_wide else 2.08)))

        if is_wide:
            fig, axes = plt.subplots(1, 3, figsize=(width_in, height_in), dpi=300)
        else:
            fig, axes = plt.subplots(3, 1, figsize=(width_in, height_in), dpi=300)
        ax_stat, ax_ent, ax_imb = axes

        legend_fs = max(resolved.font_size_pt - 1.8, 5.5)
        palette = [_NAVY, _TEAL, _CRIMSON, _AMBER]

        # ------------------------------------------------------------------
        # Panel (a): Gap-ratio PDF P(r) (single run) or <r>(W) transition (sweep)
        # ------------------------------------------------------------------
        if not multi_run:
            _, d0 = loaded[0]
            centers = np.asarray(d0["gap_ratio_hist_centers"], dtype=np.float64)
            edges = np.asarray(d0["gap_ratio_hist_edges"], dtype=np.float64)
            density = np.asarray(d0["gap_ratio_hist_density"], dtype=np.float64)
            bin_w = float(edges[1] - edges[0])
            mean_r = float(d0["mean_gap_ratio"])

            r_grid = np.linspace(0.0, 1.0, 120)
            ax_stat.bar(
                centers,
                density,
                width=bin_w * 0.88,
                color=_NAVY,
                alpha=0.68,
                label=rf"ED ($\langle r\rangle={mean_r:.3f}$)",
            )
            ax_stat.plot(
                r_grid,
                exact_goe_gap_ratio_pdf(r_grid),
                "-",
                lw=1.25,
                color=_TEAL,
                label="GOE",
            )
            ax_stat.plot(
                r_grid,
                exact_poisson_gap_ratio_pdf(r_grid),
                "--",
                lw=1.2,
                color=_CRIMSON,
                label="Poisson",
            )
            ax_stat.set_xlim(0.0, 1.0)
            ax_stat.set_ylim(0.0, max(2.25, float(np.max(density)) * 1.18))
            ax_stat.set_xticks([0.0, 0.5, 1.0])
            ax_stat.set_xlabel(r"Gap ratio $r$")
            ax_stat.set_ylabel(r"$P(r)$")
            ax_stat.legend(frameon=False, loc="upper right", fontsize=legend_fs, handlelength=1.2)
            ax_stat.set_title("(a) Level-spacing PDF", loc="left", fontsize=resolved.font_size_pt)
        else:
            w_vals = np.array([float(d["W"]) for _, d in loaded], dtype=np.float64)
            r_vals = np.array([float(d["mean_gap_ratio"]) for _, d in loaded], dtype=np.float64)
            r_errs = np.array([float(d["mean_gap_ratio_stderr"]) for _, d in loaded], dtype=np.float64)

            ax_stat.axhline(GOE_EXACT_MEAN_GAP_RATIO, color=_TEAL, lw=1.0, ls="--", label="GOE (0.531)")
            ax_stat.axhline(POISSON_MEAN_GAP_RATIO, color=_CRIMSON, lw=1.0, ls=":", label="Poisson (0.386)")
            ax_stat.errorbar(
                w_vals,
                r_vals,
                yerr=r_errs,
                fmt="-o",
                ms=3.2,
                lw=1.2,
                color=_NAVY,
                ecolor=_NAVY,
                elinewidth=0.9,
                capsize=2.0,
                label="XXZ ED",
            )
            ax_stat.set_ylim(0.34, 0.58)
            ax_stat.xaxis.set_major_locator(MaxNLocator(4))
            ax_stat.set_xlabel(r"Disorder $W / J$")
            ax_stat.set_ylabel(r"Mean ratio $\langle r \rangle$")
            ax_stat.legend(frameon=False, loc="lower left", fontsize=legend_fs, handlelength=1.2)
            ax_stat.set_title("(a) Spectral crossover", loc="left", fontsize=resolved.font_size_pt)

        if is_wide:
            ax_stat.set_box_aspect(1.0)

        # ------------------------------------------------------------------
        # Panel (b): Half-chain entanglement growth S(t) on log-time axis
        # ------------------------------------------------------------------
        page_ref = float(loaded[0][1]["page_entropy"])
        ax_ent.axhline(page_ref, color=_SLATE, lw=0.95, ls="--", label=r"$S_{\mathrm{Page}}$")

        if not multi_run:
            _, d0 = loaded[0]
            times = np.asarray(d0["times"], dtype=np.float64)
            s_mean = np.asarray(d0["entropy_mean"], dtype=np.float64)
            s_err = np.asarray(d0["entropy_stderr"], dtype=np.float64)
            w0 = float(d0["W"])
            ax_ent.fill_between(
                times,
                np.maximum(0.0, s_mean - s_err),
                s_mean + s_err,
                color=_TEAL,
                alpha=0.22,
                linewidth=0.0,
            )
            ax_ent.semilogx(times, s_mean, "-", lw=1.35, color=_NAVY, label=rf"$W={w0:g}$")
        else:
            pick_idx = np.linspace(0, len(loaded) - 1, min(4, len(loaded)), dtype=int)
            for c_idx, r_idx in enumerate(pick_idx):
                _, d = loaded[r_idx]
                col = palette[c_idx % len(palette)]
                times = np.asarray(d["times"], dtype=np.float64)
                s_mean = np.asarray(d["entropy_mean"], dtype=np.float64)
                w_val = float(d["W"])
                ax_ent.semilogx(times, s_mean, "-", lw=1.25, color=col, label=rf"$W={w_val:g}$")

        ax_ent.set_ylim(0.0, max(page_ref * 1.18, 0.5))
        ax_ent.set_xlabel(r"Time $J t$")
        ax_ent.set_ylabel(r"Entropy $S_{\mathrm{vN}}(t)$")
        ax_ent.legend(
            frameon=False,
            loc="lower right",
            ncol=2 if multi_run else 1,
            columnspacing=0.7,
            fontsize=legend_fs,
            handlelength=1.1,
        )
        if is_wide:
            ax_ent.set_box_aspect(1.0)
        ax_ent.set_title("(b) Entanglement $S(t)$", loc="left", fontsize=resolved.font_size_pt)

        # ------------------------------------------------------------------
        # Panel (c): Neel imbalance I(t) (single run) or I_inf(W) (sweep)
        # ------------------------------------------------------------------
        ax_imb.axhline(0.0, color=_SLATE, lw=0.75, ls=":")
        if not multi_run:
            _, d0 = loaded[0]
            times = np.asarray(d0["times"], dtype=np.float64)
            i_mean = np.asarray(d0["imbalance_mean"], dtype=np.float64)
            i_err = np.asarray(d0["imbalance_stderr"], dtype=np.float64)
            late_i = float(d0["late_imbalance"])
            ax_imb.fill_between(
                times,
                i_mean - i_err,
                i_mean + i_err,
                color=_CRIMSON,
                alpha=0.18,
                linewidth=0.0,
            )
            ax_imb.semilogx(
                times,
                i_mean,
                "-",
                lw=1.35,
                color=_CRIMSON,
                label=rf"$\overline{{\mathcal{{I}}}}_\infty={late_i:.2f}$",
            )
            ax_imb.set_ylim(-0.15, 1.08)
            ax_imb.set_xlabel(r"Time $J t$")
            ax_imb.set_ylabel(r"Neel imbalance $\mathcal{I}(t)$")
            ax_imb.legend(frameon=False, loc="upper right", fontsize=legend_fs, handlelength=1.2)
            ax_imb.set_title(r"(c) Neel memory $\mathcal{I}(t)$", loc="left", fontsize=resolved.font_size_pt)
        else:
            w_vals = np.array([float(d["W"]) for _, d in loaded], dtype=np.float64)
            i_vals = np.array([float(d["late_imbalance"]) for _, d in loaded], dtype=np.float64)
            i_errs = np.array([float(d["late_imbalance_stderr"]) for _, d in loaded], dtype=np.float64)
            ax_imb.errorbar(
                w_vals,
                i_vals,
                yerr=i_errs,
                fmt="-s",
                ms=3.2,
                lw=1.2,
                color=_CRIMSON,
                ecolor=_CRIMSON,
                elinewidth=0.9,
                capsize=2.0,
                label=r"$\overline{\mathcal{I}}_\infty(W)$",
            )
            ax_imb.set_ylim(-0.08, 1.05)
            ax_imb.xaxis.set_major_locator(MaxNLocator(4))
            ax_imb.set_xlabel(r"Disorder $W / J$")
            ax_imb.set_ylabel(r"Imbalance $\overline{\mathcal{I}}_\infty$")
            ax_imb.legend(frameon=False, loc="upper left", fontsize=legend_fs, handlelength=1.2)
            ax_imb.set_title(r"(c) Late-time memory", loc="left", fontsize=resolved.font_size_pt)

        if is_wide:
            ax_imb.set_box_aspect(1.0)

        # Use explicit margins instead of tight_layout because wide panels fix
        # square box aspects via set_box_aspect(1.0).
        if is_wide:
            fig.subplots_adjust(left=0.075, right=0.975, top=0.88, bottom=0.20, wspace=0.40)
        else:
            fig.subplots_adjust(left=0.21, right=0.96, top=0.95, bottom=0.08, hspace=0.50)

        stem = str(opts.get("stem", self.name))
        export_macros = bool(opts.get("export_tex_macros", True))

        qc_passed, qc_issues = inspect_figure(fig)

        pdf_path = out_dir / f"{stem}.pdf"
        svg_path = out_dir / f"{stem}.svg"
        png_path = out_dir / f"{stem}.png"
        fig.savefig(pdf_path, dpi=300)
        fig.savefig(svg_path, dpi=300)
        fig.savefig(png_path, dpi=300)
        plt.close(fig)

        # Export LaTeX macros from the representative (highest-W or single) run
        rep_run = loaded[-1][0]
        tex_path: Path | None = None
        if export_macros and rep_run.observables:
            tex_path = export_tex_macros(rep_run.observables, out_dir / f"{stem}_macros.tex")

        return FigureArtifact(
            pdf_path=pdf_path.resolve(),
            svg_path=svg_path.resolve(),
            preview_png=png_path.resolve(),
            tex_macros_path=tex_path.resolve() if tex_path is not None else None,
            qc_passed=qc_passed,
            qc_issues=qc_issues,
        )
