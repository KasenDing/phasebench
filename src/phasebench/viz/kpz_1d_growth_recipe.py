"""1:1 publication-grade FigureRecipe for 1D KPZ interface growth & Family-Vicsek scaling."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phasebench.core.contracts import FigureArtifact, JournalStyle, RunArtifact
from phasebench.core.storage import load_run_data
from phasebench.domains.statphys.kpz_1d_growth import (
    KPZ_ALPHA,
    KPZ_BETA,
    KPZ_Z,
    TW_GOE_SKEWNESS,
    exact_gaussian_pdf,
)
from phasebench.viz.macros import export_tex_macros
from phasebench.viz.qc import inspect_figure
from phasebench.viz.styles import apply_journal_style, mm_to_inches

_NAVY = "#162D4C"
_TEAL = "#0F766E"
_CRIMSON = "#9E2A2B"
_SLATE = "#475569"
_AMBER = "#B45309"


class KPZ1DFamilyVicsekRecipe:
    """Three-panel 1:1 figure: roughness/Family-Vicsek collapse, profiles/W_sat(L), and P(chi)."""

    name = "kpz_1d_family_vicsek"
    supported_domains = ("statphys",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("KPZ1DFamilyVicsekRecipe requires at least one RunArtifact.")
        opts = options or {}
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        resolved = apply_journal_style(style)

        loaded: list[tuple[RunArtifact, dict[str, np.ndarray]]] = []
        for run in runs:
            loaded.append((run, load_run_data(run.data_h5_path)))
        loaded.sort(key=lambda item: int(item[1]["L"]))

        is_wide = resolved.width_mm >= 130.0
        unique_sizes = sorted({int(d["L"]) for _, d in loaded})
        multi_size = len(unique_sizes) >= 2

        width_in = mm_to_inches(resolved.width_mm)
        height_in = float(opts.get("height_in", width_in * (0.37 if is_wide else 2.08)))

        if is_wide:
            fig, axes = plt.subplots(1, 3, figsize=(width_in, height_in), dpi=300)
        else:
            fig, axes = plt.subplots(3, 1, figsize=(width_in, height_in), dpi=300)
        ax_grow, ax_mid, ax_pdf = axes

        legend_fs = max(resolved.font_size_pt - 1.8, 5.5)
        palette = [_NAVY, _TEAL, _CRIMSON, _AMBER]

        # ------------------------------------------------------------------
        # Panel (a): W(t) power-law growth (single L) or Family-Vicsek collapse (multi L)
        # ------------------------------------------------------------------
        if not multi_size:
            _, d0 = loaded[0]
            times = np.asarray(d0["times"], dtype=np.float64)
            w_mean = np.asarray(d0["width_mean"], dtype=np.float64)
            w_err = np.asarray(d0["width_stderr"], dtype=np.float64)
            beta_val = float(d0["growth_exponent_beta"])
            fit_lo = int(d0["fit_t_min"])
            fit_hi = int(d0["fit_t_max"])

            ax_grow.fill_between(
                times,
                np.maximum(1.0e-3, w_mean - w_err),
                w_mean + w_err,
                color=_NAVY,
                alpha=0.18,
                linewidth=0.0,
            )
            ax_grow.loglog(
                times,
                w_mean,
                "-",
                lw=1.35,
                color=_NAVY,
                label=rf"RSOS ($\beta={beta_val:.2f}$)",
            )

            # Reference KPZ t^(1/3) guide anchored inside the fit window
            t_ref = np.geomspace(max(2.0, float(fit_lo)), float(fit_hi), 40)
            anchor_idx = int(np.argmin(np.abs(times - math.sqrt(float(fit_lo) * float(fit_hi)))))
            anchor_t = max(1.0, float(times[anchor_idx]))
            anchor_w = max(0.1, float(w_mean[anchor_idx]))
            kpz_guide = anchor_w * np.power(t_ref / anchor_t, KPZ_BETA) * 1.18
            ax_grow.loglog(t_ref, kpz_guide, "--", lw=1.1, color=_TEAL, label=r"KPZ $t^{1/3}$")

            ax_grow.set_xlabel(r"Sweeps $t$")
            ax_grow.set_ylabel(r"Roughness $W(t)$")
            ax_grow.legend(frameon=False, loc="lower right", fontsize=legend_fs, handlelength=1.2)
            ax_grow.set_title("(a) Kinetic roughening", loc="left", fontsize=resolved.font_size_pt)
        else:
            for c_idx, (_, d) in enumerate(loaded):
                col = palette[c_idx % len(palette)]
                size_l = float(d["L"])
                times = np.asarray(d["times"], dtype=np.float64)
                w_mean = np.asarray(d["width_mean"], dtype=np.float64)
                x_scaled = times / (size_l ** KPZ_Z)
                y_scaled = w_mean / (size_l ** KPZ_ALPHA)
                ax_grow.loglog(
                    x_scaled,
                    y_scaled,
                    "-",
                    lw=1.2,
                    color=col,
                    label=rf"$L={int(size_l)}$",
                )
            ax_grow.set_xlabel(r"Scaled time $t / L^{3/2}$")
            ax_grow.set_ylabel(r"$W(t, L) / L^{1/2}$")
            ax_grow.legend(frameon=False, loc="lower right", fontsize=legend_fs, handlelength=1.1)
            ax_grow.set_title("(a) Family-Vicsek", loc="left", fontsize=resolved.font_size_pt)

        if is_wide:
            ax_grow.set_box_aspect(1.0)

        # ------------------------------------------------------------------
        # Panel (b): Interface snapshots h(x, t) (single L) or W_sat(L) scaling (multi L)
        # ------------------------------------------------------------------
        if not multi_size:
            _, d0 = loaded[0]
            snaps = np.asarray(d0["sample_profiles_snapshots"], dtype=np.float64)
            snap_t = np.asarray(d0["snapshot_times"], dtype=np.float64)
            x_sites = np.arange(snaps.shape[1], dtype=np.float64)
            offset_step = max(2.0, float(np.std(snaps[-1])) * 2.4)
            for idx in range(snaps.shape[0]):
                col = palette[idx % len(palette)]
                ax_mid.plot(
                    x_sites,
                    snaps[idx] + idx * offset_step,
                    "-",
                    lw=1.0,
                    color=col,
                    label=rf"$t={int(snap_t[idx])}$",
                )
            ax_mid.set_xlim(0.0, float(snaps.shape[1] - 1))
            ax_mid.set_xlabel(r"Site $x$")
            ax_mid.set_ylabel(r"$h(x, t) - \bar{h}$ (offset)")
            ax_mid.legend(
                frameon=False,
                loc="upper right",
                ncol=2,
                columnspacing=0.6,
                fontsize=legend_fs,
                handlelength=1.0,
            )
            ax_mid.set_title("(b) Interface profiles", loc="left", fontsize=resolved.font_size_pt)
        else:
            l_vals = np.array([float(d["L"]) for _, d in loaded], dtype=np.float64)
            w_sat = np.array([float(d["saturation_width"]) for _, d in loaded], dtype=np.float64)
            w_err = np.array([float(d["saturation_width_stderr"]) for _, d in loaded], dtype=np.float64)

            ax_mid.errorbar(
                l_vals,
                w_sat,
                yerr=w_err,
                fmt="o",
                ms=3.6,
                color=_NAVY,
                ecolor=_NAVY,
                elinewidth=0.9,
                capsize=2.0,
                label=r"RSOS $W_{\mathrm{sat}}$",
            )
            l_grid = np.geomspace(float(np.min(l_vals)) * 0.9, float(np.max(l_vals)) * 1.1, 40)
            pref = float(np.mean(w_sat / np.power(l_vals, KPZ_ALPHA)))
            ax_mid.loglog(
                l_grid,
                pref * np.power(l_grid, KPZ_ALPHA),
                "--",
                lw=1.15,
                color=_TEAL,
                label=r"KPZ $L^{1/2}$",
            )
            ax_mid.set_xscale("log")
            ax_mid.set_yscale("log")
            ax_mid.set_xlabel(r"System size $L$")
            ax_mid.set_ylabel(r"Roughness $W_{\mathrm{sat}}$")
            ax_mid.legend(frameon=False, loc="lower right", fontsize=legend_fs, handlelength=1.2)
            ax_mid.set_title(r"(b) Scaling $W_{\mathrm{sat}}(L)$", loc="left", fontsize=resolved.font_size_pt)

        if is_wide:
            ax_mid.set_box_aspect(1.0)

        # ------------------------------------------------------------------
        # Panel (c): Standardized height fluctuation PDF P(chi) vs Gaussian
        # ------------------------------------------------------------------
        _, d_rep = loaded[-1]
        centers = np.asarray(d_rep["fluct_hist_centers"], dtype=np.float64)
        edges = np.asarray(d_rep["fluct_hist_edges"], dtype=np.float64)
        density = np.asarray(d_rep["fluct_hist_density"], dtype=np.float64)
        bin_w = float(edges[1] - edges[0])
        skew_val = float(d_rep["height_skewness"])

        z_grid = np.linspace(-3.8, 3.8, 160)
        ax_pdf.bar(
            centers,
            density,
            width=bin_w * 0.88,
            color=_CRIMSON,
            alpha=0.65,
            label=rf"KPZ ($S={skew_val:.2f}$)",
        )
        ax_pdf.plot(
            z_grid,
            exact_gaussian_pdf(z_grid),
            "--",
            lw=1.2,
            color=_SLATE,
            label=rf"Gauss ($S_{{\mathrm{{GOE}}}}={TW_GOE_SKEWNESS:.2f}$)",
        )
        ax_pdf.set_xlim(-3.8, 3.8)
        ax_pdf.set_ylim(0.0, max(0.50, float(np.max(density)) * 1.24))
        ax_pdf.set_xlabel(r"Rescaled height $\chi$")
        ax_pdf.set_ylabel(r"$P(\chi)$")
        ax_pdf.legend(frameon=False, loc="upper right", fontsize=legend_fs, handlelength=1.1)
        ax_pdf.set_title(r"(c) Fluctuation PDF", loc="left", fontsize=resolved.font_size_pt)

        if is_wide:
            ax_pdf.set_box_aspect(1.0)

        # Explicit margins avoid Matplotlib tight_layout warnings on square-aspect axes.
        if is_wide:
            fig.subplots_adjust(left=0.095, right=0.975, top=0.88, bottom=0.20, wspace=0.44)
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
