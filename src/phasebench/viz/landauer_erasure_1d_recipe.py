"""1:1 publication-grade FigureRecipe for 1D finite-time Landauer bit erasure."""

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
from phasebench.domains.thermo.landauer_erasure_1d import LN2
from phasebench.viz.macros import export_tex_macros
from phasebench.viz.qc import inspect_figure
from phasebench.viz.styles import apply_journal_style, mm_to_inches

_NAVY = "#162D4C"
_TEAL = "#0F766E"
_CRIMSON = "#9E2A2B"
_SLATE = "#475569"
_AMBER = "#B45309"


class LandauerErasure1DBoundRecipe:
    """Three-panel 1:1 figure: erasure work / potential, dissipation scaling, and bit collapse."""

    name = "landauer_erasure_1d_bound"
    supported_domains = ("thermo",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("LandauerErasure1DBoundRecipe requires at least one RunArtifact.")
        opts = options or {}
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        resolved = apply_journal_style(style)

        loaded: list[tuple[RunArtifact, dict[str, np.ndarray]]] = []
        for run in runs:
            loaded.append((run, load_run_data(run.data_h5_path)))
        loaded.sort(key=lambda item: float(item[1]["tau"]))

        is_wide = resolved.width_mm >= 130.0
        multi_run = len(loaded) >= 2

        width_in = mm_to_inches(resolved.width_mm)
        height_in = float(opts.get("height_in", width_in * (0.37 if is_wide else 2.08)))

        if is_wide:
            fig, axes = plt.subplots(1, 3, figsize=(width_in, height_in), dpi=300)
        else:
            fig, axes = plt.subplots(3, 1, figsize=(width_in, height_in), dpi=300)
        ax_work, ax_diss, ax_pdf = axes

        legend_fs = max(resolved.font_size_pt - 1.8, 5.5)

        # Representative run: longest tau (closest to quasi-static Landauer limit)
        rep_run, rep_data = loaded[-1]

        # ------------------------------------------------------------------
        # Panel (a): Potential stages (single) or <W>(tau) vs Landauer ln 2 (sweep)
        # ------------------------------------------------------------------
        if not multi_run:
            x_pot = np.asarray(rep_data["x_pot"], dtype=np.float64)
            u0 = np.asarray(rep_data["u_stage0"], dtype=np.float64)
            u1 = np.asarray(rep_data["u_stage1"], dtype=np.float64)
            u2 = np.asarray(rep_data["u_stage2"], dtype=np.float64)

            ax_work.plot(x_pot, u0, "-", lw=1.35, color=_NAVY, label=r"$s=0,1$")
            ax_work.plot(x_pot, u1, "--", lw=1.25, color=_TEAL, label=r"$s=1/3$")
            ax_work.plot(x_pot, u2, ":", lw=1.3, color=_CRIMSON, label=r"$s=2/3$")
            u_top = min(float(np.max(u0)), 18.0)
            u_bot = float(min(np.min(u0), np.min(u1), np.min(u2))) - 1.0
            ax_work.set_xlim(-1.75, 1.75)
            ax_work.set_ylim(u_bot, u_top)
            ax_work.xaxis.set_major_locator(MaxNLocator(4))
            ax_work.set_xlabel(r"Coordinate $x$")
            ax_work.set_ylabel(r"Potential $U / k_B T$")
            ax_work.legend(frameon=False, loc="upper center", fontsize=legend_fs, handlelength=1.15)
            ax_work.set_title("(a) Erasure protocol", loc="left", fontsize=resolved.font_size_pt)
        else:
            taus = np.array([float(d["tau"]) for _, d in loaded], dtype=np.float64)
            w_vals = np.array([float(d["mean_work"]) for _, d in loaded], dtype=np.float64)
            w_errs = np.array([float(d["mean_work_stderr"]) for _, d in loaded], dtype=np.float64)

            ax_work.axhline(LN2, color=_CRIMSON, lw=1.05, ls="--", label=r"Landauer $\ln 2$")
            ax_work.errorbar(
                taus,
                w_vals,
                yerr=w_errs,
                fmt="-o",
                ms=3.2,
                lw=1.25,
                color=_NAVY,
                ecolor=_NAVY,
                elinewidth=0.9,
                capsize=2.0,
                label=r"$\langle W \rangle(\tau)$",
            )
            ax_work.set_xscale("log")
            ax_work.set_ylim(0.0, max(float(np.max(w_vals)) * 1.18, 1.5))
            ax_work.set_xlabel(r"Duration $\tau$")
            ax_work.set_ylabel(r"Work $\langle W \rangle / k_B T$")
            ax_work.legend(frameon=False, loc="upper right", fontsize=legend_fs, handlelength=1.15)
            ax_work.set_title("(a) Landauer bound", loc="left", fontsize=resolved.font_size_pt)

        if is_wide:
            ax_work.set_box_aspect(1.0)

        # ------------------------------------------------------------------
        # Panel (b): Work PDF P(W) (single) or excess dissipation Sigma_ex(tau) (sweep)
        # ------------------------------------------------------------------
        if not multi_run:
            w_c = np.asarray(rep_data["w_hist_centers"], dtype=np.float64)
            w_e = np.asarray(rep_data["w_hist_edges"], dtype=np.float64)
            w_d = np.asarray(rep_data["w_hist_density"], dtype=np.float64)
            mw = float(rep_data["mean_work"])
            bin_w = float(w_e[1] - w_e[0])

            ax_diss.bar(w_c, w_d, width=bin_w * 0.88, color=_TEAL, alpha=0.68, label=r"$P(W)$")
            ax_diss.axvline(LN2, color=_CRIMSON, lw=1.1, ls="--", label=r"$\ln 2$")
            ax_diss.axvline(mw, color=_NAVY, lw=1.2, ls="-", label=rf"$\langle W\rangle={mw:.2f}$")
            ax_diss.xaxis.set_major_locator(MaxNLocator(4))
            ax_diss.set_xlabel(r"Work $W / k_B T$")
            ax_diss.set_ylabel(r"Density $P(W)$")
            ax_diss.legend(frameon=False, loc="upper right", fontsize=legend_fs, handlelength=1.1)
            ax_diss.set_title("(b) Work distribution", loc="left", fontsize=resolved.font_size_pt)
        else:
            taus = np.array([float(d["tau"]) for _, d in loaded], dtype=np.float64)
            ex_vals = np.array([max(float(d["excess_dissipation"]), 1e-4) for _, d in loaded], dtype=np.float64)
            ex_errs = np.array([float(d["excess_dissipation_stderr"]) for _, d in loaded], dtype=np.float64)

            ax_diss.errorbar(
                taus,
                ex_vals,
                yerr=np.minimum(ex_errs, 0.8 * ex_vals),
                fmt="-s",
                ms=3.2,
                lw=1.25,
                color=_TEAL,
                ecolor=_TEAL,
                elinewidth=0.9,
                capsize=2.0,
                label=r"$\Sigma_{\mathrm{ex}}(\tau)$",
            )
            t_ref = np.geomspace(float(taus[0]), float(taus[-1]), 60)
            c_ref = float(ex_vals[0] * taus[0])
            ax_diss.loglog(t_ref, c_ref / t_ref, "--", lw=1.0, color=_CRIMSON, label=r"$\propto \tau^{-1}$")
            ax_diss.set_xscale("log")
            ax_diss.set_yscale("log")
            ax_diss.set_xlabel(r"Duration $\tau$")
            ax_diss.set_ylabel(r"Excess $\Sigma_{\mathrm{ex}} / k_B T$")
            ax_diss.legend(frameon=False, loc="lower left", fontsize=legend_fs, handlelength=1.15)
            ax_diss.set_title(r"(b) $1/\tau$ dissipation", loc="left", fontsize=resolved.font_size_pt)

        if is_wide:
            ax_diss.set_box_aspect(1.0)

        # ------------------------------------------------------------------
        # Panel (c): Initial (50/50) vs final erased spatial distribution P(x)
        # ------------------------------------------------------------------
        xc = np.asarray(rep_data["x_hist_centers"], dtype=np.float64)
        p0 = np.asarray(rep_data["x0_hist_density"], dtype=np.float64)
        pf = np.asarray(rep_data["xf_hist_density"], dtype=np.float64)
        fid = float(rep_data["fidelity"])

        ax_pdf.fill_between(xc, 0.0, p0, color=_SLATE, alpha=0.22, linewidth=0.0)
        ax_pdf.plot(xc, p0, "--", lw=1.15, color=_SLATE, label=r"$t=0$ (bit 0/1)")
        ax_pdf.fill_between(xc, 0.0, pf, color=_NAVY, alpha=0.24, linewidth=0.0)
        ax_pdf.plot(xc, pf, "-", lw=1.35, color=_NAVY, label=rf"$t=\tau$ ($p_R={fid:.3f}$)")
        ax_pdf.axvline(0.0, color=_CRIMSON, lw=0.85, ls=":")
        ax_pdf.set_xlim(-1.8, 1.8)
        ax_pdf.set_ylim(0.0, max(float(np.max(pf)), float(np.max(p0))) * 1.22)
        ax_pdf.xaxis.set_major_locator(MaxNLocator(4))
        ax_pdf.set_xlabel(r"Coordinate $x$")
        ax_pdf.set_ylabel(r"Probability $P(x)$")
        ax_pdf.legend(frameon=False, loc="upper left", fontsize=legend_fs, handlelength=1.1)
        ax_pdf.set_title("(c) Bit-state erasure", loc="left", fontsize=resolved.font_size_pt)

        if is_wide:
            ax_pdf.set_box_aspect(1.0)

        if is_wide:
            fig.subplots_adjust(left=0.095, right=0.975, top=0.88, bottom=0.20, wspace=0.45)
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
