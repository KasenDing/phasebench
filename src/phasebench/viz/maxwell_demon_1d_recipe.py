"""1:1 publication-grade FigureRecipe for 1D Brownian Maxwell's demon (Sagawa-Ueda 2010)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np

from phasebench.core.contracts import FigureArtifact, JournalStyle, RunArtifact
from phasebench.core.storage import load_run_data
from phasebench.domains.thermo.maxwell_demon_1d import (
    sagawa_ueda_exact_efficacy,
    sagawa_ueda_exact_mutual_info,
    sagawa_ueda_exact_work,
)
from phasebench.viz.macros import export_tex_macros
from phasebench.viz.qc import inspect_figure
from phasebench.viz.styles import apply_journal_style, mm_to_inches

_NAVY = "#162D4C"
_TEAL = "#0F766E"
_CRIMSON = "#9E2A2B"
_SLATE = "#475569"


class MaxwellDemon1DInfoEngineRecipe:
    """Three-panel 1:1 figure: work PDF, generalized second law, and Sagawa-Ueda GJE vs efficacy."""

    name = "maxwell_demon_1d_info_engine"

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("MaxwellDemon1DInfoEngineRecipe requires at least one RunArtifact.")
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        apply_journal_style(style)

        loaded = []
        for run in runs:
            d = load_run_data(run.data_h5_path)
            loaded.append((run, d))

        is_wide = style.width_mm >= 130.0
        multi_run = len(loaded) >= 2
        if multi_run:
            # Determine whether sweep varies error_rate or trap_shift
            eps_vals = [float(d["error_rate"]) for _, d in loaded]
            dl_vals = [float(d["trap_shift"]) for _, d in loaded]
            sweep_by_eps = (max(eps_vals) - min(eps_vals)) >= (max(dl_vals) - min(dl_vals))
            if sweep_by_eps:
                loaded.sort(key=lambda item: float(item[1]["error_rate"]))
            else:
                loaded.sort(key=lambda item: float(item[1]["trap_shift"]))
        else:
            sweep_by_eps = False

        width_in = mm_to_inches(style.width_mm)
        height_in = width_in * (0.37 if is_wide else 2.05)

        if is_wide:
            fig, axes = plt.subplots(
                1,
                3,
                figsize=(width_in, height_in),
                gridspec_kw={"wspace": 0.36},
            )
        else:
            fig, axes = plt.subplots(
                3,
                1,
                figsize=(width_in, height_in),
                gridspec_kw={"hspace": 0.48},
            )
        ax_pdf, ax_gsl, ax_gje = axes

        # Pick representative run for Panel (a) (first non-zero error run if available, else first)
        rep_run, d0 = loaded[0]
        if multi_run:
            for cand_run, cand_d in loaded:
                if 0.01 < float(cand_d["error_rate"]) < 0.4:
                    rep_run, d0 = cand_run, cand_d
                    break

        k0 = float(d0["stiffness"])
        t0 = float(d0["temperature"])
        dl0 = float(d0["trap_shift"])
        eps0 = float(d0["error_rate"])

        # ------------------------------------------------------------------
        # Panel (a): Extracted work distribution P(W_ext) split by outcome
        # ------------------------------------------------------------------
        centers = np.asarray(d0["hist_centers"], dtype=np.float64)
        edges = np.asarray(d0["hist_edges"], dtype=np.float64)
        bin_w = float(edges[1] - edges[0])
        pdf_ok = np.asarray(d0["pdf_correct"], dtype=np.float64)
        pdf_err = np.asarray(d0["pdf_error"], dtype=np.float64)
        w_mean0 = float(d0["work_mean"])
        ti_bound0 = t0 * float(d0["mutual_info_mean"])

        ax_pdf.bar(
            centers,
            pdf_ok,
            width=bin_w * 0.92,
            color=_NAVY,
            alpha=0.78,
            label="Correct",
        )
        if float(np.max(pdf_err)) > 0.0:
            ax_pdf.bar(
                centers,
                pdf_err,
                bottom=pdf_ok,
                width=bin_w * 0.92,
                color=_CRIMSON,
                alpha=0.72,
                label="Error",
            )
        ax_pdf.axvline(w_mean0, color=_TEAL, lw=1.2, ls="-", label=r"$\langle W_{\mathrm{ext}}\rangle$")
        ax_pdf.axvline(ti_bound0, color=_CRIMSON, lw=1.1, ls="--", label=r"$k_B T\langle I\rangle$")
        ax_pdf.set_xlabel(r"$W_{\mathrm{ext}}\ (k_B T)$")
        ax_pdf.set_ylabel(r"$P(W_{\mathrm{ext}})$")
        ax_pdf.legend(
            frameon=False,
            loc="upper left",
            fontsize=max(style.font_size_pt - 2.0, 5.5),
            handlelength=1.2,
        )
        if is_wide:
            ax_pdf.set_box_aspect(1.0)
        ax_pdf.set_title("(a) Extracted work PDF", loc="left", fontsize=style.font_size_pt)

        # ------------------------------------------------------------------
        # Panel (b): Generalized second law <W_ext> <= k_B T <I>
        # ------------------------------------------------------------------
        if multi_run and sweep_by_eps:
            eps_dense = np.linspace(0.0, 0.5, 80)
            w_curve = [sagawa_ueda_exact_work(k0, t0, dl0, float(e)) for e in eps_dense]
            ti_curve = [t0 * sagawa_ueda_exact_mutual_info(float(e)) for e in eps_dense]
            eps_pts = [float(d["error_rate"]) for _, d in loaded]
            w_pts = [float(d["work_mean"]) for _, d in loaded]
            w_errs = [float(d["work_stderr"]) for _, d in loaded]

            ax_gsl.fill_between(eps_dense, w_curve, ti_curve, color=_TEAL, alpha=0.12, lw=0.0)
            ax_gsl.plot(eps_dense, ti_curve, "--", lw=1.2, color=_CRIMSON, label=r"$k_B T\langle I\rangle$")
            ax_gsl.plot(eps_dense, w_curve, "-", lw=1.2, color=_TEAL, label="Exact")
            ax_gsl.errorbar(
                eps_pts,
                w_pts,
                yerr=w_errs,
                fmt="o",
                ms=3.0,
                color=_NAVY,
                ecolor=_NAVY,
                elinewidth=0.9,
                capsize=2.0,
                label="Langevin",
            )
            ax_gsl.axhline(0.0, color=_SLATE, lw=0.7, ls=":")
            ax_gsl.set_xlim(0.0, 0.5)
            ax_gsl.set_xticks([0.0, 0.25, 0.5])
            ax_gsl.set_xlabel(r"Error rate $\varepsilon$")
            ax_gsl.set_ylabel(r"$W_{\mathrm{ext}},\,k_B T\langle I\rangle$")
        else:
            sigma0 = float(np.sqrt(t0 / k0))
            dl_max = max(2.0 * sigma0, dl0 * 1.4, 1.5)
            dl_dense = np.linspace(0.0, dl_max, 80)
            w_curve = [sagawa_ueda_exact_work(k0, t0, float(x), eps0) for x in dl_dense]
            ti_val = t0 * sagawa_ueda_exact_mutual_info(eps0)

            ax_gsl.axhline(ti_val, color=_CRIMSON, lw=1.2, ls="--", label=r"$k_B T\langle I\rangle$")
            ax_gsl.plot(dl_dense, w_curve, "-", lw=1.2, color=_TEAL, label="Exact")
            dl_pts = [float(d["trap_shift"]) for _, d in loaded]
            w_pts = [float(d["work_mean"]) for _, d in loaded]
            w_errs = [float(d["work_stderr"]) for _, d in loaded]
            ax_gsl.errorbar(
                dl_pts,
                w_pts,
                yerr=w_errs,
                fmt="o",
                ms=3.2,
                color=_NAVY,
                ecolor=_NAVY,
                elinewidth=0.9,
                capsize=2.0,
                label="Langevin",
            )
            ax_gsl.axhline(0.0, color=_SLATE, lw=0.7, ls=":")
            ax_gsl.set_xlim(0.0, dl_max)
            ax_gsl.set_xlabel(r"Trap shift $\Delta\lambda$")
            ax_gsl.set_ylabel(r"$W_{\mathrm{ext}},\,k_B T\langle I\rangle$")

        ax_gsl.legend(
            frameon=False,
            loc="upper right",
            fontsize=max(style.font_size_pt - 2.0, 5.5),
            handlelength=1.2,
        )
        if is_wide:
            ax_gsl.set_box_aspect(1.0)
        ax_gsl.set_title("(b) Generalized 2nd law", loc="left", fontsize=style.font_size_pt)

        # ------------------------------------------------------------------
        # Panel (c): Sagawa-Ueda GJE <exp(-beta W - I)> = 1 vs efficacy gamma
        # ------------------------------------------------------------------
        if multi_run and sweep_by_eps:
            eps_dense = np.linspace(0.0, 0.5, 80)
            gam_curve = [sagawa_ueda_exact_efficacy(k0, t0, dl0, float(e)) for e in eps_dense]
            eps_pts = [float(d["error_rate"]) for _, d in loaded]
            gam_pts = [float(d["efficacy_sim"]) for _, d in loaded]
            gam_errs = [float(d["efficacy_stderr"]) for _, d in loaded]
            gje_pts = [float(d["gje_sim"]) for _, d in loaded]
            gje_errs = [float(d["gje_stderr"]) for _, d in loaded]

            ax_gje.axhline(1.0, color=_SLATE, lw=0.9, ls=":")
            ax_gje.plot(eps_dense, gam_curve, "-", lw=1.1, color=_CRIMSON, label=r"$\gamma_{\mathrm{exact}}$")
            ax_gje.errorbar(
                eps_pts,
                gam_pts,
                yerr=gam_errs,
                fmt="s",
                ms=3.0,
                color=_CRIMSON,
                ecolor=_CRIMSON,
                elinewidth=0.9,
                capsize=2.0,
                label=r"$\langle e^{-\beta W}\rangle$",
            )
            ax_gje.errorbar(
                eps_pts,
                gje_pts,
                yerr=gje_errs,
                fmt="o",
                ms=3.0,
                color=_NAVY,
                ecolor=_NAVY,
                elinewidth=0.9,
                capsize=2.0,
                label=r"$\langle e^{-\beta W - I}\rangle$",
            )
            ax_gje.set_xlim(0.0, 0.5)
            ax_gje.set_xticks([0.0, 0.25, 0.5])
            ax_gje.set_xlabel(r"Error rate $\varepsilon$")
            ax_gje.set_ylabel("Fluctuation average")
        else:
            prefix_ns = np.asarray(d0["prefix_ns"], dtype=np.float64)
            cum_naive = np.asarray(d0["cum_naive"], dtype=np.float64)
            cum_gje = np.asarray(d0["cum_gje"], dtype=np.float64)
            gam_ex = float(d0["efficacy_exact"])

            ax_gje.axhline(1.0, color=_SLATE, lw=0.9, ls=":")
            ax_gje.axhline(gam_ex, color=_CRIMSON, lw=0.9, ls="--")
            ax_gje.semilogx(
                prefix_ns,
                cum_naive,
                "-",
                lw=1.3,
                color=_CRIMSON,
                label=r"$\langle e^{-\beta W}\rangle$",
            )
            ax_gje.semilogx(
                prefix_ns,
                cum_gje,
                "-",
                lw=1.3,
                color=_NAVY,
                label=r"$\langle e^{-\beta W - I}\rangle$",
            )
            ax_gje.set_xlabel(r"Trajectories $N$")
            ax_gje.set_ylabel("Fluctuation average")

        ax_gje.legend(
            frameon=False,
            loc="upper right" if (multi_run and sweep_by_eps) else "center right",
            fontsize=max(style.font_size_pt - 2.0, 5.5),
            handlelength=1.2,
        )
        if is_wide:
            ax_gje.set_box_aspect(1.0)
        ax_gje.set_title("(c) Sagawa-Ueda GJE", loc="left", fontsize=style.font_size_pt)

        # Use explicit margins instead of tight_layout because wide panels fix
        # square box aspects (set_box_aspect(1.0)), which tight_layout warns on.
        if is_wide:
            fig.subplots_adjust(left=0.08, right=0.985, top=0.88, bottom=0.20, wspace=0.40)
        else:
            fig.subplots_adjust(left=0.22, right=0.96, top=0.95, bottom=0.08, hspace=0.52)

        stem = out_dir / self.name
        pdf_path = stem.with_suffix(".pdf")
        svg_path = stem.with_suffix(".svg")
        png_path = stem.with_suffix(".png")
        fig.savefig(pdf_path, dpi=300)
        fig.savefig(svg_path, dpi=300)
        fig.savefig(png_path, dpi=300)

        qc_passed, qc_issues = inspect_figure(fig)
        plt.close(fig)

        tex_path = out_dir / f"{self.name}_macros.tex"
        export_tex_macros(rep_run.observables, tex_path)

        return FigureArtifact(
            pdf_path=pdf_path,
            svg_path=svg_path,
            preview_png=png_path,
            tex_macros_path=tex_path,
            qc_passed=qc_passed,
            qc_issues=qc_issues,
        )
