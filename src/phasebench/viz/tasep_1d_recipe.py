"""1:1 publication-grade FigureRecipe for 1D open-boundary TASEP (DEHP phase diagram)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

from phasebench.core.contracts import FigureArtifact, JournalStyle, RunArtifact
from phasebench.core.storage import load_run_data
from phasebench.domains.statphys.tasep_1d import dehp_exact_finite_size, dehp_thermodynamic_phase
from phasebench.viz.macros import export_tex_macros
from phasebench.viz.qc import inspect_figure
from phasebench.viz.styles import apply_journal_style, mm_to_inches

_NAVY = "#162D4C"
_TEAL = "#0F766E"
_CRIMSON = "#9E2A2B"
_SLATE = "#475569"
_AMBER = "#B45309"
_PHASE_CMAP = LinearSegmentedColormap.from_list(
    "tasep_current_soft",
    ["#F8FAFC", "#E0F2FE", "#99D5CF", "#4F959D"],
)
_KYMO_CMAP = ListedColormap(["#F8FAFC", _NAVY])


class TASEP1DPhaseDiagramRecipe:
    """Three-panel 1:1 figure: DEHP (alpha, beta) phase diagram, density profile, and kymograph/current."""

    name = "tasep_1d_phase_diagram"

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("TASEP1DPhaseDiagramRecipe requires at least one RunArtifact.")
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        apply_journal_style(style)

        loaded = []
        for run in runs:
            d = load_run_data(run.data_h5_path)
            loaded.append((run, d))

        loaded.sort(key=lambda item: (float(item[1]["alpha"]), float(item[1]["beta"])))
        is_wide = style.width_mm >= 130.0
        multi_run = len(loaded) >= 2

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
        ax_phase, ax_rho, ax_right = axes

        # ------------------------------------------------------------------
        # Panel (a): Exact DEHP (alpha, beta) phase diagram + run markers
        # ------------------------------------------------------------------
        grid_n = 120
        a_grid = np.linspace(0.01, 1.0, grid_n)
        b_grid = np.linspace(0.01, 1.0, grid_n)
        AA, BB = np.meshgrid(a_grid, b_grid)
        J_map = np.where(
            (AA >= 0.5) & (BB >= 0.5),
            0.25,
            np.where(AA < BB, AA * (1.0 - AA), BB * (1.0 - BB)),
        )
        ax_phase.contourf(
            AA,
            BB,
            J_map,
            levels=np.linspace(0.0, 0.25, 11),
            cmap=_PHASE_CMAP,
            alpha=0.88,
        )
        # Phase boundaries
        ax_phase.plot([0.5, 0.5], [0.5, 1.0], color=_SLATE, lw=1.0, ls="-")
        ax_phase.plot([0.5, 1.0], [0.5, 0.5], color=_SLATE, lw=1.0, ls="-")
        ax_phase.plot([0.0, 0.5], [0.0, 0.5], color=_CRIMSON, lw=1.2, ls="--")

        fs_lbl = max(style.font_size_pt - 1.0, 6.5)
        ax_phase.text(0.18, 0.78, "LD", color=_NAVY, fontsize=fs_lbl, fontweight="bold", ha="center", va="center")
        ax_phase.text(0.78, 0.18, "HD", color=_NAVY, fontsize=fs_lbl, fontweight="bold", ha="center", va="center")
        ax_phase.text(0.75, 0.75, "MC", color=_NAVY, fontsize=fs_lbl, fontweight="bold", ha="center", va="center")

        alphas = [float(d["alpha"]) for _, d in loaded]
        betas = [float(d["beta"]) for _, d in loaded]
        ax_phase.scatter(
            alphas,
            betas,
            s=28 if is_wide else 24,
            color=_NAVY,
            edgecolors="#FFFFFF",
            linewidths=0.8,
            zorder=5,
        )
        ax_phase.set_xlim(0.0, 1.0)
        ax_phase.set_ylim(0.0, 1.0)
        ax_phase.set_xticks([0.0, 0.5, 1.0])
        ax_phase.set_yticks([0.0, 0.5, 1.0])
        ax_phase.set_xlabel(r"$\alpha$")
        ax_phase.set_ylabel(r"$\beta$")
        ax_phase.set_box_aspect(1.0)
        ax_phase.set_title("(a) DEHP phase diagram", loc="left", fontsize=style.font_size_pt)

        # ------------------------------------------------------------------
        # Panel (b): Spatial density profile rho(x/L) vs exact finite-L DEHP
        # ------------------------------------------------------------------
        palette = [_NAVY, _TEAL, _CRIMSON, _AMBER]
        if not multi_run:
            _, d0 = loaded[0]
            x_norm = np.asarray(d0["x_norm"], dtype=np.float64)
            rho = np.asarray(d0["density_profile"], dtype=np.float64)
            rho_err = np.asarray(d0["density_profile_stderr"], dtype=np.float64)
            rho_ex = np.asarray(d0["exact_density_profile"], dtype=np.float64)

            ax_rho.fill_between(
                x_norm,
                np.clip(rho - rho_err, 0.0, 1.0),
                np.clip(rho + rho_err, 0.0, 1.0),
                color=_TEAL,
                alpha=0.22,
                linewidth=0.0,
            )
            ax_rho.plot(
                x_norm,
                rho,
                "o",
                ms=2.8,
                color=_NAVY,
                label="KMC",
            )
            ax_rho.plot(
                x_norm,
                rho_ex,
                "-",
                lw=1.3,
                color=_CRIMSON,
                label="DEHP exact",
            )
            ax_rho.legend(frameon=False, loc="upper left", fontsize=max(style.font_size_pt - 1.5, 6.0))
        else:
            step_idx = np.linspace(0, len(loaded) - 1, min(4, len(loaded)), dtype=int)
            for c_idx, r_idx in enumerate(step_idx):
                _, d = loaded[r_idx]
                col = palette[c_idx % len(palette)]
                x_norm = np.asarray(d["x_norm"], dtype=np.float64)
                rho = np.asarray(d["density_profile"], dtype=np.float64)
                rho_ex = np.asarray(d["exact_density_profile"], dtype=np.float64)
                a_val = float(d["alpha"])
                ax_rho.plot(x_norm, rho, "o", ms=2.2, color=col, alpha=0.85, label=rf"$\alpha={a_val:.2f}$")
                ax_rho.plot(x_norm, rho_ex, "--", lw=1.0, color=col)
            ax_rho.legend(
                frameon=False,
                loc="upper center",
                ncol=2,
                columnspacing=0.9,
                fontsize=max(style.font_size_pt - 2.0, 5.5),
                handlelength=1.2,
                handletextpad=0.4,
            )

        ax_rho.set_xlim(0.0, 1.0)
        ax_rho.set_ylim(0.0, 1.08 if multi_run else 1.0)
        ax_rho.set_xticks([0.0, 0.5, 1.0])
        ax_rho.set_yticks([0.0, 0.5, 1.0])
        ax_rho.set_xlabel(r"$x / L$")
        ax_rho.set_ylabel(r"$\rho(x)$")
        if is_wide:
            ax_rho.set_box_aspect(1.0)
        ax_rho.set_title(r"(b) Density profile", loc="left", fontsize=style.font_size_pt)

        # ------------------------------------------------------------------
        # Panel (c): Space-time kymograph (single run) or J(alpha) sweep (multi-run)
        # ------------------------------------------------------------------
        if not multi_run:
            _, d0 = loaded[0]
            kymo = np.asarray(d0["kymograph"], dtype=np.int8)
            j_sim = float(d0["current_mean"])
            j_ex = float(d0["exact_current"])
            ax_right.imshow(
                kymo,
                cmap=_KYMO_CMAP,
                aspect="auto",
                origin="lower",
                interpolation="nearest",
                extent=[0.0, 1.0, 0.0, float(kymo.shape[0])],
                vmin=0,
                vmax=1,
            )
            ax_right.set_xticks([0.0, 0.5, 1.0])
            ax_right.set_xlabel(r"$x / L$")
            ax_right.set_ylabel(r"$t$ (MCS)")
            if is_wide:
                ax_right.set_box_aspect(1.0)
            ax_right.set_title(
                rf"(c) Worldlines ($J={j_sim:.3f}$, exact ${j_ex:.3f}$)",
                loc="left",
                fontsize=max(style.font_size_pt - 0.5, 6.5),
            )
        else:
            L_ref = int(loaded[0][1]["L"])
            beta_ref = float(loaded[0][1]["beta"])
            a_dense = np.linspace(0.05, 0.95, 40)
            j_dehp_curve = [dehp_exact_finite_size(L_ref, float(a), beta_ref)[0] for a in a_dense]
            j_inf_curve = [dehp_thermodynamic_phase(float(a), beta_ref)[1] for a in a_dense]

            j_sims = [float(d["current_mean"]) for _, d in loaded]
            j_errs = [float(d["current_stderr"]) for _, d in loaded]
            ax_right.plot(a_dense, j_inf_curve, ":", lw=1.0, color=_SLATE, label=r"$J_\infty$")
            ax_right.plot(a_dense, j_dehp_curve, "-", lw=1.2, color=_CRIMSON, label=rf"DEHP ($L={L_ref}$)")
            ax_right.errorbar(
                alphas,
                j_sims,
                yerr=j_errs,
                fmt="o",
                ms=3.2,
                color=_NAVY,
                ecolor=_NAVY,
                elinewidth=0.9,
                capsize=2.0,
                label="KMC",
            )
            ax_right.set_xlim(0.0, 1.0)
            ax_right.set_ylim(0.0, 0.30)
            ax_right.set_xticks([0.0, 0.5, 1.0])
            ax_right.set_xlabel(r"$\alpha$")
            ax_right.set_ylabel(r"Current $J$")
            ax_right.legend(
                frameon=False,
                loc="lower right",
                fontsize=max(style.font_size_pt - 1.5, 6.0),
            )
            if is_wide:
                ax_right.set_box_aspect(1.0)
            ax_right.set_title(r"(c) Steady-state current", loc="left", fontsize=style.font_size_pt)

        # Use explicit margins instead of tight_layout because panel (a) (and
        # all panels in wide mode) fix square box aspects via set_box_aspect.
        if is_wide:
            fig.subplots_adjust(left=0.07, right=0.955, top=0.88, bottom=0.20, wspace=0.36)
        else:
            fig.subplots_adjust(left=0.20, right=0.96, top=0.95, bottom=0.08, hspace=0.48)

        stem = out_dir / self.name
        pdf_path = stem.with_suffix(".pdf")
        svg_path = stem.with_suffix(".svg")
        png_path = stem.with_suffix(".png")
        fig.savefig(pdf_path, dpi=300)
        fig.savefig(svg_path, dpi=300)
        fig.savefig(png_path, dpi=300)

        qc_passed, qc_issues = inspect_figure(fig)
        plt.close(fig)

        # Export LaTeX macros from the primary run
        primary_run = loaded[0][0]
        tex_path = out_dir / f"{self.name}_macros.tex"
        export_tex_macros(primary_run.observables, tex_path)

        return FigureArtifact(
            pdf_path=pdf_path,
            svg_path=svg_path,
            preview_png=png_path,
            tex_macros_path=tex_path,
            qc_passed=qc_passed,
            qc_issues=qc_issues,
        )
