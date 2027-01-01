"""1:1 publication-grade FigureRecipe for 1+1D Directed Percolation absorbing-state transition."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from phasebench.core.contracts import FigureArtifact, JournalStyle, RunArtifact
from phasebench.core.storage import load_run_data
from phasebench.domains.statphys.directed_percolation_1d import (
    DP_1D_DELTA,
    exact_dp_mean_field_density,
)
from phasebench.viz.macros import export_tex_macros
from phasebench.viz.qc import inspect_figure
from phasebench.viz.styles import apply_journal_style, mm_to_inches

_NAVY = "#162D4C"
_TEAL = "#0F766E"
_CRIMSON = "#9E2A2B"
_SLATE = "#475569"
_AMBER = "#B45309"


class DirectedPercolation1DScalingRecipe:
    """Three-panel 1:1 figure: density scaling / phase transition, survival, and 1+1D cluster."""

    name = "directed_percolation_1d_scaling"
    supported_domains = ("statphys",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("DirectedPercolation1DScalingRecipe requires at least one RunArtifact.")
        opts = options or {}
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        resolved = apply_journal_style(style)

        loaded: list[tuple[RunArtifact, dict[str, np.ndarray]]] = []
        for run in runs:
            loaded.append((run, load_run_data(run.data_h5_path)))
        loaded.sort(key=lambda item: float(item[1]["p"]))

        is_wide = resolved.width_mm >= 130.0
        multi_run = len(loaded) >= 2

        width_in = mm_to_inches(resolved.width_mm)
        height_in = float(opts.get("height_in", width_in * (0.37 if is_wide else 2.08)))

        if is_wide:
            fig, axes = plt.subplots(1, 3, figsize=(width_in, height_in), dpi=300)
        else:
            fig, axes = plt.subplots(3, 1, figsize=(width_in, height_in), dpi=300)
        ax_ord, ax_dyn, ax_kymo = axes

        legend_fs = max(resolved.font_size_pt - 1.8, 5.5)
        palette = [_SLATE, _TEAL, _NAVY, _CRIMSON, _AMBER]

        # Representative run closest to p_c for kymograph and LaTeX macro export
        rep_run, rep_data = min(
            loaded, key=lambda item: abs(float(item[1]["p"]) - float(item[1]["p_c"]))
        )
        p_c = float(rep_data["p_c"])
        mode = "bond" if int(rep_data["mode_code"]) == 0 else "site"

        # ------------------------------------------------------------------
        # Panel (a): Log-log rho(t) (single) or stationary rho_inf(p) vs p (sweep)
        # ------------------------------------------------------------------
        if not multi_run:
            times = np.asarray(rep_data["times"], dtype=np.float64)
            rho = np.asarray(rep_data["rho_mean"], dtype=np.float64)
            err = np.asarray(rep_data["rho_stderr"], dtype=np.float64)
            p0 = float(rep_data["p"])
            delta_eff = float(rep_data["delta_eff"])

            mask = (times >= 1.0) & (rho > 1e-6)
            t_m = times[mask]
            r_m = rho[mask]
            e_m = err[mask]

            ax_ord.fill_between(
                t_m,
                np.maximum(1e-5, r_m - e_m),
                r_m + e_m,
                color=_TEAL,
                alpha=0.22,
                linewidth=0.0,
            )
            ax_ord.loglog(t_m, r_m, "-", lw=1.35, color=_NAVY, label=rf"$p={p0:.3f}$")
            if len(t_m) >= 2:
                t_anchor = t_m[min(4, len(t_m) - 1)]
                r_anchor = r_m[min(4, len(t_m) - 1)]
                ref = r_anchor * (t_m / t_anchor) ** (-DP_1D_DELTA)
                ax_ord.loglog(
                    t_m,
                    ref,
                    "--",
                    lw=1.05,
                    color=_CRIMSON,
                    label=rf"$t^{{-\delta}}$ ($\delta_{{\mathrm{{eff}}}}={delta_eff:.2f}$)",
                )
            ax_ord.set_xlabel(r"Time $t$")
            ax_ord.set_ylabel(r"Active density $\rho(t)$")
            ax_ord.legend(frameon=False, loc="lower left", fontsize=legend_fs, handlelength=1.15)
            ax_ord.set_title("(a) Critical decay", loc="left", fontsize=resolved.font_size_pt)
        else:
            p_vals = np.array([float(d["p"]) for _, d in loaded], dtype=np.float64)
            r_vals = np.array([float(d["rho_inf"]) for _, d in loaded], dtype=np.float64)
            r_errs = np.array([float(d["rho_inf_stderr"]) for _, d in loaded], dtype=np.float64)

            p_dense = np.linspace(max(0.45, float(p_vals[0]) - 0.03), min(0.95, float(p_vals[-1]) + 0.03), 120)
            mf_curve = np.array([exact_dp_mean_field_density(float(pv), mode=mode) for pv in p_dense])

            ax_ord.plot(p_dense, mf_curve, "--", lw=1.0, color=_SLATE, label=r"$\rho_{\mathrm{MF}}(p)$")
            ax_ord.axvline(p_c, color=_CRIMSON, lw=0.95, ls=":", label=rf"$p_c={p_c:.3f}$")
            ax_ord.errorbar(
                p_vals,
                r_vals,
                yerr=r_errs,
                fmt="-o",
                ms=3.2,
                lw=1.25,
                color=_NAVY,
                ecolor=_NAVY,
                elinewidth=0.9,
                capsize=2.0,
                label="1+1D DP",
            )
            ax_ord.set_ylim(-0.04, 1.04)
            ax_ord.xaxis.set_major_locator(MaxNLocator(4))
            ax_ord.set_xlabel(r"Bond probability $p$")
            ax_ord.set_ylabel(r"Stationary $\rho_\infty$")
            ax_ord.legend(frameon=False, loc="upper left", fontsize=legend_fs, handlelength=1.15)
            ax_ord.set_title("(a) Absorbing transition", loc="left", fontsize=resolved.font_size_pt)

        if is_wide:
            ax_ord.set_box_aspect(1.0)

        # ------------------------------------------------------------------
        # Panel (b): Seed survival P_seed(t) (single) or multi-p rho(t) fan (sweep)
        # ------------------------------------------------------------------
        if not multi_run:
            times = np.asarray(rep_data["times"], dtype=np.float64)
            surv = np.asarray(rep_data["seed_survival"], dtype=np.float64)
            mask = (times >= 1.0) & (surv > 1e-6)
            t_m = times[mask]
            s_m = surv[mask]

            ax_dyn.loglog(t_m, s_m, "-", lw=1.35, color=_TEAL, label=r"$P_{\mathrm{seed}}(t)$")
            if len(t_m) >= 2:
                t_a = t_m[min(4, len(t_m) - 1)]
                s_a = s_m[min(4, len(t_m) - 1)]
                ax_dyn.loglog(
                    t_m,
                    s_a * (t_m / t_a) ** (-DP_1D_DELTA),
                    "--",
                    lw=1.05,
                    color=_CRIMSON,
                    label=r"$\propto t^{-\delta}$",
                )
            ax_dyn.set_xlabel(r"Time $t$")
            ax_dyn.set_ylabel(r"Survival $P_{\mathrm{seed}}(t)$")
            ax_dyn.legend(frameon=False, loc="lower left", fontsize=legend_fs, handlelength=1.15)
            ax_dyn.set_title("(b) Seed survival", loc="left", fontsize=resolved.font_size_pt)
        else:
            pick_idx = np.linspace(0, len(loaded) - 1, min(4, len(loaded)), dtype=int)
            for c_idx, r_idx in enumerate(pick_idx):
                _, d = loaded[r_idx]
                times = np.asarray(d["times"], dtype=np.float64)
                rho = np.asarray(d["rho_mean"], dtype=np.float64)
                pv = float(d["p"])
                mask = (times >= 1.0) & (rho > 1e-4)
                if int(np.sum(mask)) >= 2:
                    ax_dyn.loglog(
                        times[mask],
                        rho[mask],
                        "-",
                        lw=1.25,
                        color=palette[c_idx % len(palette)],
                        label=rf"$p={pv:.3f}$",
                    )
            t_ref = np.asarray(rep_data["times"], dtype=np.float64)
            t_ref = t_ref[t_ref >= 1.0]
            if len(t_ref) >= 2:
                ax_dyn.loglog(
                    t_ref,
                    0.85 * (t_ref ** (-DP_1D_DELTA)),
                    "--",
                    lw=0.95,
                    color=_CRIMSON,
                    label=r"$t^{-\delta}$",
                )
            ax_dyn.set_xlabel(r"Time $t$")
            ax_dyn.set_ylabel(r"Active density $\rho(t)$")
            ax_dyn.legend(frameon=False, loc="lower left", fontsize=legend_fs, handlelength=1.1)
            ax_dyn.set_title("(b) Scaling fan", loc="left", fontsize=resolved.font_size_pt)

        if is_wide:
            ax_dyn.set_box_aspect(1.0)

        # ------------------------------------------------------------------
        # Panel (c): 1+1D space-time directed percolation cluster kymograph
        # ------------------------------------------------------------------
        snap = np.asarray(rep_data["cluster_snapshot"], dtype=np.int8)
        n_t_snap, length_snap = snap.shape
        cmap = ListedColormap(["#F8FAFC", _NAVY])
        ax_kymo.imshow(
            snap,
            aspect="auto",
            origin="upper",
            interpolation="nearest",
            cmap=cmap,
            vmin=0,
            vmax=1,
            extent=(0, length_snap, n_t_snap - 1, 0),
        )
        ax_kymo.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax_kymo.yaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax_kymo.set_xlabel(r"Site $x$")
        ax_kymo.set_ylabel(r"Time $t$")
        p_rep = float(rep_data["p"])
        ax_kymo.set_title(
            rf"(c) 1+1D cluster ($p={p_rep:.3f}$)" if is_wide else "(c) 1+1D DP cluster",
            loc="left",
            fontsize=resolved.font_size_pt,
        )

        if is_wide:
            ax_kymo.set_box_aspect(1.0)

        if is_wide:
            fig.subplots_adjust(left=0.105, right=0.975, top=0.88, bottom=0.20, wspace=0.46)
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
