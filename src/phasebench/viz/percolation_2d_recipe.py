"""1:1 publication-grade FigureRecipe for 2D site percolation criticality."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from phasebench.core.contracts import FigureArtifact, JournalStyle, RunArtifact
from phasebench.core.storage import load_run_data
from phasebench.domains.statphys.percolation_2d import (
    CARDY_SQUARE_CROSSING_PROB,
    PERCOLATION_2D_DF,
    SITE_PERCOLATION_2D_PC,
)
from phasebench.viz.recipes import _save_and_qc
from phasebench.viz.styles import apply_journal_style, mm_to_inches


class Percolation2DCriticalRecipe:
    """Renders 2D site percolation spanning curve, susceptibility peak, and critical fractal cluster map."""

    name = "percolation_2d_critical"
    supported_domains = ("statphys",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("Percolation2DCriticalRecipe requires at least one RunArtifact")
        opts = options or {}
        resolved = apply_journal_style(style)

        records: list[tuple[int, float, float, float, float, float, float, float]] = []
        best_snap_key: tuple[float, int] | None = None
        snap_lattice: np.ndarray | None = None
        snap_largest: np.ndarray | None = None
        snap_p = SITE_PERCOLATION_2D_PC
        snap_L = 32
        p_c = SITE_PERCOLATION_2D_PC

        for run in runs:
            data = load_run_data(run.data_h5_path)
            p_val = float(data["p"])
            lattice_size = int(data["L"])
            if "exact_pc" in data:
                p_c = float(data["exact_pc"])

            obs_rh = run.observables.get("statphys.percolation_spanning_prob")
            if obs_rh is not None and isinstance(obs_rh.value, (int, float)):
                rh_val = float(obs_rh.value)
                rh_err = float(obs_rh.stderr or 0.0)
            else:
                rh_s = np.asarray(data["crossing_h_samples"], dtype=np.float64)
                rh_val = float(np.mean(rh_s))
                rh_err = float(np.std(rh_s, ddof=1) / np.sqrt(rh_s.size)) if rh_s.size > 1 else 0.0

            obs_pinf = run.observables.get("statphys.percolation_strength")
            if obs_pinf is not None and isinstance(obs_pinf.value, (int, float)):
                pinf_val = float(obs_pinf.value)
                pinf_err = float(obs_pinf.stderr or 0.0)
            else:
                pinf_s = np.asarray(data["p_inf_samples"], dtype=np.float64)
                pinf_val = float(np.mean(pinf_s))
                pinf_err = (
                    float(np.std(pinf_s, ddof=1) / np.sqrt(pinf_s.size)) if pinf_s.size > 1 else 0.0
                )

            obs_chi = run.observables.get("statphys.percolation_mean_cluster_size")
            if obs_chi is not None and isinstance(obs_chi.value, (int, float)):
                chi_val = float(obs_chi.value)
                chi_err = float(obs_chi.stderr or 0.0)
            else:
                chi_s = np.asarray(data["mean_cluster_samples"], dtype=np.float64)
                chi_val = float(np.mean(chi_s))
                chi_err = float(np.std(chi_s, ddof=1) / np.sqrt(chi_s.size)) if chi_s.size > 1 else 0.0

            records.append((lattice_size, p_val, rh_val, rh_err, pinf_val, pinf_err, chi_val, chi_err))

            snap_key = (abs(p_val - p_c), -lattice_size)
            if best_snap_key is None or snap_key < best_snap_key:
                best_snap_key = snap_key
                snap_lattice = np.asarray(data["final_lattice"], dtype=np.int8)
                snap_largest = np.asarray(data["largest_cluster_mask"], dtype=np.int8)
                snap_p = p_val
                snap_L = lattice_size

        records.sort(key=lambda item: (item[0], item[1]))
        unique_L = sorted({r[0] for r in records})
        all_p = np.array([r[1] for r in records], dtype=np.float64)
        p_lo = max(-0.02, min(float(np.min(all_p)) - 0.04, 0.36))
        p_hi = min(1.02, max(float(np.max(all_p)) + 0.04, 0.84))

        width_in = mm_to_inches(resolved.width_mm)
        is_wide = resolved.width_mm >= 120.0
        if is_wide:
            height_in = float(opts.get("height_in", width_in * 0.34))
            fig, (ax_span, ax_chi, ax_lat) = plt.subplots(
                1,
                3,
                figsize=(width_in, height_in),
                gridspec_kw={"width_ratios": [1.18, 1.18, 1.0]},
            )
        else:
            height_in = float(opts.get("height_in", width_in * 1.62))
            fig, (ax_span, ax_chi, ax_lat) = plt.subplots(
                3,
                1,
                figsize=(width_in, height_in),
                gridspec_kw={"height_ratios": [1.0, 1.0, 1.15]},
            )

        # Panel (a): Critical Spanning Probability & Giant-Cluster Strength
        ax_span.axvline(
            p_c,
            color=resolved.palette[2],
            lw=0.95,
            ls="--",
            label=rf"$p_c={p_c:.4f}$",
            zorder=1,
        )
        ax_span.axhline(
            CARDY_SQUARE_CROSSING_PROB,
            color=resolved.palette[3],
            lw=0.8,
            ls=":",
            label=r"Cardy $1/2$",
            zorder=1,
        )

        markers = ("o", "s", "^", "D")
        if len(unique_L) == 1:
            L_val = unique_L[0]
            grp = [r for r in records if r[0] == L_val]
            ps = np.array([r[1] for r in grp], dtype=np.float64)
            rhs = np.array([r[2] for r in grp], dtype=np.float64)
            rh_errs = np.array([r[3] for r in grp], dtype=np.float64)
            pinfs = np.array([r[4] for r in grp], dtype=np.float64)
            pinf_errs = np.array([r[5] for r in grp], dtype=np.float64)

            ax_span.errorbar(
                ps,
                rhs,
                yerr=rh_errs,
                fmt="o-" if ps.size > 1 else "o",
                color=resolved.palette[0],
                markerfacecolor=resolved.palette[0],
                markeredgecolor="white",
                markeredgewidth=0.4,
                markersize=3.8,
                capsize=1.5,
                lw=1.15,
                label=r"$R_h(p)$",
                zorder=3,
            )
            ax_span.errorbar(
                ps,
                pinfs,
                yerr=pinf_errs,
                fmt="s--" if ps.size > 1 else "s",
                color=resolved.palette[1],
                markerfacecolor="white",
                markeredgecolor=resolved.palette[1],
                markeredgewidth=0.85,
                markersize=3.5,
                capsize=1.5,
                lw=1.05,
                label=r"$P_\infty(p)$",
                zorder=3,
            )
            ax_span.set_ylabel(r"$R_h,\;P_\infty$")
        else:
            for idx_L, L_val in enumerate(unique_L):
                grp = [r for r in records if r[0] == L_val]
                ps = np.array([r[1] for r in grp], dtype=np.float64)
                rhs = np.array([r[2] for r in grp], dtype=np.float64)
                rh_errs = np.array([r[3] for r in grp], dtype=np.float64)
                col = resolved.palette[idx_L % len(resolved.palette)]
                ax_span.errorbar(
                    ps,
                    rhs,
                    yerr=rh_errs,
                    fmt=f"{markers[idx_L % len(markers)]}-" if ps.size > 1 else markers[idx_L % len(markers)],
                    color=col,
                    markersize=3.6,
                    capsize=1.5,
                    lw=1.1,
                    label=rf"$L={L_val}$",
                    zorder=3,
                )
            ax_span.set_ylabel(r"Spanning prob. $R_h$")

        ax_span.set_xlim(p_lo, p_hi)
        ax_span.set_ylim(-0.06, 1.12)
        ax_span.set_xlabel(r"Occupation prob. $p$")
        ax_span.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax_span.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_span.legend(loc="upper left", labelspacing=0.18, handlelength=1.35)
        ax_span.text(0.96, 0.08, "(a)", transform=ax_span.transAxes, ha="right", va="bottom", fontweight="bold")

        # Panel (b): Mean Finite Cluster Size (Susceptibility) Peak
        ax_chi.axvline(
            p_c,
            color=resolved.palette[2],
            lw=0.95,
            ls="--",
            label=rf"$p_c={p_c:.4f}$",
            zorder=1,
        )

        chi_hi = 1.0
        peak_p = p_c
        peak_chi = 0.0
        for idx_L, L_val in enumerate(unique_L):
            grp = [r for r in records if r[0] == L_val]
            ps = np.array([r[1] for r in grp], dtype=np.float64)
            chis = np.array([r[6] for r in grp], dtype=np.float64)
            chi_errs = np.array([r[7] for r in grp], dtype=np.float64)
            col = resolved.palette[0] if len(unique_L) == 1 else resolved.palette[idx_L % len(resolved.palette)]
            if len(unique_L) == 1 and ps.size > 1:
                ax_chi.fill_between(ps, 0.0, chis, color=col, alpha=0.09, zorder=1)
            ax_chi.errorbar(
                ps,
                chis,
                yerr=chi_errs,
                fmt=f"{markers[idx_L % len(markers)]}-" if ps.size > 1 else markers[idx_L % len(markers)],
                color=col,
                markerfacecolor=resolved.palette[1] if len(unique_L) == 1 else col,
                markeredgecolor=col,
                markeredgewidth=0.65,
                markersize=3.6,
                capsize=1.5,
                lw=1.1,
                label=r"$\chi(p)$" if len(unique_L) == 1 else rf"$L={L_val}$",
                zorder=3,
            )
            local_max = float(np.max(chis + chi_errs))
            if local_max > chi_hi:
                chi_hi = local_max
            best_idx = int(np.argmax(chis))
            if float(chis[best_idx]) >= peak_chi:
                peak_chi = float(chis[best_idx])
                peak_p = float(ps[best_idx])

        if peak_chi > 0.0:
            ax_chi.plot(
                [peak_p],
                [peak_chi],
                marker="D",
                markersize=4.1,
                color=resolved.palette[2],
                markeredgecolor="white",
                markeredgewidth=0.5,
                linestyle="none",
                label=rf"$\chi_{{\max}}={peak_chi:.1f}$",
                zorder=4,
            )

        ax_chi.set_xlim(p_lo, p_hi)
        ax_chi.set_ylim(-0.06 * chi_hi, chi_hi * 1.24)
        ax_chi.set_xlabel(r"Occupation prob. $p$")
        ax_chi.set_ylabel(r"Susceptibility $\chi$ (sites)")
        ax_chi.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax_chi.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_chi.legend(loc="upper left", labelspacing=0.18, handlelength=1.35)
        ax_chi.text(0.96, 0.94, "(b)", transform=ax_chi.transAxes, ha="right", va="top", fontweight="bold")

        # Panel (c): Critical Lattice Fractal Cluster Distribution
        if snap_lattice is not None and snap_largest is not None:
            cluster_map = np.where(snap_largest > 0, 2, np.where(snap_lattice > 0, 1, 0))
        else:
            cluster_map = np.zeros((snap_L, snap_L), dtype=np.int8)

        cmap = ListedColormap(["#F8FAFC", "#94A3B8", resolved.palette[2]])
        ax_lat.imshow(
            cluster_map,
            cmap=cmap,
            vmin=0,
            vmax=2,
            origin="lower",
            interpolation="nearest",
            aspect="equal",
        )
        ax_lat.set_xticks([])
        ax_lat.set_yticks([])
        for side in ("top", "right", "bottom", "left"):
            ax_lat.spines[side].set_visible(True)
            ax_lat.spines[side].set_edgecolor("#334155")
            ax_lat.spines[side].set_linewidth(0.75)

        ax_lat.set_xlabel(
            rf"$L={snap_L},\;p={snap_p:.3f}\;(d_f={PERCOLATION_2D_DF:.2f})$",
            labelpad=4.0,
        )
        ax_lat.set_title("(c)", loc="left", pad=4.0, fontweight="bold")
        swatch_handles = [
            Patch(facecolor=resolved.palette[2], edgecolor="#334155", linewidth=0.4, label="Giant"),
            Patch(facecolor="#94A3B8", edgecolor="#334155", linewidth=0.4, label="Finite"),
        ]
        ax_lat.legend(
            handles=swatch_handles,
            loc="lower right",
            bbox_to_anchor=(1.0, 1.01),
            ncol=2,
            borderaxespad=0.0,
            columnspacing=0.65,
            handlelength=0.85,
            handletextpad=0.35,
            fontsize=max(resolved.font_size_pt - 1.0, 6.0),
        )

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )
