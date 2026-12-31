"""1:1 publication-grade FigureRecipe for 1D Floquet quasienergy collapse and dynamical localization."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from phasebench.core.contracts import FigureArtifact, JournalStyle, RunArtifact
from phasebench.core.storage import load_run_data
from phasebench.domains.quantum.floquet_1d import (
    FIRST_BESSEL_J0_ZERO,
    SECOND_BESSEL_J0_ZERO,
    exact_floquet_quasienergy_bandwidth,
)
from phasebench.viz.recipes import _save_and_qc
from phasebench.viz.styles import apply_journal_style, mm_to_inches


class Floquet1DLocalizationRecipe:
    """Renders Floquet quasienergy bandwidth collapse, localization peaks, and stroboscopic density map."""

    name = "floquet_1d_localization"
    supported_domains = ("quantum",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("Floquet1DLocalizationRecipe requires at least one RunArtifact")
        opts = options or {}
        resolved = apply_journal_style(style)

        records: list[tuple[float, float, float, float, float, float, float, float]] = []
        best_snap_key: tuple[float, int] | None = None
        snap_density: np.ndarray | None = None
        snap_alpha = FIRST_BESSEL_J0_ZERO
        snap_n_periods = 20
        snap_j_center = 15
        snap_N = 31
        ref_J = 1.0
        ref_omega = 8.0
        ref_hbar = 1.0

        for run in runs:
            data = load_run_data(run.data_h5_path)
            J = float(data["J"])
            omega = float(data["omega"])
            hbar = float(data["hbar"])
            alpha = float(data["alpha"])
            n_sites = int(data["N"])
            ref_J = J
            ref_omega = omega
            ref_hbar = hbar

            obs_bw = run.observables.get("quantum.floquet_bandwidth")
            if obs_bw is not None and isinstance(obs_bw.value, (int, float)):
                bw_val = float(obs_bw.value)
            else:
                bw_val = float(data["floquet_bandwidth"])

            obs_ret = run.observables.get("quantum.floquet_return_prob")
            if obs_ret is not None and isinstance(obs_ret.value, (int, float)):
                ret_val = float(obs_ret.value)
                ret_err = float(obs_ret.stderr or 0.0)
            else:
                ret_s = np.asarray(data["return_prob_series"], dtype=np.float64)[1:]
                ret_val = float(np.mean(ret_s))
                ret_err = float(np.std(ret_s, ddof=1) / np.sqrt(ret_s.size)) if ret_s.size > 1 else 0.0

            obs_ipr = run.observables.get("quantum.floquet_mean_ipr")
            if obs_ipr is not None and isinstance(obs_ipr.value, (int, float)):
                ipr_val = float(obs_ipr.value)
                ipr_err = float(obs_ipr.stderr or 0.0)
            else:
                ipr_s = np.asarray(data["ipr_series"], dtype=np.float64)[1:]
                ipr_val = float(np.mean(ipr_s))
                ipr_err = float(np.std(ipr_s, ddof=1) / np.sqrt(ipr_s.size)) if ipr_s.size > 1 else 0.0

            records.append((alpha, bw_val, ret_val, ret_err, ipr_val, ipr_err, J, omega))

            snap_key = (abs(alpha - FIRST_BESSEL_J0_ZERO), -n_sites)
            if best_snap_key is None or snap_key < best_snap_key:
                best_snap_key = snap_key
                snap_density = np.asarray(data["density_history"], dtype=np.float64)
                snap_alpha = alpha
                snap_n_periods = int(data["n_periods"])
                snap_j_center = int(data["j_center"])
                snap_N = n_sites

        records.sort(key=lambda item: item[0])
        alphas = np.array([r[0] for r in records], dtype=np.float64)
        bws = np.array([r[1] for r in records], dtype=np.float64)
        rets = np.array([r[2] for r in records], dtype=np.float64)
        ret_errs = np.array([r[3] for r in records], dtype=np.float64)
        iprs = np.array([r[4] for r in records], dtype=np.float64)
        ipr_errs = np.array([r[5] for r in records], dtype=np.float64)

        alpha_hi = max(float(np.max(alphas)) + 0.35, SECOND_BESSEL_J0_ZERO + 0.45)
        alpha_lo = -0.20

        width_in = mm_to_inches(resolved.width_mm)
        is_wide = resolved.width_mm >= 120.0
        if is_wide:
            height_in = float(opts.get("height_in", width_in * 0.34))
            fig, (ax_bw, ax_loc, ax_map) = plt.subplots(
                1,
                3,
                figsize=(width_in, height_in),
                gridspec_kw={"width_ratios": [1.15, 1.15, 1.05]},
            )
        else:
            height_in = float(opts.get("height_in", width_in * 1.62))
            fig, (ax_bw, ax_loc, ax_map) = plt.subplots(
                3,
                1,
                figsize=(width_in, height_in),
                gridspec_kw={"height_ratios": [1.0, 1.0, 1.05]},
            )

        # Panel (a): Floquet Quasienergy Bandwidth Collapse
        alpha_grid = np.linspace(0.0, alpha_hi, 400)
        bw_exact_grid = np.array(
            [
                exact_floquet_quasienergy_bandwidth(
                    J=ref_J, F0=float(a * ref_hbar * ref_omega), omega=ref_omega, hbar=ref_hbar
                )
                for a in alpha_grid
            ],
            dtype=np.float64,
        )

        ax_bw.axvline(
            FIRST_BESSEL_J0_ZERO,
            color=resolved.palette[2],
            lw=0.9,
            ls="--",
            label=r"$J_0(\alpha_n)=0$",
            zorder=1,
        )
        if SECOND_BESSEL_J0_ZERO <= alpha_hi:
            ax_bw.axvline(
                SECOND_BESSEL_J0_ZERO,
                color=resolved.palette[2],
                lw=0.9,
                ls="--",
                zorder=1,
            )

        ax_bw.fill_between(
            alpha_grid,
            0.0,
            bw_exact_grid,
            color=resolved.palette[0],
            alpha=0.08,
            zorder=1,
        )
        ax_bw.plot(
            alpha_grid,
            bw_exact_grid,
            color=resolved.palette[0],
            lw=1.25,
            label=r"$4J|J_0(\alpha)|$",
            zorder=2,
        )
        ax_bw.plot(
            alphas,
            bws,
            marker="o",
            linestyle="none",
            color=resolved.palette[0],
            markerfacecolor=resolved.palette[1],
            markeredgecolor=resolved.palette[0],
            markeredgewidth=0.65,
            markersize=3.9,
            label="Floquet ED",
            zorder=3,
        )

        bw_top = max(float(np.max(bw_exact_grid)), float(np.max(bws)), 1.0)
        ax_bw.set_xlim(alpha_lo, alpha_hi)
        ax_bw.set_ylim(-0.06 * bw_top, bw_top * 1.18)
        ax_bw.set_xlabel(r"Drive ratio $\alpha = F_0/(\hbar\omega)$")
        ax_bw.set_ylabel(r"Quasienergy width $W$")
        ax_bw.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax_bw.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_bw.legend(loc="upper right", labelspacing=0.18, handlelength=1.35)
        ax_bw.text(0.04, 0.08, "(a)", transform=ax_bw.transAxes, ha="left", va="bottom", fontweight="bold")

        # Panel (b): Dynamical Localization Return Probability & IPR
        ax_loc.axvline(
            FIRST_BESSEL_J0_ZERO,
            color=resolved.palette[2],
            lw=0.9,
            ls="--",
            zorder=1,
        )
        if SECOND_BESSEL_J0_ZERO <= alpha_hi:
            ax_loc.axvline(
                SECOND_BESSEL_J0_ZERO,
                color=resolved.palette[2],
                lw=0.9,
                ls="--",
                zorder=1,
            )

        ax_loc.errorbar(
            alphas,
            rets,
            yerr=ret_errs,
            fmt="o-" if alphas.size > 1 else "o",
            color=resolved.palette[0],
            markerfacecolor=resolved.palette[0],
            markeredgecolor="white",
            markeredgewidth=0.4,
            markersize=3.8,
            capsize=1.5,
            lw=1.15,
            label=r"$\overline{P}_0$",
            zorder=3,
        )
        ax_loc.errorbar(
            alphas,
            iprs,
            yerr=ipr_errs,
            fmt="s--" if alphas.size > 1 else "s",
            color=resolved.palette[1],
            markerfacecolor="white",
            markeredgecolor=resolved.palette[1],
            markeredgewidth=0.85,
            markersize=3.5,
            capsize=1.5,
            lw=1.05,
            label=r"$\overline{\mathrm{IPR}}$",
            zorder=3,
        )

        peak_idx = int(np.argmax(rets))
        ax_loc.plot(
            [alphas[peak_idx]],
            [rets[peak_idx]],
            marker="D",
            markersize=4.1,
            color=resolved.palette[2],
            markeredgecolor="white",
            markeredgewidth=0.5,
            linestyle="none",
            label=rf"$P_0^*={rets[peak_idx]:.2f}$",
            zorder=4,
        )

        ax_loc.set_xlim(alpha_lo, alpha_hi)
        ax_loc.set_ylim(-0.06, 1.18)
        ax_loc.set_xlabel(r"Drive ratio $\alpha = F_0/(\hbar\omega)$")
        ax_loc.set_ylabel(r"$\overline{P}_0,\;\overline{\mathrm{IPR}}$")
        ax_loc.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax_loc.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_loc.legend(loc="upper left", labelspacing=0.18, handlelength=1.35)
        ax_loc.text(0.66, 0.94, "(b)", transform=ax_loc.transAxes, ha="center", va="top", fontweight="bold")

        # Panel (c): Stroboscopic Spatiotemporal Density Map at Localization Point
        if snap_density is None:
            snap_density = np.zeros((snap_n_periods + 1, snap_N), dtype=np.float64)

        cmap = LinearSegmentedColormap.from_list(
            "phasebench_floquet",
            ["#F8FAFC", "#CBD5E1", resolved.palette[0], resolved.palette[2]],
        )
        y_min = -snap_j_center
        y_max = snap_N - 1 - snap_j_center
        ax_map.imshow(
            snap_density.T,
            cmap=cmap,
            vmin=0.0,
            vmax=max(float(np.max(snap_density)), 1e-6),
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=[0.0, float(snap_n_periods), float(y_min) - 0.5, float(y_max) + 0.5],
        )
        for side in ("top", "right", "bottom", "left"):
            ax_map.spines[side].set_visible(True)
            ax_map.spines[side].set_edgecolor("#334155")
            ax_map.spines[side].set_linewidth(0.75)

        ax_map.set_xlabel(r"Period $m = t/T$")
        ax_map.set_ylabel(r"Site $j - j_0$")
        ax_map.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax_map.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax_map.set_title("(c)", loc="left", pad=4.0, fontweight="bold")
        ax_map.set_title(
            rf"$\alpha={snap_alpha:.2f},\;|\psi_j(mT)|^2$",
            loc="right",
            pad=4.0,
            fontweight="normal",
            fontsize=max(resolved.font_size_pt - 0.5, 6.0),
        )

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )
