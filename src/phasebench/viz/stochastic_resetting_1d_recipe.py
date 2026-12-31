"""1:1 publication-grade FigureRecipe for 1D Brownian stochastic resetting."""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from phasebench.core.contracts import FigureArtifact, JournalStyle, RunArtifact
from phasebench.core.storage import load_run_data
from phasebench.domains.thermo.stochastic_resetting_1d import (
    laplace_ness_pdf,
    optimal_resetting_rate,
    solve_exact_stochastic_resetting,
)
from phasebench.viz.recipes import _save_and_qc
from phasebench.viz.styles import apply_journal_style, mm_to_inches


def _load_physics_cfg(run: RunArtifact) -> dict[str, Any]:
    """Read physics parameters from persisted run metadata.json or spec_path."""
    meta_path = run.data_h5_path.parent / "metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        spec = meta.get("spec", {})
        if isinstance(spec, dict) and isinstance(spec.get("physics"), dict):
            return dict(spec["physics"])
    if run.spec_path.exists():
        spec = yaml.safe_load(run.spec_path.read_text(encoding="utf-8"))
        if isinstance(spec, dict) and isinstance(spec.get("physics"), dict):
            return dict(spec["physics"])
    return {}


class StochasticResetting1DMFPTRecipe:
    """Renders Evans-Majumdar U-shaped MFPT, Pal-Reuveni CV(r*)=1 crossing, and Laplace cusp NESS."""

    name = "stochastic_resetting_1d_mfpt"
    supported_domains = ("thermo",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError(
                "StochasticResetting1DMFPTRecipe requires at least one RunArtifact"
            )
        opts = options or {}
        resolved = apply_journal_style(style)

        records: list[tuple[float, float, float, float, float, float]] = []
        best_snap_dist: float | None = None
        snap_centers: np.ndarray | None = None
        snap_density: np.ndarray | None = None
        snap_D = 1.0
        snap_x0 = 1.0
        snap_r = 2.539638
        snap_r_ratio = 1.0

        ref_D = 1.0
        ref_x0 = 1.0

        for run in runs:
            phys = _load_physics_cfg(run)
            D = float(phys.get("D", 1.0))
            x0 = float(phys.get("x0", 1.0))
            r = float(phys.get("r", 2.539638))
            r_star = optimal_resetting_rate(D, x0)
            r_ratio = r / r_star

            ref_D = D
            ref_x0 = x0

            data = load_run_data(run.data_h5_path)
            fpt = np.asarray(data["fpt_samples"], dtype=np.float64)

            obs_mfpt = run.observables.get("thermo.resetting_mfpt")
            if obs_mfpt is not None and isinstance(obs_mfpt.value, (int, float)):
                mfpt_val = float(obs_mfpt.value)
                mfpt_err = float(obs_mfpt.stderr or 0.0)
            else:
                mfpt_val = float(np.mean(fpt))
                mfpt_err = float(np.std(fpt, ddof=1) / math.sqrt(max(1, fpt.size)))

            obs_cv = run.observables.get("thermo.resetting_cv")
            if obs_cv is not None and isinstance(obs_cv.value, (int, float)):
                cv_val = float(obs_cv.value)
                cv_err = float(obs_cv.stderr or 0.0)
            else:
                cv_val = float(np.std(fpt, ddof=1) / max(mfpt_val, 1e-12))
                cv_err = 0.0

            records.append((r_ratio, r, mfpt_val, mfpt_err, cv_val, cv_err))

            dist_opt = abs(r_ratio - 1.0)
            if best_snap_dist is None or dist_opt < best_snap_dist:
                best_snap_dist = dist_opt
                snap_centers = np.asarray(data["ness_hist_centers"], dtype=np.float64)
                snap_density = np.asarray(data["ness_hist_density"], dtype=np.float64)
                snap_D = D
                snap_x0 = x0
                snap_r = r
                snap_r_ratio = r_ratio

        records.sort(key=lambda item: item[0])
        r_ratios = np.array([rec[0] for rec in records], dtype=np.float64)
        mfpt_vals = np.array([rec[2] for rec in records], dtype=np.float64)
        mfpt_errs = np.array([rec[3] for rec in records], dtype=np.float64)
        cv_vals = np.array([rec[4] for rec in records], dtype=np.float64)
        cv_errs = np.array([rec[5] for rec in records], dtype=np.float64)

        r_star_ref = optimal_resetting_rate(ref_D, ref_x0)
        ratio_lo = max(0.08, min(float(np.min(r_ratios)) * 0.80, 0.14))
        ratio_hi = max(float(np.max(r_ratios)) * 1.08, 4.80)
        ratio_grid = np.linspace(ratio_lo, ratio_hi, 180)
        mfpt_exact_grid = np.empty_like(ratio_grid)
        cv_exact_grid = np.empty_like(ratio_grid)
        for idx, rr in enumerate(ratio_grid):
            ex = solve_exact_stochastic_resetting(
                D=ref_D, x0=ref_x0, r=float(rr * r_star_ref)
            )
            mfpt_exact_grid[idx] = ex["mfpt_exact"]
            cv_exact_grid[idx] = ex["fpt_cv_exact"]

        ex_opt = solve_exact_stochastic_resetting(D=ref_D, x0=ref_x0, r=r_star_ref)
        mfpt_star = ex_opt["mfpt_star"]

        width_in = mm_to_inches(resolved.width_mm)
        is_wide = resolved.width_mm >= 120.0
        if is_wide:
            height_in = float(opts.get("height_in", width_in * 0.34))
            fig, (ax_mfpt, ax_cv, ax_ness) = plt.subplots(
                1,
                3,
                figsize=(width_in, height_in),
                gridspec_kw={"width_ratios": [1.08, 1.08, 1.08]},
            )
        else:
            height_in = float(opts.get("height_in", width_in * 1.62))
            fig, (ax_mfpt, ax_cv, ax_ness) = plt.subplots(
                3,
                1,
                figsize=(width_in, height_in),
                gridspec_kw={"height_ratios": [1.0, 1.0, 1.04]},
            )

        # Panel (a): Evans-Majumdar U-shaped MFPT <T(r)> vs. r / r*
        ax_mfpt.axvline(1.0, color="#64748B", lw=0.8, ls=":", zorder=1)
        ax_mfpt.axhline(mfpt_star, color="#94A3B8", lw=0.75, ls="--", zorder=1)
        ax_mfpt.plot(
            ratio_grid,
            mfpt_exact_grid,
            color=resolved.palette[0],
            lw=1.25,
            label="Evans–Majumdar",
            zorder=2,
        )
        ax_mfpt.errorbar(
            r_ratios,
            mfpt_vals,
            yerr=mfpt_errs,
            fmt="o",
            color=resolved.palette[0],
            markerfacecolor=resolved.palette[1],
            markeredgecolor=resolved.palette[0],
            markeredgewidth=0.65,
            markersize=3.8,
            capsize=1.5,
            lw=0.9,
            label="Resetting MC",
            zorder=3,
        )
        ax_mfpt.plot(
            [1.0],
            [mfpt_star],
            marker="D",
            linestyle="none",
            color=resolved.palette[2],
            markerfacecolor=resolved.palette[2],
            markeredgecolor="white",
            markeredgewidth=0.55,
            markersize=4.4,
            label=r"Optimum $r^*$",
            zorder=4,
        )

        mfpt_top = max(
            float(np.max(mfpt_exact_grid)),
            float(np.nanmax(mfpt_vals + mfpt_errs)),
            mfpt_star * 1.5,
        )
        mfpt_bot = max(0.0, mfpt_star * 0.58)
        ax_mfpt.set_xlim(0.0, ratio_hi)
        ax_mfpt.set_ylim(mfpt_bot, mfpt_top * 1.24)
        ax_mfpt.set_xlabel(r"Resetting rate $r / r^*$")
        ax_mfpt.set_ylabel(r"MFPT $\langle T(r) \rangle$")
        ax_mfpt.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax_mfpt.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_mfpt.legend(loc="upper right", labelspacing=0.18, handlelength=1.25)
        ax_mfpt.text(
            0.04,
            0.93,
            "(a)",
            transform=ax_mfpt.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
        )

        # Panel (b): Pal-Reuveni Universal Optimality Criterion CV(r*) = 1
        ax_cv.axvline(1.0, color="#64748B", lw=0.8, ls=":", zorder=1)
        ax_cv.axhline(
            1.0,
            color=resolved.palette[2],
            lw=0.95,
            ls="--",
            label=r"$\mathrm{CV}(r^*)=1$",
            zorder=1,
        )
        ax_cv.fill_between(
            ratio_grid,
            1.0,
            np.maximum(cv_exact_grid, 1.0),
            color=resolved.palette[1],
            alpha=0.14,
            zorder=1,
        )
        ax_cv.plot(
            ratio_grid,
            cv_exact_grid,
            color=resolved.palette[0],
            lw=1.25,
            label="Pal–Reuveni exact",
            zorder=2,
        )
        ax_cv.errorbar(
            r_ratios,
            cv_vals,
            yerr=cv_errs,
            fmt="s",
            color=resolved.palette[2],
            markerfacecolor=resolved.palette[2],
            markeredgecolor="white",
            markeredgewidth=0.45,
            markersize=3.6,
            capsize=1.5,
            lw=0.9,
            label="Resetting MC",
            zorder=3,
        )
        ax_cv.plot(
            [1.0],
            [1.0],
            marker="D",
            linestyle="none",
            color=resolved.palette[0],
            markerfacecolor=resolved.palette[1],
            markeredgecolor=resolved.palette[0],
            markeredgewidth=0.7,
            markersize=4.5,
            zorder=4,
        )

        cv_top = max(
            float(np.max(cv_exact_grid)),
            float(np.nanmax(cv_vals + cv_errs)),
            1.42,
        )
        cv_bot = min(0.78, float(np.nanmin(cv_vals - cv_errs)) - 0.06)
        ax_cv.set_xlim(0.0, ratio_hi)
        ax_cv.set_ylim(max(0.55, cv_bot), cv_top * 1.14)
        ax_cv.set_xlabel(r"Resetting rate $r / r^*$")
        ax_cv.set_ylabel(r"Variation $\mathrm{CV}(r)$")
        ax_cv.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax_cv.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_cv.legend(loc="upper right", labelspacing=0.18, handlelength=1.35)
        ax_cv.text(
            0.04,
            0.93,
            "(b)",
            transform=ax_cv.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
        )

        # Panel (c): Non-Equilibrium Steady State (NESS) Laplace Cusp vs. Matched Gaussian
        assert snap_centers is not None and snap_density is not None
        x_lo = float(snap_centers[0])
        x_hi = float(snap_centers[-1])
        bin_w = float(snap_centers[1] - snap_centers[0]) if snap_centers.size > 1 else 0.1
        # Include x = snap_x0 explicitly so the non-differentiable cusp peak is exact
        x_fine = np.sort(np.unique(np.concatenate([np.linspace(x_lo, x_hi, 240), [snap_x0]])))
        pdf_laplace = laplace_ness_pdf(x_fine, x_r=snap_x0, D=snap_D, r=snap_r)
        ness_var = 2.0 * snap_D / snap_r
        pdf_gauss = (1.0 / math.sqrt(2.0 * math.pi * ness_var)) * np.exp(
            -0.5 * ((x_fine - snap_x0) ** 2) / ness_var
        )

        ax_ness.axvline(snap_x0, color="#64748B", lw=0.8, ls=":", zorder=1)
        ax_ness.bar(
            snap_centers,
            snap_density,
            width=bin_w * 0.92,
            color=resolved.palette[1],
            alpha=0.30,
            edgecolor=resolved.palette[1],
            linewidth=0.35,
            label=rf"MC ($r/r^*={snap_r_ratio:.2f}$)",
            zorder=2,
        )
        ax_ness.plot(
            x_fine,
            pdf_gauss,
            color="#64748B",
            lw=0.95,
            ls="--",
            label="Gaussian",
            zorder=3,
        )
        ax_ness.plot(
            x_fine,
            pdf_laplace,
            color=resolved.palette[0],
            lw=1.3,
            label="Laplace exact",
            zorder=4,
        )

        p_top = max(float(np.max(pdf_laplace)), float(np.max(snap_density)), 0.5)
        ax_ness.set_xlim(x_lo, x_hi)
        ax_ness.set_ylim(0.0, p_top * 1.38)
        ax_ness.set_xlabel(r"Position $x$")
        ax_ness.set_ylabel(r"NESS density $P_{\mathrm{ss}}(x)$")
        ax_ness.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax_ness.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_ness.legend(loc="upper right", labelspacing=0.16, handlelength=1.15, borderaxespad=0.3)
        ax_ness.text(
            0.04,
            0.93,
            "(c)",
            transform=ax_ness.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
        )

        if is_wide:
            fig.subplots_adjust(left=0.075, right=0.985, bottom=0.22, top=0.95, wspace=0.35)
        else:
            fig.subplots_adjust(left=0.18, right=0.96, bottom=0.075, top=0.975, hspace=0.36)

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )
