"""1:1 publication-grade FigureRecipe for 1D driven Brownian ring TUR & giant diffusion."""

from __future__ import annotations

from collections.abc import Sequence
import json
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
from phasebench.domains.thermo.tur_ring_1d import critical_tilt_force, solve_exact_tur_ring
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


class TURRing1DPrecisionBoundRecipe:
    """Renders Barato-Seifert TUR precision bound, Reimann giant diffusion, and variance growth."""

    name = "tur_ring_1d_precision_bound"
    supported_domains = ("thermo",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("TURRing1DPrecisionBoundRecipe requires at least one RunArtifact")
        opts = options or {}
        resolved = apply_journal_style(style)

        records: list[tuple[float, float, float, float, float, float]] = []
        best_snap_dist: float | None = None
        snap_t: np.ndarray | None = None
        snap_var: np.ndarray | None = None
        snap_f_ratio = 1.0
        snap_d_eff_exact = 1.0
        snap_d0 = 1.0

        ref_u0 = 4.0
        ref_T = 1.0
        ref_gamma = 1.0
        ref_L = 1.0

        for run in runs:
            phys = _load_physics_cfg(run)
            u0 = float(phys.get("U0", 4.0))
            force = float(phys.get("force", 12.56637))
            temp = float(phys.get("T", 1.0))
            gamma = float(phys.get("gamma", 1.0))
            period = float(phys.get("L", 1.0))
            f_c = critical_tilt_force(u0, period)
            f_ratio = force / f_c if f_c > 0.0 else force

            ref_u0 = u0
            ref_T = temp
            ref_gamma = gamma
            ref_L = period

            data = load_run_data(run.data_h5_path)
            t_trace = np.asarray(data["t_trace"], dtype=np.float64)
            var_trace = np.asarray(data["var_dx_trace"], dtype=np.float64)
            t_meas = float(t_trace[-1]) if t_trace.size > 0 else 1.0
            d0 = temp / gamma

            obs_q = run.observables.get("thermo.tur_product")
            if obs_q is not None and isinstance(obs_q.value, (int, float)):
                q_val = float(obs_q.value)
                q_err = float(obs_q.stderr or 0.0)
            else:
                displ = np.asarray(data["displacements"], dtype=np.float64)
                m_dx = float(np.mean(displ))
                v_dx = float(np.var(displ, ddof=1))
                q_val = float((v_dx / m_dx) * (force / temp)) if m_dx > 0.0 else float("nan")
                q_err = 0.0

            obs_d = run.observables.get("thermo.tur_effective_diffusivity")
            if obs_d is not None and isinstance(obs_d.value, (int, float)):
                d_val = float(obs_d.value)
                d_err = float(obs_d.stderr or 0.0)
            else:
                displ = np.asarray(data["displacements"], dtype=np.float64)
                v_dx = float(np.var(displ, ddof=1))
                d_val = float(v_dx / (2.0 * t_meas * d0))
                d_err = 0.0

            records.append((f_ratio, force, q_val, q_err, d_val, d_err))

            dist_fc = abs(f_ratio - 1.0)
            if best_snap_dist is None or dist_fc < best_snap_dist:
                best_snap_dist = dist_fc
                snap_t = t_trace
                snap_var = var_trace
                snap_f_ratio = f_ratio
                exact_pt = solve_exact_tur_ring(
                    u0=u0, force=force, temperature=temp, gamma=gamma, period=period
                )
                snap_d_eff_exact = exact_pt["d_eff_exact"]
                snap_d0 = d0

        records.sort(key=lambda item: item[0])
        f_ratios = np.array([r[0] for r in records], dtype=np.float64)
        q_vals = np.array([r[2] for r in records], dtype=np.float64)
        q_errs = np.array([r[3] for r in records], dtype=np.float64)
        d_vals = np.array([r[4] for r in records], dtype=np.float64)
        d_errs = np.array([r[5] for r in records], dtype=np.float64)

        f_c_ref = critical_tilt_force(ref_u0, ref_L)
        f_ratio_lo = max(0.08, min(float(np.min(f_ratios)) * 0.85, 0.25))
        f_ratio_hi = max(float(np.max(f_ratios)) * 1.08, 2.55)
        f_ratio_grid = np.linspace(f_ratio_lo, f_ratio_hi, 140)
        q_exact_grid = np.empty_like(f_ratio_grid)
        d_exact_grid = np.empty_like(f_ratio_grid)
        for idx, fr in enumerate(f_ratio_grid):
            f_val = float(fr * f_c_ref) if f_c_ref > 0.0 else float(fr)
            ex = solve_exact_tur_ring(
                u0=ref_u0,
                force=f_val,
                temperature=ref_T,
                gamma=ref_gamma,
                period=ref_L,
                n_quad_x=64,
                n_quad_y=64,
            )
            q_exact_grid[idx] = ex["tur_product_exact"]
            d_exact_grid[idx] = ex["d_eff_ratio_exact"]

        width_in = mm_to_inches(resolved.width_mm)
        is_wide = resolved.width_mm >= 120.0
        if is_wide:
            height_in = float(opts.get("height_in", width_in * 0.34))
            fig, (ax_q, ax_d, ax_var) = plt.subplots(
                1,
                3,
                figsize=(width_in, height_in),
                gridspec_kw={"width_ratios": [1.1, 1.1, 1.05]},
            )
        else:
            height_in = float(opts.get("height_in", width_in * 1.62))
            fig, (ax_q, ax_d, ax_var) = plt.subplots(
                3,
                1,
                figsize=(width_in, height_in),
                gridspec_kw={"height_ratios": [1.0, 1.0, 1.02]},
            )

        # Panel (a): Barato-Seifert TUR Precision Bound Q(F / F_c) >= 2
        ax_q.axhspan(0.0, 2.0, color=resolved.palette[2], alpha=0.09, zorder=0)
        ax_q.axhline(
            2.0,
            color=resolved.palette[2],
            lw=0.95,
            ls="--",
            label=r"TUR bound $\mathcal{Q}=2$",
            zorder=1,
        )
        ax_q.axvline(1.0, color="#64748B", lw=0.8, ls=":", zorder=1)
        ax_q.plot(
            f_ratio_grid,
            q_exact_grid,
            color=resolved.palette[0],
            lw=1.25,
            label="Reimann exact",
            zorder=2,
        )
        ax_q.errorbar(
            f_ratios,
            q_vals,
            yerr=q_errs,
            fmt="o",
            color=resolved.palette[0],
            markerfacecolor=resolved.palette[1],
            markeredgecolor=resolved.palette[0],
            markeredgewidth=0.65,
            markersize=3.8,
            capsize=1.5,
            lw=0.9,
            label="Langevin MC",
            zorder=3,
        )

        q_top = max(float(np.max(q_exact_grid)), float(np.nanmax(q_vals + q_errs)), 3.0)
        ax_q.set_xlim(0.0, f_ratio_hi)
        ax_q.set_ylim(0.8, q_top * 1.24)
        ax_q.set_xlabel(r"Driving force $F / F_c$")
        ax_q.set_ylabel(r"TUR product $\mathcal{Q}$")
        ax_q.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax_q.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_q.legend(loc="upper right", labelspacing=0.18, handlelength=1.35)
        ax_q.text(0.04, 0.92, "(a)", transform=ax_q.transAxes, ha="left", va="top", fontweight="bold")

        # Panel (b): Reimann Giant Acceleration of Free Diffusion D_eff / D_0
        ax_d.axhline(1.0, color="#64748B", lw=0.85, ls=":", label=r"Free $D_0$", zorder=1)
        ax_d.axvline(1.0, color="#64748B", lw=0.8, ls=":", zorder=1)
        ax_d.fill_between(
            f_ratio_grid,
            1.0,
            np.maximum(d_exact_grid, 1.0),
            color=resolved.palette[1],
            alpha=0.14,
            zorder=1,
        )
        ax_d.plot(
            f_ratio_grid,
            d_exact_grid,
            color=resolved.palette[0],
            lw=1.25,
            label="Reimann exact",
            zorder=2,
        )
        ax_d.errorbar(
            f_ratios,
            d_vals,
            yerr=d_errs,
            fmt="s",
            color=resolved.palette[2],
            markerfacecolor=resolved.palette[2],
            markeredgecolor="white",
            markeredgewidth=0.45,
            markersize=3.8,
            capsize=1.5,
            lw=0.9,
            label="Langevin MC",
            zorder=3,
        )

        d_top = max(float(np.max(d_exact_grid)), float(np.nanmax(d_vals + d_errs)), 1.5)
        ax_d.set_xlim(0.0, f_ratio_hi)
        ax_d.set_ylim(-0.04 * d_top, d_top * 1.30)
        ax_d.set_xlabel(r"Driving force $F / F_c$")
        ax_d.set_ylabel(r"Diffusivity $D_{\mathrm{eff}} / D_0$")
        ax_d.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax_d.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_d.legend(loc="upper right", labelspacing=0.18, handlelength=1.35)
        ax_d.text(0.04, 0.92, "(b)", transform=ax_d.transAxes, ha="left", va="top", fontweight="bold")

        # Panel (c): Displacement Variance Growth Var(Delta x) vs. t at Critical Tilt
        assert snap_t is not None and snap_var is not None
        ax_var.plot(
            snap_t,
            2.0 * snap_d0 * snap_t,
            color="#64748B",
            lw=0.95,
            ls=":",
            label=r"$2 D_0 t$",
            zorder=1,
        )
        ax_var.plot(
            snap_t,
            2.0 * snap_d_eff_exact * snap_t,
            color=resolved.palette[0],
            lw=1.25,
            label=r"$2 D_{\mathrm{eff}} t$",
            zorder=2,
        )
        stride = max(1, snap_t.size // 18)
        ax_var.plot(
            snap_t[::stride],
            snap_var[::stride],
            marker="o",
            linestyle="none",
            color=resolved.palette[1],
            markerfacecolor=resolved.palette[1],
            markeredgecolor="white",
            markeredgewidth=0.4,
            markersize=3.4,
            label=rf"MC ($F/F_c={snap_f_ratio:.2f}$)",
            zorder=3,
        )

        v_top = max(float(np.max(snap_var)), float(2.0 * snap_d_eff_exact * snap_t[-1]), 1.0)
        ax_var.set_xlim(0.0, float(snap_t[-1]) * 1.03)
        ax_var.set_ylim(0.0, v_top * 1.15)
        ax_var.set_xlabel(r"Observation time $t$")
        ax_var.set_ylabel(r"Variance $\mathrm{Var}(\Delta x)$")
        ax_var.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_var.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_var.legend(loc="upper left", labelspacing=0.18, handlelength=1.35)
        ax_var.text(0.95, 0.08, "(c)", transform=ax_var.transAxes, ha="right", va="bottom", fontweight="bold")

        if is_wide:
            fig.subplots_adjust(left=0.075, right=0.985, bottom=0.22, top=0.95, wspace=0.34)
        else:
            fig.subplots_adjust(left=0.18, right=0.96, bottom=0.075, top=0.975, hspace=0.36)

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )
