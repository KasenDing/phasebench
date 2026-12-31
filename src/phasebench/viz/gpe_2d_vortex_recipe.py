"""1:1 publication-grade FigureRecipe for 2D GPE quantized vortex dynamics."""

from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from phasebench.core.contracts import FigureArtifact, JournalStyle, RunArtifact
from phasebench.core.storage import load_run_data
from phasebench.viz.recipes import _save_and_qc
from phasebench.viz.styles import apply_journal_style, mm_to_inches


def _load_physics_cfg(run: RunArtifact) -> dict[str, Any]:
    """Read physics parameters from persisted metadata.json or spec_path."""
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


class GPE2DVortexRecipe:
    """Renders 2D BEC density & vortex orbit, phase winding map, and precession/L_z conservation."""

    name = "gpe_2d_vortex_dynamics"
    supported_domains = ("quantum",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("GPE2DVortexRecipe requires at least one RunArtifact")
        opts = options or {}
        resolved = apply_journal_style(style)

        records: list[tuple[float, float, float, float]] = []
        snap_candidates: list[tuple[float, RunArtifact, dict[str, Any]]] = []

        for run in runs:
            phys = _load_physics_cfg(run)
            sep = float(phys.get("vortex_sep", 2.2))
            data = load_run_data(run.data_h5_path)

            obs_prec = run.observables.get("quantum.gpe_2d_vortex_precession")
            if obs_prec is not None and isinstance(obs_prec.value, (int, float)):
                omega_val = float(obs_prec.value)
            else:
                omega_val = float(data["vortex_precession_rate"])

            obs_lz = run.observables.get("quantum.gpe_2d_angular_momentum")
            if obs_lz is not None and isinstance(obs_lz.value, (int, float)):
                lz_val = float(obs_lz.value)
                lz_err = float(obs_lz.stderr or 0.0)
            else:
                lzs = np.asarray(data["lz_history"], dtype=np.float64)
                lz_val = float(np.mean(lzs))
                lz_err = float(np.sqrt(np.mean((lzs - lzs[0]) ** 2))) if lzs.size > 0 else 0.0

            records.append((sep, omega_val, lz_val, lz_err))
            snap_candidates.append((sep, run, phys))

        records.sort(key=lambda item: item[0])
        snap_candidates.sort(key=lambda item: item[0])
        # Pick median-separation run for panels (a) and (b)
        snap_sep, snap_run, _ = snap_candidates[len(snap_candidates) // 2]
        snap_data = load_run_data(snap_run.data_h5_path)

        x = np.asarray(snap_data["x"], dtype=np.float64)
        y = np.asarray(snap_data["y"], dtype=np.float64)
        dens_final = np.asarray(snap_data["density_final"], dtype=np.float64)
        phase_final = np.asarray(snap_data["phase_final"], dtype=np.float64)
        track_x = np.asarray(snap_data["track_x"], dtype=np.float64)
        track_y = np.asarray(snap_data["track_y"], dtype=np.float64)
        vx_f = np.asarray(snap_data["vortex_x_final"], dtype=np.float64)
        vy_f = np.asarray(snap_data["vortex_y_final"], dtype=np.float64)
        vq_f = np.asarray(snap_data["vortex_q_final"], dtype=np.int32)
        r_tf = float(snap_data["r_tf"])
        times = np.asarray(snap_data["times"], dtype=np.float64)
        lz_hist = np.asarray(snap_data["lz_history"], dtype=np.float64)
        phi_hist = np.asarray(snap_data["track_phi"], dtype=np.float64)

        dx = float(x[1] - x[0]) if x.size > 1 else 0.1
        extent = (
            float(x[0] - 0.5 * dx),
            float(x[-1] + 0.5 * dx),
            float(y[0] - 0.5 * dx),
            float(y[-1] + 0.5 * dx),
        )
        crop = min(float(abs(extent[0])), max(1.22 * r_tf, 2.5))

        width_in = mm_to_inches(resolved.width_mm)
        is_wide = resolved.width_mm >= 120.0
        if is_wide:
            height_in = float(opts.get("height_in", width_in * 0.35))
            fig, (ax_den, ax_ph, ax_dyn) = plt.subplots(
                1,
                3,
                figsize=(width_in, height_in),
                gridspec_kw={"width_ratios": [1.0, 1.08, 1.24]},
            )
        else:
            height_in = float(opts.get("height_in", width_in * 1.78))
            fig, (ax_den, ax_ph, ax_dyn) = plt.subplots(
                3,
                1,
                figsize=(width_in, height_in),
                gridspec_kw={"height_ratios": [1.05, 1.05, 1.02]},
            )

        # Panel (a): 2D Condensate Density & Vortex Orbit Trajectory
        dens_cmap = LinearSegmentedColormap.from_list(
            "phasebench_bec",
            ["#F8FAFC", "#CBEAE5", "#3B9C95", "#1E4E79", "#162D4C"],
        )
        ax_den.imshow(
            dens_final,
            extent=extent,
            origin="lower",
            cmap=dens_cmap,
            interpolation="bilinear",
            aspect="equal",
        )
        tf_ring = Circle(
            (0.0, 0.0),
            r_tf,
            fill=False,
            edgecolor="#FFFFFF",
            linewidth=0.8,
            linestyle="--",
            alpha=0.85,
            zorder=2,
        )
        ax_den.add_patch(tf_ring)

        valid_tr = np.isfinite(track_x) & np.isfinite(track_y)
        if np.sum(valid_tr) >= 2:
            ax_den.plot(
                track_x[valid_tr],
                track_y[valid_tr],
                color=resolved.palette[2],
                lw=1.25,
                alpha=0.95,
                zorder=3,
            )

        for xv, yv, qv in zip(vx_f, vy_f, vq_f, strict=True):
            marker = "o" if qv > 0 else "D"
            col = resolved.palette[2] if qv > 0 else "#D97706"
            ax_den.plot(
                [xv],
                [yv],
                marker=marker,
                markersize=4.2,
                color=col,
                markeredgecolor="white",
                markeredgewidth=0.65,
                linestyle="none",
                zorder=4,
            )

        ax_den.set_xlim(-crop, crop)
        ax_den.set_ylim(-crop, crop)
        ax_den.set_xlabel(r"$x$")
        ax_den.set_ylabel(r"$y$")
        ax_den.xaxis.set_major_locator(MaxNLocator(nbins=3))
        ax_den.yaxis.set_major_locator(MaxNLocator(nbins=3))
        for side in ("top", "right", "bottom", "left"):
            ax_den.spines[side].set_visible(True)
            ax_den.spines[side].set_edgecolor("#334155")
            ax_den.spines[side].set_linewidth(0.7)
        ax_den.set_title(rf"(a) $|\psi|^2$ ($d={snap_sep:.1f}$)", loc="left", pad=4.0, fontweight="bold")

        # Panel (b): Phase Winding Map arg(psi) in [-pi, pi]
        im_ph = ax_ph.imshow(
            phase_final,
            extent=extent,
            origin="lower",
            cmap="twilight_shifted",
            vmin=-np.pi,
            vmax=np.pi,
            interpolation="nearest",
            aspect="equal",
        )
        tf_ring_ph = Circle(
            (0.0, 0.0),
            r_tf,
            fill=False,
            edgecolor="#FFFFFF",
            linewidth=0.75,
            linestyle=":",
            alpha=0.8,
            zorder=2,
        )
        ax_ph.add_patch(tf_ring_ph)
        for xv, yv, qv in zip(vx_f, vy_f, vq_f, strict=True):
            ax_ph.plot(
                [xv],
                [yv],
                marker="o" if qv > 0 else "x",
                markersize=4.2,
                color="white",
                markerfacecolor="none" if qv > 0 else "white",
                markeredgecolor="white",
                markeredgewidth=0.95,
                linestyle="none",
                zorder=4,
            )

        ax_ph.set_xlim(-crop, crop)
        ax_ph.set_ylim(-crop, crop)
        ax_ph.set_xlabel(r"$x$")
        ax_ph.set_ylabel(r"$y$")
        ax_ph.xaxis.set_major_locator(MaxNLocator(nbins=3))
        ax_ph.yaxis.set_major_locator(MaxNLocator(nbins=3))
        for side in ("top", "right", "bottom", "left"):
            ax_ph.spines[side].set_visible(True)
            ax_ph.spines[side].set_edgecolor("#334155")
            ax_ph.spines[side].set_linewidth(0.7)
        cbar = fig.colorbar(im_ph, ax=ax_ph, fraction=0.046, pad=0.035)
        cbar.set_ticks([-np.pi, 0.0, np.pi])
        cbar.set_ticklabels([r"$-\pi$", r"$0$", r"$\pi$"])
        cbar.ax.tick_params(labelsize=max(resolved.font_size_pt - 1.0, 6.0), length=2.0)
        ax_ph.set_title(r"(b) Phase $\arg\psi$", loc="left", pad=4.0, fontweight="bold")

        # Panel (c): Precession Rate & Angular Momentum Conservation
        ax_lz = ax_dyn.twinx()
        ax_lz.spines["top"].set_visible(False)
        ax_lz.spines["right"].set_visible(True)
        ax_lz.spines["right"].set_color(resolved.palette[1])
        ax_dyn.spines["left"].set_color(resolved.palette[0])

        seps = np.array([r[0] for r in records], dtype=np.float64)
        unique_seps = np.unique(np.round(seps, 6))

        if unique_seps.size >= 2:
            omegas = np.array([r[1] for r in records], dtype=np.float64)
            lzs = np.array([r[2] for r in records], dtype=np.float64)
            lz_errs = np.array([r[3] for r in records], dtype=np.float64)

            (h_om,) = ax_dyn.plot(
                seps,
                omegas,
                "o-",
                color=resolved.palette[0],
                markerfacecolor=resolved.palette[0],
                markeredgecolor="white",
                markeredgewidth=0.4,
                markersize=3.8,
                lw=1.2,
                label=r"$\Omega(d)$",
                zorder=3,
            )
            h_lz = ax_lz.errorbar(
                seps,
                lzs,
                yerr=lz_errs,
                fmt="s--",
                color=resolved.palette[1],
                markerfacecolor="white",
                markeredgecolor=resolved.palette[1],
                markeredgewidth=0.85,
                markersize=3.4,
                capsize=1.5,
                lw=1.05,
                label=r"$\langle L_z\rangle/(\hbar N)$",
                zorder=3,
            )

            om_lo = min(0.0, float(np.min(omegas)) - 0.05)
            om_hi = max(float(np.max(omegas)) * 1.32, 0.3)
            ax_dyn.set_xlim(float(np.min(seps)) - 0.15, float(np.max(seps)) + 0.15)
            ax_dyn.set_ylim(om_lo, om_hi)
            lz_min = float(np.min(lzs - lz_errs))
            lz_max = float(np.max(lzs + lz_errs))
            lz_pad = max(0.25, 0.35 * (lz_max - lz_min))
            ax_lz.set_ylim(max(-0.2, lz_min - lz_pad), lz_max + lz_pad * 1.4)
            ax_dyn.set_xlabel(r"Vortex separation $d$")
            ax_dyn.set_ylabel(r"Precession $\Omega$", color=resolved.palette[0])
            ax_lz.set_ylabel(r"$\langle L_z\rangle/(\hbar N)$", color=resolved.palette[1])
            ax_dyn.legend(
                handles=[h_om, h_lz],
                labels=[r"$\Omega(d)$", r"$\langle L_z\rangle/(\hbar N)$"],
                loc="upper right",
                labelspacing=0.18,
                handlelength=1.35,
            )
        else:
            valid_p = np.isfinite(phi_hist)
            t_v = times[valid_p]
            dphi = np.unwrap(phi_hist[valid_p]) - phi_hist[valid_p][0] if np.sum(valid_p) >= 2 else np.zeros_like(times)
            (h_phi,) = ax_dyn.plot(
                t_v if np.sum(valid_p) >= 2 else times,
                dphi,
                color=resolved.palette[0],
                lw=1.25,
                label=r"$\Delta\phi(t)$",
                zorder=3,
            )
            (h_lz,) = ax_lz.plot(
                times,
                lz_hist,
                "--",
                color=resolved.palette[1],
                lw=1.1,
                label=r"$\langle L_z\rangle/(\hbar N)$",
                zorder=2,
            )
            dphi_hi = max(float(np.max(np.abs(dphi))) * 1.32, 0.4)
            ax_dyn.set_xlim(0.0, max(float(times[-1]), 0.1) * 1.03)
            ax_dyn.set_ylim(-0.08 * dphi_hi, dphi_hi)
            lz0 = float(lz_hist[0]) if lz_hist.size > 0 else 1.0
            ax_lz.set_ylim(lz0 - 0.35, lz0 + 0.55)
            ax_dyn.set_xlabel(r"Time $t$")
            ax_dyn.set_ylabel(r"Orbit angle $\Delta\phi$ (rad)", color=resolved.palette[0])
            ax_lz.set_ylabel(r"$\langle L_z\rangle/(\hbar N)$", color=resolved.palette[1])
            ax_dyn.legend(
                handles=[h_phi, h_lz],
                labels=[r"$\Delta\phi(t)$", r"$\langle L_z\rangle/(\hbar N)$"],
                loc="upper left",
                labelspacing=0.18,
                handlelength=1.35,
            )

        ax_dyn.tick_params(axis="y", colors=resolved.palette[0])
        ax_lz.tick_params(axis="y", colors=resolved.palette[1])
        ax_dyn.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_dyn.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_lz.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_dyn.set_title("(c)", loc="left", pad=4.0, fontweight="bold")

        if is_wide:
            fig.subplots_adjust(left=0.068, right=0.925, bottom=0.21, top=0.88, wspace=0.42)
        else:
            fig.subplots_adjust(left=0.17, right=0.83, bottom=0.06, top=0.96, hspace=0.40)

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )
