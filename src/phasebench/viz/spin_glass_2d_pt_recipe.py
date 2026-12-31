"""1:1 publication-grade FigureRecipe for 2D Edwards-Anderson spin glass (parallel tempering)."""

from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from phasebench.core.contracts import FigureArtifact, JournalStyle, RunArtifact
from phasebench.core.storage import load_run_data
from phasebench.viz.recipes import _save_and_qc
from phasebench.viz.styles import apply_journal_style, mm_to_inches


def _load_physics_and_grid_cfg(run: RunArtifact) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read physics and active grid parameters from persisted run metadata.json or spec_path."""
    meta_path = run.data_h5_path.parent / "metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        spec = meta.get("spec", {})
        profile = str(meta.get("profile", "web_preview"))
        if isinstance(spec, dict):
            phys = dict(spec.get("physics", {}))
            profiles = spec.get("compute_profiles", {})
            grid = dict(profiles.get(profile, {})) if isinstance(profiles, dict) else {}
            return phys, grid
    if run.spec_path.exists():
        spec = yaml.safe_load(run.spec_path.read_text(encoding="utf-8"))
        if isinstance(spec, dict):
            phys = dict(spec.get("physics", {}))
            profiles = spec.get("compute_profiles", {})
            grid = dict(profiles.get("web_preview", {})) if isinstance(profiles, dict) else {}
            return phys, grid
    return {}, {}


class SpinGlass2DPTOverlapRecipe:
    """Renders 2D EA spin-glass overlap/frustration snapshot, P(q) distributions, and PT replica trajectories."""

    name = "spin_glass_2d_pt_overlap"
    supported_domains = ("statphys",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("SpinGlass2DPTOverlapRecipe requires at least one RunArtifact")
        opts = options or {}
        resolved = apply_journal_style(style)

        records: list[dict[str, Any]] = []
        for run in runs:
            phys, grid = _load_physics_and_grid_cfg(run)
            p_afm = float(phys.get("p_afm", 0.5))
            bond_mode = str(phys.get("bond_mode", "bimodal"))
            data = load_run_data(run.data_h5_path)
            arrs = {k: np.asarray(data[k], dtype=np.float64) for k in data}
            frust_map = arrs["last_frustration_map"]
            frust_frac = float(np.mean(frust_map))

            obs_swap = run.observables.get("statphys.pt_swap_acceptance")
            mean_swap = (
                float(obs_swap.value)
                if obs_swap is not None and isinstance(obs_swap.value, (int, float))
                else float(np.mean(arrs["swap_acceptance"]))
            )
            obs_qea = run.observables.get("statphys.ea_order_parameter")
            q_ea_low = (
                float(obs_qea.value)
                if obs_qea is not None and isinstance(obs_qea.value, (int, float))
                else float(arrs["q_ea_vs_T"][0])
            )
            records.append(
                {
                    "p_afm": p_afm,
                    "bond_mode": bond_mode,
                    "L": int(arrs["last_overlap_field"].shape[0]),
                    "frust_frac": frust_frac,
                    "mean_swap": mean_swap,
                    "q_ea_low": q_ea_low,
                    "n_measure": int(grid.get("n_measure", 480)),
                    "data": arrs,
                }
            )

        # Select the most frustrated run (highest frustration / p_afm) as the primary glass specimen
        records.sort(key=lambda r: (r["frust_frac"], r["p_afm"]))
        glass_rec = records[-1]
        gdata = glass_rec["data"]

        width_in = mm_to_inches(resolved.width_mm)
        is_wide = resolved.width_mm >= 120.0
        if is_wide:
            height_in = float(opts.get("height_in", width_in * 0.35))
            fig, (ax_snap, ax_pq, ax_pt) = plt.subplots(
                1,
                3,
                figsize=(width_in, height_in),
                gridspec_kw={"width_ratios": [1.02, 1.08, 1.12]},
            )
        else:
            height_in = float(opts.get("height_in", width_in * 1.72))
            fig, (ax_snap, ax_pq, ax_pt) = plt.subplots(
                3,
                1,
                figsize=(width_in, height_in),
                gridspec_kw={"height_ratios": [1.06, 1.0, 1.04]},
            )

        navy = resolved.palette[0]
        crimson = resolved.palette[1]
        teal = resolved.palette[2]
        slate = "#64748B"

        # ------------------------------------------------------------------
        # Panel (a): Site Overlap Field q_i = s_i^(A) s_i^(B) & Frustrated Plaquettes
        # ------------------------------------------------------------------
        overlap_field = gdata["last_overlap_field"]
        frust_map = gdata["last_frustration_map"]
        L = int(overlap_field.shape[0])

        overlap_cmap = ListedColormap(["#D9E4F0", navy])
        ax_snap.imshow(
            (overlap_field > 0.0).astype(np.float64),
            origin="lower",
            extent=[0.0, float(L), 0.0, float(L)],
            cmap=overlap_cmap,
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
            aspect="equal",
            zorder=1,
        )
        # Subtle cell gridlines for crisp spin-lattice readability
        for idx in range(1, L):
            ax_snap.axvline(float(idx), color="white", lw=0.45, alpha=0.65, zorder=2)
            ax_snap.axhline(float(idx), color="white", lw=0.45, alpha=0.65, zorder=2)

        # Mark frustrated plaquettes (Wilson loop P_square < 0) at plaquette centers
        fr_rows, fr_cols = np.where(frust_map > 0.5)
        if len(fr_rows) > 0:
            ax_snap.scatter(
                fr_cols.astype(np.float64) + 0.5,
                fr_rows.astype(np.float64) + 0.5,
                s=20.0 if is_wide else 24.0,
                marker="D",
                facecolor=crimson,
                edgecolor="white",
                linewidths=0.55,
                zorder=4,
            )

        ax_snap.set_xlim(0.0, float(L))
        ax_snap.set_ylim(0.0, float(L))
        tick_mid = L // 2
        ax_snap.set_xticks([0.0, float(tick_mid), float(L)])
        ax_snap.set_xticklabels(["0", str(tick_mid), str(L)])
        ax_snap.set_yticks([0.0, float(tick_mid), float(L)])
        ax_snap.set_yticklabels(["0", str(tick_mid), str(L)])
        ax_snap.set_xlabel(r"Site $x$")
        ax_snap.set_ylabel(r"Site $y$")
        ax_snap.text(
            0.05,
            0.94,
            "(a)",
            transform=ax_snap.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.84, "pad": 1.2},
            zorder=5,
        )
        ax_snap.text(
            0.95,
            0.06,
            rf"$q_i=\pm 1,\;f_{{\mathrm{{frust}}}}={glass_rec['frust_frac']:.2f}$",
            transform=ax_snap.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.0 if is_wide else 6.6,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 1.4},
            zorder=5,
        )

        # ------------------------------------------------------------------
        # Panel (b): Spin Overlap Distribution P(q) across Temperatures
        # ------------------------------------------------------------------
        temps = gdata["temperatures"]
        q_centers = gdata["q_hist_centers"]
        p_low = gdata["q_hist_low_density"]
        p_mid = gdata["q_hist_mid_density"]
        p_high = gdata["q_hist_high_density"]
        mid_idx = len(temps) // 2

        ax_pq.axvline(0.0, color="#CBD5E1", lw=0.75, ls=":", zorder=0)
        ax_pq.fill_between(q_centers, 0.0, p_low, color=navy, alpha=0.14, zorder=1)
        ax_pq.plot(
            q_centers,
            p_low,
            color=navy,
            lw=1.35,
            label=rf"$T={temps[0]:.2f}$",
            zorder=4,
        )
        ax_pq.plot(
            q_centers,
            p_mid,
            color=teal,
            lw=1.15,
            label=rf"$T={temps[mid_idx]:.2f}$",
            zorder=3,
        )
        ax_pq.plot(
            q_centers,
            p_high,
            color=slate,
            lw=1.05,
            ls="--",
            label=rf"$T={temps[-1]:.2f}$",
            zorder=2,
        )

        y_max = max(float(np.max(p_low)), float(np.max(p_mid)), float(np.max(p_high)), 0.8)
        ax_pq.set_xlim(-1.02, 1.02)
        ax_pq.set_ylim(0.0, y_max * 1.32)
        ax_pq.set_xticks([-1.0, 0.0, 1.0])
        ax_pq.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_pq.set_xlabel(r"Replica overlap $q$")
        ax_pq.set_ylabel(r"Density $P(q)$")
        ax_pq.legend(
            loc="upper right",
            labelspacing=0.16,
            handlelength=1.15,
            borderaxespad=0.22,
            frameon=True,
            facecolor="white",
            edgecolor="none",
            framealpha=0.88,
        )
        ax_pq.text(
            0.04,
            0.94,
            "(b)",
            transform=ax_pq.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
        )

        # ------------------------------------------------------------------
        # Panel (c): Parallel Tempering Replica Temperature Trajectory
        # ------------------------------------------------------------------
        trace = np.asarray(gdata["replica_temp_trace"], dtype=np.int64)
        n_frames, n_walkers = trace.shape
        x_steps = np.linspace(0.0, 1.0, n_frames) if n_frames > 1 else np.array([0.0])

        # Highlight 3 representative walkers spanning the temperature ladder
        w_cold = 0
        w_mid = n_walkers // 2
        w_hot = n_walkers - 1
        highlighted = [
            (w_cold, navy, 1.25, 0.95, r"$w_0$"),
            (w_mid, teal, 1.05, 0.90, rf"$w_{{{w_mid}}}$"),
            (w_hot, crimson, 1.05, 0.88, rf"$w_{{{w_hot}}}$"),
        ]
        highlight_ids = {w_cold, w_mid, w_hot}

        # Faint background walkers to show full ladder mixing
        for w_idx in range(n_walkers):
            if w_idx in highlight_ids:
                continue
            slot_idx = np.clip(trace[:, w_idx], 0, len(temps) - 1)
            ax_pt.plot(
                x_steps,
                temps[slot_idx],
                color="#CBD5E1",
                lw=0.45,
                alpha=0.45,
                zorder=1,
            )

        for w_idx, color, lw, alpha, lbl in highlighted:
            slot_idx = np.clip(trace[:, w_idx], 0, len(temps) - 1)
            ax_pt.plot(
                x_steps,
                temps[slot_idx],
                color=color,
                lw=lw,
                alpha=alpha,
                label=lbl,
                zorder=3,
            )

        ax_pt.axhline(float(temps[0]), color="#E2E8F0", lw=0.65, ls=":", zorder=0)
        ax_pt.axhline(float(temps[-1]), color="#E2E8F0", lw=0.65, ls=":", zorder=0)
        ax_pt.set_xlim(0.0, 1.0)
        t_span = float(temps[-1] - temps[0])
        ax_pt.set_ylim(float(temps[0]) - 0.08 * t_span, float(temps[-1]) + 0.30 * t_span)
        ax_pt.set_xticks([0.0, 0.5, 1.0])
        ax_pt.set_xticklabels(["0", "0.5", "1.0"])
        ax_pt.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_pt.set_xlabel(r"Normalized MC progress $t / t_{\max}$")
        ax_pt.set_ylabel(r"Replica temperature $T / J$")
        ax_pt.legend(
            loc="upper right",
            ncol=3,
            columnspacing=0.65,
            handlelength=1.0,
            borderaxespad=0.22,
            frameon=True,
            facecolor="white",
            edgecolor="none",
            framealpha=0.88,
        )
        ax_pt.text(
            0.04,
            0.94,
            "(c)",
            transform=ax_pt.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
        )
        ax_pt.text(
            0.96,
            0.06,
            rf"$\bar{{A}}_{{\mathrm{{swap}}}}={glass_rec['mean_swap']:.2f}$",
            transform=ax_pt.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.1 if is_wide else 6.6,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 1.3},
            zorder=5,
        )

        if is_wide:
            fig.subplots_adjust(left=0.068, right=0.98, bottom=0.22, top=0.94, wspace=0.38)
        else:
            fig.subplots_adjust(left=0.18, right=0.95, bottom=0.068, top=0.975, hspace=0.40)

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )
