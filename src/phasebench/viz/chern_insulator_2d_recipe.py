"""1:1 publication-grade FigureRecipe for the 2D QWZ Chern insulator."""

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
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from phasebench.core.contracts import FigureArtifact, JournalStyle, RunArtifact
from phasebench.core.storage import load_run_data
from phasebench.domains.quantum.chern_insulator_2d import (
    exact_qwz_bulk_gap,
    exact_qwz_chern_number,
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


class ChernInsulator2DTopologyRecipe:
    """Renders BZ Berry curvature map, ribbon chiral edge dispersion, and C(m) phase diagram."""

    name = "chern_insulator_2d_topology"
    supported_domains = ("quantum",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError(
                "ChernInsulator2DTopologyRecipe requires at least one RunArtifact"
            )
        opts = options or {}
        resolved = apply_journal_style(style)

        records: list[tuple[float, float, float, float]] = []
        best_snap_score: float | None = None
        snap_data: dict[str, np.ndarray] | None = None
        snap_m = -1.0
        snap_t = 1.0
        snap_c = 1

        for run in runs:
            phys = _load_physics_cfg(run)
            t = float(phys.get("t", 1.0))
            m = float(phys.get("m", -1.0))

            data = load_run_data(run.data_h5_path)

            obs_c = run.observables.get("quantum.chern_number")
            if obs_c is not None and isinstance(obs_c.value, (int, float)):
                c_val = float(obs_c.value)
            else:
                c_val = float(exact_qwz_chern_number(m))

            obs_gap = run.observables.get("quantum.bulk_gap")
            if obs_gap is not None and isinstance(obs_gap.value, (int, float)):
                gap_val = float(obs_gap.value)
            else:
                lower = np.asarray(data["bulk_lower_band"], dtype=np.float64)
                upper = np.asarray(data["bulk_upper_band"], dtype=np.float64)
                gap_val = float(np.min(upper - lower))

            records.append((m, t, c_val, gap_val / max(t, 1e-12)))

            # Prefer topological snapshot closest to m = -1.0 (deep C = +1 phase)
            score = abs(m + 1.0) + (3.0 if abs(c_val) < 0.5 else 0.0)
            if best_snap_score is None or score < best_snap_score:
                best_snap_score = score
                snap_data = {k: np.asarray(data[k], dtype=np.float64) for k in data}
                snap_m = m
                snap_t = t
                snap_c = int(round(c_val))

        records.sort(key=lambda item: item[0])
        m_vals = np.array([rec[0] for rec in records], dtype=np.float64)
        c_vals = np.array([rec[2] for rec in records], dtype=np.float64)
        gap_vals = np.array([rec[3] for rec in records], dtype=np.float64)

        assert snap_data is not None

        width_in = mm_to_inches(resolved.width_mm)
        is_wide = resolved.width_mm >= 120.0
        if is_wide:
            height_in = float(opts.get("height_in", width_in * 0.35))
            fig, (ax_bz, ax_rib, ax_phase) = plt.subplots(
                1,
                3,
                figsize=(width_in, height_in),
                gridspec_kw={"width_ratios": [1.14, 1.02, 1.08]},
            )
        else:
            height_in = float(opts.get("height_in", width_in * 1.72))
            fig, (ax_bz, ax_rib, ax_phase) = plt.subplots(
                3,
                1,
                figsize=(width_in, height_in),
                gridspec_kw={"height_ratios": [1.08, 1.0, 1.02]},
            )

        # Panel (a): Brillouin Zone FHS Berry Curvature Heatmap
        omega_fhs = snap_data["berry_curvature_fhs"]
        vmax = max(float(np.max(np.abs(omega_fhs))), 0.25)
        norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
        im = ax_bz.imshow(
            omega_fhs.T,
            origin="lower",
            extent=[-1.0, 1.0, -1.0, 1.0],
            cmap="RdBu_r",
            norm=norm,
            interpolation="bicubic",
            aspect="equal",
        )
        cbar = fig.colorbar(im, ax=ax_bz, fraction=0.048, pad=0.04)
        cbar.set_label(r"$\Omega_{xy}^-(\mathbf{k})$", labelpad=2.0)
        cbar.ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        cbar.outline.set_linewidth(0.6)

        ax_bz.set_xticks([-1.0, 0.0, 1.0])
        ax_bz.set_xticklabels([r"$-\pi$", r"$0$", r"$\pi$"])
        ax_bz.set_yticks([-1.0, 0.0, 1.0])
        ax_bz.set_yticklabels([r"$-\pi$", r"$0$", r"$\pi$"])
        ax_bz.set_xlabel(r"$k_x$")
        ax_bz.set_ylabel(r"$k_y$")
        ax_bz.text(
            0.05,
            0.94,
            "(a)",
            transform=ax_bz.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.2},
        )
        ax_bz.text(
            0.95,
            0.06,
            rf"$m={snap_m:+.1f},\; C={snap_c:+d}$",
            transform=ax_bz.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.5 if is_wide else 7.0,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.4},
        )

        # Panel (b): Ribbon Band Structure E(k_x)/t & Chiral Edge Modes
        rib_kx = snap_data["ribbon_kx"] / math.pi
        rib_evals = snap_data["ribbon_evals"] / snap_t
        rib_edge_w = snap_data["ribbon_edge_weights"]
        n_bands = rib_evals.shape[1]

        ax_rib.axhline(0.0, color="#CBD5E1", lw=0.75, ls="--", zorder=0)

        for b_idx in range(n_bands):
            e_band = rib_evals[:, b_idx]
            w_band = rib_edge_w[:, b_idx]
            # Plot bulk continuum in muted slate
            ax_rib.plot(
                rib_kx,
                e_band,
                color="#94A3B8",
                lw=0.55,
                alpha=0.72,
                zorder=1,
            )
            # Highlight strongly edge-localized segments in burgundy crimson
            edge_mask = w_band >= 0.45
            if np.any(edge_mask):
                e_masked = np.where(edge_mask, e_band, np.nan)
                ax_rib.plot(
                    rib_kx,
                    e_masked,
                    color=resolved.palette[2],
                    lw=1.45,
                    zorder=4,
                )

        e_max = max(float(np.max(np.abs(rib_evals))), 3.0)
        ax_rib.set_xlim(-1.0, 1.0)
        ax_rib.set_ylim(-e_max * 1.08, e_max * 1.34)
        ax_rib.set_xticks([-1.0, 0.0, 1.0])
        ax_rib.set_xticklabels([r"$-\pi$", r"$0$", r"$\pi$"])
        ax_rib.set_xlabel(r"$k_x$")
        ax_rib.set_ylabel(r"$E / t$")
        ax_rib.yaxis.set_major_locator(MaxNLocator(nbins=5))

        rib_handles = [
            Line2D([0], [0], color="#94A3B8", lw=0.9, label="Bulk"),
            Line2D([0], [0], color=resolved.palette[2], lw=1.45, label="Chiral edge"),
        ]
        ax_rib.legend(
            handles=rib_handles,
            loc="upper right",
            labelspacing=0.16,
            handlelength=1.15,
            borderaxespad=0.25,
        )
        ax_rib.text(
            0.04,
            0.94,
            "(b)",
            transform=ax_rib.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
        )

        # Panel (c): Topological Phase Diagram C(m) & Exact Bulk Gap Delta(m)/t
        m_lo = min(-3.0, float(np.min(m_vals)) - 0.3)
        m_hi = max(3.0, float(np.max(m_vals)) + 0.3)
        m_grid = np.linspace(m_lo, m_hi, 600, dtype=np.float64)
        c_exact_grid = np.array([exact_qwz_chern_number(float(mv)) for mv in m_grid], dtype=float)
        gap_exact_grid = np.array(
            [exact_qwz_bulk_gap(float(mv), t=1.0) for mv in m_grid], dtype=float
        )

        for mc in (-2.0, 0.0, 2.0):
            ax_phase.axvline(mc, color="#CBD5E1", lw=0.75, ls=":", zorder=0)

        line_c = ax_phase.step(
            m_grid,
            c_exact_grid,
            where="mid",
            color=resolved.palette[0],
            lw=1.25,
            label=r"Exact $C(m)$",
            zorder=2,
        )
        pts_c = ax_phase.plot(
            m_vals,
            c_vals,
            linestyle="none",
            marker="o",
            markersize=3.6,
            color=resolved.palette[0],
            markerfacecolor=resolved.palette[0],
            markeredgecolor="white",
            markeredgewidth=0.45,
            label="FHS $C$",
            zorder=4,
        )

        ax_gap = ax_phase.twinx()
        ax_gap.spines["top"].set_visible(False)
        ax_gap.spines["right"].set_visible(True)
        ax_gap.spines["right"].set_color(resolved.palette[1])
        ax_gap.tick_params(axis="y", colors=resolved.palette[1])

        line_gap = ax_gap.plot(
            m_grid,
            gap_exact_grid,
            color=resolved.palette[1],
            lw=1.1,
            ls="--",
            label=r"Gap $\Delta / t$",
            zorder=2,
        )
        ax_gap.plot(
            m_vals,
            gap_vals,
            linestyle="none",
            marker="D",
            markersize=3.0,
            color=resolved.palette[1],
            markerfacecolor="white",
            markeredgecolor=resolved.palette[1],
            markeredgewidth=0.7,
            zorder=3,
        )

        ax_phase.set_xlim(m_lo, m_hi)
        ax_phase.set_ylim(-1.32, 1.88)
        ax_phase.set_yticks([-1, 0, 1])
        ax_phase.set_xlabel(r"Dirac mass $m$")
        ax_phase.set_ylabel(r"Chern number $C$")
        ax_phase.xaxis.set_major_locator(MaxNLocator(nbins=5))

        gap_top = max(float(np.max(gap_exact_grid)), float(np.max(gap_vals)), 2.2)
        ax_gap.set_ylim(-0.1, gap_top * 1.48)
        ax_gap.set_ylabel(r"Bulk gap $\Delta / t$", color=resolved.palette[1])
        ax_gap.yaxis.set_major_locator(MaxNLocator(nbins=4))

        phase_handles = [line_c[0], pts_c[0], line_gap[0]]
        phase_labels = [h.get_label() for h in phase_handles]
        ax_phase.legend(
            phase_handles,
            phase_labels,
            loc="upper right",
            ncol=1 if is_wide else 3,
            columnspacing=0.7,
            labelspacing=0.14,
            handlelength=1.1,
            borderaxespad=0.22,
            frameon=True,
            facecolor="white",
            edgecolor="none",
            framealpha=0.88,
        )
        ax_phase.text(
            0.04,
            0.94,
            "(c)",
            transform=ax_phase.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
        )

        if is_wide:
            fig.subplots_adjust(left=0.068, right=0.928, bottom=0.22, top=0.94, wspace=0.42)
        else:
            fig.subplots_adjust(left=0.18, right=0.83, bottom=0.068, top=0.975, hspace=0.38)

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )
