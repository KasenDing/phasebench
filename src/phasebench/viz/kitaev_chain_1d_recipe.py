"""1:1 publication-grade FigureRecipe for the 1D Kitaev topological superconductor chain."""

from __future__ import annotations

from collections.abc import Sequence
import math
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from phasebench.core.contracts import FigureArtifact, JournalStyle, RunArtifact
from phasebench.core.storage import load_run_data
from phasebench.domains.quantum.kitaev_chain_1d import exact_kitaev_bulk_gap, exact_kitaev_dispersion
from phasebench.viz.macros import export_tex_macros
from phasebench.viz.qc import inspect_figure
from phasebench.viz.styles import apply_journal_style, mm_to_inches

_NAVY = "#162D4C"
_TEAL = "#0F766E"
_CRIMSON = "#9E2A2B"
_SLATE = "#475569"
_AMBER = "#B45309"


class KitaevChain1DMajoranaRecipe:
    """Three-panel 1:1 figure: BdG bulk/sweep spectrum, topology/modes, and Majorana edge profile."""

    name = "kitaev_chain_1d_majorana"
    supported_domains = ("quantum",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("KitaevChain1DMajoranaRecipe requires at least one RunArtifact.")
        opts = options or {}
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        resolved = apply_journal_style(style)

        loaded: list[tuple[RunArtifact, dict[str, np.ndarray]]] = []
        for run in runs:
            loaded.append((run, load_run_data(run.data_h5_path)))
        loaded.sort(key=lambda item: float(item[1]["mu"]))

        is_wide = resolved.width_mm >= 130.0
        multi_run = len(loaded) >= 2

        width_in = mm_to_inches(resolved.width_mm)
        height_in = float(opts.get("height_in", width_in * (0.37 if is_wide else 2.08)))

        if is_wide:
            fig, axes = plt.subplots(1, 3, figsize=(width_in, height_in), dpi=300)
        else:
            fig, axes = plt.subplots(3, 1, figsize=(width_in, height_in), dpi=300)
        ax_spec, ax_topo, ax_edge = axes

        legend_fs = max(resolved.font_size_pt - 1.8, 5.5)

        # Representative run for single-point spatial profile (smallest |mu| -> deepest topological)
        rep_run, rep_data = min(loaded, key=lambda item: abs(float(item[1]["mu"])))
        t_val = float(rep_data["t"])
        delta_val = float(rep_data["Delta"])

        # ------------------------------------------------------------------
        # Panel (a): Bulk BdG dispersion (single) or OBC BdG spectrum E(mu) (sweep)
        # ------------------------------------------------------------------
        if not multi_run:
            mu0 = float(rep_data["mu"])
            k_dense = np.linspace(-math.pi, math.pi, 240)
            e_dense = exact_kitaev_dispersion(k_dense, mu=mu0, t=t_val, delta=delta_val)
            k_grid = np.asarray(rep_data["k_grid"], dtype=np.float64)
            e_mesh = np.asarray(rep_data["bulk_e_plus"], dtype=np.float64)
            e0 = float(rep_data["majorana_splitting"])

            ax_spec.plot(k_dense / math.pi, e_dense, "-", lw=1.35, color=_NAVY, label=r"$E_\pm(k)$")
            ax_spec.plot(k_dense / math.pi, -e_dense, "-", lw=1.35, color=_NAVY)
            stride = max(1, len(k_grid) // 16)
            ax_spec.plot(
                k_grid[::stride] / math.pi,
                e_mesh[::stride],
                "o",
                ms=2.4,
                color=_TEAL,
                label="PBC mesh",
            )
            ax_spec.axhline(e0, color=_CRIMSON, lw=1.0, ls="--", label=rf"$E_0={e0:.2e}$")
            ax_spec.axhline(-e0, color=_CRIMSON, lw=1.0, ls="--")
            e_lim = max(float(np.max(e_dense)) * 1.18, 1.5)
            ax_spec.set_xlim(-1.0, 1.0)
            ax_spec.set_ylim(-e_lim, e_lim)
            ax_spec.set_xticks([-1.0, 0.0, 1.0])
            ax_spec.set_xticklabels([r"$-\pi$", r"$0$", r"$\pi$"])
            ax_spec.set_xlabel(r"Momentum $k$")
            ax_spec.set_ylabel(r"Energy $E / t$")
            ax_spec.legend(frameon=False, loc="upper right", fontsize=legend_fs, handlelength=1.15)
            ax_spec.set_title("(a) Bulk BdG bands", loc="left", fontsize=resolved.font_size_pt)
        else:
            mu_vals = np.array([float(d["mu"]) for _, d in loaded], dtype=np.float64)
            # Plot lowest 6 positive/negative OBC BdG levels across mu
            n_show = 5
            for idx_offset in range(n_show):
                pos_curve = []
                neg_curve = []
                for _, d in loaded:
                    ev = np.asarray(d["obc_eigenvalues"], dtype=np.float64)
                    half = len(ev) // 2
                    pos_curve.append(float(ev[half + idx_offset]))
                    neg_curve.append(float(ev[half - 1 - idx_offset]))
                is_zero_pair = idx_offset == 0
                col = _CRIMSON if is_zero_pair else _NAVY
                lw = 1.45 if is_zero_pair else 0.75
                alpha = 1.0 if is_zero_pair else 0.55
                lbl = r"$\pm E_0$ (OBC)" if is_zero_pair else (r"Bulk modes" if idx_offset == 1 else None)
                ax_spec.plot(mu_vals / t_val, pos_curve, "-o" if is_zero_pair else "-", ms=2.6, lw=lw, color=col, alpha=alpha, label=lbl)
                ax_spec.plot(mu_vals / t_val, neg_curve, "-o" if is_zero_pair else "-", ms=2.6, lw=lw, color=col, alpha=alpha)

            # Exact bulk gap envelope
            mu_dense = np.linspace(float(mu_vals[0]), float(mu_vals[-1]), 160)
            gap_dense = np.array([exact_kitaev_bulk_gap(float(m), t=t_val, delta=delta_val) for m in mu_dense])
            ax_spec.plot(mu_dense / t_val, gap_dense, "--", lw=0.95, color=_TEAL, label=r"$\pm\Delta_{\mathrm{bulk}}$")
            ax_spec.plot(mu_dense / t_val, -gap_dense, "--", lw=0.95, color=_TEAL)
            ax_spec.axvline(2.0, color=_SLATE, lw=0.8, ls=":")
            if float(mu_vals[0]) < -1.8 * t_val:
                ax_spec.axvline(-2.0, color=_SLATE, lw=0.8, ls=":")
            ax_spec.xaxis.set_major_locator(MaxNLocator(4))
            ax_spec.set_xlabel(r"Chemical potential $\mu / t$")
            ax_spec.set_ylabel(r"OBC energy $E_n / t$")
            ax_spec.legend(frameon=False, loc="upper left", fontsize=legend_fs, handlelength=1.15)
            ax_spec.set_title("(a) OBC BdG spectrum", loc="left", fontsize=resolved.font_size_pt)

        if is_wide:
            ax_spec.set_box_aspect(1.0)

        # ------------------------------------------------------------------
        # Panel (b): OBC eigenvalue ladder (single) or Z2 & edge weight vs mu (sweep)
        # ------------------------------------------------------------------
        if not multi_run:
            ev = np.asarray(rep_data["obc_eigenvalues"], dtype=np.float64)
            half = len(ev) // 2
            window = min(10, half)
            idx = np.arange(-window, window)
            ev_win = ev[half - window : half + window]
            gap_ex = float(rep_data["bulk_gap_exact"])

            ax_topo.axhspan(-gap_ex, gap_ex, color=_TEAL, alpha=0.10, linewidth=0.0, label="Bulk gap")
            ax_topo.plot(idx, ev_win, "o", ms=3.0, color=_NAVY, label="OBC modes")
            ax_topo.plot([-1, 0], [ev[half - 1], ev[half]], "s", ms=4.2, color=_CRIMSON, label="Majorana pair")
            ax_topo.axhline(0.0, color=_SLATE, lw=0.75, ls=":")
            ax_topo.xaxis.set_major_locator(MaxNLocator(4))
            ax_topo.set_xlabel(r"Mode index $n - L$")
            ax_topo.set_ylabel(r"Energy $E_n / t$")
            ax_topo.legend(frameon=False, loc="upper left", fontsize=legend_fs, handlelength=1.1)
            ax_topo.set_title("(b) Midgap zero modes", loc="left", fontsize=resolved.font_size_pt)
        else:
            mu_vals = np.array([float(d["mu"]) for _, d in loaded], dtype=np.float64)
            z2_vals = np.array([float(d["z2_invariant"]) for _, d in loaded], dtype=np.float64)
            edge_vals = np.array([float(d["edge_weight"]) for _, d in loaded], dtype=np.float64)

            ax_topo.step(mu_vals / t_val, z2_vals, where="mid", lw=1.35, color=_NAVY, label=r"$\mathbb{Z}_2$ index $\nu$")
            ax_topo.plot(mu_vals / t_val, edge_vals, "-s", ms=3.2, lw=1.2, color=_CRIMSON, label=r"Edge weight $w_{\mathrm{edge}}$")
            ax_topo.axvline(2.0, color=_SLATE, lw=0.8, ls=":", label=r"$|\mu|=2t$")
            if float(mu_vals[0]) < -1.8 * t_val:
                ax_topo.axvline(-2.0, color=_SLATE, lw=0.8, ls=":")
            ax_topo.set_ylim(-0.08, 1.15)
            ax_topo.set_yticks([0.0, 0.5, 1.0])
            ax_topo.xaxis.set_major_locator(MaxNLocator(4))
            ax_topo.set_xlabel(r"Chemical potential $\mu / t$")
            ax_topo.set_ylabel(r"Invariant / weight")
            ax_topo.legend(frameon=False, loc="upper right", fontsize=legend_fs, handlelength=1.15)
            ax_topo.set_title("(b) Topological phase", loc="left", fontsize=resolved.font_size_pt)

        if is_wide:
            ax_topo.set_box_aspect(1.0)

        # ------------------------------------------------------------------
        # Panel (c): Real-space Majorana A/B boundary localization profile
        # ------------------------------------------------------------------
        sites = np.asarray(rep_data["sites"], dtype=np.int64)
        prob_a = np.asarray(rep_data["majorana_a_prob"], dtype=np.float64)
        prob_b = np.asarray(rep_data["majorana_b_prob"], dtype=np.float64)
        mu_rep = float(rep_data["mu"])
        w_edge_rep = float(rep_data["edge_weight"])

        ax_edge.plot(sites, prob_a, "-o", ms=2.2, lw=1.25, color=_TEAL, label=r"$|\gamma_{j,A}|^2$")
        ax_edge.plot(sites, prob_b, "-s", ms=2.2, lw=1.25, color=_CRIMSON, label=r"$|\gamma_{j,B}|^2$")
        ax_edge.fill_between(sites, 0.0, prob_a, color=_TEAL, alpha=0.14, linewidth=0.0)
        ax_edge.fill_between(sites, 0.0, prob_b, color=_CRIMSON, alpha=0.14, linewidth=0.0)
        y_top = max(float(np.max(prob_a)), float(np.max(prob_b))) * 1.24
        ax_edge.set_xlim(1, int(sites[-1]))
        ax_edge.set_ylim(0.0, max(y_top, 0.12))
        ax_edge.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax_edge.set_xlabel(r"Site index $j$")
        ax_edge.set_ylabel(r"Majorana weight")
        ax_edge.legend(frameon=False, loc="upper center", fontsize=legend_fs, handlelength=1.1)
        ax_edge.set_title(
            rf"(c) Edge modes ($\mu={mu_rep:g}$, $w={w_edge_rep:.2f}$)" if is_wide else "(c) Majorana edge profile",
            loc="left",
            fontsize=resolved.font_size_pt,
        )

        if is_wide:
            ax_edge.set_box_aspect(1.0)

        # Explicit margins avoid tight_layout warnings with fixed square box aspects.
        if is_wide:
            fig.subplots_adjust(left=0.08, right=0.975, top=0.88, bottom=0.20, wspace=0.42)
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
