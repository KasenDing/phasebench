"""1:1 publication-grade FigureRecipe for 2D Swendsen-Wang FK cluster dynamics."""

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
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from phasebench.core.contracts import FigureArtifact, JournalStyle, RunArtifact
from phasebench.core.storage import load_run_data
from phasebench.domains.statphys.swendsen_wang_2d import ONSAGER_TC, integrated_autocorr_time
from phasebench.viz.recipes import _save_and_qc
from phasebench.viz.styles import apply_journal_style, mm_to_inches


def _load_physics_and_grid(run: RunArtifact) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read physics and grid settings from persisted metadata.json or spec_path."""
    meta_path = run.data_h5_path.parent / "metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        spec = meta.get("spec", {})
        profile = str(meta.get("profile", "web_preview"))
        if isinstance(spec, dict):
            phys = dict(spec.get("physics", {}))
            grid = dict(spec.get("compute_profiles", {}).get(profile, {}))
            return phys, grid
    if run.spec_path.exists():
        spec = yaml.safe_load(run.spec_path.read_text(encoding="utf-8"))
        if isinstance(spec, dict):
            phys = dict(spec.get("physics", {}))
            profiles = spec.get("compute_profiles", {})
            grid = dict(profiles.get("web_preview", next(iter(profiles.values()), {})))
            return phys, grid
    return {}, {}


def _rank_color_map(labels: np.ndarray, cluster_sizes: np.ndarray) -> np.ndarray:
    """Map FK cluster labels into 6 visual tiers: top-4 clusters, other multi-site, singletons."""
    n_comp = int(cluster_sizes.size)
    order = np.argsort(-cluster_sizes, kind="stable")
    tier = np.zeros(n_comp, dtype=np.int8)
    for rank, cid in enumerate(order):
        sz = int(cluster_sizes[cid])
        if sz <= 1:
            tier[cid] = 0
        elif rank == 0:
            tier[cid] = 5
        elif rank == 1:
            tier[cid] = 4
        elif rank == 2:
            tier[cid] = 3
        elif rank == 3:
            tier[cid] = 2
        else:
            tier[cid] = 1
    return tier[labels]


class SwendsenWang2DClusterRecipe:
    """Renders SW critical autocorrelation decay, FK susceptibility & largest cluster, and FK snapshot."""

    name = "swendsen_wang_2d_cluster_dynamics"
    supported_domains = ("statphys",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("SwendsenWang2DClusterRecipe requires at least one RunArtifact")
        opts = options or {}
        resolved = apply_journal_style(style)

        records: list[tuple[float, float, float, float, float]] = []
        best_snap_dist: float | None = None
        snap_lags: np.ndarray | None = None
        snap_rho_e: np.ndarray | None = None
        snap_rho_m: np.ndarray | None = None
        snap_tau_e = 1.0
        snap_tau_m = 1.0
        snap_labels: np.ndarray | None = None
        snap_sizes: np.ndarray | None = None
        snap_L = 24
        snap_t_ratio = 1.0

        for run in runs:
            phys, grid = _load_physics_and_grid(run)
            coupling_j = float(phys.get("J", 1.0))
            k_b = float(phys.get("kB", 1.0))
            temp = float(phys.get("temperature", ONSAGER_TC))
            tc = ONSAGER_TC * coupling_j / k_b
            t_ratio = temp / tc if tc > 0.0 else temp

            data = load_run_data(run.data_h5_path)
            labels = np.asarray(data["final_cluster_labels"], dtype=np.int32)
            sizes = np.asarray(data["final_cluster_sizes"], dtype=np.int64)
            lattice_size = int(grid.get("L", labels.shape[0]))

            obs_chi = run.observables.get("statphys.sw_fk_susceptibility")
            if obs_chi is not None and isinstance(obs_chi.value, (int, float)):
                chi_val = float(obs_chi.value)
                chi_err = float(obs_chi.stderr or 0.0)
            else:
                chi_s = np.asarray(data["fk_susceptibility_series"], dtype=np.float64)
                chi_val = float(np.mean(chi_s))
                chi_err = float(np.std(chi_s, ddof=1) / np.sqrt(max(1, chi_s.size)))

            obs_frac = run.observables.get("statphys.sw_largest_cluster_frac")
            if obs_frac is not None and isinstance(obs_frac.value, (int, float)):
                frac_val = float(obs_frac.value)
                frac_err = float(obs_frac.stderr or 0.0)
            else:
                frac_s = np.asarray(data["largest_cluster_frac_series"], dtype=np.float64)
                frac_val = float(np.mean(frac_s))
                frac_err = float(np.std(frac_s, ddof=1) / np.sqrt(max(1, frac_s.size)))

            records.append((t_ratio, chi_val, chi_err, frac_val, frac_err))

            dist_tc = abs(t_ratio - 1.0)
            if best_snap_dist is None or dist_tc < best_snap_dist:
                best_snap_dist = dist_tc
                snap_lags = np.asarray(data["autocorr_lags"], dtype=np.int32)
                snap_rho_e = np.asarray(data["autocorr_energy"], dtype=np.float64)
                snap_rho_m = np.asarray(data["autocorr_abs_mag"], dtype=np.float64)
                obs_tau = run.observables.get("statphys.sw_autocorr_time")
                if obs_tau is not None and isinstance(obs_tau.value, (int, float)):
                    snap_tau_e = float(obs_tau.value)
                else:
                    snap_tau_e, _ = integrated_autocorr_time(
                        np.asarray(data["energy_per_spin"], dtype=np.float64)
                    )
                snap_tau_m, _ = integrated_autocorr_time(
                    np.asarray(data["abs_magnetization"], dtype=np.float64)
                )
                snap_labels = labels
                snap_sizes = sizes
                snap_L = lattice_size
                snap_t_ratio = t_ratio

        records.sort(key=lambda item: item[0])
        t_ratios = np.array([r[0] for r in records], dtype=np.float64)
        chi_vals = np.array([r[1] for r in records], dtype=np.float64)
        chi_errs = np.array([r[2] for r in records], dtype=np.float64)
        frac_vals = np.array([r[3] for r in records], dtype=np.float64)
        frac_errs = np.array([r[4] for r in records], dtype=np.float64)

        width_in = mm_to_inches(resolved.width_mm)
        is_wide = resolved.width_mm >= 120.0
        if is_wide:
            height_in = float(opts.get("height_in", width_in * 0.34))
            fig, (ax_acf, ax_chi, ax_lat) = plt.subplots(
                1,
                3,
                figsize=(width_in, height_in),
                gridspec_kw={"width_ratios": [1.12, 1.18, 0.98]},
            )
        else:
            height_in = float(opts.get("height_in", width_in * 1.68))
            fig, (ax_acf, ax_chi, ax_lat) = plt.subplots(
                3,
                1,
                figsize=(width_in, height_in),
                gridspec_kw={"height_ratios": [1.0, 1.02, 1.12]},
            )

        # Panel (a): Critical Autocorrelation Decay rho(k) at T ~ Tc
        assert snap_lags is not None and snap_rho_e is not None and snap_rho_m is not None
        k_max = min(18, int(snap_lags.size) - 1)
        ks = snap_lags[: k_max + 1]
        re = snap_rho_e[: k_max + 1]
        rm = snap_rho_m[: k_max + 1]

        ax_acf.axhline(0.0, color="#64748B", lw=0.75, ls=":", zorder=1)
        ax_acf.axvline(
            snap_tau_e,
            color=resolved.palette[2],
            lw=0.9,
            ls="--",
            label=rf"$\tau_{{\mathrm{{int}}}}={snap_tau_e:.2f}$",
            zorder=1,
        )
        ax_acf.plot(
            ks,
            re,
            "o-",
            color=resolved.palette[0],
            markerfacecolor=resolved.palette[0],
            markeredgecolor="white",
            markeredgewidth=0.35,
            markersize=3.2,
            lw=1.15,
            label=r"$\rho_E(k)$",
            zorder=3,
        )
        ax_acf.plot(
            ks,
            rm,
            "s--",
            color=resolved.palette[1],
            markerfacecolor="white",
            markeredgecolor=resolved.palette[1],
            markeredgewidth=0.8,
            markersize=3.0,
            lw=1.05,
            label=r"$\rho_{|m|}(k)$",
            zorder=2,
        )

        rho_lo = min(-0.18, float(np.min(np.concatenate((re, rm)))) - 0.08)
        ax_acf.set_xlim(-0.4, float(k_max) + 0.4)
        ax_acf.set_ylim(max(-0.45, rho_lo), 1.14)
        ax_acf.set_xlabel(r"Lag $k$ (sweeps)")
        ax_acf.set_ylabel(r"Autocorrelation $\rho(k)$")
        ax_acf.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax_acf.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_acf.legend(loc="upper right", labelspacing=0.18, handlelength=1.35)
        ax_acf.set_title("(a)", loc="left", pad=4.0, fontweight="bold")

        # Panel (b): FK Susceptibility chi_FK & Largest Cluster Fraction <C_max>/L^2
        ax_chi.axvline(1.0, color=resolved.palette[2], lw=0.9, ls="--", zorder=1)
        ax_frac = ax_chi.twinx()
        ax_frac.spines["top"].set_visible(False)
        ax_frac.spines["right"].set_visible(True)
        ax_frac.spines["right"].set_color(resolved.palette[1])
        ax_chi.spines["left"].set_color(resolved.palette[0])

        h_chi = ax_chi.errorbar(
            t_ratios,
            chi_vals,
            yerr=chi_errs,
            fmt="o-" if t_ratios.size > 1 else "o",
            color=resolved.palette[0],
            markerfacecolor=resolved.palette[0],
            markeredgecolor="white",
            markeredgewidth=0.4,
            markersize=3.7,
            capsize=1.5,
            lw=1.15,
            label=r"$\chi_{\mathrm{FK}}$",
            zorder=3,
        )
        h_frac = ax_frac.errorbar(
            t_ratios,
            frac_vals,
            yerr=frac_errs,
            fmt="s--" if t_ratios.size > 1 else "s",
            color=resolved.palette[1],
            markerfacecolor="white",
            markeredgecolor=resolved.palette[1],
            markeredgewidth=0.85,
            markersize=3.4,
            capsize=1.5,
            lw=1.05,
            label=r"$\langle C_{\max}\rangle/L^2$",
            zorder=3,
        )

        t_lo = min(float(np.min(t_ratios)) - 0.05, 0.76)
        t_hi = max(float(np.max(t_ratios)) + 0.05, 1.28)
        chi_top = max(float(np.max(chi_vals + chi_errs)), 1.0)
        ax_chi.set_xlim(t_lo, t_hi)
        ax_chi.set_ylim(-0.05 * chi_top, chi_top * 1.26)
        ax_frac.set_ylim(-0.05, 1.22)

        ax_chi.set_xlabel(r"Reduced temp. $T / T_c$")
        ax_chi.set_ylabel(r"FK susceptibility $\chi_{\mathrm{FK}}$", color=resolved.palette[0])
        ax_frac.set_ylabel(r"$\langle C_{\max}\rangle / L^2$", color=resolved.palette[1])
        ax_chi.tick_params(axis="y", colors=resolved.palette[0])
        ax_frac.tick_params(axis="y", colors=resolved.palette[1])
        ax_chi.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_chi.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_frac.yaxis.set_major_locator(MaxNLocator(nbins=4))

        ax_chi.legend(
            handles=[h_chi, h_frac],
            labels=[r"$\chi_{\mathrm{FK}}$", r"$\langle C_{\max}\rangle/L^2$"],
            loc="upper right",
            labelspacing=0.18,
            handlelength=1.35,
        )
        ax_chi.set_title("(b)", loc="left", pad=4.0, fontweight="bold")

        # Panel (c): Critical Fortuin-Kasteleyn Cluster Colored Snapshot
        assert snap_labels is not None and snap_sizes is not None
        tier_grid = _rank_color_map(snap_labels, snap_sizes)
        # 0: singletons, 1: other multi-site, 2: C4, 3: C3, 4: C2, 5: C1 (largest)
        fk_cmap = ListedColormap(
            [
                "#F1F5F9",
                "#94A3B8",
                "#B45309",
                resolved.palette[1],
                resolved.palette[0],
                resolved.palette[2],
            ]
        )
        ax_lat.imshow(
            tier_grid,
            cmap=fk_cmap,
            vmin=0,
            vmax=5,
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

        ax_lat.set_xlabel(rf"$L={snap_L},\;T/T_c={snap_t_ratio:.2f}$", labelpad=4.0)
        ax_lat.set_title("(c)", loc="left", pad=4.0, fontweight="bold")
        swatch_handles = [
            Patch(facecolor=resolved.palette[2], edgecolor="#334155", linewidth=0.35, label=r"$C_1$"),
            Patch(facecolor=resolved.palette[0], edgecolor="#334155", linewidth=0.35, label=r"$C_2$"),
            Patch(facecolor=resolved.palette[1], edgecolor="#334155", linewidth=0.35, label=r"$C_3$"),
            Patch(facecolor="#94A3B8", edgecolor="#334155", linewidth=0.35, label="Other"),
        ]
        ax_lat.legend(
            handles=swatch_handles,
            loc="lower right",
            bbox_to_anchor=(1.0, 1.01),
            ncol=4,
            borderaxespad=0.0,
            columnspacing=0.45,
            handlelength=0.7,
            handletextpad=0.25,
            fontsize=max(resolved.font_size_pt - 1.2, 5.8),
        )

        if is_wide:
            fig.subplots_adjust(left=0.075, right=0.985, bottom=0.22, top=0.90, wspace=0.44)
        else:
            fig.subplots_adjust(left=0.18, right=0.84, bottom=0.065, top=0.965, hspace=0.38)

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )
