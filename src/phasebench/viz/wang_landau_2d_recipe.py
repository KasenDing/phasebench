"""1:1 publication-grade FigureRecipe for 2D Ising Wang-Landau density of states."""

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
from phasebench.domains.statphys.wang_landau_ising_2d import (
    EXACT_BEALE_L4_DOS,
    ONSAGER_TC,
)
from phasebench.viz.recipes import _save_and_qc
from phasebench.viz.styles import apply_journal_style, mm_to_inches


def _load_run_cfg(run: RunArtifact) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read physics and grid parameters from persisted metadata.json or spec_path."""
    meta_path = run.data_h5_path.parent / "metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        spec = meta.get("spec", {})
        profile = str(meta.get("profile", "paper_grade"))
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
            grid = (
                dict(next(iter(profiles.values())))
                if isinstance(profiles, dict) and profiles
                else {}
            )
            return phys, grid
    return {}, {}


class WangLandau2DDOSRecipe:
    """Renders microcanonical ln g(E)/N, flat-histogram convergence, and Kaufman C_v(T)."""

    name = "wang_landau_2d_dos"
    supported_domains = ("statphys",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("WangLandau2DDOSRecipe requires at least one RunArtifact")
        opts = options or {}
        resolved = apply_journal_style(style)

        records: list[dict[str, Any]] = []
        for run in runs:
            phys, grid = _load_run_cfg(run)
            J = float(phys.get("J", 1.0))
            flat_target = float(grid.get("flatness_target", 0.80))

            data = load_run_data(run.data_h5_path)
            energies = np.asarray(data["energies"], dtype=np.float64)
            log_g = np.asarray(data["log_g"], dtype=np.float64)
            temps = np.asarray(data["temperatures"], dtype=np.float64)
            cv_wl = np.asarray(data["specific_heat"], dtype=np.float64)
            cv_exact = np.asarray(data["exact_specific_heat"], dtype=np.float64)
            stage_ln_f = np.asarray(data["stage_ln_f"], dtype=np.float64)
            stage_flatness = np.asarray(data["stage_flatness"], dtype=np.float64)

            e_max = float(np.max(np.abs(energies)))
            n_spins = int(round(e_max / (2.0 * J)))
            L = int(round(math.sqrt(max(1, n_spins))))

            records.append(
                {
                    "L": L,
                    "J": J,
                    "n_spins": n_spins,
                    "flat_target": flat_target,
                    "energies": energies,
                    "log_g": log_g,
                    "temperatures": temps,
                    "cv_wl": cv_wl,
                    "cv_exact": cv_exact,
                    "stage_ln_f": stage_ln_f,
                    "stage_flatness": stage_flatness,
                }
            )

        # Deduplicate by L (keeping the last run per L) and sort ascending
        by_L: dict[int, dict[str, Any]] = {}
        for rec in records:
            by_L[rec["L"]] = rec
        sorted_recs = [by_L[L_val] for L_val in sorted(by_L.keys())]
        snap = sorted_recs[-1]
        ref_J = float(snap["J"])

        width_in = mm_to_inches(resolved.width_mm)
        is_wide = resolved.width_mm >= 120.0
        if is_wide:
            height_in = float(opts.get("height_in", width_in * 0.35))
            fig, (ax_dos, ax_conv, ax_cv) = plt.subplots(
                1,
                3,
                figsize=(width_in, height_in),
                gridspec_kw={"width_ratios": [1.05, 1.05, 1.08]},
            )
        else:
            height_in = float(opts.get("height_in", width_in * 1.68))
            fig, (ax_dos, ax_conv, ax_cv) = plt.subplots(
                3,
                1,
                figsize=(width_in, height_in),
                gridspec_kw={"height_ratios": [1.0, 1.0, 1.04]},
            )

        palette = resolved.palette
        size_colors = [palette[0], palette[1], palette[2], palette[3]]

        # ------------------------------------------------------------------
        # Panel (a): Microcanonical log density of states ln g(E) / N
        # ------------------------------------------------------------------
        ax_dos.axhline(
            math.log(2.0),
            color=palette[3],
            linestyle="--",
            linewidth=0.75,
            alpha=0.75,
            zorder=1,
        )
        ax_dos.axvline(
            0.0,
            color=palette[3],
            linestyle=":",
            linewidth=0.7,
            alpha=0.65,
            zorder=1,
        )

        has_l4 = any(rec["L"] == 4 for rec in sorted_recs)
        for idx, rec in enumerate(sorted_recs):
            color = size_colors[idx % len(size_colors)]
            e_per_spin = rec["energies"] / (float(rec["n_spins"]) * rec["J"])
            s_per_spin = rec["log_g"] / float(rec["n_spins"])
            ax_dos.plot(
                e_per_spin,
                s_per_spin,
                color=color,
                linewidth=1.15 if rec["L"] == snap["L"] else 0.95,
                label=f"$L={rec['L']}$",
                zorder=2 + idx,
            )

        if has_l4:
            beale_e = np.array(sorted(EXACT_BEALE_L4_DOS.keys()), dtype=np.float64) / 16.0
            beale_s = np.array(
                [math.log(EXACT_BEALE_L4_DOS[int(round(e * 16.0))]) / 16.0 for e in beale_e],
                dtype=np.float64,
            )
            ax_dos.plot(
                beale_e,
                beale_s,
                linestyle="none",
                marker="o",
                markersize=2.8,
                markerfacecolor="none",
                markeredgecolor=palette[0],
                markeredgewidth=0.7,
                label="Beale",
                zorder=6,
            )

        ax_dos.text(
            1.88,
            math.log(2.0) + 0.025,
            r"$\ln 2$",
            ha="right",
            va="bottom",
            fontsize=max(5.5, resolved.font_size_pt - 1.2),
            color=palette[3],
        )
        ax_dos.set_xlim(-2.22, 2.22)
        ax_dos.set_ylim(-0.06, 0.84)
        ax_dos.set_xlabel(r"Energy per spin $E / (NJ)$")
        ax_dos.set_ylabel(r"$\ln g(E) / N$")
        ax_dos.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax_dos.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_dos.legend(
            loc="lower center",
            ncol=2 if len(sorted_recs) >= 2 else 1,
            columnspacing=0.5,
            handlelength=1.0,
            labelspacing=0.18,
            borderaxespad=0.25,
        )
        ax_dos.text(
            0.04,
            0.94,
            "(a)",
            transform=ax_dos.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
        )

        # ------------------------------------------------------------------
        # Panel (b): Wang-Landau modification factor decay & flatness
        # ------------------------------------------------------------------
        stages = np.arange(1, snap["stage_ln_f"].size + 1, dtype=np.int64)
        ln_f_vals = snap["stage_ln_f"]
        flat_vals = snap["stage_flatness"]
        flat_target = float(snap["flat_target"])

        line_lnf = ax_conv.semilogy(
            stages,
            ln_f_vals,
            color=palette[0],
            linewidth=1.15,
            marker="o",
            markersize=2.4,
            markerfacecolor=palette[0],
            markeredgecolor="white",
            markeredgewidth=0.35,
            label=r"$\ln f_k$",
            zorder=4,
        )

        ax_flat = ax_conv.twinx()
        ax_flat.spines["top"].set_visible(False)
        ax_flat.spines["right"].set_visible(True)
        ax_flat.spines["right"].set_color(palette[1])
        ax_flat.tick_params(axis="y", colors=palette[1], direction="in")

        line_flat = ax_flat.plot(
            stages,
            flat_vals,
            color=palette[1],
            linewidth=1.0,
            linestyle="-",
            marker="s",
            markersize=2.2,
            markerfacecolor="white",
            markeredgecolor=palette[1],
            markeredgewidth=0.65,
            label=r"$\min H / \bar{H}$",
            zorder=3,
        )
        line_tgt = ax_flat.axhline(
            flat_target,
            color=palette[2],
            linestyle="--",
            linewidth=0.8,
            alpha=0.85,
            label=f"Target ${flat_target:.2f}$",
            zorder=2,
        )

        ax_conv.set_xlim(0.4, float(stages[-1]) + 0.6)
        lnf_lo = min(float(np.min(ln_f_vals)) * 0.35, 3e-6)
        ax_conv.set_ylim(lnf_lo, 25.0)
        ax_conv.set_xlabel(f"WL stage $k$ ($L={snap['L']}$)")
        ax_conv.set_ylabel(r"Modification $\ln f_k$", color=palette[0])
        ax_conv.tick_params(axis="y", colors=palette[0])
        ax_conv.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        exp_min = int(math.ceil(math.log10(lnf_lo)))
        tick_exps = list(range(exp_min, 1, 2))
        if 0 not in tick_exps:
            tick_exps.append(0)
        ax_conv.set_yticks([10.0 ** e for e in tick_exps])

        flat_lo = min(0.65, float(np.min(flat_vals)) - 0.08)
        ax_flat.set_ylim(flat_lo, 1.08)
        ax_flat.set_ylabel(r"Flatness $\min H / \bar{H}$", color=palette[1])
        ax_flat.yaxis.set_major_locator(MaxNLocator(nbins=4))

        handles_b = [line_lnf[0], line_flat[0], line_tgt]
        labels_b = [h.get_label() for h in handles_b]
        ax_conv.legend(
            handles_b,
            labels_b,
            loc="lower left",
            labelspacing=0.18,
            handlelength=1.2,
            borderaxespad=0.25,
        )
        ax_conv.text(
            0.04,
            0.94,
            "(b)",
            transform=ax_conv.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
        )

        # ------------------------------------------------------------------
        # Panel (c): Canonical reweighted C_v(T) vs. exact Kaufman (1949)
        # ------------------------------------------------------------------
        tc_val = ONSAGER_TC * ref_J
        ax_cv.axvline(
            tc_val,
            color=palette[3],
            linestyle=":",
            linewidth=0.85,
            alpha=0.8,
            zorder=1,
        )

        cv_max_all = 0.0
        t_lo = float(sorted_recs[0]["temperatures"][0])
        t_hi = float(sorted_recs[0]["temperatures"][-1])

        for idx, rec in enumerate(sorted_recs):
            color = size_colors[idx % len(size_colors)]
            temps = rec["temperatures"]
            cv_wl = rec["cv_wl"]
            cv_ex = rec["cv_exact"]
            cv_max_all = max(cv_max_all, float(np.max(cv_wl)), float(np.max(cv_ex)))
            t_lo = min(t_lo, float(temps[0]))
            t_hi = max(t_hi, float(temps[-1]))

            ax_cv.plot(
                temps,
                cv_wl,
                color=color,
                linestyle="-",
                linewidth=1.15 if rec["L"] == snap["L"] else 0.95,
                label=f"WL $L={rec['L']}$",
                zorder=3 + idx,
            )
            ax_cv.plot(
                temps,
                cv_ex,
                color=color,
                linestyle="--",
                linewidth=0.9,
                alpha=0.85,
                zorder=2 + idx,
            )

        ax_cv.plot(
            [],
            [],
            color=palette[3],
            linestyle="--",
            linewidth=0.95,
            label="Kaufman",
        )

        y_top = max(cv_max_all * 1.24, 1.0)
        ax_cv.text(
            tc_val - 0.08,
            y_top * 0.93,
            r"$T_c$",
            ha="right",
            va="top",
            fontsize=max(5.5, resolved.font_size_pt - 1.0),
            color=palette[3],
        )
        ax_cv.set_xlim(t_lo, t_hi)
        ax_cv.set_ylim(0.0, y_top)
        ax_cv.set_xlabel(r"Temperature $k_B T / J$")
        ax_cv.set_ylabel(r"Specific heat $C_v / k_B$")
        ax_cv.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax_cv.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_cv.legend(
            loc="upper right",
            labelspacing=0.18,
            handlelength=1.25,
            borderaxespad=0.25,
        )
        ax_cv.text(
            0.04,
            0.94,
            "(c)",
            transform=ax_cv.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
        )

        if is_wide:
            fig.subplots_adjust(left=0.072, right=0.975, bottom=0.22, top=0.95, wspace=0.42)
        else:
            fig.subplots_adjust(left=0.175, right=0.835, bottom=0.072, top=0.975, hspace=0.38)

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )
