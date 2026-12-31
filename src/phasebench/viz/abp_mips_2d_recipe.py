"""1:1 publication-grade FigureRecipe for 2D Active Brownian Particles (MIPS)."""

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
from phasebench.domains.thermo.abp_mips_2d import (
    abp_ideal_swim_pressure,
    abp_peclet_number,
    compute_density_bimodality,
)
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


class ABPMIPS2DPhaseRecipe:
    """Renders 2D ABP MIPS snapshot, local density distribution, and swim-pressure / GNF scaling."""

    name = "abp_mips_2d_phase"
    supported_domains = ("thermo",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("ABPMIPS2DPhaseRecipe requires at least one RunArtifact")
        opts = options or {}
        resolved = apply_journal_style(style)

        records: list[dict[str, Any]] = []
        for run in runs:
            phys, grid = _load_physics_and_grid_cfg(run)
            phi = float(phys.get("phi", 0.45))
            v0 = float(phys.get("v0", 20.0))
            Dr = float(phys.get("Dr", 0.20))
            sigma = float(phys.get("sigma", 1.0))
            mobility = float(phys.get("mobility", 1.0))
            pe = abp_peclet_number(v0=v0, Dr=Dr, sigma=sigma)

            data = load_run_data(run.data_h5_path)
            pos = np.asarray(data["positions"], dtype=np.float64)
            n_particles = int(pos.shape[0]) if pos.ndim == 2 else int(grid.get("N", 120))
            box_L = math.sqrt(n_particles * 0.25 * math.pi * sigma * sigma / max(phi, 1e-12))
            rho = n_particles / (box_L * box_L)
            p_swim_ideal = abp_ideal_swim_pressure(rho=rho, v0=v0, Dr=Dr, mobility=mobility)

            obs_swim = run.observables.get("thermo.swim_pressure")
            if obs_swim is not None and isinstance(obs_swim.value, (int, float)):
                p_swim = float(obs_swim.value)
            else:
                p_swim = float(np.mean(data["swim_pressure_series"]))

            obs_gnf = run.observables.get("thermo.giant_number_fluct_exp")
            if obs_gnf is not None and isinstance(obs_gnf.value, (int, float)):
                gnf_alpha = float(obs_gnf.value)
            else:
                means = np.asarray(data["gnf_means"], dtype=np.float64)
                stds = np.asarray(data["gnf_stds"], dtype=np.float64)
                gnf_alpha = float(np.polyfit(np.log(means), np.log(np.maximum(stds, 1e-12)), 1)[0])

            obs_bimod = run.observables.get("thermo.mips_density_bimodality")
            bimod_val = (
                float(obs_bimod.value)
                if obs_bimod is not None and isinstance(obs_bimod.value, (int, float))
                else compute_density_bimodality(data["local_phi_samples"])["delta_phi"]
            )

            records.append(
                {
                    "pe": pe,
                    "phi": phi,
                    "v0": v0,
                    "L": box_L,
                    "p_swim": p_swim,
                    "p_swim_ideal": p_swim_ideal,
                    "gnf_alpha": gnf_alpha,
                    "bimod": bimod_val,
                    "data": {k: np.asarray(data[k], dtype=np.float64) for k in data},
                }
            )

        records.sort(key=lambda rec: rec["pe"])
        mips_rec = records[-1]
        passive_rec = records[0] if len(records) >= 2 and records[0]["pe"] < 0.25 * max(mips_rec["pe"], 1.0) else None

        unique_pes = sorted({round(r["pe"], 4) for r in records})
        is_pe_sweep = len(unique_pes) >= 3

        width_in = mm_to_inches(resolved.width_mm)
        is_wide = resolved.width_mm >= 120.0
        if is_wide:
            height_in = float(opts.get("height_in", width_in * 0.35))
            fig, (ax_snap, ax_hist, ax_scale) = plt.subplots(
                1,
                3,
                figsize=(width_in, height_in),
                gridspec_kw={"width_ratios": [1.08, 1.02, 1.12]},
            )
        else:
            height_in = float(opts.get("height_in", width_in * 1.74))
            fig, (ax_snap, ax_hist, ax_scale) = plt.subplots(
                3,
                1,
                figsize=(width_in, height_in),
                gridspec_kw={"height_ratios": [1.08, 1.0, 1.04]},
            )

        # Panel (a): 2D MIPS Snapshot & Coarse-Grained Local Packing Fraction Field
        snap_data = mips_rec["data"]
        box_L = float(mips_rec["L"])
        phi_field = snap_data["local_phi_field"]
        pos = snap_data["positions"]
        theta = snap_data["theta"]

        vmax_phi = max(0.85, float(np.percentile(phi_field, 99)))
        im = ax_snap.imshow(
            phi_field,
            origin="lower",
            extent=[0.0, box_L, 0.0, box_L],
            cmap="GnBu",
            vmin=0.0,
            vmax=vmax_phi,
            interpolation="bicubic",
            aspect="equal",
            alpha=0.82,
        )
        cbar = fig.colorbar(im, ax=ax_snap, fraction=0.048, pad=0.04)
        cbar.set_label(r"$\phi_{\mathrm{loc}}$", labelpad=2.0)
        cbar.ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        cbar.outline.set_linewidth(0.6)

        ax_snap.scatter(
            pos[:, 0],
            pos[:, 1],
            s=11.0 if is_wide else 13.0,
            color=resolved.palette[0],
            edgecolors="white",
            linewidths=0.28,
            alpha=0.92,
            zorder=3,
        )
        # Short self-propulsion orientation vectors
        arrow_len = 0.52
        ax_snap.quiver(
            pos[:, 0],
            pos[:, 1],
            arrow_len * np.cos(theta),
            arrow_len * np.sin(theta),
            angles="xy",
            scale_units="xy",
            scale=1.0,
            color=resolved.palette[2],
            width=0.0048,
            headwidth=3.2,
            headlength=3.6,
            alpha=0.72,
            zorder=4,
        )

        ax_snap.set_xlim(0.0, box_L)
        ax_snap.set_ylim(0.0, box_L)
        ax_snap.set_xticks([0.0, 0.5 * box_L, box_L])
        ax_snap.set_xticklabels(["0", f"{0.5 * box_L:.0f}", f"{box_L:.0f}"])
        ax_snap.set_yticks([0.0, 0.5 * box_L, box_L])
        ax_snap.set_yticklabels(["0", f"{0.5 * box_L:.0f}", f"{box_L:.0f}"])
        ax_snap.set_xlabel(r"$x / \sigma$")
        ax_snap.set_ylabel(r"$y / \sigma$")
        ax_snap.text(
            0.05,
            0.94,
            "(a)",
            transform=ax_snap.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.80, "pad": 1.2},
        )
        ax_snap.text(
            0.95,
            0.06,
            rf"$\mathrm{{Pe}}={mips_rec['pe']:.0f},\;\phi={mips_rec['phi']:.2f}$",
            transform=ax_snap.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.3 if is_wide else 6.8,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.84, "pad": 1.4},
        )

        # Panel (b): Local Packing-Fraction Distribution P(phi_loc)
        hist_x = snap_data["phi_hist_centers"]
        hist_y = snap_data["phi_hist_density"]
        bimod_info = compute_density_bimodality(snap_data["local_phi_samples"])

        ax_hist.fill_between(
            hist_x,
            0.0,
            hist_y,
            color=resolved.palette[2],
            alpha=0.16,
            zorder=1,
        )
        ax_hist.plot(
            hist_x,
            hist_y,
            color=resolved.palette[2],
            lw=1.35,
            label=rf"$\mathrm{{Pe}}={mips_rec['pe']:.0f}$",
            zorder=3,
        )

        y_top = max(float(np.max(hist_y)), 1.0)
        if passive_rec is not None:
            px = passive_rec["data"]["phi_hist_centers"]
            py = passive_rec["data"]["phi_hist_density"]
            y_top = max(y_top, float(np.max(py)))
            ax_hist.plot(
                px,
                py,
                color="#64748B",
                lw=1.1,
                ls="--",
                label=rf"$\mathrm{{Pe}}={passive_rec['pe']:.0f}$",
                zorder=2,
            )

        ax_hist.axvline(
            bimod_info["phi_dilute"],
            color=resolved.palette[1],
            lw=0.85,
            ls=":",
            label=r"$\phi_{\mathrm{gas}},\,\phi_{\mathrm{liq}}$",
            zorder=2,
        )
        ax_hist.axvline(
            bimod_info["phi_dense"],
            color=resolved.palette[1],
            lw=0.85,
            ls=":",
            zorder=2,
        )

        ax_hist.set_xlim(0.0, min(1.05, max(0.85, float(np.max(hist_x)))))
        ax_hist.set_ylim(0.0, y_top * 1.34)
        ax_hist.set_xlabel(r"Local packing $\phi_{\mathrm{loc}}$")
        ax_hist.set_ylabel(r"Density $P(\phi_{\mathrm{loc}})$")
        ax_hist.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_hist.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_hist.legend(
            loc="upper right",
            labelspacing=0.16,
            handlelength=1.15,
            borderaxespad=0.22,
            frameon=True,
            facecolor="white",
            edgecolor="none",
            framealpha=0.86,
        )
        ax_hist.text(
            0.04,
            0.94,
            "(b)",
            transform=ax_hist.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
        )

        # Panel (c): Swim Pressure Suppression & Giant Number Fluctuations
        if is_pe_sweep:
            pe_arr = np.array([r["pe"] for r in records], dtype=np.float64)
            gnf_arr = np.array([r["gnf_alpha"] for r in records], dtype=np.float64)
            active_mask = pe_arr > 0.0
            pe_act = pe_arr[active_mask]
            ratio_act = np.array(
                [
                    r["p_swim"] / max(r["p_swim_ideal"], 1e-12)
                    for r in records
                    if r["pe"] > 0.0
                ],
                dtype=np.float64,
            )

            ax_scale.axhline(1.0, color="#CBD5E1", lw=0.8, ls="--", zorder=0)
            line_p = ax_scale.plot(
                pe_act,
                ratio_act,
                color=resolved.palette[0],
                lw=1.25,
                marker="o",
                markersize=3.4,
                markerfacecolor=resolved.palette[0],
                markeredgecolor="white",
                markeredgewidth=0.45,
                label=r"$P_{\mathrm{swim}}/P_{\mathrm{swim}}^{(0)}$",
                zorder=3,
            )
            ax_scale.set_xlim(-0.04 * float(np.max(pe_arr)), float(np.max(pe_arr)) * 1.06)
            ax_scale.set_ylim(0.0, max(1.28, float(np.max(ratio_act)) * 1.25))
            ax_scale.set_xlabel(r"Péclet number $\mathrm{Pe}$")
            ax_scale.set_ylabel(r"$P_{\mathrm{swim}} / P_{\mathrm{swim}}^{(0)}$")
            ax_scale.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax_scale.yaxis.set_major_locator(MaxNLocator(nbins=4))

            ax_gnf = ax_scale.twinx()
            ax_gnf.spines["top"].set_visible(False)
            ax_gnf.spines["right"].set_visible(True)
            ax_gnf.spines["right"].set_color(resolved.palette[1])
            ax_gnf.tick_params(axis="y", colors=resolved.palette[1])

            ax_gnf.axhline(0.5, color=resolved.palette[1], lw=0.75, ls=":", alpha=0.6, zorder=1)
            line_a = ax_gnf.plot(
                pe_arr,
                gnf_arr,
                color=resolved.palette[1],
                lw=1.15,
                ls="--",
                marker="D",
                markersize=3.0,
                markerfacecolor="white",
                markeredgecolor=resolved.palette[1],
                markeredgewidth=0.75,
                label=r"GNF $\alpha$",
                zorder=4,
            )
            gnf_hi = max(0.95, float(np.max(gnf_arr)) * 1.28)
            gnf_lo = min(0.32, float(np.min(gnf_arr)) * 0.85)
            ax_gnf.set_ylim(gnf_lo, gnf_hi)
            ax_gnf.set_ylabel(r"GNF exponent $\alpha$", color=resolved.palette[1])
            ax_gnf.yaxis.set_major_locator(MaxNLocator(nbins=4))

            handles = [line_p[0], line_a[0]]
            labels = [h.get_label() for h in handles]
            ax_scale.legend(
                handles,
                labels,
                loc="upper right",
                labelspacing=0.16,
                handlelength=1.15,
                borderaxespad=0.22,
                frameon=True,
                facecolor="white",
                edgecolor="none",
                framealpha=0.88,
            )
        else:
            gnf_means = snap_data["gnf_means"]
            gnf_stds = np.maximum(snap_data["gnf_stds"], 1e-6)
            alpha = float(mips_rec["gnf_alpha"])
            coeffs = np.polyfit(np.log(gnf_means), np.log(gnf_stds), 1)
            x_fit = np.geomspace(float(np.min(gnf_means)) * 0.85, float(np.max(gnf_means)) * 1.15, 60)
            y_fit = np.exp(coeffs[1]) * (x_fit ** coeffs[0])
            # Equilibrium sqrt(N) reference anchored at smallest box mean
            y_eq = gnf_stds[0] * np.sqrt(x_fit / gnf_means[0])

            ax_scale.loglog(
                x_fit,
                y_eq,
                color=resolved.palette[1],
                lw=1.05,
                ls="--",
                label=r"$\langle N \rangle^{1/2}$",
                zorder=2,
            )
            ax_scale.loglog(
                x_fit,
                y_fit,
                color=resolved.palette[2],
                lw=1.25,
                label=rf"$\alpha={alpha:.2f}$",
                zorder=3,
            )
            ax_scale.loglog(
                gnf_means,
                gnf_stds,
                linestyle="none",
                marker="o",
                markersize=3.8,
                color=resolved.palette[0],
                markerfacecolor=resolved.palette[0],
                markeredgecolor="white",
                markeredgewidth=0.45,
                label="ABP",
                zorder=4,
            )
            ax_scale.set_xlabel(r"Mean count $\langle N_\ell \rangle$")
            ax_scale.set_ylabel(r"Fluctuation $\Delta N_\ell$")
            ax_scale.legend(
                loc="lower right",
                labelspacing=0.16,
                handlelength=1.15,
                borderaxespad=0.22,
                frameon=True,
                facecolor="white",
                edgecolor="none",
                framealpha=0.88,
            )

        ax_scale.text(
            0.04,
            0.94,
            "(c)",
            transform=ax_scale.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
        )

        if is_wide:
            fig.subplots_adjust(left=0.068, right=0.925, bottom=0.22, top=0.94, wspace=0.44)
        else:
            fig.subplots_adjust(left=0.18, right=0.83, bottom=0.068, top=0.975, hspace=0.40)

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )
