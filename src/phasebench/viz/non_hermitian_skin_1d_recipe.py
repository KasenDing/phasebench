"""1:1 publication-grade FigureRecipe for 1D non-Hermitian skin-effect chains."""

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
from phasebench.domains.quantum.non_hermitian_skin_1d import exact_gbz_beta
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


def _exact_hatano_nelson_mean_ipr(n_sites: int, beta: float) -> float:
    """Exact mean OBC right-eigenstate IPR for Hatano-Nelson chain of length N."""
    j = np.arange(n_sites, dtype=np.float64)
    n = np.arange(1, n_sites + 1, dtype=np.float64)
    # Standing waves sin(n * pi * (j + 1) / (N + 1))
    u = np.sin(np.outer(j + 1.0, n) * (math.pi / float(n_sites + 1)))
    exponents = j - 0.5 * (n_sites - 1)
    weights = np.power(beta, exponents)[:, None]
    psi = weights * u
    psi_sq = psi * psi
    norms_sq = np.sum(psi_sq, axis=0)
    probs = psi_sq / norms_sq[None, :]
    return float(np.mean(np.sum(probs * probs, axis=0)))


class NonHermitianSkin1DSpectrumRecipe:
    """Renders PBC/OBC complex spectral collapse, opposite-edge skin pileup, and IPR/GBZ scaling."""

    name = "non_hermitian_skin_1d_spectrum"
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
                "NonHermitianSkin1DSpectrumRecipe requires at least one RunArtifact"
            )
        opts = options or {}
        resolved = apply_journal_style(style)

        records: list[tuple[float, float, float, float, float]] = []
        best_snap_score: float | None = None
        snap_data: dict[str, np.ndarray] | None = None
        snap_t = 1.0
        snap_gamma = 0.4
        snap_model = "hatano_nelson"
        snap_dimer = 0.0
        snap_n = 24

        ref_t = 1.0
        ref_model = "hatano_nelson"
        ref_dimer = 0.0
        ref_n = 24

        for run in runs:
            phys = _load_physics_cfg(run)
            model = str(phys.get("model", "hatano_nelson"))
            t = float(phys.get("t", 1.0))
            gamma = float(phys.get("gamma", 0.4))
            dimer = float(phys.get("dimerization", 0.0))
            g_ratio = gamma / t if t > 0.0 else gamma

            data = load_run_data(run.data_h5_path)
            site_idx = np.asarray(data["site_indices"], dtype=np.float64)
            n_sites = int(site_idx.size)

            ref_t = t
            ref_model = model
            ref_dimer = dimer
            ref_n = n_sites

            obs_ipr = run.observables.get("quantum.skin_mean_ipr")
            if obs_ipr is not None and isinstance(obs_ipr.value, (int, float)):
                ipr_val = float(obs_ipr.value)
                ipr_err = float(obs_ipr.stderr or 0.0)
            else:
                iprs = np.asarray(data["state_iprs"], dtype=np.float64)
                ipr_val = float(np.mean(iprs))
                ipr_err = float(np.std(iprs, ddof=1) / math.sqrt(max(1, iprs.size)))

            obs_beta = run.observables.get("quantum.skin_gbz_beta")
            if obs_beta is not None and isinstance(obs_beta.value, (int, float)):
                beta_val = float(obs_beta.value)
            else:
                beta_val = exact_gbz_beta(t=t, gamma=gamma, model=model, dimerization=dimer)

            records.append((g_ratio, gamma, ipr_val, ipr_err, beta_val))

            # Prefer a clearly non-Hermitian run closest to |gamma/t| = 0.45
            score = abs(abs(g_ratio) - 0.45) + (2.0 if abs(g_ratio) < 1e-6 else 0.0)
            if best_snap_score is None or score < best_snap_score:
                best_snap_score = score
                snap_data = {k: np.asarray(data[k], dtype=np.float64) for k in data}
                snap_t = t
                snap_gamma = gamma
                snap_model = model
                snap_dimer = dimer
                snap_n = n_sites

        records.sort(key=lambda item: item[0])
        g_ratios = np.array([rec[0] for rec in records], dtype=np.float64)
        ipr_vals = np.array([rec[2] for rec in records], dtype=np.float64)
        ipr_errs = np.array([rec[3] for rec in records], dtype=np.float64)
        beta_vals = np.array([rec[4] for rec in records], dtype=np.float64)

        assert snap_data is not None

        width_in = mm_to_inches(resolved.width_mm)
        is_wide = resolved.width_mm >= 120.0
        if is_wide:
            height_in = float(opts.get("height_in", width_in * 0.34))
            fig, (ax_spec, ax_skin, ax_scale) = plt.subplots(
                1,
                3,
                figsize=(width_in, height_in),
                gridspec_kw={"width_ratios": [1.06, 1.06, 1.08]},
            )
        else:
            height_in = float(opts.get("height_in", width_in * 1.66))
            fig, (ax_spec, ax_skin, ax_scale) = plt.subplots(
                3,
                1,
                figsize=(width_in, height_in),
                gridspec_kw={"height_ratios": [1.0, 1.0, 1.04]},
            )

        # Panel (a): Complex Energy Plane — PBC Spectral Loop vs. OBC Real Collapse
        pbc_cr = snap_data["pbc_curve_real"] / snap_t
        pbc_ci = snap_data["pbc_curve_imag"] / snap_t
        pbc_er = snap_data["pbc_evals_real"] / snap_t
        pbc_ei = snap_data["pbc_evals_imag"] / snap_t
        obc_er = snap_data["obc_evals_real"] / snap_t
        obc_ei = snap_data["obc_evals_imag"] / snap_t

        ax_spec.axhline(0.0, color="#CBD5E1", lw=0.7, zorder=0)
        ax_spec.axvline(0.0, color="#CBD5E1", lw=0.7, zorder=0)

        if snap_model == "hatano_nelson":
            loop_r = np.append(pbc_cr, pbc_cr[0])
            loop_i = np.append(pbc_ci, pbc_ci[0])
            ax_spec.fill(loop_r, loop_i, color=resolved.palette[0], alpha=0.08, zorder=1)
            ax_spec.plot(
                loop_r,
                loop_i,
                color=resolved.palette[0],
                lw=1.2,
                label="PBC loop",
                zorder=2,
            )
        else:
            half = pbc_cr.size // 2
            for b_idx, sl in enumerate((slice(0, half), slice(half, None))):
                lr = np.append(pbc_cr[sl], pbc_cr[sl][0])
                li = np.append(pbc_ci[sl], pbc_ci[sl][0])
                ax_spec.plot(
                    lr,
                    li,
                    color=resolved.palette[0],
                    lw=1.15,
                    label="PBC loop" if b_idx == 0 else None,
                    zorder=2,
                )

        ax_spec.plot(
            pbc_er,
            pbc_ei,
            linestyle="none",
            marker="o",
            markersize=2.8,
            markerfacecolor="white",
            markeredgecolor=resolved.palette[0],
            markeredgewidth=0.65,
            label=f"PBC ($N={snap_n}$)",
            zorder=3,
        )
        ax_spec.plot(
            obc_er,
            obc_ei,
            linestyle="none",
            marker="o",
            markersize=2.8,
            color=resolved.palette[2],
            markerfacecolor=resolved.palette[2],
            markeredgecolor="white",
            markeredgewidth=0.35,
            label="OBC (real)",
            zorder=4,
        )

        re_span = max(float(np.max(np.abs(pbc_cr))), float(np.max(np.abs(obc_er))), 1.5)
        im_span = max(float(np.max(np.abs(pbc_ci))), 0.45)
        ax_spec.set_xlim(-re_span * 1.15, re_span * 1.15)
        ax_spec.set_ylim(-im_span * 1.32, im_span * 1.65)
        ax_spec.set_xlabel(r"$\mathrm{Re}\,E / t$")
        ax_spec.set_ylabel(r"$\mathrm{Im}\,E / t$")
        ax_spec.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax_spec.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_spec.legend(loc="upper right", labelspacing=0.16, handlelength=1.15, borderaxespad=0.25)
        ax_spec.text(
            0.04,
            0.93,
            "(a)",
            transform=ax_spec.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
        )

        # Panel (b): Opposite-Edge Skin Accumulation (Right vs. Left Eigenstates)
        sites = snap_data["site_indices"]
        rho_r = snap_data["mean_right_density"]
        rho_l = snap_data["mean_left_density"]

        ax_skin.axhline(
            1.0 / max(1, snap_n),
            color="#64748B",
            lw=0.85,
            ls=":",
            label=r"Uniform $1/N$",
            zorder=1,
        )
        ax_skin.fill_between(sites, 0.0, rho_r, color=resolved.palette[1], alpha=0.18, zorder=1)
        ax_skin.fill_between(sites, 0.0, rho_l, color=resolved.palette[2], alpha=0.12, zorder=1)
        ax_skin.plot(
            sites,
            rho_r,
            color=resolved.palette[1],
            lw=1.25,
            marker="o",
            markersize=2.6,
            markeredgecolor="white",
            markeredgewidth=0.3,
            label=r"Right $\bar{\rho}_R(j)$",
            zorder=3,
        )
        ax_skin.plot(
            sites,
            rho_l,
            color=resolved.palette[2],
            lw=1.1,
            ls="--",
            marker="s",
            markersize=2.3,
            markeredgecolor="white",
            markeredgewidth=0.3,
            label=r"Left $\bar{\rho}_L(j)$",
            zorder=2,
        )

        rho_top = max(float(np.max(rho_r)), float(np.max(rho_l)), 2.5 / max(1, snap_n))
        ax_skin.set_xlim(-0.4, float(snap_n - 1) + 0.4)
        ax_skin.set_ylim(0.0, rho_top * 1.28)
        ax_skin.set_xlabel(r"Site index $j$")
        ax_skin.set_ylabel(r"Mean density $\bar{\rho}(j)$")
        ax_skin.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax_skin.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_skin.legend(loc="upper center", labelspacing=0.16, handlelength=1.2, borderaxespad=0.25)
        ax_skin.text(
            0.04,
            0.93,
            "(b)",
            transform=ax_skin.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
        )

        # Panel (c): Boundary Localization IPR(gamma) & GBZ Factor beta(gamma)
        g_lo = min(0.0, float(np.min(g_ratios)))
        g_hi = min(0.86, max(float(np.max(g_ratios)) * 1.08, 0.78))
        g_grid = np.linspace(g_lo, g_hi, 60)
        beta_grid = np.array(
            [
                exact_gbz_beta(
                    t=ref_t,
                    gamma=float(gr * ref_t),
                    model=ref_model,
                    dimerization=ref_dimer,
                )
                for gr in g_grid
            ],
            dtype=np.float64,
        )

        if ref_model == "hatano_nelson":
            ipr_grid = np.array(
                [_exact_hatano_nelson_mean_ipr(ref_n, float(b)) for b in beta_grid],
                dtype=np.float64,
            )
            line_ipr = ax_scale.plot(
                g_grid,
                ipr_grid,
                color=resolved.palette[0],
                lw=1.25,
                label=r"$\overline{\mathrm{IPR}}$ exact",
                zorder=2,
            )
        else:
            ipr_grid = ipr_vals
            line_ipr = ax_scale.plot(
                g_ratios,
                ipr_vals,
                color=resolved.palette[0],
                lw=1.15,
                label=r"$\overline{\mathrm{IPR}}$",
                zorder=2,
            )

        pts_ipr = ax_scale.errorbar(
            g_ratios,
            ipr_vals,
            yerr=ipr_errs,
            fmt="o",
            color=resolved.palette[0],
            markerfacecolor=resolved.palette[1],
            markeredgecolor=resolved.palette[0],
            markeredgewidth=0.65,
            markersize=3.6,
            capsize=1.5,
            lw=0.85,
            label=r"OBC $\overline{\mathrm{IPR}}$",
            zorder=3,
        )

        ax_beta = ax_scale.twinx()
        ax_beta.spines["top"].set_visible(False)
        ax_beta.spines["right"].set_visible(True)
        ax_beta.spines["right"].set_color(resolved.palette[2])
        ax_beta.tick_params(axis="y", colors=resolved.palette[2])
        line_beta = ax_beta.plot(
            g_grid,
            beta_grid,
            color=resolved.palette[2],
            lw=1.15,
            ls="--",
            label=r"GBZ $\beta$",
            zorder=2,
        )
        ax_beta.plot(
            g_ratios,
            beta_vals,
            linestyle="none",
            marker="D",
            markersize=3.2,
            color=resolved.palette[2],
            markerfacecolor=resolved.palette[2],
            markeredgecolor="white",
            markeredgewidth=0.4,
            zorder=4,
        )

        ipr_top = max(float(np.max(ipr_grid)), float(np.nanmax(ipr_vals + ipr_errs)), 0.35)
        ax_scale.set_xlim(g_lo - 0.03, g_hi + 0.03)
        ax_scale.set_ylim(0.0, ipr_top * 1.28)
        ax_scale.set_xlabel(r"Non-reciprocity $\gamma / t$")
        ax_scale.set_ylabel(r"Mean $\overline{\mathrm{IPR}}$")
        ax_scale.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax_scale.yaxis.set_major_locator(MaxNLocator(nbins=4))

        beta_top = max(float(np.max(beta_grid)), float(np.max(beta_vals)), 1.5)
        beta_bot = min(0.85, float(np.min(beta_grid)) * 0.92)
        ax_beta.set_ylim(beta_bot, beta_top * 1.20)
        ax_beta.set_ylabel(r"GBZ $\beta$", color=resolved.palette[2])
        ax_beta.yaxis.set_major_locator(MaxNLocator(nbins=4))

        handles = [line_ipr[0], pts_ipr, line_beta[0]]
        labels = [h.get_label() for h in handles]
        ax_scale.legend(
            handles,
            labels,
            loc="upper left",
            bbox_to_anchor=(0.02, 0.84),
            labelspacing=0.16,
            handlelength=1.2,
            borderaxespad=0.2,
        )
        ax_scale.text(
            0.04,
            0.93,
            "(c)",
            transform=ax_scale.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
        )

        if is_wide:
            fig.subplots_adjust(left=0.072, right=0.928, bottom=0.22, top=0.95, wspace=0.36)
        else:
            fig.subplots_adjust(left=0.18, right=0.84, bottom=0.072, top=0.975, hspace=0.36)

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )
