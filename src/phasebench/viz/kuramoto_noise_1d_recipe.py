"""1:1 publication-grade FigureRecipe for stochastic Kuramoto synchronization & dissipation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phasebench.core.contracts import FigureArtifact, JournalStyle, RunArtifact
from phasebench.core.storage import load_run_data
from phasebench.domains.thermo.kuramoto_noise_1d import exact_sakaguchi_order_parameter
from phasebench.viz.macros import export_tex_macros
from phasebench.viz.qc import inspect_figure
from phasebench.viz.styles import apply_journal_style, mm_to_inches

_NAVY = "#162D4C"
_TEAL = "#0F766E"
_CRIMSON = "#9E2A2B"
_SLATE = "#475569"
_AMBER = "#B45309"

_DIST_CODE_MAP = {0: "lorentzian", 1: "gaussian", 2: "identical"}


class KuramotoNoiseSyncRecipe:
    """Three-panel 1:1 figure: R(t)/R(K) transition, phase portrait/entropy production, and locking."""

    name = "kuramoto_noise_synchronization"
    supported_domains = ("thermo",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("KuramotoNoiseSyncRecipe requires at least one RunArtifact.")
        opts = options or {}
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        resolved = apply_journal_style(style)

        loaded: list[tuple[RunArtifact, dict[str, np.ndarray]]] = []
        for run in runs:
            loaded.append((run, load_run_data(run.data_h5_path)))
        loaded.sort(key=lambda item: float(item[1]["coupling_K"]))

        is_wide = resolved.width_mm >= 130.0
        unique_k = sorted({round(float(d["coupling_K"]), 6) for _, d in loaded})
        multi_k = len(unique_k) >= 2

        width_in = mm_to_inches(resolved.width_mm)
        height_in = float(opts.get("height_in", width_in * (0.37 if is_wide else 2.08)))

        if is_wide:
            fig, axes = plt.subplots(1, 3, figsize=(width_in, height_in), dpi=300)
        else:
            fig, axes = plt.subplots(3, 1, figsize=(width_in, height_in), dpi=300)
        ax_sync, ax_mid, ax_lock = axes

        legend_fs = max(resolved.font_size_pt - 1.8, 5.5)

        # ------------------------------------------------------------------
        # Panel (a): R(t) trajectory (single K) or R(K) Sakaguchi transition (multi K)
        # ------------------------------------------------------------------
        if not multi_k:
            _, d0 = loaded[0]
            times = np.asarray(d0["times"], dtype=np.float64)
            r_t = np.asarray(d0["order_r_t"], dtype=np.float64)
            burn_t = float(d0["burn_in_time"])
            r_exact = float(d0["r_exact"])
            k_val = float(d0["coupling_K"])

            ax_sync.axvspan(burn_t, float(times[-1]), color=_TEAL, alpha=0.10, linewidth=0.0)
            ax_sync.plot(
                times,
                r_t,
                "-",
                lw=1.2,
                color=_NAVY,
                label=rf"$R(t)$ ($K={k_val:.1f}$)",
            )
            ax_sync.axhline(
                r_exact,
                ls="--",
                lw=1.1,
                color=_TEAL,
                label=rf"$R_{{\mathrm{{exact}}}}={r_exact:.2f}$",
            )
            ax_sync.set_xlim(0.0, float(times[-1]))
            ax_sync.set_ylim(0.0, 1.05)
            ax_sync.set_xlabel(r"Time $t$")
            ax_sync.set_ylabel(r"Order parameter $R(t)$")
            ax_sync.legend(frameon=False, loc="lower right", fontsize=legend_fs, handlelength=1.2)
            ax_sync.set_title("(a) Synchronization", loc="left", fontsize=resolved.font_size_pt)
        else:
            k_vals = np.array([float(d["coupling_K"]) for _, d in loaded], dtype=np.float64)
            r_vals = np.array([float(d["order_r_mean"]) for _, d in loaded], dtype=np.float64)
            r_errs = np.array([float(d["order_r_stderr"]) for _, d in loaded], dtype=np.float64)

            _, d_ref = loaded[-1]
            g_val = float(d_ref["freq_width"])
            d_val = float(d_ref["noise_D"])
            dist_name = _DIST_CODE_MAP.get(int(d_ref["freq_dist_code"]), "lorentzian")
            k_c = float(d_ref["k_c_exact"])

            k_grid = np.linspace(0.0, float(np.max(k_vals)) * 1.08, 120)
            r_curve = np.array(
                [exact_sakaguchi_order_parameter(k, g_val, d_val, dist_name) for k in k_grid],
                dtype=np.float64,
            )

            ax_sync.plot(k_grid, r_curve, "-", lw=1.2, color=_TEAL, label=r"Sakaguchi exact")
            ax_sync.axvline(k_c, ls=":", lw=1.0, color=_SLATE, label=rf"$K_c={k_c:.2f}$")
            ax_sync.errorbar(
                k_vals,
                r_vals,
                yerr=r_errs,
                fmt="o",
                ms=3.4,
                color=_NAVY,
                ecolor=_NAVY,
                elinewidth=0.9,
                capsize=2.0,
                label=r"Langevin SDE",
            )
            ax_sync.set_xlim(0.0, float(np.max(k_vals)) * 1.08)
            ax_sync.set_ylim(0.0, 1.05)
            ax_sync.set_xlabel(r"Coupling $K$")
            ax_sync.set_ylabel(r"Order parameter $\overline{R}$")
            ax_sync.legend(frameon=False, loc="lower right", fontsize=legend_fs, handlelength=1.1)
            ax_sync.set_title("(a) Phase transition", loc="left", fontsize=resolved.font_size_pt)

        if is_wide:
            ax_sync.set_box_aspect(1.0)

        # ------------------------------------------------------------------
        # Panel (b): Unit-circle phases (single K) or Entropy production rate (multi K)
        # ------------------------------------------------------------------
        if not multi_k:
            _, d0 = loaded[0]
            phases = np.asarray(d0["final_phases"], dtype=np.float64)
            omegas = np.asarray(d0["omegas"], dtype=np.float64)
            r_final = float(d0["order_r_t"][-1])
            psi_final = float(d0["order_psi_t"][-1])

            circle_t = np.linspace(0.0, 2.0 * math.pi, 180)
            ax_mid.plot(np.cos(circle_t), np.sin(circle_t), "-", lw=0.8, color=_SLATE, alpha=0.45)

            # Subsample visually if N is very large so markers stay crisp
            stride = max(1, phases.size // 200)
            ph_sub = phases[::stride]
            om_sub = omegas[::stride]
            locked_mask = np.abs(om_sub) <= max(1.0e-6, float(d0["coupling_K"]) * r_final)

            ax_mid.scatter(
                np.cos(ph_sub[~locked_mask]),
                np.sin(ph_sub[~locked_mask]),
                s=7.0,
                color=_SLATE,
                alpha=0.55,
                linewidths=0.0,
                label="Drifting",
            )
            ax_mid.scatter(
                np.cos(ph_sub[locked_mask]),
                np.sin(ph_sub[locked_mask]),
                s=9.0,
                color=_NAVY,
                alpha=0.80,
                linewidths=0.0,
                label="Locked",
            )
            ax_mid.annotate(
                "",
                xy=(r_final * math.cos(psi_final), r_final * math.sin(psi_final)),
                xytext=(0.0, 0.0),
                arrowprops={"arrowstyle": "->", "color": _CRIMSON, "lw": 1.6},
            )
            ax_mid.set_xlim(-1.25, 1.25)
            ax_mid.set_ylim(-1.25, 1.25)
            ax_mid.set_xticks([-1.0, 0.0, 1.0])
            ax_mid.set_yticks([-1.0, 0.0, 1.0])
            ax_mid.set_xlabel(r"$\cos\theta_j$")
            ax_mid.set_ylabel(r"$\sin\theta_j$")
            ax_mid.legend(frameon=False, loc="lower left", fontsize=legend_fs, handletextpad=0.2)
            ax_mid.set_title("(b) Phase ring", loc="left", fontsize=resolved.font_size_pt)
            if not is_wide:
                ax_mid.set_aspect("equal", adjustable="box")
        else:
            k_vals = np.array([float(d["coupling_K"]) for _, d in loaded], dtype=np.float64)
            ep_vals = np.array([float(d["entropy_prod_rate"]) for _, d in loaded], dtype=np.float64)
            ep_errs = np.array([float(d["entropy_prod_stderr"]) for _, d in loaded], dtype=np.float64)
            k_c = float(loaded[-1][1]["k_c_exact"])
            uncoupled_ep = float(loaded[0][1]["uncoupled_ep_rate"])

            ax_mid.axhline(
                uncoupled_ep,
                ls="--",
                lw=1.0,
                color=_SLATE,
                label=r"Uncoupled $\langle\omega^2\rangle/D$",
            )
            ax_mid.axvline(k_c, ls=":", lw=1.0, color=_TEAL)
            ax_mid.errorbar(
                k_vals,
                ep_vals,
                yerr=ep_errs,
                fmt="s-",
                ms=3.2,
                lw=1.1,
                color=_CRIMSON,
                ecolor=_CRIMSON,
                elinewidth=0.9,
                capsize=2.0,
                label=r"$\dot{\sigma}_{\mathrm{ep}}(K)$",
            )
            ax_mid.set_xlim(0.0, float(np.max(k_vals)) * 1.08)
            ax_mid.set_ylim(0.0, max(uncoupled_ep, float(np.max(ep_vals))) * 1.18 + 0.05)
            ax_mid.set_xlabel(r"Coupling $K$")
            ax_mid.set_ylabel(r"Entropy rate $\dot{\sigma}_{\mathrm{ep}}$")
            ax_mid.legend(frameon=False, loc="lower left", fontsize=legend_fs, handlelength=1.1)
            ax_mid.set_title("(b) Dissipation", loc="left", fontsize=resolved.font_size_pt)

        if is_wide:
            ax_mid.set_box_aspect(1.0)

        # ------------------------------------------------------------------
        # Panel (c): Frequency-locking plateau <d(theta_j)/dt> vs omega_j
        # ------------------------------------------------------------------
        _, d_rep = loaded[-1]
        omegas = np.asarray(d_rep["omegas"], dtype=np.float64)
        eff_vel = np.asarray(d_rep["effective_velocities"], dtype=np.float64)
        k_rep = float(d_rep["coupling_K"])
        r_rep = float(d_rep["order_r_mean"])
        g_rep = max(0.25, float(d_rep["freq_width"]))

        # Focus view window around the locking plateau +/- max(4*gamma, 2*K*R)
        om_lim = max(3.5 * g_rep, 1.8 * k_rep * max(r_rep, 0.3), 1.5)
        mask_view = np.abs(omegas) <= om_lim
        om_v = omegas[mask_view]
        vel_v = eff_vel[mask_view]

        ref_line = np.linspace(-om_lim, om_lim, 80)
        ax_lock.plot(ref_line, ref_line, "--", lw=1.0, color=_SLATE, label=r"Free $\omega$")
        ax_lock.plot(
            om_v,
            vel_v,
            ".",
            ms=2.4,
            color=_AMBER,
            alpha=0.85,
            label=r"$\langle\dot{\theta}_j\rangle$",
        )
        ax_lock.set_xlim(-om_lim, om_lim)
        ax_lock.set_ylim(-om_lim, om_lim)
        ax_lock.set_xlabel(r"Natural freq. $\omega_j$")
        ax_lock.set_ylabel(r"Effective $\langle\dot{\theta}_j\rangle$")
        ax_lock.legend(frameon=False, loc="upper left", fontsize=legend_fs, handlelength=1.1)
        ax_lock.set_title("(c) Frequency locking", loc="left", fontsize=resolved.font_size_pt)

        if is_wide:
            ax_lock.set_box_aspect(1.0)

        # Explicit margins avoid Matplotlib tight_layout warnings on square-aspect axes.
        if is_wide:
            fig.subplots_adjust(left=0.095, right=0.975, top=0.88, bottom=0.20, wspace=0.44)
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

        rep_run = loaded[-1][0]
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
