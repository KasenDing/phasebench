"""1:1 publication-grade FigureRecipe for 1D driven-dissipative Floquet-Lindblad NESS."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib.patches import Circle
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from phasebench.core.contracts import FigureArtifact, JournalStyle, RunArtifact
from phasebench.core.storage import load_run_data
from phasebench.domains.quantum.floquet_lindblad_1d import FIRST_BESSEL_J0_ZERO
from phasebench.viz.complex_field import plot_complex_field
from phasebench.viz.macros import export_tex_macros
from phasebench.viz.qc import inspect_figure
from phasebench.viz.styles import apply_journal_style, mm_to_inches


class FloquetLindblad1DNESSRecipe:
    """Renders NESS density matrix (complex phase-amplitude), Floquet superoperator spectrum, and relaxation."""

    name = "floquet_lindblad_1d_ness"
    supported_domains = ("quantum",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("FloquetLindblad1DNESSRecipe requires at least one RunArtifact")
        opts = options or {}
        resolved = apply_journal_style(style)

        # Select representative snapshot: prefer largest N, then closest to first Bessel zero
        loaded_runs: list[tuple[RunArtifact, dict[str, np.ndarray]]] = []
        best_idx = 0
        best_key: tuple[int, float] | None = None
        for idx, run in enumerate(runs):
            d = load_run_data(run.data_h5_path)
            loaded_runs.append((run, d))
            n_sites = int(d["N"])
            alpha = float(d["alpha"])
            key = (-n_sites, abs(alpha - FIRST_BESSEL_J0_ZERO))
            if best_key is None or key < best_key:
                best_key = key
                best_idx = idx

        snap_run, snap = loaded_runs[best_idx]
        n_sites = int(snap["N"])
        alpha = float(snap["alpha"])
        period = float(snap["period"])
        gap = float(snap["liouvillian_gap"])
        lambda_1_mod = float(snap["lambda_1_modulus"])
        ness_curr = float(snap["ness_current"])
        ness_purity = float(snap["ness_purity"])

        rho_ss = np.asarray(snap["rho_ss_real"], dtype=np.float64) + 1j * np.asarray(
            snap["rho_ss_imag"], dtype=np.float64
        )
        eig_re = np.asarray(snap["floquet_eigvals_real"], dtype=np.float64)
        eig_im = np.asarray(snap["floquet_eigvals_imag"], dtype=np.float64)
        eigvals = eig_re + 1j * eig_im

        times = np.asarray(snap["stroboscopic_times"], dtype=np.float64)
        periods = times / max(period, 1.0e-12)
        td_hist = np.asarray(snap["trace_distance_history"], dtype=np.float64)
        pur_hist = np.asarray(snap["purity_history"], dtype=np.float64)

        navy = resolved.palette[0]
        teal = resolved.palette[1]
        crimson = resolved.palette[2]
        slate = resolved.palette[3]

        width_in = mm_to_inches(resolved.width_mm)
        is_wide = resolved.width_mm >= 120.0
        if is_wide:
            height_in = float(opts.get("height_in", width_in * 0.35))
            fig, (ax_rho, ax_spec, ax_rel) = plt.subplots(
                1,
                3,
                figsize=(width_in, height_in),
                dpi=300,
                gridspec_kw={"wspace": 0.36},
            )
        else:
            height_in = float(opts.get("height_in", width_in * 2.15))
            fig, (ax_rho, ax_spec, ax_rel) = plt.subplots(
                3,
                1,
                figsize=(width_in, height_in),
                dpi=300,
                gridspec_kw={"hspace": 0.44},
            )

        # Panel (a): NESS density matrix rho_ss via shared complex amplitude-phase dual encoding
        artists = plot_complex_field(
            ax_rho,
            rho_ss,
            cmap="twilight",
            background="light",
            gamma=0.72,
            origin="upper",
            interpolation="nearest",
            colorwheel=True,
            wheel_loc="upper right",
            wheel_size=0.24,
            amp_bar=False,
        )
        if artists.wheel_ax is not None:
            artists.wheel_ax.set_in_layout(False)
        ticks = np.arange(n_sites)
        if n_sites > 6:
            ticks = ticks[::2]
        ax_rho.set_xticks(ticks)
        ax_rho.set_yticks(ticks)
        ax_rho.set_xlabel(r"Site index $k$")
        ax_rho.set_ylabel(r"Site index $j$")
        ax_rho.set_title(
            rf"(a) NESS $\rho_{{\mathrm{{ss}}}}$ ($\alpha={alpha:.2f}$, $\mathcal{{P}}={ness_purity:.2f}$)",
            loc="left",
            pad=4.0,
        )

        # Panel (b): Floquet superoperator spectrum in the complex unit disk
        unit_circle = Circle(
            (0.0, 0.0),
            1.0,
            fill=False,
            edgecolor=slate,
            linewidth=0.9,
            linestyle="--",
            zorder=1,
        )
        ax_spec.add_patch(unit_circle)
        if 0.0 < lambda_1_mod < 0.999:
            gap_circle = Circle(
                (0.0, 0.0),
                lambda_1_mod,
                fill=False,
                edgecolor=teal,
                linewidth=0.85,
                linestyle=":",
                zorder=1,
            )
            ax_spec.add_patch(gap_circle)

        ss_idx = int(np.argmin(np.abs(eigvals - 1.0)))
        other_mask = np.ones(eigvals.size, dtype=bool)
        other_mask[ss_idx] = False
        ax_spec.scatter(
            eig_re[other_mask],
            eig_im[other_mask],
            s=14.0,
            color=navy,
            alpha=0.82,
            edgecolors="none",
            label=r"$\lambda_{k\geq 1}$",
            zorder=3,
        )
        ax_spec.scatter(
            [eig_re[ss_idx]],
            [eig_im[ss_idx]],
            s=36.0,
            marker="*",
            color=crimson,
            edgecolors="none",
            label=r"$\lambda_0 = 1$",
            zorder=4,
        )
        ax_spec.axhline(0.0, color=slate, lw=0.5, alpha=0.35, zorder=0)
        ax_spec.axvline(0.0, color=slate, lw=0.5, alpha=0.35, zorder=0)
        ax_spec.set_xlim(-1.18, 1.18)
        ax_spec.set_ylim(-1.18, 1.18)
        ax_spec.set_aspect("equal", adjustable="box")
        ax_spec.xaxis.set_major_locator(MaxNLocator(5))
        ax_spec.yaxis.set_major_locator(MaxNLocator(5))
        ax_spec.set_xlabel(r"$\mathrm{Re}(\lambda_k)$")
        ax_spec.set_ylabel(r"$\mathrm{Im}(\lambda_k)$")
        ax_spec.set_title(
            rf"(b) $\mathcal{{P}}_F$ spectrum ($\Delta_{{\mathcal{{L}}}}={gap:.2f}$)",
            loc="left",
            pad=4.0,
        )
        ax_spec.legend(loc="upper left", frameon=False, handletextpad=0.25, borderpad=0.15, fontsize=max(resolved.font_size_pt - 1.0, 6.0))

        # Panel (c): Stroboscopic relaxation trajectory to NESS
        floor = 1.0e-12
        td_pos = np.maximum(td_hist, floor)
        ax_rel.semilogy(
            periods,
            td_pos,
            color=navy,
            lw=1.35,
            label=r"$D(\rho(mT), \rho_{\mathrm{ss}})$",
            zorder=3,
        )

        # Reference exponential decay from Floquet Liouvillian gap
        if gap > 0.0 and td_pos[0] > floor:
            ref_decay = td_pos[0] * np.exp(-gap * times)
            valid = ref_decay >= max(floor, 0.2 * float(np.min(td_pos)))
            if np.count_nonzero(valid) >= 2:
                ax_rel.semilogy(
                    periods[valid],
                    ref_decay[valid],
                    color=crimson,
                    lw=1.0,
                    ls="--",
                    label=r"$\propto e^{-\Delta_{\mathcal{L}} t}$",
                    zorder=2,
                )

        pur_dev = np.abs(pur_hist - ness_purity)
        if float(np.max(pur_dev)) > 1.0e-8:
            ax_rel.semilogy(
                periods,
                np.maximum(pur_dev, floor),
                color=teal,
                lw=1.0,
                ls="-.",
                alpha=0.9,
                label=r"$|\mathcal{P}(mT) - \mathcal{P}_{\mathrm{ss}}|$",
                zorder=2,
            )

        y_min = max(floor, 0.3 * float(np.min(td_pos)))
        y_max = max(1.5, 2.0 * float(np.max(td_pos)))
        ax_rel.set_ylim(y_min, y_max)
        ax_rel.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax_rel.set_xlabel(r"Floquet period $m = t / T$")
        ax_rel.set_ylabel("Distance to NESS")
        if is_wide:
            ax_rel.set_box_aspect(1.0)
        ax_rel.set_title(
            rf"(c) Relaxation ($\bar{{I}}_{{\mathrm{{ss}}}}={ness_curr:.3f}$)",
            loc="left",
            pad=4.0,
        )
        ax_rel.legend(loc="lower left", frameon=False, handletextpad=0.3, borderpad=0.15, fontsize=max(resolved.font_size_pt - 1.0, 6.0))

        # Use explicit margins instead of tight_layout because panel (a) embeds
        # an inset complex phase wheel and panel (c) fixes a square box aspect.
        if is_wide:
            fig.subplots_adjust(left=0.075, right=0.985, bottom=0.20, top=0.88, wspace=0.38)
        else:
            fig.subplots_adjust(left=0.19, right=0.96, bottom=0.07, top=0.95, hspace=0.44)

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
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
        if export_macros and snap_run.observables:
            tex_path = export_tex_macros(snap_run.observables, out_dir / f"{stem}_macros.tex")

        return FigureArtifact(
            pdf_path=pdf_path.resolve(),
            svg_path=svg_path.resolve(),
            preview_png=png_path.resolve(),
            tex_macros_path=tex_path.resolve() if tex_path is not None else None,
            qc_passed=qc_passed,
            qc_issues=qc_issues,
        )
