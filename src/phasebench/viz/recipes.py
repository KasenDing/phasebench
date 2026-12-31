"""1:1 publication-grade FigureRecipe implementations for all PhaseBench domains."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from phasebench.core.contracts import FigureArtifact, FigureRecipe, JournalStyle, RunArtifact
from phasebench.core.storage import load_run_data
from phasebench.domains.statphys.ising_3d_wolff import (
    ISING_3D_U4_CRIT,
    exact_ising_3d_tc,
)
from phasebench.domains.statphys.potts_2d_wolff import exact_potts_2d_tc
from phasebench.domains.thermo.brownian_heat_engine import (
    carnot_efficiency,
    curzon_ahlborn_efficiency,
    solve_exact_periodic_moments,
)
from phasebench.domains.thermo.kramers_escape import (
    exact_kramers_asymptotic_rate,
    exact_pontryagin_mfpt,
)
from phasebench.viz.macros import export_tex_macros
from phasebench.viz.qc import inspect_figure
from phasebench.viz.styles import JOURNAL_STYLES, apply_journal_style, mm_to_inches


def _save_and_qc(
    fig: plt.Figure,
    out_dir: Path,
    stem: str,
    runs: Sequence[RunArtifact],
    export_macros: bool = True,
) -> FigureArtifact:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig.tight_layout(pad=0.6)
    qc_passed, qc_issues = inspect_figure(fig)

    pdf_path = out_dir / f"{stem}.pdf"
    svg_path = out_dir / f"{stem}.svg"
    png_path = out_dir / f"{stem}.png"

    fig.savefig(pdf_path, dpi=300)
    fig.savefig(svg_path, dpi=300)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)

    tex_path: Path | None = None
    if export_macros:
        merged_obs = {}
        for run in runs:
            merged_obs.update(run.observables)
        if merged_obs:
            tex_path = export_tex_macros(merged_obs, out_dir / f"{stem}_macros.tex")

    return FigureArtifact(
        pdf_path=pdf_path.resolve(),
        svg_path=svg_path.resolve(),
        preview_png=png_path.resolve(),
        tex_macros_path=tex_path.resolve() if tex_path is not None else None,
        qc_passed=qc_passed,
        qc_issues=qc_issues,
    )


class Tunneling1DRecipe:
    """Renders 1D quantum wavepacket initial/final densities and barrier potential."""

    name = "tunneling_1d_multipanel"
    supported_domains = ("quantum",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("Tunneling1DRecipe requires at least one RunArtifact")
        opts = options or {}
        resolved = apply_journal_style(style)
        run = runs[0]
        data = load_run_data(run.data_h5_path)

        x = np.asarray(data["x"], dtype=np.float64)
        prob0 = np.abs(np.asarray(data["psi0"])) ** 2
        prob_f = np.abs(np.asarray(data["psi"])) ** 2
        pot = np.asarray(data["potential"], dtype=np.float64)

        w_in = mm_to_inches(resolved.width_mm)
        h_in = w_in * 0.68
        fig, ax = plt.subplots(figsize=(w_in, h_in), dpi=300)

        p_max = float(max(np.max(prob0), np.max(prob_f), 1e-12))
        ax.plot(x, prob0, color=resolved.palette[3], lw=1.0, ls="--", label=r"$|\psi(x, 0)|^2$")
        ax.plot(x, prob_f, color=resolved.palette[0], lw=1.35, label=r"$|\psi(x, t_f)|^2$")
        ax.fill_between(x, 0.0, prob_f, color=resolved.palette[0], alpha=0.14)

        if np.max(np.abs(pot)) > 0.0:
            pot_scaled = pot / np.max(np.abs(pot)) * (0.85 * p_max)
            ax.fill_between(
                x,
                0.0,
                pot_scaled,
                color=resolved.palette[2],
                alpha=0.22,
                label=r"$V(x)$ (scaled)",
            )

        ax.set_xlabel(r"Position $x$")
        ax.set_ylabel(r"Probability density $|\psi|^2$")
        ax.set_ylim(0.0, p_max * 1.18)
        ax.legend(loc="upper right")

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )


class Ising2DOrderParamRecipe:
    """Renders 2D Ising MC magnetization vs. Onsager exact curve across temperature."""

    name = "ising_2d_order_parameter"
    supported_domains = ("statphys",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("Ising2DOrderParamRecipe requires at least one RunArtifact")
        opts = options or {}
        resolved = apply_journal_style(style)

        tc = 2.0 / np.log(1.0 + np.sqrt(2.0))
        t_curve = np.linspace(1.5, 3.0, 240)
        m_exact = np.where(
            t_curve < tc,
            np.power(np.maximum(1.0 - np.sinh(2.0 / t_curve) ** (-4), 0.0), 0.125),
            0.0,
        )

        temps: list[float] = []
        mags: list[float] = []
        errs: list[float] = []
        for run in runs:
            data = load_run_data(run.data_h5_path)
            t_val = float(data["temperature"]) / max(float(data["J"]), 1e-12)
            obs = run.observables.get("statphys.magnetization")
            if obs is not None and isinstance(obs.value, (int, float)):
                m_val = float(obs.value)
                e_val = float(obs.stderr or 0.0)
            else:
                arr = np.asarray(data["magnetizations"], dtype=np.float64)
                m_val = float(np.mean(arr))
                e_val = float(np.std(arr) / np.sqrt(max(arr.size, 1)))
            temps.append(t_val)
            mags.append(m_val)
            errs.append(e_val)

        w_in = mm_to_inches(resolved.width_mm)
        h_in = w_in * 0.68
        fig, ax = plt.subplots(figsize=(w_in, h_in), dpi=300)

        ax.plot(t_curve, m_exact, color=resolved.palette[0], lw=1.4, label="Onsager exact")
        ax.axvline(tc, color=resolved.palette[2], lw=0.9, ls="--", label=r"$T_c = 2.269$")
        ax.errorbar(
            temps,
            mags,
            yerr=errs,
            fmt="o",
            color=resolved.palette[1],
            markersize=3.8,
            capsize=2.0,
            lw=0.9,
            label="MC runs",
        )

        ax.set_xlabel(r"Temperature $T / J$")
        ax.set_ylabel(r"Magnetization $\langle |M| \rangle$")
        ax.set_xlim(1.5, 3.0)
        ax.set_ylim(-0.05, 1.08)
        ax.legend(loc="lower left")

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )


class JarzynskiWorkRecipe:
    """Renders 1D Jarzynski work distribution with shaded transient W < Delta F tail."""

    name = "jarzynski_work_distribution"
    supported_domains = ("thermo",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("JarzynskiWorkRecipe requires at least one RunArtifact")
        opts = options or {}
        resolved = apply_journal_style(style)
        run = runs[0]
        data = load_run_data(run.data_h5_path)

        work = np.asarray(data["work"], dtype=np.float64)
        exact_df = float(data["exact_delta_f"])
        mean_w = float(np.mean(work))

        w_in = mm_to_inches(resolved.width_mm)
        h_in = w_in * 0.68
        fig, ax = plt.subplots(figsize=(w_in, h_in), dpi=300)

        counts, edges = np.histogram(work, bins=32, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        widths = np.diff(edges)
        colors = [
            resolved.palette[2] if c < exact_df else resolved.palette[0]
            for c in centers
        ]
        ax.bar(centers, counts, width=widths * 0.9, color=colors, alpha=0.55, edgecolor="none")

        ax.axvline(
            exact_df,
            color=resolved.palette[2],
            lw=1.1,
            ls="--",
            label=rf"$\Delta F = {exact_df:.2f}$",
        )
        ax.axvline(
            mean_w,
            color=resolved.palette[1],
            lw=1.1,
            ls="-",
            label=rf"$\langle W \rangle = {mean_w:.2f}$",
        )

        ax.set_xlabel(r"Work $W / k_B T$")
        ax.set_ylabel(r"Density $P(W)$")
        ax.set_ylim(0.0, float(np.max(counts)) * 1.2)
        ax.legend(loc="upper right")

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )


class XY2DHelicityRecipe:
    """Renders 2D XY helicity modulus vs. temperature with Nelson-Kosterlitz jump line."""

    name = "xy_2d_helicity_modulus"
    supported_domains = ("statphys",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("XY2DHelicityRecipe requires at least one RunArtifact")
        opts = options or {}
        resolved = apply_journal_style(style)

        t_bkt = 0.893
        points: list[tuple[float, float, float]] = []
        for run in runs:
            data = load_run_data(run.data_h5_path)
            coupling_j = max(float(data["J"]), 1e-12)
            temperature = float(data["temperature"])
            k_b = float(data["kB"])
            t_norm = temperature / coupling_j

            obs = run.observables.get("statphys.helicity_modulus")
            if obs is not None and isinstance(obs.value, (int, float)):
                ups_val = float(obs.value) / coupling_j
                err_val = float(obs.stderr or 0.0) / coupling_j
            else:
                cos_x = np.asarray(data["cos_x"], dtype=np.float64)
                sin_x = np.asarray(data["sin_x"], dtype=np.float64)
                n_sites = float(np.asarray(data["final_angles"]).size)
                beta = 1.0 / max(k_b * temperature, 1e-12)
                ups_samples = coupling_j * cos_x - beta * n_sites * (coupling_j**2) * (sin_x**2)
                ups_val = float(np.mean(ups_samples)) / coupling_j
                err_val = float(np.std(ups_samples) / np.sqrt(max(ups_samples.size, 1))) / coupling_j
            points.append((t_norm, ups_val, err_val))

        points.sort(key=lambda item: item[0])
        temps = np.array([p[0] for p in points], dtype=np.float64)
        upsilons = np.array([p[1] for p in points], dtype=np.float64)
        errs = np.array([p[2] for p in points], dtype=np.float64)

        t_min = min(0.2, float(np.min(temps)) - 0.1)
        t_max = max(1.5, float(np.max(temps)) + 0.1)
        t_nk = np.linspace(t_min, min(t_max, 1.45), 160)
        y_nk = (2.0 / np.pi) * t_nk

        w_in = mm_to_inches(resolved.width_mm)
        h_in = w_in * 0.68
        fig, ax = plt.subplots(figsize=(w_in, h_in), dpi=300)

        ax.axhline(0.0, color="#CBD5E1", lw=0.65, zorder=0)
        ax.plot(
            t_nk,
            y_nk,
            color=resolved.palette[2],
            lw=1.15,
            ls="--",
            label=r"$\Upsilon = \frac{2}{\pi}T$",
        )
        ax.axvline(
            t_bkt,
            color=resolved.palette[3],
            lw=0.85,
            ls=":",
            label=rf"$T_{{\mathrm{{BKT}}}} \approx {t_bkt:.3f}$",
        )
        if len(points) >= 2:
            ax.plot(temps, upsilons, color=resolved.palette[0], lw=1.1, alpha=0.85)
        ax.errorbar(
            temps,
            upsilons,
            yerr=errs,
            fmt="o",
            color=resolved.palette[1],
            markeredgecolor=resolved.palette[0],
            markeredgewidth=0.6,
            markersize=3.8,
            capsize=2.0,
            lw=0.9,
            label=r"MC $\Upsilon(T)$",
        )

        ax.set_xlabel(r"Temperature $T / J$")
        ax.set_ylabel(r"Helicity modulus $\Upsilon / J$")
        ax.set_xlim(t_min, t_max)
        y_hi = max(1.12, float(np.max(upsilons + errs)) + 0.12)
        y_lo = min(-0.08, float(np.min(upsilons - errs)) - 0.08)
        ax.set_ylim(y_lo, y_hi)
        ax.legend(loc="lower left")

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )


class CrooksBARRecipe:
    """Renders forward P_F(W) and reverse P_R(-W) work distributions with BAR crossing."""

    name = "crooks_work_overlap"
    supported_domains = ("thermo",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("CrooksBARRecipe requires at least one RunArtifact")
        opts = options or {}
        resolved = apply_journal_style(style)
        run = runs[0]
        data = load_run_data(run.data_h5_path)

        k_bt = max(float(data["kBT"]), 1e-12)
        wf = np.asarray(data["work_forward"], dtype=np.float64) / k_bt
        neg_wr = -np.asarray(data["work_reverse"], dtype=np.float64) / k_bt
        exact_df = float(data["exact_delta_f"]) / k_bt

        obs = run.observables.get("thermo.crooks_free_energy")
        bar_df = (
            float(obs.value) / k_bt
            if (obs is not None and isinstance(obs.value, (int, float)))
            else exact_df
        )

        combined = np.concatenate([wf, neg_wr])
        lo = float(np.percentile(combined, 0.5))
        hi = float(np.percentile(combined, 99.5))
        if hi <= lo:
            lo, hi = float(np.min(combined)) - 0.5, float(np.max(combined)) + 0.5
        bins = np.linspace(lo, hi, 36)

        counts_f, edges = np.histogram(wf, bins=bins, density=True)
        counts_r, _ = np.histogram(neg_wr, bins=bins, density=True)

        w_in = mm_to_inches(resolved.width_mm)
        h_in = w_in * 0.68
        fig, ax = plt.subplots(figsize=(w_in, h_in), dpi=300)

        ax.stairs(
            counts_f,
            edges,
            fill=True,
            facecolor=resolved.palette[0],
            alpha=0.35,
            edgecolor="none",
            label=r"$P_F(W)$",
        )
        ax.stairs(counts_f, edges, fill=False, edgecolor=resolved.palette[0], lw=1.0)

        ax.stairs(
            counts_r,
            edges,
            fill=True,
            facecolor=resolved.palette[1],
            alpha=0.35,
            edgecolor="none",
            label=r"$P_R(-W)$",
        )
        ax.stairs(counts_r, edges, fill=False, edgecolor=resolved.palette[1], lw=1.0)

        ax.axvline(
            exact_df,
            color=resolved.palette[2],
            lw=1.15,
            ls="--",
            label=rf"$\Delta F = {exact_df:.2f}$",
        )
        ax.axvline(
            bar_df,
            color=resolved.palette[3],
            lw=1.05,
            ls=":",
            label=rf"$\Delta F_{{\mathrm{{BAR}}}} = {bar_df:.2f}$",
        )

        y_max = float(max(np.max(counts_f), np.max(counts_r), 1e-12))
        ax.set_xlabel(r"Work $W / k_B T$")
        ax.set_ylabel(r"Density $P(W)$")
        ax.set_xlim(lo, hi)
        ax.set_ylim(0.0, y_max * 1.28)
        ax.legend(loc="upper right")

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )


class LindbladQubitRecipe:
    """Renders open-qubit Lindblad trajectories: excited population, coherence, and purity."""

    name = "lindblad_qubit_decoherence"
    supported_domains = ("quantum",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("LindbladQubitRecipe requires at least one RunArtifact")
        opts = options or {}
        resolved = apply_journal_style(style)
        run = runs[0]
        data = load_run_data(run.data_h5_path)

        times = np.asarray(data["times"], dtype=np.float64)
        pop_e = np.asarray(data["pop_excited"], dtype=np.float64)
        coh = np.asarray(data["coherence_abs"], dtype=np.float64)
        purity = np.asarray(data["purity"], dtype=np.float64)

        w_in = mm_to_inches(resolved.width_mm)
        h_in = w_in * 0.68
        fig, ax = plt.subplots(figsize=(w_in, h_in), dpi=300)

        ax.axhline(0.5, color=resolved.palette[3], lw=0.65, ls=":", alpha=0.45, zorder=0)
        ax.plot(times, pop_e, color=resolved.palette[0], lw=1.6, ls="-", label=r"$\rho_{11}(t)$")
        ax.plot(
            times,
            coh,
            color=resolved.palette[1],
            lw=1.3,
            ls=(0, (3.5, 2.5)),
            label=r"$|\rho_{01}(t)|$",
        )
        ax.plot(
            times,
            purity,
            color=resolved.palette[2],
            lw=1.25,
            ls="-.",
            label=r"$\mathrm{Tr}(\rho^2)$",
        )

        ax.set_xlabel(r"Time $t$")
        ax.set_ylabel("Qubit observable")
        ax.set_xlim(float(times[0]), float(times[-1]))
        ax.set_ylim(-0.04, 1.12)
        ax.legend(loc="center right")

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )


class TDSE2DProbabilityRecipe:
    """Renders 2D TDSE final probability density heatmap with barrier and CAP overlays."""

    name = "tdse_2d_probability_map"
    supported_domains = ("quantum",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("TDSE2DProbabilityRecipe requires at least one RunArtifact")
        opts = options or {}
        resolved = apply_journal_style(style)
        run = runs[0]
        data = load_run_data(run.data_h5_path)

        x = np.asarray(data["x"], dtype=np.float64)
        y = np.asarray(data["y"], dtype=np.float64)
        prob = np.abs(np.asarray(data["psi"])) ** 2
        pot = np.asarray(data["potential"], dtype=np.float64)
        cap = np.asarray(data["cap"], dtype=np.float64)

        cmap = LinearSegmentedColormap.from_list(
            "phasebench_navy",
            ["#FFFFFF", "#E2ECF5", "#5B8FB9", resolved.palette[0]],
        )

        w_in = mm_to_inches(resolved.width_mm)
        h_in = w_in * 0.68
        fig, ax = plt.subplots(figsize=(w_in, h_in), dpi=300)

        extent = [float(x[0]), float(x[-1]), float(y[0]), float(y[-1])]
        vmax = float(max(np.max(prob), 1e-12))
        im = ax.imshow(
            prob.T,
            origin="lower",
            extent=extent,
            aspect="equal",
            cmap=cmap,
            vmin=0.0,
            vmax=vmax,
            interpolation="bilinear",
        )

        if np.max(pot) > 0.0:
            wall_mask = np.ma.masked_where(pot.T <= 0.0, np.ones_like(pot.T))
            wall_cmap = LinearSegmentedColormap.from_list(
                "wall_crimson",
                [resolved.palette[2], resolved.palette[2]],
            )
            ax.imshow(
                wall_mask,
                origin="lower",
                extent=extent,
                aspect="equal",
                cmap=wall_cmap,
                alpha=0.72,
                interpolation="nearest",
            )

        if np.max(cap) > 0.0:
            xx, yy = np.meshgrid(x, y, indexing="ij")
            ax.contour(
                xx,
                yy,
                cap,
                levels=[1e-6],
                colors=[resolved.palette[3]],
                linewidths=0.7,
                linestyles=":",
            )

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(r"$|\psi(x, y, t_f)|^2$")
        cbar.locator = MaxNLocator(nbins=4)
        cbar.update_ticks()

        ax.set_xlabel(r"Position $x$")
        ax.set_ylabel(r"Position $y$")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )


class BAOABEquipartitionRecipe:
    """Renders BAOAB underdamped Langevin kinetic and potential energy equipartition convergence."""

    name = "baoab_equipartition_convergence"
    supported_domains = ("thermo",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("BAOABEquipartitionRecipe requires at least one RunArtifact")
        opts = options or {}
        resolved = apply_journal_style(style)
        run = runs[0]
        data = load_run_data(run.data_h5_path)

        times = np.asarray(data["times"], dtype=np.float64)
        k_bt = max(float(data["kBT"]), 1e-12)
        ke_norm = np.asarray(data["kinetic_energy_mean"], dtype=np.float64) / k_bt
        pe_norm = np.asarray(data["potential_energy_mean"], dtype=np.float64) / k_bt

        w_in = mm_to_inches(resolved.width_mm)
        h_in = w_in * 0.68
        fig, ax = plt.subplots(figsize=(w_in, h_in), dpi=300)

        ax.axhline(
            0.5,
            color=resolved.palette[2],
            lw=1.05,
            ls="--",
            label=r"$\frac{1}{2}k_B T$ exact",
        )
        ax.plot(
            times,
            ke_norm,
            color=resolved.palette[0],
            lw=1.35,
            ls="-",
            label=r"$\langle K(t) \rangle / k_B T$",
        )
        ax.plot(
            times,
            pe_norm,
            color=resolved.palette[1],
            lw=1.25,
            ls="-.",
            label=r"$\langle U(t) \rangle / k_B T$",
        )

        y_min = min(0.32, float(min(np.min(ke_norm), np.min(pe_norm))) - 0.08)
        y_max = max(0.76, float(max(np.max(ke_norm), np.max(pe_norm))) + 0.14)
        ax.set_xlabel(r"Time $t$")
        ax.set_ylabel(r"Mean energy $/ k_B T$")
        ax.set_xlim(float(times[0]), float(times[-1]))
        ax.set_ylim(y_min, y_max)
        ax.legend(loc="upper right")

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )


class Ising2DBinderCrossingRecipe:
    """Renders multi-size L Binder cumulant U4(T) finite-size scaling curves with Tc crossing."""

    name = "ising_2d_binder_crossing"
    supported_domains = ("statphys",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("Ising2DBinderCrossingRecipe requires at least one RunArtifact")
        opts = options or {}
        resolved = apply_journal_style(style)

        tc = 2.0 / np.log(1.0 + np.sqrt(2.0))
        u4_crit = 0.6107

        grouped: dict[int, list[tuple[float, float, float]]] = {}
        all_temps: list[float] = []
        for run in runs:
            data = load_run_data(run.data_h5_path)
            coupling_j = max(float(data["J"]), 1e-12)
            t_norm = float(data["temperature"]) / coupling_j
            lattice_size = int(np.asarray(data["final_spins"]).shape[0])

            obs = run.observables.get("statphys.binder_cumulant")
            if obs is not None and isinstance(obs.value, (int, float)):
                u4_val = float(obs.value)
                err_val = float(obs.stderr or 0.0)
            else:
                mags = np.asarray(data["magnetizations"], dtype=np.float64)
                m2 = float(np.mean(mags ** 2))
                u4_val = 0.0 if m2 <= 0.0 else float(1.0 - np.mean(mags ** 4) / (3.0 * m2 * m2))
                err_val = 0.0

            grouped.setdefault(lattice_size, []).append((t_norm, u4_val, err_val))
            all_temps.append(t_norm)

        series_colors = (
            resolved.palette[0],
            resolved.palette[1],
            resolved.palette[4],
            resolved.palette[5],
            resolved.palette[3],
        )
        markers = ("o", "s", "^", "D", "v")

        w_in = mm_to_inches(resolved.width_mm)
        h_in = w_in * 0.68
        fig, ax = plt.subplots(figsize=(w_in, h_in), dpi=300)

        ax.axhline(0.0, color="#CBD5E1", lw=0.6, zorder=0)
        ax.axhline(2.0 / 3.0, color="#CBD5E1", lw=0.6, ls="--", zorder=0)
        ax.axvline(
            tc,
            color=resolved.palette[2],
            lw=0.95,
            ls="--",
            label=rf"$T_c = {tc:.3f}$",
            zorder=1,
        )
        ax.axhline(
            u4_crit,
            color=resolved.palette[3],
            lw=0.8,
            ls=":",
            label=rf"$U_4^* = {u4_crit:.3f}$",
            zorder=1,
        )

        for idx, lattice_size in enumerate(sorted(grouped)):
            pts = sorted(grouped[lattice_size], key=lambda item: item[0])
            ts = np.array([p[0] for p in pts], dtype=np.float64)
            u4s = np.array([p[1] for p in pts], dtype=np.float64)
            errs = np.array([p[2] for p in pts], dtype=np.float64)
            color = series_colors[idx % len(series_colors)]
            marker = markers[idx % len(markers)]

            if len(pts) >= 2:
                ax.plot(ts, u4s, color=color, lw=1.15, alpha=0.9, zorder=2)
            ax.errorbar(
                ts,
                u4s,
                yerr=errs,
                fmt=marker,
                color=color,
                markersize=3.6,
                capsize=1.8,
                lw=0.85,
                label=rf"$L = {lattice_size}$",
                zorder=3,
            )

        t_lo = min(1.8, float(min(all_temps)) - 0.12)
        t_hi = max(2.8, float(max(all_temps)) + 0.12)
        ax.set_xlabel(r"Temperature $T / J$")
        ax.set_ylabel(r"Binder cumulant $U_4$")
        ax.set_xlim(t_lo, t_hi)
        ax.set_ylim(-0.06, 0.74)
        n_entries = len(grouped) + 2
        ax.legend(loc="lower left", ncol=2 if n_entries > 4 else 1, columnspacing=0.9)

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )


class SpinChainQPTRecipe:
    """Renders 1D TFIM quantum phase transition: spectral gap and half-chain entanglement vs h_x."""

    name = "spin_chain_qpt_scaling"
    supported_domains = ("quantum",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("SpinChainQPTRecipe requires at least one RunArtifact")
        opts = options or {}
        resolved = apply_journal_style(style)

        grouped: dict[int, list[tuple[float, float, float]]] = {}
        all_hx: list[float] = []
        all_gaps: list[float] = []
        all_ents: list[float] = []

        for run in runs:
            data = load_run_data(run.data_h5_path)
            j_scale = max(abs(float(data["J_z"])), 1e-12)
            hx_norm = float(data["h_x"]) / j_scale
            n_sites = int(data["N"])

            obs_gap = run.observables.get("quantum.spectral_gap")
            if obs_gap is not None and isinstance(obs_gap.value, (int, float)):
                gap_val = float(obs_gap.value) / j_scale
            else:
                evals = np.asarray(data["eigenvalues"], dtype=np.float64)
                gap_val = float(evals[1] - evals[0]) / j_scale

            obs_ent = run.observables.get("quantum.entanglement_entropy")
            if obs_ent is not None and isinstance(obs_ent.value, (int, float)):
                ent_val = float(obs_ent.value)
            else:
                ent_val = float(data["entanglement_entropy"])

            grouped.setdefault(n_sites, []).append((hx_norm, gap_val, ent_val))
            all_hx.append(hx_norm)
            all_gaps.append(gap_val)
            all_ents.append(ent_val)

        series_colors = (
            resolved.palette[0],
            resolved.palette[1],
            resolved.palette[4],
            resolved.palette[5],
        )
        markers = ("o", "s", "^", "D")

        w_in = mm_to_inches(resolved.width_mm)
        h_in = w_in * 0.96
        fig, (ax_gap, ax_ent) = plt.subplots(2, 1, sharex=True, figsize=(w_in, h_in), dpi=300)

        hx_lo = min(0.15, float(min(all_hx)) - 0.12)
        hx_hi = max(2.15, float(max(all_hx)) + 0.12)

        # Top panel: Spectral gap Delta / |J_z|
        hx_asymp = np.linspace(1.0, hx_hi, 120)
        ax_gap.plot(
            hx_asymp,
            2.0 * (hx_asymp - 1.0),
            color=resolved.palette[3],
            lw=0.95,
            ls=":",
            label=r"$\Delta_\infty = 2(h_x - 1)$",
            zorder=1,
        )
        ax_gap.axvline(
            1.0,
            color=resolved.palette[2],
            lw=0.9,
            ls="--",
            label=r"$h_c = 1$",
            zorder=1,
        )

        # Bottom panel: Half-chain entanglement entropy S_vN
        ln2 = float(np.log(2.0))
        ax_ent.axhline(
            ln2,
            color=resolved.palette[3],
            lw=0.85,
            ls=":",
            label=r"$\ln 2$",
            zorder=1,
        )
        ax_ent.axvline(1.0, color=resolved.palette[2], lw=0.9, ls="--", zorder=1)

        for idx, n_sites in enumerate(sorted(grouped)):
            pts = sorted(grouped[n_sites], key=lambda item: item[0])
            hxs = np.array([p[0] for p in pts], dtype=np.float64)
            gaps = np.array([p[1] for p in pts], dtype=np.float64)
            ents = np.array([p[2] for p in pts], dtype=np.float64)
            color = series_colors[idx % len(series_colors)]
            marker = markers[idx % len(markers)]

            if len(pts) >= 2:
                ax_gap.plot(hxs, gaps, color=color, lw=1.15, alpha=0.9, zorder=2)
                ax_ent.plot(hxs, ents, color=color, lw=1.15, alpha=0.9, zorder=2)
            ax_gap.plot(
                hxs,
                gaps,
                linestyle="none",
                marker=marker,
                color=color,
                markersize=3.6,
                label=rf"$N = {n_sites}$",
                zorder=3,
            )
            ax_ent.plot(
                hxs,
                ents,
                linestyle="none",
                marker=marker,
                color=color,
                markersize=3.6,
                zorder=3,
            )

        gap_hi = max(2.4, float(max(all_gaps)) * 1.15)
        ent_hi = max(0.82, float(max(all_ents)) * 1.18)

        ax_gap.set_ylabel(r"Gap $\Delta / |J_z|$")
        ax_gap.set_ylim(-0.08, gap_hi)
        ax_gap.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_gap.legend(loc="upper left", ncol=1, labelspacing=0.28)
        ax_gap.text(0.96, 0.10, "(a)", transform=ax_gap.transAxes, ha="right", va="bottom", fontweight="bold")

        ax_ent.set_xlabel(r"Transverse field $h_x / |J_z|$")
        ax_ent.set_ylabel(r"Entropy $S_{\mathrm{vN}}$")
        ax_ent.set_xlim(hx_lo, hx_hi)
        ax_ent.set_ylim(-0.04, ent_hi)
        ax_ent.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_ent.legend(loc="upper right")
        ax_ent.text(0.04, 0.10, "(b)", transform=ax_ent.transAxes, ha="left", va="bottom", fontweight="bold")

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )


class KramersEscapeRecipe:
    """Renders double-well survival probability decay S(t) and Arrhenius escape-rate scaling."""

    name = "kramers_escape_arrhenius"
    supported_domains = ("thermo",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("KramersEscapeRecipe requires at least one RunArtifact")
        opts = options or {}
        resolved = apply_journal_style(style)

        records: list[dict[str, Any]] = []
        for run in runs:
            data = load_run_data(run.data_h5_path)
            barrier = float(data["barrier_height"])
            k_bt = max(float(data["kBT"]), 1e-12)
            gamma = max(float(data["gamma"]), 1e-12)
            x_target = float(data["x_target"])
            beta_du = barrier / k_bt

            obs = run.observables.get("thermo.kramers_escape_rate")
            if obs is not None and isinstance(obs.value, (int, float)):
                rate_val = float(obs.value)
                err_val = float(obs.stderr or 0.0)
            else:
                fpt = np.asarray(data["first_passage_times"], dtype=np.float64)
                rate_val = float(1.0 / max(np.mean(fpt), 1e-12))
                err_val = 0.0

            records.append(
                {
                    "beta_du": beta_du,
                    "barrier": barrier,
                    "k_bt": k_bt,
                    "gamma": gamma,
                    "x_target": x_target,
                    "rate": rate_val,
                    "err": err_val,
                    "exact_mfpt": float(data["exact_mfpt"]),
                    "times": np.asarray(data["times"], dtype=np.float64),
                    "survival": np.asarray(data["survival_fraction"], dtype=np.float64),
                }
            )

        records.sort(key=lambda r: r["beta_du"])
        ref = records[0]

        w_in = mm_to_inches(resolved.width_mm)
        h_in = w_in * 0.96
        fig, (ax_surv, ax_arrh) = plt.subplots(2, 1, figsize=(w_in, h_in), dpi=300)

        # Panel (a): Survival probability S(t) on semi-log scale (up to 3 representative barriers)
        if len(records) <= 3:
            surv_subset = records
        else:
            surv_subset = [records[0], records[len(records) // 2], records[-1]]

        series_colors = (resolved.palette[0], resolved.palette[1], resolved.palette[4])
        t_max_plot = 0.0
        for idx, rec in enumerate(surv_subset):
            times = rec["times"]
            surv = rec["survival"]
            mask = surv >= 0.02
            if not np.any(mask):
                mask = np.ones_like(surv, dtype=bool)
            t_sel = times[mask]
            s_sel = surv[mask]
            t_max_plot = max(t_max_plot, float(t_sel[-1]))
            color = series_colors[idx % len(series_colors)]
            ax_surv.plot(
                t_sel,
                s_sel,
                color=color,
                lw=1.3,
                label=rf"$\beta\Delta U = {rec['beta_du']:.1f}$",
                zorder=2,
            )
            t_theory = np.linspace(0.0, float(t_sel[-1]), 120)
            s_theory = np.exp(-t_theory / max(rec["exact_mfpt"], 1e-12))
            ax_surv.plot(
                t_theory,
                s_theory,
                color=resolved.palette[2] if len(surv_subset) == 1 else color,
                lw=0.9,
                ls="--",
                alpha=0.85,
                label=r"$\exp(-t/\tau_{\mathrm{MFPT}})$" if len(surv_subset) == 1 else None,
                zorder=1,
            )

        ax_surv.set_yscale("log")
        ax_surv.set_xlim(0.0, max(t_max_plot * 1.04, 1.0))
        ax_surv.set_ylim(0.015, 1.45)
        ax_surv.set_xlabel(r"Time $t$")
        ax_surv.set_ylabel(r"Survival $S(t)$")
        ax_surv.legend(loc="upper right", labelspacing=0.25)
        ax_surv.text(0.04, 0.10, "(a)", transform=ax_surv.transAxes, ha="left", va="bottom", fontweight="bold")

        # Panel (b): Arrhenius escape-rate scaling k vs beta * DeltaU
        bdu_vals = np.array([r["beta_du"] for r in records], dtype=np.float64)
        rates = np.array([r["rate"] for r in records], dtype=np.float64)
        errs = np.array([r["err"] for r in records], dtype=np.float64)

        bdu_lo = min(1.4, float(np.min(bdu_vals)) - 0.25)
        bdu_hi = max(4.2, float(np.max(bdu_vals)) + 0.25)
        bdu_grid = np.linspace(bdu_lo, bdu_hi, 24)
        exact_curve = np.array(
            [
                1.0 / exact_pontryagin_mfpt(
                    float(b * ref["k_bt"]), ref["k_bt"], ref["gamma"], x_target=ref["x_target"]
                )
                for b in bdu_grid
            ],
            dtype=np.float64,
        )
        asymp_curve = np.array(
            [
                exact_kramers_asymptotic_rate(float(b * ref["k_bt"]), ref["k_bt"], ref["gamma"])
                for b in bdu_grid
            ],
            dtype=np.float64,
        )

        ax_arrh.plot(
            bdu_grid,
            exact_curve,
            color=resolved.palette[0],
            lw=1.25,
            label="Exact MFPT",
            zorder=1,
        )
        ax_arrh.plot(
            bdu_grid,
            asymp_curve,
            color=resolved.palette[3],
            lw=0.95,
            ls=":",
            label="Kramers asymp.",
            zorder=1,
        )
        ax_arrh.errorbar(
            bdu_vals,
            rates,
            yerr=errs,
            fmt="o",
            color=resolved.palette[1],
            markeredgecolor=resolved.palette[0],
            markeredgewidth=0.55,
            markersize=3.8,
            capsize=1.8,
            lw=0.85,
            label=r"Langevin $\hat{k}$",
            zorder=3,
        )

        ax_arrh.set_yscale("log")
        ax_arrh.set_xlim(bdu_lo, bdu_hi)
        y_lo = min(float(np.min(exact_curve)), float(np.min(rates))) * 0.55
        y_hi = max(float(np.max(asymp_curve)), float(np.max(rates))) * 1.65
        ax_arrh.set_ylim(max(y_lo, 1e-4), y_hi)
        ax_arrh.set_xlabel(r"Barrier height $\Delta U / k_B T$")
        ax_arrh.set_ylabel(r"Escape rate $k$")
        ax_arrh.legend(loc="lower left", labelspacing=0.25)
        ax_arrh.text(0.96, 0.88, "(b)", transform=ax_arrh.transAxes, ha="right", va="top", fontweight="bold")

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )



class Potts2DTransitionRecipe:
    """Renders 2D q-state Potts order parameter <m> and specific heat c_V/k_B vs T/T_c(q)."""

    name = "potts_2d_phase_transition"
    supported_domains = ("statphys",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("Potts2DTransitionRecipe requires at least one RunArtifact")
        opts = options or {}
        resolved = apply_journal_style(style)

        grouped: dict[int, list[tuple[float, float, float, float, float]]] = {}
        all_t_red: list[float] = []
        all_cv: list[float] = []

        for run in runs:
            data = load_run_data(run.data_h5_path)
            q = int(data["q"])
            coupling_j = max(float(data["J"]), 1e-12)
            k_b = max(float(data["kB"]), 1e-12)
            temp = float(data["temperature"])
            tc = (
                float(data["exact_tc"])
                if "exact_tc" in data
                else exact_potts_2d_tc(q, coupling_j, k_b)
            )
            t_red = temp / max(tc, 1e-12)

            obs_m = run.observables.get("statphys.potts_order_parameter")
            if obs_m is not None and isinstance(obs_m.value, (int, float)):
                m_val = float(obs_m.value)
                m_err = float(obs_m.stderr or 0.0)
            else:
                m_arr = np.asarray(data["order_parameters"], dtype=np.float64)
                m_val = float(np.mean(m_arr))
                m_err = float(np.std(m_arr) / np.sqrt(max(m_arr.size, 1)))

            obs_cv = run.observables.get("statphys.potts_specific_heat")
            if obs_cv is not None and isinstance(obs_cv.value, (int, float)):
                cv_val = float(obs_cv.value)
                cv_err = float(obs_cv.stderr or 0.0)
            else:
                e_arr = np.asarray(data["energies"], dtype=np.float64)
                n_sites = float(np.asarray(data["final_spins"]).size)
                beta = 1.0 / max(k_b * temp, 1e-12)
                cv_val = float((beta ** 2) * n_sites * np.var(e_arr))
                cv_err = 0.0

            grouped.setdefault(q, []).append((t_red, m_val, m_err, cv_val, cv_err))
            all_t_red.append(t_red)
            all_cv.append(cv_val + cv_err)

        series_colors = (
            resolved.palette[0],
            resolved.palette[1],
            resolved.palette[4],
            resolved.palette[5],
        )
        markers = ("o", "s", "^", "D")

        w_in = mm_to_inches(resolved.width_mm)
        h_in = w_in * 0.96
        fig, (ax_m, ax_cv) = plt.subplots(2, 1, sharex=True, figsize=(w_in, h_in), dpi=300)

        t_lo = min(0.72, float(min(all_t_red)) - 0.05)
        t_hi = max(1.32, float(max(all_t_red)) + 0.05)

        ax_m.axvline(
            1.0,
            color=resolved.palette[2],
            lw=0.9,
            ls="--",
            label=r"$T_c(q)$ exact",
            zorder=1,
        )
        ax_cv.axvline(1.0, color=resolved.palette[2], lw=0.9, ls="--", zorder=1)

        for idx, q in enumerate(sorted(grouped)):
            pts = sorted(grouped[q], key=lambda item: item[0])
            ts = np.array([p[0] for p in pts], dtype=np.float64)
            ms = np.array([p[1] for p in pts], dtype=np.float64)
            m_errs = np.array([p[2] for p in pts], dtype=np.float64)
            cvs = np.array([p[3] for p in pts], dtype=np.float64)
            cv_errs = np.array([p[4] for p in pts], dtype=np.float64)

            color = series_colors[idx % len(series_colors)]
            marker = markers[idx % len(markers)]
            order_tag = "cont." if q <= 4 else "1st-ord."

            if len(pts) >= 2:
                ax_m.plot(ts, ms, color=color, lw=1.15, alpha=0.9, zorder=2)
                ax_cv.plot(ts, cvs, color=color, lw=1.15, alpha=0.9, zorder=2)
            ax_m.errorbar(
                ts,
                ms,
                yerr=m_errs,
                fmt=marker,
                color=color,
                markersize=3.6,
                capsize=1.8,
                lw=0.85,
                label=rf"$q = {q}$ ({order_tag})",
                zorder=3,
            )
            ax_cv.errorbar(
                ts,
                cvs,
                yerr=cv_errs,
                fmt=marker,
                color=color,
                markersize=3.6,
                capsize=1.8,
                lw=0.85,
                zorder=3,
            )

        cv_hi = max(2.0, float(max(all_cv)) * 1.18)

        ax_m.set_ylabel(r"Order param. $\langle m \rangle$")
        ax_m.set_ylim(-0.06, 1.10)
        ax_m.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_m.legend(loc="lower left", labelspacing=0.25)
        ax_m.text(0.96, 0.88, "(a)", transform=ax_m.transAxes, ha="right", va="top", fontweight="bold")

        ax_cv.set_xlabel(r"Reduced temperature $T / T_c(q)$")
        ax_cv.set_ylabel(r"Specific heat $c_V / k_B$")
        ax_cv.set_xlim(t_lo, t_hi)
        ax_cv.set_ylim(-0.06 * cv_hi, cv_hi)
        ax_cv.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_cv.text(0.96, 0.88, "(b)", transform=ax_cv.transAxes, ha="right", va="top", fontweight="bold")

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )



class Ising3DCriticalRecipe:
    """Renders 3D Ising multi-size L Binder cumulant U4(T) crossing and susceptibility chi(T) peak."""

    name = "ising_3d_binder_susceptibility"
    supported_domains = ("statphys",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("Ising3DCriticalRecipe requires at least one RunArtifact")
        opts = options or {}
        resolved = apply_journal_style(style)

        tc = exact_ising_3d_tc(1.0, 1.0)
        u4_crit = ISING_3D_U4_CRIT

        grouped: dict[int, list[tuple[float, float, float, float, float]]] = {}
        all_temps: list[float] = []
        all_u4_lo: list[float] = []
        all_chi: list[float] = []

        for run in runs:
            data = load_run_data(run.data_h5_path)
            coupling_j = max(float(data["J"]), 1e-12)
            k_b = max(float(data["kB"]), 1e-12)
            temp = float(data["temperature"])
            t_norm = temp / coupling_j
            spins = np.asarray(data["final_spins"])
            lattice_size = int(spins.shape[0])
            n_sites = float(spins.size)

            obs_u4 = run.observables.get("statphys.binder_cumulant")
            if obs_u4 is not None and isinstance(obs_u4.value, (int, float)):
                u4_val = float(obs_u4.value)
                u4_err = float(obs_u4.stderr or 0.0)
            else:
                mags = np.asarray(data["magnetizations"], dtype=np.float64)
                m2 = float(np.mean(mags ** 2))
                u4_val = 0.0 if m2 <= 0.0 else float(1.0 - np.mean(mags ** 4) / (3.0 * m2 * m2))
                u4_err = 0.0

            obs_chi = run.observables.get("statphys.magnetic_susceptibility")
            if obs_chi is not None and isinstance(obs_chi.value, (int, float)):
                chi_val = float(obs_chi.value) * coupling_j
                chi_err = float(obs_chi.stderr or 0.0) * coupling_j
            else:
                mags = np.asarray(data["magnetizations"], dtype=np.float64)
                beta = 1.0 / max(k_b * temp, 1e-12)
                chi_val = float(beta * n_sites * np.var(mags)) * coupling_j
                chi_err = 0.0

            grouped.setdefault(lattice_size, []).append((t_norm, u4_val, u4_err, chi_val, chi_err))
            all_temps.append(t_norm)
            all_u4_lo.append(u4_val - u4_err)
            all_chi.append(chi_val + chi_err)

        series_colors = (
            resolved.palette[0],
            resolved.palette[1],
            resolved.palette[4],
            resolved.palette[5],
        )
        markers = ("o", "s", "^", "D")

        w_in = mm_to_inches(resolved.width_mm)
        h_in = w_in * 0.96
        fig, (ax_u4, ax_chi) = plt.subplots(2, 1, sharex=True, figsize=(w_in, h_in), dpi=300)

        t_lo = min(3.75, float(min(all_temps)) - 0.15)
        t_hi = max(5.25, float(max(all_temps)) + 0.15)

        ax_u4.axhline(0.0, color="#CBD5E1", lw=0.6, zorder=0)
        ax_u4.axhline(2.0 / 3.0, color="#CBD5E1", lw=0.6, ls="--", zorder=0)
        ax_u4.axvline(
            tc,
            color=resolved.palette[2],
            lw=0.95,
            ls="--",
            label=rf"$T_c = {tc:.3f}$",
            zorder=1,
        )
        ax_u4.axhline(
            u4_crit,
            color=resolved.palette[3],
            lw=0.8,
            ls=":",
            label=rf"$U_4^* = {u4_crit:.3f}$",
            zorder=1,
        )
        ax_chi.axvline(tc, color=resolved.palette[2], lw=0.95, ls="--", zorder=1)

        for idx, lattice_size in enumerate(sorted(grouped)):
            pts = sorted(grouped[lattice_size], key=lambda item: item[0])
            ts = np.array([p[0] for p in pts], dtype=np.float64)
            u4s = np.array([p[1] for p in pts], dtype=np.float64)
            u4_errs = np.array([p[2] for p in pts], dtype=np.float64)
            chis = np.array([p[3] for p in pts], dtype=np.float64)
            chi_errs = np.array([p[4] for p in pts], dtype=np.float64)

            color = series_colors[idx % len(series_colors)]
            marker = markers[idx % len(markers)]

            if len(pts) >= 2:
                ax_u4.plot(ts, u4s, color=color, lw=1.15, alpha=0.9, zorder=2)
                ax_chi.plot(ts, chis, color=color, lw=1.15, alpha=0.9, zorder=2)
            ax_u4.errorbar(
                ts,
                u4s,
                yerr=u4_errs,
                fmt=marker,
                color=color,
                markersize=3.6,
                capsize=1.8,
                lw=0.85,
                label=rf"$L = {lattice_size}$",
                zorder=3,
            )
            ax_chi.errorbar(
                ts,
                chis,
                yerr=chi_errs,
                fmt=marker,
                color=color,
                markersize=3.6,
                capsize=1.8,
                lw=0.85,
                zorder=3,
            )

        chi_hi = max(2.0, float(max(all_chi)) * 1.18)

        u4_lo = max(-0.25, min(-0.06, float(min(all_u4_lo)) - 0.04))
        ax_u4.set_ylabel(r"Binder cumulant $U_4$")
        ax_u4.set_ylim(u4_lo, 0.74)
        ax_u4.yaxis.set_major_locator(MaxNLocator(nbins=4))
        n_entries = len(grouped) + 2
        ax_u4.legend(loc="lower left", ncol=2 if n_entries > 4 else 1, columnspacing=0.9, labelspacing=0.25)
        ax_u4.text(0.96, 0.88, "(a)", transform=ax_u4.transAxes, ha="right", va="top", fontweight="bold")

        ax_chi.set_xlabel(r"Temperature $T / J$")
        ax_chi.set_ylabel(r"Susceptibility $\chi J$")
        ax_chi.set_xlim(t_lo, t_hi)
        ax_chi.set_ylim(-0.06 * chi_hi, chi_hi)
        ax_chi.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_chi.text(0.96, 0.88, "(b)", transform=ax_chi.transAxes, ha="right", va="top", fontweight="bold")

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )


class FlashingRatchetTransportRecipe:
    """Renders 1D flashing Brownian ratchet drift velocity v and Stokes efficiency vs flash period."""

    name = "flashing_ratchet_transport"
    supported_domains = ("thermo",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("FlashingRatchetTransportRecipe requires at least one RunArtifact")
        opts = options or {}
        resolved = apply_journal_style(style)

        records: list[tuple[float, float, float, float, float]] = []
        for run in runs:
            data = load_run_data(run.data_h5_path)
            t_flash = float(data["flash_period"])

            obs_v = run.observables.get("thermo.ratchet_drift_velocity")
            if obs_v is not None and isinstance(obs_v.value, (int, float)):
                v_val = float(obs_v.value)
                v_err = float(obs_v.stderr or 0.0)
            else:
                v_val = float(data["drift_velocity"])
                v_err = float(data["drift_velocity_stderr"]) if "drift_velocity_stderr" in data else 0.0

            obs_eta = run.observables.get("thermo.ratchet_stokes_efficiency")
            if obs_eta is not None and isinstance(obs_eta.value, (int, float)):
                eta_val = float(obs_eta.value)
                eta_err = float(obs_eta.stderr or 0.0)
            else:
                eta_val = float(data["stokes_efficiency"])
                eta_err = 0.0

            records.append((t_flash, v_val, v_err, eta_val * 100.0, eta_err * 100.0))

        records.sort(key=lambda item: item[0])
        t_vals = np.asarray([r[0] for r in records], dtype=np.float64)
        v_vals = np.asarray([r[1] for r in records], dtype=np.float64)
        v_errs = np.asarray([r[2] for r in records], dtype=np.float64)
        eta_pct = np.asarray([r[3] for r in records], dtype=np.float64)
        eta_errs = np.asarray([r[4] for r in records], dtype=np.float64)

        w_in = mm_to_inches(resolved.width_mm)
        h_in = w_in * 0.96
        fig, (ax_v, ax_eta) = plt.subplots(
            2,
            1,
            sharex=True,
            figsize=(w_in, h_in),
            dpi=300,
        )

        ax_v.axhline(
            0.0,
            color=resolved.palette[3],
            lw=0.75,
            ls="--",
            alpha=0.8,
            label=r"Detailed balance ($v=0$)",
            zorder=1,
        )

        peak_idx = int(np.argmax(v_vals))
        if t_vals.size >= 3:
            t_peak = float(t_vals[peak_idx])
            ax_v.axvline(
                t_peak,
                color=resolved.palette[2],
                lw=0.8,
                ls=":",
                alpha=0.75,
                label=rf"Peak $T_{{\mathrm{{flash}}}}^* = {t_peak:g}$",
                zorder=1,
            )
            ax_eta.axvline(
                t_peak,
                color=resolved.palette[2],
                lw=0.8,
                ls=":",
                alpha=0.75,
                zorder=1,
            )

        ax_v.errorbar(
            t_vals,
            v_vals,
            yerr=v_errs,
            fmt="-o" if t_vals.size > 1 else "o",
            color=resolved.palette[0],
            markerfacecolor=resolved.palette[1],
            markeredgecolor=resolved.palette[0],
            markeredgewidth=0.6,
            markersize=3.8,
            capsize=1.8,
            lw=1.1,
            label=r"Langevin $\langle v \rangle$",
            zorder=3,
        )

        if t_vals.size > 1:
            ax_eta.fill_between(
                t_vals,
                0.0,
                np.maximum(eta_pct, 0.0),
                color=resolved.palette[2],
                alpha=0.10,
                zorder=1,
            )

        ax_eta.errorbar(
            t_vals,
            eta_pct,
            yerr=eta_errs,
            fmt="-s" if t_vals.size > 1 else "s",
            color=resolved.palette[2],
            markerfacecolor="white",
            markeredgecolor=resolved.palette[2],
            markeredgewidth=0.85,
            markersize=3.6,
            capsize=1.8,
            lw=1.1,
            label=r"Stokes $\eta_{\mathrm{S}}$",
            zorder=3,
        )

        ax_eta.set_xscale("log")
        if t_vals.size > 1:
            t_lo = float(np.min(t_vals)) * 0.68
            t_hi = float(np.max(t_vals)) * 1.48
        else:
            t_lo = float(t_vals[0]) * 0.5
            t_hi = float(t_vals[0]) * 2.0
        ax_eta.set_xlim(t_lo, t_hi)

        v_max = max(float(np.max(v_vals + v_errs)), 0.05)
        v_min = min(float(np.min(v_vals - v_errs)), 0.0)
        v_span = max(v_max - v_min, 0.05)
        ax_v.set_ylim(v_min - 0.14 * v_span, v_max + 0.22 * v_span)
        ax_v.set_ylabel(r"Drift velocity $v$")
        ax_v.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_v.legend(loc="upper right", labelspacing=0.22)
        ax_v.text(0.03, 0.92, "(a)", transform=ax_v.transAxes, ha="left", va="top", fontweight="bold")

        eta_max = max(float(np.max(eta_pct + eta_errs)), 0.2)
        ax_eta.set_ylim(-0.08 * eta_max, eta_max * 1.24)
        ax_eta.set_xlabel(r"Flash period $T_{\mathrm{flash}}$")
        ax_eta.set_ylabel(r"Stokes eff. $\eta_{\mathrm{S}}$ (%)")
        ax_eta.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_eta.legend(loc="upper right", labelspacing=0.22)
        ax_eta.text(0.03, 0.92, "(b)", transform=ax_eta.transAxes, ha="left", va="top", fontweight="bold")

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )


class GPE1DSolitonRecipe:
    """Renders 1D Gross-Pitaevskii BEC soliton spacetime density map and numerical vs exact profile."""

    name = "gpe_1d_soliton_dynamics"
    supported_domains = ("quantum",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("GPE1DSolitonRecipe requires at least one RunArtifact")
        opts = options or {}
        resolved = apply_journal_style(style)
        run = runs[0]
        data = load_run_data(run.data_h5_path)

        x = np.asarray(data["x"], dtype=np.float64)
        times = np.asarray(data["times"], dtype=np.float64)
        snapshots = np.asarray(data["density_snapshots"], dtype=np.float64)
        dens0 = np.abs(np.asarray(data["psi0"])) ** 2
        dens_f = np.abs(np.asarray(data["psi"])) ** 2
        psi_exact = np.asarray(data["psi_exact"])
        has_exact = bool(np.all(np.isfinite(psi_exact.real)) and np.all(np.isfinite(psi_exact.imag)))
        dens_exact = np.abs(psi_exact) ** 2 if has_exact else None
        g_val = float(data["g"])

        cmap = LinearSegmentedColormap.from_list(
            "phasebench_gpe_navy",
            ["#FFFFFF", "#E2ECF5", "#5B8FB9", resolved.palette[0]],
        )

        w_in = mm_to_inches(resolved.width_mm)
        h_in = w_in * 1.04
        fig, (ax_map, ax_prof) = plt.subplots(
            2,
            1,
            sharex=True,
            figsize=(w_in, h_in),
            dpi=300,
        )

        vmax = float(max(np.max(snapshots), 1e-12))
        extent = [float(x[0]), float(x[-1]), float(times[0]), float(times[-1])]
        im = ax_map.imshow(
            snapshots,
            origin="lower",
            extent=extent,
            aspect="auto",
            cmap=cmap,
            vmin=0.0,
            vmax=vmax,
            interpolation="bilinear",
        )

        cbar = fig.colorbar(
            im,
            ax=ax_map,
            location="top",
            fraction=0.075,
            pad=0.06,
            aspect=28,
        )
        cbar.set_label(r"Density $|\psi(x, t)|^2$", labelpad=3.0)
        cbar.locator = MaxNLocator(nbins=4)
        cbar.update_ticks()

        ax_map.set_ylabel(r"Time $t$")
        ax_map.yaxis.set_major_locator(MaxNLocator(nbins=4))
        map_label_color = "white" if g_val > 0.0 else resolved.palette[0]
        ax_map.text(
            0.03,
            0.90,
            "(a)",
            transform=ax_map.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
            color=map_label_color,
        )

        # Panel (b): Initial vs Final Numerical & Analytical Density Profile
        ax_prof.plot(
            x,
            dens0,
            color=resolved.palette[3],
            lw=0.95,
            ls="--",
            label=r"$t = 0$",
            zorder=1,
        )
        ax_prof.plot(
            x,
            dens_f,
            color=resolved.palette[0],
            lw=1.35,
            ls="-",
            label=r"Split-step $t_f$",
            zorder=2,
        )
        if g_val <= 0.0:
            ax_prof.fill_between(x, 0.0, dens_f, color=resolved.palette[1], alpha=0.14, zorder=1)
        if dens_exact is not None:
            ax_prof.plot(
                x,
                dens_exact,
                color=resolved.palette[2],
                lw=1.25,
                ls=":",
                label="Exact soliton",
                zorder=3,
            )

        y_max = float(max(np.max(dens0), np.max(dens_f), 1e-12))
        ax_prof.set_xlabel(r"Position $x$")
        ax_prof.set_ylabel(r"Density $|\psi|^2$")
        ax_prof.set_xlim(float(x[0]), float(x[-1]))
        y_hi_factor = 1.34 if g_val > 0.0 else 1.24
        ax_prof.set_ylim(-0.05 * y_max, y_max * y_hi_factor)
        ax_prof.yaxis.set_major_locator(MaxNLocator(nbins=4))

        if g_val > 0.0:
            ax_prof.legend(loc="upper right", ncol=3, columnspacing=0.75, handlelength=1.35)
            ax_prof.text(0.03, 0.92, "(b)", transform=ax_prof.transAxes, ha="left", va="top", fontweight="bold")
        else:
            x_mid = 0.5 * (float(x[0]) + float(x[-1]))
            peak_x = float(x[int(np.argmax(dens_f))])
            if peak_x >= x_mid:
                ax_prof.legend(loc="upper left", labelspacing=0.22)
                ax_prof.text(0.97, 0.90, "(b)", transform=ax_prof.transAxes, ha="right", va="top", fontweight="bold")
            else:
                ax_prof.legend(loc="upper right", labelspacing=0.22)
                ax_prof.text(0.03, 0.90, "(b)", transform=ax_prof.transAxes, ha="left", va="top", fontweight="bold")

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )




class BrownianHeatEngineTradeoffRecipe:
    """Renders 1D Brownian heat engine power-efficiency trade-off, CA/Carnot bounds, and entropy production."""

    name = "brownian_heat_engine_tradeoff"
    supported_domains = ("thermo",)

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact:
        if not runs:
            raise ValueError("BrownianHeatEngineTradeoffRecipe requires at least one RunArtifact")
        opts = options or {}
        resolved = apply_journal_style(style)

        first_data = load_run_data(runs[0].data_h5_path)
        t_hot = float(first_data["T_hot"])
        t_cold = float(first_data["T_cold"])
        kappa_cycle = np.asarray(first_data["kappa_cycle"], dtype=np.float64)
        k_max = float(kappa_cycle[0])
        k_min = float(kappa_cycle[kappa_cycle.size // 2])
        k_end = float(kappa_cycle[-1])
        protocol = (
            "carnot"
            if abs(k_end - k_max * (t_cold / t_hot)) < 1e-3 * max(k_max, 1.0)
            else "stirling"
        )
        gamma = float(opts.get("gamma", 1.0))

        eta_c = (
            float(first_data["carnot_efficiency"])
            if "carnot_efficiency" in first_data
            else carnot_efficiency(t_hot, t_cold)
        )
        eta_ca = (
            float(first_data["curzon_ahlborn_efficiency"])
            if "curzon_ahlborn_efficiency" in first_data
            else curzon_ahlborn_efficiency(t_hot, t_cold)
        )

        records: list[tuple[float, float, float, float, float, float, float]] = []
        for run in runs:
            data = load_run_data(run.data_h5_path)
            tau = float(data["cycle_period"])

            obs_p = run.observables.get("thermo.heat_engine_power")
            if obs_p is not None and isinstance(obs_p.value, (int, float)):
                p_val = float(obs_p.value)
                p_err = float(obs_p.stderr or 0.0)
            else:
                p_samples = np.asarray(data["power_samples"], dtype=np.float64)
                p_val = float(np.mean(p_samples))
                p_err = (
                    float(np.std(p_samples, ddof=1) / np.sqrt(p_samples.size))
                    if p_samples.size > 1
                    else 0.0
                )

            obs_eta = run.observables.get("thermo.heat_engine_efficiency")
            if obs_eta is not None and isinstance(obs_eta.value, (int, float)):
                eta_val = float(obs_eta.value)
                eta_err = float(obs_eta.stderr or 0.0)
            else:
                w_s = np.asarray(data["work_cycle_samples"], dtype=np.float64)
                qh_s = np.asarray(data["q_hot_cycle_samples"], dtype=np.float64)
                qh_mean = float(np.mean(qh_s))
                eta_val = float(np.mean(w_s) / qh_mean) if qh_mean > 0.0 else 0.0
                eta_err = 0.0

            obs_s = run.observables.get("thermo.heat_engine_entropy_production")
            if obs_s is not None and isinstance(obs_s.value, (int, float)):
                s_val = float(obs_s.value)
                s_err = float(obs_s.stderr or 0.0)
            else:
                s_samples = np.asarray(data["entropy_rate_samples"], dtype=np.float64)
                s_val = float(np.mean(s_samples))
                s_err = (
                    float(np.std(s_samples, ddof=1) / np.sqrt(s_samples.size))
                    if s_samples.size > 1
                    else 0.0
                )

            records.append((tau, p_val, p_err, eta_val, eta_err, s_val, s_err))

        records.sort(key=lambda item: item[0])
        taus = np.asarray([r[0] for r in records], dtype=np.float64)
        p_vals = np.asarray([r[1] for r in records], dtype=np.float64)
        p_errs = np.asarray([r[2] for r in records], dtype=np.float64)
        eta_vals = np.asarray([r[3] for r in records], dtype=np.float64)
        eta_errs = np.asarray([r[4] for r in records], dtype=np.float64)
        s_vals = np.asarray([r[5] for r in records], dtype=np.float64)
        s_errs = np.asarray([r[6] for r in records], dtype=np.float64)

        # Continuous exact moment curve for both P(eta) loop and Sdot(tau)
        tau_min_curve = min(0.6, float(np.min(taus)) * 0.72)
        tau_max_curve = max(45.0, float(np.max(taus)) * 1.65)
        tau_grid = np.geomspace(tau_min_curve, tau_max_curve, 90)
        p_exact_curve = np.empty_like(tau_grid)
        eta_exact_curve = np.empty_like(tau_grid)
        s_exact_curve = np.empty_like(tau_grid)
        for idx, tau_pt in enumerate(tau_grid):
            exact_pt = solve_exact_periodic_moments(
                t_hot=t_hot,
                t_cold=t_cold,
                k_max=k_max,
                k_min=k_min,
                gamma=gamma,
                cycle_period=float(tau_pt),
                steps_per_stroke=120,
                protocol=protocol,
            )
            p_exact_curve[idx] = exact_pt["power_exact"]
            eta_exact_curve[idx] = exact_pt["efficiency_exact"]
            s_exact_curve[idx] = exact_pt["entropy_prod_rate_exact"]

        idx_emp = int(np.argmax(p_exact_curve))
        tau_emp = float(tau_grid[idx_emp])
        p_emp = float(p_exact_curve[idx_emp])
        eta_emp = float(eta_exact_curve[idx_emp])

        engine_mask = (p_exact_curve >= 0.0) & (eta_exact_curve >= 0.0)

        w_in = mm_to_inches(resolved.width_mm)
        h_in = w_in * 1.06
        fig, (ax_pe, ax_s) = plt.subplots(
            2,
            1,
            figsize=(w_in, h_in),
            dpi=300,
        )

        # Panel (a): Power-Efficiency Trade-off Curve
        if np.any(engine_mask):
            eta_loop = eta_exact_curve[engine_mask]
            p_loop = p_exact_curve[engine_mask]
            ax_pe.fill_between(
                eta_loop,
                0.0,
                p_loop,
                color=resolved.palette[1],
                alpha=0.10,
                zorder=1,
            )
            ax_pe.plot(
                eta_loop,
                p_loop,
                color=resolved.palette[0],
                lw=1.25,
                label="Exact moments",
                zorder=2,
            )

        ax_pe.axvline(
            eta_ca,
            color=resolved.palette[1],
            lw=0.95,
            ls=":",
            label=rf"CA $\eta_{{\mathrm{{CA}}}}={eta_ca:.2f}$",
            zorder=1,
        )
        ax_pe.axvline(
            eta_c,
            color=resolved.palette[2],
            lw=0.9,
            ls="--",
            label=rf"Carnot $\eta_C={eta_c:.2f}$",
            zorder=1,
        )

        if p_emp > 0.0:
            ax_pe.plot(
                [eta_emp],
                [p_emp],
                marker="D",
                markersize=3.8,
                color=resolved.palette[2],
                markeredgecolor="white",
                markeredgewidth=0.45,
                linestyle="none",
                label=rf"$P_{{\max}}$ ($\eta^*={eta_emp:.2f}$)",
                zorder=4,
            )

        pos_mc = (p_vals >= -0.02 * max(p_emp, 0.05)) & (eta_vals >= 0.0)
        mc_eta = eta_vals[pos_mc] if np.any(pos_mc) else eta_vals
        mc_eta_err = eta_errs[pos_mc] if np.any(pos_mc) else eta_errs
        mc_p = p_vals[pos_mc] if np.any(pos_mc) else p_vals
        mc_p_err = p_errs[pos_mc] if np.any(pos_mc) else p_errs

        ax_pe.errorbar(
            mc_eta,
            mc_p,
            xerr=mc_eta_err,
            yerr=mc_p_err,
            fmt="o",
            color=resolved.palette[0],
            markerfacecolor=resolved.palette[1],
            markeredgecolor=resolved.palette[0],
            markeredgewidth=0.6,
            markersize=3.5,
            capsize=1.5,
            lw=0.8,
            label="Langevin",
            zorder=3,
        )

        p_hi = max(p_emp, float(np.max(mc_p + mc_p_err)), 0.05)
        eta_hi = max(eta_c, float(np.max(mc_eta + mc_eta_err))) * 1.09
        ax_pe.set_xlim(-0.02, eta_hi)
        ax_pe.set_ylim(-0.06 * p_hi, p_hi * 1.28)
        ax_pe.set_xlabel(r"Efficiency $\eta$")
        ax_pe.set_ylabel(r"Power $P$")
        ax_pe.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax_pe.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_pe.legend(loc="upper left", labelspacing=0.20, handlelength=1.35)
        ax_pe.text(0.97, 0.92, "(a)", transform=ax_pe.transAxes, ha="right", va="top", fontweight="bold")

        # Panel (b): Entropy Production Rate vs Cycle Period
        ax_s.axhline(
            0.0,
            color=resolved.palette[3],
            lw=0.75,
            ls="--",
            alpha=0.8,
            label=r"Reversible ($\dot{S}=0$)",
            zorder=1,
        )
        ax_s.axvline(
            tau_emp,
            color=resolved.palette[1],
            lw=0.9,
            ls=":",
            label=rf"$\tau^*(P_{{\max}})={tau_emp:.2f}$",
            zorder=1,
        )

        tau_lo = min(float(np.min(taus)) * 0.68, max(0.7, tau_emp * 0.30))
        tau_hi = max(float(np.max(taus)) * 1.50, tau_emp * 5.5)
        vis_mask = (tau_grid >= tau_lo * 0.95) & (tau_grid <= tau_hi * 1.05)
        ax_s.fill_between(
            tau_grid[vis_mask],
            0.0,
            np.maximum(s_exact_curve[vis_mask], 0.0),
            color=resolved.palette[2],
            alpha=0.09,
            zorder=1,
        )
        ax_s.plot(
            tau_grid[vis_mask],
            s_exact_curve[vis_mask],
            color=resolved.palette[2],
            lw=1.2,
            label=r"Exact $\dot{S}_{\mathrm{tot}}$",
            zorder=2,
        )
        ax_s.errorbar(
            taus,
            s_vals,
            yerr=s_errs,
            fmt="s",
            color=resolved.palette[2],
            markerfacecolor="white",
            markeredgecolor=resolved.palette[2],
            markeredgewidth=0.85,
            markersize=3.5,
            capsize=1.5,
            lw=0.85,
            label="Langevin",
            zorder=3,
        )

        ax_s.set_xscale("log")
        ax_s.set_xlim(tau_lo, tau_hi)
        s_hi = max(
            float(np.max(s_exact_curve[vis_mask])) if np.any(vis_mask) else 0.1,
            float(np.max(s_vals + s_errs)),
            0.05,
        )
        ax_s.set_ylim(-0.08 * s_hi, s_hi * 1.22)
        ax_s.set_xlabel(r"Cycle period $\tau$")
        ax_s.set_ylabel(r"Entropy prod. $\dot{S}_{\mathrm{tot}}$")
        ax_s.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_s.legend(loc="upper right", labelspacing=0.20, handlelength=1.35)
        ax_s.text(0.03, 0.14, "(b)", transform=ax_s.transAxes, ha="left", va="bottom", fontweight="bold")

        return _save_and_qc(
            fig,
            out_dir,
            stem=str(opts.get("stem", self.name)),
            runs=runs,
            export_macros=bool(opts.get("export_tex_macros", True)),
        )


RECIPES: dict[str, FigureRecipe] = {
    Tunneling1DRecipe.name: Tunneling1DRecipe(),
    TDSE2DProbabilityRecipe.name: TDSE2DProbabilityRecipe(),
    LindbladQubitRecipe.name: LindbladQubitRecipe(),
    SpinChainQPTRecipe.name: SpinChainQPTRecipe(),
    GPE1DSolitonRecipe.name: GPE1DSolitonRecipe(),
    Ising2DOrderParamRecipe.name: Ising2DOrderParamRecipe(),
    Ising2DBinderCrossingRecipe.name: Ising2DBinderCrossingRecipe(),
    Ising3DCriticalRecipe.name: Ising3DCriticalRecipe(),
    Potts2DTransitionRecipe.name: Potts2DTransitionRecipe(),
    XY2DHelicityRecipe.name: XY2DHelicityRecipe(),
    JarzynskiWorkRecipe.name: JarzynskiWorkRecipe(),
    CrooksBARRecipe.name: CrooksBARRecipe(),
    BAOABEquipartitionRecipe.name: BAOABEquipartitionRecipe(),
    KramersEscapeRecipe.name: KramersEscapeRecipe(),
    FlashingRatchetTransportRecipe.name: FlashingRatchetTransportRecipe(),
    BrownianHeatEngineTradeoffRecipe.name: BrownianHeatEngineTradeoffRecipe(),
}


def get_recipe(name: str) -> FigureRecipe:
    """Resolve a built-in FigureRecipe by name."""
    if name not in RECIPES:
        raise KeyError(f"Unknown figure recipe {name!r}; available: {sorted(RECIPES)}")
    return RECIPES[name]


def resolve_style(style: JournalStyle | str) -> JournalStyle:
    """Resolve a JournalStyle instance or style key."""
    if isinstance(style, JournalStyle):
        return style
    if style not in JOURNAL_STYLES:
        raise KeyError(f"Unknown journal style {style!r}; available: {sorted(JOURNAL_STYLES)}")
    return JOURNAL_STYLES[style]
