"""1:1 publication-grade FigureRecipe implementations for all PhaseBench domains."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phasebench.core.contracts import FigureArtifact, FigureRecipe, JournalStyle, RunArtifact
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
        data = np.load(run.data_h5_path)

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
            data = np.load(run.data_h5_path)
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
        data = np.load(run.data_h5_path)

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


RECIPES: dict[str, FigureRecipe] = {
    Tunneling1DRecipe.name: Tunneling1DRecipe(),
    Ising2DOrderParamRecipe.name: Ising2DOrderParamRecipe(),
    JarzynskiWorkRecipe.name: JarzynskiWorkRecipe(),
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
