"""Unit tests for the 1:1 publication FigureRecipe maxwell_demon_1d_info_engine."""

from __future__ import annotations

from pathlib import Path

from phasebench.core.runner import DefaultExperimentRunner
from phasebench.viz import get_recipe, resolve_style

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_maxwell_demon_1d_info_engine_recipe_single_and_sweep(tmp_path: Path) -> None:
    """MaxwellDemon1DInfoEngineRecipe renders single-run and error-rate sweep across 3 presets."""
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = REPO_ROOT / "reproductions" / "thermo_maxwell_demon_1d" / "experiment.yaml"
    single_run = runner.run_single(spec, profile="web_preview")
    assert single_run.audit.passed

    recipe = get_recipe("maxwell_demon_1d_info_engine")
    for style_name in ("nature_double", "aps_prl_single", "ieee_double"):
        fig_art = recipe.render(
            [single_run],
            style=resolve_style(style_name),
            out_dir=tmp_path / "figs_single" / style_name,
        )
        assert fig_art.pdf_path.exists()
        assert fig_art.svg_path.exists()
        assert fig_art.preview_png.exists()
        assert fig_art.tex_macros_path is not None and fig_art.tex_macros_path.exists()
        tex_content = fig_art.tex_macros_path.read_text(encoding="utf-8")
        assert r"\DemonExtractedWork" in tex_content
        assert r"\DemonMutualInfo" in tex_content
        assert r"\DemonInfoEff" in tex_content
        assert fig_art.qc_passed, (
            f"maxwell_demon_1d_info_engine ({style_name}) QC issues: {fig_art.qc_issues}"
        )

    sweep_runs = runner.run_sweep(spec, profile="web_preview", max_workers=2)
    fig_sweep = recipe.render(
        sweep_runs,
        style=resolve_style("nature_double"),
        out_dir=tmp_path / "figs_sweep",
    )
    assert fig_sweep.pdf_path.exists()
    assert fig_sweep.qc_passed, f"maxwell_demon_1d_info_engine sweep QC issues: {fig_sweep.qc_issues}"
