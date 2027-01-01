"""Unit tests for the 1:1 KPZ1DFamilyVicsekRecipe publication figure."""

from __future__ import annotations

from pathlib import Path

import yaml

from phasebench.core.runner import DefaultExperimentRunner
from phasebench.viz import get_recipe, resolve_style

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_kpz_1d_family_vicsek_recipe_single_and_sweep(tmp_path: Path) -> None:
    """KPZ1DFamilyVicsekRecipe renders single-run and multi-L sweep cleanly across styles."""
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = REPO_ROOT / "reproductions" / "statphys_kpz_1d_growth" / "experiment.yaml"
    single_run = runner.run_single(spec, profile="web_preview")
    assert single_run.audit.passed

    recipe = get_recipe("kpz_1d_family_vicsek")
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
        assert r"\KPZGrowthExponent" in tex_content
        assert r"\KPZSaturationWidth" in tex_content
        assert r"\KPZHeightSkewness" in tex_content
        assert fig_art.qc_passed, (
            f"kpz_1d_family_vicsek single ({style_name}) QC issues: {fig_art.qc_issues}"
        )

    # Multi-L Family-Vicsek collapse sweep
    base_spec = yaml.safe_load(spec.read_text(encoding="utf-8"))
    base_spec["sweep"] = {"compute_profiles.web_preview.L": [32, 64, 128]}
    base_spec["compute_profiles"]["web_preview"]["n_realizations"] = 32
    base_spec["compute_profiles"]["web_preview"]["n_sweeps"] = 240
    sweep_spec = tmp_path / "kpz_sweep.yaml"
    sweep_spec.write_text(yaml.safe_dump(base_spec, sort_keys=False), encoding="utf-8")

    sweep_runs = runner.run_sweep(sweep_spec, max_workers=2, profile="web_preview")
    assert len(sweep_runs) == 3
    assert all(r.audit.passed for r in sweep_runs)

    for style_name in ("nature_double", "aps_prl_single"):
        fig_art = recipe.render(
            sweep_runs,
            style=resolve_style(style_name),
            out_dir=tmp_path / "figs_sweep" / style_name,
        )
        assert fig_art.pdf_path.exists()
        assert fig_art.qc_passed, (
            f"kpz_1d_family_vicsek sweep ({style_name}) QC issues: {fig_art.qc_issues}"
        )
