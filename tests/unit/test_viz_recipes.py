"""Unit tests for 1:1 FigureRecipes and phasebench plot CLI."""

from __future__ import annotations

from pathlib import Path

from phasebench.cli import main
from phasebench.core.runner import DefaultExperimentRunner
from phasebench.viz.recipes import get_recipe, resolve_style

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_all_three_domain_recipes_render_and_pass_qc(tmp_path: Path) -> None:
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    cases = [
        ("quantum_tunneling_1d", "tunneling_1d_multipanel", "aps_prl_single"),
        ("ising_2d_phase_transition", "ising_2d_order_parameter", "nature_single"),
        ("jarzynski_1d_work", "jarzynski_work_distribution", "nature_single"),
    ]
    for repro_name, recipe_name, style_name in cases:
        spec = REPO_ROOT / "reproductions" / repro_name / "experiment.yaml"
        run = runner.run_single(spec, profile="web_preview")
        assert run.audit.passed

        recipe = get_recipe(recipe_name)
        fig_art = recipe.render(
            [run],
            style=resolve_style(style_name),
            out_dir=tmp_path / "figs" / repro_name,
        )
        assert fig_art.pdf_path.exists()
        assert fig_art.svg_path.exists()
        assert fig_art.preview_png.exists()
        assert fig_art.tex_macros_path is not None and fig_art.tex_macros_path.exists()
        assert fig_art.qc_passed, f"{recipe_name} QC issues: {fig_art.qc_issues}"


def test_cli_plot_subcommand(tmp_path: Path, capsys) -> None:
    runs_dir = tmp_path / "runs"
    runner = DefaultExperimentRunner(runs_dir=runs_dir)
    spec = REPO_ROOT / "reproductions" / "jarzynski_1d_work" / "experiment.yaml"
    run = runner.run_single(spec, profile="web_preview")

    out_dir = tmp_path / "cli_figs"
    rc = main(["plot", str(runs_dir / run.run_id), "--out-dir", str(out_dir)])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "[QC PASS]" in out
    assert (out_dir / "jarzynski_work_distribution.pdf").exists()
