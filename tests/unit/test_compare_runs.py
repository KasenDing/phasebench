"""Unit tests for multi-run comparison engine and `phasebench compare` CLI."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from phasebench.cli import main as cli_main
from phasebench.core.compare import compare_runs
from phasebench.core.runner import DefaultExperimentRunner


def _write_ising_spec(path: Path, temperature: float, seeds: list[int]) -> Path:
    spec = {
        "schema_version": "1.1",
        "experiment_id": f"ising_t_{str(temperature).replace('.', '_')}",
        "domain": "statphys",
        "solver": "statphys.ising_2d_mc",
        "seed": 101,
        "seeds": seeds,
        "physics": {"J": 1.0, "temperature": temperature, "h": 0.0},
        "compute_profiles": {
            "web_preview": {"L": 8, "n_therm": 25, "n_meas": 40},
            "paper_grade": {"L": 8, "n_therm": 25, "n_meas": 40},
        },
        "audit_thresholds": {"acceptance_rate_min": 0.01},
        "observables": [{"name": "statphys.magnetization"}],
    }
    path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    return path


def test_compare_runs_diff_and_plate(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    runner = DefaultExperimentRunner(runs_dir=runs_dir)

    spec_a = _write_ising_spec(tmp_path / "spec_a.yaml", temperature=1.8, seeds=[1, 2, 3])
    spec_b = _write_ising_spec(tmp_path / "spec_b.yaml", temperature=3.5, seeds=[4, 5, 6])

    art_a = runner.run_single(spec_a, profile="web_preview")
    art_b = runner.run_single(spec_b, profile="web_preview")

    plot_dir = tmp_path / "compare_plate"
    report = compare_runs(
        art_a.run_id,
        art_b.run_id,
        runs_dir=runs_dir,
        plot_out_dir=plot_dir,
        style="nature_double",
    )

    assert report["same_solver"] is True
    assert report["both_audit_passed"] is True
    assert report["run_a"]["n_seeds"] == 3
    assert report["run_b"]["n_seeds"] == 3

    changed_keys = {row["key"] for row in report["physics_diff"] if row["changed"]}
    assert changed_keys == {"temperature"}

    obs_diff = report["observable_diffs"][0]
    assert obs_diff["name"] == "statphys.magnetization"
    assert obs_diff["delta"] < 0.0  # Higher temperature lowers magnetization
    assert obs_diff["rel_change_pct"] is not None
    assert obs_diff["z_score"] is not None

    assert "Observable Diff" in report["markdown_table"]
    assert "statphys.magnetization" in report["markdown_table"]

    fig = report["figure"]
    assert Path(fig["pdf_path"]).is_file()
    assert Path(fig["svg_path"]).is_file()
    assert Path(fig["preview_png"]).is_file()
    assert fig["qc_passed"] is True


def test_cli_compare_json_and_missing_run(tmp_path: Path, capsys) -> None:
    runs_dir = tmp_path / "runs"
    runner = DefaultExperimentRunner(runs_dir=runs_dir)

    spec_a = _write_ising_spec(tmp_path / "a.yaml", temperature=2.0, seeds=[10, 20])
    spec_b = _write_ising_spec(tmp_path / "b.yaml", temperature=2.8, seeds=[30, 40])
    art_a = runner.run_single(spec_a, profile="web_preview")
    art_b = runner.run_single(spec_b, profile="web_preview")

    plot_dir = tmp_path / "cli_plate"
    rc = cli_main(
        [
            "compare",
            art_a.run_id,
            art_b.run_id,
            "--runs-dir",
            str(runs_dir),
            "--plot-dir",
            str(plot_dir),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["both_audit_passed"] is True
    assert Path(payload["figure"]["pdf_path"]).is_file()

    rc_missing = cli_main(["compare", "nonexistent_a", "nonexistent_b", "--runs-dir", str(runs_dir)])
    assert rc_missing == 2
