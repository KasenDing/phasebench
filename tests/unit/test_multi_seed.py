"""Unit tests for Schema v1.1 multi-seed ensemble aggregation and bootstrap CI."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import numpy as np
import pytest
import yaml

from phasebench.core.runner import DefaultExperimentRunner, compute_spec_hash
from phasebench.viz.recipes import get_recipe, resolve_style

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "schemas" / "experiment.schema.json"


def _make_v11_spec(seeds: list[int] | None = None, schema_version: str = "1.1") -> dict:
    spec: dict = {
        "schema_version": schema_version,
        "experiment_id": "ising_ensemble_test",
        "domain": "statphys",
        "solver": "statphys.ising_2d_mc",
        "seed": 42,
        "physics": {"J": 1.0, "T": 2.4, "h": 0.0},
        "compute_profiles": {
            "web_preview": {"L": 8, "n_therm": 20, "n_meas": 40},
            "paper_grade": {"L": 8, "n_therm": 20, "n_meas": 40},
        },
        "audit_thresholds": {"acceptance_rate_min": 0.01},
        "observables": [{"name": "statphys.magnetization"}],
    }
    if seeds is not None:
        spec["seeds"] = seeds
    return spec


def test_schema_v11_accepts_seeds_and_rejects_duplicates() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    # Backward-compatible v1.0 without seeds still validates.
    jsonschema.validate(instance=_make_v11_spec(seeds=None, schema_version="1.0"), schema=schema)
    # v1.1 with distinct non-negative seeds validates.
    jsonschema.validate(instance=_make_v11_spec(seeds=[7, 13, 29]), schema=schema)

    # Empty seeds list or duplicate seeds must fail schema validation.
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=_make_v11_spec(seeds=[]), schema=schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=_make_v11_spec(seeds=[7, 7]), schema=schema)


def test_compute_spec_hash_preserves_v10_and_isolates_seeds() -> None:
    spec_v10 = _make_v11_spec(seeds=None, schema_version="1.0")
    spec_v11_no_seeds = _make_v11_spec(seeds=None, schema_version="1.1")
    assert compute_spec_hash(spec_v10, "web_preview") == compute_spec_hash(
        spec_v11_no_seeds, "web_preview"
    )

    spec_seeds_a = _make_v11_spec(seeds=[1, 2, 3])
    spec_seeds_b = _make_v11_spec(seeds=[1, 2, 4])
    assert compute_spec_hash(spec_seeds_a, "web_preview") != compute_spec_hash(
        spec_v10, "web_preview"
    )
    assert compute_spec_hash(spec_seeds_a, "web_preview") != compute_spec_hash(
        spec_seeds_b, "web_preview"
    )


def test_runner_multi_seed_aggregation_and_recipe_compatibility(tmp_path: Path) -> None:
    spec = _make_v11_spec(seeds=[11, 22, 33, 44])
    spec_path = tmp_path / "experiment.yaml"
    spec_path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")

    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    art1 = runner.run_single(spec_path, profile="web_preview")
    art2 = runner.run_single(spec_path, profile="web_preview")

    assert art1.audit.passed is True
    obs1 = art1.observables["statphys.magnetization"]
    obs2 = art2.observables["statphys.magnetization"]
    assert obs1.stderr is not None and obs1.stderr >= 0.0
    assert np.isclose(obs1.value, obs2.value, rtol=0.0, atol=1e-12)
    assert np.isclose(obs1.stderr, obs2.stderr, rtol=0.0, atol=1e-12)

    meta_path = (tmp_path / "runs" / art1.run_id) / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ensemble = meta["ensemble"]
    assert ensemble["n_seeds"] == 4
    assert ensemble["seeds"] == [11, 22, 33, 44]
    assert all(ensemble["per_seed_audit_passed"].values())

    mag_stats = ensemble["observables"]["statphys.magnetization"]
    per_seed_vals = list(mag_stats["per_seed"].values())
    assert len(per_seed_vals) == 4
    assert np.isclose(mag_stats["mean"], float(np.mean(per_seed_vals)), atol=1e-12)
    assert mag_stats["ci95_low"] <= mag_stats["mean"] <= mag_stats["ci95_high"]

    # Deterministic bootstrap CI matches across repeated runs.
    meta2 = json.loads(((tmp_path / "runs" / art2.run_id) / "metadata.json").read_text(encoding="utf-8"))
    assert meta2["ensemble"]["observables"]["statphys.magnetization"]["ci95_low"] == mag_stats["ci95_low"]
    assert meta2["ensemble"]["observables"]["statphys.magnetization"]["ci95_high"] == mag_stats["ci95_high"]

    # Representative data.npz remains compatible with existing FigureRecipes.
    recipe = get_recipe("ising_2d_order_parameter")
    fig_art = recipe.render([art1], style=resolve_style("nature_single"), out_dir=tmp_path / "figs")
    assert fig_art.pdf_path.is_file()
    assert fig_art.svg_path.is_file()
