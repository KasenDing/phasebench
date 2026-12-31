"""Unit tests for optional arxiv_doi provenance metadata across schema, runner, CLI, and MCP."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest
import yaml

from phasebench.agent.mcp_server import dispatch_tool
from phasebench.cli import main as cli_main
from phasebench.core.runner import DefaultExperimentRunner, compute_spec_hash

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = json.loads((REPO_ROOT / "schemas" / "experiment.schema.json").read_text(encoding="utf-8"))


def _base_spec(arxiv_doi: str | None = None) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "schema_version": "1.0",
        "experiment_id": "floquet_lindblad_provenance_test",
        "domain": "quantum",
        "solver": "quantum.floquet_lindblad_1d",
        "seed": 42,
        "physics": {
            "n_sites": 2,
            "J": 1.0,
            "drive_amp": 2.4048,
            "drive_freq": 10.0,
            "gamma_in": 0.2,
            "gamma_out": 0.2,
            "gamma_deph": 0.05,
        },
        "compute_profiles": {
            "web_preview": {"n_steps_period": 16, "n_periods_relax": 4},
            "paper_grade": {"n_steps_period": 24, "n_periods_relax": 6},
        },
        "audit_thresholds": {
            "trace_error": 1e-10,
            "hermiticity_error": 1e-10,
            "positivity_violation": 1e-10,
            "fixed_point_residual": 1e-9,
        },
        "observables": [
            {"name": "quantum.floquet_ness_current"},
            {"name": "quantum.floquet_liouvillian_gap"},
        ],
    }
    if arxiv_doi is not None:
        spec["arxiv_doi"] = arxiv_doi
    return spec


@pytest.mark.parametrize(
    "valid_id",
    [
        "arXiv:2301.00001",
        "arXiv:2301.00001v2",
        "arXiv:1401.1234",
        "arXiv:cond-mat/0501234",
        "arXiv:cond-mat.mes-hall/0501234v1",
        "arXiv:quant-ph/0102034",
        "10.1103/PhysRevB.34.3625",
        "10.1103/PhysRevLett.114.158101",
        "10.1038/s41567-020-0991-9",
    ],
)
def test_schema_accepts_valid_arxiv_and_doi_identifiers(valid_id: str) -> None:
    jsonschema.validate(instance=_base_spec(arxiv_doi=valid_id), schema=SCHEMA)


@pytest.mark.parametrize(
    "invalid_id",
    [
        "",
        "not-a-doi",
        "https://arxiv.org/abs/2301.00001",
        "https://doi.org/10.1103/PhysRevB.34.3625",
        "arXiv:123",
        "10.12/short",
        "10.1103/has spaces",
    ],
)
def test_schema_rejects_invalid_arxiv_doi_identifiers(invalid_id: str) -> None:
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=_base_spec(arxiv_doi=invalid_id), schema=SCHEMA)


def test_arxiv_doi_does_not_invalidate_content_hash_or_sweep_cache(tmp_path: Path) -> None:
    spec_without = _base_spec()
    spec_with = _base_spec(arxiv_doi="10.1103/PhysRevB.34.3625")
    spec_other = _base_spec(arxiv_doi="arXiv:2301.00001v2")

    h0 = compute_spec_hash(spec_without, "web_preview")
    h1 = compute_spec_hash(spec_with, "web_preview")
    h2 = compute_spec_hash(spec_other, "web_preview")
    assert h0 == h1 == h2

    spec_without["sweep"] = {"physics.drive_amp": [0.0, 2.4048]}
    spec_with["sweep"] = {"physics.drive_amp": [0.0, 2.4048]}

    p1 = tmp_path / "exp_no_doi.yaml"
    p2 = tmp_path / "exp_with_doi.yaml"
    p1.write_text(yaml.safe_dump(spec_without), encoding="utf-8")
    p2.write_text(yaml.safe_dump(spec_with), encoding="utf-8")

    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    first = runner.run_sweep(p1, profile="web_preview", max_workers=2, resume=True)
    assert runner.last_sweep_stats == {"total": 2, "cached": 0, "executed": 2}

    second = runner.run_sweep(p2, profile="web_preview", max_workers=2, resume=True)
    assert runner.last_sweep_stats == {"total": 2, "cached": 2, "executed": 0}
    assert [a.run_id for a in first] == [a.run_id for a in second]


def test_runner_persists_arxiv_doi_in_metadata_and_ledger_and_mcp_filters(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    runner = DefaultExperimentRunner(runs_dir=runs_dir)

    spec_a = _base_spec(arxiv_doi="10.1103/PhysRevB.34.3625")
    spec_b = _base_spec(arxiv_doi="arXiv:2405.12345v1")
    spec_b["physics"]["drive_amp"] = 0.0

    path_a = tmp_path / "exp_a.yaml"
    path_b = tmp_path / "exp_b.yaml"
    path_a.write_text(yaml.safe_dump(spec_a), encoding="utf-8")
    path_b.write_text(yaml.safe_dump(spec_b), encoding="utf-8")

    art_a = runner.run_single(path_a, profile="web_preview")
    art_b = runner.run_single(path_b, profile="web_preview")

    meta_a = json.loads((runs_dir / art_a.run_id / "metadata.json").read_text(encoding="utf-8"))
    assert meta_a["arxiv_doi"] == "10.1103/PhysRevB.34.3625"

    ledger_rows = [
        json.loads(line)
        for line in runner.ledger_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(ledger_rows) == 2
    assert {row["arxiv_doi"] for row in ledger_rows} == {
        "10.1103/PhysRevB.34.3625",
        "arXiv:2405.12345v1",
    }

    val_payload = dispatch_tool("phasebench_validate", {"spec_path": str(path_a)}, runner)
    assert val_payload["valid"] is True
    assert val_payload["arxiv_doi"] == "10.1103/PhysRevB.34.3625"

    filtered = dispatch_tool(
        "phasebench_inspect_ledger",
        {"arxiv_doi": "arXiv:2405.12345v1"},
        runner,
    )
    assert filtered["total_entries"] == 2
    assert filtered["matched_count"] == 1
    assert filtered["runs"][0]["run_id"] == art_b.run_id
    assert filtered["runs"][0]["arxiv_doi"] == "arXiv:2405.12345v1"


def test_cli_validate_displays_arxiv_doi_when_present(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec_path = tmp_path / "exp_doi.yaml"
    spec_path.write_text(
        yaml.safe_dump(_base_spec(arxiv_doi="arXiv:2301.00001")),
        encoding="utf-8",
    )
    rc = cli_main(["validate", str(spec_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "VALID:" in out
    assert "arxiv_doi=arXiv:2301.00001" in out
