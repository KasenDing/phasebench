"""Repository structural and schema contract checks."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest

from phasebench import PluginRegistry

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_required_community_files_exist() -> None:
    required = [
        "README.md",
        "AGENTS.md",
        "CONTRIBUTING.md",
        "CODE_OF_CONDUCT.md",
        "LICENSE",
        "CITATION.cff",
        "llms.txt",
        "docs/assets/architecture.svg",
        "schemas/experiment.schema.json",
    ]
    missing = [rel for rel in required if not (REPO_ROOT / rel).is_file()]
    assert not missing, f"Missing required repository files: {missing}"


def test_experiment_schema_validates_canonical_payload() -> None:
    schema_path = REPO_ROOT / "schemas/experiment.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)

    sample = {
        "schema_version": "1.0",
        "experiment_id": "double_slit_probe",
        "domain": "quantum",
        "solver": "quantum.tdse_2d_split_step",
        "seed": 42,
        "physics": {"domain_box": {"x": [-10.0, 10.0], "y": [-10.0, 10.0]}},
        "compute_profiles": {
            "web_preview": {"nx": 256, "ny": 256, "dt": 0.01, "steps": 400},
            "paper_grade": {"nx": 1024, "ny": 1024, "dt": 0.0025, "steps": 1600},
        },
        "audit_thresholds": {"max_norm_error": 1e-6, "max_energy_drift": 1e-5},
        "observables": [{"name": "quantum.transmission_coeff", "params": {"x_split": 0.5}}],
        "figures": [
            {
                "recipe": "quantum.wavepacket_phase_panels",
                "style": "aps_prl_double",
                "export_tex_macros": True,
            }
        ],
    }
    jsonschema.validate(instance=sample, schema=schema)


def test_plugin_registry_enforces_uniqueness() -> None:
    registry = PluginRegistry()
    dummy = object()
    registry.solvers.register("quantum.dummy", dummy)  # type: ignore[arg-type]
    assert registry.solvers.get("quantum.dummy") is dummy
    assert registry.solvers.names() == ("quantum.dummy",)

    with pytest.raises(ValueError, match="already registered"):
        registry.solvers.register("quantum.dummy", dummy)  # type: ignore[arg-type]

    with pytest.raises(KeyError, match="Unknown solver"):
        registry.solvers.get("quantum.missing")
