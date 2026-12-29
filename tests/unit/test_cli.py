"""Unit tests for the phasebench CLI."""

from __future__ import annotations

import json
from pathlib import Path

from phasebench.cli import main

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_cli_list_json(capsys) -> None:
    rc = main(["list", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert "quantum.tdse_1d_split_step" in payload["solvers"]
    assert "statphys.ising_2d_mc" in payload["solvers"]
    assert "thermo.langevin_jarzynski_1d" in payload["solvers"]
    assert set(payload["reproductions"]) >= {
        "quantum_tunneling_1d",
        "ising_2d_phase_transition",
        "jarzynski_1d_work",
    }


def test_cli_validate_all_reproductions(capsys) -> None:
    for name in ("quantum_tunneling_1d", "ising_2d_phase_transition", "jarzynski_1d_work"):
        spec = REPO_ROOT / "reproductions" / name / "experiment.yaml"
        rc = main(["validate", str(spec)])
        assert rc == 0
        assert "VALID:" in capsys.readouterr().out


def test_cli_run_all_three_domains_web_preview(tmp_path: Path, capsys) -> None:
    for name in ("quantum_tunneling_1d", "ising_2d_phase_transition", "jarzynski_1d_work"):
        spec = REPO_ROOT / "reproductions" / name / "experiment.yaml"
        rc = main(
            [
                "run",
                str(spec),
                "--profile",
                "web_preview",
                "--runs-dir",
                str(tmp_path / "runs"),
            ]
        )
        out = capsys.readouterr().out
        assert rc == 0, f"{name} failed: {out}"
        assert "[PASS]" in out
