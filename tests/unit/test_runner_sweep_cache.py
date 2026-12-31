"""Unit tests for content-addressed run_sweep caching and resume in DefaultExperimentRunner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from phasebench.agent.mcp_server import handle_jsonrpc_message
from phasebench.cli import main as cli_main
from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult
from phasebench.core.runner import DefaultExperimentRunner, compute_spec_hash

REPO_ROOT = Path(__file__).resolve().parents[2]


class _CountingSolver:
    """Fast deterministic spy solver that tracks invocations and supports injected faults."""

    name = "quantum.spy_cache_solver"
    domain = "quantum"

    def __init__(
        self,
        *,
        fail_audit_values: set[float] | None = None,
        raise_on_values: set[float] | None = None,
    ) -> None:
        self.calls: list[tuple[float, int, int]] = []
        self.fail_audit_values = set(fail_audit_values or ())
        self.raise_on_values = set(raise_on_values or ())

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        if "alpha" not in physics_cfg:
            raise ValueError("physics.alpha is required")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Any = None,
    ) -> SimulationResult:
        alpha = float(physics_cfg["alpha"])
        steps = int(grid_cfg["steps"])
        self.calls.append((alpha, steps, int(seed)))
        if alpha in self.raise_on_values:
            raise RuntimeError(f"Injected crash at alpha={alpha}")
        score = alpha * 2.0 + 0.01 * steps + 0.001 * seed
        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data={"alpha": np.array(alpha), "score": np.array(score)},
            metadata={"alpha": alpha, "steps": steps, "seed": seed},
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        alpha = float(result.data["alpha"])
        passed = alpha not in self.fail_audit_values
        warnings = () if passed else (f"Forced audit failure at alpha={alpha}",)
        return AuditReport(
            passed=passed,
            residuals={"drift": 0.0 if passed else 1.0},
            thresholds=thresholds,
            warnings=warnings,
        )


class _ScoreObservable:
    name = "quantum.spy_score"
    domain = "quantum"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        return ObservableValue(
            name=self.name,
            value=float(result.data["score"]),
            units="arb",
        )


def _write_sweep_spec(
    path: Path,
    alphas: list[float] | None,
    *,
    seed: int = 42,
    steps_preview: int = 10,
    steps_paper: int = 50,
) -> Path:
    spec: dict[str, Any] = {
        "schema_version": "1.0",
        "experiment_id": "spy_sweep_test",
        "domain": "quantum",
        "solver": _CountingSolver.name,
        "seed": seed,
        "physics": {"alpha": 1.0},
        "compute_profiles": {
            "web_preview": {"steps": steps_preview},
            "paper_grade": {"steps": steps_paper},
        },
        "audit_thresholds": {"max_drift": 1e-3},
        "observables": [{"name": _ScoreObservable.name}],
    }
    if alphas is not None:
        spec["sweep"] = {"physics.alpha": alphas}
    path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    return path


def _make_runner(
    tmp_path: Path,
    solver: _CountingSolver,
) -> DefaultExperimentRunner:
    return DefaultExperimentRunner(
        solvers={solver.name: solver},
        observables={_ScoreObservable.name: _ScoreObservable()},
        runs_dir=tmp_path / "runs",
    )


def test_run_sweep_full_cache_hit_and_ledger_content_hash(tmp_path: Path) -> None:
    solver = _CountingSolver()
    runner = _make_runner(tmp_path, solver)
    spec_path = _write_sweep_spec(tmp_path / "sweep.yaml", [1.0, 2.0, 3.0])

    first = runner.run_sweep(spec_path, max_workers=2, profile="web_preview")
    assert len(first) == 3
    assert len(solver.calls) == 3
    assert runner.last_sweep_stats == {"total": 3, "cached": 0, "executed": 3}

    entries = [
        json.loads(line)
        for line in runner.ledger_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(entries) == 3
    assert all(isinstance(e.get("content_hash"), str) and len(e["content_hash"]) == 64 for e in entries)

    second = runner.run_sweep(spec_path, max_workers=2, profile="web_preview", resume=True)
    assert len(solver.calls) == 3  # zero re-executions
    assert runner.last_sweep_stats == {"total": 3, "cached": 3, "executed": 0}
    assert [a.run_id for a in second] == [a.run_id for a in first]
    assert [a.observables["quantum.spy_score"].value for a in second] == [
        a.observables["quantum.spy_score"].value for a in first
    ]


def test_run_sweep_partial_resume_across_expanded_grid(tmp_path: Path) -> None:
    solver = _CountingSolver()
    runner = _make_runner(tmp_path, solver)
    spec_3 = _write_sweep_spec(tmp_path / "sweep3.yaml", [1.0, 2.0, 3.0])
    first = runner.run_sweep(spec_3, max_workers=2, profile="web_preview")
    first_by_alpha = {
        round(float(np.load(a.data_h5_path)["alpha"]), 4): a.run_id for a in first
    }

    # Expand and shift indices (_s0.._s4): previously computed alphas must still hit cache.
    spec_5 = _write_sweep_spec(tmp_path / "sweep5.yaml", [0.5, 1.0, 2.0, 2.5, 3.0])
    expanded = runner.run_sweep(spec_5, max_workers=2, profile="web_preview", resume=True)
    assert len(expanded) == 5
    assert len(solver.calls) == 5  # only 2 new executions (0.5 and 2.5)
    assert runner.last_sweep_stats == {"total": 5, "cached": 3, "executed": 2}
    assert expanded[1].run_id == first_by_alpha[1.0]
    assert expanded[2].run_id == first_by_alpha[2.0]
    assert expanded[4].run_id == first_by_alpha[3.0]


def test_run_sweep_cache_invalidation_profile_seed_missing_npz_and_no_resume(
    tmp_path: Path,
) -> None:
    solver = _CountingSolver()
    runner = _make_runner(tmp_path, solver)
    spec_path = _write_sweep_spec(tmp_path / "sweep.yaml", [1.0, 2.0], seed=42)

    first = runner.run_sweep(spec_path, max_workers=2, profile="web_preview")
    assert len(solver.calls) == 2

    # Different compute profile -> cache miss.
    paper = runner.run_sweep(spec_path, max_workers=2, profile="paper_grade", resume=True)
    assert len(solver.calls) == 4
    assert runner.last_sweep_stats == {"total": 2, "cached": 0, "executed": 2}
    assert paper[0].run_id != first[0].run_id

    # Different seed -> cache miss.
    spec_seed = _write_sweep_spec(tmp_path / "sweep_seed.yaml", [1.0, 2.0], seed=99)
    runner.run_sweep(spec_seed, max_workers=2, profile="web_preview", resume=True)
    assert len(solver.calls) == 6
    assert runner.last_sweep_stats == {"total": 2, "cached": 0, "executed": 2}

    # Deleting one cached data.npz invalidates only that point.
    first[0].data_h5_path.unlink()
    repaired = runner.run_sweep(spec_path, max_workers=2, profile="web_preview", resume=True)
    assert len(solver.calls) == 7
    assert runner.last_sweep_stats == {"total": 2, "cached": 1, "executed": 1}
    assert repaired[0].run_id != first[0].run_id
    assert repaired[1].run_id == first[1].run_id

    # resume=False forces full re-execution.
    forced = runner.run_sweep(spec_path, max_workers=2, profile="web_preview", resume=False)
    assert len(solver.calls) == 9
    assert runner.last_sweep_stats == {"total": 2, "cached": 0, "executed": 2}
    assert forced[1].run_id != first[1].run_id


def test_run_sweep_retries_failed_audit_and_recovers_from_interrupted_sweep(
    tmp_path: Path,
) -> None:
    # Part 1: Failed audit is retried by default on resume.
    solver = _CountingSolver(fail_audit_values={2.0})
    runner = _make_runner(tmp_path, solver)
    spec_path = _write_sweep_spec(tmp_path / "sweep.yaml", [1.0, 2.0])

    first = runner.run_sweep(spec_path, max_workers=1, profile="web_preview")
    assert first[0].audit.passed is True
    assert first[1].audit.passed is False
    assert len(solver.calls) == 2

    # Fix the audit failure and resume: alpha=1.0 hits cache, alpha=2.0 re-executes.
    solver.fail_audit_values.clear()
    resumed = runner.run_sweep(spec_path, max_workers=1, profile="web_preview", resume=True)
    assert len(solver.calls) == 3
    assert runner.last_sweep_stats == {"total": 2, "cached": 1, "executed": 1}
    assert resumed[0].run_id == first[0].run_id
    assert resumed[1].audit.passed is True

    # Part 2: Mid-sweep crash leaves completed points persisted; retry resumes cleanly.
    crash_solver = _CountingSolver(raise_on_values={3.0})
    crash_runner = DefaultExperimentRunner(
        solvers={crash_solver.name: crash_solver},
        observables={_ScoreObservable.name: _ScoreObservable()},
        runs_dir=tmp_path / "runs_crash",
    )
    crash_spec = _write_sweep_spec(tmp_path / "crash.yaml", [1.0, 2.0, 3.0])
    with pytest.raises(RuntimeError, match="Injected crash"):
        crash_runner.run_sweep(crash_spec, max_workers=1, profile="web_preview")
    assert len(crash_solver.calls) == 3  # 1.0 & 2.0 persisted; 3.0 crashed

    crash_solver.raise_on_values.clear()
    recovered = crash_runner.run_sweep(crash_spec, max_workers=1, profile="web_preview", resume=True)
    assert len(recovered) == 3
    assert len(crash_solver.calls) == 4  # only 3.0 ran on resume
    assert crash_runner.last_sweep_stats == {"total": 3, "cached": 2, "executed": 1}


def test_run_sweep_legacy_ledger_without_content_hash_and_duplicate_dedup(
    tmp_path: Path,
) -> None:
    solver = _CountingSolver()
    runner = _make_runner(tmp_path, solver)
    spec_dup = _write_sweep_spec(tmp_path / "dup.yaml", [1.0, 2.0, 1.0])

    first = runner.run_sweep(spec_dup, max_workers=2, profile="web_preview")
    assert len(first) == 3
    assert len(solver.calls) == 2  # duplicate 1.0 deduplicated within the sweep
    assert first[0].run_id == first[2].run_id
    assert runner.last_sweep_stats == {"total": 3, "cached": 1, "executed": 2}

    # Strip content_hash from ledger.jsonl to simulate pre-v0.6.x legacy entries.
    legacy_lines = []
    for line in runner.ledger_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        rec.pop("content_hash", None)
        legacy_lines.append(json.dumps(rec))
    runner.ledger_path.write_text("\n".join(legacy_lines) + "\n", encoding="utf-8")

    reused = runner.run_sweep(spec_dup, max_workers=2, profile="web_preview", resume=True)
    assert len(solver.calls) == 2  # 100% cache hit via fallback canonical hash
    assert runner.last_sweep_stats == {"total": 3, "cached": 3, "executed": 0}
    assert [a.run_id for a in reused] == [a.run_id for a in first]

    # Verify compute_spec_hash ignores non-computational metadata such as experiment_id.
    spec_a = yaml.safe_load(spec_dup.read_text(encoding="utf-8"))
    spec_b = dict(spec_a, experiment_id="renamed_experiment_id")
    assert compute_spec_hash(spec_a, "web_preview") == compute_spec_hash(spec_b, "web_preview")


def test_cli_and_mcp_sweep_resume_integration(tmp_path: Path, capsys) -> None:
    # Build a fast 2-point quantum tunneling sweep spec.
    base = yaml.safe_load(
        (REPO_ROOT / "reproductions/quantum_tunneling_1d/experiment.yaml").read_text(
            encoding="utf-8"
        )
    )
    base["sweep"] = {"physics.barrier_height": [1.5, 2.5]}
    spec_path = tmp_path / "tunneling_sweep.yaml"
    spec_path.write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
    runs_dir = tmp_path / "runs"

    # CLI sweep #1: executes both points.
    rc1 = cli_main(
        [
            "run",
            str(spec_path),
            "--sweep",
            "--profile",
            "web_preview",
            "--max-workers",
            "2",
            "--runs-dir",
            str(runs_dir),
        ]
    )
    out1 = capsys.readouterr().out
    assert rc1 == 0
    assert out1.count("[PASS]") == 2
    ledger_lines_1 = [
        line for line in (runs_dir / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert len(ledger_lines_1) == 2

    # CLI sweep #2 (default resume): zero new ledger entries.
    rc2 = cli_main(
        [
            "run",
            str(spec_path),
            "--sweep",
            "--profile",
            "web_preview",
            "--max-workers",
            "2",
            "--runs-dir",
            str(runs_dir),
        ]
    )
    out2 = capsys.readouterr().out
    assert rc2 == 0
    assert out2.count("[PASS]") == 2
    ledger_lines_2 = [
        line for line in (runs_dir / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert len(ledger_lines_2) == 2

    # MCP phasebench_run_sweep with resume=True reports 100% cache hit.
    runner = DefaultExperimentRunner(runs_dir=runs_dir)
    resp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {
                "name": "phasebench_run_sweep",
                "arguments": {
                    "spec_path": str(spec_path),
                    "profile": "web_preview",
                    "max_workers": 2,
                    "resume": True,
                },
            },
        },
        runner=runner,
    )
    assert resp is not None and resp["result"]["isError"] is False
    payload = json.loads(resp["result"]["content"][0]["text"])
    assert len(payload["runs"]) == 2
    assert payload["cache_stats"] == {"total": 2, "cached": 2, "executed": 0}

    # CLI --no-resume bypasses cache and appends 2 fresh runs.
    rc3 = cli_main(
        [
            "run",
            str(spec_path),
            "--sweep",
            "--no-resume",
            "--profile",
            "web_preview",
            "--max-workers",
            "2",
            "--runs-dir",
            str(runs_dir),
        ]
    )
    assert rc3 == 0
    ledger_lines_3 = [
        line for line in (runs_dir / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert len(ledger_lines_3) == 4
