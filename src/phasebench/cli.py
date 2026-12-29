"""Command-line interface for PhaseBench."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import jsonschema
import yaml

from phasebench.core.runner import DefaultExperimentRunner, _repo_root


def _cmd_list(args: argparse.Namespace) -> int:
    runner = DefaultExperimentRunner()
    solvers = sorted(runner._solvers.keys())
    observables = sorted(runner._observables.keys())
    repro_root = _repo_root() / "reproductions"
    reproductions = (
        sorted(p.parent.name for p in repro_root.glob("*/experiment.yaml"))
        if repro_root.exists()
        else []
    )
    if args.json:
        print(
            json.dumps(
                {
                    "solvers": solvers,
                    "observables": observables,
                    "reproductions": reproductions,
                },
                indent=2,
            )
        )
        return 0

    print("Solvers:")
    for name in solvers:
        print(f"  - {name}")
    print("Observables:")
    for name in observables:
        print(f"  - {name}")
    print("Reproductions:")
    for name in reproductions:
        print(f"  - reproductions/{name}/experiment.yaml")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    spec_path = Path(args.spec)
    if not spec_path.exists():
        print(f"Error: spec file not found: {spec_path}", file=sys.stderr)
        return 2
    schema_path = _repo_root() / "schemas" / "experiment.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    try:
        jsonschema.validate(instance=spec, schema=schema)
    except jsonschema.ValidationError as exc:
        print(f"INVALID: {spec_path}\n  {exc.message}", file=sys.stderr)
        return 1
    print(f"VALID: {spec_path} (experiment_id={spec['experiment_id']}, solver={spec['solver']})")
    return 0


def _print_artifact(artifact: object) -> None:
    audit_status = "PASS" if artifact.audit.passed else "FAIL"
    print(f"[{audit_status}] run_id={artifact.run_id} data={artifact.data_h5_path}")
    for key, val in artifact.audit.residuals.items():
        print(f"  audit.{key}: {val:.4e}")
    for name, obs in artifact.observables.items():
        val = obs.value
        if isinstance(val, (int, float)):
            if obs.stderr is not None:
                print(f"  {name}: {val:.6g} +/- {obs.stderr:.3g} ({obs.units})")
            else:
                print(f"  {name}: {val:.6g} ({obs.units})")
        else:
            print(f"  {name}: {val} ({obs.units})")
    if artifact.audit.warnings:
        for warning in artifact.audit.warnings:
            print(f"  warning: {warning}", file=sys.stderr)


def _cmd_run(args: argparse.Namespace) -> int:
    spec_path = Path(args.spec)
    if not spec_path.exists():
        print(f"Error: spec file not found: {spec_path}", file=sys.stderr)
        return 2
    runs_dir = Path(args.runs_dir) if args.runs_dir else None
    runner = DefaultExperimentRunner(runs_dir=runs_dir)

    if args.sweep:
        artifacts = runner.run_sweep(spec_path, max_workers=args.max_workers)
    else:
        artifacts = [runner.run_single(spec_path, profile=args.profile)]

    all_passed = True
    for artifact in artifacts:
        _print_artifact(artifact)
        if not artifact.audit.passed:
            all_passed = False

    return 0 if all_passed else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="phasebench",
        description="Closed-loop computational physics workbench CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List registered solvers, observables, and reproductions.")
    p_list.add_argument("--json", action="store_true", help="Output as JSON.")
    p_list.set_defaults(func=_cmd_list)

    p_val = sub.add_parser("validate", help="Validate an experiment.yaml against the schema.")
    p_val.add_argument("spec", help="Path to experiment.yaml.")
    p_val.set_defaults(func=_cmd_validate)

    p_run = sub.add_parser("run", help="Run a single experiment or parameter sweep.")
    p_run.add_argument("spec", help="Path to experiment.yaml.")
    p_run.add_argument(
        "--profile",
        default="web_preview",
        help="Compute profile key in experiment.yaml (default: web_preview).",
    )
    p_run.add_argument(
        "--runs-dir",
        default=None,
        help="Directory for run artifacts and ledger.jsonl (default: ./runs).",
    )
    p_run.add_argument(
        "--sweep",
        action="store_true",
        help="Execute Cartesian parameter sweep defined under 'sweep'.",
    )
    p_run.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="Maximum parallel workers for sweeps (default: 4).",
    )
    p_run.set_defaults(func=_cmd_run)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
