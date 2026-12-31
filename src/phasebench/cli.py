"""Command-line interface for PhaseBench."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import jsonschema
import yaml

from phasebench.core.contracts import AuditReport, ObservableValue, RunArtifact
from phasebench.core.runner import DefaultExperimentRunner, _repo_root
from phasebench.core.storage import SUPPORTED_STORAGE_BACKENDS
from phasebench.viz.recipes import RECIPES, get_recipe, resolve_style


def _load_run_artifact(run_dir: Path) -> tuple[RunArtifact, dict]:
    meta_path = run_dir / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"metadata.json not found in {run_dir}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    audit_raw = meta["audit"]
    audit = AuditReport(
        passed=bool(audit_raw["passed"]),
        residuals=dict(audit_raw["residuals"]),
        thresholds=dict(audit_raw["thresholds"]),
        warnings=tuple(audit_raw.get("warnings", [])),
    )
    observables = {
        k: ObservableValue(**v) for k, v in meta.get("observables", {}).items()
    }
    artifact = RunArtifact(
        run_id=str(meta["run_id"]),
        git_commit=str(meta.get("git_commit", "unknown")),
        spec_path=Path(meta["spec_path"]),
        data_h5_path=Path(meta["data_path"]),
        audit=audit,
        observables=observables,
    )
    return artifact, meta


def _cmd_list(args: argparse.Namespace) -> int:
    runner = DefaultExperimentRunner()
    solvers = sorted(runner._solvers.keys())
    observables = sorted(runner._observables.keys())
    recipes = sorted(RECIPES.keys())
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
                    "recipes": recipes,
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
    print("Figure Recipes:")
    for name in recipes:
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
    doi_suffix = f", arxiv_doi={spec['arxiv_doi']}" if spec.get("arxiv_doi") else ""
    print(f"VALID: {spec_path} (experiment_id={spec['experiment_id']}, solver={spec['solver']}{doi_suffix})")
    return 0


def _print_artifact(artifact: RunArtifact) -> None:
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
    runner = DefaultExperimentRunner(
        runs_dir=runs_dir,
        storage_backend=getattr(args, "storage", "npz"),
    )

    if args.sweep:
        artifacts = runner.run_sweep(
            spec_path,
            max_workers=args.max_workers,
            profile=args.profile,
            resume=not args.no_resume,
        )
    else:
        artifacts = [runner.run_single(spec_path, profile=args.profile)]

    all_passed = True
    for artifact in artifacts:
        _print_artifact(artifact)
        if not artifact.audit.passed:
            all_passed = False

    return 0 if all_passed else 1


def _cmd_plot(args: argparse.Namespace) -> int:
    run_dirs = [Path(p) for p in args.run_dirs]
    loaded = [_load_run_artifact(d) for d in run_dirs]
    artifacts = [item[0] for item in loaded]
    first_spec = loaded[0][1].get("spec", {})
    fig_specs = first_spec.get("figures") or []

    recipe_name = args.recipe or (fig_specs[0]["recipe"] if fig_specs else None)
    if not recipe_name:
        print("Error: --recipe is required when spec has no figures entry.", file=sys.stderr)
        return 2

    style_name = args.style or (fig_specs[0].get("style") if fig_specs else "nature_single")
    out_dir = Path(args.out_dir) if args.out_dir else (run_dirs[0] / "figures")

    recipe = get_recipe(recipe_name)
    style = resolve_style(style_name)
    fig_art = recipe.render(artifacts, style=style, out_dir=out_dir)

    qc_tag = "QC PASS" if fig_art.qc_passed else "QC FAIL"
    print(f"[{qc_tag}] pdf={fig_art.pdf_path} svg={fig_art.svg_path}")
    if fig_art.tex_macros_path:
        print(f"  tex_macros={fig_art.tex_macros_path}")
    for issue in fig_art.qc_issues:
        print(f"  qc_issue: {issue}", file=sys.stderr)
    return 0 if fig_art.qc_passed else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="phasebench",
        description="Closed-loop computational physics workbench CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser(
        "list",
        help="List registered solvers, observables, recipes, and reproductions.",
    )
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
    p_run.add_argument(
        "--no-resume",
        action="store_true",
        help="Disable content-addressed ledger.jsonl cache reuse during --sweep.",
    )
    p_run.add_argument(
        "--storage",
        choices=SUPPORTED_STORAGE_BACKENDS,
        default="npz",
        help="Artifact array storage backend: 'npz' (default) or native 'hdf5' (requires h5py).",
    )
    p_run.set_defaults(func=_cmd_run)

    p_plot = sub.add_parser(
        "plot",
        help="Render 1:1 publication figure and LaTeX macros from one or more run directories.",
    )
    p_plot.add_argument("run_dirs", nargs="+", help="One or more run artifact directories.")
    p_plot.add_argument("--recipe", default=None, help="FigureRecipe name (defaults to spec).")
    p_plot.add_argument("--style", default=None, help="Journal style name (e.g. nature_single).")
    p_plot.add_argument("--out-dir", default=None, help="Output directory for PDF/SVG/PNG/TeX.")
    p_plot.set_defaults(func=_cmd_plot)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
