"""Command-line interface for PhaseBench.

Exit-code convention used by all subcommands:
  - ``0``: Command succeeded and all validation / physics audit / figure QC checks passed.
  - ``1``: Command ran, but a schema validation, physics audit, or layout QC check failed.
  - ``2``: Required input file or CLI option was missing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import jsonschema
import yaml

from phasebench.core.compare import compare_runs
from phasebench.core.contracts import AuditReport, ObservableValue, RunArtifact
from phasebench.core.gallery import (
    collect_gallery_entries,
    render_gallery_markdown,
    write_gallery_badges,
)
from phasebench.core.runner import DefaultExperimentRunner, _repo_root
from phasebench.core.storage import SUPPORTED_STORAGE_BACKENDS
from phasebench.viz.recipes import RECIPES, get_recipe, resolve_style


def _load_run_artifact(run_dir: Path) -> tuple[RunArtifact, dict[str, Any]]:
    """Reconstruct a ``RunArtifact`` and raw metadata dictionary from a run directory.

    Args:
        run_dir: Directory containing ``metadata.json`` and its paired data file.

    Returns:
        Tuple of ``(artifact, raw_metadata_dict)``.

    Raises:
        FileNotFoundError: If ``metadata.json`` does not exist inside ``run_dir``.
    """
    metadata_path = run_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.json not found in {run_dir}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    raw_audit = metadata["audit"]
    audit = AuditReport(
        passed=bool(raw_audit["passed"]),
        residuals=dict(raw_audit["residuals"]),
        thresholds=dict(raw_audit["thresholds"]),
        warnings=tuple(raw_audit.get("warnings", [])),
    )
    observables = {
        name: ObservableValue(**payload)
        for name, payload in metadata.get("observables", {}).items()
    }
    artifact = RunArtifact(
        run_id=str(metadata["run_id"]),
        git_commit=str(metadata.get("git_commit", "unknown")),
        spec_path=Path(metadata["spec_path"]),
        data_h5_path=Path(metadata["data_path"]),
        audit=audit,
        observables=observables,
    )
    return artifact, metadata


def _cmd_list(args: argparse.Namespace) -> int:
    """List all registered solvers, observables, figure recipes, and reproductions."""
    runner = DefaultExperimentRunner()
    solvers = sorted(runner._solvers.keys())
    observables = sorted(runner._observables.keys())
    recipes = sorted(RECIPES.keys())
    reproductions_root = _repo_root() / "reproductions"
    reproductions = (
        sorted(spec_path.parent.name for spec_path in reproductions_root.glob("*/experiment.yaml"))
        if reproductions_root.exists()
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
    """Validate an ``experiment.yaml`` file against ``schemas/experiment.schema.json``."""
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
    seeds_suffix = f", seeds={len(spec['seeds'])}" if spec.get("seeds") else ""
    print(
        f"VALID: {spec_path} (experiment_id={spec['experiment_id']}, "
        f"solver={spec['solver']}{doi_suffix}{seeds_suffix})"
    )
    return 0


def _print_artifact(artifact: RunArtifact) -> None:
    """Print a concise human-readable audit and observable summary for one run."""
    audit_status = "PASS" if artifact.audit.passed else "FAIL"
    print(f"[{audit_status}] run_id={artifact.run_id} data={artifact.data_h5_path}")
    for metric_name, residual in artifact.audit.residuals.items():
        print(f"  audit.{metric_name}: {residual:.4e}")
    for observable_name, observable in artifact.observables.items():
        value = observable.value
        if isinstance(value, (int, float)):
            if observable.stderr is not None:
                print(
                    f"  {observable_name}: {value:.6g} +/- {observable.stderr:.3g} ({observable.units})"
                )
            else:
                print(f"  {observable_name}: {value:.6g} ({observable.units})")
        else:
            print(f"  {observable_name}: {value} ({observable.units})")
    if artifact.audit.warnings:
        for warning in artifact.audit.warnings:
            print(f"  warning: {warning}", file=sys.stderr)


def _cmd_run(args: argparse.Namespace) -> int:
    """Execute a single experiment or a Cartesian parameter sweep."""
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
    """Render a 1:1 publication figure and optional LaTeX macros from run directories."""
    run_dirs = [Path(directory) for directory in args.run_dirs]
    loaded_runs = [_load_run_artifact(directory) for directory in run_dirs]
    artifacts = [artifact for artifact, _metadata in loaded_runs]
    first_spec = loaded_runs[0][1].get("spec", {})
    figure_specs = first_spec.get("figures") or []

    # Fall back to the first figure declaration in experiment.yaml when CLI flags are omitted.
    recipe_name = args.recipe or (figure_specs[0]["recipe"] if figure_specs else None)
    if not recipe_name:
        print("Error: --recipe is required when spec has no figures entry.", file=sys.stderr)
        return 2

    style_name = args.style or (figure_specs[0].get("style") if figure_specs else "nature_single")
    out_dir = Path(args.out_dir) if args.out_dir else (run_dirs[0] / "figures")

    recipe = get_recipe(recipe_name)
    style = resolve_style(style_name)
    figure_artifact = recipe.render(artifacts, style=style, out_dir=out_dir)

    qc_status = "QC PASS" if figure_artifact.qc_passed else "QC FAIL"
    print(f"[{qc_status}] pdf={figure_artifact.pdf_path} svg={figure_artifact.svg_path}")
    if figure_artifact.tex_macros_path:
        print(f"  tex_macros={figure_artifact.tex_macros_path}")
    for issue in figure_artifact.qc_issues:
        print(f"  qc_issue: {issue}", file=sys.stderr)
    return 0 if figure_artifact.qc_passed else 1


def _cmd_compare(args: argparse.Namespace) -> int:
    """Compare two persisted PhaseBench runs and optionally render a 1:1 comparison plate."""
    runs_dir = Path(args.runs_dir) if args.runs_dir else None
    plot_out_dir = Path(args.plot_dir) if args.plot_dir else None
    try:
        report = compare_runs(
            args.run_a,
            args.run_b,
            runs_dir=runs_dir,
            plot_out_dir=plot_out_dir,
            style=args.style,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(report["markdown_table"], end="")
        figure = report.get("figure")
        if figure:
            qc_status = "QC PASS" if figure["qc_passed"] else "QC FAIL"
            print(
                f"[{qc_status}] comparison_plate pdf={figure['pdf_path']} svg={figure['svg_path']}"
            )
            for issue in figure.get("qc_issues", []):
                print(f"  qc_issue: {issue}", file=sys.stderr)

    figure_ok = True
    if report.get("figure"):
        figure_ok = bool(report["figure"]["qc_passed"])
    return 0 if (report["both_audit_passed"] and figure_ok) else 1


def _cmd_gallery(args: argparse.Namespace) -> int:
    """Generate the Community Reproduction Gallery Markdown and optional local SVG badges."""
    reproductions_dir = Path(args.reproductions_dir) if args.reproductions_dir else None
    ledger_path: Path | None = None
    if args.ledger:
        ledger_path = Path(args.ledger)
    elif args.runs_dir:
        ledger_path = Path(args.runs_dir) / "ledger.jsonl"

    entries = collect_gallery_entries(
        reproductions_dir=reproductions_dir,
        ledger_path=ledger_path,
    )

    badges_rel_dir: str | None = None
    if args.badges_dir:
        badges_dir = Path(args.badges_dir)
        write_gallery_badges(entries, badges_dir)
        if args.output:
            try:
                badges_rel_dir = (
                    badges_dir.resolve()
                    .relative_to(Path(args.output).resolve().parent)
                    .as_posix()
                )
            except ValueError:
                badges_rel_dir = badges_dir.as_posix()

    if args.json:
        print(json.dumps([entry.to_dict() for entry in entries], indent=2))
    else:
        gallery_markdown = render_gallery_markdown(entries, badges_rel_dir=badges_rel_dir)
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(gallery_markdown, encoding="utf-8")
            valid_count = sum(
                1 for entry in entries if entry.schema_valid and entry.registry_valid
            )
            doi_count = sum(1 for entry in entries if entry.arxiv_doi)
            print(
                f"WROTE: {output_path} ({valid_count}/{len(entries)} valid, "
                f"{doi_count}/{len(entries)} with arxiv_doi)"
            )
        else:
            print(gallery_markdown, end="")

    all_valid = all(entry.schema_valid and entry.registry_valid for entry in entries)
    if args.strict_audit:
        all_passed = all(entry.audit_status == "PASS" for entry in entries)
        return 0 if (all_valid and all_passed) else 1
    return 0 if all_valid else 1


def build_parser() -> argparse.ArgumentParser:
    """Build and configure the top-level ``phasebench`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="phasebench",
        description="Closed-loop computational physics workbench CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser(
        "list",
        help="List registered solvers, observables, recipes, and reproductions.",
    )
    list_parser.add_argument("--json", action="store_true", help="Output as JSON.")
    list_parser.set_defaults(func=_cmd_list)

    validate_parser = subparsers.add_parser(
        "validate",
        help="Validate an experiment.yaml against the schema.",
    )
    validate_parser.add_argument("spec", help="Path to experiment.yaml.")
    validate_parser.set_defaults(func=_cmd_validate)

    run_parser = subparsers.add_parser("run", help="Run a single experiment or parameter sweep.")
    run_parser.add_argument("spec", help="Path to experiment.yaml.")
    run_parser.add_argument(
        "--profile",
        default="web_preview",
        help="Compute profile key in experiment.yaml (default: web_preview).",
    )
    run_parser.add_argument(
        "--runs-dir",
        default=None,
        help="Directory for run artifacts and ledger.jsonl (default: ./runs).",
    )
    run_parser.add_argument(
        "--sweep",
        action="store_true",
        help="Execute Cartesian parameter sweep defined under 'sweep'.",
    )
    run_parser.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="Maximum parallel workers for sweeps (default: 4).",
    )
    run_parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Disable content-addressed ledger.jsonl cache reuse during --sweep.",
    )
    run_parser.add_argument(
        "--storage",
        choices=SUPPORTED_STORAGE_BACKENDS,
        default="npz",
        help="Artifact array storage backend: 'npz' (default) or native 'hdf5' (requires h5py).",
    )
    run_parser.set_defaults(func=_cmd_run)

    plot_parser = subparsers.add_parser(
        "plot",
        help="Render 1:1 publication figure and LaTeX macros from one or more run directories.",
    )
    plot_parser.add_argument("run_dirs", nargs="+", help="One or more run artifact directories.")
    plot_parser.add_argument("--recipe", default=None, help="FigureRecipe name (defaults to spec).")
    plot_parser.add_argument("--style", default=None, help="Journal style name (e.g. nature_single).")
    plot_parser.add_argument("--out-dir", default=None, help="Output directory for PDF/SVG/PNG/TeX.")
    plot_parser.set_defaults(func=_cmd_plot)

    compare_parser = subparsers.add_parser(
        "compare",
        help="Compare two persisted runs (observable deltas, audit residuals, and optional 1:1 plate).",
    )
    compare_parser.add_argument("run_a", help="Baseline run directory or run ID.")
    compare_parser.add_argument("run_b", help="Candidate run directory or run ID.")
    compare_parser.add_argument(
        "--runs-dir",
        default=None,
        help="Optional runs directory used to resolve bare run IDs (default: ./runs).",
    )
    compare_parser.add_argument("--json", action="store_true", help="Output comparison report as JSON.")
    compare_parser.add_argument(
        "--plot-dir",
        default=None,
        help="Optional output directory to render a 1:1 side-by-side comparison plate.",
    )
    compare_parser.add_argument(
        "--style",
        default="nature_double",
        help="Journal style preset for the optional comparison plate (default: nature_double).",
    )
    compare_parser.set_defaults(func=_cmd_compare)

    gallery_parser = subparsers.add_parser(
        "gallery",
        help="Generate the Community Reproduction Gallery Markdown and arxiv_doi audit badges.",
    )
    gallery_parser.add_argument(
        "--reproductions-dir",
        default=None,
        help="Directory containing <id>/experiment.yaml folders (default: ./reproductions).",
    )
    gallery_parser.add_argument(
        "--runs-dir",
        default=None,
        help="Optional runs directory containing ledger.jsonl for live PASS/FAIL audit badges.",
    )
    gallery_parser.add_argument(
        "--ledger",
        default=None,
        help="Optional explicit path to a ledger.jsonl file (overrides --runs-dir).",
    )
    gallery_parser.add_argument(
        "--output",
        default=None,
        help="Optional output path for rendered Markdown gallery (e.g. docs/GALLERY.md).",
    )
    gallery_parser.add_argument(
        "--badges-dir",
        default=None,
        help="Optional directory to write deterministic local SVG audit badges.",
    )
    gallery_parser.add_argument("--json", action="store_true", help="Output gallery entries as JSON.")
    gallery_parser.add_argument(
        "--strict-audit",
        action="store_true",
        help="Exit non-zero unless every reproduction has a PASS audit record in the ledger.",
    )
    gallery_parser.set_defaults(func=_cmd_gallery)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse command-line arguments and dispatch to the selected subcommand.

    Args:
        argv: Optional list of CLI arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code (``0``, ``1``, or ``2``).
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
