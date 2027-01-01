"""Lightweight zero-dependency JSON-RPC 2.0 MCP server for PhaseBench."""

from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import jsonschema
import yaml

from phasebench import __version__
from phasebench.core.compare import compare_runs
from phasebench.core.contracts import AuditReport, ObservableValue, RunArtifact
from phasebench.core.gallery import (
    collect_gallery_entries,
    render_gallery_markdown,
    write_gallery_badges,
)
from phasebench.core.runner import DefaultExperimentRunner, _repo_root
from phasebench.core.storage import SUPPORTED_STORAGE_BACKENDS, infer_storage_backend
from phasebench.viz import RECIPES, get_recipe, resolve_style

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "phasebench-mcp", "version": __version__}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "phasebench_list",
        "description": "List registered solvers, observables, figure recipes, and reproductions.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "phasebench_validate",
        "description": "Validate an experiment.yaml file against schemas/experiment.schema.json.",
        "inputSchema": {
            "type": "object",
            "properties": {"spec_path": {"type": "string"}},
            "required": ["spec_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "phasebench_run_single",
        "description": "Run a single audited computational physics experiment.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "spec_path": {"type": "string"},
                "profile": {"type": "string", "default": "web_preview"},
                "storage_backend": {
                    "type": "string",
                    "enum": list(SUPPORTED_STORAGE_BACKENDS),
                    "default": "npz",
                },
            },
            "required": ["spec_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "phasebench_run_sweep",
        "description": (
            "Run a Cartesian parameter sweep defined in an experiment.yaml with "
            "content-addressed ledger.jsonl caching and resume."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "spec_path": {"type": "string"},
                "profile": {"type": "string", "default": "paper_grade"},
                "max_workers": {"type": "integer", "minimum": 1, "default": 4},
                "resume": {"type": "boolean", "default": True},
                "storage_backend": {
                    "type": "string",
                    "enum": list(SUPPORTED_STORAGE_BACKENDS),
                    "default": "npz",
                },
            },
            "required": ["spec_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "phasebench_iterate_step",
        "description": "Propose a config patch from a base run and keep/discard via AuditReport.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "base_run_id": {"type": "string"},
                "config_patch": {"type": "object"},
                "objective_name": {"type": "string"},
                "maximize": {"type": "boolean", "default": True},
            },
            "required": ["base_run_id", "config_patch", "objective_name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "phasebench_plot",
        "description": (
            "Render a 1:1 publication figure and LaTeX numerical macros from one or more "
            "run IDs or run directories, returning automated layout QC results."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "description": "Run IDs inside the runner's runs directory or paths to run directories.",
                },
                "recipe": {
                    "type": "string",
                    "description": "Optional FigureRecipe name (defaults to spec.figures[0].recipe).",
                },
                "style": {
                    "type": "string",
                    "description": "Optional JournalStyle preset (e.g., nature_single, aps_prl_double, ieee_single).",
                },
                "out_dir": {
                    "type": "string",
                    "description": "Optional output directory (defaults to <first_run_dir>/figures).",
                },
            },
            "required": ["run_ids"],
            "additionalProperties": False,
        },
    },
    {
        "name": "phasebench_inspect_ledger",
        "description": (
            "Query run history from ledger.jsonl with optional solver/audit filtering, "
            "observable sorting, and multi-objective Pareto frontier extraction."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "solver": {"type": "string"},
                "arxiv_doi": {"type": "string"},
                "only_passed": {"type": "boolean", "default": False},
                "sort_by": {"type": "string"},
                "descending": {"type": "boolean", "default": True},
                "limit": {"type": "integer", "minimum": 1, "default": 50},
                "pareto_objectives": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "maximize": {"type": "boolean", "default": True},
                        },
                        "required": ["name"],
                        "additionalProperties": False,
                    },
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "phasebench_gallery",
        "description": (
            "Inspect the Community Reproduction Gallery, validate all reproduction specs "
            "and arxiv_doi provenance links, and optionally write Markdown or local SVG badges."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "reproductions_dir": {
                    "type": "string",
                    "description": "Optional path to reproductions directory (defaults to repo reproductions/).",
                },
                "include_markdown": {
                    "type": "boolean",
                    "default": False,
                    "description": "When True, include the full rendered Markdown gallery in the response.",
                },
                "badges_dir": {
                    "type": "string",
                    "description": "Optional directory to write deterministic local SVG audit badges.",
                },
                "output_path": {
                    "type": "string",
                    "description": "Optional path to write the rendered Markdown gallery file.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "phasebench_compare_runs",
        "description": (
            "Compare two persisted runs (by run ID or run directory), returning physics diffs, "
            "audit residual deltas, observable deltas/z-scores, a Markdown table, and an "
            "optional 1:1 side-by-side comparison plate."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_a": {
                    "type": "string",
                    "description": "Baseline run ID or path to run directory.",
                },
                "run_b": {
                    "type": "string",
                    "description": "Candidate run ID or path to run directory.",
                },
                "plot_out_dir": {
                    "type": "string",
                    "description": "Optional output directory to render comparison_plate.pdf/.svg/.png.",
                },
                "style": {
                    "type": "string",
                    "default": "nature_double",
                    "description": "Optional JournalStyle preset for the comparison plate.",
                },
            },
            "required": ["run_a", "run_b"],
            "additionalProperties": False,
        },
    },
]


def _serialize_artifact(artifact: Any) -> dict[str, Any]:
    return {
        "run_id": artifact.run_id,
        "git_commit": artifact.git_commit,
        "spec_path": str(artifact.spec_path),
        "data_path": str(artifact.data_h5_path),
        "audit": {
            "passed": artifact.audit.passed,
            "residuals": artifact.audit.residuals,
            "thresholds": artifact.audit.thresholds,
            "warnings": list(artifact.audit.warnings),
        },
        "observables": {k: asdict(v) for k, v in artifact.observables.items()},
    }


def _resolve_run_dir(run_ref: str, runner: DefaultExperimentRunner) -> Path:
    direct = Path(run_ref)
    if (direct / "metadata.json").is_file():
        return direct
    candidate = runner._runs_dir / run_ref
    if (candidate / "metadata.json").is_file():
        return candidate
    raise FileNotFoundError(
        f"Run metadata.json not found for {run_ref!r} (checked {direct} and {candidate})"
    )


def _load_run_artifact(run_dir: Path) -> tuple[RunArtifact, dict[str, Any]]:
    meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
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


def _extract_scalar_observable(entry: dict[str, Any], obs_name: str) -> float | None:
    obs_map = entry.get("observables") or {}
    raw = obs_map.get(obs_name)
    if not isinstance(raw, dict):
        return None
    val = raw.get("value")
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    return None


def _compute_pareto_frontier(
    entries: list[dict[str, Any]],
    objectives: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not objectives:
        return []

    parsed_objs = [
        (str(obj["name"]), bool(obj.get("maximize", True))) for obj in objectives
    ]
    candidates: list[tuple[dict[str, Any], list[float], dict[str, float]]] = []
    for entry in entries:
        signed_vec: list[float] = []
        raw_vals: dict[str, float] = {}
        ok = True
        for obs_name, maximize in parsed_objs:
            val = _extract_scalar_observable(entry, obs_name)
            if val is None:
                ok = False
                break
            raw_vals[obs_name] = val
            signed_vec.append(val if maximize else -val)
        if ok:
            candidates.append((entry, signed_vec, raw_vals))

    frontier: list[dict[str, Any]] = []
    for i, (entry_i, vec_i, raw_i) in enumerate(candidates):
        dominated = False
        for j, (_, vec_j, _) in enumerate(candidates):
            if i == j:
                continue
            if all(vj >= vi for vj, vi in zip(vec_j, vec_i, strict=True)) and any(
                vj > vi for vj, vi in zip(vec_j, vec_i, strict=True)
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(
                {
                    "run_id": entry_i.get("run_id"),
                    "audit_passed": bool((entry_i.get("audit") or {}).get("passed", False)),
                    "objectives": raw_i,
                }
            )
    return frontier


def dispatch_tool(
    name: str,
    arguments: dict[str, Any],
    runner: DefaultExperimentRunner,
) -> dict[str, Any]:
    """Execute a PhaseBench MCP tool call and return a JSON-serializable payload."""
    if name == "phasebench_list":
        repro_root = _repo_root() / "reproductions"
        reproductions = (
            sorted(p.parent.name for p in repro_root.glob("*/experiment.yaml"))
            if repro_root.exists()
            else []
        )
        return {
            "solvers": sorted(runner._solvers.keys()),
            "observables": sorted(runner._observables.keys()),
            "recipes": sorted(RECIPES.keys()),
            "reproductions": reproductions,
        }

    if name == "phasebench_validate":
        spec_path = Path(arguments["spec_path"])
        schema_path = _repo_root() / "schemas" / "experiment.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
        try:
            jsonschema.validate(instance=spec, schema=schema)
            return {
                "valid": True,
                "experiment_id": spec.get("experiment_id"),
                "solver": spec.get("solver"),
                "arxiv_doi": spec.get("arxiv_doi"),
                "seeds": spec.get("seeds"),
            }
        except jsonschema.ValidationError as exc:
            return {"valid": False, "error": exc.message}

    def _runner_for_storage(backend_arg: Any) -> DefaultExperimentRunner:
        if not backend_arg or str(backend_arg).strip().lower() == runner.storage_backend:
            return runner
        return DefaultExperimentRunner(
            solvers=runner._solvers,
            observables=runner._observables,
            schema_path=runner._schema_path,
            runs_dir=runner._runs_dir,
            storage_backend=str(backend_arg),
        )

    if name == "phasebench_run_single":
        active = _runner_for_storage(arguments.get("storage_backend"))
        artifact = active.run_single(
            Path(arguments["spec_path"]),
            profile=str(arguments.get("profile", "web_preview")),
        )
        return _serialize_artifact(artifact)

    if name == "phasebench_run_sweep":
        active = _runner_for_storage(arguments.get("storage_backend"))
        artifacts = active.run_sweep(
            Path(arguments["spec_path"]),
            max_workers=int(arguments.get("max_workers", 4)),
            profile=str(arguments.get("profile", "paper_grade")),
            resume=bool(arguments.get("resume", True)),
        )
        return {
            "runs": [_serialize_artifact(a) for a in artifacts],
            "cache_stats": dict(active.last_sweep_stats),
        }

    if name == "phasebench_iterate_step":
        decision = runner.iterate_step(
            base_run_id=str(arguments["base_run_id"]),
            config_patch=dict(arguments["config_patch"]),
            objective_name=str(arguments["objective_name"]),
            maximize=bool(arguments.get("maximize", True)),
        )
        return {
            "base_run_id": decision.base_run_id,
            "accepted": decision.accepted,
            "objective_delta": decision.objective_delta,
            "reason": decision.reason,
            "candidate_run": _serialize_artifact(decision.candidate_run),
        }

    if name == "phasebench_plot":
        run_refs = list(arguments.get("run_ids") or [])
        if not run_refs:
            raise ValueError("run_ids must contain at least one run ID or run directory.")
        run_dirs = [_resolve_run_dir(str(ref), runner) for ref in run_refs]
        loaded = [_load_run_artifact(d) for d in run_dirs]
        artifacts = [item[0] for item in loaded]
        first_spec = loaded[0][1].get("spec", {})
        fig_specs = first_spec.get("figures") or []

        recipe_name = arguments.get("recipe") or (
            fig_specs[0]["recipe"] if fig_specs else None
        )
        if not recipe_name:
            raise ValueError(
                "recipe argument is required when the run spec has no figures entry."
            )
        style_name = arguments.get("style") or (
            fig_specs[0].get("style") if fig_specs else "nature_single"
        )
        out_dir = (
            Path(arguments["out_dir"])
            if arguments.get("out_dir")
            else (run_dirs[0] / "figures")
        )

        recipe = get_recipe(str(recipe_name))
        style = resolve_style(str(style_name))
        fig_art = recipe.render(artifacts, style=style, out_dir=out_dir)
        return {
            "recipe": recipe.name,
            "style": style.name,
            "pdf_path": str(fig_art.pdf_path),
            "svg_path": str(fig_art.svg_path),
            "preview_png": str(fig_art.preview_png),
            "tex_macros_path": (
                str(fig_art.tex_macros_path) if fig_art.tex_macros_path else None
            ),
            "qc_passed": bool(fig_art.qc_passed),
            "qc_issues": list(fig_art.qc_issues),
        }

    if name == "phasebench_inspect_ledger":
        ledger_path = runner.ledger_path
        if not ledger_path.exists():
            return {
                "ledger_path": str(ledger_path),
                "total_entries": 0,
                "matched_count": 0,
                "runs": [],
                "pareto_frontier": [],
            }

        raw_entries: list[dict[str, Any]] = []
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                raw_entries.append(json.loads(line))

        solver_filter = arguments.get("solver")
        arxiv_doi_filter = arguments.get("arxiv_doi")
        only_passed = bool(arguments.get("only_passed", False))
        sort_by = arguments.get("sort_by")
        descending = bool(arguments.get("descending", True))
        limit = max(1, int(arguments.get("limit", 50)))
        pareto_objectives = list(arguments.get("pareto_objectives") or [])

        matched: list[dict[str, Any]] = []
        for entry in raw_entries:
            spec = entry.get("spec") or {}
            audit = entry.get("audit") or {}
            if solver_filter and spec.get("solver") != solver_filter:
                continue
            entry_doi = entry.get("arxiv_doi") or spec.get("arxiv_doi")
            if arxiv_doi_filter and entry_doi != arxiv_doi_filter:
                continue
            if only_passed and not bool(audit.get("passed", False)):
                continue
            matched.append(entry)

        if sort_by:
            sort_key_name = str(sort_by)

            def _sort_key(e: dict[str, Any]) -> tuple[int, float]:
                val = _extract_scalar_observable(e, sort_key_name)
                if val is None:
                    return (0, float("-inf")) if descending else (1, float("inf"))
                return (1, val) if descending else (0, val)

            matched.sort(key=_sort_key, reverse=descending)

        frontier = _compute_pareto_frontier(matched, pareto_objectives)
        summaries = []
        for entry in matched[:limit]:
            spec = entry.get("spec") or {}
            audit = entry.get("audit") or {}
            obs_summary = {
                k: v.get("value") if isinstance(v, dict) else v
                for k, v in (entry.get("observables") or {}).items()
            }
            summaries.append(
                {
                    "run_id": entry.get("run_id"),
                    "experiment_id": spec.get("experiment_id"),
                    "arxiv_doi": entry.get("arxiv_doi") or spec.get("arxiv_doi"),
                    "solver": spec.get("solver"),
                    "profile": entry.get("profile"),
                    "audit_passed": bool(audit.get("passed", False)),
                    "residuals": audit.get("residuals", {}),
                    "observables": obs_summary,
                    "physics": spec.get("physics", {}),
                    "storage_backend": entry.get("storage_backend")
                    or (
                        infer_storage_backend(entry["data_path"])
                        if entry.get("data_path")
                        else None
                    ),
                    "data_path": entry.get("data_path"),
                }
            )

        return {
            "ledger_path": str(ledger_path),
            "total_entries": len(raw_entries),
            "matched_count": len(matched),
            "runs": summaries,
            "pareto_frontier": frontier,
        }

    if name == "phasebench_gallery":
        repro_dir = (
            Path(arguments["reproductions_dir"])
            if arguments.get("reproductions_dir")
            else None
        )
        ledger_path = runner.ledger_path if runner.ledger_path.exists() else None
        entries = collect_gallery_entries(
            reproductions_dir=repro_dir,
            ledger_path=ledger_path,
        )

        badges_rel_dir: str | None = None
        badges_dir_str: str | None = None
        if arguments.get("badges_dir"):
            badges_dir = Path(arguments["badges_dir"])
            write_gallery_badges(entries, badges_dir)
            badges_dir_str = str(badges_dir.resolve())
            if arguments.get("output_path"):
                try:
                    badges_rel_dir = (
                        badges_dir.resolve()
                        .relative_to(Path(arguments["output_path"]).resolve().parent)
                        .as_posix()
                    )
                except ValueError:
                    badges_rel_dir = badges_dir.as_posix()

        include_markdown = bool(arguments.get("include_markdown", False))
        output_path_str: str | None = None
        markdown_text: str | None = None
        if include_markdown or arguments.get("output_path"):
            markdown_text = render_gallery_markdown(entries, badges_rel_dir=badges_rel_dir)
            if arguments.get("output_path"):
                out_path = Path(arguments["output_path"])
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(markdown_text, encoding="utf-8")
                output_path_str = str(out_path.resolve())

        valid_count = sum(1 for e in entries if e.schema_valid and e.registry_valid)
        doi_count = sum(1 for e in entries if e.arxiv_doi)
        passed_audit_count = sum(1 for e in entries if e.audit_status == "PASS")

        payload: dict[str, Any] = {
            "total": len(entries),
            "valid_count": valid_count,
            "doi_count": doi_count,
            "passed_audit_count": passed_audit_count,
            "entries": [e.to_dict() for e in entries],
        }
        if badges_dir_str is not None:
            payload["badges_dir"] = badges_dir_str
        if output_path_str is not None:
            payload["output_path"] = output_path_str
        if include_markdown and markdown_text is not None:
            payload["markdown"] = markdown_text
        return payload

    if name == "phasebench_compare_runs":
        return compare_runs(
            str(arguments["run_a"]),
            str(arguments["run_b"]),
            runs_dir=runner._runs_dir,
            plot_out_dir=arguments.get("plot_out_dir"),
            style=str(arguments.get("style", "nature_double")),
        )

    raise KeyError(f"Unknown tool: {name!r}")


def handle_jsonrpc_message(
    request: dict[str, Any],
    runner: DefaultExperimentRunner | None = None,
) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP message and return a response dict (or None for notifications)."""
    req_id = request.get("id")
    method = request.get("method", "")
    params = request.get("params") or {}
    active_runner = runner if runner is not None else DefaultExperimentRunner()

    if method == "notifications/initialized":
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }

    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"tools": TOOL_SCHEMAS},
        }

    if method == "tools/call":
        tool_name = str(params.get("name", ""))
        arguments = dict(params.get("arguments") or {})
        try:
            payload = dispatch_tool(tool_name, arguments, active_runner)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> int:
    """Run the PhaseBench MCP server over line-delimited JSON-RPC stdio."""
    runner = DefaultExperimentRunner()
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            request = json.loads(raw)
        except json.JSONDecodeError as exc:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
            continue

        response = handle_jsonrpc_message(request, runner=runner)
        if response is not None:
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
