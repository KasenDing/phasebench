"""Lightweight zero-dependency JSON-RPC 2.0 MCP server for PhaseBench."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import jsonschema
import yaml

from phasebench import __version__
from phasebench.core.runner import DefaultExperimentRunner, _repo_root
from phasebench.viz.recipes import RECIPES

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
            },
            "required": ["spec_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "phasebench_run_sweep",
        "description": "Run a Cartesian parameter sweep defined in an experiment.yaml.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "spec_path": {"type": "string"},
                "max_workers": {"type": "integer", "minimum": 1, "default": 4},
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
            }
        except jsonschema.ValidationError as exc:
            return {"valid": False, "error": exc.message}

    if name == "phasebench_run_single":
        artifact = runner.run_single(
            Path(arguments["spec_path"]),
            profile=str(arguments.get("profile", "web_preview")),
        )
        return _serialize_artifact(artifact)

    if name == "phasebench_run_sweep":
        artifacts = runner.run_sweep(
            Path(arguments["spec_path"]),
            max_workers=int(arguments.get("max_workers", 4)),
        )
        return {"runs": [_serialize_artifact(a) for a in artifacts]}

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
