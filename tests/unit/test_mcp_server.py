"""Unit tests for the PhaseBench lightweight MCP server."""

from __future__ import annotations

import json
from pathlib import Path

from phasebench.agent.mcp_server import handle_jsonrpc_message
from phasebench.core.runner import DefaultExperimentRunner

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_mcp_initialize_and_list_tools(tmp_path: Path) -> None:
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")

    init_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize"}, runner)
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "phasebench-mcp"

    list_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, runner)
    assert list_resp is not None
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert tool_names == {
        "phasebench_list",
        "phasebench_validate",
        "phasebench_run_single",
        "phasebench_run_sweep",
        "phasebench_iterate_step",
    }


def test_mcp_validate_run_and_iterate_roundtrip(tmp_path: Path) -> None:
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = str(REPO_ROOT / "reproductions" / "quantum_tunneling_1d" / "experiment.yaml")

    val_resp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "phasebench_validate", "arguments": {"spec_path": spec}},
        },
        runner,
    )
    assert val_resp is not None and not val_resp["result"]["isError"]
    val_payload = json.loads(val_resp["result"]["content"][0]["text"])
    assert val_payload["valid"] is True

    run_resp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "phasebench_run_single",
                "arguments": {"spec_path": spec, "profile": "web_preview"},
            },
        },
        runner,
    )
    assert run_resp is not None and not run_resp["result"]["isError"]
    run_payload = json.loads(run_resp["result"]["content"][0]["text"])
    assert run_payload["audit"]["passed"] is True
    base_run_id = run_payload["run_id"]

    iter_resp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "phasebench_iterate_step",
                "arguments": {
                    "base_run_id": base_run_id,
                    "config_patch": {"physics": {"barrier_height": 1.6}},
                    "objective_name": "quantum.transmission_coeff",
                    "maximize": True,
                },
            },
        },
        runner,
    )
    assert iter_resp is not None and not iter_resp["result"]["isError"]
    iter_payload = json.loads(iter_resp["result"]["content"][0]["text"])
    assert iter_payload["candidate_run"]["audit"]["passed"] is True
    assert iter_payload["accepted"] is True
