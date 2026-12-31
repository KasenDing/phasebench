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
        "phasebench_plot",
        "phasebench_inspect_ledger",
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


def test_mcp_plot_renders_figure_and_returns_qc(tmp_path: Path) -> None:
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = str(REPO_ROOT / "reproductions" / "quantum_tunneling_1d" / "experiment.yaml")

    run_resp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "phasebench_run_single",
                "arguments": {"spec_path": spec, "profile": "web_preview"},
            },
        },
        runner,
    )
    assert run_resp is not None and not run_resp["result"]["isError"]
    run_id = json.loads(run_resp["result"]["content"][0]["text"])["run_id"]

    plot_resp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "phasebench_plot",
                "arguments": {
                    "run_ids": [run_id],
                    "style": "ieee_single",
                },
            },
        },
        runner,
    )
    assert plot_resp is not None and not plot_resp["result"]["isError"]
    payload = json.loads(plot_resp["result"]["content"][0]["text"])
    assert payload["recipe"] == "tunneling_1d_multipanel"
    assert payload["style"] == "ieee_single"
    assert Path(payload["pdf_path"]).is_file()
    assert Path(payload["svg_path"]).is_file()
    assert Path(payload["preview_png"]).is_file()
    assert isinstance(payload["qc_passed"], bool)
    assert isinstance(payload["qc_issues"], list)


def test_mcp_inspect_ledger_filtering_sorting_and_pareto(tmp_path: Path) -> None:
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    runner._runs_dir.mkdir(parents=True, exist_ok=True)

    entries = [
        {
            "run_id": "run_pareto_a",
            "profile": "web_preview",
            "spec": {
                "experiment_id": "engine_a",
                "solver": "thermo.brownian_heat_engine_1d",
                "physics": {"tau": 1.0},
            },
            "audit": {"passed": True, "residuals": {"ep": 0.0}},
            "observables": {
                "thermo.heat_engine_power": {"name": "power", "value": 0.80},
                "thermo.heat_engine_efficiency": {"name": "eff", "value": 0.25},
            },
            "data_path": "runs/run_pareto_a/data.npz",
        },
        {
            "run_id": "run_pareto_b",
            "profile": "web_preview",
            "spec": {
                "experiment_id": "engine_b",
                "solver": "thermo.brownian_heat_engine_1d",
                "physics": {"tau": 4.0},
            },
            "audit": {"passed": True, "residuals": {"ep": 0.0}},
            "observables": {
                "thermo.heat_engine_power": {"name": "power", "value": 0.45},
                "thermo.heat_engine_efficiency": {"name": "eff", "value": 0.48},
            },
            "data_path": "runs/run_pareto_b/data.npz",
        },
        {
            "run_id": "run_dominated",
            "profile": "web_preview",
            "spec": {
                "experiment_id": "engine_dom",
                "solver": "thermo.brownian_heat_engine_1d",
                "physics": {"tau": 2.0},
            },
            "audit": {"passed": True, "residuals": {"ep": 0.0}},
            "observables": {
                "thermo.heat_engine_power": {"name": "power", "value": 0.40},
                "thermo.heat_engine_efficiency": {"name": "eff", "value": 0.20},
            },
            "data_path": "runs/run_dominated/data.npz",
        },
        {
            "run_id": "run_failed_audit",
            "profile": "web_preview",
            "spec": {
                "experiment_id": "engine_bad",
                "solver": "thermo.brownian_heat_engine_1d",
                "physics": {"tau": 0.1},
            },
            "audit": {"passed": False, "residuals": {"ep": 1.0}},
            "observables": {
                "thermo.heat_engine_power": {"name": "power", "value": 0.99},
                "thermo.heat_engine_efficiency": {"name": "eff", "value": 0.99},
            },
            "data_path": "runs/run_failed_audit/data.npz",
        },
        {
            "run_id": "run_other_solver",
            "profile": "web_preview",
            "spec": {
                "experiment_id": "ising",
                "solver": "statphys.ising_2d_mc",
                "physics": {"T": 2.27},
            },
            "audit": {"passed": True, "residuals": {}},
            "observables": {},
            "data_path": "runs/run_other_solver/data.npz",
        },
    ]
    runner.ledger_path.write_text(
        "\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8"
    )

    resp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 20,
            "method": "tools/call",
            "params": {
                "name": "phasebench_inspect_ledger",
                "arguments": {
                    "solver": "thermo.brownian_heat_engine_1d",
                    "only_passed": True,
                    "sort_by": "thermo.heat_engine_power",
                    "descending": True,
                    "pareto_objectives": [
                        {"name": "thermo.heat_engine_power", "maximize": True},
                        {"name": "thermo.heat_engine_efficiency", "maximize": True},
                    ],
                },
            },
        },
        runner,
    )
    assert resp is not None and not resp["result"]["isError"]
    payload = json.loads(resp["result"]["content"][0]["text"])
    assert payload["total_entries"] == 5
    assert payload["matched_count"] == 3
    assert [r["run_id"] for r in payload["runs"]] == [
        "run_pareto_a",
        "run_pareto_b",
        "run_dominated",
    ]
    frontier_ids = {item["run_id"] for item in payload["pareto_frontier"]}
    assert frontier_ids == {"run_pareto_a", "run_pareto_b"}
