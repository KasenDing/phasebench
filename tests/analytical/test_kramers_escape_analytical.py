"""Analytical benchmark tests for 1D overdamped double-well Kramers escape solver."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from phasebench.core.contracts import SimulationResult
from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.thermo.kramers_escape import (
    KramersEscape1DSolver,
    KramersEscapeRateObservable,
    exact_kramers_asymptotic_rate,
    exact_pontryagin_mfpt,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_kramers_mfpt_matches_exact_pontryagin_integral() -> None:
    """Verify ensemble MFPT matches exact Pontryagin integral within 10% and passes audit."""
    solver = KramersEscape1DSolver()
    physics = {"barrier_height": 2.5, "kBT": 1.0, "gamma": 1.0, "x_target": 1.0}
    grid = {"dt": 0.004, "max_steps": 30000, "n_trajectories": 600, "record_every": 100}

    result = solver.run(physics, grid, seed=42)
    audit = solver.audit(result, {})
    assert audit.passed, f"Audit failed: {audit.warnings}"

    exact_mfpt = exact_pontryagin_mfpt(2.5, 1.0, 1.0)
    emp_mfpt = float(np.mean(result.data["first_passage_times"]))
    rel_err = abs(emp_mfpt - exact_mfpt) / exact_mfpt
    assert rel_err < 0.10, f"MFPT relative error {rel_err:.3f} >= 0.10"

    obs = KramersEscapeRateObservable().compute(result, n_bootstrap=200, bootstrap_seed=7)
    assert obs.name == "thermo.kramers_escape_rate"
    assert obs.stderr is not None and obs.stderr > 0.0
    assert abs(obs.value - 1.0 / exact_mfpt) / (1.0 / exact_mfpt) < 0.10


def test_kramers_arrhenius_barrier_exponential_scaling() -> None:
    """Verify log(k) vs barrier height follows Arrhenius slope -1/kBT across DeltaU in [2, 3, 4]."""
    solver = KramersEscape1DSolver()
    barriers = np.array([2.0, 3.0, 4.0], dtype=np.float64)
    log_rates = []
    for idx, du in enumerate(barriers):
        res = solver.run(
            {"barrier_height": float(du), "kBT": 1.0, "gamma": 1.0, "x_target": 1.0},
            {"dt": 0.005, "max_steps": 60000, "n_trajectories": 350, "record_every": 200},
            seed=100 + idx,
        )
        assert solver.audit(res, {"max_mfpt_rel_error": 0.18}).passed
        rate = KramersEscapeRateObservable().compute(res).value
        log_rates.append(math.log(rate))

    slope, _ = np.polyfit(barriers, np.array(log_rates), 1)
    asymp_rates = [exact_kramers_asymptotic_rate(float(du), 1.0, 1.0) for du in barriers]
    expected_slope, _ = np.polyfit(barriers, np.log(asymp_rates), 1)
    assert abs(slope - expected_slope) < 0.15, f"slope={slope:.3f}, expected={expected_slope:.3f}"


def test_kramers_inverse_friction_scaling() -> None:
    """Verify doubling friction gamma halves the escape rate (doubles MFPT)."""
    solver = KramersEscape1DSolver()
    res_g1 = solver.run(
        {"barrier_height": 2.0, "kBT": 1.0, "gamma": 1.0, "x_target": 1.0},
        {"dt": 0.004, "max_steps": 25000, "n_trajectories": 500, "record_every": 100},
        seed=11,
    )
    res_g2 = solver.run(
        {"barrier_height": 2.0, "kBT": 1.0, "gamma": 2.0, "x_target": 1.0},
        {"dt": 0.004, "max_steps": 50000, "n_trajectories": 500, "record_every": 100},
        seed=12,
    )
    k1 = KramersEscapeRateObservable().compute(res_g1).value
    k2 = KramersEscapeRateObservable().compute(res_g2).value
    ratio = k1 / k2
    assert abs(ratio - 2.0) < 0.25, f"Expected k(gamma=1)/k(gamma=2) ~ 2.0, got {ratio:.3f}"


def test_kramers_audit_failures_and_config_validation() -> None:
    """Verify audit catches incomplete escape / MFPT bias and validate_config rejects bad inputs."""
    solver = KramersEscape1DSolver()

    res_short = solver.run(
        {"barrier_height": 3.5, "kBT": 1.0, "gamma": 1.0, "x_target": 1.0},
        {"dt": 0.005, "max_steps": 200, "n_trajectories": 100, "record_every": 50},
        seed=3,
    )
    rep_short = solver.audit(res_short, {})
    assert not rep_short.passed

    bad = SimulationResult(
        domain="thermo",
        solver_name=solver.name,
        data={
            "first_passage_times": np.full(100, 1.0),
            "escape_fraction": np.float64(1.0),
            "exact_mfpt": np.float64(25.0),
        },
        metadata={},
    )
    rep_bad = solver.audit(bad, {})
    assert not rep_bad.passed
    assert any("mfpt_rel_error" in w for w in rep_bad.warnings)

    with pytest.raises(ValueError, match="barrier_height"):
        solver.validate_config({"barrier_height": -1.0}, {})
    with pytest.raises(ValueError, match="gamma"):
        solver.validate_config({"gamma": 0.0}, {})
    with pytest.raises(ValueError, match="x_target"):
        solver.validate_config({"x_target": 0.0}, {})


def test_kramers_escape_runner_e2e(tmp_path: Path) -> None:
    """Verify thermo_kramers_escape runs end-to-end through DefaultExperimentRunner."""
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = REPO_ROOT / "reproductions" / "thermo_kramers_escape" / "experiment.yaml"
    run = runner.run_single(spec, profile="web_preview")
    assert run.audit.passed, f"Runner audit failed: {run.audit.warnings}"
    assert "thermo.kramers_escape_rate" in run.observables
    assert run.observables["thermo.kramers_escape_rate"].value > 0.0
