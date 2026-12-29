"""Analytical and end-to-end verification tests for 2D q-state Potts Wolff solver."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from phasebench.cli import main
from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.statphys.potts_2d_wolff import (
    Potts2DWolffSolver,
    PottsOrderParameterObservable,
    PottsSpecificHeatObservable,
    exact_potts_2d_critical_energy,
    exact_potts_2d_high_t_energy,
    exact_potts_2d_tc,
    potts_transition_order,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_potts_exact_self_dual_identities() -> None:
    # Exact q=2 mapping to 2D Ising: J_Potts = 2 J_Ising => T_c(2) = 0.5 * T_c_Ising
    tc_ising = 2.0 / math.log(1.0 + math.sqrt(2.0))
    assert math.isclose(exact_potts_2d_tc(2), 0.5 * tc_ising, rel_tol=1e-12)
    assert math.isclose(exact_potts_2d_critical_energy(2), -(1.0 + 1.0 / math.sqrt(2.0)), rel_tol=1e-12)

    # Known exact self-dual critical points for q=3, 4, 8
    assert math.isclose(exact_potts_2d_tc(3), 1.0 / math.log(1.0 + math.sqrt(3.0)), rel_tol=1e-12)
    assert math.isclose(exact_potts_2d_tc(4), 1.0 / math.log(3.0), rel_tol=1e-12)
    assert math.isclose(exact_potts_2d_critical_energy(4), -1.5, rel_tol=1e-12)
    assert math.isclose(exact_potts_2d_high_t_energy(3), -2.0 / 3.0, rel_tol=1e-12)

    assert potts_transition_order(2) == "continuous"
    assert potts_transition_order(4) == "continuous"
    assert potts_transition_order(5) == "first_order"
    assert potts_transition_order(8) == "first_order"


def test_potts_q3_ordered_disordered_and_critical_energy_benchmarks() -> None:
    solver = Potts2DWolffSolver()
    obs_m = PottsOrderParameterObservable()
    obs_cv = PottsSpecificHeatObservable()

    tc3 = exact_potts_2d_tc(3)
    ec3 = exact_potts_2d_critical_energy(3)
    e_inf3 = exact_potts_2d_high_t_energy(3)

    # Low temperature (ordered phase): m -> 1, e -> -2J
    res_low = solver.run(
        {"q": 3, "J": 1.0, "kB": 1.0, "temperature": 0.45},
        {"L": 16, "n_therm": 150, "n_clusters": 400, "sample_every": 2, "init_mode": "aligned"},
        seed=11,
    )
    assert solver.audit(res_low, {"max_thermalization_drift": 0.15}).passed
    m_low = obs_m.compute(res_low, n_bootstrap=100, bootstrap_seed=1)
    assert m_low.value > 0.96
    assert float(np.mean(res_low.data["energies"])) < -1.96

    # Critical temperature T = T_c(3): matches exact self-dual critical energy e_c(3) = -(1 + 1/sqrt(3))
    res_crit = solver.run(
        {"q": 3, "J": 1.0, "kB": 1.0, "temperature": tc3},
        {"L": 24, "n_therm": 400, "n_clusters": 1600, "sample_every": 2, "init_mode": "aligned"},
        seed=12,
    )
    assert solver.audit(res_crit, {"max_thermalization_drift": 0.15}).passed
    e_crit_mc = float(np.mean(res_crit.data["energies"]))
    assert abs(e_crit_mc - ec3) < 0.04, f"e_crit_mc={e_crit_mc:.4f}, exact={ec3:.4f}"
    cv_crit = obs_cv.compute(res_crit, n_bootstrap=100, bootstrap_seed=2)
    assert cv_crit.value > 1.0

    # Very high temperature (disordered phase): m small, e -> -2J/q
    res_high = solver.run(
        {"q": 3, "J": 1.0, "kB": 1.0, "temperature": 8.0},
        {"L": 16, "n_therm": 200, "n_clusters": 800, "sample_every": 2, "init_mode": "random"},
        seed=13,
    )
    assert solver.audit(res_high, {"max_thermalization_drift": 0.15}).passed
    m_high = obs_m.compute(res_high, n_bootstrap=100, bootstrap_seed=3)
    assert m_high.value < 0.12
    assert abs(float(np.mean(res_high.data["energies"])) - e_inf3) < 0.08


def test_potts_q2_matches_ising_exact_critical_energy() -> None:
    solver = Potts2DWolffSolver()
    tc2 = exact_potts_2d_tc(2)
    ec2 = exact_potts_2d_critical_energy(2)

    res = solver.run(
        {"q": 2, "J": 1.0, "kB": 1.0, "temperature": tc2},
        {"L": 24, "n_therm": 350, "n_clusters": 1400, "sample_every": 2, "init_mode": "aligned"},
        seed=21,
    )
    assert solver.audit(res, {"max_thermalization_drift": 0.15}).passed
    e_mc = float(np.mean(res.data["energies"]))
    assert abs(e_mc - ec2) < 0.035, f"q=2 e_mc={e_mc:.4f}, exact={ec2:.4f}"


def test_potts_q8_first_order_sharp_transition_across_tc() -> None:
    solver = Potts2DWolffSolver()
    obs_m = PottsOrderParameterObservable()
    tc8 = exact_potts_2d_tc(8)

    # Just below vs just above T_c(8) ~ 0.7449: strong discontinuous jump in both m and energy
    res_below = solver.run(
        {"q": 8, "J": 1.0, "kB": 1.0, "temperature": tc8 * 0.90},
        {"L": 16, "n_therm": 250, "n_clusters": 600, "sample_every": 2, "init_mode": "aligned"},
        seed=31,
    )
    res_above = solver.run(
        {"q": 8, "J": 1.0, "kB": 1.0, "temperature": tc8 * 1.10},
        {"L": 16, "n_therm": 250, "n_clusters": 600, "sample_every": 2, "init_mode": "random"},
        seed=32,
    )
    assert solver.audit(res_below, {"max_thermalization_drift": 0.15}).passed
    assert solver.audit(res_above, {"max_thermalization_drift": 0.15}).passed

    m_below = obs_m.compute(res_below, n_bootstrap=80, bootstrap_seed=4).value
    m_above = obs_m.compute(res_above, n_bootstrap=80, bootstrap_seed=4).value
    e_below = float(np.mean(res_below.data["energies"]))
    e_above = float(np.mean(res_above.data["energies"]))

    assert m_below > 0.85
    assert m_above < 0.15
    assert (e_above - e_below) > 0.65


def test_potts_determinism_validation_and_audit_failure() -> None:
    solver = Potts2DWolffSolver()
    physics = {"q": 3, "J": 1.0, "kB": 1.0, "temperature": 1.0}
    grid = {"L": 10, "n_therm": 40, "n_clusters": 120, "sample_every": 2, "init_mode": "random"}

    r1 = solver.run(physics, grid, seed=99)
    r2 = solver.run(physics, grid, seed=99)
    assert np.array_equal(r1.data["final_spins"], r2.data["final_spins"])
    assert np.allclose(r1.data["energies"], r2.data["energies"])

    # Invalid configs
    with pytest.raises(ValueError, match="q must be"):
        solver.validate_config({"q": 1}, grid)
    with pytest.raises(ValueError, match="J must be positive"):
        solver.validate_config({"q": 3, "J": -1.0}, grid)
    with pytest.raises(ValueError, match="L must be"):
        solver.validate_config(physics, {"L": 2})

    # Audit failure on corrupted energy bound
    r1.data["energies"][0] = -2.5
    bad_report = solver.audit(r1, {"max_thermalization_drift": 0.15})
    assert not bad_report.passed
    assert bad_report.residuals["energy_bound_violation"] > 0.4


def test_potts_reproduction_runner_and_cli_e2e(tmp_path: Path, capsys) -> None:
    spec_path = REPO_ROOT / "reproductions" / "statphys_potts_2d_wolff" / "experiment.yaml"

    rc_val = main(["validate", str(spec_path)])
    assert rc_val == 0
    assert "VALID:" in capsys.readouterr().out

    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    artifact = runner.run_single(spec_path, profile="web_preview")
    assert artifact.audit.passed
    assert "statphys.potts_order_parameter" in artifact.observables
    assert "statphys.potts_specific_heat" in artifact.observables
    assert "statphys.binder_cumulant" in artifact.observables

    rc_run = main(
        [
            "run",
            str(spec_path),
            "--profile",
            "web_preview",
            "--runs-dir",
            str(tmp_path / "cli_runs"),
        ]
    )
    out = capsys.readouterr().out
    assert rc_run == 0, out
    assert "[PASS]" in out
