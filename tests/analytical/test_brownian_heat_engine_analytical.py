"""Analytical and end-to-end benchmarks for the 1D Brownian stochastic heat engine."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.thermo.brownian_heat_engine import (
    BrownianHeatEngine1DSolver,
    HeatEngineEfficiencyObservable,
    HeatEngineEntropyProductionObservable,
    HeatEnginePowerObservable,
    carnot_efficiency,
    curzon_ahlborn_efficiency,
    quasistatic_efficiency,
    schmiedl_seifert_emp,
    solve_exact_periodic_moments,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_carnot_quasistatic_limit_and_zero_entropy_production() -> None:
    """In the quasistatic limit (tau -> inf), Carnot cycle approaches eta_C and dS_tot -> 0."""
    t_hot, t_cold = 3.0, 1.0
    k_max, k_min = 6.0, 2.0
    eta_c = carnot_efficiency(t_hot, t_cold)
    assert eta_c == pytest.approx(2.0 / 3.0, rel=1e-12)

    exact = solve_exact_periodic_moments(
        t_hot=t_hot,
        t_cold=t_cold,
        k_max=k_max,
        k_min=k_min,
        gamma=1.0,
        cycle_period=200.0,
        steps_per_stroke=400,
        protocol="carnot",
    )
    w_qs = 0.5 * (t_hot - t_cold) * math.log(k_max / k_min)
    assert exact["work_out_exact"] == pytest.approx(w_qs, rel=0.02)
    assert exact["efficiency_exact"] == pytest.approx(eta_c, rel=0.02)
    assert exact["efficiency_exact"] <= eta_c + 1e-12
    assert exact["entropy_prod_cycle_exact"] >= 0.0
    assert exact["entropy_prod_rate_exact"] < 1e-4


def test_stirling_quasistatic_exact_efficiency() -> None:
    """Quasistatic Stirling cycle without regenerator matches eta_C / (1 + eta_C / ln(r))."""
    t_hot, t_cold = 3.0, 1.0
    k_max, k_min = 6.0, 2.0
    eta_stirling_qs = quasistatic_efficiency(t_hot, t_cold, k_max, k_min, protocol="stirling")
    eta_c = carnot_efficiency(t_hot, t_cold)
    assert eta_stirling_qs < eta_c

    exact = solve_exact_periodic_moments(
        t_hot=t_hot,
        t_cold=t_cold,
        k_max=k_max,
        k_min=k_min,
        gamma=1.0,
        cycle_period=200.0,
        steps_per_stroke=400,
        protocol="stirling",
    )
    assert exact["efficiency_exact"] == pytest.approx(eta_stirling_qs, rel=0.02)
    assert exact["entropy_prod_cycle_exact"] > 0.0  # irreversible isochoric thermalization


def test_maximum_power_efficiency_tracks_curzon_ahlborn_and_schmiedl_seifert() -> None:
    """Sweeping cycle_period exhibits a unique power peak matching EMP benchmarks across regimes."""
    # 1. Small-DeltaT linear-response regime: eta_EMP closely matches eta_CA and eta_SS (~eta_C/2)
    t_hot_lr, t_cold_lr = 1.25, 1.0
    eta_ca_lr = curzon_ahlborn_efficiency(t_hot_lr, t_cold_lr)
    eta_ss_lr = schmiedl_seifert_emp(t_hot_lr, t_cold_lr)
    periods_lr = np.geomspace(0.2, 25.0, 45)
    powers_lr = []
    effs_lr = []
    for tau in periods_lr:
        res = solve_exact_periodic_moments(
            t_hot=t_hot_lr,
            t_cold=t_cold_lr,
            k_max=6.0,
            k_min=2.0,
            gamma=1.0,
            cycle_period=float(tau),
            steps_per_stroke=200,
            protocol="carnot",
        )
        powers_lr.append(res["power_exact"])
        effs_lr.append(res["efficiency_exact"])
    idx_lr = int(np.argmax(powers_lr))
    assert 0 < idx_lr < len(periods_lr) - 1
    assert powers_lr[idx_lr] > 0.0
    assert abs(effs_lr[idx_lr] - eta_ca_lr) < 0.025
    assert abs(effs_lr[idx_lr] - eta_ss_lr) < 0.025

    # 2. Strong-driving regime (T_h / T_c = 3): interior power peak, eta_C/2 < eta_EMP < eta_C, dS_tot >= 0
    t_hot, t_cold = 3.0, 1.0
    eta_c = carnot_efficiency(t_hot, t_cold)
    eta_ca = curzon_ahlborn_efficiency(t_hot, t_cold)
    eta_ss = schmiedl_seifert_emp(t_hot, t_cold)
    assert 0.0 < eta_ss < eta_ca < eta_c

    periods = np.geomspace(0.15, 25.0, 45)
    powers = []
    effs = []
    sdots = []
    for tau in periods:
        res = solve_exact_periodic_moments(
            t_hot=t_hot,
            t_cold=t_cold,
            k_max=6.0,
            k_min=2.0,
            gamma=1.0,
            cycle_period=float(tau),
            steps_per_stroke=200,
            protocol="carnot",
        )
        powers.append(res["power_exact"])
        effs.append(res["efficiency_exact"])
        sdots.append(res["entropy_prod_rate_exact"])

    powers_arr = np.asarray(powers)
    effs_arr = np.asarray(effs)
    sdots_arr = np.asarray(sdots)

    idx_max = int(np.argmax(powers_arr))
    assert 0 < idx_max < len(periods) - 1
    assert powers_arr[idx_max] > 0.0
    eta_at_pmax = float(effs_arr[idx_max])
    assert 0.5 * eta_c < eta_at_pmax < eta_c
    assert np.all(sdots_arr >= 0.0)


def test_langevin_ensemble_matches_exact_moments_and_first_law() -> None:
    """Stochastic OU ensemble reproduces exact power, efficiency, entropy production, and First Law."""
    solver = BrownianHeatEngine1DSolver()
    physics_cfg = {
        "T_hot": 3.0,
        "T_cold": 1.0,
        "k_max": 6.0,
        "k_min": 2.0,
        "gamma": 1.0,
        "cycle_period": 2.0,
        "protocol": "carnot",
    }
    grid_cfg = {
        "steps_per_stroke": 80,
        "warmup_cycles": 4,
        "measure_cycles": 25,
        "n_trajectories": 600,
    }
    result = solver.run(physics_cfg, grid_cfg, seed=123)
    audit = solver.audit(result, {})
    assert audit.passed, f"Audit failed: {audit.warnings}"
    assert audit.residuals["first_law_residual"] < 1e-12
    assert audit.residuals["second_law_violation"] == 0.0

    p_obs = HeatEnginePowerObservable().compute(result)
    eta_obs = HeatEngineEfficiencyObservable().compute(result)
    sdot_obs = HeatEngineEntropyProductionObservable().compute(result)

    assert p_obs.value == pytest.approx(result.metadata["power_exact"], rel=0.08)
    assert eta_obs.value == pytest.approx(result.metadata["efficiency_exact"], rel=0.08)
    assert sdot_obs.value == pytest.approx(result.metadata["entropy_prod_rate_exact"], rel=0.12)
    assert eta_obs.stderr > 0.0
    assert sdot_obs.value > 0.0
    assert p_obs.latex_macro == r"\EnginePower"
    assert eta_obs.latex_macro == r"\EngineEfficiency"
    assert sdot_obs.latex_macro == r"\EngineEntropyProd"


def test_brownian_heat_engine_validation_rejects_invalid_configs() -> None:
    """Invalid temperatures, stiffnesses, or protocol names raise ValueError."""
    solver = BrownianHeatEngine1DSolver()
    with pytest.raises(ValueError, match="T_hot"):
        solver.validate_config({"T_hot": 1.0, "T_cold": 2.0}, {})
    with pytest.raises(ValueError, match="k_max"):
        solver.validate_config({"k_max": 1.0, "k_min": 2.0}, {})
    with pytest.raises(ValueError, match="protocol"):
        solver.validate_config({"protocol": "otto"}, {})


def test_brownian_heat_engine_reproduction_end_to_end(tmp_path: Path) -> None:
    """Standard reproduction experiment.yaml validates and passes end-to-end runner audit."""
    spec_path = REPO_ROOT / "reproductions" / "thermo_brownian_heat_engine" / "experiment.yaml"
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    artifact = runner.run_single(spec_path, profile="web_preview")
    assert artifact.audit.passed, f"Audit failed: {artifact.audit.warnings}"
    assert "thermo.heat_engine_power" in artifact.observables
    assert "thermo.heat_engine_efficiency" in artifact.observables
    assert "thermo.heat_engine_entropy_production" in artifact.observables
    assert artifact.observables["thermo.heat_engine_power"].value > 0.0
    assert 0.0 < artifact.observables["thermo.heat_engine_efficiency"].value < carnot_efficiency(3.0, 1.0)
    assert artifact.observables["thermo.heat_engine_entropy_production"].value > 0.0
