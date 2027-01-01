"""Analytical & universality-class benchmarks for statphys.directed_percolation_1d."""

from __future__ import annotations

from pathlib import Path

import pytest

from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.statphys.directed_percolation_1d import (
    DP_1D_BOND_PC,
    DP_1D_DELTA,
    DPDecayExponentObservable,
    DPStationaryDensityObservable,
    DPSurvivalProbObservable,
    DirectedPercolation1DSolver,
    exact_dp_mean_field_density,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_dp_exact_deterministic_limits_p0_and_p1() -> None:
    """At p = 0 the absorbing state is reached in 1 step; at p = 1 the lattice stays 100% active."""
    solver = DirectedPercolation1DSolver()

    res_zero = solver.run(
        {"mode": "bond", "p": 0.0},
        {"L": 32, "n_steps": 30, "n_runs": 8, "n_seed_runs": 8},
        seed=7,
    )
    assert solver.audit(res_zero, {}).passed
    assert DPStationaryDensityObservable().compute(res_zero).value == pytest.approx(0.0, abs=1e-15)
    assert DPSurvivalProbObservable().compute(res_zero).value == pytest.approx(0.0, abs=1e-15)

    res_one = solver.run(
        {"mode": "bond", "p": 1.0},
        {"L": 32, "n_steps": 30, "n_runs": 8, "n_seed_runs": 8},
        seed=7,
    )
    assert solver.audit(res_one, {}).passed
    assert DPStationaryDensityObservable().compute(res_one).value == pytest.approx(1.0, abs=1e-15)
    assert DPSurvivalProbObservable().compute(res_one).value == pytest.approx(1.0, abs=1e-15)


def test_dp_subcritical_critical_supercritical_regimes() -> None:
    """Verify absorbing phase (p < p_c), critical power-law decay (p = p_c), and active phase (p > p_c)."""
    solver = DirectedPercolation1DSolver()

    # Subcritical: collapses to absorbing state
    res_sub = solver.run(
        {"mode": "bond", "p": 0.52},
        {"L": 128, "n_steps": 140, "n_runs": 24, "n_seed_runs": 48},
        seed=11,
    )
    assert solver.audit(res_sub, {}).passed
    assert DPStationaryDensityObservable().compute(res_sub).value < 0.02
    assert DPSurvivalProbObservable().compute(res_sub).value < 0.05

    # Critical bond DP: p = p_c = 0.644700185 -> power-law decay exponent delta ~ 0.1595
    res_crit = solver.run(
        {"mode": "bond", "p": DP_1D_BOND_PC},
        {"L": 256, "n_steps": 220, "n_runs": 48, "n_seed_runs": 96, "fit_t_min": 15, "fit_t_max": 220},
        seed=19,
    )
    assert solver.audit(res_crit, {}).passed
    delta_est = DPDecayExponentObservable().compute(res_crit).value
    assert abs(delta_est - DP_1D_DELTA) < 0.06, f"Critical delta_eff={delta_est:.4f} far from {DP_1D_DELTA}"

    # Supercritical: sustained active density strictly below mean-field upper bound
    p_sup = 0.78
    res_sup = solver.run(
        {"mode": "bond", "p": p_sup},
        {"L": 128, "n_steps": 140, "n_runs": 24, "n_seed_runs": 48},
        seed=23,
    )
    assert solver.audit(res_sup, {}).passed
    rho_sup = DPStationaryDensityObservable().compute(res_sup).value
    assert 0.45 < rho_sup < exact_dp_mean_field_density(p_sup, mode="bond")
    assert DPSurvivalProbObservable().compute(res_sup).value > 0.40


def test_dp_site_mode_and_mean_field_formula() -> None:
    """Verify site-DP mode executes cleanly and obeys exact mean-field bounds."""
    assert exact_dp_mean_field_density(0.4, mode="bond") == 0.0
    assert exact_dp_mean_field_density(0.5, mode="site") == 0.0
    assert exact_dp_mean_field_density(0.8, mode="site") == pytest.approx(0.75)

    solver = DirectedPercolation1DSolver()
    res = solver.run(
        {"mode": "site", "p": 0.80},
        {"L": 96, "n_steps": 100, "n_runs": 16, "n_seed_runs": 32},
        seed=31,
    )
    assert solver.audit(res, {}).passed
    assert DPStationaryDensityObservable().compute(res).value > 0.35


def test_dp_reproduction_yaml_runner_end_to_end(tmp_path: Path) -> None:
    """Reference reproduction experiment.yaml validates and executes cleanly via DefaultExperimentRunner."""
    spec_path = REPO_ROOT / "reproductions" / "statphys_directed_percolation_1d" / "experiment.yaml"
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    run = runner.run_single(spec_path, profile="web_preview")
    assert run.audit.passed
    assert 0.05 < run.observables["statphys.dp_stationary_density"].value < 0.70
    assert 0.05 < run.observables["statphys.dp_decay_exponent"].value < 0.30
    assert 0.0 <= run.observables["statphys.dp_survival_prob"].value <= 1.0
