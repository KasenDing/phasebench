"""Analytical benchmark tests for 1D Brownian Maxwell's demon (Sagawa-Ueda 2010)."""

from __future__ import annotations

import math
from pathlib import Path

from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.thermo.maxwell_demon_1d import (
    DemonExtractedWorkObservable,
    DemonInfoEfficiencyObservable,
    DemonMutualInfoObservable,
    MaxwellDemon1DSolver,
    sagawa_ueda_exact_efficacy,
    sagawa_ueda_exact_gje,
    sagawa_ueda_exact_mutual_info,
    sagawa_ueda_exact_work,
    sagawa_ueda_optimal_shift,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_sagawa_ueda_exact_analytical_identities() -> None:
    """Verify exact closed-form limits: error-free Szilard bit, blind measurement, and optimal shift."""
    assert abs(sagawa_ueda_exact_mutual_info(0.0) - math.log(2.0)) < 1e-14
    assert abs(sagawa_ueda_exact_mutual_info(0.5)) < 1e-14

    dl_opt = sagawa_ueda_optimal_shift(stiffness=1.0, temperature=1.0, error_rate=0.0)
    assert abs(dl_opt - math.sqrt(2.0 / math.pi)) < 1e-14

    w_opt = sagawa_ueda_exact_work(1.0, 1.0, dl_opt, 0.0)
    assert abs(w_opt - 1.0 / math.pi) < 1e-14
    assert w_opt < math.log(2.0)

    # Efficacy at blind measurement (eps=0.5) or zero shift (dl=0) is identically 1
    assert abs(sagawa_ueda_exact_efficacy(1.0, 1.0, 0.8, 0.5) - 1.0) < 1e-14
    assert abs(sagawa_ueda_exact_efficacy(1.0, 1.0, 0.0, 0.0) - 1.0) < 1e-14
    assert sagawa_ueda_exact_efficacy(1.0, 1.0, 1.0, 0.0) > 1.5


def test_maxwell_demon_error_free_optimal_extraction_and_gje() -> None:
    """Error-free (eps=0) optimal shift achieves <W_ext> = T/pi while obeying <e^{-beta W - I}> = 1."""
    k, t, eps = 1.0, 1.0, 0.0
    dl_opt = sagawa_ueda_optimal_shift(k, t, eps)
    solver = MaxwellDemon1DSolver()
    res = solver.run(
        {"stiffness": k, "temperature": t, "trap_shift": dl_opt, "error_rate": eps, "gamma": 1.0},
        {"n_trajectories": 25000, "n_relax_steps": 60, "dt": 0.05},
        seed=7,
    )
    audit = solver.audit(
        res,
        {
            "sagawa_ueda_gje_error": 0.03,
            "second_law_info_violation": 0.0,
            "mutual_info_error": 1e-12,
            "relaxation_equipartition_error": 0.05,
        },
    )
    assert audit.passed, f"Audit failed: {audit.warnings}"

    w_obs = DemonExtractedWorkObservable().compute(res)
    mi_obs = DemonMutualInfoObservable().compute(res)
    eff_obs = DemonInfoEfficiencyObservable().compute(res)

    assert abs(w_obs.value - 1.0 / math.pi) < 0.02
    assert abs(mi_obs.value - math.log(2.0)) < 1e-12
    assert abs(eff_obs.value - 1.0 / (math.pi * math.log(2.0))) < 0.03
    # Naive Jarzynski average strictly exceeds 1 (demon signature)
    assert float(res.data["efficacy_sim"]) > 1.45
    assert abs(float(res.data["efficacy_sim"]) - float(res.data["efficacy_exact"])) < 0.04
    # At eps=0, exact absolute-irreversibility GJE equals 1 - lambda_S = Phi(dl_opt / sigma)
    gje_ex = sagawa_ueda_exact_gje(k, t, dl_opt, 0.0)
    assert 0.75 < gje_ex < 0.82
    assert abs(float(res.data["gje_sim"]) - gje_ex) < 0.03


def test_maxwell_demon_noisy_measurement_restores_gje_across_errors() -> None:
    """With noisy measurement (eps=0.15), naive Jarzynski > 1 while Sagawa-Ueda GJE = 1."""
    solver = MaxwellDemon1DSolver()
    res = solver.run(
        {"stiffness": 1.0, "temperature": 1.0, "trap_shift": 0.6, "error_rate": 0.15, "gamma": 1.0},
        {"n_trajectories": 25000, "n_relax_steps": 50, "dt": 0.05},
        seed=13,
    )
    audit = solver.audit(
        res,
        {
            "sagawa_ueda_gje_error": 0.03,
            "second_law_info_violation": 0.0,
            "mutual_info_error": 0.02,
            "relaxation_equipartition_error": 0.05,
        },
    )
    assert audit.passed, f"Audit failed: {audit.warnings}"
    assert float(res.data["efficacy_sim"]) > 1.2
    assert abs(float(res.data["gje_sim"]) - 1.0) < 0.03
    assert abs(float(res.data["work_mean"]) - float(res.data["exact_work"])) < 0.02


def test_maxwell_demon_blind_measurement_recovers_standard_second_law_and_jarzynski() -> None:
    """At eps=0.5 (zero mutual info), <W_ext> = -0.5 k dl^2 < 0 and naive Jarzynski = 1."""
    solver = MaxwellDemon1DSolver()
    res = solver.run(
        {"stiffness": 1.0, "temperature": 1.0, "trap_shift": 0.7, "error_rate": 0.5, "gamma": 1.0},
        {"n_trajectories": 25000, "n_relax_steps": 50, "dt": 0.05},
        seed=19,
    )
    assert abs(float(res.data["mutual_info_mean"])) < 1e-12
    assert float(res.data["work_mean"]) < -0.20
    assert abs(float(res.data["work_mean"]) - (-0.5 * 0.7**2)) < 0.02
    assert abs(float(res.data["efficacy_sim"]) - 1.0) < 0.04


def test_maxwell_demon_over_shift_dissipates_net_work_despite_information() -> None:
    """Excessive trap shift dl > 2*dl* yields negative extracted work even with eps=0."""
    solver = MaxwellDemon1DSolver()
    res = solver.run(
        {"stiffness": 1.0, "temperature": 1.0, "trap_shift": 2.0, "error_rate": 0.0, "gamma": 1.0},
        {"n_trajectories": 15000, "n_relax_steps": 50, "dt": 0.05},
        seed=29,
    )
    assert float(res.data["work_mean"]) < 0.0
    assert abs(float(res.data["work_mean"]) - float(res.data["exact_work"])) < 0.04


def test_maxwell_demon_runner_reproduction_end_to_end(tmp_path: Path) -> None:
    """Reference reproduction validates, runs, passes all audits, and emits 3 observables."""
    spec_path = REPO_ROOT / "reproductions" / "thermo_maxwell_demon_1d" / "experiment.yaml"
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    artifact = runner.run_single(spec_path, profile="web_preview")
    assert artifact.audit.passed, f"Maxwell demon audit failed: {artifact.audit.warnings}"
    assert set(artifact.observables.keys()) == {
        "thermo.demon_extracted_work",
        "thermo.demon_mutual_info",
        "thermo.demon_info_efficiency",
    }
