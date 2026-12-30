"""Analytical and end-to-end benchmarks for the 1D driven Brownian ring (TUR)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.special import i0

from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.thermo.tur_ring_1d import (
    TUREffectiveDiffusivityObservable,
    TUREntropyProductionObservable,
    TURProductObservable,
    TURRing1DSolver,
    critical_tilt_force,
    solve_exact_tur_ring,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_flat_ring_saturates_barato_seifert_tur_bound() -> None:
    """For U0 = 0 (constant drift-diffusion), exact TUR product is identically Q = 2."""
    exact = solve_exact_tur_ring(u0=0.0, force=5.0, temperature=1.5, gamma=2.0, period=1.0)
    assert exact["v_exact"] == pytest.approx(2.5, rel=1e-12)
    assert exact["d_eff_exact"] == pytest.approx(0.75, rel=1e-12)
    assert exact["d_eff_ratio_exact"] == pytest.approx(1.0, rel=1e-12)
    assert exact["entropy_production_exact"] == pytest.approx(5.0 * 2.5 / 1.5, rel=1e-12)
    assert exact["tur_product_exact"] == pytest.approx(2.0, rel=1e-12)


def test_lifson_jackson_linear_response_and_einstein_relation() -> None:
    """In the F -> 0 limit, D_eff matches Lifson-Jackson D0 / I_0(U0/(2T))^2 and Q -> 2."""
    u0 = 4.0
    temp = 1.0
    gamma = 1.0
    d0 = temp / gamma
    d_lj = d0 / float(i0(u0 / (2.0 * temp)) ** 2)

    exact = solve_exact_tur_ring(u0=u0, force=1e-3, temperature=temp, gamma=gamma, period=1.0)
    assert exact["d_eff_exact"] == pytest.approx(d_lj, rel=1e-4)
    # Einstein relation: mu_eff = v / F -> D_eff / T => Q = 2 * D_eff * F / (v * T) -> 2
    assert exact["tur_product_exact"] == pytest.approx(2.0, abs=1e-3)
    assert exact["tur_product_exact"] >= 2.0 - 1e-10


def test_giant_diffusion_enhancement_and_nonmonotonic_tur_peak_near_fc() -> None:
    """Sweeping force across F_c = pi * U0 / L yields giant diffusion D_eff > D0 and Q > 2 peak."""
    u0 = 4.0
    temp = 1.0
    period = 1.0
    f_c = critical_tilt_force(u0, period)
    assert f_c == pytest.approx(4.0 * math.pi, rel=1e-12)

    forces = np.array([1.0, 6.0, 10.0, f_c, 15.0, 25.0, 60.0], dtype=np.float64)
    d_ratios = []
    q_vals = []
    for f in forces:
        res = solve_exact_tur_ring(u0=u0, force=float(f), temperature=temp, gamma=1.0, period=period)
        d_ratios.append(res["d_eff_ratio_exact"])
        q_vals.append(res["tur_product_exact"])

    d_arr = np.asarray(d_ratios)
    q_arr = np.asarray(q_vals)

    # Universal Barato-Seifert bound Q >= 2 across all driving forces
    assert np.all(q_arr >= 2.0 - 1e-10)
    # Giant acceleration of free diffusion near critical tilt F_c
    assert float(np.max(d_arr)) > 1.5
    # Interior peak in Q(F) near depinning, returning toward 2 at low and high drive
    idx_q_peak = int(np.argmax(q_arr))
    assert 0 < idx_q_peak < len(forces) - 1
    assert q_arr[idx_q_peak] > 3.0
    assert q_arr[0] < q_arr[idx_q_peak]
    assert q_arr[-1] < 2.2


def test_langevin_ensemble_matches_reimann_theory_and_audits() -> None:
    """Heun Langevin ensemble reproduces exact v, D_eff, sigma_dot, and Q near critical tilt."""
    solver = TURRing1DSolver()
    f_c = critical_tilt_force(4.0, 1.0)
    physics_cfg = {
        "U0": 4.0,
        "force": f_c,
        "T": 1.0,
        "gamma": 1.0,
        "L": 1.0,
    }
    grid_cfg = {
        "dt": 0.002,
        "warmup_steps": 500,
        "measure_steps": 2500,
        "n_trajectories": 1200,
    }
    result = solver.run(physics_cfg, grid_cfg, seed=123)
    audit = solver.audit(result, {})
    assert audit.passed, f"Audit failed: {audit.warnings}"
    assert audit.residuals["second_law_violation"] == 0.0
    assert audit.residuals["tur_bound_violation"] == 0.0

    q_obs = TURProductObservable().compute(result)
    d_obs = TUREffectiveDiffusivityObservable().compute(result)
    s_obs = TUREntropyProductionObservable().compute(result)

    assert q_obs.value == pytest.approx(result.metadata["tur_product_exact"], rel=0.12)
    assert d_obs.value == pytest.approx(result.metadata["d_eff_ratio_exact"], rel=0.12)
    assert s_obs.value == pytest.approx(result.metadata["entropy_production_exact"], rel=0.06)
    assert q_obs.value >= 2.0
    assert d_obs.value > 1.5
    assert q_obs.stderr > 0.0
    assert q_obs.latex_macro == r"\TURProduct"
    assert d_obs.latex_macro == r"\TURDiffusivityRatio"
    assert s_obs.latex_macro == r"\TUREntropyProd"


def test_tur_ring_validation_rejects_invalid_configs() -> None:
    """Negative U0, non-positive force/T/gamma/L, or invalid grid params raise ValueError."""
    solver = TURRing1DSolver()
    with pytest.raises(ValueError, match="U0"):
        solver.validate_config({"U0": -1.0}, {})
    with pytest.raises(ValueError, match="force"):
        solver.validate_config({"force": 0.0}, {})
    with pytest.raises(ValueError, match="T"):
        solver.validate_config({"T": -0.5}, {})
    with pytest.raises(ValueError, match="dt"):
        solver.validate_config({}, {"dt": 0.0})


def test_tur_ring_reproduction_end_to_end(tmp_path: Path) -> None:
    """Standard reproduction experiment.yaml validates and passes end-to-end runner audit."""
    spec_path = REPO_ROOT / "reproductions" / "thermo_tur_ring_1d" / "experiment.yaml"
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    artifact = runner.run_single(spec_path, profile="web_preview")
    assert artifact.audit.passed, f"Audit failed: {artifact.audit.warnings}"
    assert "thermo.tur_product" in artifact.observables
    assert "thermo.tur_effective_diffusivity" in artifact.observables
    assert "thermo.tur_entropy_production" in artifact.observables
    assert artifact.observables["thermo.tur_product"].value >= 2.0
    assert artifact.observables["thermo.tur_effective_diffusivity"].value > 1.5
    assert artifact.observables["thermo.tur_entropy_production"].value > 0.0
