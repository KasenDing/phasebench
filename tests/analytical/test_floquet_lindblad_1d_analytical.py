"""Analytical and end-to-end tests for quantum.floquet_lindblad_1d."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.quantum.floquet_lindblad_1d import (
    FIRST_BESSEL_J0_ZERO,
    FloquetLiouvillianGapObservable,
    FloquetLindblad1DSolver,
    FloquetNESSCurrentObservable,
    FloquetNESSPurityObservable,
    exact_dimer_hf_floquet_ness,
    exact_dimer_static_ness,
)


def test_static_dimer_matches_closed_form_ness() -> None:
    """Static (F0 = 0) N = 2 NESS must match exact analytical populations, current, and purity."""
    solver = FloquetLindblad1DSolver()
    physics = {
        "J": 1.0,
        "F0": 0.0,
        "omega": 8.0,
        "gamma_phi": 0.3,
        "gamma_L": 0.5,
        "gamma_R": 0.1,
        "hbar": 1.0,
    }
    grid = {"N": 2, "n_steps_per_period": 24, "n_periods": 30}
    res = solver.run(physics, grid, seed=42)
    audit = solver.audit(res, {})
    assert audit.passed, f"Audit failed: {audit.warnings}"

    exact = exact_dimer_static_ness(
        J=physics["J"],
        gamma_phi=physics["gamma_phi"],
        gamma_L=physics["gamma_L"],
        gamma_R=physics["gamma_R"],
        hbar=physics["hbar"],
    )
    pops = res.data["ness_populations"]
    assert math.isclose(float(pops[0]), exact["p0"], abs_tol=1.0e-11)
    assert math.isclose(float(pops[1]), exact["p1"], abs_tol=1.0e-11)
    assert math.isclose(float(res.data["rho_ss_imag"][0, 1]), exact["coherence_im"], abs_tol=1.0e-11)
    assert math.isclose(float(res.data["ness_current"]), exact["current"], abs_tol=1.0e-11)
    assert math.isclose(float(res.data["ness_bulk_current"]), exact["current"], abs_tol=1.0e-11)
    assert math.isclose(float(res.data["ness_purity"]), exact["purity"], abs_tol=1.0e-11)


def test_high_frequency_cdt_suppresses_current_at_bessel_zero() -> None:
    """At high omega and F0/(hbar*omega) = j_{0,1}, CDT collapses NESS current to ~0 and rho_ss -> |0><0|."""
    solver = FloquetLindblad1DSolver()
    omega = 20.0
    f0_cdt = FIRST_BESSEL_J0_ZERO * omega
    physics_base = {
        "J": 1.0,
        "omega": omega,
        "gamma_phi": 0.2,
        "gamma_L": 0.4,
        "gamma_R": 0.0,
        "hbar": 1.0,
    }
    grid = {"N": 2, "n_steps_per_period": 48, "n_periods": 20}

    res_static = solver.run({**physics_base, "F0": 0.0}, grid, seed=1)
    res_mid = solver.run({**physics_base, "F0": 1.2 * omega}, grid, seed=1)
    res_cdt = solver.run({**physics_base, "F0": f0_cdt}, grid, seed=1)

    for res in (res_static, res_mid, res_cdt):
        assert solver.audit(res, {}).passed

    hf_mid = exact_dimer_hf_floquet_ness(
        J=1.0,
        F0=1.2 * omega,
        omega=omega,
        gamma_phi=0.2,
        gamma_L=0.4,
        gamma_R=0.0,
    )
    assert math.isclose(float(res_mid.data["ness_current"]), hf_mid["current"], rel_tol=3.0e-2)
    assert math.isclose(float(res_mid.data["ness_purity"]), hf_mid["purity"], rel_tol=3.0e-2)

    # Coherent destruction of tunneling at first Bessel zero
    assert float(res_cdt.data["ness_current"]) < 1.0e-2 * float(res_static.data["ness_current"])
    assert float(res_cdt.data["ness_populations"][0]) > 0.99
    assert float(res_cdt.data["ness_purity"]) > 0.985


def test_detailed_balance_symmetric_boundaries_yield_maximally_mixed_ness() -> None:
    """When gamma_L == gamma_R > 0, rho_ss = I_N / N with zero current for any AC drive."""
    solver = FloquetLindblad1DSolver()
    n_sites = 5
    physics = {
        "J": 1.0,
        "F0": 11.5,
        "omega": 7.0,
        "gamma_phi": 0.25,
        "gamma_L": 0.35,
        "gamma_R": 0.35,
        "hbar": 1.0,
    }
    grid = {"N": n_sites, "n_steps_per_period": 24, "n_periods": 20}
    res = solver.run(physics, grid, seed=7)
    assert solver.audit(res, {}).passed

    rho_ss = res.data["rho_ss_real"] + 1j * res.data["rho_ss_imag"]
    expected = np.eye(n_sites, dtype=np.complex128) / float(n_sites)
    assert np.allclose(rho_ss, expected, atol=1.0e-11)
    assert abs(float(res.data["ness_current"])) < 1.0e-12
    assert math.isclose(float(res.data["ness_purity"]), 1.0 / n_sites, abs_tol=1.0e-11)


def test_period_averaged_current_continuity_and_liouvillian_relaxation() -> None:
    """Period-averaged bulk and boundary currents agree, and relaxation decays at rate >= Delta_L."""
    solver = FloquetLindblad1DSolver()
    physics = {
        "J": 1.0,
        "F0": 10.0,
        "omega": 8.0,
        "gamma_phi": 0.2,
        "gamma_L": 0.4,
        "gamma_R": 0.0,
        "hbar": 1.0,
    }
    grid = {"N": 4, "n_steps_per_period": 32, "n_periods": 80}
    res = solver.run(physics, grid, seed=42)
    assert solver.audit(res, {}).passed

    # Charge conservation over a period: average boundary current matches average bulk bond current
    assert math.isclose(
        float(res.data["ness_current"]),
        float(res.data["ness_bulk_current"]),
        rel_tol=2.0e-2,
        abs_tol=1.0e-3,
    )

    gap = float(res.data["liouvillian_gap"])
    assert gap > 0.0

    # Stroboscopic trace distance from |0><0| to rho_ss decays monotonically to ~0
    td = np.asarray(res.data["trace_distance_history"], dtype=np.float64)
    times = np.asarray(res.data["stroboscopic_times"], dtype=np.float64)
    assert td[-1] < 1.0e-3
    assert td[-1] < td[0]

    # Asymptotic log-decay slope matches Floquet Liouvillian gap within reasonable tolerance
    mask = (td > 1.0e-10) & (td < 1.0e-1)
    if np.count_nonzero(mask) >= 5:
        slope, _ = np.polyfit(times[mask], np.log(td[mask]), 1)
        assert math.isclose(-slope, gap, rel_tol=0.15)


def test_observables_and_validation_errors() -> None:
    """Verify observable metadata/values and input validation."""
    solver = FloquetLindblad1DSolver()
    with pytest.raises(ValueError, match="boundary rate"):
        solver.validate_config({"gamma_L": 0.0, "gamma_R": 0.0}, {"N": 4})
    with pytest.raises(ValueError, match="at least 2"):
        solver.validate_config({"gamma_L": 0.4}, {"N": 1})
    with pytest.raises(ValueError, match="at most 12"):
        solver.validate_config({"gamma_L": 0.4}, {"N": 13})

    res = solver.run(
        {"J": 1.0, "F0": 8.0, "omega": 8.0, "gamma_phi": 0.2, "gamma_L": 0.4, "gamma_R": 0.0},
        {"N": 4, "n_steps_per_period": 24, "n_periods": 20},
        seed=42,
    )
    curr = FloquetNESSCurrentObservable().compute(res)
    gap = FloquetLiouvillianGapObservable().compute(res)
    purity = FloquetNESSPurityObservable().compute(res)

    assert curr.units == "1/time" and curr.latex_macro == r"\FloquetNESSCurrent"
    assert gap.units == "1/time" and gap.latex_macro == r"\FloquetLiouvillianGap"
    assert purity.units == "dimensionless" and purity.latex_macro == r"\FloquetNESSPurity"
    assert curr.value > 0.0
    assert gap.value > 0.0
    assert 0.25 <= purity.value <= 1.0


def test_runner_executes_reference_experiment(tmp_path: Path) -> None:
    """DefaultExperimentRunner runs reproductions/quantum_floquet_lindblad_1d/experiment.yaml cleanly."""
    repo_root = Path(__file__).resolve().parents[2]
    spec_path = repo_root / "reproductions" / "quantum_floquet_lindblad_1d" / "experiment.yaml"
    runner = DefaultExperimentRunner(runs_dir=tmp_path)
    artifact = runner.run_single(spec_path, profile="web_preview")

    assert artifact.audit.passed, f"Runner audit failed: {artifact.audit.warnings}"
    assert set(artifact.observables.keys()) == {
        "quantum.floquet_ness_current",
        "quantum.floquet_liouvillian_gap",
        "quantum.floquet_ness_purity",
    }
    assert 0.25 < artifact.observables["quantum.floquet_ness_purity"].value <= 1.0
    assert artifact.observables["quantum.floquet_liouvillian_gap"].value > 0.0
