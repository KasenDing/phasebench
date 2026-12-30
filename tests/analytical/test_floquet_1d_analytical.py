"""Analytical benchmark and dynamical localization tests for 1D Floquet tight-binding chain."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy import special

from phasebench.cli import main
from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.quantum.floquet_1d import (
    FIRST_BESSEL_J0_ZERO,
    SECOND_BESSEL_J0_ZERO,
    Floquet1DSolver,
    FloquetBandwidthObservable,
    FloquetMeanIPRObservable,
    FloquetReturnProbObservable,
    exact_dunlap_kenkre_msd,
    exact_dunlap_kenkre_return_prob,
    exact_floquet_effective_hopping,
    exact_floquet_quasienergy_bandwidth,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_exact_bessel_zeros_and_renormalized_hopping() -> None:
    """Bessel zeros collapse exact effective hopping and quasienergy bandwidth to zero."""
    assert abs(special.j0(FIRST_BESSEL_J0_ZERO)) < 1e-14
    assert abs(special.j0(SECOND_BESSEL_J0_ZERO)) < 1e-14
    omega = 8.0
    assert abs(exact_floquet_effective_hopping(1.0, FIRST_BESSEL_J0_ZERO * omega, omega)) < 1e-14
    assert exact_floquet_quasienergy_bandwidth(1.0, FIRST_BESSEL_J0_ZERO * omega, omega) < 1e-13
    assert exact_floquet_effective_hopping(1.5, 0.0, omega) == pytest.approx(1.5, rel=1e-14)
    assert exact_floquet_quasienergy_bandwidth(1.5, 0.0, omega) == pytest.approx(6.0, rel=1e-14)


def test_undriven_tight_binding_spectrum_and_ballistic_msd() -> None:
    """At F0 = 0, Floquet quasienergies match -2J cos(k) and MSD matches 2*(J*t)^2 before boundary hit."""
    solver = Floquet1DSolver()
    omega = 8.0
    J = 1.0
    N = 41
    res = solver.run(
        physics_cfg={"J": J, "F0": 0.0, "omega": omega, "hbar": 1.0},
        grid_cfg={"N": N, "n_steps_per_period": 32, "n_periods": 6},
        seed=42,
    )
    audit = solver.audit(res, {})
    assert audit.passed, audit.warnings

    expected_evals = np.sort(-2.0 * J * np.cos(np.pi * np.arange(1, N + 1) / (N + 1)))
    np.testing.assert_allclose(res.data["quasienergies"], expected_evals, atol=1e-11)

    times = np.asarray(res.data["stroboscopic_times"], dtype=np.float64)
    msd_num = np.asarray(res.data["msd_series"], dtype=np.float64)
    msd_exact = exact_dunlap_kenkre_msd(times, J=J, F0=0.0, omega=omega)
    np.testing.assert_allclose(msd_num, msd_exact, rtol=1e-3, atol=1e-4)

    p0_num = np.asarray(res.data["return_prob_series"], dtype=np.float64)
    p0_exact = exact_dunlap_kenkre_return_prob(times, J=J, F0=0.0, omega=omega)
    np.testing.assert_allclose(p0_num, p0_exact, atol=1e-3)


def test_dynamical_localization_band_collapse_at_bessel_zeros() -> None:
    """At alpha = FIRST_BESSEL_J0_ZERO and SECOND_BESSEL_J0_ZERO, band collapses and wavepacket freezes."""
    solver = Floquet1DSolver()
    omega = 10.0
    J = 1.0
    for alpha_zero in (FIRST_BESSEL_J0_ZERO, SECOND_BESSEL_J0_ZERO):
        res = solver.run(
            physics_cfg={"J": J, "F0": alpha_zero * omega, "omega": omega, "hbar": 1.0},
            grid_cfg={"N": 25, "n_steps_per_period": 96, "n_periods": 25},
            seed=7,
        )
        audit = solver.audit(res, {})
        assert audit.passed, audit.warnings

        bw = FloquetBandwidthObservable().compute(res)
        ret = FloquetReturnProbObservable().compute(res)
        ipr = FloquetMeanIPRObservable().compute(res)

        assert bw.value < 1.0e-2, f"Expected collapsed band at alpha={alpha_zero:.4f}, got W={bw.value}"
        assert ret.value > 0.999, f"Expected frozen return prob > 0.999, got {ret.value}"
        assert ipr.value > 0.998, f"Expected localized IPR > 0.998, got {ipr.value}"
        assert float(np.max(res.data["msd_series"])) < 1e-3


def test_quasienergy_bandwidth_bessel_renormalization_curve() -> None:
    """Across multiple drive amplitudes, quasienergy bandwidth tracks 4*J*|J_0(alpha)| in high-frequency limit."""
    solver = Floquet1DSolver()
    omega = 12.0
    J = 1.0
    N = 35
    # Finite-chain factor cos(pi / (N + 1)) for open boundary conditions
    finite_factor = math.cos(math.pi / (N + 1))
    for alpha in (0.5, 1.5, 3.5):
        res = solver.run(
            physics_cfg={"J": J, "F0": alpha * omega, "omega": omega, "hbar": 1.0},
            grid_cfg={"N": N, "n_steps_per_period": 96, "n_periods": 10},
            seed=11,
        )
        assert solver.audit(res, {}).passed
        bw_num = float(res.data["floquet_bandwidth"])
        bw_theory = exact_floquet_quasienergy_bandwidth(J=J, F0=alpha * omega, omega=omega) * finite_factor
        assert bw_num == pytest.approx(bw_theory, rel=3e-2, abs=2e-2)


def test_driven_ballistic_spreading_matches_dunlap_kenkre_renormalized_hopping() -> None:
    """Away from Bessel zeros, stroboscopic MSD follows 2*(J*J_0(alpha)*mT)^2."""
    solver = Floquet1DSolver()
    omega = 10.0
    J = 1.0
    alpha = 1.2  # J_0(1.2) ~ 0.6711
    res = solver.run(
        physics_cfg={"J": J, "F0": alpha * omega, "omega": omega, "hbar": 1.0},
        grid_cfg={"N": 45, "n_steps_per_period": 96, "n_periods": 8},
        seed=19,
    )
    assert solver.audit(res, {}).passed

    times = np.asarray(res.data["stroboscopic_times"], dtype=np.float64)
    msd_num = np.asarray(res.data["msd_series"], dtype=np.float64)
    msd_exact = exact_dunlap_kenkre_msd(times, J=J, F0=alpha * omega, omega=omega)
    np.testing.assert_allclose(msd_num, msd_exact, rtol=3e-2, atol=2e-2)


def test_floquet_1d_reproduction_validate_and_runner_e2e(tmp_path: Path, capsys) -> None:
    """Reproduction YAML validates cleanly and runs end-to-end with DefaultExperimentRunner."""
    spec_path = REPO_ROOT / "reproductions" / "quantum_floquet_driven_1d" / "experiment.yaml"
    rc = main(["validate", str(spec_path)])
    assert rc == 0
    assert "VALID:" in capsys.readouterr().out

    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    run = runner.run_single(spec_path, profile="web_preview")
    assert run.audit.passed, run.audit.warnings
    assert "quantum.floquet_bandwidth" in run.observables
    assert "quantum.floquet_return_prob" in run.observables
    assert "quantum.floquet_mean_ipr" in run.observables
    assert run.observables["quantum.floquet_bandwidth"].value < 1.5e-2
    assert run.observables["quantum.floquet_return_prob"].value > 0.99
    assert run.observables["quantum.floquet_mean_ipr"].value > 0.99
