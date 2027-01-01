"""Analytical benchmark tests for the stochastic Kuramoto solver (thermo.kuramoto_noise_1d)."""

from __future__ import annotations

import math

from phasebench.domains.thermo.kuramoto_noise_1d import (
    KuramotoCriticalCouplingObservable,
    KuramotoEntropyProductionObservable,
    KuramotoNoise1DSolver,
    KuramotoOrderParameterObservable,
    exact_sakaguchi_kc,
    exact_sakaguchi_order_parameter,
)


def test_sakaguchi_analytical_limits_and_kc_formula() -> None:
    """Exact Sakaguchi critical coupling and limiting order parameters match closed forms."""
    # Lorentzian: K_c = 2 * (gamma + D)
    assert math.isclose(exact_sakaguchi_kc(0.5, 0.3, "lorentzian"), 1.6, rel_tol=1e-12)
    assert math.isclose(exact_sakaguchi_kc(0.0, 0.4, "identical"), 0.8, rel_tol=1e-12)

    # Noiseless Lorentzian closed form: R = sqrt(1 - 2*gamma/K)
    r_noiseless = exact_sakaguchi_order_parameter(3.0, 0.5, 0.0, "lorentzian")
    assert math.isclose(r_noiseless, math.sqrt(1.0 - 1.0 / 3.0), rel_tol=1e-10)

    # Subcritical regime gives exact R = 0
    assert exact_sakaguchi_order_parameter(1.5, 0.5, 0.3, "lorentzian") == 0.0

    # Gaussian zero-noise limit: K_c = sqrt(8 / pi) * gamma
    assert math.isclose(
        exact_sakaguchi_kc(0.5, 0.0, "gaussian"),
        math.sqrt(8.0 / math.pi) * 0.5,
        rel_tol=1e-12,
    )


def test_kuramoto_synchronization_transition_matches_sakaguchi_theory() -> None:
    """Stochastic Heun simulation matches exact Sakaguchi R(K) below and above K_c = 2(gamma+D)."""
    solver = KuramotoNoise1DSolver()
    grid = {"n_oscillators": 800, "dt": 0.02, "n_steps": 2500, "burn_in_frac": 0.45}

    # Subcritical (K = 0.8 < K_c = 1.6): incoherent gas with small finite-N R ~ O(1/sqrt(N))
    res_sub = solver.run(
        {"coupling_K": 0.8, "noise_D": 0.3, "freq_width": 0.5, "freq_dist": "lorentzian"},
        grid,
        seed=11,
    )
    assert solver.audit(res_sub, {}).passed
    r_sub = KuramotoOrderParameterObservable().compute(res_sub).value
    assert r_sub < 0.14

    # Supercritical (K = 3.2 > K_c = 1.6): quantitative match to exact Sakaguchi R_exact
    res_sup = solver.run(
        {"coupling_K": 3.2, "noise_D": 0.3, "freq_width": 0.5, "freq_dist": "lorentzian"},
        grid,
        seed=12,
    )
    assert solver.audit(res_sup, {}).passed
    r_sup = KuramotoOrderParameterObservable().compute(res_sup).value
    r_exact = exact_sakaguchi_order_parameter(3.2, 0.5, 0.3, "lorentzian")
    assert abs(r_sup - r_exact) < 0.05

    kc_obs = KuramotoCriticalCouplingObservable().compute(res_sup)
    assert math.isclose(kc_obs.value, 1.6, rel_tol=1e-12)


def test_kuramoto_identical_oscillators_equilibrium_and_zero_entropy_production() -> None:
    """Identical noisy oscillators (omega_j = 0) satisfy detailed balance (sigma_dot = 0)."""
    solver = KuramotoNoise1DSolver()
    res = solver.run(
        {"coupling_K": 2.0, "noise_D": 0.5, "freq_width": 0.0, "freq_dist": "identical"},
        {"n_oscillators": 600, "dt": 0.02, "n_steps": 2000, "burn_in_frac": 0.45},
        seed=7,
    )
    assert solver.audit(res, {}).passed
    r_sim = KuramotoOrderParameterObservable().compute(res).value
    r_exact = exact_sakaguchi_order_parameter(2.0, 0.0, 0.5, "identical")
    assert abs(r_sim - r_exact) < 0.05

    ep = KuramotoEntropyProductionObservable().compute(res).value
    assert math.isclose(ep, 0.0, abs_tol=1e-12)


def test_kuramoto_uncoupled_and_synchronization_entropy_production_suppression() -> None:
    """Uncoupled oscillators match sigma_dot = <omega^2>/D; synchronization suppresses dissipation."""
    solver = KuramotoNoise1DSolver()
    grid = {"n_oscillators": 500, "dt": 0.02, "n_steps": 2000, "burn_in_frac": 0.4}

    res_free = solver.run(
        {"coupling_K": 0.0, "noise_D": 0.4, "freq_width": 0.5, "freq_dist": "gaussian"},
        grid,
        seed=21,
    )
    assert solver.audit(res_free, {}).passed
    ep_free = KuramotoEntropyProductionObservable().compute(res_free).value
    ep_expected = float(res_free.data["uncoupled_ep_rate"])
    assert abs(ep_free - ep_expected) / ep_expected < 0.08

    res_sync = solver.run(
        {"coupling_K": 4.0, "noise_D": 0.4, "freq_width": 0.5, "freq_dist": "gaussian"},
        grid,
        seed=22,
    )
    assert solver.audit(res_sync, {}).passed
    ep_sync = KuramotoEntropyProductionObservable().compute(res_sync).value
    assert 0.0 <= ep_sync < 0.5 * ep_free
