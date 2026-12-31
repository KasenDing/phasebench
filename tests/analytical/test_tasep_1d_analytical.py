"""Analytical benchmark tests for 1D open-boundary TASEP against exact DEHP Matrix Product Ansatz."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.statphys.tasep_1d import (
    TASEP1DSolver,
    TASEPBulkDensityObservable,
    TASEPCurrentObservable,
    TASEPDensityGradientObservable,
    dehp_exact_finite_size,
    dehp_thermodynamic_phase,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _exact_master_equation_tasep(L: int, alpha: float, beta: float) -> tuple[float, np.ndarray]:
    """Direct 2^L-state continuous-time master equation nullspace solver for small L."""
    dim = 1 << L
    M = np.zeros((dim, dim), dtype=np.float64)
    for s in range(dim):
        if not (s & 1):
            ns = s | 1
            M[ns, s] += alpha
            M[s, s] -= alpha
        for i in range(L - 1):
            if (s & (1 << i)) and not (s & (1 << (i + 1))):
                ns = (s & ~(1 << i)) | (1 << (i + 1))
                M[ns, s] += 1.0
                M[s, s] -= 1.0
        if s & (1 << (L - 1)):
            ns = s & ~(1 << (L - 1))
            M[ns, s] += beta
            M[s, s] -= beta
    M[-1, :] = 1.0
    rhs = np.zeros(dim, dtype=np.float64)
    rhs[-1] = 1.0
    prob = np.linalg.solve(M, rhs)
    rho = np.array([sum(prob[s] for s in range(dim) if s & (1 << i)) for i in range(L)])
    current = alpha * (1.0 - float(rho[0]))
    return current, rho


def test_dehp_exact_finite_size_matches_master_equation_to_machine_precision() -> None:
    """Normal-ordered DEHP MPA matches exact 2^L master equation across all phases."""
    cases = [
        (4, 0.3, 0.7),   # product-measure line (LD)
        (4, 1.0, 1.0),   # maximal-current Catalan point
        (5, 0.25, 0.25), # first-order shock coexistence line
        (5, 0.25, 0.8),  # low-density phase
        (5, 0.8, 0.25),  # high-density phase
    ]
    for L, alpha, beta in cases:
        j_me, rho_me = _exact_master_equation_tasep(L, alpha, beta)
        j_dehp, rho_dehp = dehp_exact_finite_size(L, alpha, beta)
        assert abs(j_me - j_dehp) < 1e-12
        assert np.max(np.abs(rho_me - rho_dehp)) < 1e-12


def test_tasep_product_measure_line_exact_flat_density_and_current() -> None:
    """On alpha + beta = 1, finite-L TASEP has exact flat Bernoulli profile rho_i = alpha."""
    alpha, beta = 0.3, 0.7
    L = 20
    j_ex, rho_ex = dehp_exact_finite_size(L, alpha, beta)
    assert abs(j_ex - alpha * (1.0 - alpha)) < 1e-12
    assert np.max(np.abs(rho_ex - alpha)) < 1e-12

    solver = TASEP1DSolver()
    res = solver.run(
        {"alpha": alpha, "beta": beta},
        {"L": L, "n_replicas": 48, "n_burn": 300, "n_measure": 800, "kymograph_steps": 60},
        seed=7,
    )
    audit = solver.audit(
        res,
        {
            "exclusion_violation": 0.0,
            "current_continuity_error": 0.05,
            "boundary_current_balance": 0.05,
            "dehp_current_rel_error": 0.03,
        },
    )
    assert audit.passed, f"Audit failed: {audit.warnings}"

    j_obs = TASEPCurrentObservable().compute(res)
    rho_obs = TASEPBulkDensityObservable().compute(res)
    grad_obs = TASEPDensityGradientObservable().compute(res)
    assert abs(j_obs.value - 0.21) < 0.008
    assert abs(rho_obs.value - 0.30) < 0.015
    assert abs(grad_obs.value) < 0.06


def test_tasep_maximal_current_catalan_finite_size_benchmark() -> None:
    """At alpha = beta = 1, finite-L current equals exact Catalan ratio (L + 2) / (2*(2L + 1))."""
    L = 16
    expected_j = (L + 2) / (2.0 * (2 * L + 1))
    j_dehp, _ = dehp_exact_finite_size(L, 1.0, 1.0)
    assert abs(j_dehp - expected_j) < 1e-13
    assert dehp_thermodynamic_phase(1.0, 1.0) == ("MC", 0.25, 0.5)

    solver = TASEP1DSolver()
    res = solver.run(
        {"alpha": 1.0, "beta": 1.0},
        {"L": L, "n_replicas": 48, "n_burn": 400, "n_measure": 900, "kymograph_steps": 60},
        seed=11,
    )
    audit = solver.audit(
        res,
        {
            "exclusion_violation": 0.0,
            "current_continuity_error": 0.05,
            "boundary_current_balance": 0.05,
            "dehp_current_rel_error": 0.03,
        },
    )
    assert audit.passed, f"Audit failed: {audit.warnings}"
    assert abs(float(res.data["current_mean"]) - expected_j) < 0.008
    assert abs(float(res.data["bulk_density_mean"]) - 0.5) < 0.025


def test_tasep_shock_coexistence_line_positive_linear_ramp() -> None:
    """On the shock coexistence line alpha = beta < 0.5, density ramps linearly from alpha to 1-alpha."""
    alpha = 0.25
    solver = TASEP1DSolver()
    res = solver.run(
        {"alpha": alpha, "beta": alpha},
        {"L": 24, "n_replicas": 48, "n_burn": 600, "n_measure": 1000, "kymograph_steps": 80},
        seed=19,
    )
    grad = TASEPDensityGradientObservable().compute(res).value
    # Exact asymptotic slope is 1 - 2*alpha = 0.50
    assert 0.30 < grad < 0.70
    rho_sim = np.asarray(res.data["density_profile"], dtype=np.float64)
    rho_ex = np.asarray(res.data["exact_density_profile"], dtype=np.float64)
    assert float(np.mean(np.abs(rho_sim - rho_ex))) < 0.04


def test_tasep_particle_hole_symmetry_ld_vs_hd() -> None:
    """Particle-hole symmetry maps LD (alpha, beta) to HD (beta, alpha) with rho_i -> 1 - rho_{L-1-i}."""
    L = 20
    j_ld, rho_ld = dehp_exact_finite_size(L, 0.2, 0.8)
    j_hd, rho_hd = dehp_exact_finite_size(L, 0.8, 0.2)
    assert abs(j_ld - j_hd) < 1e-13
    assert np.max(np.abs(rho_ld - (1.0 - rho_hd[::-1]))) < 1e-13

    solver = TASEP1DSolver()
    grid = {"L": L, "n_replicas": 40, "n_burn": 350, "n_measure": 700, "kymograph_steps": 50}
    res_ld = solver.run({"alpha": 0.2, "beta": 0.8}, grid, seed=23)
    res_hd = solver.run({"alpha": 0.8, "beta": 0.2}, grid, seed=29)
    assert abs(float(res_ld.data["current_mean"]) - float(res_hd.data["current_mean"])) < 0.01
    assert abs(float(res_ld.data["bulk_density_mean"]) + float(res_hd.data["bulk_density_mean"]) - 1.0) < 0.03


def test_tasep_runner_reproduction_end_to_end(tmp_path: Path) -> None:
    """Reference reproduction experiment.yaml validates, runs, passes audits, and emits 3 observables."""
    spec_path = REPO_ROOT / "reproductions" / "statphys_tasep_1d" / "experiment.yaml"
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    artifact = runner.run_single(spec_path, profile="web_preview")
    assert artifact.audit.passed, f"TASEP reproduction audit failed: {artifact.audit.warnings}"
    assert set(artifact.observables.keys()) == {
        "statphys.tasep_current",
        "statphys.tasep_bulk_density",
        "statphys.tasep_density_gradient",
    }
