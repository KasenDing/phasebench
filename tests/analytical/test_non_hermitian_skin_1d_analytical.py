"""Analytical & spectral tests for 1D non-Hermitian Hatano-Nelson / SSH skin-effect solver."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.quantum.non_hermitian_skin_1d import (
    NonHermitianSkin1DSolver,
    SkinGBZBetaObservable,
    SkinMeanIPRObservable,
    SkinSpectralWindingObservable,
    compute_pbc_spectral_winding,
    exact_gbz_beta,
    exact_hatano_nelson_obc_eigenvalues,
    exact_hatano_nelson_pbc_curve,
    exact_hatano_nelson_winding,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_exact_hatano_nelson_gbz_and_winding_identities() -> None:
    """Verify exact GBZ beta = sqrt(t_R/t_L), Bloch ellipse, and winding sign reversal."""
    assert math.isclose(exact_gbz_beta(t=1.0, gamma=0.0), 1.0, rel_tol=1e-14)
    assert math.isclose(exact_gbz_beta(t=1.0, gamma=0.6), 2.0, rel_tol=1e-14)
    assert math.isclose(exact_gbz_beta(t=1.0, gamma=-0.6), 0.5, rel_tol=1e-14)

    for gamma, expected_w in ((0.45, -1), (0.0, 0), (-0.45, 1)):
        assert exact_hatano_nelson_winding(t=1.0, gamma=gamma) == expected_w
        w_num, curve = compute_pbc_spectral_winding(t=1.0, gamma=gamma, n_k=512)
        assert abs(w_num - expected_w) < 1e-10
        assert curve.shape == (512,)

    # Reference energy outside the PBC ellipse must yield zero winding
    w_out, _ = compute_pbc_spectral_winding(t=1.0, gamma=0.45, e_ref=3.0 + 0.0j, n_k=512)
    assert abs(w_out) < 1e-10
    assert exact_hatano_nelson_winding(t=1.0, gamma=0.45, e_ref=3.0 + 0.0j) == 0


def test_hatano_nelson_obc_pbc_collapse_and_skin_localization() -> None:
    """Verify OBC real spectrum collapse, right/left opposite-edge skin pileup, and audit pass."""
    solver = NonHermitianSkin1DSolver()
    res = solver.run(
        physics_cfg={"model": "hatano_nelson", "t": 1.0, "gamma": 0.45, "reference_energy": 0.0},
        grid_cfg={"N": 28, "n_k": 256},
        seed=42,
    )
    audit = solver.audit(res, thresholds={})
    assert audit.passed, f"Audit failed: {audit.warnings}"

    # OBC spectrum matches exact 2*sqrt(t^2 - gamma^2)*cos(n*pi/(N+1)) to machine precision
    obc_exact = exact_hatano_nelson_obc_eigenvalues(n_sites=28, t=1.0, gamma=0.45)
    assert np.max(np.abs(res.data["obc_evals_real"] - obc_exact)) < 1e-12
    assert np.max(np.abs(res.data["obc_evals_imag"])) == 0.0

    # PBC eigenvalues lie on the exact complex Bloch ellipse with nonzero Im(E)
    pbc_imag_max = float(np.max(np.abs(res.data["pbc_evals_imag"])))
    assert abs(pbc_imag_max - 2.0 * 0.45) < 0.03

    # Right eigenstates accumulate at right edge (j = N-1); left eigenstates at left edge (j = 0)
    rho_r = res.data["mean_right_density"]
    rho_l = res.data["mean_left_density"]
    assert float(rho_r[-1]) > 10.0 * float(rho_r[0])
    assert float(rho_l[0]) > 10.0 * float(rho_l[-1])
    assert res.metadata["mean_position_norm"] > 0.75
    assert res.metadata["spectral_winding"] == -1


def test_hermitian_limit_and_monotonic_skin_ipr_growth() -> None:
    """Hermitian limit gives extended standing waves (IPR = 3/(2(N+1))); IPR grows with |gamma|."""
    solver = NonHermitianSkin1DSolver()
    ipr_obs = SkinMeanIPRObservable()
    beta_obs = SkinGBZBetaObservable()
    wind_obs = SkinSpectralWindingObservable()

    n_sites = 30
    res_herm = solver.run(
        physics_cfg={"model": "hatano_nelson", "t": 1.0, "gamma": 0.0},
        grid_cfg={"N": n_sites, "n_k": 256},
        seed=1,
    )
    assert solver.audit(res_herm, {}).passed
    # Exact IPR of standing waves sin(n*pi*(j+1)/(N+1)) is 3 / (2*(N+1)) (except n=(N+1)/2)
    expected_herm_ipr = 1.5 / (n_sites + 1)
    assert math.isclose(ipr_obs.compute(res_herm).value, expected_herm_ipr, rel_tol=0.04)
    assert math.isclose(beta_obs.compute(res_herm).value, 1.0, rel_tol=1e-14)
    assert wind_obs.compute(res_herm).value == 0.0

    iprs = []
    for gamma in (0.0, 0.20, 0.40, 0.65):
        r = solver.run(
            physics_cfg={"model": "hatano_nelson", "t": 1.0, "gamma": gamma},
            grid_cfg={"N": n_sites, "n_k": 256},
            seed=1,
        )
        assert solver.audit(r, {}).passed
        iprs.append(float(ipr_obs.compute(r).value))
    assert iprs[0] < iprs[1] < iprs[2] < iprs[3]


def test_non_hermitian_ssh_topological_zero_modes_and_gbz_audit() -> None:
    """Verify non-Hermitian SSH similarity audit and Yao-Wang topological zero modes."""
    solver = NonHermitianSkin1DSolver()
    # Topological regime: t1 = 0.7, gamma = 0.3 => t1_eff = sqrt(0.49 - 0.09) = 0.632 < t2 = 1.3
    res_topo = solver.run(
        physics_cfg={
            "model": "non_hermitian_ssh",
            "t": 1.0,
            "gamma": 0.30,
            "dimerization": 0.30,
        },
        grid_cfg={"N": 24, "n_k": 256},
        seed=7,
    )
    audit_topo = solver.audit(res_topo, {})
    assert audit_topo.passed, f"NH-SSH topological audit failed: {audit_topo.warnings}"
    # Pair of exponentially small topological zero modes in the bulk gap
    min_abs_e = float(np.min(np.abs(res_topo.data["obc_evals_real"])))
    assert min_abs_e < 1e-3

    # Trivial regime: t1 = 1.4, gamma = 0.3 => t1_eff = sqrt(1.96 - 0.09) = 1.367 > t2 = 0.6
    res_triv = solver.run(
        physics_cfg={
            "model": "non_hermitian_ssh",
            "t": 1.0,
            "gamma": 0.30,
            "dimerization": -0.40,
        },
        grid_cfg={"N": 24, "n_k": 256},
        seed=7,
    )
    assert solver.audit(res_triv, {}).passed
    min_abs_triv = float(np.min(np.abs(res_triv.data["obc_evals_real"])))
    assert min_abs_triv > 0.5


def test_non_hermitian_skin_validation_rejects_invalid_configs() -> None:
    """Reject |gamma| >= t, odd N for NH-SSH, and unknown model names."""
    solver = NonHermitianSkin1DSolver()
    with pytest.raises(ValueError, match="\\|gamma\\| < t"):
        solver.validate_config({"model": "hatano_nelson", "t": 1.0, "gamma": 1.0}, {"N": 16})
    with pytest.raises(ValueError, match="even"):
        solver.validate_config(
            {"model": "non_hermitian_ssh", "t": 1.0, "gamma": 0.2}, {"N": 15}
        )
    with pytest.raises(ValueError, match="Unknown model"):
        solver.validate_config({"model": "invalid_chain", "t": 1.0, "gamma": 0.2}, {"N": 16})


def test_non_hermitian_skin_end_to_end_runner(tmp_path: Path) -> None:
    """End-to-end DefaultExperimentRunner execution on reference experiment.yaml."""
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec_path = REPO_ROOT / "reproductions" / "quantum_non_hermitian_skin_1d" / "experiment.yaml"
    artifact = runner.run_single(spec_path, profile="web_preview")
    assert artifact.audit.passed, f"Runner audit failed: {artifact.audit.warnings}"
    assert "quantum.skin_mean_ipr" in artifact.observables
    assert "quantum.skin_gbz_beta" in artifact.observables
    assert "quantum.skin_spectral_winding" in artifact.observables
    assert artifact.observables["quantum.skin_spectral_winding"].value == -1.0
    assert math.isclose(
        float(artifact.observables["quantum.skin_gbz_beta"].value),
        math.sqrt(1.4 / 0.6),
        rel_tol=1e-12,
    )
