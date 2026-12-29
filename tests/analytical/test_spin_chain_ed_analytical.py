"""Analytical benchmark tests for 1D spin-1/2 chain exact diagonalization."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from phasebench.core.contracts import SimulationResult
from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.quantum.spin_chain_ed import (
    EntanglementEntropyObservable,
    GroundStateEnergyObservable,
    SpectralGapObservable,
    SpinChainEDSolver,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _exact_tfim_pbc_ground_energy(n_sites: int, h_x: float) -> float:
    """Exact Jordan-Wigner ground-state energy for PBC ferromagnetic TFIM (even N)."""
    # Even-parity Neveu-Schwarz sector: k_m = (2m - 1) * pi / N, m = 1..N
    m = np.arange(1, n_sites + 1, dtype=np.float64)
    k = (2.0 * m - 1.0) * math.pi / n_sites
    return float(-np.sum(np.sqrt(1.0 + h_x**2 - 2.0 * h_x * np.cos(k))))


@pytest.mark.parametrize("n_sites", [6, 8, 10])
@pytest.mark.parametrize("h_x", [0.4, 1.0, 1.8])
def test_tfim_matches_exact_jordan_wigner_ground_energy(n_sites: int, h_x: float) -> None:
    """Verify PBC TFIM ground-state energy against exact Jordan-Wigner solution to < 1e-11."""
    solver = SpinChainEDSolver()
    physics = {"J_xy": 0.0, "J_z": -1.0, "h_x": h_x, "h_z": 0.0, "boundary": "periodic"}
    grid = {"N": n_sites, "n_eigs": 4}

    result = solver.run(physics, grid, seed=42)
    audit = solver.audit(result, {})
    assert audit.passed, f"Audit failed: {audit.warnings}"

    e0_exact = _exact_tfim_pbc_ground_energy(n_sites, h_x)
    e0_num = float(result.data["eigenvalues"][0])
    assert abs(e0_num - e0_exact) < 1e-11, (
        f"TFIM N={n_sites}, h_x={h_x}: numeric={e0_num:.12f}, exact={e0_exact:.12f}"
    )

    obs_e0 = GroundStateEnergyObservable().compute(result)
    assert abs(obs_e0.value - e0_exact / n_sites) < 1e-11


def test_heisenberg_xxx_dimer_and_four_site_ring_exact_spectrum() -> None:
    """Verify exact N=2 dimer (singlet/triplet + ln 2 entropy) and N=4 PBC Heisenberg ring."""
    solver = SpinChainEDSolver()

    # N=2 OBC dimer: H = S_1 . S_2 = 0.25 * (sigma_x sigma_x + sigma_y sigma_y + sigma_z sigma_z)
    res_dimer = solver.run(
        {"J_xy": 0.25, "J_z": 0.25, "h_x": 0.0, "h_z": 0.0, "boundary": "open"},
        {"N": 2, "n_eigs": 4},
        seed=0,
    )
    assert solver.audit(res_dimer, {}).passed
    evals_2 = res_dimer.data["eigenvalues"]
    assert np.allclose(evals_2, np.array([-0.75, 0.25, 0.25, 0.25]), atol=1e-12)

    gap_2 = SpectralGapObservable().compute(res_dimer)
    ent_2 = EntanglementEntropyObservable().compute(res_dimer)
    assert abs(gap_2.value - 1.0) < 1e-12
    assert abs(ent_2.value - math.log(2.0)) < 1e-12

    # N=4 PBC ring: exact E0 = -2.0, E1 = -1.0 (gap = 1.0)
    res_ring = solver.run(
        {"J_xy": 0.25, "J_z": 0.25, "h_x": 0.0, "h_z": 0.0, "boundary": "periodic"},
        {"N": 4, "n_eigs": 4},
        seed=0,
    )
    assert solver.audit(res_ring, {}).passed
    assert abs(float(res_ring.data["eigenvalues"][0]) - (-2.0)) < 1e-12
    assert abs(SpectralGapObservable().compute(res_ring).value - 1.0) < 1e-12


def test_tfim_critical_entanglement_peak_and_paramagnetic_gap() -> None:
    """Verify half-chain entanglement peaks near h_x=1 and paramagnetic gap opens for h_x > 1."""
    solver = SpinChainEDSolver()
    entropies = {}
    gaps = {}
    for h_x in (0.4, 1.0, 4.0):
        res = solver.run(
            {"J_xy": 0.0, "J_z": -1.0, "h_x": h_x, "h_z": 0.0, "boundary": "periodic"},
            {"N": 8, "n_eigs": 4},
            seed=7,
        )
        assert solver.audit(res, {}).passed
        entropies[h_x] = EntanglementEntropyObservable().compute(res).value
        gaps[h_x] = SpectralGapObservable().compute(res).value

    # Critical point entanglement exceeds deep polarized limit; paramagnetic gap ~ 2*(h_x - 1) = 6.0
    assert entropies[1.0] > entropies[4.0] + 0.5
    assert entropies[4.0] < 0.1
    assert abs(gaps[4.0] - 6.0) < 0.25


def test_spin_chain_ed_audit_failures_and_config_validation() -> None:
    """Verify audit catches injected residual/Hermiticity violations and rejects invalid configs."""
    solver = SpinChainEDSolver()
    res = solver.run(
        {"J_xy": 0.0, "J_z": -1.0, "h_x": 1.0, "h_z": 0.0, "boundary": "periodic"},
        {"N": 6, "n_eigs": 4},
        seed=1,
    )
    assert solver.audit(res, {}).passed

    bad_res = SimulationResult(
        domain=res.domain,
        solver_name=res.solver_name,
        data={**res.data, "max_eigen_residual": np.float64(1e-3)},
        metadata=res.metadata,
    )
    rep = solver.audit(bad_res, {})
    assert not rep.passed
    assert any("max_eigen_residual" in w for w in rep.warnings)

    bad_herm = SimulationResult(
        domain=res.domain,
        solver_name=res.solver_name,
        data={**res.data, "hermiticity_error": np.float64(1e-6)},
        metadata=res.metadata,
    )
    rep_h = solver.audit(bad_herm, {})
    assert not rep_h.passed
    assert any("hermiticity_error" in w for w in rep_h.warnings)

    with pytest.raises(ValueError, match="N must be an integer"):
        solver.validate_config({}, {"N": 1})
    with pytest.raises(ValueError, match="N must be an integer"):
        solver.validate_config({}, {"N": 16})
    with pytest.raises(ValueError, match="boundary"):
        solver.validate_config({"boundary": "twisted"}, {"N": 4})


def test_spin_chain_ed_runner_e2e(tmp_path: Path) -> None:
    """Verify quantum_tfim_spin_chain runs end-to-end through DefaultExperimentRunner."""
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = REPO_ROOT / "reproductions" / "quantum_tfim_spin_chain" / "experiment.yaml"
    run = runner.run_single(spec, profile="web_preview")
    assert run.audit.passed
    assert set(run.observables.keys()) == {
        "quantum.ground_state_energy_per_site",
        "quantum.spectral_gap",
        "quantum.entanglement_entropy",
    }
    expected_e0_per_site = _exact_tfim_pbc_ground_energy(8, 1.0) / 8.0
    assert abs(run.observables["quantum.ground_state_energy_per_site"].value - expected_e0_per_site) < 1e-11
