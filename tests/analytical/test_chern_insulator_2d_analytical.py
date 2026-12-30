"""Analytical & topological tests for the 2D QWZ Chern insulator solver."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.quantum.chern_insulator_2d import (
    BulkGapObservable,
    ChernInsulator2DSolver,
    ChernNumberObservable,
    EdgeLocalizationWeightObservable,
    compute_fhs_berry_curvature,
    exact_qwz_berry_curvature,
    exact_qwz_bulk_gap,
    exact_qwz_chern_number,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("m", "expected_c", "expected_gap"),
    [
        (-2.8, 0, 1.6),
        (-1.0, 1, 2.0),
        (-0.4, 1, 0.8),
        (0.4, -1, 0.8),
        (1.0, -1, 2.0),
        (2.8, 0, 1.6),
    ],
)
def test_qwz_chern_phase_diagram_and_exact_gap(
    m: float, expected_c: int, expected_gap: float
) -> None:
    """Verify exact QWZ topological phase diagram C(m) in {0, +1, -1, 0} and bulk gap."""
    assert exact_qwz_chern_number(m) == expected_c
    assert math.isclose(exact_qwz_bulk_gap(m=m, t=1.0), expected_gap, rel_tol=1e-14)

    _, _, _, lower, upper, c_fhs = compute_fhs_berry_curvature(n_k=24, m=m, t=1.0)
    assert abs(c_fhs - expected_c) < 1e-11
    # Even n_k hits all TRIM points (0,0), (pi,0), (0,pi), (pi,pi) exactly
    gap_num = float(np.min(upper - lower))
    assert math.isclose(gap_num, expected_gap, rel_tol=1e-12)


def test_fhs_berry_curvature_converges_quadratically_to_exact_continuum() -> None:
    """FHS discrete Berry curvature converges to exact continuum Omega_xy^-(k) as O(dk^2)."""
    errs: list[float] = []
    for n_k in (16, 32, 64):
        kx_1d, ky_1d, omega_fhs, _, _, c_fhs = compute_fhs_berry_curvature(
            n_k=n_k, m=-1.0, t=1.0
        )
        assert abs(c_fhs - 1.0) < 1e-12
        dk = 2.0 * math.pi / float(n_k)
        kx_c, ky_c = np.meshgrid(kx_1d + 0.5 * dk, ky_1d + 0.5 * dk, indexing="ij")
        omega_exact = exact_qwz_berry_curvature(kx_c, ky_c, m=-1.0, t=1.0)
        rel_err = float(np.linalg.norm(omega_fhs - omega_exact) / np.linalg.norm(omega_exact))
        errs.append(rel_err)

    assert errs[0] > errs[1] > errs[2]
    # Doubling n_k should reduce O(dk^2) error by ~4x
    assert errs[0] / errs[1] > 3.5
    assert errs[1] / errs[2] > 3.5
    assert errs[2] < 5e-3


def test_bulk_boundary_correspondence_chiral_edge_modes() -> None:
    """Topological phases (|C|=1) host midgap chiral edge states; trivial phase (C=0) does not."""
    solver = ChernInsulator2DSolver()
    c_obs = ChernNumberObservable()
    gap_obs = BulkGapObservable()
    edge_obs = EdgeLocalizationWeightObservable()

    # Topological C = +1 phase (m = -1.0)
    res_topo = solver.run(
        physics_cfg={"t": 1.0, "m": -1.0, "edge_layers": 2},
        grid_cfg={"n_k": 24, "L_y": 20, "n_kx_ribbon": 49},
        seed=42,
    )
    audit_topo = solver.audit(res_topo, {})
    assert audit_topo.passed, f"Topological audit failed: {audit_topo.warnings}"
    assert c_obs.compute(res_topo).value == 1.0
    assert math.isclose(gap_obs.compute(res_topo).value, 2.0, rel_tol=1e-12)
    # Exponentially localized edge modes with near-zero midgap splitting
    assert edge_obs.compute(res_topo).value > 0.95
    assert res_topo.metadata["midgap_splitting"] < 1e-4

    # Opposite-chirality C = -1 phase (m = +1.0) has edge crossing at k_x = pi
    res_neg = solver.run(
        physics_cfg={"t": 1.0, "m": 1.0, "edge_layers": 2},
        grid_cfg={"n_k": 24, "L_y": 20, "n_kx_ribbon": 49},
        seed=42,
    )
    assert solver.audit(res_neg, {}).passed
    assert c_obs.compute(res_neg).value == -1.0
    assert math.isclose(res_neg.metadata["edge_crossing_kx"], math.pi, rel_tol=1e-12)
    assert edge_obs.compute(res_neg).value > 0.95
    assert res_neg.metadata["midgap_splitting"] < 1e-4

    # Trivial C = 0 phase (m = -2.8) has no midgap edge states and bulk-like weight
    res_triv = solver.run(
        physics_cfg={"t": 1.0, "m": -2.8, "edge_layers": 2},
        grid_cfg={"n_k": 24, "L_y": 20, "n_kx_ribbon": 49},
        seed=42,
    )
    assert solver.audit(res_triv, {}).passed
    assert c_obs.compute(res_triv).value == 0.0
    assert edge_obs.compute(res_triv).value < 0.30
    assert res_triv.metadata["midgap_splitting"] > 1.5


def test_chern_insulator_validation_rejects_invalid_configs() -> None:
    """Reject non-positive hopping t, tiny BZ mesh, or narrow ribbons."""
    solver = ChernInsulator2DSolver()
    with pytest.raises(ValueError, match="positive"):
        solver.validate_config({"t": 0.0, "m": -1.0}, {"n_k": 16, "L_y": 12, "n_kx_ribbon": 33})
    with pytest.raises(ValueError, match="n_k"):
        solver.validate_config({"t": 1.0, "m": -1.0}, {"n_k": 4, "L_y": 12, "n_kx_ribbon": 33})
    with pytest.raises(ValueError, match="L_y"):
        solver.validate_config({"t": 1.0, "m": -1.0}, {"n_k": 16, "L_y": 4, "n_kx_ribbon": 33})


def test_chern_insulator_end_to_end_runner(tmp_path: Path) -> None:
    """End-to-end DefaultExperimentRunner run on reference experiment.yaml."""
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec_path = REPO_ROOT / "reproductions" / "quantum_chern_insulator_2d" / "experiment.yaml"
    artifact = runner.run_single(spec_path, profile="web_preview")
    assert artifact.audit.passed, f"Runner audit failed: {artifact.audit.warnings}"
    assert artifact.observables["quantum.chern_number"].value == 1.0
    assert math.isclose(artifact.observables["quantum.bulk_gap"].value, 2.0, rel_tol=1e-12)
    assert artifact.observables["quantum.edge_localization_weight"].value > 0.95
