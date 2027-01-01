"""Analytical & physical-regime benchmarks for quantum.anderson_mbl_1d."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.quantum.anderson_mbl_1d import (
    AndersonMBL1DSolver,
    GOE_EXACT_MEAN_GAP_RATIO,
    GOE_WIGNER_MEAN_GAP_RATIO,
    MBLEntanglementEntropyObservable,
    MBLNeelImbalanceObservable,
    MBLSpacingRatioObservable,
    POISSON_MEAN_GAP_RATIO,
    exact_clean_xx_ground_energy,
    exact_goe_gap_ratio_pdf,
    exact_page_entropy,
    exact_poisson_gap_ratio_pdf,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_analytical_gap_ratio_pdfs_normalize_and_match_means() -> None:
    """Exact Poisson and Wigner-surmise GOE gap-ratio densities integrate to 1 with exact means."""
    r = np.linspace(0.0, 1.0, 4001)
    p_poisson = exact_poisson_gap_ratio_pdf(r)
    p_goe = exact_goe_gap_ratio_pdf(r)

    assert abs(float(np.trapezoid(p_poisson, r)) - 1.0) < 1e-6
    assert abs(float(np.trapezoid(p_goe, r)) - 1.0) < 1e-6
    assert abs(float(np.trapezoid(r * p_poisson, r)) - POISSON_MEAN_GAP_RATIO) < 1e-6
    assert abs(float(np.trapezoid(r * p_goe, r)) - GOE_WIGNER_MEAN_GAP_RATIO) < 1e-6
    assert abs(POISSON_MEAN_GAP_RATIO - (2.0 * math.log(2.0) - 1.0)) < 1e-12


def test_clean_xx_chain_matches_exact_jordan_wigner_ground_energy() -> None:
    """At W=0 and Delta=0, the half-filling ED ground energy matches Jordan-Wigner to 1e-12."""
    solver = AndersonMBL1DSolver()
    for n_sites, coupling_j in ((6, 1.0), (8, 1.35)):
        res = solver.run(
            physics_cfg={"J": coupling_j, "Delta": 0.0, "W": 0.0},
            grid_cfg={
                "L": n_sites,
                "n_realizations": 1,
                "n_times": 8,
                "t_min": 0.1,
                "t_max": 10.0,
            },
            seed=7,
        )
        audit = solver.audit(res, {})
        assert audit.passed, f"Clean XX chain audit failed: {audit.warnings}"
        e0_num = float(res.data["ground_energies"][0])
        e0_exact = exact_clean_xx_ground_energy(n_sites, coupling_j)
        assert abs(e0_num - e0_exact) < 1e-12


def test_ergodic_vs_mbl_regime_separation_in_level_statistics_and_memory() -> None:
    """Strong disorder drives <r> from GOE toward Poisson and preserves Neel memory."""
    solver = AndersonMBL1DSolver()
    r_obs = MBLSpacingRatioObservable()
    imb_obs = MBLNeelImbalanceObservable()
    ent_obs = MBLEntanglementEntropyObservable()

    grid = {
        "L": 8,
        "n_realizations": 24,
        "n_times": 24,
        "t_min": 0.1,
        "t_max": 60.0,
        "mid_fraction": 0.5,
    }

    res_erg = solver.run({"J": 1.0, "Delta": 1.0, "W": 0.5}, grid, seed=101)
    res_mbl = solver.run({"J": 1.0, "Delta": 1.0, "W": 8.0}, grid, seed=102)

    assert solver.audit(res_erg, {}).passed
    assert solver.audit(res_mbl, {}).passed

    r_erg = float(r_obs.compute(res_erg).value)
    r_mbl = float(r_obs.compute(res_mbl).value)
    imb_erg = float(imb_obs.compute(res_erg).value)
    imb_mbl = float(imb_obs.compute(res_mbl).value)
    ent_erg = float(ent_obs.compute(res_erg).value)
    ent_mbl = float(ent_obs.compute(res_mbl).value)

    # Ergodic phase approaches GOE (~0.531); MBL phase approaches Poisson (~0.386)
    assert abs(r_erg - GOE_EXACT_MEAN_GAP_RATIO) < 0.05
    assert abs(r_mbl - POISSON_MEAN_GAP_RATIO) < 0.05
    assert r_erg - r_mbl > 0.08

    # Ergodic phase erases Neel memory (~0); MBL phase retains strong positive memory
    assert abs(imb_erg) < 0.15
    assert imb_mbl > 0.45
    assert imb_mbl - imb_erg > 0.35

    # Ergodic entanglement approaches Page value and exceeds localized entanglement
    page_val = exact_page_entropy(8)
    assert 0.5 * page_val < ent_erg <= page_val + 0.15
    assert ent_erg > ent_mbl


def test_anderson_mbl_validation_rejects_invalid_configs() -> None:
    """Invalid chain lengths or negative disorder raise ValueError."""
    solver = AndersonMBL1DSolver()
    with pytest.raises(ValueError):
        solver.validate_config({"J": 1.0, "Delta": 1.0, "W": 1.0}, {"L": 7})
    with pytest.raises(ValueError):
        solver.validate_config({"J": 1.0, "Delta": 1.0, "W": -0.5}, {"L": 8})
    with pytest.raises(ValueError):
        solver.validate_config({"J": 0.0, "Delta": 1.0, "W": 1.0}, {"L": 8})


def test_anderson_mbl_reference_reproduction_end_to_end(tmp_path: Path) -> None:
    """Reference experiment.yaml validates, passes audits, and computes all 3 observables."""
    spec_path = REPO_ROOT / "reproductions" / "quantum_anderson_mbl_1d" / "experiment.yaml"
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    artifact = runner.run_single(spec_path, profile="web_preview")

    assert artifact.audit.passed, f"Audit failed: {artifact.audit.warnings}"
    assert "quantum.mbl_level_spacing_ratio" in artifact.observables
    assert "quantum.mbl_neel_imbalance" in artifact.observables
    assert "quantum.mbl_entanglement_entropy" in artifact.observables
    # Reference W=6.0 is in the localized regime
    assert float(artifact.observables["quantum.mbl_level_spacing_ratio"].value) < 0.46
    assert float(artifact.observables["quantum.mbl_neel_imbalance"].value) > 0.30
