"""Analytical & exact-enumeration tests for 2D Edwards-Anderson spin glass PT solver."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.statphys.spin_glass_2d_pt import (
    EAOrderParameterObservable,
    PTSwapAcceptanceObservable,
    SGSusceptibilityObservable,
    SpinGlass2DPTSolver,
    count_frustrated_plaquettes,
    exact_ea_2d_instance_thermo,
    generate_bonds_2d,
)
from phasebench.domains.statphys.wang_landau_ising_2d import (
    exact_kaufman_ising_2d_thermo,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_exact_l4_quenched_ea_instance_matches_parallel_tempering() -> None:
    """PT on a single frustrated L=4 +/-J realization matches 2^16 exact enumeration."""
    L = 4
    seed = 77
    rng = np.random.default_rng(seed)
    J_h, J_v, _ = generate_bonds_2d(L=L, bond_mode="bimodal", p_afm=0.5, J=1.0, rng=rng)
    n_frust, frac, _ = count_frustrated_plaquettes(J_h, J_v)
    assert n_frust % 2 == 0
    assert n_frust > 0 and 0.0 < frac < 1.0

    # Run PT with the exact same seed & single disorder realization
    solver = SpinGlass2DPTSolver()
    res = solver.run(
        physics_cfg={"J": 1.0, "bond_mode": "bimodal", "p_afm": 0.5, "T_min": 0.6, "T_max": 3.5},
        grid_cfg={
            "L": 4,
            "n_temps": 10,
            "n_disorder": 1,
            "n_therm": 600,
            "n_measure": 2400,
            "swap_interval": 2,
            "measure_interval": 2,
        },
        seed=seed,
    )
    audit = solver.audit(res, {})
    assert audit.passed, f"L=4 PT audit failed: {audit.warnings}"

    temps = res.data["temperatures"]
    exact = exact_ea_2d_instance_thermo(J_h, J_v, temps)

    # Energy per spin u(T) and overlap order parameter q_EA(T) match exact enumeration
    u_err = float(np.max(np.abs(res.data["energy_per_spin"] - exact["energy_per_spin"])))
    q_err = float(np.max(np.abs(res.data["q_ea_vs_T"] - exact["q_ea"])))
    assert u_err < 0.05, f"Max |u_PT - u_exact| too large: {u_err:.4f}"
    assert q_err < 0.07, f"Max |q_EA_PT - q_EA_exact| too large: {q_err:.4f}"

    # High-T paramagnetic exact limit: chi_SG(T -> inf) -> 1 (q_EA -> 1/N)
    assert abs(float(exact["chi_sg"][-1]) - 1.0) < 0.6
    assert abs(float(res.data["chi_sg_vs_T"][-1]) - float(exact["chi_sg"][-1])) < 0.6


def test_mattis_gauge_zero_frustration_matches_exact_kaufman_ising() -> None:
    """Zero-frustration Mattis gauge J_ij = J tau_i tau_j matches exact Kaufman 2D Ising."""
    solver = SpinGlass2DPTSolver()
    res = solver.run(
        physics_cfg={"J": 1.0, "bond_mode": "mattis", "p_afm": 0.5, "T_min": 0.8, "T_max": 3.8},
        grid_cfg={
            "L": 6,
            "n_temps": 12,
            "n_disorder": 6,
            "n_therm": 350,
            "n_measure": 800,
            "swap_interval": 2,
            "measure_interval": 2,
        },
        seed=42,
    )
    audit = solver.audit(res, {"max_mattis_energy_err": 0.06})
    assert audit.passed, f"Mattis gauge audit failed: {audit.warnings}"
    assert res.metadata["frustration_frac"] == 0.0
    assert res.metadata["frustration_parity_err"] == 0.0

    temps = res.data["temperatures"]
    kf = exact_kaufman_ising_2d_thermo(6, temps, J=1.0)
    max_u_err = float(np.max(np.abs(res.data["energy_per_spin"] - kf["energy_per_spin"])))
    assert max_u_err < 0.06, f"Mattis energy deviated from exact Kaufman: {max_u_err:.4f}"

    # Deep in the ordered Mattis phase (T_min = 0.8 << T_c = 2.269), q_EA ~ 1 while bare m^2 << q_EA
    assert float(res.metadata["q_ea_low"]) > 0.90
    assert float(res.data["bare_m2_vs_T"][0]) < 0.25


def test_frustrated_bimodal_vs_mattis_physics_and_observables() -> None:
    """Symmetric +/-J glass exhibits ~50% frustration, higher ground energy, and PT mixing."""
    solver = SpinGlass2DPTSolver()
    ea_obs = EAOrderParameterObservable()
    chi_obs = SGSusceptibilityObservable()
    swap_obs = PTSwapAcceptanceObservable()

    res_sg = solver.run(
        physics_cfg={"J": 1.0, "bond_mode": "bimodal", "p_afm": 0.5, "T_min": 0.5, "T_max": 3.2},
        grid_cfg={
            "L": 6,
            "n_temps": 12,
            "n_disorder": 10,
            "n_therm": 250,
            "n_measure": 500,
            "swap_interval": 2,
            "measure_interval": 2,
        },
        seed=123,
    )
    assert solver.audit(res_sg, {}).passed

    # Frustration ~ 0.5 with exact even parity
    assert 0.30 < float(res_sg.metadata["frustration_frac"]) < 0.70
    assert float(res_sg.metadata["frustration_parity_err"]) == 0.0

    # Frustration raises the low-T energy well above the ferromagnetic -2.0 J/spin limit
    u_low = float(res_sg.data["energy_per_spin"][0])
    assert -1.65 < u_low < -1.10

    # Spin-glass susceptibility grows strongly as T decreases
    chi_low = float(chi_obs.compute(res_sg).value)
    chi_high = float(res_sg.metadata["chi_sg_high"])
    assert chi_low > 3.0 * chi_high

    q_ea = float(ea_obs.compute(res_sg).value)
    swap_mean = float(swap_obs.compute(res_sg).value)
    assert 0.25 < q_ea <= 1.0
    assert 0.25 < swap_mean < 0.95


def test_spin_glass_validation_rejects_invalid_configs() -> None:
    """Reject odd L, L < 4, invalid bond_mode, out-of-range p_afm, and inverted T bounds."""
    solver = SpinGlass2DPTSolver()
    with pytest.raises(ValueError, match="even integer >= 4"):
        solver.validate_config({"J": 1.0}, {"L": 5})
    with pytest.raises(ValueError, match="bond_mode"):
        solver.validate_config({"J": 1.0, "bond_mode": "invalid"}, {"L": 6})
    with pytest.raises(ValueError, match="p_afm"):
        solver.validate_config({"J": 1.0, "p_afm": 1.5}, {"L": 6})
    with pytest.raises(ValueError, match="0 < T_min < T_max"):
        solver.validate_config({"J": 1.0, "T_min": 3.0, "T_max": 1.0}, {"L": 6})
    with pytest.raises(ValueError, match="n_temps"):
        solver.validate_config({"J": 1.0}, {"L": 6, "n_temps": 1})


def test_spin_glass_end_to_end_runner(tmp_path: Path) -> None:
    """End-to-end DefaultExperimentRunner execution on reference experiment.yaml."""
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec_path = REPO_ROOT / "reproductions" / "statphys_spin_glass_2d_pt" / "experiment.yaml"
    artifact = runner.run_single(spec_path, profile="web_preview")
    assert artifact.audit.passed, f"Runner audit failed: {artifact.audit.warnings}"
    assert "statphys.ea_order_parameter" in artifact.observables
    assert "statphys.sg_susceptibility" in artifact.observables
    assert "statphys.pt_swap_acceptance" in artifact.observables
    assert float(artifact.observables["statphys.ea_order_parameter"].value) > 0.25
    assert float(artifact.observables["statphys.pt_swap_acceptance"].value) > 0.25
