"""Fast analytical benchmark tests for quantum, statphys, thermo, and runner."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.quantum.tdse_1d import TDSE1DSolver, TransmissionCoeffObservable
from phasebench.domains.statphys.ising_2d import Ising2DSolver, MagnetizationObservable
from phasebench.domains.thermo.jarzynski_1d import (
    FreeEnergyObservable,
    LangevinJarzynski1DSolver,
)


def test_quantum_free_wavepacket_analytical_dispersion() -> None:
    solver = TDSE1DSolver()
    physics = {
        "potential_type": "free",
        "mass": 1.0,
        "hbar": 1.0,
        "x0": -3.0,
        "k0": 2.0,
        "sigma0": 1.0,
    }
    grid = {"nx": 512, "n_steps": 150, "dt": 0.01, "x_min": -20.0, "x_max": 20.0}
    res = solver.run(physics, grid, seed=0)
    audit = solver.audit(res, {"max_norm_error": 1e-10, "max_energy_drift": 1e-10})
    assert audit.passed, audit.warnings

    x = res.data["x"]
    psi = res.data["psi"]
    dx = float(res.data["dx"])
    t_final = float(res.data["times"][-1])

    prob = np.abs(psi) ** 2
    x_mean = float(np.sum(x * prob) * dx)
    x_var = float(np.sum(((x - x_mean) ** 2) * prob) * dx)
    sigma_num = float(np.sqrt(x_var))

    expected_mean = physics["x0"] + (physics["hbar"] * physics["k0"] / physics["mass"]) * t_final
    expected_sigma = physics["sigma0"] * np.sqrt(
        1.0 + (physics["hbar"] * t_final / (2.0 * physics["mass"] * physics["sigma0"] ** 2)) ** 2
    )
    assert abs(x_mean - expected_mean) < 1e-3
    assert abs(sigma_num - expected_sigma) < 1e-3


def test_quantum_transmission_and_cap_absorption() -> None:
    solver = TDSE1DSolver()
    obs = TransmissionCoeffObservable()

    free_res = solver.run(
        {
            "potential_type": "free",
            "x0": -4.0,
            "k0": 4.0,
            "sigma0": 0.8,
        },
        {"nx": 512, "n_steps": 200, "dt": 0.01, "x_min": -20.0, "x_max": 20.0},
        seed=0,
    )
    t_free = obs.compute(free_res, x_split=0.0)
    assert 0.99 < t_free.value <= 1.001

    barrier_res = solver.run(
        {
            "potential_type": "barrier",
            "barrier_height": 25.0,
            "barrier_width": 1.0,
            "barrier_center": 0.0,
            "x0": -4.0,
            "k0": 4.0,
            "sigma0": 0.8,
        },
        {"nx": 512, "n_steps": 200, "dt": 0.01, "x_min": -20.0, "x_max": 20.0},
        seed=0,
    )
    t_barrier = obs.compute(barrier_res, x_split=0.0)
    assert t_barrier.value < 0.05

    cap_res = solver.run(
        {
            "potential_type": "free",
            "x0": 0.0,
            "k0": 8.0,
            "sigma0": 0.8,
            "cap_strength": 10.0,
            "cap_width": 4.0,
        },
        {"nx": 256, "n_steps": 200, "dt": 0.01, "x_min": -12.0, "x_max": 12.0},
        seed=0,
    )
    assert cap_res.data["norm_history"][-1] < 0.9


def test_statphys_ising_2d_phases_reproducibility_and_audit() -> None:
    solver = Ising2DSolver()
    obs = MagnetizationObservable()

    low_grid = {"L": 12, "n_therm": 150, "n_sweeps": 200, "sample_every": 2, "init_mode": "aligned"}
    low_a = solver.run({"J": 1.0, "temperature": 1.0}, low_grid, seed=42)
    low_b = solver.run({"J": 1.0, "temperature": 1.0}, low_grid, seed=42)
    assert np.array_equal(low_a.data["final_lattice"], low_b.data["final_lattice"])
    assert np.allclose(low_a.data["energies"], low_b.data["energies"])

    mag_low = obs.compute(low_a, n_bootstrap=100, bootstrap_seed=7)
    audit_low = solver.audit(low_a, {"max_thermalization_drift": 0.1})
    assert audit_low.passed, audit_low.warnings
    assert mag_low.value > 0.95
    assert mag_low.stderr is not None and mag_low.stderr >= 0.0

    high_res = solver.run(
        {"J": 1.0, "temperature": 5.0},
        {"L": 12, "n_therm": 150, "n_sweeps": 200, "sample_every": 2},
        seed=123,
    )
    mag_high = obs.compute(high_res, n_bootstrap=100, bootstrap_seed=7)
    assert mag_high.value < 0.35

    bad_res = solver.run(
        {"J": 1.0, "temperature": 2.0},
        {"L": 8, "n_therm": 10, "n_sweeps": 20},
        seed=1,
    )
    bad_res.data["energies"][0] = np.nan
    assert not solver.audit(bad_res, {"max_thermalization_drift": 0.2}).passed


def test_thermo_jarzynski_equality_moving_and_stiffening_trap() -> None:
    solver = LangevinJarzynski1DSolver()
    obs = FreeEnergyObservable()

    moving_res = solver.run(
        {"kBT": 1.0, "gamma": 1.0, "k": 1.0, "lambda_init": 0.0, "lambda_final": 2.0},
        {"n_trajectories": 2500, "n_steps": 120, "dt": 0.02},
        seed=17,
    )
    audit_moving = solver.audit(moving_res, {"max_jarzynski_error": 0.1})
    df_moving = obs.compute(moving_res, n_bootstrap=100, bootstrap_seed=3)
    assert audit_moving.passed, audit_moving.warnings
    assert abs(df_moving.value - 0.0) < 0.1
    assert df_moving.stderr is not None and df_moving.stderr > 0.0

    stiff_res = solver.run(
        {
            "kBT": 1.0,
            "gamma": 1.0,
            "k_init": 1.0,
            "k_final": 4.0,
            "lambda_init": 0.0,
            "lambda_final": 0.0,
        },
        {"n_trajectories": 2500, "n_steps": 120, "dt": 0.01},
        seed=29,
    )
    audit_stiff = solver.audit(stiff_res, {"max_jarzynski_error": 0.1})
    df_stiff = obs.compute(stiff_res, n_bootstrap=100, bootstrap_seed=3)
    exact_df = 0.5 * np.log(4.0)
    assert audit_stiff.passed, audit_stiff.warnings
    assert abs(df_stiff.value - exact_df) < 0.1


def test_runner_run_single_and_iterate_step(tmp_path: Path) -> None:
    spec_path = tmp_path / "quantum_barrier.yaml"
    spec = {
        "schema_version": "1.0",
        "experiment_id": "q_barrier_demo",
        "domain": "quantum",
        "solver": "quantum.tdse_1d_split_step",
        "seed": 0,
        "physics": {
            "potential_type": "barrier",
            "barrier_height": 10.0,
            "barrier_width": 0.8,
            "barrier_center": 0.0,
            "x0": -4.0,
            "k0": 4.0,
            "sigma0": 0.8,
        },
        "compute_profiles": {
            "paper_grade": {
                "nx": 256,
                "n_steps": 200,
                "dt": 0.01,
                "x_min": -16.0,
                "x_max": 16.0,
            }
        },
        "audit_thresholds": {
            "max_norm_error": 1e-8,
            "max_energy_drift": 1e-3,
        },
        "observables": [
            {"name": "quantum.transmission_coeff", "params": {"x_split": 0.0}},
        ],
    }
    spec_path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")

    runs_dir = tmp_path / "runs"
    runner = DefaultExperimentRunner(runs_dir=runs_dir)
    base = runner.run_single(spec_path)
    assert base.audit.passed
    assert base.data_h5_path.exists()
    assert runner.ledger_path.exists()
    assert "quantum.transmission_coeff" in base.observables

    # Lowering barrier height should pass audit and increase transmission.
    accepted = runner.iterate_step(
        base_run_id=base.run_id,
        config_patch={"physics": {"barrier_height": 2.0}},
        objective_name="quantum.transmission_coeff",
        maximize=True,
    )
    assert accepted.accepted, accepted.reason
    assert accepted.objective_delta > 0.0

    # Enabling overly tight threshold should cause audit failure and rejection.
    rejected = runner.iterate_step(
        base_run_id=base.run_id,
        config_patch={"audit_thresholds": {"max_energy_drift": 1e-16}},
        objective_name="quantum.transmission_coeff",
        maximize=True,
    )
    assert not rejected.accepted
    assert not rejected.candidate_run.audit.passed
    assert "failed audit" in rejected.reason.lower()
