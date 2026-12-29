"""Analytical and end-to-end verification tests for 3D simple-cubic Ising Wolff solver."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from phasebench.cli import main
from phasebench.core.runner import DefaultExperimentRunner
from phasebench.domains.statphys.ising_2d import MagnetizationObservable
from phasebench.domains.statphys.ising_2d_wolff import BinderCumulantObservable
from phasebench.domains.statphys.ising_3d_wolff import (
    ISING_3D_BETA_C,
    ISING_3D_U4_CRIT,
    Ising3DWolffSolver,
    MagneticSusceptibilityObservable,
    exact_ising_3d_tc,
    ising_3d_high_t_energy_expansion,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_ising_3d_critical_constants_and_high_t_series() -> None:
    tc = exact_ising_3d_tc(1.0, 1.0)
    assert math.isclose(tc, 1.0 / ISING_3D_BETA_C, rel_tol=1e-12)
    assert 4.511 < tc < 4.512
    assert math.isclose(exact_ising_3d_tc(2.0, 1.0), 2.0 * tc, rel_tol=1e-12)

    # At beta=0, energy per spin is strictly 0
    assert ising_3d_high_t_energy_expansion(0.0) == 0.0
    # At small beta J = 0.08, e / J ~ -3 tanh(0.08) - 12 tanh^3(0.08) sech^2(0.08)
    e_series = ising_3d_high_t_energy_expansion(0.08)
    assert -0.25 < e_series < -0.23


def test_ising_3d_ordered_critical_and_high_t_benchmarks() -> None:
    solver = Ising3DWolffSolver()
    obs_m = MagnetizationObservable()
    obs_u4 = BinderCumulantObservable()
    obs_chi = MagneticSusceptibilityObservable()
    tc = exact_ising_3d_tc()

    # Deep ordered phase (T = 2.0 << T_c ~ 4.51): |M| -> 1, e -> -3J, U4 -> 2/3
    res_low = solver.run(
        {"J": 1.0, "kB": 1.0, "temperature": 2.0},
        {"L": 8, "n_therm": 100, "n_clusters": 300, "sample_every": 2, "init_mode": "aligned"},
        seed=11,
    )
    assert solver.audit(res_low, {"max_thermalization_drift": 0.18}).passed
    assert obs_m.compute(res_low, n_bootstrap=80, bootstrap_seed=1).value > 0.98
    assert float(np.mean(res_low.data["energies"])) < -2.95
    assert obs_u4.compute(res_low, n_bootstrap=80, bootstrap_seed=1).value > 0.65

    # Critical point T = T_c: Binder cumulant near universal U4* ~ 0.4655 and elevated chi
    res_crit = solver.run(
        {"J": 1.0, "kB": 1.0, "temperature": tc},
        {"L": 10, "n_therm": 200, "n_clusters": 800, "sample_every": 2, "init_mode": "aligned"},
        seed=12,
    )
    assert solver.audit(res_crit, {"max_thermalization_drift": 0.18}).passed
    u4_crit = obs_u4.compute(res_crit, n_bootstrap=100, bootstrap_seed=2).value
    chi_crit = obs_chi.compute(res_crit, n_bootstrap=100, bootstrap_seed=2).value
    assert abs(u4_crit - ISING_3D_U4_CRIT) < 0.08, f"u4_crit={u4_crit:.4f}, expected ~{ISING_3D_U4_CRIT}"
    assert chi_crit > 2.0

    # High-temperature paramagnetic regime (T = 12.5 => beta J = 0.08): matches O(tanh^4) series
    t_high = 12.5
    e_series = ising_3d_high_t_energy_expansion(1.0 / t_high)
    res_high = solver.run(
        {"J": 1.0, "kB": 1.0, "temperature": t_high},
        {"L": 10, "n_therm": 200, "n_clusters": 1200, "sample_every": 2, "init_mode": "random"},
        seed=13,
    )
    assert solver.audit(res_high, {"max_thermalization_drift": 0.18}).passed
    e_mc = float(np.mean(res_high.data["energies"]))
    assert abs(e_mc - e_series) < 0.04, f"e_mc={e_mc:.4f}, series={e_series:.4f}"
    assert obs_m.compute(res_high, n_bootstrap=80, bootstrap_seed=3).value < 0.12


def test_ising_3d_determinism_validation_and_audit_failure() -> None:
    solver = Ising3DWolffSolver()
    physics = {"J": 1.0, "kB": 1.0, "temperature": 4.5}
    grid = {"L": 6, "n_therm": 30, "n_clusters": 100, "sample_every": 2, "init_mode": "random"}

    r1 = solver.run(physics, grid, seed=77)
    r2 = solver.run(physics, grid, seed=77)
    assert np.array_equal(r1.data["final_spins"], r2.data["final_spins"])
    assert np.allclose(r1.data["energies"], r2.data["energies"])
    assert r1.data["final_spins"].shape == (6, 6, 6)

    with pytest.raises(ValueError, match="J must be positive"):
        solver.validate_config({"J": 0.0}, grid)
    with pytest.raises(ValueError, match="L must be"):
        solver.validate_config(physics, {"L": 3})

    # Corrupt energy outside [-3J, +3J]
    r1.data["energies"][0] = -3.4
    bad_report = solver.audit(r1, {"max_thermalization_drift": 0.18})
    assert not bad_report.passed
    assert bad_report.residuals["energy_bound_violation"] > 0.3


def test_ising_3d_reproduction_runner_and_cli_e2e(tmp_path: Path, capsys) -> None:
    spec_path = REPO_ROOT / "reproductions" / "ising_3d_wolff_critical" / "experiment.yaml"

    rc_val = main(["validate", str(spec_path)])
    assert rc_val == 0
    assert "VALID:" in capsys.readouterr().out

    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    artifact = runner.run_single(spec_path, profile="web_preview")
    assert artifact.audit.passed
    assert "statphys.magnetization" in artifact.observables
    assert "statphys.binder_cumulant" in artifact.observables
    assert "statphys.magnetic_susceptibility" in artifact.observables

    rc_run = main(
        [
            "run",
            str(spec_path),
            "--profile",
            "web_preview",
            "--runs-dir",
            str(tmp_path / "cli_runs"),
        ]
    )
    out = capsys.readouterr().out
    assert rc_run == 0, out
    assert "[PASS]" in out
