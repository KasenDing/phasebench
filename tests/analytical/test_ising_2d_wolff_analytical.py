"""Analytical verification tests for the 2D Ising Wolff single-cluster solver."""

from __future__ import annotations

import math

import numpy as np
import pytest

from phasebench.domains.statphys.ising_2d_wolff import (
    BinderCumulantObservable,
    Ising2DWolffSolver,
)

TC_2D_ISING = 2.0 / math.log(1.0 + math.sqrt(2.0))


def _onsager_magnetization(temperature: float, coupling_j: float = 1.0) -> float:
    if temperature >= TC_2D_ISING * coupling_j:
        return 0.0
    sinh_val = math.sinh(2.0 * coupling_j / temperature)
    return float((1.0 - sinh_val ** (-4.0)) ** 0.125)


def test_low_temperature_ordered_phase() -> None:
    solver = Ising2DWolffSolver()
    binder = BinderCumulantObservable()
    result = solver.run(
        physics_cfg={"J": 1.0, "kB": 1.0, "temperature": 1.2},
        grid_cfg={"L": 16, "n_therm": 150, "n_clusters": 400, "sample_every": 2, "init_mode": "aligned"},
        seed=101,
    )
    audit = solver.audit(result, {"max_thermalization_drift": 0.15})
    mean_abs_m = float(np.mean(result.data["magnetizations"]))
    u4 = binder.compute(result, n_bootstrap=200, bootstrap_seed=7)

    assert audit.passed, f"Audit failed: {audit.warnings}"
    assert mean_abs_m > 0.98
    assert u4.value > 0.64
    assert audit.residuals["mean_cluster_fraction"] > 0.8
    assert u4.latex_macro == r"\BinderCumulant"
    assert u4.units == "1"
    assert u4.stderr is not None and u4.stderr >= 0.0


def test_high_temperature_disordered_phase() -> None:
    solver = Ising2DWolffSolver()
    result = solver.run(
        physics_cfg={"J": 1.0, "kB": 1.0, "temperature": 5.0},
        grid_cfg={"L": 16, "n_therm": 200, "n_clusters": 600, "sample_every": 2, "init_mode": "random"},
        seed=202,
    )
    audit = solver.audit(result, {"max_thermalization_drift": 0.15})
    mean_abs_m = float(np.mean(result.data["magnetizations"]))

    assert audit.passed, f"Audit failed: {audit.warnings}"
    assert mean_abs_m < 0.2
    assert audit.residuals["mean_cluster_fraction"] < 0.15


def test_onsager_magnetization_benchmark() -> None:
    temperature = 1.8
    m_exact = _onsager_magnetization(temperature, coupling_j=1.0)
    solver = Ising2DWolffSolver()
    result = solver.run(
        physics_cfg={"J": 1.0, "kB": 1.0, "temperature": temperature},
        grid_cfg={"L": 32, "n_therm": 200, "n_clusters": 800, "sample_every": 2, "init_mode": "aligned"},
        seed=303,
    )
    audit = solver.audit(result, {"max_thermalization_drift": 0.15})
    mean_abs_m = float(np.mean(result.data["magnetizations"]))

    assert audit.passed, f"Audit failed: {audit.warnings}"
    assert abs(mean_abs_m - m_exact) < 0.03


def test_critical_point_binder_cumulant() -> None:
    solver = Ising2DWolffSolver()
    binder = BinderCumulantObservable()
    result = solver.run(
        physics_cfg={"J": 1.0, "kB": 1.0, "temperature": TC_2D_ISING},
        grid_cfg={"L": 16, "n_therm": 250, "n_clusters": 1000, "sample_every": 2, "init_mode": "random"},
        seed=404,
    )
    audit = solver.audit(result, {"max_thermalization_drift": 0.15})
    u4 = binder.compute(result, n_bootstrap=200, bootstrap_seed=11)

    assert audit.passed, f"Audit failed: {audit.warnings}"
    assert 0.45 < u4.value < 0.67
    assert 0.15 < audit.residuals["mean_cluster_fraction"] < 0.85


def test_reproducibility_and_config_validation() -> None:
    solver = Ising2DWolffSolver()
    physics = {"J": 1.0, "kB": 1.0, "temperature": 2.269185}
    grid = {"L": 12, "n_therm": 50, "n_clusters": 120, "sample_every": 2, "init_mode": "random"}

    res1 = solver.run(physics, grid, seed=77)
    res2 = solver.run(physics, grid, seed=77)

    assert np.array_equal(res1.data["final_spins"], res2.data["final_spins"])
    assert np.array_equal(res1.data["energies"], res2.data["energies"])
    assert np.array_equal(res1.data["magnetizations"], res2.data["magnetizations"])
    assert np.array_equal(res1.data["signed_magnetizations"], res2.data["signed_magnetizations"])
    assert np.array_equal(res1.data["cluster_sizes"], res2.data["cluster_sizes"])

    with pytest.raises(ValueError, match="J must be positive"):
        solver.validate_config({"J": 0.0, "temperature": 2.0, "kB": 1.0}, {"L": 8})
    with pytest.raises(ValueError, match="J must be positive"):
        solver.validate_config({"J": -1.0, "temperature": 2.0, "kB": 1.0}, {"L": 8})
    with pytest.raises(ValueError, match="temperature must be positive"):
        solver.validate_config({"J": 1.0, "temperature": 0.0, "kB": 1.0}, {"L": 8})
    with pytest.raises(ValueError, match="L must be an integer >= 4"):
        solver.validate_config({"J": 1.0, "temperature": 2.0, "kB": 1.0}, {"L": 3})
