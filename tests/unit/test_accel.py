"""Unit tests for opt-in Numba/JAX JIT acceleration hooks (MC & Langevin inner loops)."""

from __future__ import annotations

import numpy as np
import pytest

from phasebench.core import accel
from phasebench.domains.statphys.ising_2d import Ising2DSolver
from phasebench.domains.thermo.langevin_baoab import LangevinBAOABSolver


def test_resolve_accel_backend_defaults_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PHASEBENCH_ACCEL", raising=False)
    caps = accel.accel_capabilities()
    assert caps["numpy"] is True
    assert isinstance(caps["numba"], bool)
    assert isinstance(caps["jax"], bool)

    assert accel.resolve_accel_backend() == "numpy"
    assert accel.resolve_accel_backend("numpy") == "numpy"

    with pytest.raises(ValueError, match="Unsupported accel backend"):
        accel.resolve_accel_backend("cuda_magic")

    # Simulate neither numba nor jax installed: auto falls back to numpy, explicit raises in strict mode.
    monkeypatch.setattr(accel, "numba_available", lambda: False)
    monkeypatch.setattr(accel, "jax_available", lambda: False)
    assert accel.resolve_accel_backend("auto") == "numpy"
    assert accel.resolve_accel_backend("numba", strict=False) == "numpy"
    assert accel.resolve_accel_backend("jax", strict=False) == "numpy"
    with pytest.raises(ImportError, match="phasebench\\[numba\\]"):
        accel.resolve_accel_backend("numba", strict=True)
    with pytest.raises(ImportError, match="phasebench\\[jax\\]"):
        accel.resolve_accel_backend("jax", strict=True)

    # Env var override works when requested=None.
    monkeypatch.setattr(accel, "numba_available", lambda: True)
    monkeypatch.setenv("PHASEBENCH_ACCEL", "auto")
    assert accel.resolve_accel_backend() == "numba"


def test_ising_2d_numpy_vs_numba_exact_parity() -> None:
    solver = Ising2DSolver()
    physics = {"J": 1.0, "temperature": 2.269, "kB": 1.0}
    grid_base = {"L": 12, "n_therm": 25, "n_sweeps": 40, "sample_every": 2}

    res_np = solver.run(physics, {**grid_base, "accel": "numpy"}, seed=2027)
    assert res_np.metadata["accel_backend"] == "numpy"

    if not accel.numba_available():
        pytest.skip("numba not installed in this environment")

    res_nb = solver.run(physics, {**grid_base, "accel": "numba"}, seed=2027)
    assert res_nb.metadata["accel_backend"] == "numba"
    assert np.array_equal(res_np.data["final_lattice"], res_nb.data["final_lattice"])
    assert np.allclose(res_np.data["energies"], res_nb.data["energies"], rtol=0.0, atol=1e-13)
    assert np.allclose(
        res_np.data["magnetizations"],
        res_nb.data["magnetizations"],
        rtol=0.0,
        atol=1e-13,
    )
    assert solver.audit(res_nb, {"max_thermalization_drift": 0.25}).passed is True


@pytest.mark.parametrize("potential_type", ["harmonic", "double_well"])
def test_langevin_baoab_numpy_vs_numba_exact_parity(potential_type: str) -> None:
    solver = LangevinBAOABSolver()
    physics = {
        "mass": 1.2,
        "kBT": 1.5,
        "gamma": 0.9,
        "potential_type": potential_type,
        "k_spring": 2.0,
        "barrier_a": 0.6,
        "well_x0": 1.1,
    }
    grid_base = {
        "n_trajectories": 256,
        "n_therm": 30,
        "n_steps": 40,
        "dt": 0.04,
        "sample_every": 4,
    }

    res_np = solver.run(physics, {**grid_base, "accel": "numpy"}, seed=77)
    assert res_np.metadata["accel_backend"] == "numpy"

    if not accel.numba_available():
        pytest.skip("numba not installed in this environment")

    res_nb = solver.run(physics, {**grid_base, "accel": "numba"}, seed=77)
    assert res_nb.metadata["accel_backend"] == "numba"
    assert np.allclose(res_np.data["final_q"], res_nb.data["final_q"], rtol=1e-12, atol=1e-12)
    assert np.allclose(res_np.data["final_p"], res_nb.data["final_p"], rtol=1e-12, atol=1e-12)
    assert np.allclose(
        res_np.data["temperature_kin"],
        res_nb.data["temperature_kin"],
        rtol=1e-12,
        atol=1e-12,
    )
    assert np.allclose(
        res_np.data["potential_energy_mean"],
        res_nb.data["potential_energy_mean"],
        rtol=1e-12,
        atol=1e-12,
    )


def test_jax_dispatch_hook_with_mocked_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the JAX dispatch path even in environments without jax installed."""
    called = {"ising": 0, "baoab": 0}

    def fake_jax_ising(spins, beta_j, mask_even, mask_odd, draws_even, draws_odd):
        called["ising"] += 1
        out = spins.copy()
        accel.ising_2d_checkerboard_step(
            out, beta_j, mask_even, mask_odd, draws_even, draws_odd, backend="numpy"
        )
        return out

    def fake_jax_baoab(q, p, force, noise, mass, half_dt, c1, c2, is_dw, p1, p2):
        called["baoab"] += 1
        code = accel.POTENTIAL_DOUBLE_WELL if is_dw else accel.POTENTIAL_HARMONIC
        return accel.langevin_baoab_step(
            q,
            p,
            force,
            noise,
            mass=mass,
            half_dt=half_dt,
            c1=c1,
            c2=c2,
            potential_code=code,
            param1=p1,
            param2=p2,
            backend="numpy",
        )

    monkeypatch.setattr(accel, "jax_available", lambda: True)
    monkeypatch.setattr(accel, "_get_jax_ising_kernel", lambda: fake_jax_ising)
    monkeypatch.setattr(accel, "_get_jax_baoab_kernel", lambda: fake_jax_baoab)

    ising_res = Ising2DSolver().run(
        {"J": 1.0, "temperature": 2.3},
        {"L": 8, "n_therm": 2, "n_sweeps": 4, "accel": "jax"},
        seed=5,
    )
    assert ising_res.metadata["accel_backend"] == "jax"
    assert called["ising"] == 6

    baoab_res = LangevinBAOABSolver().run(
        {"mass": 1.0, "kBT": 1.0, "gamma": 1.0, "potential_type": "harmonic", "k_spring": 1.0},
        {"n_trajectories": 32, "n_therm": 2, "n_steps": 4, "dt": 0.05, "accel": "jax"},
        seed=5,
    )
    assert baoab_res.metadata["accel_backend"] == "jax"
    assert called["baoab"] == 6
