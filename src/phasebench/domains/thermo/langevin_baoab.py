"""Underdamped 1D Langevin BAOAB symmetric splitting solver with equipartition audit."""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np

from phasebench.core.accel import (
    POTENTIAL_DOUBLE_WELL,
    POTENTIAL_HARMONIC,
    langevin_baoab_step,
    resolve_accel_backend,
)
from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult


def _potential_and_force(
    q: np.ndarray,
    physics_cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Return potential energy U(q) and conservative force F(q) = -dU/dq."""
    potential_type = str(physics_cfg.get("potential_type", "harmonic"))
    if potential_type == "harmonic":
        k_spring = float(physics_cfg.get("k_spring", 1.0))
        u = 0.5 * k_spring * (q**2)
        f = -k_spring * q
        return u, f
    if potential_type == "double_well":
        barrier_a = float(physics_cfg.get("barrier_a", 0.5))
        well_x0 = float(physics_cfg.get("well_x0", 1.0))
        diff = q**2 - well_x0**2
        u = barrier_a * (diff**2)
        f = -4.0 * barrier_a * q * diff
        return u, f
    raise ValueError(f"Unsupported potential_type: {potential_type!r}")


class LangevinBAOABSolver:
    """Vectorized 1D underdamped Langevin solver using Leimkuhler-Matthews BAOAB splitting."""

    name = "thermo.langevin_baoab_1d"
    domain = "thermo"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        mass = float(physics_cfg.get("mass", 1.0))
        k_bt = float(physics_cfg.get("kBT", 1.0))
        gamma = float(physics_cfg.get("gamma", 1.0))
        potential_type = str(physics_cfg.get("potential_type", "harmonic"))

        if mass <= 0.0:
            raise ValueError("mass must be positive")
        if k_bt <= 0.0:
            raise ValueError("kBT must be positive")
        if gamma <= 0.0:
            raise ValueError("gamma must be positive")
        if potential_type not in ("harmonic", "double_well"):
            raise ValueError(f"Unsupported potential_type: {potential_type!r}")
        if potential_type == "harmonic":
            k_spring = float(physics_cfg.get("k_spring", 1.0))
            if k_spring <= 0.0:
                raise ValueError("k_spring must be positive")
        if potential_type == "double_well":
            barrier_a = float(physics_cfg.get("barrier_a", 0.5))
            if barrier_a <= 0.0:
                raise ValueError("barrier_a must be positive")

        n_trajectories = int(grid_cfg.get("n_trajectories", 2000))
        n_therm = int(grid_cfg.get("n_therm", 200))
        n_steps = int(grid_cfg.get("n_steps", 400))
        dt = float(grid_cfg.get("dt", 0.05))
        sample_every = int(grid_cfg.get("sample_every", 4))

        if n_trajectories <= 0:
            raise ValueError("n_trajectories must be positive")
        if n_therm < 0:
            raise ValueError("n_therm must be non-negative")
        if n_steps <= 0:
            raise ValueError("n_steps must be positive")
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        if sample_every <= 0:
            raise ValueError("sample_every must be positive")
        if "accel" in grid_cfg and grid_cfg["accel"] is not None:
            resolve_accel_backend(str(grid_cfg["accel"]), strict=True)

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, dict[str, float]], None] | None = None,
    ) -> SimulationResult:
        self.validate_config(physics_cfg, grid_cfg)

        mass = float(physics_cfg.get("mass", 1.0))
        k_bt = float(physics_cfg.get("kBT", 1.0))
        gamma = float(physics_cfg.get("gamma", 1.0))
        potential_type = str(physics_cfg.get("potential_type", "harmonic"))
        k_spring = float(physics_cfg.get("k_spring", 1.0))
        barrier_a = float(physics_cfg.get("barrier_a", 0.5))
        well_x0 = float(physics_cfg.get("well_x0", 1.0))

        potential_code = (
            POTENTIAL_HARMONIC if potential_type == "harmonic" else POTENTIAL_DOUBLE_WELL
        )
        param1 = k_spring if potential_type == "harmonic" else barrier_a
        param2 = well_x0

        n_trajectories = int(grid_cfg.get("n_trajectories", 2000))
        n_therm = int(grid_cfg.get("n_therm", 200))
        n_steps = int(grid_cfg.get("n_steps", 400))
        dt = float(grid_cfg.get("dt", 0.05))
        sample_every = int(grid_cfg.get("sample_every", 4))
        accel_backend = resolve_accel_backend(grid_cfg.get("accel"), strict=True)

        rng = np.random.default_rng(seed)
        q = rng.normal(0.0, 0.5, size=n_trajectories).astype(np.float64)
        p = rng.normal(0.0, math.sqrt(mass * k_bt), size=n_trajectories).astype(np.float64)

        half_dt = 0.5 * dt
        c1 = math.exp(-gamma * dt)
        c2 = math.sqrt(mass * k_bt * max(0.0, 1.0 - c1 * c1))

        _, force = _potential_and_force(q, physics_cfg)

        for _ in range(n_therm):
            noise = rng.standard_normal(n_trajectories)
            q, p, _, force = langevin_baoab_step(
                q,
                p,
                force,
                noise,
                mass=mass,
                half_dt=half_dt,
                c1=c1,
                c2=c2,
                potential_code=potential_code,
                param1=param1,
                param2=param2,
                backend=accel_backend,
            )

        times: list[float] = []
        ke_means: list[float] = []
        pe_means: list[float] = []
        t_kin_means: list[float] = []

        for step in range(1, n_steps + 1):
            noise = rng.standard_normal(n_trajectories)
            q, p, u_vals, force = langevin_baoab_step(
                q,
                p,
                force,
                noise,
                mass=mass,
                half_dt=half_dt,
                c1=c1,
                c2=c2,
                potential_code=potential_code,
                param1=param1,
                param2=param2,
                backend=accel_backend,
            )

            if step % sample_every == 0 or step == n_steps:
                t = step * dt
                ke = float(np.mean((p * p) / (2.0 * mass)))
                pe = float(np.mean(u_vals))
                t_kin = 2.0 * ke
                times.append(t)
                ke_means.append(ke)
                pe_means.append(pe)
                t_kin_means.append(t_kin)
                if on_step is not None:
                    on_step(step, {"t": t, "ke": ke, "pe": pe, "t_kin": t_kin})

        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data={
                "times": np.asarray(times, dtype=np.float64),
                "kinetic_energy_mean": np.asarray(ke_means, dtype=np.float64),
                "potential_energy_mean": np.asarray(pe_means, dtype=np.float64),
                "temperature_kin": np.asarray(t_kin_means, dtype=np.float64),
                "final_q": q.copy(),
                "final_p": p.copy(),
                "mass": np.float64(mass),
                "kBT": np.float64(k_bt),
                "gamma": np.float64(gamma),
                "k_spring": np.float64(k_spring),
            },
            metadata={
                "potential_type": potential_type,
                "n_trajectories": n_trajectories,
                "n_therm": n_therm,
                "n_steps": n_steps,
                "dt": dt,
                "sample_every": sample_every,
                "seed": seed,
                "accel_backend": accel_backend,
            },
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        t_kin = np.asarray(result.data["temperature_kin"], dtype=np.float64)
        pe = np.asarray(result.data["potential_energy_mean"], dtype=np.float64)
        k_bt = float(result.data["kBT"])
        potential_type = str(result.metadata.get("potential_type", "harmonic"))

        max_kin_err = float(thresholds.get("max_kinetic_equipartition_error", 0.06))
        max_pot_err = float(thresholds.get("max_potential_equipartition_error", 0.06))
        applied_thresholds: dict[str, float] = {
            "max_kinetic_equipartition_error": max_kin_err,
        }
        if potential_type == "harmonic":
            applied_thresholds["max_potential_equipartition_error"] = max_pot_err

        nonfinite_count = float(np.sum(~np.isfinite(t_kin)) + np.sum(~np.isfinite(pe)))
        if t_kin.size == 0 or pe.size == 0 or nonfinite_count > 0.0:
            return AuditReport(
                passed=False,
                residuals={
                    "nonfinite_count": nonfinite_count,
                    "kinetic_equipartition_error": float("inf"),
                    "potential_equipartition_error": float("inf"),
                },
                thresholds=applied_thresholds,
                warnings=("BAOAB simulation output contains non-finite or empty samples.",),
            )

        kin_err = float(abs(float(np.mean(t_kin)) - k_bt) / max(k_bt, 1e-12))
        pot_err = float(abs(2.0 * float(np.mean(pe)) - k_bt) / max(k_bt, 1e-12))

        warnings: list[str] = []
        passed = True
        if kin_err > max_kin_err:
            passed = False
            warnings.append(
                f"kinetic_equipartition_error={kin_err:.3e} exceeds threshold {max_kin_err:.3e}"
            )
        if potential_type == "harmonic" and pot_err > max_pot_err:
            passed = False
            warnings.append(
                f"potential_equipartition_error={pot_err:.3e} exceeds threshold {max_pot_err:.3e}"
            )

        residuals = {
            "nonfinite_count": 0.0,
            "kinetic_equipartition_error": kin_err,
            "potential_equipartition_error": pot_err,
        }
        return AuditReport(
            passed=passed,
            residuals=residuals,
            thresholds=applied_thresholds,
            warnings=tuple(warnings),
        )


class KineticTemperatureObservable:
    """Computes ensemble- and time-averaged kinetic temperature T_kin = <p^2 / m>."""

    name = "thermo.kinetic_temperature"
    domain = "thermo"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        t_kin = np.asarray(result.data["temperature_kin"], dtype=np.float64)
        n_bootstrap = int(params.get("n_bootstrap", 200))
        bootstrap_seed = int(params.get("bootstrap_seed", 0))

        if t_kin.size == 0 or not np.all(np.isfinite(t_kin)):
            raise ValueError("temperature_kin must be non-empty and finite")
        if n_bootstrap <= 0:
            raise ValueError("n_bootstrap must be positive")

        mean_val = float(np.mean(t_kin))
        rng = np.random.default_rng(bootstrap_seed)
        indices = rng.integers(0, t_kin.size, size=(n_bootstrap, t_kin.size))
        boot_means = np.mean(t_kin[indices], axis=1)
        stderr = float(np.std(boot_means, ddof=1)) if n_bootstrap > 1 else 0.0

        return ObservableValue(
            name=self.name,
            value=mean_val,
            units="kBT",
            stderr=stderr,
            latex_macro=r"\KineticTemp",
        )
