"""1D driven Brownian ring solver for the Thermodynamic Uncertainty Relation (TUR).

Models an overdamped Brownian particle in a tilted periodic washboard potential
(k_B = 1):

    V(x) = 0.5 * U0 * cos(2 * pi * x / L) - F * x
    gamma * dx/dt = F + (pi * U0 / L) * sin(2 * pi * x / L) + sqrt(2 * gamma * T) * xi(t)

Computes both stochastic Langevin ensemble trajectories (using second-order Heun
integration) and exact steady-state transport coefficients via the Stratonovich /
Lifson-Jackson / Reimann et al. (PRL 87, 010602, 2001) periodic quadrature:

    v_exact      = L * (1 - exp(-F * L / T)) / int_0^L I_+(x) dx
    D_eff_exact  = D0 * L^2 * (int_0^L I_+(x)^2 * I_-(x) dx) / (int_0^L I_+(x) dx)^3
    sigma_dot    = F * v / T
    Q_TUR        = sigma_dot * t * Var(J_t) / <J_t>^2 = 2 * D_eff * F / (v * T) >= 2.

References:
- A. C. Barato and U. Seifert, Phys. Rev. Lett. 114, 158101 (2015).
- P. Reimann et al., Phys. Rev. Lett. 87, 010602 (2001).
"""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult


def critical_tilt_force(u0: float, period: float) -> float:
    """Critical depinning force F_c = pi * U0 / L where washboard minima vanish."""
    if period <= 0.0:
        raise ValueError("period L must be positive")
    if u0 < 0.0:
        raise ValueError("barrier amplitude U0 must be non-negative")
    return float(math.pi * u0 / period)


def solve_exact_tur_ring(
    u0: float,
    force: float,
    temperature: float,
    gamma: float = 1.0,
    period: float = 1.0,
    n_quad_x: int = 96,
    n_quad_y: int = 96,
) -> dict[str, float]:
    """Exact steady-state drift, effective diffusivity, entropy production, and TUR product.

    Uses periodic trapezoidal quadrature in x and Gauss-Legendre quadrature in y for the
    Reimann et al. (PRL 2001) exact integrals I_+(x) and I_-(x). Because F > 0 and y >= 0,
    the linear drift exponent -(F / T) * y <= 0 is strictly non-positive and overflow-safe.
    """
    if temperature <= 0.0:
        raise ValueError("temperature T must be positive")
    if gamma <= 0.0:
        raise ValueError("gamma must be positive")
    if period <= 0.0:
        raise ValueError("period L must be positive")
    if u0 < 0.0:
        raise ValueError("barrier amplitude U0 must be non-negative")
    if force <= 0.0:
        raise ValueError("driving force F must be positive")

    d0 = temperature / gamma
    k = 2.0 * math.pi / period

    # Special case: flat ring (U0 == 0) has exact closed-form TUR saturation Q = 2
    if u0 == 0.0:
        v_exact = force / gamma
        d_eff_exact = d0
        sdot_exact = force * v_exact / temperature
        return {
            "d0": float(d0),
            "v_exact": float(v_exact),
            "d_eff_exact": float(d_eff_exact),
            "d_eff_ratio_exact": 1.0,
            "entropy_production_exact": float(sdot_exact),
            "tur_product_exact": 2.0,
            "critical_force": 0.0,
        }

    # Periodic grid in x in [0, L)
    x = np.linspace(0.0, period, n_quad_x, endpoint=False, dtype=np.float64)
    dx = period / n_quad_x

    # Gauss-Legendre nodes/weights on y in [0, L]
    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(n_quad_y)
    y = 0.5 * period * (gl_nodes + 1.0)
    wy = 0.5 * period * gl_weights

    amp = 0.5 * u0 / temperature
    beta_f = force / temperature

    cos_x = np.cos(k * x)[:, None]  # (Nx, 1)
    cos_x_minus_y = np.cos(k * (x[:, None] - y[None, :]))  # (Nx, Ny)
    cos_x_plus_y = np.cos(k * (x[:, None] + y[None, :]))  # (Nx, Ny)
    linear_decay = -beta_f * y[None, :]  # <= 0 everywhere

    # I_+(x) = (1 / D0) * int_0^L exp[phi(x) - phi(x - y)] dy
    exp_plus = np.exp(amp * (cos_x - cos_x_minus_y) + linear_decay)
    i_plus = (exp_plus @ wy) / d0

    # I_-(x) = (1 / D0) * int_0^L exp[phi(x + y) - phi(x)] dy
    exp_minus = np.exp(amp * (cos_x_plus_y - cos_x) + linear_decay)
    i_minus = (exp_minus @ wy) / d0

    int_i_plus = float(np.sum(i_plus) * dx)
    int_i_plus2_minus = float(np.sum((i_plus**2) * i_minus) * dx)

    v_exact = float(period * (-math.expm1(-beta_f * period)) / int_i_plus)
    d_eff_exact = float(d0 * (period**2) * int_i_plus2_minus / (int_i_plus**3))
    sdot_exact = float(force * v_exact / temperature)
    tur_exact = float(2.0 * d_eff_exact * force / (v_exact * temperature))

    return {
        "d0": float(d0),
        "v_exact": v_exact,
        "d_eff_exact": d_eff_exact,
        "d_eff_ratio_exact": float(d_eff_exact / d0),
        "entropy_production_exact": sdot_exact,
        "tur_product_exact": tur_exact,
        "critical_force": critical_tilt_force(u0, period),
    }


def _drift_velocity_field(
    x: np.ndarray,
    u0: float,
    force: float,
    gamma: float,
    period: float,
) -> np.ndarray:
    """Instantaneous deterministic drift dx/dt = (F + (pi * U0 / L) * sin(2*pi*x/L)) / gamma."""
    if u0 == 0.0:
        return np.full_like(x, force / gamma, dtype=np.float64)
    k = 2.0 * math.pi / period
    f_c = math.pi * u0 / period
    return (force + f_c * np.sin(k * x)) / gamma


class TURRing1DSolver:
    """Overdamped Langevin solver for a 1D driven Brownian ring benchmarking the TUR."""

    name = "thermo.tur_ring_1d"
    domain = "thermo"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        u0 = float(physics_cfg.get("U0", 4.0))
        force = float(physics_cfg.get("force", 12.0))
        temperature = float(physics_cfg.get("T", 1.0))
        gamma = float(physics_cfg.get("gamma", 1.0))
        period = float(physics_cfg.get("L", 1.0))

        if u0 < 0.0:
            raise ValueError("U0 must be non-negative")
        if force <= 0.0:
            raise ValueError("force must be positive")
        if temperature <= 0.0:
            raise ValueError("T must be positive")
        if gamma <= 0.0:
            raise ValueError("gamma must be positive")
        if period <= 0.0:
            raise ValueError("L must be positive")

        dt = float(grid_cfg.get("dt", 0.002))
        warmup_steps = int(grid_cfg.get("warmup_steps", 500))
        measure_steps = int(grid_cfg.get("measure_steps", 2500))
        n_traj = int(grid_cfg.get("n_trajectories", 1000))

        if dt <= 0.0:
            raise ValueError("dt must be positive")
        if warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative")
        if measure_steps < 20:
            raise ValueError("measure_steps must be at least 20")
        if n_traj < 4:
            raise ValueError("n_trajectories must be at least 4")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, int, dict[str, Any]], None] | None = None,
    ) -> SimulationResult:
        self.validate_config(physics_cfg, grid_cfg)

        u0 = float(physics_cfg.get("U0", 4.0))
        force = float(physics_cfg.get("force", 12.0))
        temperature = float(physics_cfg.get("T", 1.0))
        gamma = float(physics_cfg.get("gamma", 1.0))
        period = float(physics_cfg.get("L", 1.0))

        dt = float(grid_cfg.get("dt", 0.002))
        warmup_steps = int(grid_cfg.get("warmup_steps", 500))
        measure_steps = int(grid_cfg.get("measure_steps", 2500))
        n_traj = int(grid_cfg.get("n_trajectories", 1000))
        n_snapshots = int(grid_cfg.get("n_snapshots", 40))

        exact = solve_exact_tur_ring(
            u0=u0,
            force=force,
            temperature=temperature,
            gamma=gamma,
            period=period,
        )

        rng = np.random.default_rng(seed)
        d0 = temperature / gamma
        noise_scale = math.sqrt(2.0 * d0 * dt)

        # Initialize uniformly on [0, L)
        x = rng.uniform(0.0, period, size=n_traj).astype(np.float64)

        # Warmup to periodic nonequilibrium steady state (Heun predictor-corrector)
        for _ in range(warmup_steps):
            noise = noise_scale * rng.standard_normal(n_traj)
            a0 = _drift_velocity_field(x, u0, force, gamma, period)
            x_pred = x + a0 * dt + noise
            a1 = _drift_velocity_field(x_pred, u0, force, gamma, period)
            x = x + 0.5 * (a0 + a1) * dt + noise

        x0 = x.copy()
        t_measure = measure_steps * dt

        snap_stride = max(1, measure_steps // max(1, n_snapshots))
        t_list = [0.0]
        mean_dx_list = [0.0]
        var_dx_list = [0.0]

        for step in range(1, measure_steps + 1):
            noise = noise_scale * rng.standard_normal(n_traj)
            a0 = _drift_velocity_field(x, u0, force, gamma, period)
            x_pred = x + a0 * dt + noise
            a1 = _drift_velocity_field(x_pred, u0, force, gamma, period)
            x = x + 0.5 * (a0 + a1) * dt + noise

            if step % snap_stride == 0 or step == measure_steps:
                dx_curr = x - x0
                t_list.append(step * dt)
                mean_dx_list.append(float(np.mean(dx_curr)))
                var_dx_list.append(float(np.var(dx_curr, ddof=1)))
                if on_step is not None:
                    on_step(step, measure_steps, {"mean_dx": mean_dx_list[-1]})

        displacements = x - x0
        currents = displacements / t_measure
        mean_v = float(np.mean(currents))
        var_dx = float(np.var(displacements, ddof=1))
        d_eff_mc = float(var_dx / (2.0 * t_measure))
        sdot_mc = float(force * mean_v / temperature)
        tur_mc = float(2.0 * d_eff_mc * force / (mean_v * temperature)) if mean_v > 0.0 else float("inf")

        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data={
                "displacements": displacements,
                "currents": currents,
                "t_trace": np.asarray(t_list, dtype=np.float64),
                "mean_dx_trace": np.asarray(mean_dx_list, dtype=np.float64),
                "var_dx_trace": np.asarray(var_dx_list, dtype=np.float64),
            },
            metadata={
                "solver": self.name,
                "U0": u0,
                "force": force,
                "T": temperature,
                "gamma": gamma,
                "L": period,
                "dt": dt,
                "warmup_steps": warmup_steps,
                "measure_steps": measure_steps,
                "t_measure": float(t_measure),
                "n_trajectories": n_traj,
                "d0": exact["d0"],
                "critical_force": exact["critical_force"],
                "v_mc": mean_v,
                "d_eff_mc": d_eff_mc,
                "d_eff_ratio_mc": float(d_eff_mc / d0),
                "entropy_production_mc": sdot_mc,
                "tur_product_mc": tur_mc,
                "v_exact": exact["v_exact"],
                "d_eff_exact": exact["d_eff_exact"],
                "d_eff_ratio_exact": exact["d_eff_ratio_exact"],
                "entropy_production_exact": exact["entropy_production_exact"],
                "tur_product_exact": exact["tur_product_exact"],
            },
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        meta = result.metadata
        sdot_mc = float(meta["entropy_production_mc"])
        tur_mc = float(meta["tur_product_mc"])
        v_mc = float(meta["v_mc"])
        v_exact = float(meta["v_exact"])
        d_eff_mc = float(meta["d_eff_mc"])
        d_eff_exact = float(meta["d_eff_exact"])

        second_law_violation = max(0.0, -sdot_mc)
        tur_violation = max(0.0, 2.0 - tur_mc)
        drift_rel_err = abs(v_mc - v_exact) / max(abs(v_exact), 1e-9)
        diff_rel_err = abs(d_eff_mc - d_eff_exact) / max(abs(d_eff_exact), 1e-9)

        max_second_law = float(thresholds.get("max_second_law_violation", 0.001))
        max_tur_violation = float(thresholds.get("max_tur_violation", 0.25))
        max_drift_err = float(thresholds.get("max_drift_rel_error", 0.15))
        max_diff_err = float(thresholds.get("max_diffusivity_rel_error", 0.25))

        warnings: list[str] = []
        if second_law_violation > max_second_law:
            warnings.append(
                f"Second-law violation {second_law_violation:.3e} exceeds {max_second_law:.3e}"
            )
        if tur_violation > max_tur_violation:
            warnings.append(
                f"TUR bound violation (2 - Q = {tur_violation:.3e}) exceeds {max_tur_violation:.3e}"
            )
        if drift_rel_err > max_drift_err:
            warnings.append(
                f"Drift velocity mismatch {drift_rel_err:.3e} exceeds {max_drift_err:.3e}"
            )
        if diff_rel_err > max_diff_err:
            warnings.append(
                f"Effective diffusivity mismatch {diff_rel_err:.3e} exceeds {max_diff_err:.3e}"
            )

        return AuditReport(
            passed=len(warnings) == 0,
            residuals={
                "second_law_violation": float(second_law_violation),
                "tur_bound_violation": float(tur_violation),
                "drift_exact_rel_error": float(drift_rel_err),
                "diffusivity_exact_rel_error": float(diff_rel_err),
            },
            thresholds={
                "max_second_law_violation": max_second_law,
                "max_tur_violation": max_tur_violation,
                "max_drift_rel_error": max_drift_err,
                "max_diffusivity_rel_error": max_diff_err,
            },
            warnings=warnings,
        )


class TURProductObservable:
    """Thermodynamic Uncertainty Relation product Q = sigma_dot * t * Var(J_t) / <J_t>^2 >= 2."""

    name = "thermo.tur_product"
    units = "dimensionless"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        displacements = np.asarray(result.data["displacements"], dtype=np.float64)
        t_measure = float(result.metadata["t_measure"])
        force = float(result.metadata["force"])
        temperature = float(result.metadata["T"])
        n_boot = int(kwargs.get("n_bootstrap", 200))
        boot_seed = int(kwargs.get("bootstrap_seed", 7))

        mean_dx = float(np.mean(displacements))
        var_dx = float(np.var(displacements, ddof=1))
        val = float((var_dx / mean_dx) * (force / temperature)) if mean_dx > 0.0 else float("inf")

        rng = np.random.default_rng(boot_seed)
        n = displacements.size
        samples = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            idx = rng.integers(0, n, size=n)
            sub = displacements[idx]
            m = float(np.mean(sub))
            v = float(np.var(sub, ddof=1))
            samples[b] = (v / m) * (force / temperature) if m > 0.0 else np.nan
        valid = samples[np.isfinite(samples)]
        stderr = float(np.std(valid, ddof=1)) if valid.size > 1 else 0.0

        return ObservableValue(
            name=self.name,
            value=val,
            stderr=stderr,
            units=self.units,
            latex_macro=r"\TURProduct",
        )


class TUREffectiveDiffusivityObservable:
    """Normalized effective diffusivity D_eff / D_0 capturing giant diffusion enhancement."""

    name = "thermo.tur_effective_diffusivity"
    units = "dimensionless"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        displacements = np.asarray(result.data["displacements"], dtype=np.float64)
        t_measure = float(result.metadata["t_measure"])
        d0 = float(result.metadata["d0"])

        var_dx = float(np.var(displacements, ddof=1))
        d_eff = var_dx / (2.0 * t_measure)
        ratio = d_eff / d0
        # Exact Gaussian variance standard error approximation: SE(s^2) ~ s^2 * sqrt(2 / (N - 1))
        stderr = float(ratio * math.sqrt(2.0 / max(1, displacements.size - 1)))

        return ObservableValue(
            name=self.name,
            value=float(ratio),
            stderr=stderr,
            units=self.units,
            latex_macro=r"\TURDiffusivityRatio",
        )


class TUREntropyProductionObservable:
    """Steady-state entropy production rate sigma_dot = F * v / T."""

    name = "thermo.tur_entropy_production"
    units = "k_B/time"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        currents = np.asarray(result.data["currents"], dtype=np.float64)
        force = float(result.metadata["force"])
        temperature = float(result.metadata["T"])

        sdot_samples = (force / temperature) * currents
        val = float(np.mean(sdot_samples))
        stderr = float(np.std(sdot_samples, ddof=1) / math.sqrt(sdot_samples.size))

        return ObservableValue(
            name=self.name,
            value=val,
            stderr=stderr,
            units=self.units,
            latex_macro=r"\TUREntropyProd",
        )
