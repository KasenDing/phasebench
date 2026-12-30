"""1D Brownian diffusion with Poisson stochastic resetting (Evans-Majumdar benchmark).

Simulates 1D overdamped Brownian diffusion with diffusivity D and constant Poisson
resetting rate r to position x_r:
    dx(t) = sqrt(2 D) dW(t),   with reset x(t) -> x_r at rate r.

Computes two coupled ensembles:
  1. Free-space Non-Equilibrium Steady State (NESS):
     Exact Laplace cusp density P_ss(x) = (alpha_0 / 2) exp(-alpha_0 |x - x_r|),
     alpha_0 = sqrt(r / D), mean <x>_ss = x_r, variance Var_ss(x) = 2 D / r.
  2. Absorbing-target first-passage ensemble (target at x = 0, start/reset at x_0 > 0)
     with exact Brownian-bridge intra-step hitting probability:
     Exact Evans-Majumdar (2011) MFPT <T(r)> = (exp(alpha_0 x_0) - 1) / r,
     exact variance Var(T) = (exp(2 z) - z exp(z) - 1) / r^2 (z = alpha_0 x_0),
     and Pal-Reuveni (2017) universal optimality criterion CV(r*) = 1 at
     z* = 1.5936242600400401 (solving z*/2 = 1 - exp(-z*)).
"""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult

# Universal dimensionless Evans-Majumdar optimum solving z / 2 = 1 - exp(-z)
EVANS_MAJUMDAR_Z_STAR = 1.5936242600400401


def optimal_resetting_rate(D: float, x0: float) -> float:
    """Exact Evans-Majumdar optimal resetting rate r* = D * (z*)^2 / x0^2."""
    if D <= 0.0:
        raise ValueError("Diffusivity D must be positive")
    if x0 <= 0.0:
        raise ValueError("Initial target distance x0 must be positive")
    return float(D * (EVANS_MAJUMDAR_Z_STAR**2) / (x0 * x0))


def solve_exact_stochastic_resetting(
    D: float,
    x0: float,
    r: float,
) -> dict[str, float]:
    """Exact Evans-Majumdar (2011) & Pal-Reuveni (2017) analytical benchmarks.

    Args:
        D: Brownian diffusivity (> 0).
        x0: Initial and resetting position distance from absorbing target at x = 0 (> 0).
        r: Poisson resetting rate (> 0).

    Returns:
        Dictionary containing alpha_0, z, r_star, mfpt_exact, fpt_var_exact,
        fpt_cv_exact, ness_mean_exact, and ness_var_exact.
    """
    if D <= 0.0:
        raise ValueError("Diffusivity D must be positive")
    if x0 <= 0.0:
        raise ValueError("Initial target distance x0 must be positive")
    if r <= 0.0:
        raise ValueError("Resetting rate r must be positive")

    alpha_0 = math.sqrt(r / D)
    z = alpha_0 * x0
    exp_z = math.exp(z)
    mfpt = (exp_z - 1.0) / r
    fpt_var = max(0.0, (exp_z * exp_z - z * exp_z - 1.0) / (r * r))
    fpt_cv = math.sqrt(fpt_var) / mfpt
    r_star = optimal_resetting_rate(D, x0)
    mfpt_star = (math.exp(EVANS_MAJUMDAR_Z_STAR) - 1.0) / r_star

    return {
        "alpha_0": float(alpha_0),
        "z": float(z),
        "r_star": float(r_star),
        "mfpt_star": float(mfpt_star),
        "mfpt_exact": float(mfpt),
        "fpt_var_exact": float(fpt_var),
        "fpt_cv_exact": float(fpt_cv),
        "ness_mean_exact": float(x0),
        "ness_var_exact": float(2.0 * D / r),
    }


def laplace_ness_pdf(x: np.ndarray, x_r: float, D: float, r: float) -> np.ndarray:
    """Exact NESS Laplace density P_ss(x) = (alpha_0 / 2) exp(-alpha_0 |x - x_r|)."""
    alpha_0 = math.sqrt(r / D)
    return 0.5 * alpha_0 * np.exp(-alpha_0 * np.abs(np.asarray(x, dtype=np.float64) - x_r))


class StochasticResetting1DSolver:
    """1D Brownian motion with Poisson stochastic resetting (NESS + first-passage)."""

    name = "thermo.stochastic_resetting_1d"
    domain = "thermo"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        D = float(physics_cfg.get("D", 1.0))
        x0 = float(physics_cfg.get("x0", 1.0))
        r = float(physics_cfg.get("r", 2.5))
        if D <= 0.0:
            raise ValueError("D must be positive")
        if x0 <= 0.0:
            raise ValueError("x0 must be positive")
        if r <= 0.0:
            raise ValueError("r must be positive")

        dt = float(grid_cfg.get("dt", 0.002))
        n_fpt = int(grid_cfg.get("n_fpt_trajectories", 4000))
        n_ness = int(grid_cfg.get("n_ness_trajectories", 4000))
        ness_steps = int(grid_cfg.get("ness_steps", 2500))
        max_fpt_time = float(grid_cfg.get("max_fpt_time", 60.0))

        if dt <= 0.0:
            raise ValueError("dt must be positive")
        if n_fpt < 100 or n_ness < 100:
            raise ValueError("n_fpt_trajectories and n_ness_trajectories must be >= 100")
        if ness_steps < 100:
            raise ValueError("ness_steps must be >= 100")
        if max_fpt_time <= dt:
            raise ValueError("max_fpt_time must exceed dt")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, int, dict[str, Any]], None] | None = None,
    ) -> SimulationResult:
        self.validate_config(physics_cfg, grid_cfg)

        D = float(physics_cfg.get("D", 1.0))
        x0 = float(physics_cfg.get("x0", 1.0))
        r = float(physics_cfg.get("r", 2.5))

        dt = float(grid_cfg.get("dt", 0.002))
        n_fpt = int(grid_cfg.get("n_fpt_trajectories", 4000))
        n_ness = int(grid_cfg.get("n_ness_trajectories", 4000))
        ness_steps = int(grid_cfg.get("ness_steps", 2500))
        max_fpt_time = float(grid_cfg.get("max_fpt_time", 60.0))

        exact = solve_exact_stochastic_resetting(D=D, x0=x0, r=r)
        rng = np.random.default_rng(seed)

        p_reset = 1.0 - math.exp(-r * dt)
        sigma = math.sqrt(2.0 * D * dt)

        # 1. Free-space NESS ensemble
        x_ness = np.full(n_ness, x0, dtype=np.float64)
        for step in range(ness_steps):
            reset_mask = rng.random(n_ness) < p_reset
            x_ness = np.where(reset_mask, x0, x_ness + sigma * rng.standard_normal(n_ness))
            if on_step is not None and (step + 1) % max(1, ness_steps // 10) == 0:
                on_step(step + 1, ness_steps, {"stage": "ness"})

        ness_mean_mc = float(np.mean(x_ness))
        ness_var_mc = float(np.var(x_ness, ddof=1))

        # 2. Absorbing-target first-passage ensemble with exact Brownian-bridge crossing test
        max_steps = max(1, int(math.ceil(max_fpt_time / dt)))
        x_fpt = np.full(n_fpt, x0, dtype=np.float64)
        fpt = np.full(n_fpt, max_fpt_time, dtype=np.float64)
        active = np.arange(n_fpt, dtype=np.int64)

        inv_d_dt = 1.0 / (D * dt)
        for step in range(1, max_steps + 1):
            m = active.size
            if m == 0:
                break
            reset_mask = rng.random(m) < p_reset
            x_prev = x_fpt[active]
            dx_noise = sigma * rng.standard_normal(m)
            x_next = np.where(reset_mask, x0, x_prev + dx_noise)

            # Direct crossing (x_next <= 0) or intra-step Brownian-bridge crossing (non-reset)
            direct_hit = (~reset_mask) & (x_next <= 0.0)
            pos_mask = (~reset_mask) & (x_next > 0.0)
            bridge_hit = np.zeros(m, dtype=bool)
            if np.any(pos_mask):
                p_hit = np.exp(-x_prev[pos_mask] * x_next[pos_mask] * inv_d_dt)
                bridge_hit[pos_mask] = rng.random(int(np.sum(pos_mask))) < p_hit

            hit = direct_hit | bridge_hit
            if np.any(hit):
                hit_idx = active[hit]
                # Mid-step time assignment for absorbed paths
                fpt[hit_idx] = (step - 0.5) * dt
            keep = ~hit
            x_fpt[active[keep]] = x_next[keep]
            active = active[keep]

        unabsorbed_frac = float(active.size / n_fpt)
        mfpt_mc = float(np.mean(fpt))
        fpt_std_mc = float(np.std(fpt, ddof=1))
        fpt_cv_mc = float(fpt_std_mc / max(mfpt_mc, 1e-12))

        # Survival curve S(t) on a clean time grid up to 4 * exact MFPT
        t_grid_max = min(max_fpt_time, max(2.0, 4.0 * exact["mfpt_exact"]))
        survival_times = np.linspace(0.0, t_grid_max, 80, dtype=np.float64)
        survival_prob = np.array([float(np.mean(fpt > t)) for t in survival_times], dtype=np.float64)

        # NESS histogram for plotting
        span = max(3.5 / exact["alpha_0"], 1.5)
        hist_edges = np.linspace(x0 - span, x0 + span, 61, dtype=np.float64)
        ness_hist_density, _ = np.histogram(x_ness, bins=hist_edges, density=True)
        hist_centers = 0.5 * (hist_edges[:-1] + hist_edges[1:])
        ness_exact_pdf = laplace_ness_pdf(hist_centers, x_r=x0, D=D, r=r)

        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data={
                "fpt_samples": fpt,
                "ness_positions": x_ness,
                "survival_times": survival_times,
                "survival_prob": survival_prob,
                "ness_hist_centers": hist_centers,
                "ness_hist_density": ness_hist_density.astype(np.float64),
                "ness_exact_pdf": ness_exact_pdf,
            },
            metadata={
                "D": D,
                "x0": x0,
                "r": r,
                "dt": dt,
                "n_fpt_trajectories": n_fpt,
                "n_ness_trajectories": n_ness,
                "unabsorbed_frac": unabsorbed_frac,
                "mfpt_mc": mfpt_mc,
                "fpt_cv_mc": fpt_cv_mc,
                "ness_mean_mc": ness_mean_mc,
                "ness_var_mc": ness_var_mc,
                **exact,
            },
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        meta = result.metadata
        mfpt_mc = float(meta["mfpt_mc"])
        mfpt_exact = float(meta["mfpt_exact"])
        ness_var_mc = float(meta["ness_var_mc"])
        ness_var_exact = float(meta["ness_var_exact"])
        ness_mean_mc = float(meta["ness_mean_mc"])
        ness_mean_exact = float(meta["ness_mean_exact"])
        unabsorbed_frac = float(meta["unabsorbed_frac"])

        mfpt_rel_err = abs(mfpt_mc - mfpt_exact) / max(mfpt_exact, 1e-12)
        ness_var_rel_err = abs(ness_var_mc - ness_var_exact) / max(ness_var_exact, 1e-12)
        ness_mean_err = abs(ness_mean_mc - ness_mean_exact) / math.sqrt(max(ness_var_exact, 1e-12))

        max_mfpt_err = float(thresholds.get("max_mfpt_rel_error", 0.10))
        max_ness_var_err = float(thresholds.get("max_ness_var_rel_error", 0.12))
        max_ness_mean_err = float(thresholds.get("max_ness_mean_error", 0.10))
        max_unabsorbed = float(thresholds.get("max_unabsorbed_frac", 0.02))

        warnings: list[str] = []
        if mfpt_rel_err > max_mfpt_err:
            warnings.append(
                f"MFPT relative error {mfpt_rel_err:.3e} exceeds {max_mfpt_err:.3e}"
            )
        if ness_var_rel_err > max_ness_var_err:
            warnings.append(
                f"NESS variance relative error {ness_var_rel_err:.3e} exceeds {max_ness_var_err:.3e}"
            )
        if ness_mean_err > max_ness_mean_err:
            warnings.append(
                f"NESS normalized mean shift {ness_mean_err:.3e} exceeds {max_ness_mean_err:.3e}"
            )
        if unabsorbed_frac > max_unabsorbed:
            warnings.append(
                f"Unabsorbed trajectory fraction {unabsorbed_frac:.3e} exceeds {max_unabsorbed:.3e}"
            )

        return AuditReport(
            passed=len(warnings) == 0,
            residuals={
                "mfpt_exact_rel_error": float(mfpt_rel_err),
                "ness_var_exact_rel_error": float(ness_var_rel_err),
                "ness_mean_error": float(ness_mean_err),
                "unabsorbed_frac": float(unabsorbed_frac),
            },
            thresholds={
                "max_mfpt_rel_error": max_mfpt_err,
                "max_ness_var_rel_error": max_ness_var_err,
                "max_ness_mean_error": max_ness_mean_err,
                "max_unabsorbed_frac": max_unabsorbed,
            },
            warnings=warnings,
        )


class ResettingMFPTObservable:
    """Mean first-passage time <T(r)> under Poisson stochastic resetting."""

    name = "thermo.resetting_mfpt"
    units = "time"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        del kwargs
        fpt = np.asarray(result.data["fpt_samples"], dtype=np.float64)
        mean_t = float(np.mean(fpt))
        stderr = float(np.std(fpt, ddof=1) / math.sqrt(max(1, fpt.size)))
        return ObservableValue(
            name=self.name,
            value=mean_t,
            stderr=stderr,
            units=self.units,
            latex_macro=r"\ResettingMFPT",
        )


class ResettingCVObservable:
    """First-passage coefficient of variation CV = std(T) / <T> (equals 1 at r*)."""

    name = "thermo.resetting_cv"
    units = "dimensionless"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        fpt = np.asarray(result.data["fpt_samples"], dtype=np.float64)
        n_boot = int(kwargs.get("n_bootstrap", 200))
        boot_seed = int(kwargs.get("bootstrap_seed", 7))

        mean_t = float(np.mean(fpt))
        cv = float(np.std(fpt, ddof=1) / max(mean_t, 1e-12))

        rng = np.random.default_rng(boot_seed)
        n = fpt.size
        samples = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            sub = fpt[rng.integers(0, n, size=n)]
            m = float(np.mean(sub))
            samples[b] = float(np.std(sub, ddof=1) / max(m, 1e-12))
        stderr = float(np.std(samples, ddof=1)) if n_boot > 1 else 0.0

        return ObservableValue(
            name=self.name,
            value=cv,
            stderr=stderr,
            units=self.units,
            latex_macro=r"\ResettingCV",
        )


class ResettingNESSVarianceObservable:
    """Non-equilibrium steady-state spatial variance Var_ss(x) = 2 D / r."""

    name = "thermo.resetting_ness_variance"
    units = "length^2"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        del kwargs
        x_ness = np.asarray(result.data["ness_positions"], dtype=np.float64)
        var_x = float(np.var(x_ness, ddof=1))
        # Exact Laplace fourth central moment gives Var(s^2) ~ (kappa + 2) * var^2 / N = 5 * var^2 / N
        stderr = float(var_x * math.sqrt(5.0 / max(1, x_ness.size)))
        return ObservableValue(
            name=self.name,
            value=var_x,
            stderr=stderr,
            units=self.units,
            latex_macro=r"\ResettingNESSVar",
        )
