"""1D overdamped double-well Kramers escape-rate solver and observable."""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np
from scipy import integrate

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult


def exact_kramers_asymptotic_rate(barrier_height: float, k_bt: float, gamma: float) -> float:
    """Asymptotic overdamped Kramers escape rate for U(x) = DeltaU * (x^2 - 1)^2.

    U''(-1) = 8 * DeltaU, |U''(0)| = 4 * DeltaU -> prefactor = 2 * sqrt(2) * DeltaU / (pi * gamma).
    """
    return float(
        (2.0 * math.sqrt(2.0) * barrier_height / (math.pi * gamma))
        * math.exp(-barrier_height / k_bt)
    )


def exact_pontryagin_mfpt(
    barrier_height: float,
    k_bt: float,
    gamma: float,
    x_start: float = -1.0,
    x_target: float = 1.0,
) -> float:
    """Exact 1D overdamped mean first-passage time via Pontryagin's double integral."""
    beta_du = barrier_height / k_bt

    def inner_integral(y: float) -> float:
        z_lo = min(-4.0, y - 3.0)
        val, _ = integrate.quad(
            lambda z: math.exp(-beta_du * ((z * z - 1.0) ** 2)),
            z_lo,
            y,
            epsabs=1e-10,
            epsrel=1e-8,
            limit=100,
        )
        return float(val)

    outer_val, _ = integrate.quad(
        lambda y: math.exp(beta_du * ((y * y - 1.0) ** 2)) * inner_integral(y),
        x_start,
        x_target,
        epsabs=1e-9,
        epsrel=1e-7,
        limit=100,
    )
    return float((gamma / k_bt) * outer_val)


class KramersEscape1DSolver:
    """Overdamped Langevin double-well escape solver measuring first-passage times and Kramers rate."""

    name = "thermo.kramers_escape_1d"
    domain = "thermo"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        barrier = float(physics_cfg.get("barrier_height", 3.0))
        k_bt = float(physics_cfg.get("kBT", 1.0))
        gamma = float(physics_cfg.get("gamma", 1.0))
        x_target = float(physics_cfg.get("x_target", 1.0))

        if barrier <= 0.0:
            raise ValueError("barrier_height must be positive")
        if k_bt <= 0.0:
            raise ValueError("kBT must be positive")
        if gamma <= 0.0:
            raise ValueError("gamma must be positive")
        if x_target <= 0.0:
            raise ValueError("x_target must be strictly positive (beyond barrier at x=0)")

        dt = float(grid_cfg.get("dt", 0.005))
        max_steps = int(grid_cfg.get("max_steps", 40000))
        n_traj = int(grid_cfg.get("n_trajectories", 400))
        record_every = int(grid_cfg.get("record_every", 100))

        if dt <= 0.0:
            raise ValueError("dt must be positive")
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if n_traj < 2:
            raise ValueError("n_trajectories must be at least 2")
        if record_every <= 0:
            raise ValueError("record_every must be positive")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, int, dict[str, Any]], None] | None = None,
    ) -> SimulationResult:
        self.validate_config(physics_cfg, grid_cfg)

        barrier = float(physics_cfg.get("barrier_height", 3.0))
        k_bt = float(physics_cfg.get("kBT", 1.0))
        gamma = float(physics_cfg.get("gamma", 1.0))
        x_start = -1.0
        x_target = float(physics_cfg.get("x_target", 1.0))

        dt = float(grid_cfg.get("dt", 0.005))
        max_steps = int(grid_cfg.get("max_steps", 40000))
        n_traj = int(grid_cfg.get("n_trajectories", 400))
        record_every = int(grid_cfg.get("record_every", 100))

        rng = np.random.default_rng(seed)
        noise_scale = math.sqrt(2.0 * k_bt * dt / gamma)
        drift_pref = -4.0 * barrier * dt / gamma

        active_idx = np.arange(n_traj, dtype=np.int64)
        x_active = np.full(n_traj, x_start, dtype=np.float64)
        fpt = np.full(n_traj, np.nan, dtype=np.float64)

        times_rec: list[float] = [0.0]
        survival_rec: list[float] = [1.0]

        for step in range(1, max_steps + 1):
            if active_idx.size == 0:
                break
            noise = rng.standard_normal(active_idx.size)
            x_active = x_active + drift_pref * x_active * (x_active * x_active - 1.0) + noise_scale * noise

            crossed = x_active >= x_target
            if np.any(crossed):
                fpt[active_idx[crossed]] = step * dt
                keep = ~crossed
                active_idx = active_idx[keep]
                x_active = x_active[keep]

            if step % record_every == 0 or active_idx.size == 0:
                surv = float(active_idx.size) / float(n_traj)
                times_rec.append(step * dt)
                survival_rec.append(surv)
                if on_step is not None:
                    on_step(step, max_steps, {"survival_fraction": surv})

        escaped_mask = np.isfinite(fpt)
        escaped_fpt = fpt[escaped_mask]
        escape_fraction = float(np.mean(escaped_mask))

        exact_mfpt = exact_pontryagin_mfpt(barrier, k_bt, gamma, x_start=x_start, x_target=x_target)
        exact_rate = 1.0 / exact_mfpt
        kramers_rate = exact_kramers_asymptotic_rate(barrier, k_bt, gamma)

        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data={
                "first_passage_times": escaped_fpt,
                "times": np.asarray(times_rec, dtype=np.float64),
                "survival_fraction": np.asarray(survival_rec, dtype=np.float64),
                "escape_fraction": np.float64(escape_fraction),
                "exact_mfpt": np.float64(exact_mfpt),
                "exact_mfpt_rate": np.float64(exact_rate),
                "kramers_rate_asymptotic": np.float64(kramers_rate),
                "barrier_height": np.float64(barrier),
                "kBT": np.float64(k_bt),
                "gamma": np.float64(gamma),
                "x_target": np.float64(x_target),
            },
            metadata={
                "dt": dt,
                "max_steps": max_steps,
                "n_trajectories": n_traj,
                "record_every": record_every,
                "seed": seed,
            },
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        fpt = np.asarray(result.data["first_passage_times"], dtype=np.float64)
        escape_frac = float(result.data["escape_fraction"])
        exact_mfpt = float(result.data["exact_mfpt"])

        min_escape_frac = float(thresholds.get("min_escape_fraction", 0.90))
        max_mfpt_rel_err = float(thresholds.get("max_mfpt_rel_error", 0.15))
        max_cv_err = float(thresholds.get("max_cv_error", 0.30))

        applied_thresholds = {
            "min_escape_fraction": min_escape_frac,
            "max_mfpt_rel_error": max_mfpt_rel_err,
            "max_cv_error": max_cv_err,
        }

        nonfinite = float(np.sum(~np.isfinite(fpt)))
        if fpt.size < 2 or nonfinite > 0.0:
            return AuditReport(
                passed=False,
                residuals={
                    "nonfinite_count": nonfinite,
                    "escape_fraction": escape_frac,
                    "mfpt_rel_error": float("inf"),
                    "cv_exponential_error": float("inf"),
                },
                thresholds=applied_thresholds,
                warnings=("Insufficient or non-finite first-passage time samples.",),
            )

        mean_fpt = float(np.mean(fpt))
        std_fpt = float(np.std(fpt, ddof=1))
        mfpt_rel_err = abs(mean_fpt - exact_mfpt) / max(exact_mfpt, 1e-12)
        cv_err = abs((std_fpt / max(mean_fpt, 1e-12)) - 1.0)

        warnings: list[str] = []
        if escape_frac < min_escape_frac:
            warnings.append(
                f"escape_fraction={escape_frac:.3f} below threshold {min_escape_frac:.3f}"
            )
        if not math.isfinite(mfpt_rel_err) or mfpt_rel_err > max_mfpt_rel_err:
            warnings.append(
                f"mfpt_rel_error={mfpt_rel_err:.3e} exceeds threshold {max_mfpt_rel_err:.3e}"
            )
        if not math.isfinite(cv_err) or cv_err > max_cv_err:
            warnings.append(
                f"cv_exponential_error={cv_err:.3e} exceeds threshold {max_cv_err:.3e}"
            )

        return AuditReport(
            passed=len(warnings) == 0,
            residuals={
                "nonfinite_count": 0.0,
                "escape_fraction": escape_frac,
                "mfpt_rel_error": float(mfpt_rel_err),
                "cv_exponential_error": float(cv_err),
            },
            thresholds=applied_thresholds,
            warnings=tuple(warnings),
        )


class KramersEscapeRateObservable:
    """Computes empirical Kramers escape rate k = 1 / <tau_FPT> with bootstrap uncertainty."""

    name = "thermo.kramers_escape_rate"
    domain = "thermo"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        fpt = np.asarray(result.data["first_passage_times"], dtype=np.float64)
        n_bootstrap = int(params.get("n_bootstrap", 200))
        bootstrap_seed = int(params.get("bootstrap_seed", 0))

        if fpt.size == 0 or not np.all(np.isfinite(fpt)):
            raise ValueError("first_passage_times must be non-empty and finite")
        if n_bootstrap <= 0:
            raise ValueError("n_bootstrap must be positive")

        rate = float(1.0 / np.mean(fpt))
        rng = np.random.default_rng(bootstrap_seed)
        indices = rng.integers(0, fpt.size, size=(n_bootstrap, fpt.size))
        boot_rates = 1.0 / np.mean(fpt[indices], axis=1)
        stderr = float(np.std(boot_rates, ddof=1)) if n_bootstrap > 1 else 0.0

        return ObservableValue(
            name=self.name,
            value=rate,
            units="1/time",
            stderr=stderr,
            latex_macro=r"\KramersRate",
        )
