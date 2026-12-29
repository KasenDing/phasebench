"""1D overdamped Langevin solver in a moving harmonic trap for Jarzynski equality."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult


def _logsumexp(values: np.ndarray) -> float:
    max_val = float(np.max(values))
    return max_val + float(np.log(np.sum(np.exp(values - max_val))))


def _jarzynski_delta_f(work: np.ndarray, beta: float) -> float:
    log_mean_exp = _logsumexp(-beta * work) - float(np.log(work.size))
    return float(-log_mean_exp / beta)


class LangevinJarzynski1DSolver:
    """Overdamped 1D Langevin simulator in a moving/stiffening harmonic trap."""

    name = "thermo.langevin_jarzynski_1d"
    domain = "thermo"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        k_bt = float(physics_cfg.get("kBT", 1.0))
        gamma = float(physics_cfg.get("gamma", 1.0))
        k_init = float(physics_cfg.get("k_init", physics_cfg.get("k", 1.0)))
        k_final = float(physics_cfg.get("k_final", physics_cfg.get("k", k_init)))
        if k_bt <= 0.0:
            raise ValueError("kBT must be positive")
        if gamma <= 0.0:
            raise ValueError("gamma must be positive")
        if k_init <= 0.0 or k_final <= 0.0:
            raise ValueError("spring constant k must be positive")

        n_trajectories = int(grid_cfg.get("n_trajectories", 2000))
        n_steps = int(grid_cfg.get("n_steps", 200))
        dt = float(grid_cfg.get("dt", 0.01))
        if n_trajectories <= 0:
            raise ValueError("n_trajectories must be positive")
        if n_steps <= 0:
            raise ValueError("n_steps must be positive")
        if dt <= 0.0:
            raise ValueError("dt must be positive")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, int, dict[str, Any]], None] | None = None,
    ) -> SimulationResult:
        self.validate_config(physics_cfg, grid_cfg)

        k_bt = float(physics_cfg.get("kBT", 1.0))
        beta = 1.0 / k_bt
        gamma = float(physics_cfg.get("gamma", 1.0))
        k_init = float(physics_cfg.get("k_init", physics_cfg.get("k", 1.0)))
        k_final = float(physics_cfg.get("k_final", physics_cfg.get("k", k_init)))
        lam_init = float(physics_cfg.get("lambda_init", 0.0))
        lam_final = float(physics_cfg.get("lambda_final", 1.0))

        n_trajectories = int(grid_cfg.get("n_trajectories", 2000))
        n_steps = int(grid_cfg.get("n_steps", 200))
        dt = float(grid_cfg.get("dt", 0.01))

        rng = np.random.default_rng(seed)
        sigma_noise = float(np.sqrt(2.0 * k_bt * dt / gamma))
        sigma_init = float(np.sqrt(k_bt / k_init))

        x = rng.normal(loc=lam_init, scale=sigma_init, size=n_trajectories)
        work = np.zeros(n_trajectories, dtype=np.float64)

        lambdas = np.linspace(lam_init, lam_final, n_steps + 1, dtype=np.float64)
        ks = np.linspace(k_init, k_final, n_steps + 1, dtype=np.float64)

        for step in range(n_steps):
            lam_old, lam_new = float(lambdas[step]), float(lambdas[step + 1])
            k_old, k_new = float(ks[step]), float(ks[step + 1])

            v_old = 0.5 * k_old * ((x - lam_old) ** 2)
            v_new = 0.5 * k_new * ((x - lam_new) ** 2)
            work += v_new - v_old

            force = -k_new * (x - lam_new)
            x += (force / gamma) * dt + sigma_noise * rng.standard_normal(n_trajectories)

            if on_step is not None and (
                (step + 1) % max(1, n_steps // 10) == 0 or step + 1 == n_steps
            ):
                on_step(step + 1, n_steps, {"mean_work": float(np.mean(work))})

        exact_df = float(0.5 * k_bt * np.log(k_final / k_init))

        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data={
                "work": work,
                "final_positions": x,
                "beta": np.float64(beta),
                "kBT": np.float64(k_bt),
                "exact_delta_f": np.float64(exact_df),
            },
            metadata={
                "n_trajectories": n_trajectories,
                "n_steps": n_steps,
                "dt": dt,
                "seed": seed,
            },
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        work = np.asarray(result.data["work"], dtype=np.float64)
        beta = float(result.data["beta"])
        exact_df = float(result.data["exact_delta_f"])

        if work.size == 0 or not np.all(np.isfinite(work)):
            max_err = float(thresholds.get("max_jarzynski_error", 0.15))
            return AuditReport(
                passed=False,
                residuals={"max_jarzynski_error": float("inf")},
                thresholds={"max_jarzynski_error": max_err},
                warnings=("Work array is empty or contains non-finite values.",),
            )

        log_mean_exp = _logsumexp(-beta * work) - float(np.log(work.size))
        jarzynski_lhs = float(np.exp(log_mean_exp))
        jarzynski_rhs = float(np.exp(-beta * exact_df))
        residual = abs(jarzynski_lhs - jarzynski_rhs)

        max_err = float(thresholds.get("max_jarzynski_error", 0.15))
        passed = bool(np.isfinite(residual) and residual <= max_err)
        warnings: list[str] = []
        if not passed:
            warnings.append(
                f"jarzynski_residual={residual:.3e} exceeds threshold {max_err:.3e}"
            )

        return AuditReport(
            passed=passed,
            residuals={"max_jarzynski_error": float(residual)},
            thresholds={"max_jarzynski_error": max_err},
            warnings=tuple(warnings),
        )


class FreeEnergyObservable:
    """Computes Jarzynski free-energy estimate with bootstrap standard error."""

    name = "thermo.jarzynski_free_energy"
    domain = "thermo"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        work = np.asarray(result.data["work"], dtype=np.float64)
        beta = float(result.data["beta"])
        n_bootstrap = int(params.get("n_bootstrap", 200))
        bootstrap_seed = int(params.get("bootstrap_seed", 0))

        df_est = _jarzynski_delta_f(work, beta)
        rng = np.random.default_rng(bootstrap_seed)
        boot_vals = np.empty(n_bootstrap, dtype=np.float64)
        for idx in range(n_bootstrap):
            sample = work[rng.integers(0, work.size, size=work.size)]
            boot_vals[idx] = _jarzynski_delta_f(sample, beta)
        stderr = float(np.std(boot_vals, ddof=1))

        return ObservableValue(
            name=self.name,
            value=df_est,
            units="kBT",
            stderr=stderr,
            latex_macro="DeltaF",
        )
