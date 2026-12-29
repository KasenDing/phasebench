"""1D overdamped Langevin solver with Crooks fluctuation theorem and BAR estimator."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult


def _logsumexp(values: np.ndarray) -> float:
    max_val = float(np.max(values))
    return max_val + float(np.log(np.sum(np.exp(values - max_val))))


def _fermi(x: np.ndarray) -> np.ndarray:
    """Numerically stable Fermi function f(x) = 1 / (1 + exp(x))."""
    x_arr = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x_arr, dtype=np.float64)
    pos = x_arr >= 0.0
    neg = ~pos
    exp_neg = np.exp(-x_arr[pos])
    out[pos] = exp_neg / (1.0 + exp_neg)
    exp_pos = np.exp(x_arr[neg])
    out[neg] = 1.0 / (1.0 + exp_pos)
    return out


def _jarzynski_delta_f(work: np.ndarray, beta: float) -> float:
    """Unidirectional Jarzynski free-energy estimate."""
    log_mean_exp = _logsumexp(-beta * work) - float(np.log(work.size))
    return float(-log_mean_exp / beta)


def _bar_delta_f(
    w_f: np.ndarray,
    w_r: np.ndarray,
    beta: float,
    tol: float = 1e-10,
    max_iter: int = 500,
) -> float:
    """Solve Bennett Acceptance Ratio (BAR) self-consistent equation via bisection.

    Finds C such that:
        sum_i f(beta * (W_{F,i} - C)) - sum_j f(beta * (W_{R,j} + C)) = 0
    where f(x) = 1 / (1 + exp(x)), and returns:
        DeltaF = C + (1 / beta) * ln(n_F / n_R).
    """
    w_f_arr = np.asarray(w_f, dtype=np.float64)
    w_r_arr = np.asarray(w_r, dtype=np.float64)
    if w_f_arr.size == 0 or w_r_arr.size == 0:
        raise ValueError("work_forward and work_reverse must be non-empty")
    if beta <= 0.0 or not np.isfinite(beta):
        raise ValueError("beta must be positive and finite")
    if not (np.all(np.isfinite(w_f_arr)) and np.all(np.isfinite(w_r_arr))):
        raise ValueError("work arrays must contain only finite values")

    n_f = w_f_arr.size
    n_r = w_r_arr.size
    log_ratio = float(np.log(n_f / n_r)) / beta

    def residual(c_val: float) -> float:
        lhs = float(np.sum(_fermi(beta * (w_f_arr - c_val))))
        rhs = float(np.sum(_fermi(beta * (w_r_arr + c_val))))
        return lhs - rhs

    low = float(min(np.min(w_f_arr), -np.max(w_r_arr))) - 1.0 / beta
    high = float(max(np.max(w_f_arr), -np.min(w_r_arr))) + 1.0 / beta

    span = max(high - low, 1.0 / beta)
    while residual(low) > 0.0:
        low -= span
        span *= 2.0
    span = max(high - low, 1.0 / beta)
    while residual(high) < 0.0:
        high += span
        span *= 2.0

    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        res = residual(mid)
        if abs(res) <= tol or (high - low) <= tol * max(1.0, abs(mid)):
            return float(mid + log_ratio)
        if res < 0.0:
            low = mid
        else:
            high = mid

    return float(0.5 * (low + high) + log_ratio)


def _simulate_protocol(
    rng: np.random.Generator,
    k_bt: float,
    gamma: float,
    k_start: float,
    k_end: float,
    lam_start: float,
    lam_end: float,
    n_trajectories: int,
    n_steps: int,
    dt: float,
    direction: str,
    on_step: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run an ensemble of overdamped 1D Langevin trajectories for one protocol direction."""
    sigma_noise = float(np.sqrt(2.0 * k_bt * dt / gamma))
    sigma_init = float(np.sqrt(k_bt / k_start))

    x = rng.normal(loc=lam_start, scale=sigma_init, size=n_trajectories)
    work = np.zeros(n_trajectories, dtype=np.float64)

    lambdas = np.linspace(lam_start, lam_end, n_steps + 1, dtype=np.float64)
    ks = np.linspace(k_start, k_end, n_steps + 1, dtype=np.float64)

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
            on_step(
                step + 1,
                n_steps,
                {"direction": direction, "mean_work": float(np.mean(work))},
            )

    return work, x


class CrooksBARSolver:
    """Bidirectional overdamped 1D Langevin simulator for Crooks FT and BAR."""

    name = "thermo.crooks_bar"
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

        default_n = int(grid_cfg.get("n_trajectories", 2000))
        n_forward = int(grid_cfg.get("n_forward", default_n))
        n_reverse = int(grid_cfg.get("n_reverse", default_n))
        n_steps = int(grid_cfg.get("n_steps", 200))
        dt = float(grid_cfg.get("dt", 0.01))
        if n_forward <= 0 or n_reverse <= 0:
            raise ValueError("n_forward and n_reverse must be positive")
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

        default_n = int(grid_cfg.get("n_trajectories", 2000))
        n_forward = int(grid_cfg.get("n_forward", default_n))
        n_reverse = int(grid_cfg.get("n_reverse", default_n))
        n_steps = int(grid_cfg.get("n_steps", 200))
        dt = float(grid_cfg.get("dt", 0.01))

        seed_seq = np.random.SeedSequence(seed)
        child_f, child_r = seed_seq.spawn(2)
        rng_f = np.random.default_rng(child_f)
        rng_r = np.random.default_rng(child_r)

        work_f, final_x_f = _simulate_protocol(
            rng=rng_f,
            k_bt=k_bt,
            gamma=gamma,
            k_start=k_init,
            k_end=k_final,
            lam_start=lam_init,
            lam_end=lam_final,
            n_trajectories=n_forward,
            n_steps=n_steps,
            dt=dt,
            direction="forward",
            on_step=on_step,
        )
        work_r, final_x_r = _simulate_protocol(
            rng=rng_r,
            k_bt=k_bt,
            gamma=gamma,
            k_start=k_final,
            k_end=k_init,
            lam_start=lam_final,
            lam_end=lam_init,
            n_trajectories=n_reverse,
            n_steps=n_steps,
            dt=dt,
            direction="reverse",
            on_step=on_step,
        )

        exact_df = float(0.5 * k_bt * np.log(k_final / k_init))

        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data={
                "work_forward": work_f,
                "work_reverse": work_r,
                "final_positions_forward": final_x_f,
                "final_positions_reverse": final_x_r,
                "beta": np.float64(beta),
                "kBT": np.float64(k_bt),
                "exact_delta_f": np.float64(exact_df),
            },
            metadata={
                "n_forward": n_forward,
                "n_reverse": n_reverse,
                "n_steps": n_steps,
                "dt": dt,
                "seed": seed,
            },
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        work_f = np.asarray(result.data["work_forward"], dtype=np.float64)
        work_r = np.asarray(result.data["work_reverse"], dtype=np.float64)
        beta = float(result.data["beta"])
        exact_df = float(result.data["exact_delta_f"])
        max_err = float(thresholds.get("max_bar_error", 0.12))

        if (
            work_f.size == 0
            or work_r.size == 0
            or not np.all(np.isfinite(work_f))
            or not np.all(np.isfinite(work_r))
        ):
            return AuditReport(
                passed=False,
                residuals={"max_bar_error": float("inf")},
                thresholds={"max_bar_error": max_err},
                warnings=("Forward or reverse work array is empty or contains non-finite values.",),
            )

        df_bar = _bar_delta_f(work_f, work_r, beta)
        residual = abs(df_bar - exact_df)
        passed = bool(np.isfinite(residual) and residual <= max_err)
        warnings: list[str] = []
        if not passed:
            warnings.append(f"bar_error={residual:.3e} exceeds threshold {max_err:.3e}")

        return AuditReport(
            passed=passed,
            residuals={"max_bar_error": float(residual)},
            thresholds={"max_bar_error": max_err},
            warnings=tuple(warnings),
        )


class CrooksFreeEnergyObservable:
    """Computes bidirectional BAR free-energy estimate with bootstrap standard error."""

    name = "thermo.crooks_free_energy"
    domain = "thermo"
    latex_macro = "DeltaFBAR"
    units = "kBT"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        work_f = np.asarray(result.data["work_forward"], dtype=np.float64)
        work_r = np.asarray(result.data["work_reverse"], dtype=np.float64)
        beta = float(result.data["beta"])
        n_bootstrap = int(params.get("n_bootstrap", 200))
        bootstrap_seed = int(params.get("bootstrap_seed", 0))

        df_est = _bar_delta_f(work_f, work_r, beta)
        rng = np.random.default_rng(bootstrap_seed)
        boot_vals = np.empty(n_bootstrap, dtype=np.float64)
        for idx in range(n_bootstrap):
            sample_f = work_f[rng.integers(0, work_f.size, size=work_f.size)]
            sample_r = work_r[rng.integers(0, work_r.size, size=work_r.size)]
            boot_vals[idx] = _bar_delta_f(sample_f, sample_r, beta)
        stderr = float(np.std(boot_vals, ddof=1))

        return ObservableValue(
            name=self.name,
            value=df_est,
            units=self.units,
            stderr=stderr,
            latex_macro=self.latex_macro,
        )
