"""1+1D Directed Percolation (Domany-Kinzel) absorbing-state phase transition solver.

Implements the canonical 1+1D Domany-Kinzel cellular automaton for bond and site
directed percolation on a tilted square lattice with periodic boundary conditions
(Hinrichsen 2000, Advances in Physics 49, 815; DOI: 10.1080/00018730050198152).

Update rules at each discrete time step t -> t + 1:
  Each site i has two parents at time t: (i, i + 1) on even steps and (i - 1, i) on
  odd steps (eliminating checkerboard sublattice parity artifacts).
    - 0 active parents -> P(s_i = 1) = 0   (strict irreversible absorbing state)
    - 1 active parent  -> P(s_i = 1) = p_1
    - 2 active parents -> P(s_i = 1) = p_2
  where:
    - Bond DP (default): p_1 = p, p_2 = 2p - p^2  (p_c = 0.644700185)
    - Site DP          : p_1 = p, p_2 = p         (p_c = 0.70548515)

Universal 1+1D Directed Percolation critical exponents (Jensen 1999 / Hinrichsen 2000):
  - delta = beta / nu_parallel = 0.159464 (critical density & survival decay t^-delta)
  - beta  = 0.276486                      (supercritical density (p - p_c)^beta)
  - z     = nu_parallel / nu_perp = 1.580745

Physical invariant audits:
  1. Strict absorbing-state irreversibility (zero spontaneous reactivations).
  2. Active density bounds 0 <= rho(t) <= 1.
  3. Exact initial full-lattice density rho(0) = 1.
  4. Monotonicity of survival probability P_surv(t + 1) <= P_surv(t).
  5. Mean-field correlation bound rho_inf(p) <= rho_MF(p) + finite-size tolerance.
"""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult

# High-precision 1+1D DP universality class benchmarks (Jensen 1999; Hinrichsen 2000)
DP_1D_BOND_PC: float = 0.644700185
DP_1D_SITE_PC: float = 0.70548515
DP_1D_DELTA: float = 0.159464
DP_1D_BETA: float = 0.276486
DP_1D_Z: float = 1.580745


def exact_dp_critical_p(mode: str = "bond") -> float:
    """Return the benchmark 1+1D critical percolation threshold p_c for bond or site DP."""
    if mode == "bond":
        return DP_1D_BOND_PC
    if mode == "site":
        return DP_1D_SITE_PC
    raise ValueError(f"Unsupported DP mode '{mode}'; expected 'bond' or 'site'")


def dp_transition_probs(p: float, mode: str = "bond") -> tuple[float, float]:
    """Return Domany-Kinzel transition probabilities (p_1, p_2) for bond or site DP."""
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"Percolation probability p must lie in [0, 1], got {p}")
    if mode == "bond":
        return float(p), float(2.0 * p - p * p)
    if mode == "site":
        return float(p), float(p)
    raise ValueError(f"Unsupported DP mode '{mode}'; expected 'bond' or 'site'")


def exact_dp_mean_field_density(p: float, mode: str = "bond") -> float:
    """Exact uncorrelated mean-field stationary density rho_MF(p) for 1+1D bond or site DP."""
    p1, p2 = dp_transition_probs(p, mode=mode)
    # Fixed point of rho = 2 p1 rho (1 - rho) + p2 rho^2 -> rho * (2 p1 - 1 - (2 p1 - p2) rho) = 0
    if 2.0 * p1 <= 1.0:
        return 0.0
    denom = 2.0 * p1 - p2
    if denom <= 1e-15:
        return 1.0
    return float(min(1.0, max(0.0, (2.0 * p1 - 1.0) / denom)))


def _dk_step_vectorized(
    state: np.ndarray,
    p1: float,
    p2: float,
    shift: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Advance a batch of (n_runs, L) binary DP lattices by one parallel Domany-Kinzel step."""
    neighbor = np.roll(state, shift=shift, axis=1)
    parent_sum = state + neighbor  # values in {0, 1, 2}
    u = rng.random(state.shape, dtype=np.float64)
    next_state = np.zeros_like(state)
    next_state[(parent_sum == 1) & (u < p1)] = 1
    next_state[(parent_sum == 2) & (u < p2)] = 1
    return next_state


def fit_power_law_decay_exponent(
    times: np.ndarray,
    rho: np.ndarray,
    t_min: int,
    t_max: int,
) -> tuple[float, float]:
    """Fit effective decay exponent delta_eff from ln(rho) = c - delta_eff * ln(t).

    Returns:
        (delta_eff, delta_stderr)
    """
    mask = (times >= t_min) & (times <= t_max) & (rho > 1e-12)
    if int(np.sum(mask)) < 3:
        return 0.0, 0.0

    x = np.log(times[mask].astype(np.float64))
    y = np.log(rho[mask].astype(np.float64))
    n = len(x)
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    sxx = float(np.sum((x - x_mean) ** 2))
    if sxx <= 1e-15:
        return 0.0, 0.0

    slope = float(np.sum((x - x_mean) * (y - y_mean)) / sxx)
    intercept = y_mean - slope * x_mean
    resid = y - (intercept + slope * x)
    dof = max(n - 2, 1)
    slope_se = math.sqrt(float(np.sum(resid * resid)) / (dof * sxx))
    return float(-slope), float(slope_se)


class DirectedPercolation1DSolver:
    """1+1D Domany-Kinzel Directed Percolation absorbing-state phase transition solver."""

    name = "statphys.directed_percolation_1d"
    domain = "statphys"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        p = float(physics_cfg.get("p", DP_1D_BOND_PC))
        mode = str(physics_cfg.get("mode", "bond"))
        dp_transition_probs(p, mode=mode)

        length = int(grid_cfg.get("L", 128))
        n_steps = int(grid_cfg.get("n_steps", 200))
        n_runs = int(grid_cfg.get("n_runs", 32))
        n_seed_runs = int(grid_cfg.get("n_seed_runs", 64))
        if length < 16:
            raise ValueError("Lattice size L must be >= 16")
        if n_steps < 20:
            raise ValueError("n_steps must be >= 20")
        if n_runs < 4:
            raise ValueError("n_runs must be >= 4")
        if n_seed_runs < 4:
            raise ValueError("n_seed_runs must be >= 4")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, int, dict[str, Any]], None] | None = None,
    ) -> SimulationResult:
        self.validate_config(physics_cfg, grid_cfg)

        p = float(physics_cfg.get("p", DP_1D_BOND_PC))
        mode = str(physics_cfg.get("mode", "bond"))
        p1, p2 = dp_transition_probs(p, mode=mode)
        p_c = exact_dp_critical_p(mode=mode)
        rho_mf = exact_dp_mean_field_density(p, mode=mode)

        length = int(grid_cfg.get("L", 128))
        n_steps = int(grid_cfg.get("n_steps", 200))
        n_runs = int(grid_cfg.get("n_runs", 32))
        n_seed_runs = int(grid_cfg.get("n_seed_runs", 64))
        fit_t_min = int(grid_cfg.get("fit_t_min", max(5, n_steps // 10)))
        fit_t_max = int(grid_cfg.get("fit_t_max", n_steps))

        rng = np.random.default_rng(int(seed))

        if on_step is not None:
            on_step(1, 3, {"stage": "homogeneous_ensemble"})

        # ------------------------------------------------------------------
        # 1. Homogeneous full-lattice ensemble (rho(0) = 1)
        # ------------------------------------------------------------------
        state = np.ones((n_runs, length), dtype=np.int8)
        rho_traj = np.empty((n_runs, n_steps + 1), dtype=np.float64)
        rho_traj[:, 0] = np.mean(state, axis=1)

        absorbing_violations = 0
        was_absorbed = np.sum(state, axis=1) == 0

        for step in range(1, n_steps + 1):
            shift = -1 if (step % 2 == 1) else 1
            state = _dk_step_vectorized(state, p1=p1, p2=p2, shift=shift, rng=rng)
            active_counts = np.sum(state, axis=1)
            absorbing_violations += int(np.sum(was_absorbed & (active_counts > 0)))
            was_absorbed = active_counts == 0
            rho_traj[:, step] = active_counts / float(length)

        times = np.arange(0, n_steps + 1, dtype=np.int64)
        rho_mean = np.mean(rho_traj, axis=0)
        rho_stderr = np.std(rho_traj, axis=0, ddof=1) / math.sqrt(float(n_runs))
        homog_surv = np.mean(rho_traj > 0.0, axis=0)

        # Stationary density over final 25% of steps
        tail_start = max(1, int(0.75 * n_steps))
        per_run_tail = np.mean(rho_traj[:, tail_start:], axis=1)
        rho_inf = float(np.mean(per_run_tail))
        rho_inf_stderr = float(np.std(per_run_tail, ddof=1) / math.sqrt(float(n_runs)))

        delta_eff, delta_stderr = fit_power_law_decay_exponent(
            times=times,
            rho=rho_mean,
            t_min=fit_t_min,
            t_max=fit_t_max,
        )

        if on_step is not None:
            on_step(2, 3, {"stage": "single_seed_spreading"})

        # ------------------------------------------------------------------
        # 2. Single-seed spreading ensemble + 1+1D space-time cluster snapshot
        # ------------------------------------------------------------------
        seed_state = np.zeros((n_seed_runs, length), dtype=np.int8)
        center = length // 2
        seed_state[:, center] = 1

        seed_surv = np.empty(n_steps + 1, dtype=np.float64)
        seed_n_active = np.empty(n_steps + 1, dtype=np.float64)
        seed_surv[0] = 1.0
        seed_n_active[0] = 1.0

        # Record space-time kymograph for up to 120 time steps (for clean 1:1 plotting)
        snap_steps = min(n_steps, 120)
        # Track the first 8 runs to pick the longest-surviving cluster for visualization
        n_track = min(8, n_seed_runs)
        tracked = np.zeros((n_track, snap_steps + 1, length), dtype=np.int8)
        tracked[:, 0, :] = seed_state[:n_track, :]

        seed_was_absorbed = np.zeros(n_seed_runs, dtype=bool)
        for step in range(1, n_steps + 1):
            shift = -1 if (step % 2 == 1) else 1
            seed_state = _dk_step_vectorized(seed_state, p1=p1, p2=p2, shift=shift, rng=rng)
            counts = np.sum(seed_state, axis=1)
            absorbing_violations += int(np.sum(seed_was_absorbed & (counts > 0)))
            seed_was_absorbed = counts == 0
            seed_surv[step] = float(np.mean(counts > 0))
            seed_n_active[step] = float(np.mean(counts))
            if step <= snap_steps:
                tracked[:, step, :] = seed_state[:n_track, :]

        # Pick the tracked realization with the largest total space-time mass for Panel (c)
        best_idx = int(np.argmax(np.sum(tracked, axis=(1, 2))))
        cluster_snapshot = tracked[best_idx].astype(np.int8)

        final_seed_surv = float(seed_surv[-1])
        final_seed_surv_stderr = math.sqrt(
            max(final_seed_surv * (1.0 - final_seed_surv), 0.0) / float(n_seed_runs)
        )

        # Invariant residuals
        density_bounds_err = float(
            max(np.max(np.maximum(rho_traj - 1.0, 0.0)), np.max(np.maximum(-rho_traj, 0.0)))
        )
        initial_density_err = float(abs(rho_mean[0] - 1.0))
        homog_mono_err = float(np.max(np.maximum(np.diff(homog_surv), 0.0)))
        seed_mono_err = float(np.max(np.maximum(np.diff(seed_surv), 0.0)))
        survival_mono_err = max(homog_mono_err, seed_mono_err)
        mean_field_excess = float(max(0.0, rho_inf - rho_mf))

        if on_step is not None:
            on_step(3, 3, {"stage": "complete"})

        arrays: dict[str, np.ndarray] = {
            "times": times,
            "rho_mean": rho_mean.astype(np.float64),
            "rho_stderr": rho_stderr.astype(np.float64),
            "homog_survival": homog_surv.astype(np.float64),
            "seed_survival": seed_surv.astype(np.float64),
            "seed_n_active": seed_n_active.astype(np.float64),
            "cluster_snapshot": cluster_snapshot,
            "p": np.array(p, dtype=np.float64),
            "p_c": np.array(p_c, dtype=np.float64),
            "rho_mf": np.array(rho_mf, dtype=np.float64),
            "rho_inf": np.array(rho_inf, dtype=np.float64),
            "rho_inf_stderr": np.array(rho_inf_stderr, dtype=np.float64),
            "delta_eff": np.array(delta_eff, dtype=np.float64),
            "delta_stderr": np.array(delta_stderr, dtype=np.float64),
            "final_seed_survival": np.array(final_seed_surv, dtype=np.float64),
            "final_seed_survival_stderr": np.array(final_seed_surv_stderr, dtype=np.float64),
            "L": np.array(length, dtype=np.int64),
            "n_steps": np.array(n_steps, dtype=np.int64),
            "mode_code": np.array(0 if mode == "bond" else 1, dtype=np.int64),
        }

        metadata: dict[str, Any] = {
            "solver": self.name,
            "mode": mode,
            "p": p,
            "p1": p1,
            "p2": p2,
            "p_c": p_c,
            "rho_mf": rho_mf,
            "L": length,
            "n_steps": n_steps,
            "n_runs": n_runs,
            "n_seed_runs": n_seed_runs,
            "rho_inf": rho_inf,
            "rho_inf_stderr": rho_inf_stderr,
            "delta_eff": delta_eff,
            "delta_stderr": delta_stderr,
            "final_seed_survival": final_seed_surv,
            "final_seed_survival_stderr": final_seed_surv_stderr,
            "absorbing_state_violations": float(absorbing_violations),
            "density_bounds_err": density_bounds_err,
            "initial_density_err": initial_density_err,
            "survival_monotonicity_err": survival_mono_err,
            "mean_field_excess": mean_field_excess,
        }
        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data=arrays,
            metadata=metadata,
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        meta = result.metadata
        abs_viol = float(meta["absorbing_state_violations"])
        bounds_err = float(meta["density_bounds_err"])
        init_err = float(meta["initial_density_err"])
        mono_err = float(meta["survival_monotonicity_err"])
        mf_excess = float(meta["mean_field_excess"])

        max_abs = float(thresholds.get("max_absorbing_violations", 0.0))
        max_bounds = float(thresholds.get("max_density_bounds_err", 1e-12))
        max_init = float(thresholds.get("max_initial_density_err", 1e-12))
        max_mono = float(thresholds.get("max_survival_monotonicity_err", 1e-12))
        max_mf = float(thresholds.get("max_mean_field_excess", 0.05))

        warnings: list[str] = []
        if abs_viol > max_abs:
            warnings.append(
                f"Absorbing-state reactivation violations {abs_viol:.0f} exceed {max_abs:.0f}"
            )
        if bounds_err > max_bounds:
            warnings.append(f"Density bounds error {bounds_err:.3e} exceeds {max_bounds:.3e}")
        if init_err > max_init:
            warnings.append(f"Initial density error {init_err:.3e} exceeds {max_init:.3e}")
        if mono_err > max_mono:
            warnings.append(
                f"Survival probability monotonicity error {mono_err:.3e} exceeds {max_mono:.3e}"
            )
        if mf_excess > max_mf:
            warnings.append(
                f"Stationary density exceeds mean-field bound by {mf_excess:.3e} (> {max_mf:.3e})"
            )

        return AuditReport(
            passed=len(warnings) == 0,
            residuals={
                "absorbing_state_violations": abs_viol,
                "density_bounds_err": bounds_err,
                "initial_density_err": init_err,
                "survival_monotonicity_err": mono_err,
                "mean_field_excess": mf_excess,
            },
            thresholds={
                "max_absorbing_violations": max_abs,
                "max_density_bounds_err": max_bounds,
                "max_initial_density_err": max_init,
                "max_survival_monotonicity_err": max_mono,
                "max_mean_field_excess": max_mf,
            },
            warnings=warnings,
        )


class DPStationaryDensityObservable:
    """Late-time active site density rho_inf of the 1+1D directed percolation lattice."""

    name = "statphys.dp_stationary_density"
    units = "dimensionless"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        del kwargs
        return ObservableValue(
            name=self.name,
            value=float(result.metadata["rho_inf"]),
            stderr=float(result.metadata["rho_inf_stderr"]),
            units=self.units,
            latex_macro=r"\DPStationaryDensity",
        )


class DPDecayExponentObservable:
    """Effective critical density decay exponent delta_eff from log-log fit of rho(t)."""

    name = "statphys.dp_decay_exponent"
    units = "dimensionless"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        del kwargs
        return ObservableValue(
            name=self.name,
            value=float(result.metadata["delta_eff"]),
            stderr=float(result.metadata["delta_stderr"]),
            units=self.units,
            latex_macro=r"\DPDecayExponent",
        )


class DPSurvivalProbObservable:
    """Final single-seed cluster survival probability P_seed(T)."""

    name = "statphys.dp_survival_prob"
    units = "dimensionless"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        del kwargs
        return ObservableValue(
            name=self.name,
            value=float(result.metadata["final_seed_survival"]),
            stderr=float(result.metadata["final_seed_survival_stderr"]),
            units=self.units,
            latex_macro=r"\DPSurvivalProb",
        )
