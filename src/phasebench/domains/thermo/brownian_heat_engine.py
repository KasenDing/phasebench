"""1D overdamped Brownian stochastic heat engine solver, exact moment theory, and observables.

Models an overdamped Brownian particle in a time-periodic harmonic optical trap
V(x, t) = 0.5 * kappa(t) * x^2 coupled to a hot/cold thermal bath T(t) (k_B = 1):

    gamma * dx/dt = -kappa(t) * x + sqrt(2 * gamma * T(t)) * xi(t).

Supports both the four-stroke stochastic Carnot cycle (Schmiedl & Seifert 2008;
Martinez et al. 2016) and the stochastic Stirling cycle (Blickle & Bechinger 2012).
"""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult


def carnot_efficiency(t_hot: float, t_cold: float) -> float:
    """Exact Carnot efficiency eta_C = 1 - T_cold / T_hot."""
    if t_hot <= 0.0 or t_cold <= 0.0 or t_cold >= t_hot:
        raise ValueError("Require 0 < T_cold < T_hot")
    return float(1.0 - t_cold / t_hot)


def curzon_ahlborn_efficiency(t_hot: float, t_cold: float) -> float:
    """Curzon-Ahlborn efficiency at maximum power eta_CA = 1 - sqrt(T_cold / T_hot)."""
    if t_hot <= 0.0 or t_cold <= 0.0 or t_cold >= t_hot:
        raise ValueError("Require 0 < T_cold < T_hot")
    return float(1.0 - math.sqrt(t_cold / t_hot))


def schmiedl_seifert_emp(t_hot: float, t_cold: float, alpha: float = 0.5) -> float:
    """Schmiedl-Seifert efficiency at maximum power eta_SS = eta_C / (2 - alpha * eta_C)."""
    eta_c = carnot_efficiency(t_hot, t_cold)
    return float(eta_c / (2.0 - alpha * eta_c))


def quasistatic_efficiency(
    t_hot: float,
    t_cold: float,
    k_max: float,
    k_min: float,
    protocol: str = "carnot",
) -> float:
    """Exact quasistatic (tau -> infinity) efficiency for Carnot or Stirling cycle."""
    eta_c = carnot_efficiency(t_hot, t_cold)
    if protocol == "carnot":
        return eta_c
    if protocol == "stirling":
        ln_r = math.log(k_max / k_min)
        return float(eta_c / (1.0 + eta_c / ln_r))
    raise ValueError(f"Unsupported protocol: {protocol!r}")


def _build_cycle_schedule(
    t_hot: float,
    t_cold: float,
    k_max: float,
    k_min: float,
    cycle_period: float,
    steps_per_stroke: int,
    protocol: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float]:
    """Construct discrete stiffness and temperature schedules over one cycle.

    Returns:
        t_grid: shape (2 * steps_per_stroke + 1,) time coordinates within [0, cycle_period]
        kappa_hot: shape (steps_per_stroke + 1,) stiffness along hot isothermal stroke
        kappa_cold: shape (steps_per_stroke + 1,) stiffness along cold isothermal stroke
        k_a, k_b, k_c, k_d: four cycle vertex stiffnesses
    """
    k_a = k_max
    k_b = k_min
    if protocol == "carnot":
        ratio = t_cold / t_hot
        k_c = k_b * ratio
        k_d = k_a * ratio
    elif protocol == "stirling":
        k_c = k_b
        k_d = k_a
    else:
        raise ValueError(f"Unsupported protocol: {protocol!r}")

    kappa_hot = np.linspace(k_a, k_b, steps_per_stroke + 1, dtype=np.float64)
    kappa_cold = np.linspace(k_c, k_d, steps_per_stroke + 1, dtype=np.float64)
    t_grid = np.linspace(0.0, cycle_period, 2 * steps_per_stroke + 1, dtype=np.float64)
    return t_grid, kappa_hot, kappa_cold, k_a, k_b, k_c, k_d


def solve_exact_periodic_moments(
    t_hot: float,
    t_cold: float,
    k_max: float,
    k_min: float,
    gamma: float,
    cycle_period: float,
    steps_per_stroke: int = 200,
    protocol: str = "carnot",
) -> dict[str, Any]:
    """Solve the exact periodic steady-state variance v(t) = <x^2(t)> and energetics.

    Uses the exact splitting step (stiffness jump at fixed x followed by exact OU
    thermalization over dt), which preserves the discrete First and Second Laws
    to machine precision and admits a closed-form periodic fixed point v(tau) = v(0).
    """
    t_grid, kappa_hot, kappa_cold, k_a, k_b, k_c, k_d = _build_cycle_schedule(
        t_hot, t_cold, k_max, k_min, cycle_period, steps_per_stroke, protocol
    )
    dt = (0.5 * cycle_period) / steps_per_stroke

    # Propagate affine map v(tau) = A_cyc * v(0) + B_cyc across one full cycle
    a_cyc = 1.0
    b_cyc = 0.0
    for n in range(steps_per_stroke):
        k_next = float(kappa_hot[n + 1])
        decay = math.exp(-2.0 * k_next * dt / gamma)
        a_cyc *= decay
        b_cyc = decay * b_cyc + (t_hot / k_next) * (1.0 - decay)
    for n in range(steps_per_stroke):
        k_next = float(kappa_cold[n + 1])
        decay = math.exp(-2.0 * k_next * dt / gamma)
        a_cyc *= decay
        b_cyc = decay * b_cyc + (t_cold / k_next) * (1.0 - decay)

    v0 = b_cyc / (1.0 - a_cyc)

    # Trace exact periodic variance profile and accumulate energetics
    v_profile = np.empty(2 * steps_per_stroke + 1, dtype=np.float64)
    k_profile = np.empty(2 * steps_per_stroke + 1, dtype=np.float64)
    v_curr = v0
    v_profile[0] = v_curr
    k_profile[0] = k_a

    w_hot = 0.0
    q_hot = 0.0
    for n in range(steps_per_stroke):
        k_prev = float(kappa_hot[n])
        k_next = float(kappa_hot[n + 1])
        # Step A: stiffness change at fixed x -> extracted work = -0.5*(k_next - k_prev)*v
        w_hot += -0.5 * (k_next - k_prev) * v_curr
        # Step B: OU thermalization at (k_next, T_hot) -> heat = 0.5*k_next*(v_next - v_curr)
        decay = math.exp(-2.0 * k_next * dt / gamma)
        v_next = decay * v_curr + (t_hot / k_next) * (1.0 - decay)
        q_hot += 0.5 * k_next * (v_next - v_curr)
        v_curr = v_next
        v_profile[n + 1] = v_curr
        k_profile[n + 1] = k_next

    # Adiabatic/isochoric jump B -> C at fixed x (Q = 0)
    w_jump_bc = -0.5 * (k_c - k_b) * v_curr

    w_cold = 0.0
    q_cold = 0.0
    for n in range(steps_per_stroke):
        k_prev = float(kappa_cold[n])
        k_next = float(kappa_cold[n + 1])
        w_cold += -0.5 * (k_next - k_prev) * v_curr
        decay = math.exp(-2.0 * k_next * dt / gamma)
        v_next = decay * v_curr + (t_cold / k_next) * (1.0 - decay)
        q_cold += 0.5 * k_next * (v_next - v_curr)
        v_curr = v_next
        v_profile[steps_per_stroke + n + 1] = v_curr
        k_profile[steps_per_stroke + n + 1] = k_next

    # Adiabatic/isochoric jump D -> A at fixed x (Q = 0)
    w_jump_da = -0.5 * (k_a - k_d) * v_curr

    w_out = w_hot + w_jump_bc + w_cold + w_jump_da
    power = w_out / cycle_period
    efficiency = (w_out / q_hot) if q_hot > 0.0 else 0.0
    entropy_prod_cycle = -(q_hot / t_hot) - (q_cold / t_cold)
    entropy_prod_rate = entropy_prod_cycle / cycle_period

    return {
        "t_cycle": t_grid,
        "kappa_cycle": k_profile,
        "variance_exact": v_profile,
        "v0_exact": float(v0),
        "work_out_exact": float(w_out),
        "q_hot_exact": float(q_hot),
        "q_cold_exact": float(q_cold),
        "power_exact": float(power),
        "efficiency_exact": float(efficiency),
        "entropy_prod_cycle_exact": float(entropy_prod_cycle),
        "entropy_prod_rate_exact": float(entropy_prod_rate),
    }


class BrownianHeatEngine1DSolver:
    """Overdamped Langevin solver for a 1D Brownian stochastic heat engine."""

    name = "thermo.brownian_heat_engine_1d"
    domain = "thermo"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        t_hot = float(physics_cfg.get("T_hot", 3.0))
        t_cold = float(physics_cfg.get("T_cold", 1.0))
        k_max = float(physics_cfg.get("k_max", 6.0))
        k_min = float(physics_cfg.get("k_min", 2.0))
        gamma = float(physics_cfg.get("gamma", 1.0))
        cycle_period = float(physics_cfg.get("cycle_period", 2.0))
        protocol = str(physics_cfg.get("protocol", "carnot"))

        if t_cold <= 0.0 or t_hot <= t_cold:
            raise ValueError("Require 0 < T_cold < T_hot")
        if k_min <= 0.0 or k_max <= k_min:
            raise ValueError("Require 0 < k_min < k_max")
        if gamma <= 0.0:
            raise ValueError("gamma must be positive")
        if cycle_period <= 0.0:
            raise ValueError("cycle_period must be positive")
        if protocol not in {"carnot", "stirling"}:
            raise ValueError("protocol must be 'carnot' or 'stirling'")

        steps_per_stroke = int(grid_cfg.get("steps_per_stroke", 120))
        warmup_cycles = int(grid_cfg.get("warmup_cycles", 6))
        measure_cycles = int(grid_cfg.get("measure_cycles", 20))
        n_traj = int(grid_cfg.get("n_trajectories", 400))

        if steps_per_stroke < 10:
            raise ValueError("steps_per_stroke must be at least 10")
        if warmup_cycles < 0:
            raise ValueError("warmup_cycles must be non-negative")
        if measure_cycles < 1:
            raise ValueError("measure_cycles must be at least 1")
        if n_traj < 2:
            raise ValueError("n_trajectories must be at least 2")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, int, dict[str, Any]], None] | None = None,
    ) -> SimulationResult:
        self.validate_config(physics_cfg, grid_cfg)

        t_hot = float(physics_cfg.get("T_hot", 3.0))
        t_cold = float(physics_cfg.get("T_cold", 1.0))
        k_max = float(physics_cfg.get("k_max", 6.0))
        k_min = float(physics_cfg.get("k_min", 2.0))
        gamma = float(physics_cfg.get("gamma", 1.0))
        cycle_period = float(physics_cfg.get("cycle_period", 2.0))
        protocol = str(physics_cfg.get("protocol", "carnot"))

        steps_per_stroke = int(grid_cfg.get("steps_per_stroke", 120))
        warmup_cycles = int(grid_cfg.get("warmup_cycles", 6))
        measure_cycles = int(grid_cfg.get("measure_cycles", 20))
        n_traj = int(grid_cfg.get("n_trajectories", 400))

        exact = solve_exact_periodic_moments(
            t_hot=t_hot,
            t_cold=t_cold,
            k_max=k_max,
            k_min=k_min,
            gamma=gamma,
            cycle_period=cycle_period,
            steps_per_stroke=steps_per_stroke,
            protocol=protocol,
        )

        _, kappa_hot, kappa_cold, k_a, k_b, k_c, k_d = _build_cycle_schedule(
            t_hot, t_cold, k_max, k_min, cycle_period, steps_per_stroke, protocol
        )
        dt = (0.5 * cycle_period) / steps_per_stroke

        # Precompute exact OU propagators for hot and cold strokes
        a_hot = np.exp(-kappa_hot[1:] * dt / gamma)
        s_hot = np.sqrt((t_hot / kappa_hot[1:]) * (1.0 - a_hot * a_hot))
        dk_hot = kappa_hot[1:] - kappa_hot[:-1]

        a_cold = np.exp(-kappa_cold[1:] * dt / gamma)
        s_cold = np.sqrt((t_cold / kappa_cold[1:]) * (1.0 - a_cold * a_cold))
        dk_cold = kappa_cold[1:] - kappa_cold[:-1]

        rng = np.random.default_rng(seed)
        # Initialize from exact periodic steady-state Gaussian distribution
        x = rng.normal(0.0, math.sqrt(exact["v0_exact"]), size=n_traj)

        def _advance_one_cycle(
            x_state: np.ndarray, record: bool
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
            w_out_traj = np.zeros(n_traj, dtype=np.float64)
            q_hot_traj = np.zeros(n_traj, dtype=np.float64)
            q_cold_traj = np.zeros(n_traj, dtype=np.float64)
            var_trace = np.empty(2 * steps_per_stroke + 1, dtype=np.float64) if record else None
            if var_trace is not None:
                var_trace[0] = float(np.mean(x_state * x_state))

            # Stroke 1: Hot isothermal expansion
            for n in range(steps_per_stroke):
                x2 = x_state * x_state
                w_out_traj += -0.5 * dk_hot[n] * x2
                x_next = a_hot[n] * x_state + s_hot[n] * rng.standard_normal(n_traj)
                q_hot_traj += 0.5 * kappa_hot[n + 1] * (x_next * x_next - x2)
                x_state = x_next
                if var_trace is not None:
                    var_trace[n + 1] = float(np.mean(x_state * x_state))

            # Jump B -> C at fixed x
            w_out_traj += -0.5 * (k_c - k_b) * (x_state * x_state)

            # Stroke 3: Cold isothermal compression
            for n in range(steps_per_stroke):
                x2 = x_state * x_state
                w_out_traj += -0.5 * dk_cold[n] * x2
                x_next = a_cold[n] * x_state + s_cold[n] * rng.standard_normal(n_traj)
                q_cold_traj += 0.5 * kappa_cold[n + 1] * (x_next * x_next - x2)
                x_state = x_next
                if var_trace is not None:
                    var_trace[steps_per_stroke + n + 1] = float(np.mean(x_state * x_state))

            # Jump D -> A at fixed x
            w_out_traj += -0.5 * (k_a - k_d) * (x_state * x_state)
            return x_state, w_out_traj, q_hot_traj, q_cold_traj, var_trace

        # Warmup cycles
        for _ in range(warmup_cycles):
            x, _, _, _, _ = _advance_one_cycle(x, record=False)

        # Measurement cycles
        u_start = 0.5 * k_a * (x * x)
        work_per_traj = np.zeros(n_traj, dtype=np.float64)
        q_hot_per_traj = np.zeros(n_traj, dtype=np.float64)
        q_cold_per_traj = np.zeros(n_traj, dtype=np.float64)
        var_accum = np.zeros(2 * steps_per_stroke + 1, dtype=np.float64)

        for cyc in range(measure_cycles):
            x, w_c, qh_c, qc_c, v_tr = _advance_one_cycle(x, record=True)
            work_per_traj += w_c
            q_hot_per_traj += qh_c
            q_cold_per_traj += qc_c
            assert v_tr is not None
            var_accum += v_tr
            if on_step is not None:
                on_step(cyc + 1, measure_cycles, {"mean_work_cycle": float(np.mean(w_c))})

        u_end = 0.5 * k_a * (x * x)
        delta_u_per_cycle = (u_end - u_start) / measure_cycles

        # Cycle-averaged per-trajectory quantities
        w_cycle_traj = work_per_traj / measure_cycles
        qh_cycle_traj = q_hot_per_traj / measure_cycles
        qc_cycle_traj = q_cold_per_traj / measure_cycles
        power_traj = w_cycle_traj / cycle_period
        entropy_rate_traj = (-(qh_cycle_traj / t_hot) - (qc_cycle_traj / t_cold)) / cycle_period
        var_mc = var_accum / measure_cycles

        w_mean = float(np.mean(w_cycle_traj))
        qh_mean = float(np.mean(qh_cycle_traj))
        qc_mean = float(np.mean(qc_cycle_traj))
        du_mean = float(np.mean(delta_u_per_cycle))
        power_mean = w_mean / cycle_period
        eff_mean = (w_mean / qh_mean) if qh_mean > 0.0 else 0.0
        sdot_mean = float(np.mean(entropy_rate_traj))

        eta_c = carnot_efficiency(t_hot, t_cold)
        eta_ca = curzon_ahlborn_efficiency(t_hot, t_cold)
        eta_ss = schmiedl_seifert_emp(t_hot, t_cold)
        eta_qs = quasistatic_efficiency(t_hot, t_cold, k_max, k_min, protocol)

        data = {
            "t_cycle": exact["t_cycle"],
            "kappa_cycle": exact["kappa_cycle"],
            "variance_mc": var_mc,
            "variance_exact": exact["variance_exact"],
            "work_cycle_samples": w_cycle_traj,
            "q_hot_cycle_samples": qh_cycle_traj,
            "q_cold_cycle_samples": qc_cycle_traj,
            "power_samples": power_traj,
            "entropy_rate_samples": entropy_rate_traj,
            "delta_u_cycle_samples": delta_u_per_cycle,
            "cycle_period": np.float64(cycle_period),
            "T_hot": np.float64(t_hot),
            "T_cold": np.float64(t_cold),
            "power_exact": np.float64(exact["power_exact"]),
            "efficiency_exact": np.float64(exact["efficiency_exact"]),
            "entropy_prod_rate_exact": np.float64(exact["entropy_prod_rate_exact"]),
            "carnot_efficiency": np.float64(eta_c),
            "curzon_ahlborn_efficiency": np.float64(eta_ca),
            "schmiedl_seifert_emp": np.float64(eta_ss),
            "quasistatic_efficiency": np.float64(eta_qs),
        }
        metadata = {
            "T_hot": t_hot,
            "T_cold": t_cold,
            "k_max": k_max,
            "k_min": k_min,
            "gamma": gamma,
            "cycle_period": cycle_period,
            "protocol": protocol,
            "steps_per_stroke": steps_per_stroke,
            "measure_cycles": measure_cycles,
            "n_trajectories": n_traj,
            "work_out_mean": w_mean,
            "q_hot_mean": qh_mean,
            "q_cold_mean": qc_mean,
            "delta_u_mean": du_mean,
            "power_mean": power_mean,
            "efficiency_mean": eff_mean,
            "entropy_prod_rate_mean": sdot_mean,
            "work_out_exact": exact["work_out_exact"],
            "q_hot_exact": exact["q_hot_exact"],
            "q_cold_exact": exact["q_cold_exact"],
            "power_exact": exact["power_exact"],
            "efficiency_exact": exact["efficiency_exact"],
            "entropy_prod_rate_exact": exact["entropy_prod_rate_exact"],
            "carnot_efficiency": eta_c,
            "curzon_ahlborn_efficiency": eta_ca,
            "schmiedl_seifert_emp": eta_ss,
            "quasistatic_efficiency": eta_qs,
        }
        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data=data,
            metadata=metadata,
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        """Audit discrete First Law, Second Law entropy production, Carnot bound, and exact power."""
        w_cycle = np.asarray(result.data["work_cycle_samples"], dtype=np.float64)
        qh_cycle = np.asarray(result.data["q_hot_cycle_samples"], dtype=np.float64)
        qc_cycle = np.asarray(result.data["q_cold_cycle_samples"], dtype=np.float64)
        du_cycle = np.asarray(result.data["delta_u_cycle_samples"], dtype=np.float64)
        power_samples = np.asarray(result.data["power_samples"], dtype=np.float64)
        sdot_samples = np.asarray(result.data["entropy_rate_samples"], dtype=np.float64)

        power_exact = float(result.data["power_exact"])
        sdot_exact = float(result.data["entropy_prod_rate_exact"])
        eta_c = float(result.data["carnot_efficiency"])

        max_first_law = float(thresholds.get("max_first_law_residual", 1e-10))
        max_second_law = float(thresholds.get("max_second_law_violation", 1e-3))
        max_carnot_excess = float(thresholds.get("max_carnot_excess", 0.05))
        max_power_mismatch = float(thresholds.get("max_exact_power_mismatch", 0.20))

        applied_thresholds = {
            "max_first_law_residual": max_first_law,
            "max_second_law_violation": max_second_law,
            "max_carnot_excess": max_carnot_excess,
            "max_exact_power_mismatch": max_power_mismatch,
        }

        nonfinite = float(
            np.sum(~np.isfinite(w_cycle))
            + np.sum(~np.isfinite(qh_cycle))
            + np.sum(~np.isfinite(qc_cycle))
            + np.sum(~np.isfinite(power_samples))
            + np.sum(~np.isfinite(sdot_samples))
        )
        if w_cycle.size < 2 or nonfinite > 0.0:
            return AuditReport(
                passed=False,
                residuals={
                    "nonfinite_count": nonfinite,
                    "first_law_residual": float("inf"),
                    "second_law_violation": float("inf"),
                    "carnot_bound_excess": float("inf"),
                    "exact_power_mismatch": float("inf"),
                },
                thresholds=applied_thresholds,
                warnings=("Insufficient or non-finite Brownian heat engine trajectory samples.",),
            )

        first_law_res = float(np.max(np.abs(qh_cycle + qc_cycle - w_cycle - du_cycle)))
        w_mean = float(np.mean(w_cycle))
        qh_mean = float(np.mean(qh_cycle))
        power_mean = float(np.mean(power_samples))
        eff_mean = (w_mean / qh_mean) if qh_mean > 0.0 else 0.0
        sdot_mean = float(np.mean(sdot_samples))

        second_law_viol = float(max(0.0, -sdot_exact, -sdot_mean))
        carnot_excess = float(max(0.0, eff_mean - eta_c)) if w_mean > 0.0 else 0.0
        power_rel_err = float(abs(power_mean - power_exact) / max(abs(power_exact), 0.05))

        warnings: list[str] = []
        if first_law_res > max_first_law:
            warnings.append(
                f"Discrete First Law residual {first_law_res:.2e} exceeds {max_first_law:.2e}"
            )
        if second_law_viol > max_second_law:
            warnings.append(
                f"Second Law violation {second_law_viol:.4f} exceeds {max_second_law:.4f}"
            )
        if carnot_excess > max_carnot_excess:
            warnings.append(
                f"Efficiency {eff_mean:.4f} exceeds Carnot limit {eta_c:.4f} by {carnot_excess:.4f}"
            )
        if power_rel_err > max_power_mismatch:
            warnings.append(
                f"MC power {power_mean:.4f} deviates from exact {power_exact:.4f} "
                f"(rel err {power_rel_err:.3f} > {max_power_mismatch:.3f})"
            )

        return AuditReport(
            passed=len(warnings) == 0,
            residuals={
                "nonfinite_count": 0.0,
                "first_law_residual": first_law_res,
                "second_law_violation": second_law_viol,
                "carnot_bound_excess": carnot_excess,
                "exact_power_mismatch": power_rel_err,
            },
            thresholds=applied_thresholds,
            warnings=tuple(warnings),
        )


class HeatEnginePowerObservable:
    """Mean output power P = <W_out> / tau of the Brownian heat engine."""

    name = "thermo.heat_engine_power"
    domain = "thermo"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        samples = np.asarray(result.data["power_samples"], dtype=np.float64)
        if samples.size < 2 or not np.all(np.isfinite(samples)):
            raise ValueError("power_samples must contain at least 2 finite samples")
        mean = float(np.mean(samples))
        stderr = float(np.std(samples, ddof=1) / math.sqrt(samples.size))
        return ObservableValue(
            name=self.name,
            value=mean,
            stderr=stderr,
            units="kBT/tau",
            latex_macro=r"\EnginePower",
        )


class HeatEngineEfficiencyObservable:
    """Thermodynamic efficiency eta = <W_out> / <Q_h> with bootstrap uncertainty."""

    name = "thermo.heat_engine_efficiency"
    domain = "thermo"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        n_boot = int(params.get("n_bootstrap", 200))
        boot_seed = int(params.get("bootstrap_seed", 7))

        w = np.asarray(result.data["work_cycle_samples"], dtype=np.float64)
        qh = np.asarray(result.data["q_hot_cycle_samples"], dtype=np.float64)
        if w.size < 2 or w.size != qh.size:
            raise ValueError("work_cycle_samples and q_hot_cycle_samples must have equal length >= 2")
        if not np.all(np.isfinite(w)) or not np.all(np.isfinite(qh)):
            raise ValueError("work_cycle_samples and q_hot_cycle_samples must be finite")

        qh_mean = float(np.mean(qh))
        val = float(np.mean(w) / qh_mean) if qh_mean > 0.0 else 0.0

        stderr = 0.0
        if n_boot > 1 and qh_mean > 0.0:
            rng = np.random.default_rng(boot_seed)
            idx = rng.integers(0, w.size, size=(n_boot, w.size))
            w_b = np.mean(w[idx], axis=1)
            qh_b = np.mean(qh[idx], axis=1)
            valid = qh_b > 0.0
            if np.sum(valid) > 1:
                stderr = float(np.std(w_b[valid] / qh_b[valid], ddof=1))

        return ObservableValue(
            name=self.name,
            value=val,
            stderr=stderr,
            units="dimensionless",
            latex_macro=r"\EngineEfficiency",
        )


class HeatEngineEntropyProductionObservable:
    """Mean total entropy production rate dS_tot/dt = (-<Q_h>/T_h - <Q_c>/T_c) / tau."""

    name = "thermo.heat_engine_entropy_production"
    domain = "thermo"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        samples = np.asarray(result.data["entropy_rate_samples"], dtype=np.float64)
        if samples.size < 2 or not np.all(np.isfinite(samples)):
            raise ValueError("entropy_rate_samples must contain at least 2 finite samples")
        mean = float(np.mean(samples))
        stderr = float(np.std(samples, ddof=1) / math.sqrt(samples.size))
        return ObservableValue(
            name=self.name,
            value=mean,
            stderr=stderr,
            units="kB/tau",
            latex_macro=r"\EngineEntropyProd",
        )
