"""1D overdamped flashing Brownian ratchet non-equilibrium transport solver and observables."""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult


def ratchet_potential(
    x: np.ndarray | float,
    barrier_height: float,
    period: float,
    asymmetry: float = 1.0,
) -> np.ndarray | float:
    """Smooth two-harmonic asymmetric ratchet potential U(x).

    U(x) = U0 * [sin(2*pi*x/L) + (alpha / 4) * sin(4*pi*x/L)].
    """
    theta = (2.0 * math.pi / period) * np.asarray(x, dtype=np.float64)
    val = barrier_height * (np.sin(theta) + 0.25 * asymmetry * np.sin(2.0 * theta))
    if np.ndim(x) == 0:
        return float(val)
    return val


def ratchet_force(
    x: np.ndarray | float,
    barrier_height: float,
    period: float,
    asymmetry: float = 1.0,
) -> np.ndarray | float:
    """Deterministic ratchet force F(x) = -dU/dx."""
    k = 2.0 * math.pi / period
    theta = k * np.asarray(x, dtype=np.float64)
    val = -k * barrier_height * (np.cos(theta) + 0.5 * asymmetry * np.cos(2.0 * theta))
    if np.ndim(x) == 0:
        return float(val)
    return val


def exact_ratchet_barrier(barrier_height: float, asymmetry: float = 1.0) -> float:
    """Exact peak-to-trough barrier Delta U = U_max - U_min of the two-harmonic ratchet."""
    if barrier_height <= 0.0:
        return 0.0
    # Stationary points satisfy cos(theta) + (alpha/2) * cos(2*theta) = 0
    # => alpha * c^2 + c - alpha/2 = 0, with c = alpha / (1 + sqrt(1 + 2*alpha^2)).
    c = asymmetry / (1.0 + math.sqrt(1.0 + 2.0 * asymmetry * asymmetry))
    max_val = math.sqrt(max(0.0, 1.0 - c * c)) * (1.0 + 0.5 * asymmetry * c)
    return float(2.0 * barrier_height * max_val)


def exact_free_diffusion_drift(external_force: float, gamma: float) -> float:
    """Exact overdamped drift velocity v = F_ext / gamma in the free-diffusion limit (U0 = 0)."""
    return float(external_force / gamma)


def exact_free_diffusion_variance(k_bt: float, gamma: float, elapsed_time: float) -> float:
    """Exact free-diffusion displacement variance Var(dx) = 2 * (kBT / gamma) * t."""
    return float(2.0 * (k_bt / gamma) * elapsed_time)


class FlashingRatchet1DSolver:
    """Overdamped Langevin solver for a periodically flashing 1D Brownian ratchet."""

    name = "thermo.flashing_ratchet_1d"
    domain = "thermo"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        barrier = float(physics_cfg.get("barrier_height", 2.5))
        period = float(physics_cfg.get("period", 1.0))
        k_bt = float(physics_cfg.get("kBT", 0.5))
        gamma = float(physics_cfg.get("gamma", 1.0))
        flash_period = float(physics_cfg.get("flash_period", 0.4))
        duty_cycle = float(physics_cfg.get("duty_cycle", 0.5))

        if barrier < 0.0:
            raise ValueError("barrier_height must be non-negative")
        if period <= 0.0:
            raise ValueError("period must be positive")
        if k_bt <= 0.0:
            raise ValueError("kBT must be positive")
        if gamma <= 0.0:
            raise ValueError("gamma must be positive")
        if flash_period <= 0.0:
            raise ValueError("flash_period must be positive")
        if not (0.0 <= duty_cycle <= 1.0):
            raise ValueError("duty_cycle must lie in [0, 1]")

        dt = float(grid_cfg.get("dt", 0.0015))
        warmup_time = float(grid_cfg.get("warmup_time", 2.0))
        measure_time = float(grid_cfg.get("measure_time", 12.0))
        n_traj = int(grid_cfg.get("n_trajectories", 400))
        record_every = int(grid_cfg.get("record_every", 50))

        if dt <= 0.0:
            raise ValueError("dt must be positive")
        if warmup_time < 0.0:
            raise ValueError("warmup_time must be non-negative")
        if measure_time <= 0.0:
            raise ValueError("measure_time must be positive")
        if n_traj < 2:
            raise ValueError("n_trajectories must be at least 2")
        if record_every <= 0:
            raise ValueError("record_every must be positive")

    @staticmethod
    def _flash_state(t: float, flash_period: float, duty_cycle: float) -> float:
        if duty_cycle <= 0.0:
            return 0.0
        if duty_cycle >= 1.0:
            return 1.0
        phase = (t % flash_period) / flash_period
        return 1.0 if phase < duty_cycle else 0.0

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, int, dict[str, Any]], None] | None = None,
    ) -> SimulationResult:
        self.validate_config(physics_cfg, grid_cfg)

        barrier = float(physics_cfg.get("barrier_height", 2.5))
        period = float(physics_cfg.get("period", 1.0))
        asymmetry = float(physics_cfg.get("asymmetry", 1.0))
        k_bt = float(physics_cfg.get("kBT", 0.5))
        gamma = float(physics_cfg.get("gamma", 1.0))
        flash_period = float(physics_cfg.get("flash_period", 0.4))
        duty_cycle = float(physics_cfg.get("duty_cycle", 0.5))
        external_force = float(physics_cfg.get("external_force", 0.0))

        dt = float(grid_cfg.get("dt", 0.0015))
        warmup_time = float(grid_cfg.get("warmup_time", 2.0))
        measure_time = float(grid_cfg.get("measure_time", 12.0))
        n_traj = int(grid_cfg.get("n_trajectories", 400))
        record_every = int(grid_cfg.get("record_every", 50))

        n_warmup = int(round(warmup_time / dt))
        n_measure = max(1, int(round(measure_time / dt)))
        actual_measure_time = n_measure * dt

        rng = np.random.default_rng(seed)
        noise_scale = math.sqrt(2.0 * k_bt * dt / gamma)
        k_wave = 2.0 * math.pi / period
        force_pref = -(k_wave * barrier) * (dt / gamma)
        ext_drift = (external_force / gamma) * dt

        # Initialize uniformly across one spatial period [0, L)
        x = rng.uniform(0.0, period, size=n_traj)

        # Warmup phase to reach periodic steady state
        for step in range(n_warmup):
            t_curr = step * dt
            s_curr = self._flash_state(t_curr, flash_period, duty_cycle)
            noise = rng.standard_normal(n_traj)
            if s_curr > 0.0 and barrier > 0.0:
                theta = k_wave * x
                drift = force_pref * (np.cos(theta) + 0.5 * asymmetry * np.cos(2.0 * theta))
                x = x + drift + ext_drift + noise_scale * noise
            else:
                x = x + ext_drift + noise_scale * noise

        # Measurement phase
        x_start = x.copy()
        work_in = np.zeros(n_traj, dtype=np.float64)
        t0 = n_warmup * dt
        s_prev = self._flash_state(t0, flash_period, duty_cycle)

        times_rec: list[float] = [0.0]
        mean_disp_rec: list[float] = [0.0]
        var_disp_rec: list[float] = [0.0]
        state_rec: list[float] = [s_prev]

        for step in range(1, n_measure + 1):
            t_curr = t0 + (step - 1) * dt
            s_curr = self._flash_state(t_curr, flash_period, duty_cycle)

            # Sekimoto stochastic energetics: work performed on the particle when switching U(x)
            if s_curr != s_prev and barrier > 0.0:
                theta_sw = k_wave * x
                u_val = barrier * (np.sin(theta_sw) + 0.25 * asymmetry * np.sin(2.0 * theta_sw))
                work_in = work_in + (s_curr - s_prev) * u_val
                s_prev = s_curr

            noise = rng.standard_normal(n_traj)
            if s_curr > 0.0 and barrier > 0.0:
                theta = k_wave * x
                drift = force_pref * (np.cos(theta) + 0.5 * asymmetry * np.cos(2.0 * theta))
                x = x + drift + ext_drift + noise_scale * noise
            else:
                x = x + ext_drift + noise_scale * noise

            if step % record_every == 0 or step == n_measure:
                disp = x - x_start
                mean_d = float(np.mean(disp))
                var_d = float(np.var(disp, ddof=1))
                times_rec.append(step * dt)
                mean_disp_rec.append(mean_d)
                var_disp_rec.append(var_d)
                state_rec.append(s_curr)
                if on_step is not None:
                    on_step(step, n_measure, {"mean_displacement": mean_d})

        displacements = x - x_start
        drift_velocity = float(np.mean(displacements) / actual_measure_time)
        drift_stderr = float(np.std(displacements, ddof=1) / (actual_measure_time * math.sqrt(n_traj)))
        effective_diffusion = float(np.var(displacements, ddof=1) / (2.0 * actual_measure_time))
        input_power = float(np.mean(work_in) / actual_measure_time)

        total_power_in = input_power + external_force * drift_velocity
        if total_power_in > 1e-12:
            stokes_efficiency = float((gamma * drift_velocity * drift_velocity) / total_power_in)
        else:
            stokes_efficiency = 0.0

        peclet_number = float(abs(drift_velocity) * period / max(effective_diffusion, 1e-12))

        # Curvature stability number: dt * max|U''(x)| / gamma
        # max|sin(theta) + alpha*sin(2*theta)| <= 1 + |alpha|
        max_curvature = (k_wave * k_wave) * barrier * (1.0 + abs(asymmetry))
        stability_number = float(dt * max_curvature / gamma)

        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data={
                "displacements": displacements,
                "work_in_per_trajectory": work_in,
                "times": np.asarray(times_rec, dtype=np.float64),
                "mean_displacement": np.asarray(mean_disp_rec, dtype=np.float64),
                "var_displacement": np.asarray(var_disp_rec, dtype=np.float64),
                "potential_state": np.asarray(state_rec, dtype=np.float64),
                "drift_velocity": np.float64(drift_velocity),
                "drift_velocity_stderr": np.float64(drift_stderr),
                "effective_diffusion": np.float64(effective_diffusion),
                "input_power": np.float64(input_power),
                "stokes_efficiency": np.float64(stokes_efficiency),
                "peclet_number": np.float64(peclet_number),
                "measure_time": np.float64(actual_measure_time),
                "exact_barrier": np.float64(exact_ratchet_barrier(barrier, asymmetry)),
                "free_diffusion_coeff": np.float64(k_bt / gamma),
                "stability_number": np.float64(stability_number),
                "barrier_height": np.float64(barrier),
                "period": np.float64(period),
                "asymmetry": np.float64(asymmetry),
                "kBT": np.float64(k_bt),
                "gamma": np.float64(gamma),
                "flash_period": np.float64(flash_period),
                "duty_cycle": np.float64(duty_cycle),
                "external_force": np.float64(external_force),
            },
            metadata={
                "dt": dt,
                "warmup_time": warmup_time,
                "measure_time": actual_measure_time,
                "n_trajectories": n_traj,
                "record_every": record_every,
                "seed": seed,
            },
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        displacements = np.asarray(result.data["displacements"], dtype=np.float64)
        work_in = np.asarray(result.data["work_in_per_trajectory"], dtype=np.float64)
        d_eff = float(result.data["effective_diffusion"])
        input_power = float(result.data["input_power"])
        stokes_eff = float(result.data["stokes_efficiency"])
        stability_num = float(result.data["stability_number"])
        ext_force = float(result.data["external_force"])

        max_stability = float(thresholds.get("max_stability_number", 0.6))
        max_neg_power = float(thresholds.get("max_negative_power", 0.05))
        max_stokes_eff = float(thresholds.get("max_stokes_efficiency", 1.05))
        min_d_eff = float(thresholds.get("min_effective_diffusion", 1e-6))

        applied_thresholds = {
            "max_stability_number": max_stability,
            "max_negative_power": max_neg_power,
            "max_stokes_efficiency": max_stokes_eff,
            "min_effective_diffusion": min_d_eff,
        }

        nonfinite = float(np.sum(~np.isfinite(displacements)) + np.sum(~np.isfinite(work_in)))
        if displacements.size < 2 or nonfinite > 0.0:
            return AuditReport(
                passed=False,
                residuals={
                    "nonfinite_count": nonfinite,
                    "stability_number": stability_num,
                    "negative_power_violation": float("inf"),
                    "stokes_efficiency": float("inf"),
                    "effective_diffusion": 0.0,
                },
                thresholds=applied_thresholds,
                warnings=("Insufficient or non-finite ratchet trajectory samples.",),
            )

        neg_power_violation = max(0.0, -input_power) if abs(ext_force) < 1e-12 else 0.0

        warnings: list[str] = []
        if stability_num > max_stability:
            warnings.append(
                f"stability_number={stability_num:.3f} exceeds threshold {max_stability:.3f}"
            )
        if neg_power_violation > max_neg_power:
            warnings.append(
                f"negative_power_violation={neg_power_violation:.3e} exceeds threshold {max_neg_power:.3e}"
            )
        if abs(ext_force) < 1e-12 and stokes_eff > max_stokes_eff:
            warnings.append(
                f"stokes_efficiency={stokes_eff:.3f} exceeds threshold {max_stokes_eff:.3f}"
            )
        if d_eff < min_d_eff:
            warnings.append(
                f"effective_diffusion={d_eff:.3e} below threshold {min_d_eff:.3e}"
            )

        return AuditReport(
            passed=len(warnings) == 0,
            residuals={
                "nonfinite_count": 0.0,
                "stability_number": float(stability_num),
                "negative_power_violation": float(neg_power_violation),
                "stokes_efficiency": float(stokes_eff),
                "effective_diffusion": float(d_eff),
            },
            thresholds=applied_thresholds,
            warnings=tuple(warnings),
        )


class RatchetDriftVelocityObservable:
    """Computes steady-state ratchet drift velocity v = <dx> / t_meas with standard error."""

    name = "thermo.ratchet_drift_velocity"
    domain = "thermo"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        displacements = np.asarray(result.data["displacements"], dtype=np.float64)
        measure_time = float(result.data["measure_time"])

        if displacements.size < 2 or not np.all(np.isfinite(displacements)):
            raise ValueError("displacements must contain at least 2 finite samples")
        if measure_time <= 0.0:
            raise ValueError("measure_time must be positive")

        velocity = float(np.mean(displacements) / measure_time)
        stderr = float(
            np.std(displacements, ddof=1) / (measure_time * math.sqrt(displacements.size))
        )

        return ObservableValue(
            name=self.name,
            value=velocity,
            units="length/time",
            stderr=stderr,
            latex_macro=r"\RatchetVelocity",
        )


class RatchetStokesEfficiencyObservable:
    """Computes Stokes efficiency eta_Stokes = gamma * v^2 / (P_in + F_ext * v) with bootstrap SE."""

    name = "thermo.ratchet_stokes_efficiency"
    domain = "thermo"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        displacements = np.asarray(result.data["displacements"], dtype=np.float64)
        work_in = np.asarray(result.data["work_in_per_trajectory"], dtype=np.float64)
        measure_time = float(result.data["measure_time"])
        gamma = float(result.data["gamma"])
        ext_force = float(result.data["external_force"])

        n_bootstrap = int(params.get("n_bootstrap", 200))
        bootstrap_seed = int(params.get("bootstrap_seed", 0))

        if displacements.size < 2 or displacements.size != work_in.size:
            raise ValueError("displacements and work_in_per_trajectory must have equal length >= 2")
        if not np.all(np.isfinite(displacements)) or not np.all(np.isfinite(work_in)):
            raise ValueError("displacements and work_in_per_trajectory must be finite")
        if n_bootstrap <= 0:
            raise ValueError("n_bootstrap must be positive")

        def _eta(disp_arr: np.ndarray, work_arr: np.ndarray) -> float:
            v = float(np.mean(disp_arr) / measure_time)
            p_in = float(np.mean(work_arr) / measure_time)
            denom = p_in + ext_force * v
            if denom <= 1e-12:
                return 0.0
            return float((gamma * v * v) / denom)

        eta = _eta(displacements, work_in)
        rng = np.random.default_rng(bootstrap_seed)
        indices = rng.integers(0, displacements.size, size=(n_bootstrap, displacements.size))
        v_boot = np.mean(displacements[indices], axis=1) / measure_time
        p_boot = np.mean(work_in[indices], axis=1) / measure_time
        denom_boot = p_boot + ext_force * v_boot
        eta_boot = np.where(denom_boot > 1e-12, (gamma * v_boot * v_boot) / np.maximum(denom_boot, 1e-12), 0.0)
        stderr = float(np.std(eta_boot, ddof=1)) if n_bootstrap > 1 else 0.0

        return ObservableValue(
            name=self.name,
            value=eta,
            units="dimensionless",
            stderr=stderr,
            latex_macro=r"\RatchetStokesEff",
        )
