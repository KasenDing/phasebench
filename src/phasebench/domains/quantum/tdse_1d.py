"""1D Time-Dependent Schrodinger Equation solver using Split-Step FFT."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult


def _build_potential(
    x: np.ndarray,
    physics_cfg: dict[str, Any],
) -> np.ndarray:
    potential_type = str(physics_cfg.get("potential_type", "free"))
    if potential_type == "free":
        return np.zeros_like(x, dtype=np.float64)
    if potential_type == "harmonic":
        mass = float(physics_cfg.get("mass", 1.0))
        omega = float(physics_cfg.get("omega", 1.0))
        center = float(physics_cfg.get("center", 0.0))
        return 0.5 * mass * (omega**2) * ((x - center) ** 2)
    if potential_type == "barrier":
        height = float(physics_cfg.get("barrier_height", 1.0))
        width = float(physics_cfg.get("barrier_width", 1.0))
        center = float(physics_cfg.get("barrier_center", 0.0))
        return np.where(np.abs(x - center) <= 0.5 * width, height, 0.0).astype(np.float64)
    if potential_type == "gaussian_barrier":
        height = float(physics_cfg.get("barrier_height", 1.0))
        sigma = float(physics_cfg.get("barrier_sigma", 0.5))
        center = float(physics_cfg.get("barrier_center", 0.0))
        return height * np.exp(-0.5 * ((x - center) / sigma) ** 2)
    raise ValueError(f"Unsupported potential_type: {potential_type!r}")


def _build_cap(
    x: np.ndarray,
    x_min: float,
    x_max: float,
    cap_strength: float,
    cap_width: float,
) -> np.ndarray:
    if cap_strength <= 0.0 or cap_width <= 0.0:
        return np.zeros_like(x, dtype=np.float64)
    left_dist = np.maximum(0.0, (x_min + cap_width) - x) / cap_width
    right_dist = np.maximum(0.0, x - (x_max - cap_width)) / cap_width
    return cap_strength * (left_dist**2 + right_dist**2)


def _compute_energy(
    psi: np.ndarray,
    potential: np.ndarray,
    kinetic_k: np.ndarray,
    dx: float,
) -> float:
    norm = float(np.sum(np.abs(psi) ** 2) * dx)
    if norm <= 0.0 or not np.isfinite(norm):
        return float("nan")
    psi_k = np.fft.fft(psi)
    k_psi = np.fft.ifft(kinetic_k * psi_k)
    energy = np.real(np.sum(np.conj(psi) * (k_psi + potential * psi)) * dx) / norm
    return float(energy)


class TDSE1DSolver:
    """Split-Step FFT solver for the 1D TDSE with optional CAP absorbing boundary."""

    name = "quantum.tdse_1d_split_step"
    domain = "quantum"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        mass = float(physics_cfg.get("mass", 1.0))
        hbar = float(physics_cfg.get("hbar", 1.0))
        sigma0 = float(physics_cfg.get("sigma0", 1.0))
        if mass <= 0.0:
            raise ValueError("mass must be positive")
        if hbar <= 0.0:
            raise ValueError("hbar must be positive")
        if sigma0 <= 0.0:
            raise ValueError("sigma0 must be positive")

        nx = int(grid_cfg.get("nx", 512))
        n_steps = int(grid_cfg.get("n_steps", 200))
        dt = float(grid_cfg.get("dt", 0.01))
        x_min = float(grid_cfg.get("x_min", -20.0))
        x_max = float(grid_cfg.get("x_max", 20.0))
        if nx < 16 or (nx & (nx - 1)) != 0:
            raise ValueError("nx must be a power of 2 and >= 16")
        if n_steps <= 0:
            raise ValueError("n_steps must be positive")
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        if x_max <= x_min:
            raise ValueError("x_max must be greater than x_min")

        cap_strength = float(physics_cfg.get("cap_strength", grid_cfg.get("cap_strength", 0.0)))
        cap_width = float(physics_cfg.get("cap_width", grid_cfg.get("cap_width", 0.0)))
        if cap_strength < 0.0:
            raise ValueError("cap_strength must be non-negative")
        if cap_width < 0.0 or 2.0 * cap_width >= (x_max - x_min):
            raise ValueError("cap_width must be >= 0 and less than half the domain length")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, int, dict[str, Any]], None] | None = None,
    ) -> SimulationResult:
        del seed  # Deterministic solver; seed accepted per Solver contract.
        self.validate_config(physics_cfg, grid_cfg)

        mass = float(physics_cfg.get("mass", 1.0))
        hbar = float(physics_cfg.get("hbar", 1.0))
        x0 = float(physics_cfg.get("x0", 0.0))
        k0 = float(physics_cfg.get("k0", 0.0))
        sigma0 = float(physics_cfg.get("sigma0", 1.0))
        cap_strength = float(physics_cfg.get("cap_strength", grid_cfg.get("cap_strength", 0.0)))
        cap_width = float(physics_cfg.get("cap_width", grid_cfg.get("cap_width", 0.0)))

        nx = int(grid_cfg.get("nx", 512))
        n_steps = int(grid_cfg.get("n_steps", 200))
        dt = float(grid_cfg.get("dt", 0.01))
        x_min = float(grid_cfg.get("x_min", -20.0))
        x_max = float(grid_cfg.get("x_max", 20.0))
        record_every = max(1, int(grid_cfg.get("record_every", 10)))

        x = np.linspace(x_min, x_max, nx, endpoint=False, dtype=np.float64)
        dx = float((x_max - x_min) / nx)
        k = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
        kinetic_k = (hbar**2) * (k**2) / (2.0 * mass)

        potential = _build_potential(x, physics_cfg)
        cap = _build_cap(x, x_min, x_max, cap_strength, cap_width)
        v_eff = potential - 1j * cap

        half_v_phase = np.exp(-0.5j * v_eff * dt / hbar)
        k_phase = np.exp(-1j * kinetic_k * dt / hbar)

        psi0 = np.exp(-((x - x0) ** 2) / (4.0 * sigma0**2) + 1j * k0 * x).astype(np.complex128)
        initial_norm = float(np.sqrt(np.sum(np.abs(psi0) ** 2) * dx))
        psi0 /= initial_norm
        psi = psi0.copy()

        times: list[float] = [0.0]
        norm_history: list[float] = [float(np.sum(np.abs(psi) ** 2) * dx)]
        energy_history: list[float] = [_compute_energy(psi, potential, kinetic_k, dx)]

        for step in range(1, n_steps + 1):
            psi *= half_v_phase
            psi = np.fft.ifft(k_phase * np.fft.fft(psi))
            psi *= half_v_phase

            if step % record_every == 0 or step == n_steps:
                t = step * dt
                norm_val = float(np.sum(np.abs(psi) ** 2) * dx)
                energy_val = _compute_energy(psi, potential, kinetic_k, dx)
                times.append(t)
                norm_history.append(norm_val)
                energy_history.append(energy_val)
                if on_step is not None:
                    on_step(step, n_steps, {"t": t, "norm": norm_val, "energy": energy_val})

        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data={
                "x": x,
                "psi0": psi0,
                "psi": psi,
                "potential": potential,
                "cap": cap,
                "times": np.asarray(times, dtype=np.float64),
                "norm_history": np.asarray(norm_history, dtype=np.float64),
                "energy_history": np.asarray(energy_history, dtype=np.float64),
                "dx": np.float64(dx),
                "dt": np.float64(dt),
                "hbar": np.float64(hbar),
                "mass": np.float64(mass),
            },
            metadata={
                "nx": nx,
                "n_steps": n_steps,
                "potential_type": str(physics_cfg.get("potential_type", "free")),
                "cap_enabled": bool(cap_strength > 0.0 and cap_width > 0.0),
                "barrier_center": float(physics_cfg.get("barrier_center", 0.0)),
            },
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        norm_hist = np.asarray(result.data["norm_history"], dtype=np.float64)
        energy_hist = np.asarray(result.data["energy_history"], dtype=np.float64)

        if norm_hist.size == 0 or energy_hist.size == 0:
            return AuditReport(
                passed=False,
                residuals={"max_norm_error": float("inf"), "max_energy_drift": float("inf")},
                thresholds=dict(thresholds),
                warnings=("Empty diagnostic history.",),
            )

        norm0 = float(norm_hist[0])
        energy0 = float(energy_hist[0])
        norm_err = float(np.max(np.abs(norm_hist - norm0)))
        denom = max(abs(energy0), 1e-12)
        energy_drift = float(np.max(np.abs(energy_hist - energy0)) / denom)

        residuals = {
            "max_norm_error": norm_err,
            "max_energy_drift": energy_drift,
        }
        applied_thresholds = {
            "max_norm_error": float(thresholds.get("max_norm_error", 1e-6)),
            "max_energy_drift": float(thresholds.get("max_energy_drift", 1e-3)),
        }
        warnings: list[str] = []
        passed = True

        for key, limit in applied_thresholds.items():
            val = residuals[key]
            if not np.isfinite(val) or val > limit:
                passed = False
                warnings.append(f"{key}={val:.3e} exceeds threshold {limit:.3e}")

        if (
            result.metadata.get("cap_enabled", False)
            and norm_err > applied_thresholds["max_norm_error"]
        ):
            warnings.append("CAP absorbing boundary is enabled; norm decreases intentionally.")

        return AuditReport(
            passed=passed,
            residuals=residuals,
            thresholds=applied_thresholds,
            warnings=tuple(warnings),
        )


class TransmissionCoeffObservable:
    """Computes wavepacket transmission coefficient past a split position."""

    name = "quantum.transmission_coeff"
    domain = "quantum"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        x = np.asarray(result.data["x"], dtype=np.float64)
        psi = np.asarray(result.data["psi"], dtype=np.complex128)
        psi0 = np.asarray(result.data["psi0"], dtype=np.complex128)
        dx = float(result.data["dx"])
        x_split = float(params.get("x_split", result.metadata.get("barrier_center", 0.0)))

        init_norm = float(np.sum(np.abs(psi0) ** 2) * dx)
        transmitted = float(np.sum(np.abs(psi[x > x_split]) ** 2) * dx)
        coeff = transmitted / init_norm if init_norm > 0.0 else float("nan")
        return ObservableValue(
            name=self.name,
            value=float(coeff),
            units="1",
            latex_macro="T",
        )
