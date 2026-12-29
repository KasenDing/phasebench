"""2D Time-Dependent Schrodinger Equation solver using Strang Split-Step FFT."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult


def _build_potential_2d(
    xx: np.ndarray,
    yy: np.ndarray,
    physics_cfg: dict[str, Any],
) -> np.ndarray:
    """Construct the 2D static potential V(x, y) on meshgrid arrays (xx, yy)."""
    potential_type = str(physics_cfg.get("potential_type", "free"))
    if potential_type == "free":
        return np.zeros_like(xx, dtype=np.float64)
    if potential_type == "harmonic":
        mass = float(physics_cfg.get("mass", 1.0))
        omega = float(physics_cfg.get("omega", 1.0))
        return 0.5 * mass * (omega**2) * (xx**2 + yy**2)
    if potential_type == "double_slit":
        barrier_x = float(physics_cfg.get("barrier_x", 0.0))
        barrier_width = float(physics_cfg.get("barrier_width", 1.5))
        barrier_height = float(physics_cfg.get("barrier_height", 12.0))
        slit_sep = float(physics_cfg.get("slit_sep", 6.0))
        slit_width = float(physics_cfg.get("slit_width", 2.0))

        in_barrier_x = np.abs(xx - barrier_x) <= 0.5 * barrier_width
        in_slit_upper = np.abs(yy - 0.5 * slit_sep) <= 0.5 * slit_width
        in_slit_lower = np.abs(yy + 0.5 * slit_sep) <= 0.5 * slit_width
        in_wall = in_barrier_x & ~(in_slit_upper | in_slit_lower)
        return np.where(in_wall, barrier_height, 0.0).astype(np.float64)
    raise ValueError(f"Unsupported potential_type: {potential_type!r}")


def _build_cap_2d(
    xx: np.ndarray,
    yy: np.ndarray,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    cap_strength: float,
    cap_width: float,
) -> np.ndarray:
    """Construct a smooth quadratic Complex Absorbing Potential W(x, y) >= 0."""
    if cap_strength <= 0.0 or cap_width <= 0.0:
        return np.zeros_like(xx, dtype=np.float64)

    left_d = np.maximum(0.0, (x_min + cap_width) - xx) / cap_width
    right_d = np.maximum(0.0, xx - (x_max - cap_width)) / cap_width
    bottom_d = np.maximum(0.0, (y_min + cap_width) - yy) / cap_width
    top_d = np.maximum(0.0, yy - (y_max - cap_width)) / cap_width
    return (cap_strength * (left_d**2 + right_d**2 + bottom_d**2 + top_d**2)).astype(np.float64)


def _compute_energy_2d(
    psi: np.ndarray,
    potential: np.ndarray,
    kinetic_k2: np.ndarray,
    dx: float,
    dy: float,
) -> float:
    """Compute the instantaneous energy expectation value <H> = <psi|T+V|psi>/<psi|psi>."""
    area = dx * dy
    norm = float(np.sum(np.abs(psi) ** 2) * area)
    if norm <= 0.0 or not np.isfinite(norm):
        return float("nan")
    psi_k = np.fft.fft2(psi)
    k_psi = np.fft.ifft2(kinetic_k2 * psi_k)
    energy = np.real(np.sum(np.conj(psi) * (k_psi + potential * psi)) * area) / norm
    return float(energy)


class TDSE2DSolver:
    """Strang Split-Step FFT solver for the 2D TDSE with optional quadratic CAP."""

    name = "quantum.tdse_2d_split_step"
    domain = "quantum"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        """Validate physical and numerical grid parameters."""
        mass = float(physics_cfg.get("mass", 1.0))
        hbar = float(physics_cfg.get("hbar", 1.0))
        sigma0 = float(physics_cfg.get("sigma0", 1.0))
        if mass <= 0.0:
            raise ValueError("mass must be positive")
        if hbar <= 0.0:
            raise ValueError("hbar must be positive")
        if sigma0 <= 0.0:
            raise ValueError("sigma0 must be positive")

        potential_type = str(physics_cfg.get("potential_type", "free"))
        if potential_type not in {"free", "harmonic", "double_slit"}:
            raise ValueError(f"Unsupported potential_type: {potential_type!r}")
        if potential_type == "harmonic":
            omega = float(physics_cfg.get("omega", 1.0))
            if omega < 0.0:
                raise ValueError("omega must be non-negative")
        if potential_type == "double_slit":
            barrier_width = float(physics_cfg.get("barrier_width", 1.5))
            slit_sep = float(physics_cfg.get("slit_sep", 6.0))
            slit_width = float(physics_cfg.get("slit_width", 2.0))
            if barrier_width <= 0.0:
                raise ValueError("barrier_width must be positive")
            if slit_sep < 0.0:
                raise ValueError("slit_sep must be non-negative")
            if slit_width <= 0.0:
                raise ValueError("slit_width must be positive")

        nx = int(grid_cfg.get("nx", 64))
        ny = int(grid_cfg.get("ny", 64))
        n_steps = int(grid_cfg.get("n_steps", 200))
        dt = float(grid_cfg.get("dt", 0.02))
        x_min = float(grid_cfg.get("x_min", -16.0))
        x_max = float(grid_cfg.get("x_max", 16.0))
        y_min = float(grid_cfg.get("y_min", -16.0))
        y_max = float(grid_cfg.get("y_max", 16.0))

        if nx < 8:
            raise ValueError("nx must be >= 8")
        if ny < 8:
            raise ValueError("ny must be >= 8")
        if n_steps <= 0:
            raise ValueError("n_steps must be positive")
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        if x_max <= x_min:
            raise ValueError("x_max must be greater than x_min")
        if y_max <= y_min:
            raise ValueError("y_max must be greater than y_min")

        cap_strength = float(physics_cfg.get("cap_strength", grid_cfg.get("cap_strength", 0.0)))
        cap_width = float(physics_cfg.get("cap_width", grid_cfg.get("cap_width", 4.0)))
        if cap_strength < 0.0:
            raise ValueError("cap_strength must be non-negative")
        if cap_width < 0.0:
            raise ValueError("cap_width must be non-negative")
        if cap_strength > 0.0 and (
            2.0 * cap_width >= (x_max - x_min) or 2.0 * cap_width >= (y_max - y_min)
        ):
            raise ValueError("cap_width must be less than half of both domain lengths")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, dict[str, float]], None] | None = None,
    ) -> SimulationResult:
        """Evolve a 2D Gaussian wavepacket using Strang split-step Fourier integration."""
        del seed  # Deterministic solver; seed accepted per Solver contract.
        self.validate_config(physics_cfg, grid_cfg)

        mass = float(physics_cfg.get("mass", 1.0))
        hbar = float(physics_cfg.get("hbar", 1.0))
        x0 = float(physics_cfg.get("x0", 0.0))
        y0 = float(physics_cfg.get("y0", 0.0))
        kx0 = float(physics_cfg.get("kx0", 0.0))
        ky0 = float(physics_cfg.get("ky0", 0.0))
        sigma0 = float(physics_cfg.get("sigma0", 1.0))
        cap_strength = float(physics_cfg.get("cap_strength", grid_cfg.get("cap_strength", 0.0)))
        cap_width = float(physics_cfg.get("cap_width", grid_cfg.get("cap_width", 4.0)))

        nx = int(grid_cfg.get("nx", 64))
        ny = int(grid_cfg.get("ny", 64))
        n_steps = int(grid_cfg.get("n_steps", 200))
        dt = float(grid_cfg.get("dt", 0.02))
        x_min = float(grid_cfg.get("x_min", -16.0))
        x_max = float(grid_cfg.get("x_max", 16.0))
        y_min = float(grid_cfg.get("y_min", -16.0))
        y_max = float(grid_cfg.get("y_max", 16.0))
        record_every = max(1, int(grid_cfg.get("record_every", 10)))

        x = np.linspace(x_min, x_max, nx, endpoint=False, dtype=np.float64)
        y = np.linspace(y_min, y_max, ny, endpoint=False, dtype=np.float64)
        dx = float((x_max - x_min) / nx)
        dy = float((y_max - y_min) / ny)
        area = dx * dy

        xx, yy = np.meshgrid(x, y, indexing="ij")
        kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
        ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy)
        kxx, kyy = np.meshgrid(kx, ky, indexing="ij")
        kinetic_k2 = (hbar**2) * (kxx**2 + kyy**2) / (2.0 * mass)

        potential = _build_potential_2d(xx, yy, physics_cfg)
        cap = _build_cap_2d(xx, yy, x_min, x_max, y_min, y_max, cap_strength, cap_width)
        v_eff = potential - 1j * cap

        half_v_phase = np.exp(-0.5j * v_eff * dt / hbar)
        k_phase = np.exp(-1j * kinetic_k2 * dt / hbar)

        psi0 = np.exp(
            -((xx - x0) ** 2 + (yy - y0) ** 2) / (4.0 * sigma0**2)
            + 1j * (kx0 * xx + ky0 * yy)
        ).astype(np.complex128)
        initial_norm = float(np.sqrt(np.sum(np.abs(psi0) ** 2) * area))
        psi0 /= initial_norm
        psi = psi0.copy()

        times: list[float] = [0.0]
        norms: list[float] = [float(np.sum(np.abs(psi) ** 2) * area)]
        energies: list[float] = [_compute_energy_2d(psi, potential, kinetic_k2, dx, dy)]

        for step in range(1, n_steps + 1):
            psi *= half_v_phase
            psi = np.fft.ifft2(k_phase * np.fft.fft2(psi))
            psi *= half_v_phase

            if step % record_every == 0 or step == n_steps:
                t = step * dt
                norm_val = float(np.sum(np.abs(psi) ** 2) * area)
                energy_val = _compute_energy_2d(psi, potential, kinetic_k2, dx, dy)
                times.append(t)
                norms.append(norm_val)
                energies.append(energy_val)
                if on_step is not None:
                    on_step(step, {"t": t, "norm": norm_val, "energy": energy_val})

        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data={
                "x": x,
                "y": y,
                "psi0": psi0,
                "psi": psi,
                "potential": potential,
                "cap": cap,
                "times": np.asarray(times, dtype=np.float64),
                "norms": np.asarray(norms, dtype=np.float64),
                "energies": np.asarray(energies, dtype=np.float64),
                "dx": np.float64(dx),
                "dy": np.float64(dy),
                "dt": np.float64(dt),
                "hbar": np.float64(hbar),
                "mass": np.float64(mass),
                "cap_strength": np.float64(cap_strength),
            },
            metadata={
                "nx": nx,
                "ny": ny,
                "n_steps": n_steps,
                "potential_type": str(physics_cfg.get("potential_type", "free")),
                "cap_enabled": bool(cap_strength > 0.0 and cap_width > 0.0),
                "barrier_x": float(physics_cfg.get("barrier_x", 0.0)),
            },
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        """Audit norm conservation/monotonicity and energy drift."""
        norms = np.asarray(result.data["norms"], dtype=np.float64)
        energies = np.asarray(result.data["energies"], dtype=np.float64)
        cap_strength = float(result.data.get("cap_strength", 0.0))

        if norms.size == 0 or energies.size == 0:
            return AuditReport(
                passed=False,
                residuals={
                    "max_norm_error": float("inf"),
                    "max_norm_increase": float("inf"),
                    "final_norm": float("nan"),
                    "absorbed_fraction": float("nan"),
                    "max_energy_drift": float("inf"),
                },
                thresholds=dict(thresholds),
                warnings=("Empty diagnostic history.",),
            )

        energy0 = float(energies[0])
        max_norm_error = float(np.max(np.abs(norms - 1.0)))
        if norms.size > 1:
            max_norm_increase = float(max(0.0, float(np.max(np.diff(norms)))))
        else:
            max_norm_increase = 0.0
        final_norm = float(norms[-1])
        absorbed_fraction = float(max(0.0, 1.0 - final_norm))
        denom = max(abs(energy0), 1e-12)
        max_energy_drift = float(np.max(np.abs(energies - energy0)) / denom)

        residuals: dict[str, float] = {
            "max_norm_error": max_norm_error,
            "max_norm_increase": max_norm_increase,
            "final_norm": final_norm,
            "absorbed_fraction": absorbed_fraction,
            "max_energy_drift": max_energy_drift,
        }
        warnings: list[str] = []
        passed = True

        if cap_strength == 0.0:
            applied_thresholds = {
                "max_norm_error": float(thresholds.get("max_norm_error", 1e-8)),
                "max_energy_drift": float(thresholds.get("max_energy_drift", 1e-3)),
            }
            for key, limit in applied_thresholds.items():
                val = residuals[key]
                if not np.isfinite(val) or val > limit:
                    passed = False
                    warnings.append(f"{key}={val:.3e} exceeds threshold {limit:.3e}")
        else:
            norm_bound_violation = float(max(0.0, final_norm - 1.0, -final_norm))
            residuals["norm_bound_violation"] = norm_bound_violation
            applied_thresholds = {
                "max_norm_increase": float(thresholds.get("max_norm_increase", 1e-8)),
                "norm_bound_violation": 1e-8,
            }
            if not np.isfinite(max_norm_increase) or max_norm_increase > applied_thresholds["max_norm_increase"]:
                passed = False
                warnings.append(
                    f"max_norm_increase={max_norm_increase:.3e} exceeds threshold "
                    f"{applied_thresholds['max_norm_increase']:.3e}"
                )
            if not np.isfinite(final_norm) or final_norm < 0.0 or final_norm > 1.0 + 1e-8:
                passed = False
                warnings.append(
                    f"final_norm={final_norm:.6f} outside physical bounds [0.0, 1.0]"
                )

        return AuditReport(
            passed=passed,
            residuals=residuals,
            thresholds=applied_thresholds,
            warnings=tuple(warnings),
        )


class Transmission2DObservable:
    """Computes integrated probability in the transmitted half-space x > x_split."""

    name = "quantum.transmission_2d"
    domain = "quantum"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        x = np.asarray(result.data["x"], dtype=np.float64)
        y = np.asarray(result.data["y"], dtype=np.float64)
        psi = np.asarray(result.data["psi"], dtype=np.complex128)
        dx = float(result.data["dx"]) if "dx" in result.data else float(x[1] - x[0])
        dy = float(result.data["dy"]) if "dy" in result.data else float(y[1] - y[0])
        x_split = float(params.get("x_split", 2.0))

        transmitted = float(np.sum(np.abs(psi[x > x_split, :]) ** 2) * dx * dy)
        return ObservableValue(
            name=self.name,
            value=transmitted,
            units="1",
            latex_macro="\\TransmissionTwoD",
        )
