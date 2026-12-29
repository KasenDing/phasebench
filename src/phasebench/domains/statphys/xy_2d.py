"""2D XY model Metropolis Monte Carlo solver using vectorized checkerboard updates."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult

_TWO_PI = 2.0 * np.pi


def _total_energy(angles: np.ndarray, coupling_j: float) -> float:
    right = np.roll(angles, shift=-1, axis=1)
    down = np.roll(angles, shift=-1, axis=0)
    return float(-coupling_j * np.sum(np.cos(angles - right) + np.cos(angles - down)))


def _x_bond_stats(angles: np.ndarray) -> tuple[float, float]:
    """Return per-site mean cos and sin of phase differences along +x (axis=1) bonds."""
    diff_x = angles - np.roll(angles, shift=-1, axis=1)
    return float(np.mean(np.cos(diff_x))), float(np.mean(np.sin(diff_x)))


def _checkerboard_sweep(
    angles: np.ndarray,
    beta_j: float,
    delta_theta: float,
    mask_even: np.ndarray,
    mask_odd: np.ndarray,
    rng: np.random.Generator,
) -> None:
    for mask in (mask_even, mask_odd):
        up = np.roll(angles, shift=1, axis=0)
        down = np.roll(angles, shift=-1, axis=0)
        left = np.roll(angles, shift=1, axis=1)
        right = np.roll(angles, shift=-1, axis=1)

        proposed = (angles + rng.uniform(-delta_theta, delta_theta, size=angles.shape)) % _TWO_PI

        old_local = (
            np.cos(angles - up)
            + np.cos(angles - down)
            + np.cos(angles - left)
            + np.cos(angles - right)
        )
        new_local = (
            np.cos(proposed - up)
            + np.cos(proposed - down)
            + np.cos(proposed - left)
            + np.cos(proposed - right)
        )
        delta_beta_e = -beta_j * (new_local - old_local)
        accept_prob = np.exp(-np.maximum(delta_beta_e, 0.0))
        draws = rng.random(angles.shape)
        accept = mask & ((delta_beta_e <= 0.0) | (draws < accept_prob))
        angles[accept] = proposed[accept]


class XY2DSolver:
    """2D periodic square-lattice XY solver with explicit-seed Metropolis sweeps."""

    name = "statphys.xy_2d_mc"
    domain = "statphys"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        temperature = float(physics_cfg.get("temperature", 0.893))
        k_b = float(physics_cfg.get("kB", 1.0))
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        if k_b <= 0.0:
            raise ValueError("kB must be positive")

        lattice_size = int(grid_cfg.get("L", 16))
        n_therm = int(grid_cfg.get("n_therm", 300))
        n_sweeps = int(grid_cfg.get("n_sweeps", 600))
        sample_every = int(grid_cfg.get("sample_every", 1))
        delta_theta = float(grid_cfg.get("delta_theta", 0.8))
        init_mode = str(grid_cfg.get("init_mode", "random"))

        if lattice_size < 4 or lattice_size % 2 != 0:
            raise ValueError("L must be an even integer >= 4 for checkerboard updates")
        if n_therm < 0:
            raise ValueError("n_therm must be non-negative")
        if n_sweeps <= 0:
            raise ValueError("n_sweeps must be positive")
        if sample_every <= 0:
            raise ValueError("sample_every must be positive")
        if delta_theta <= 0.0 or delta_theta > np.pi:
            raise ValueError("delta_theta must be in (0, pi]")
        if init_mode not in ("random", "aligned"):
            raise ValueError("init_mode must be 'random' or 'aligned'")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, int, dict[str, Any]], None] | None = None,
    ) -> SimulationResult:
        self.validate_config(physics_cfg, grid_cfg)

        coupling_j = float(physics_cfg.get("J", 1.0))
        temperature = float(physics_cfg.get("temperature", 0.893))
        k_b = float(physics_cfg.get("kB", 1.0))
        beta_j = coupling_j / (k_b * temperature)

        lattice_size = int(grid_cfg.get("L", 16))
        n_therm = int(grid_cfg.get("n_therm", 300))
        n_sweeps = int(grid_cfg.get("n_sweeps", 600))
        sample_every = int(grid_cfg.get("sample_every", 1))
        delta_theta = float(grid_cfg.get("delta_theta", 0.8))
        init_mode = str(grid_cfg.get("init_mode", "random"))

        rng = np.random.default_rng(seed)
        if init_mode == "aligned":
            angles = np.zeros((lattice_size, lattice_size), dtype=np.float64)
        else:
            angles = rng.uniform(0.0, _TWO_PI, size=(lattice_size, lattice_size))

        rows, cols = np.indices((lattice_size, lattice_size))
        mask_even = (rows + cols) % 2 == 0
        mask_odd = ~mask_even
        n_sites = float(lattice_size * lattice_size)

        for _ in range(n_therm):
            _checkerboard_sweep(angles, beta_j, delta_theta, mask_even, mask_odd, rng)

        energies: list[float] = []
        cos_x_samples: list[float] = []
        sin_x_samples: list[float] = []

        for sweep in range(1, n_sweeps + 1):
            _checkerboard_sweep(angles, beta_j, delta_theta, mask_even, mask_odd, rng)
            if sweep % sample_every == 0:
                e_per_site = _total_energy(angles, coupling_j) / n_sites
                mean_cos_x, mean_sin_x = _x_bond_stats(angles)
                energies.append(e_per_site)
                cos_x_samples.append(mean_cos_x)
                sin_x_samples.append(mean_sin_x)
                if on_step is not None:
                    on_step(
                        sweep,
                        n_sweeps,
                        {"energy": e_per_site, "cos_x": mean_cos_x, "sin_x": mean_sin_x},
                    )

        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data={
                "final_angles": angles.copy(),
                "energies": np.asarray(energies, dtype=np.float64),
                "cos_x": np.asarray(cos_x_samples, dtype=np.float64),
                "sin_x": np.asarray(sin_x_samples, dtype=np.float64),
                "J": np.float64(coupling_j),
                "temperature": np.float64(temperature),
                "kB": np.float64(k_b),
            },
            metadata={
                "L": lattice_size,
                "n_therm": n_therm,
                "n_sweeps": n_sweeps,
                "sample_every": sample_every,
                "delta_theta": delta_theta,
                "init_mode": init_mode,
                "seed": seed,
            },
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        energies = np.asarray(result.data["energies"], dtype=np.float64)
        cos_x = np.asarray(result.data["cos_x"], dtype=np.float64)
        sin_x = np.asarray(result.data["sin_x"], dtype=np.float64)
        final_angles = np.asarray(result.data["final_angles"], dtype=np.float64)

        max_drift = float(thresholds.get("max_thermalization_drift", 0.2))
        nonfinite_count = int(
            np.sum(~np.isfinite(energies))
            + np.sum(~np.isfinite(cos_x))
            + np.sum(~np.isfinite(sin_x))
            + np.sum(~np.isfinite(final_angles))
        )

        if energies.size < 2 or nonfinite_count > 0:
            return AuditReport(
                passed=False,
                residuals={
                    "nonfinite_count": float(nonfinite_count),
                    "thermalization_drift": float("inf"),
                },
                thresholds={"max_thermalization_drift": max_drift},
                warnings=("Simulation data contains non-finite values or too few samples.",),
            )

        mid = energies.size // 2
        e_first = float(np.mean(energies[:mid]))
        e_second = float(np.mean(energies[mid:]))
        e_mean = float(np.mean(energies))
        drift = abs(e_first - e_second) / max(abs(e_mean), 1e-12)

        residuals = {
            "nonfinite_count": 0.0,
            "thermalization_drift": float(drift),
        }
        applied_thresholds = {
            "max_thermalization_drift": max_drift,
        }
        warnings: list[str] = []
        passed = bool(np.isfinite(drift) and drift <= max_drift)
        if not passed:
            warnings.append(
                f"thermalization_drift={drift:.3e} exceeds threshold {max_drift:.3e}"
            )

        return AuditReport(
            passed=passed,
            residuals=residuals,
            thresholds=applied_thresholds,
            warnings=tuple(warnings),
        )


class HelicityModulusObservable:
    """Computes helicity modulus Upsilon = <e_x> - beta * N * <j_x^2> with bootstrap SE."""

    name = "statphys.helicity_modulus"
    domain = "statphys"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        cos_x = np.asarray(result.data["cos_x"], dtype=np.float64)
        sin_x = np.asarray(result.data["sin_x"], dtype=np.float64)
        coupling_j = float(result.data["J"])
        temperature = float(result.data["temperature"])
        k_b = float(result.data["kB"])
        n_sites = float(np.asarray(result.data["final_angles"]).size)

        beta = 1.0 / (k_b * temperature)
        e_x = coupling_j * cos_x
        j_x = coupling_j * sin_x
        samples = e_x - beta * n_sites * (j_x ** 2)

        n_bootstrap = int(params.get("n_bootstrap", 200))
        bootstrap_seed = int(params.get("bootstrap_seed", 0))

        mean_upsilon = float(np.mean(samples))
        rng = np.random.default_rng(bootstrap_seed)
        indices = rng.integers(0, samples.size, size=(n_bootstrap, samples.size))
        boot_means = np.mean(samples[indices], axis=1)
        stderr = float(np.std(boot_means, ddof=1))

        return ObservableValue(
            name=self.name,
            value=mean_upsilon,
            units="J",
            stderr=stderr,
            latex_macro="Upsilon",
        )
