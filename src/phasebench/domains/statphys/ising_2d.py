"""2D Ising model Metropolis Monte Carlo solver using vectorized checkerboard updates."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from phasebench.core.accel import ising_2d_checkerboard_step, resolve_accel_backend
from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult


def _total_energy(spins: np.ndarray, coupling_j: float) -> float:
    right = np.roll(spins, shift=-1, axis=1)
    down = np.roll(spins, shift=-1, axis=0)
    return float(-coupling_j * np.sum(spins * (right + down)))


def _checkerboard_sweep(
    spins: np.ndarray,
    beta_j: float,
    mask_even: np.ndarray,
    mask_odd: np.ndarray,
    rng: np.random.Generator,
    *,
    accel_backend: str = "numpy",
) -> None:
    draws_even = rng.random(spins.shape)
    draws_odd = rng.random(spins.shape)
    ising_2d_checkerboard_step(
        spins,
        beta_j,
        mask_even,
        mask_odd,
        draws_even,
        draws_odd,
        backend=accel_backend,
    )


class Ising2DSolver:
    """2D periodic square-lattice Ising solver with explicit-seed Metropolis sweeps."""

    name = "statphys.ising_2d_mc"
    domain = "statphys"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        temperature = float(physics_cfg.get("temperature", 2.269185))
        k_b = float(physics_cfg.get("kB", 1.0))
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        if k_b <= 0.0:
            raise ValueError("kB must be positive")

        lattice_size = int(grid_cfg.get("L", 16))
        n_therm = int(grid_cfg.get("n_therm", 200))
        n_sweeps = int(grid_cfg.get("n_sweeps", 400))
        sample_every = int(grid_cfg.get("sample_every", 1))
        if lattice_size < 4 or lattice_size % 2 != 0:
            raise ValueError("L must be an even integer >= 4 for checkerboard updates")
        if n_therm < 0:
            raise ValueError("n_therm must be non-negative")
        if n_sweeps <= 0:
            raise ValueError("n_sweeps must be positive")
        if sample_every <= 0:
            raise ValueError("sample_every must be positive")
        if "accel" in grid_cfg and grid_cfg["accel"] is not None:
            resolve_accel_backend(str(grid_cfg["accel"]), strict=True)

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, int, dict[str, Any]], None] | None = None,
    ) -> SimulationResult:
        self.validate_config(physics_cfg, grid_cfg)

        coupling_j = float(physics_cfg.get("J", 1.0))
        temperature = float(physics_cfg.get("temperature", 2.269185))
        k_b = float(physics_cfg.get("kB", 1.0))
        beta_j = coupling_j / (k_b * temperature)

        lattice_size = int(grid_cfg.get("L", 16))
        n_therm = int(grid_cfg.get("n_therm", 200))
        n_sweeps = int(grid_cfg.get("n_sweeps", 400))
        sample_every = int(grid_cfg.get("sample_every", 1))
        init_mode = str(grid_cfg.get("init_mode", "random"))
        accel_backend = resolve_accel_backend(grid_cfg.get("accel"), strict=True)

        rng = np.random.default_rng(seed)
        if init_mode == "aligned":
            spins = np.ones((lattice_size, lattice_size), dtype=np.int8)
        else:
            spins = rng.choice(np.array([-1, 1], dtype=np.int8), size=(lattice_size, lattice_size))

        rows, cols = np.indices((lattice_size, lattice_size))
        mask_even = (rows + cols) % 2 == 0
        mask_odd = ~mask_even
        n_sites = float(lattice_size * lattice_size)

        for _ in range(n_therm):
            _checkerboard_sweep(
                spins,
                beta_j,
                mask_even,
                mask_odd,
                rng,
                accel_backend=accel_backend,
            )

        energies: list[float] = []
        abs_mags: list[float] = []
        signed_mags: list[float] = []

        for sweep in range(1, n_sweeps + 1):
            _checkerboard_sweep(
                spins,
                beta_j,
                mask_even,
                mask_odd,
                rng,
                accel_backend=accel_backend,
            )
            if sweep % sample_every == 0:
                e_per_spin = _total_energy(spins, coupling_j) / n_sites
                m_signed = float(np.sum(spins)) / n_sites
                energies.append(e_per_spin)
                signed_mags.append(m_signed)
                abs_mags.append(abs(m_signed))
                if on_step is not None:
                    on_step(
                        sweep,
                        n_sweeps,
                        {"energy": e_per_spin, "abs_mag": abs(m_signed)},
                    )

        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data={
                "final_lattice": spins.copy(),
                "energies": np.asarray(energies, dtype=np.float64),
                "magnetizations": np.asarray(abs_mags, dtype=np.float64),
                "signed_magnetizations": np.asarray(signed_mags, dtype=np.float64),
                "J": np.float64(coupling_j),
                "temperature": np.float64(temperature),
                "kB": np.float64(k_b),
            },
            metadata={
                "L": lattice_size,
                "n_therm": n_therm,
                "n_sweeps": n_sweeps,
                "seed": seed,
                "accel_backend": accel_backend,
            },
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        energies = np.asarray(result.data["energies"], dtype=np.float64)
        if energies.size < 2 or not np.all(np.isfinite(energies)):
            return AuditReport(
                passed=False,
                residuals={
                    "nonfinite_energy_count": float(np.sum(~np.isfinite(energies))),
                    "thermalization_drift": float("inf"),
                },
                thresholds={
                    "max_thermalization_drift": float(
                        thresholds.get("max_thermalization_drift", 0.2)
                    ),
                },
                warnings=("Energy trajectory contains non-finite values or too few samples.",),
            )

        mid = energies.size // 2
        e_first = float(np.mean(energies[:mid]))
        e_second = float(np.mean(energies[mid:]))
        e_mean = float(np.mean(energies))
        drift = abs(e_first - e_second) / max(abs(e_mean), 1e-12)

        max_drift = float(thresholds.get("max_thermalization_drift", 0.2))
        residuals = {
            "nonfinite_energy_count": 0.0,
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


class MagnetizationObservable:
    """Computes mean absolute magnetization per spin with bootstrap standard error."""

    name = "statphys.magnetization"
    domain = "statphys"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        mags = np.asarray(result.data["magnetizations"], dtype=np.float64)
        n_bootstrap = int(params.get("n_bootstrap", 200))
        bootstrap_seed = int(params.get("bootstrap_seed", 0))

        mean_mag = float(np.mean(mags))
        rng = np.random.default_rng(bootstrap_seed)
        indices = rng.integers(0, mags.size, size=(n_bootstrap, mags.size))
        boot_means = np.mean(mags[indices], axis=1)
        stderr = float(np.std(boot_means, ddof=1))

        return ObservableValue(
            name=self.name,
            value=mean_mag,
            units="1",
            stderr=stderr,
            latex_macro="M",
        )
