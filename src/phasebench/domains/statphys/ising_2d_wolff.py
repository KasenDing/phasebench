"""2D Ising model single-cluster Wolff Monte Carlo solver and Binder cumulant observable."""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult


def _total_energy(spins: np.ndarray, coupling_j: float) -> float:
    """Compute total nearest-neighbor Ising energy on a periodic square lattice."""
    right = np.roll(spins, shift=-1, axis=1)
    down = np.roll(spins, shift=-1, axis=0)
    return float(-coupling_j * np.sum(spins * (right + down)))


def _wolff_cluster_step(
    spins: np.ndarray,
    lattice_size: int,
    p_add: float,
    rng: np.random.Generator,
) -> int:
    """Execute one single-cluster Wolff update in place and return the flipped cluster size."""
    r0 = int(rng.integers(0, lattice_size))
    c0 = int(rng.integers(0, lattice_size))
    seed_spin = spins[r0, c0]
    flipped_spin = -seed_spin

    spins[r0, c0] = flipped_spin
    stack = [(r0, c0)]
    cluster_size = 1
    random_draw = rng.random

    while stack:
        r, c = stack.pop()
        r_up = r - 1 if r > 0 else lattice_size - 1
        r_dn = r + 1 if r + 1 < lattice_size else 0
        c_lt = c - 1 if c > 0 else lattice_size - 1
        c_rt = c + 1 if c + 1 < lattice_size else 0

        if spins[r_up, c] == seed_spin and random_draw() < p_add:
            spins[r_up, c] = flipped_spin
            stack.append((r_up, c))
            cluster_size += 1
        if spins[r_dn, c] == seed_spin and random_draw() < p_add:
            spins[r_dn, c] = flipped_spin
            stack.append((r_dn, c))
            cluster_size += 1
        if spins[r, c_lt] == seed_spin and random_draw() < p_add:
            spins[r, c_lt] = flipped_spin
            stack.append((r, c_lt))
            cluster_size += 1
        if spins[r, c_rt] == seed_spin and random_draw() < p_add:
            spins[r, c_rt] = flipped_spin
            stack.append((r, c_rt))
            cluster_size += 1

    return cluster_size


class Ising2DWolffSolver:
    """2D periodic square-lattice Ising solver using single-cluster Wolff Monte Carlo updates."""

    name = "statphys.ising_2d_wolff"
    domain = "statphys"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        coupling_j = float(physics_cfg.get("J", 1.0))
        temperature = float(physics_cfg.get("temperature", 2.269185))
        k_b = float(physics_cfg.get("kB", 1.0))
        if coupling_j <= 0.0:
            raise ValueError("J must be positive for ferromagnetic Wolff updates")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        if k_b <= 0.0:
            raise ValueError("kB must be positive")

        lattice_size = int(grid_cfg.get("L", 16))
        n_therm = int(grid_cfg.get("n_therm", 200))
        n_clusters = int(grid_cfg.get("n_clusters", 600))
        sample_every = int(grid_cfg.get("sample_every", 2))
        init_mode = str(grid_cfg.get("init_mode", "aligned"))

        if lattice_size < 4:
            raise ValueError("L must be an integer >= 4")
        if n_therm < 0:
            raise ValueError("n_therm must be non-negative")
        if n_clusters <= 0:
            raise ValueError("n_clusters must be positive")
        if sample_every <= 0:
            raise ValueError("sample_every must be positive")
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
        temperature = float(physics_cfg.get("temperature", 2.269185))
        k_b = float(physics_cfg.get("kB", 1.0))
        beta_j = coupling_j / (k_b * temperature)
        p_add = 1.0 - math.exp(-2.0 * beta_j)

        lattice_size = int(grid_cfg.get("L", 16))
        n_therm = int(grid_cfg.get("n_therm", 200))
        n_clusters = int(grid_cfg.get("n_clusters", 600))
        sample_every = int(grid_cfg.get("sample_every", 2))
        init_mode = str(grid_cfg.get("init_mode", "aligned"))

        rng = np.random.default_rng(seed)
        if init_mode == "aligned":
            spins = np.ones((lattice_size, lattice_size), dtype=np.int8)
        else:
            spins = rng.choice(
                np.array([-1, 1], dtype=np.int8),
                size=(lattice_size, lattice_size),
            )

        n_sites = float(lattice_size * lattice_size)

        for _ in range(n_therm):
            _wolff_cluster_step(spins, lattice_size, p_add, rng)

        energies: list[float] = []
        abs_mags: list[float] = []
        signed_mags: list[float] = []
        cluster_sizes: list[int] = []

        for step in range(1, n_clusters + 1):
            csize = _wolff_cluster_step(spins, lattice_size, p_add, rng)
            cluster_sizes.append(csize)
            if step % sample_every == 0:
                e_per_spin = _total_energy(spins, coupling_j) / n_sites
                m_signed = float(np.sum(spins)) / n_sites
                energies.append(e_per_spin)
                signed_mags.append(m_signed)
                abs_mags.append(abs(m_signed))
                if on_step is not None:
                    on_step(
                        step,
                        n_clusters,
                        {
                            "energy": e_per_spin,
                            "abs_mag": abs(m_signed),
                            "cluster_size": csize,
                        },
                    )

        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data={
                "final_spins": spins.copy(),
                "energies": np.asarray(energies, dtype=np.float64),
                "magnetizations": np.asarray(abs_mags, dtype=np.float64),
                "signed_magnetizations": np.asarray(signed_mags, dtype=np.float64),
                "cluster_sizes": np.asarray(cluster_sizes, dtype=np.int64),
                "J": np.float64(coupling_j),
                "temperature": np.float64(temperature),
                "kB": np.float64(k_b),
            },
            metadata={
                "L": lattice_size,
                "n_therm": n_therm,
                "n_clusters": n_clusters,
                "sample_every": sample_every,
                "init_mode": init_mode,
                "seed": seed,
            },
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        energies = np.asarray(result.data["energies"], dtype=np.float64)
        mags = np.asarray(result.data["magnetizations"], dtype=np.float64)
        cluster_sizes = np.asarray(result.data["cluster_sizes"], dtype=np.float64)
        coupling_j = float(result.data.get("J", 1.0))
        lattice_size = int(result.metadata.get("L", result.data["final_spins"].shape[0]))
        n_sites = float(lattice_size * lattice_size)

        max_drift = float(thresholds.get("max_thermalization_drift", 0.15))
        applied_thresholds = {
            "max_thermalization_drift": max_drift,
        }

        nonfinite_count = float(
            np.sum(~np.isfinite(energies))
            + np.sum(~np.isfinite(mags))
            + np.sum(~np.isfinite(cluster_sizes))
        )

        if (
            energies.size < 2
            or mags.size == 0
            or cluster_sizes.size == 0
            or nonfinite_count > 0.0
        ):
            return AuditReport(
                passed=False,
                residuals={
                    "nonfinite_count": nonfinite_count,
                    "thermalization_drift": float("inf"),
                    "energy_bound_violation": float("inf"),
                    "cluster_size_violation": float("inf"),
                    "mean_cluster_fraction": float("nan"),
                },
                thresholds=applied_thresholds,
                warnings=("Simulation output contains non-finite values or insufficient samples.",),
            )

        e_bound = 2.0 * coupling_j
        e_tol = 1e-9
        energy_violation = float(
            max(0.0, np.max(np.abs(energies) - e_bound))
        )
        energy_ok = energy_violation <= e_tol

        cluster_violation = float(
            np.sum((cluster_sizes <= 0.0) | (cluster_sizes > n_sites))
        )
        cluster_ok = cluster_violation == 0.0
        mean_cluster_fraction = float(np.mean(cluster_sizes) / n_sites)

        mid = energies.size // 2
        e_first = float(np.mean(energies[:mid]))
        e_second = float(np.mean(energies[mid:]))
        drift = abs(e_first - e_second)
        drift_ok = bool(np.isfinite(drift) and drift <= max_drift)

        warnings: list[str] = []
        if not energy_ok:
            warnings.append(
                f"energy_bound_violation={energy_violation:.3e} outside [-{e_bound:.3f}, {e_bound:.3f}]"
            )
        if not cluster_ok:
            warnings.append(
                f"cluster_size_violation={int(cluster_violation)} outside (0, {int(n_sites)}]"
            )
        if not drift_ok:
            warnings.append(
                f"thermalization_drift={drift:.3e} exceeds threshold {max_drift:.3e}"
            )

        residuals = {
            "nonfinite_count": 0.0,
            "thermalization_drift": float(drift),
            "energy_bound_violation": energy_violation,
            "cluster_size_violation": cluster_violation,
            "mean_cluster_fraction": mean_cluster_fraction,
        }
        passed = energy_ok and cluster_ok and drift_ok

        return AuditReport(
            passed=passed,
            residuals=residuals,
            thresholds=applied_thresholds,
            warnings=tuple(warnings),
        )


def _binder_from_sample(mags: np.ndarray) -> float:
    m2 = float(np.mean(mags ** 2))
    if m2 <= 0.0:
        return 0.0
    m4 = float(np.mean(mags ** 4))
    return float(1.0 - m4 / (3.0 * m2 * m2))


class BinderCumulantObservable:
    """Computes the fourth-order Binder cumulant U4 = 1 - <M^4> / (3 <M^2>^2)."""

    name = "statphys.binder_cumulant"
    domain = "statphys"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        mags = np.asarray(result.data["magnetizations"], dtype=np.float64)
        n_bootstrap = int(params.get("n_bootstrap", 200))
        bootstrap_seed = int(params.get("bootstrap_seed", 0))

        if mags.size == 0 or not np.all(np.isfinite(mags)):
            raise ValueError("magnetizations must be non-empty and finite")
        if n_bootstrap <= 0:
            raise ValueError("n_bootstrap must be positive")

        u4 = _binder_from_sample(mags)

        rng = np.random.default_rng(bootstrap_seed)
        indices = rng.integers(0, mags.size, size=(n_bootstrap, mags.size))
        samples = mags[indices]
        m2_boot = np.mean(samples ** 2, axis=1)
        m4_boot = np.mean(samples ** 4, axis=1)
        valid = m2_boot > 0.0
        boot_u4 = np.zeros(n_bootstrap, dtype=np.float64)
        boot_u4[valid] = 1.0 - m4_boot[valid] / (3.0 * m2_boot[valid] ** 2)
        stderr = float(np.std(boot_u4, ddof=1)) if n_bootstrap > 1 else 0.0

        return ObservableValue(
            name=self.name,
            value=u4,
            units="1",
            stderr=stderr,
            latex_macro=r"\BinderCumulant",
        )
