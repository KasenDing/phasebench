"""3D simple-cubic Ising model single-cluster Wolff Monte Carlo solver and susceptibility observable."""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult

# High-precision 3D simple-cubic Ising critical inverse coupling (Ferrenberg, Xu & Landau 2018)
ISING_3D_BETA_C = 0.221654626
ISING_3D_U4_CRIT = 0.4655


def exact_ising_3d_tc(coupling_j: float = 1.0, k_b: float = 1.0) -> float:
    """Return the high-precision 3D simple-cubic Ising critical temperature T_c = J / (k_B * beta_c)."""
    if coupling_j <= 0.0:
        raise ValueError("coupling_j must be positive")
    if k_b <= 0.0:
        raise ValueError("k_b must be positive")
    return float(coupling_j / (k_b * ISING_3D_BETA_C))


def ising_3d_high_t_energy_expansion(beta_j: float, coupling_j: float = 1.0) -> float:
    """Return the O(tanh^4) high-temperature series expansion for 3D simple-cubic energy per spin.

    From ln(Z)/N = ln(2) + 3 ln cosh(beta J) + 3 tanh^4(beta J) + O(tanh^6), differentiating gives:
        e / J = -3 tanh(beta J) - 12 tanh^3(beta J) sech^2(beta J).
    """
    if beta_j < 0.0:
        raise ValueError("beta_j must be non-negative")
    if coupling_j <= 0.0:
        raise ValueError("coupling_j must be positive")
    t = math.tanh(beta_j)
    sech2 = 1.0 - t * t
    return float(-coupling_j * (3.0 * t + 12.0 * (t ** 3) * sech2))


def _total_energy_3d(spins: np.ndarray, coupling_j: float) -> float:
    """Compute total nearest-neighbor 3D Ising energy on a periodic L x L x L cubic lattice."""
    dx = np.roll(spins, shift=-1, axis=0)
    dy = np.roll(spins, shift=-1, axis=1)
    dz = np.roll(spins, shift=-1, axis=2)
    return float(-coupling_j * np.sum(spins * (dx + dy + dz)))


def _wolff_3d_cluster_step(
    spins: np.ndarray,
    lattice_size: int,
    p_add: float,
    rng: np.random.Generator,
) -> int:
    """Execute one single-cluster Wolff update on a 3D periodic cubic lattice in place."""
    x0 = int(rng.integers(0, lattice_size))
    y0 = int(rng.integers(0, lattice_size))
    z0 = int(rng.integers(0, lattice_size))
    seed_spin = spins[x0, y0, z0]
    flipped_spin = -seed_spin

    spins[x0, y0, z0] = flipped_spin
    stack = [(x0, y0, z0)]
    cluster_size = 1
    random_draw = rng.random
    last = lattice_size - 1

    while stack:
        x, y, z = stack.pop()
        xm = x - 1 if x > 0 else last
        xp = x + 1 if x < last else 0
        ym = y - 1 if y > 0 else last
        yp = y + 1 if y < last else 0
        zm = z - 1 if z > 0 else last
        zp = z + 1 if z < last else 0

        if spins[xm, y, z] == seed_spin and random_draw() < p_add:
            spins[xm, y, z] = flipped_spin
            stack.append((xm, y, z))
            cluster_size += 1
        if spins[xp, y, z] == seed_spin and random_draw() < p_add:
            spins[xp, y, z] = flipped_spin
            stack.append((xp, y, z))
            cluster_size += 1
        if spins[x, ym, z] == seed_spin and random_draw() < p_add:
            spins[x, ym, z] = flipped_spin
            stack.append((x, ym, z))
            cluster_size += 1
        if spins[x, yp, z] == seed_spin and random_draw() < p_add:
            spins[x, yp, z] = flipped_spin
            stack.append((x, yp, z))
            cluster_size += 1
        if spins[x, y, zm] == seed_spin and random_draw() < p_add:
            spins[x, y, zm] = flipped_spin
            stack.append((x, y, zm))
            cluster_size += 1
        if spins[x, y, zp] == seed_spin and random_draw() < p_add:
            spins[x, y, zp] = flipped_spin
            stack.append((x, y, zp))
            cluster_size += 1

    return cluster_size


class Ising3DWolffSolver:
    """3D periodic simple-cubic Ising solver using single-cluster Wolff Monte Carlo updates."""

    name = "statphys.ising_3d_wolff"
    domain = "statphys"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        coupling_j = float(physics_cfg.get("J", 1.0))
        temperature = float(physics_cfg.get("temperature", exact_ising_3d_tc()))
        k_b = float(physics_cfg.get("kB", 1.0))
        if coupling_j <= 0.0:
            raise ValueError("J must be positive for ferromagnetic 3D Wolff updates")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        if k_b <= 0.0:
            raise ValueError("kB must be positive")

        lattice_size = int(grid_cfg.get("L", 10))
        n_therm = int(grid_cfg.get("n_therm", 150))
        n_clusters = int(grid_cfg.get("n_clusters", 500))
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
        k_b = float(physics_cfg.get("kB", 1.0))
        tc_ref = exact_ising_3d_tc(coupling_j, k_b)
        temperature = float(physics_cfg.get("temperature", tc_ref))
        beta_j = coupling_j / (k_b * temperature)
        p_add = 1.0 - math.exp(-2.0 * beta_j)

        lattice_size = int(grid_cfg.get("L", 10))
        n_therm = int(grid_cfg.get("n_therm", 150))
        n_clusters = int(grid_cfg.get("n_clusters", 500))
        sample_every = int(grid_cfg.get("sample_every", 2))
        init_mode = str(grid_cfg.get("init_mode", "aligned"))

        rng = np.random.default_rng(seed)
        if init_mode == "aligned":
            spins = np.ones((lattice_size, lattice_size, lattice_size), dtype=np.int8)
        else:
            spins = rng.choice(
                np.array([-1, 1], dtype=np.int8),
                size=(lattice_size, lattice_size, lattice_size),
            )

        n_sites = float(lattice_size ** 3)

        for _ in range(n_therm):
            _wolff_3d_cluster_step(spins, lattice_size, p_add, rng)

        energies: list[float] = []
        abs_mags: list[float] = []
        signed_mags: list[float] = []
        cluster_sizes: list[int] = []

        for step in range(1, n_clusters + 1):
            csize = _wolff_3d_cluster_step(spins, lattice_size, p_add, rng)
            cluster_sizes.append(csize)
            if step % sample_every == 0:
                e_per_spin = _total_energy_3d(spins, coupling_j) / n_sites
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
                "exact_tc": np.float64(tc_ref),
            },
            metadata={
                "L": lattice_size,
                "dimension": 3,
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
        n_sites = float(np.asarray(result.data["final_spins"]).size)

        max_drift = float(thresholds.get("max_thermalization_drift", 0.18))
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

        e_bound = 3.0 * coupling_j
        e_tol = 1e-9
        energy_violation = float(max(0.0, float(np.max(np.abs(energies) - e_bound))))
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


class MagneticSusceptibilityObservable:
    """Computes connected magnetic susceptibility chi = beta N (<|M|^2> - <|M|>^2) with bootstrap stderr."""

    name = "statphys.magnetic_susceptibility"
    domain = "statphys"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        mags = np.asarray(result.data["magnetizations"], dtype=np.float64)
        temperature = float(result.data["temperature"])
        k_b = float(result.data.get("kB", 1.0))
        n_sites = float(np.asarray(result.data["final_spins"]).size)

        n_bootstrap = int(params.get("n_bootstrap", 200))
        bootstrap_seed = int(params.get("bootstrap_seed", 0))

        if mags.size < 2 or not np.all(np.isfinite(mags)):
            raise ValueError("magnetizations must have at least 2 finite samples")
        if temperature <= 0.0 or k_b <= 0.0:
            raise ValueError("temperature and kB must be positive")
        if n_bootstrap <= 0:
            raise ValueError("n_bootstrap must be positive")

        beta = 1.0 / (k_b * temperature)
        prefactor = beta * n_sites
        chi_val = float(prefactor * np.var(mags))

        rng = np.random.default_rng(bootstrap_seed)
        indices = rng.integers(0, mags.size, size=(n_bootstrap, mags.size))
        boot_chi = prefactor * np.var(mags[indices], axis=1)
        stderr = float(np.std(boot_chi, ddof=1)) if n_bootstrap > 1 else 0.0

        return ObservableValue(
            name=self.name,
            value=chi_val,
            units="1/J",
            stderr=stderr,
            latex_macro=r"\MagneticSusceptibility",
        )
