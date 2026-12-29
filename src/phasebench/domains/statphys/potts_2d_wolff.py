"""2D q-state Potts model single-cluster Wolff Monte Carlo solver and observables."""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult


def exact_potts_2d_tc(q: int, coupling_j: float = 1.0, k_b: float = 1.0) -> float:
    """Return the exact self-dual critical temperature k_B T_c / J = 1 / ln(1 + sqrt(q))."""
    if q < 2:
        raise ValueError("q must be an integer >= 2")
    if coupling_j <= 0.0:
        raise ValueError("coupling_j must be positive")
    if k_b <= 0.0:
        raise ValueError("k_b must be positive")
    return float(coupling_j / (k_b * math.log(1.0 + math.sqrt(float(q)))))


def exact_potts_2d_critical_energy(q: int, coupling_j: float = 1.0) -> float:
    """Return the exact self-dual internal energy per site e_c(q) = -J (1 + 1 / sqrt(q)).

    For continuous transitions (q <= 4) this is the exact critical energy density; for
    first-order transitions (q >= 5) it equals the midpoint (e_+ + e_-) / 2 of the two
    coexisting phases at T_c(q).
    """
    if q < 2:
        raise ValueError("q must be an integer >= 2")
    if coupling_j <= 0.0:
        raise ValueError("coupling_j must be positive")
    return float(-coupling_j * (1.0 + 1.0 / math.sqrt(float(q))))


def exact_potts_2d_high_t_energy(q: int, coupling_j: float = 1.0) -> float:
    """Return the infinite-temperature internal energy per site e_inf(q) = -2 J / q."""
    if q < 2:
        raise ValueError("q must be an integer >= 2")
    if coupling_j <= 0.0:
        raise ValueError("coupling_j must be positive")
    return float(-2.0 * coupling_j / float(q))


def potts_transition_order(q: int) -> str:
    """Classify the 2D q-state Potts phase transition order (continuous for q<=4, first_order for q>=5)."""
    if q < 2:
        raise ValueError("q must be an integer >= 2")
    return "continuous" if q <= 4 else "first_order"


def _total_energy(spins: np.ndarray, coupling_j: float) -> float:
    """Compute total nearest-neighbor Potts energy H = -J sum_{<i,j>} delta(s_i, s_j)."""
    right = np.roll(spins, shift=-1, axis=1)
    down = np.roll(spins, shift=-1, axis=0)
    matches = int(np.sum(spins == right)) + int(np.sum(spins == down))
    return float(-coupling_j * matches)


def _potts_order_parameter(spins: np.ndarray, q: int) -> tuple[float, np.ndarray]:
    """Compute canonical Potts order parameter m = (q * max_a f_a - 1) / (q - 1) and state fractions."""
    counts = np.bincount(spins.ravel(), minlength=q).astype(np.float64)
    fractions = counts / float(spins.size)
    max_frac = float(np.max(fractions))
    order_param = float((q * max_frac - 1.0) / float(q - 1))
    return order_param, fractions


def _wolff_potts_cluster_step(
    spins: np.ndarray,
    lattice_size: int,
    q: int,
    p_add: float,
    rng: np.random.Generator,
) -> int:
    """Execute one single-cluster Wolff update for the q-state Potts model in place."""
    r0 = int(rng.integers(0, lattice_size))
    c0 = int(rng.integers(0, lattice_size))
    seed_state = int(spins[r0, c0])
    new_state = (seed_state + int(rng.integers(1, q))) % q

    spins[r0, c0] = new_state
    stack = [(r0, c0)]
    cluster_size = 1
    random_draw = rng.random

    while stack:
        r, c = stack.pop()
        r_up = r - 1 if r > 0 else lattice_size - 1
        r_dn = r + 1 if r + 1 < lattice_size else 0
        c_lt = c - 1 if c > 0 else lattice_size - 1
        c_rt = c + 1 if c + 1 < lattice_size else 0

        if spins[r_up, c] == seed_state and random_draw() < p_add:
            spins[r_up, c] = new_state
            stack.append((r_up, c))
            cluster_size += 1
        if spins[r_dn, c] == seed_state and random_draw() < p_add:
            spins[r_dn, c] = new_state
            stack.append((r_dn, c))
            cluster_size += 1
        if spins[r, c_lt] == seed_state and random_draw() < p_add:
            spins[r, c_lt] = new_state
            stack.append((r, c_lt))
            cluster_size += 1
        if spins[r, c_rt] == seed_state and random_draw() < p_add:
            spins[r, c_rt] = new_state
            stack.append((r, c_rt))
            cluster_size += 1

    return cluster_size


class Potts2DWolffSolver:
    """2D periodic square-lattice q-state Potts solver using single-cluster Wolff updates."""

    name = "statphys.potts_2d_wolff"
    domain = "statphys"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        q = int(physics_cfg.get("q", 3))
        coupling_j = float(physics_cfg.get("J", 1.0))
        temperature = float(physics_cfg.get("temperature", exact_potts_2d_tc(max(q, 2))))
        k_b = float(physics_cfg.get("kB", 1.0))
        if q < 2:
            raise ValueError("q must be an integer >= 2")
        if coupling_j <= 0.0:
            raise ValueError("J must be positive for ferromagnetic Potts Wolff updates")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        if k_b <= 0.0:
            raise ValueError("kB must be positive")

        lattice_size = int(grid_cfg.get("L", 16))
        n_therm = int(grid_cfg.get("n_therm", 250))
        n_clusters = int(grid_cfg.get("n_clusters", 800))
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

        q = int(physics_cfg.get("q", 3))
        coupling_j = float(physics_cfg.get("J", 1.0))
        k_b = float(physics_cfg.get("kB", 1.0))
        tc_exact = exact_potts_2d_tc(q, coupling_j, k_b)
        ec_exact = exact_potts_2d_critical_energy(q, coupling_j)
        temperature = float(physics_cfg.get("temperature", tc_exact))
        beta_j = coupling_j / (k_b * temperature)
        p_add = 1.0 - math.exp(-beta_j)

        lattice_size = int(grid_cfg.get("L", 16))
        n_therm = int(grid_cfg.get("n_therm", 250))
        n_clusters = int(grid_cfg.get("n_clusters", 800))
        sample_every = int(grid_cfg.get("sample_every", 2))
        init_mode = str(grid_cfg.get("init_mode", "aligned"))

        rng = np.random.default_rng(seed)
        if init_mode == "aligned":
            spins = np.zeros((lattice_size, lattice_size), dtype=np.int16)
        else:
            spins = rng.integers(0, q, size=(lattice_size, lattice_size), dtype=np.int16)

        n_sites = float(lattice_size * lattice_size)

        for _ in range(n_therm):
            _wolff_potts_cluster_step(spins, lattice_size, q, p_add, rng)

        energies: list[float] = []
        order_params: list[float] = []
        cluster_sizes: list[int] = []
        last_fractions = np.full(q, 1.0 / float(q), dtype=np.float64)

        for step in range(1, n_clusters + 1):
            csize = _wolff_potts_cluster_step(spins, lattice_size, q, p_add, rng)
            cluster_sizes.append(csize)
            if step % sample_every == 0:
                e_per_spin = _total_energy(spins, coupling_j) / n_sites
                m_val, last_fractions = _potts_order_parameter(spins, q)
                energies.append(e_per_spin)
                order_params.append(m_val)
                if on_step is not None:
                    on_step(
                        step,
                        n_clusters,
                        {
                            "energy": e_per_spin,
                            "order_param": m_val,
                            "cluster_size": csize,
                        },
                    )

        order_arr = np.asarray(order_params, dtype=np.float64)
        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data={
                "final_spins": spins.copy(),
                "energies": np.asarray(energies, dtype=np.float64),
                "order_parameters": order_arr,
                "magnetizations": order_arr.copy(),
                "cluster_sizes": np.asarray(cluster_sizes, dtype=np.int64),
                "final_state_fractions": last_fractions.copy(),
                "q": np.int64(q),
                "J": np.float64(coupling_j),
                "temperature": np.float64(temperature),
                "kB": np.float64(k_b),
                "exact_tc": np.float64(tc_exact),
                "exact_critical_energy": np.float64(ec_exact),
            },
            metadata={
                "q": q,
                "L": lattice_size,
                "n_therm": n_therm,
                "n_clusters": n_clusters,
                "sample_every": sample_every,
                "init_mode": init_mode,
                "transition_order": potts_transition_order(q),
                "seed": seed,
            },
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        energies = np.asarray(result.data["energies"], dtype=np.float64)
        order_params = np.asarray(result.data["order_parameters"], dtype=np.float64)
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
            + np.sum(~np.isfinite(order_params))
            + np.sum(~np.isfinite(cluster_sizes))
        )

        if (
            energies.size < 2
            or order_params.size == 0
            or cluster_sizes.size == 0
            or nonfinite_count > 0.0
        ):
            return AuditReport(
                passed=False,
                residuals={
                    "nonfinite_count": nonfinite_count,
                    "thermalization_drift": float("inf"),
                    "energy_bound_violation": float("inf"),
                    "order_param_violation": float("inf"),
                    "cluster_size_violation": float("inf"),
                    "mean_cluster_fraction": float("nan"),
                },
                thresholds=applied_thresholds,
                warnings=("Simulation output contains non-finite values or insufficient samples.",),
            )

        e_min = -2.0 * coupling_j
        e_tol = 1e-9
        energy_violation = float(
            max(0.0, float(np.max(e_min - energies)), float(np.max(energies - 0.0)))
        )
        energy_ok = energy_violation <= e_tol

        order_violation = float(
            max(0.0, float(np.max(-order_params)), float(np.max(order_params - 1.0)))
        )
        order_ok = order_violation <= e_tol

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
                f"energy_bound_violation={energy_violation:.3e} outside [{e_min:.3f}, 0.000]"
            )
        if not order_ok:
            warnings.append(
                f"order_param_violation={order_violation:.3e} outside [0, 1]"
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
            "order_param_violation": order_violation,
            "cluster_size_violation": cluster_violation,
            "mean_cluster_fraction": mean_cluster_fraction,
        }
        passed = energy_ok and order_ok and cluster_ok and drift_ok

        return AuditReport(
            passed=passed,
            residuals=residuals,
            thresholds=applied_thresholds,
            warnings=tuple(warnings),
        )


class PottsOrderParameterObservable:
    """Computes the canonical q-state Potts order parameter <m> with bootstrap uncertainty."""

    name = "statphys.potts_order_parameter"
    domain = "statphys"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        arr = np.asarray(result.data["order_parameters"], dtype=np.float64)
        n_bootstrap = int(params.get("n_bootstrap", 200))
        bootstrap_seed = int(params.get("bootstrap_seed", 0))

        if arr.size == 0 or not np.all(np.isfinite(arr)):
            raise ValueError("order_parameters must be non-empty and finite")
        if n_bootstrap <= 0:
            raise ValueError("n_bootstrap must be positive")

        mean_m = float(np.mean(arr))
        rng = np.random.default_rng(bootstrap_seed)
        indices = rng.integers(0, arr.size, size=(n_bootstrap, arr.size))
        boot_means = np.mean(arr[indices], axis=1)
        stderr = float(np.std(boot_means, ddof=1)) if n_bootstrap > 1 else 0.0

        return ObservableValue(
            name=self.name,
            value=mean_m,
            units="1",
            stderr=stderr,
            latex_macro=r"\PottsOrderParam",
        )


class PottsSpecificHeatObservable:
    """Computes the dimensionless specific heat per site c_V / k_B = beta^2 N Var(e)."""

    name = "statphys.potts_specific_heat"
    domain = "statphys"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        energies = np.asarray(result.data["energies"], dtype=np.float64)
        temperature = float(result.data["temperature"])
        k_b = float(result.data.get("kB", 1.0))
        lattice_size = int(result.metadata.get("L", result.data["final_spins"].shape[0]))
        n_sites = float(lattice_size * lattice_size)

        n_bootstrap = int(params.get("n_bootstrap", 200))
        bootstrap_seed = int(params.get("bootstrap_seed", 0))

        if energies.size < 2 or not np.all(np.isfinite(energies)):
            raise ValueError("energies must have at least 2 finite samples")
        if temperature <= 0.0 or k_b <= 0.0:
            raise ValueError("temperature and kB must be positive")
        if n_bootstrap <= 0:
            raise ValueError("n_bootstrap must be positive")

        beta = 1.0 / (k_b * temperature)
        prefactor = (beta ** 2) * n_sites
        cv_val = float(prefactor * np.var(energies))

        rng = np.random.default_rng(bootstrap_seed)
        indices = rng.integers(0, energies.size, size=(n_bootstrap, energies.size))
        boot_vars = np.var(energies[indices], axis=1)
        boot_cv = prefactor * boot_vars
        stderr = float(np.std(boot_cv, ddof=1)) if n_bootstrap > 1 else 0.0

        return ObservableValue(
            name=self.name,
            value=cv_val,
            units="kB",
            stderr=stderr,
            latex_macro=r"\PottsSpecificHeat",
        )
