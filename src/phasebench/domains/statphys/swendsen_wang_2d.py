"""2D Ising Swendsen-Wang multi-cluster Monte Carlo solver, FK cluster audit, and observables.

Implements the Swendsen-Wang (PRL 58, 86, 1987) Fortuin-Kasteleyn (FK) multi-cluster
algorithm on a periodic L x L square lattice (H = -J sum_{<i,j>} s_i s_j):

1. Activate each satisfied nearest-neighbor bond (s_i == s_j) with p_FK = 1 - exp(-2 * beta * J).
2. Decompose active bonds into connected FK clusters via C-accelerated graph traversal.
3. Reassign each FK cluster an independent uniform spin in {-1, +1}.

Audits the exact Fortuin-Kasteleyn cluster-partition conservation (sum_c |C_c| == L^2),
the exact FK improved susceptibility identity (chi_FK = <sum_c |C_c|^2> / L^2 == L^2 <m^2>),
and the Madras-Sokal integrated autocorrelation time tau_int.
"""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import ellipk

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult

ONSAGER_TC = float(2.0 / math.log(1.0 + math.sqrt(2.0)))


def onsager_exact_magnetization(temperature: float, coupling_j: float = 1.0, k_b: float = 1.0) -> float:
    """Exact Yang-Onsager spontaneous magnetization m(T) for the infinite 2D Ising lattice."""
    tc = ONSAGER_TC * coupling_j / k_b
    if temperature >= tc:
        return 0.0
    beta_j = coupling_j / (k_b * temperature)
    s = math.sinh(2.0 * beta_j)
    val = 1.0 - s ** (-4)
    return float(val ** 0.125) if val > 0.0 else 0.0


def onsager_exact_energy_per_site(temperature: float, coupling_j: float = 1.0, k_b: float = 1.0) -> float:
    """Exact Onsager internal energy per spin e(T) for the infinite 2D Ising lattice."""
    beta_j = coupling_j / (k_b * temperature)
    s = math.sinh(2.0 * beta_j)
    c = math.cosh(2.0 * beta_j)
    k_mod = 2.0 * s / (c * c)
    k_sq = min(k_mod * k_mod, 1.0 - 1e-15)
    # At T = Tc, k_mod = 1 and (2 tanh^2(2 beta J) - 1) = 0, so the K(k) term vanishes smoothly
    factor = 2.0 * (math.tanh(2.0 * beta_j) ** 2) - 1.0
    if abs(factor) < 1e-12:
        return float(-coupling_j * (c / s))
    return float(-coupling_j * (c / s) * (1.0 + (2.0 / math.pi) * factor * float(ellipk(k_sq))))


def integrated_autocorr_time(series: np.ndarray, window_c: float = 5.0) -> tuple[float, np.ndarray]:
    """Madras-Sokal self-consistent integrated autocorrelation time tau_int and rho(k).

    Returns:
        tau_int: integrated autocorrelation time in sweeps (>= 0.5).
        rho: normalized autocorrelation function rho(k) for lags k = 0..max_lag.
    """
    x = np.asarray(series, dtype=np.float64)
    n = x.size
    if n < 8:
        return 0.5, np.ones(1, dtype=np.float64)

    dx = x - np.mean(x)
    var = float(np.dot(dx, dx) / n)
    max_lag = min(n // 2, 100)
    if var <= 1e-15:
        return 0.5, np.ones(max_lag + 1, dtype=np.float64)

    # Zero-padded FFT autocorrelation
    n_fft = 1 << (2 * n - 1).bit_length()
    fx = np.fft.rfft(dx, n=n_fft)
    acf = np.fft.irfft(fx * np.conj(fx), n=n_fft)[: max_lag + 1]
    norm = np.arange(n, n - max_lag - 1, -1, dtype=np.float64)
    rho = (acf / norm) / var
    rho[0] = 1.0

    tau = 0.5
    for k in range(1, max_lag + 1):
        if rho[k] <= 0.0:
            break
        tau += float(rho[k])
        if k >= window_c * tau:
            break
    return float(max(0.5, tau)), rho


def _total_energy(spins: np.ndarray, coupling_j: float) -> float:
    """Total nearest-neighbor Ising energy on a periodic square lattice."""
    right = np.roll(spins, shift=-1, axis=1)
    down = np.roll(spins, shift=-1, axis=0)
    return float(-coupling_j * np.sum(spins * (right + down)))


def _swendsen_wang_sweep(
    spins: np.ndarray,
    p_fk: float,
    rng: np.random.Generator,
    idx_grid: np.ndarray,
    right_idx: np.ndarray,
    down_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Execute one Swendsen-Wang multi-cluster sweep in place.

    Returns:
        spins: updated L x L spin array in {-1, +1}
        labels: L x L integer FK cluster labels
        cluster_sizes: 1D array of cluster sizes |C_c|
    """
    n_sites = spins.size
    # Satisfied horizontal & vertical bonds
    same_right = spins == np.roll(spins, shift=-1, axis=1)
    same_down = spins == np.roll(spins, shift=-1, axis=0)

    active_right = same_right & (rng.random(spins.shape) < p_fk)
    active_down = same_down & (rng.random(spins.shape) < p_fk)

    u_r = idx_grid[active_right]
    v_r = right_idx[active_right]
    u_d = idx_grid[active_down]
    v_d = down_idx[active_down]

    rows = np.concatenate((u_r, u_d))
    cols = np.concatenate((v_r, v_d))
    data = np.ones(rows.size, dtype=np.int8)
    graph = csr_matrix((data, (rows, cols)), shape=(n_sites, n_sites))

    n_comp, labels_flat = connected_components(csgraph=graph, directed=False, return_labels=True)
    cluster_sizes = np.bincount(labels_flat, minlength=n_comp)

    # Independent uniform spin assignment per FK cluster
    cluster_spins = rng.choice(np.array([-1, 1], dtype=np.int8), size=n_comp)
    new_spins = cluster_spins[labels_flat].reshape(spins.shape)
    return new_spins, labels_flat.reshape(spins.shape), cluster_sizes


class SwendsenWang2DSolver:
    """2D periodic square-lattice Ising solver using Swendsen-Wang multi-cluster updates."""

    name = "statphys.swendsen_wang_2d"
    domain = "statphys"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        coupling_j = float(physics_cfg.get("J", 1.0))
        temperature = float(physics_cfg.get("temperature", ONSAGER_TC))
        k_b = float(physics_cfg.get("kB", 1.0))
        if coupling_j <= 0.0:
            raise ValueError("J must be positive for ferromagnetic Swendsen-Wang updates")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        if k_b <= 0.0:
            raise ValueError("kB must be positive")

        lattice_size = int(grid_cfg.get("L", 16))
        n_therm = int(grid_cfg.get("n_therm", 120))
        n_sweeps = int(grid_cfg.get("n_sweeps", 400))
        init_mode = str(grid_cfg.get("init_mode", "random"))

        if lattice_size < 4:
            raise ValueError("L must be an integer >= 4")
        if n_therm < 0:
            raise ValueError("n_therm must be non-negative")
        if n_sweeps < 20:
            raise ValueError("n_sweeps must be at least 20")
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
        temperature = float(physics_cfg.get("temperature", ONSAGER_TC))
        k_b = float(physics_cfg.get("kB", 1.0))
        beta_j = coupling_j / (k_b * temperature)
        p_fk = 1.0 - math.exp(-2.0 * beta_j)

        lattice_size = int(grid_cfg.get("L", 16))
        n_therm = int(grid_cfg.get("n_therm", 120))
        n_sweeps = int(grid_cfg.get("n_sweeps", 400))
        init_mode = str(grid_cfg.get("init_mode", "random"))

        rng = np.random.default_rng(seed)
        n_sites = lattice_size * lattice_size
        idx_grid = np.arange(n_sites, dtype=np.int32).reshape(lattice_size, lattice_size)
        right_idx = np.roll(idx_grid, shift=-1, axis=1)
        down_idx = np.roll(idx_grid, shift=-1, axis=0)

        if init_mode == "aligned":
            spins = np.ones((lattice_size, lattice_size), dtype=np.int8)
        else:
            spins = rng.choice(np.array([-1, 1], dtype=np.int8), size=(lattice_size, lattice_size))

        for _ in range(n_therm):
            spins, _, _ = _swendsen_wang_sweep(spins, p_fk, rng, idx_grid, right_idx, down_idx)

        mag_series = np.empty(n_sweeps, dtype=np.float64)
        abs_mag_series = np.empty(n_sweeps, dtype=np.float64)
        energy_series = np.empty(n_sweeps, dtype=np.float64)
        fk_chi_series = np.empty(n_sweeps, dtype=np.float64)
        largest_frac_series = np.empty(n_sweeps, dtype=np.float64)
        n_clusters_series = np.empty(n_sweeps, dtype=np.int32)
        max_partition_err = 0.0

        final_labels = np.zeros((lattice_size, lattice_size), dtype=np.int32)
        final_cluster_sizes = np.array([n_sites], dtype=np.int64)

        for sweep in range(n_sweeps):
            spins, labels, c_sizes = _swendsen_wang_sweep(
                spins, p_fk, rng, idx_grid, right_idx, down_idx
            )
            part_err = abs(float(np.sum(c_sizes)) - float(n_sites))
            if part_err > max_partition_err:
                max_partition_err = part_err

            m = float(np.mean(spins))
            mag_series[sweep] = m
            abs_mag_series[sweep] = abs(m)
            energy_series[sweep] = _total_energy(spins, coupling_j) / n_sites
            fk_chi_series[sweep] = float(np.sum(c_sizes.astype(np.float64) ** 2)) / n_sites
            largest_frac_series[sweep] = float(np.max(c_sizes)) / n_sites
            n_clusters_series[sweep] = int(c_sizes.size)

            if sweep == n_sweeps - 1:
                final_labels = labels.astype(np.int32)
                final_cluster_sizes = c_sizes.astype(np.int64)

            if on_step is not None and (sweep % max(1, n_sweeps // 20) == 0 or sweep == n_sweeps - 1):
                on_step(sweep + 1, n_sweeps, {"abs_m": abs_mag_series[sweep]})

        tau_energy, rho_energy = integrated_autocorr_time(energy_series)
        tau_mag, rho_mag = integrated_autocorr_time(abs_mag_series)

        chi_fk_mean = float(np.mean(fk_chi_series))
        chi_spin_mean = float(n_sites * np.mean(mag_series**2))

        e_exact = onsager_exact_energy_per_site(temperature, coupling_j, k_b)
        m_exact = onsager_exact_magnetization(temperature, coupling_j, k_b)

        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data={
                "magnetization": mag_series,
                "abs_magnetization": abs_mag_series,
                "energy_per_spin": energy_series,
                "fk_susceptibility_series": fk_chi_series,
                "largest_cluster_frac_series": largest_frac_series,
                "n_clusters_series": n_clusters_series,
                "autocorr_lags": np.arange(rho_energy.size, dtype=np.int32),
                "autocorr_energy": rho_energy,
                "autocorr_abs_mag": rho_mag,
                "final_spins": spins,
                "final_cluster_labels": final_labels,
                "final_cluster_sizes": final_cluster_sizes,
            },
            metadata={
                "solver": self.name,
                "J": coupling_j,
                "temperature": temperature,
                "kB": k_b,
                "p_fk": float(p_fk),
                "L": lattice_size,
                "n_therm": n_therm,
                "n_sweeps": n_sweeps,
                "onsager_tc": float(ONSAGER_TC * coupling_j / k_b),
                "onsager_energy_exact": e_exact,
                "onsager_magnetization_exact": m_exact,
                "chi_fk_mean": chi_fk_mean,
                "chi_spin_mean": chi_spin_mean,
                "tau_int_energy": tau_energy,
                "tau_int_abs_mag": tau_mag,
                "max_partition_error": float(max_partition_err),
            },
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        meta = result.metadata
        part_err = float(meta["max_partition_error"])
        chi_fk = float(meta["chi_fk_mean"])
        chi_spin = float(meta["chi_spin_mean"])
        tau_e = float(meta["tau_int_energy"])
        n_sweeps = int(meta["n_sweeps"])

        fk_rel_err = abs(chi_fk - chi_spin) / max(chi_fk, chi_spin, 1e-9)
        autocorr_ratio = tau_e / max(1, n_sweeps)

        max_part_err = float(thresholds.get("max_partition_error", 1e-12))
        max_fk_err = float(thresholds.get("max_fk_identity_rel_error", 0.25))
        max_tau_ratio = float(thresholds.get("max_autocorr_ratio", 0.15))

        warnings: list[str] = []
        if part_err > max_part_err:
            warnings.append(f"FK cluster partition error {part_err:.3e} exceeds {max_part_err:.3e}")
        if fk_rel_err > max_fk_err:
            warnings.append(
                f"FK susceptibility identity mismatch {fk_rel_err:.3e} exceeds {max_fk_err:.3e}"
            )
        if autocorr_ratio > max_tau_ratio:
            warnings.append(
                f"Autocorrelation ratio tau_int/N = {autocorr_ratio:.3e} exceeds {max_tau_ratio:.3e}"
            )

        return AuditReport(
            passed=len(warnings) == 0,
            residuals={
                "cluster_partition_residual": float(part_err),
                "fk_identity_rel_error": float(fk_rel_err),
                "autocorr_time_ratio": float(autocorr_ratio),
            },
            thresholds={
                "max_partition_error": max_part_err,
                "max_fk_identity_rel_error": max_fk_err,
                "max_autocorr_ratio": max_tau_ratio,
            },
            warnings=warnings,
        )


class SWAutocorrTimeObservable:
    """Integrated autocorrelation time tau_int (in sweeps) of the energy per spin."""

    name = "statphys.sw_autocorr_time"
    units = "sweeps"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        energy = np.asarray(result.data["energy_per_spin"], dtype=np.float64)
        tau, _ = integrated_autocorr_time(energy)
        # Madras-Sokal approximate standard error: SE(tau) ~ tau * sqrt(2 * (2M + 1) / N)
        n = max(1, energy.size)
        m_win = min(n // 2, max(1.0, 5.0 * tau))
        stderr = float(tau * math.sqrt(min(1.0, 2.0 * (2.0 * m_win + 1.0) / n)))
        return ObservableValue(
            name=self.name,
            value=float(tau),
            stderr=stderr,
            units=self.units,
            latex_macro=r"\SWAutocorrTime",
        )


class SWFKSusceptibilityObservable:
    """Improved Fortuin-Kasteleyn cluster susceptibility estimator chi_FK = <sum |C|^2> / L^2."""

    name = "statphys.sw_fk_susceptibility"
    units = "dimensionless"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        fk_chi = np.asarray(result.data["fk_susceptibility_series"], dtype=np.float64)
        tau, _ = integrated_autocorr_time(fk_chi)
        n_eff = max(1.0, fk_chi.size / (2.0 * tau))
        val = float(np.mean(fk_chi))
        stderr = float(np.std(fk_chi, ddof=1) / math.sqrt(n_eff)) if fk_chi.size > 1 else 0.0
        return ObservableValue(
            name=self.name,
            value=val,
            stderr=stderr,
            units=self.units,
            latex_macro=r"\SWFKSusceptibility",
        )


class SWLargestClusterFracObservable:
    """Mean largest Fortuin-Kasteleyn cluster fraction <C_max> / L^2."""

    name = "statphys.sw_largest_cluster_frac"
    units = "dimensionless"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        frac = np.asarray(result.data["largest_cluster_frac_series"], dtype=np.float64)
        tau, _ = integrated_autocorr_time(frac)
        n_eff = max(1.0, frac.size / (2.0 * tau))
        val = float(np.mean(frac))
        stderr = float(np.std(frac, ddof=1) / math.sqrt(n_eff)) if frac.size > 1 else 0.0
        return ObservableValue(
            name=self.name,
            value=val,
            stderr=stderr,
            units=self.units,
            latex_macro=r"\SWLargestCluster",
        )
