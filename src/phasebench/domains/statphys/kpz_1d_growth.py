"""1D Kardar-Parisi-Zhang (KPZ) Interface Growth solver via Restricted Solid-on-Solid (RSOS).

Simulates kinetic roughening of a 1D periodic discrete interface h_i(t) (i = 0, ..., L-1)
initialized flat (h_i(0) = 0) using vectorized even-odd sublattice updates:

  - RSOS mode (``model="rsos"``, default): A proposed deposition h_i -> h_i + 1 is accepted
    only if both nearest-neighbor height differences remain within the slope bound
    |h_i + 1 - h_{i +/- 1}| <= max_slope (default m = 1, Kim-Kosterlitz model).
    Because even sites only depend on odd neighbors (and vice versa), updating all even
    sites together and then all odd sites together preserves the exact microscopic RSOS
    slope constraint at every step while keeping ensemble simulation fast in pure NumPy.
    The 1D RSOS model belongs to the KPZ universality class with:
      * Growth exponent:     beta  = 1/3
      * Roughness exponent:  alpha = 1/2
      * Dynamic exponent:    z     = alpha / beta = 3/2
      * Flat-IC height fluctuations governed by the Tracy-Widom GOE distribution
        (skewness S_GOE = 0.2935, excess kurtosis K_GOE = 0.1652 after accounting for
        the negative KPZ nonlinearity lambda < 0 of RSOS).

  - Random Deposition mode (``model="rd"``): Unconstrained independent column growth
    (no slope restriction) serving as an exact analytical benchmark with beta = 1/2,
    W(t) = sqrt((1 - 1/L) * p * (1 - p) * t), and zero asymptotic skewness.

References:
  - Kardar, Parisi & Zhang, Phys. Rev. Lett. 56, 889 (1986), DOI: 10.1103/PhysRevLett.56.889
  - Kim & Kosterlitz, Phys. Rev. Lett. 62, 2289 (1989), DOI: 10.1103/PhysRevLett.62.2289
  - Prahofer & Spohn, Phys. Rev. Lett. 84, 4882 (2000), DOI: 10.1103/PhysRevLett.84.4882
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult

# Exact 1D KPZ universality class exponents (Kardar, Parisi & Zhang 1986)
KPZ_BETA: float = 1.0 / 3.0
KPZ_ALPHA: float = 0.5
KPZ_Z: float = 1.5

# Exact Random Deposition (uncorrelated) growth exponent
RD_BETA: float = 0.5

# Exact Tracy-Widom GOE (flat initial condition) standardized cumulants (Prahofer & Spohn 2000)
TW_GOE_SKEWNESS: float = 0.29346452408
TW_GOE_EXCESS_KURTOSIS: float = 0.1652429384


def exact_rd_roughness(
    times: np.ndarray | float,
    p_deposit: float,
    n_sites: int,
) -> np.ndarray:
    """Return the exact analytical roughness W_RD(t) for unconstrained Random Deposition.

    In one sweep of random deposition, each independent column increments by +1 with
    probability ``p_deposit`` (Bernoulli variance ``p * (1 - p)`` per sweep). After ``t``
    sweeps, the expected sample variance across ``n_sites`` columns is
    ``(1 - 1/L) * p * (1 - p) * t``.
    """
    t_arr = np.asarray(times, dtype=np.float64)
    finite_size_factor = 1.0 - 1.0 / float(n_sites)
    return np.sqrt(np.maximum(0.0, finite_size_factor * p_deposit * (1.0 - p_deposit) * t_arr))


def exact_gaussian_pdf(z: np.ndarray | float) -> np.ndarray:
    """Return the standard normal probability density function N(0, 1)."""
    z_arr = np.asarray(z, dtype=np.float64)
    return np.exp(-0.5 * np.square(z_arr)) / math.sqrt(2.0 * math.pi)


def _jackknife_stderr(values: np.ndarray) -> float:
    """Compute the standard error of the mean across independent realizations."""
    n = int(values.size)
    if n <= 1:
        return 0.0
    return float(np.std(values, ddof=1) / math.sqrt(float(n)))


def _fit_power_law_exponent(
    times: np.ndarray,
    widths: np.ndarray,
    t_min: int,
    t_max: int,
) -> float:
    """Estimate the power-law exponent beta from a log-log linear fit of W(t) ~ t^beta."""
    mask = (times >= float(t_min)) & (times <= float(t_max)) & (widths > 0.0)
    if int(np.count_nonzero(mask)) < 3:
        mask = widths > 0.0
    if int(np.count_nonzero(mask)) < 2:
        return 0.0
    slope, _ = np.polyfit(np.log(times[mask]), np.log(widths[mask]), 1)
    return float(slope)


class KPZ1DGrowthSolver:
    """Vectorized 1D RSOS / Random Deposition solver for KPZ kinetic roughening."""

    name = "statphys.kpz_1d_growth"
    domain = "statphys"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        """Validate model mode, deposition probability, slope bound, and lattice grid."""
        model = str(physics_cfg.get("model", "rsos")).lower()
        if model not in ("rsos", "rd"):
            raise ValueError("physics.model must be either 'rsos' or 'rd'")

        max_slope = int(physics_cfg.get("max_slope", 1))
        if max_slope < 1:
            raise ValueError("physics.max_slope must be an integer >= 1")

        p_deposit = float(physics_cfg.get("p_deposit", 0.5))
        if not (0.0 < p_deposit < 1.0):
            raise ValueError("physics.p_deposit must lie strictly in (0, 1)")

        n_sites = int(grid_cfg.get("L", 128))
        if n_sites < 16 or n_sites % 2 != 0:
            raise ValueError("grid.L must be an even integer >= 16")

        n_realizations = int(grid_cfg.get("n_realizations", 64))
        if n_realizations < 4:
            raise ValueError("grid.n_realizations must be >= 4")

        n_sweeps = int(grid_cfg.get("n_sweeps", 400))
        if n_sweeps < 20:
            raise ValueError("grid.n_sweeps must be >= 20")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, dict[str, float]], None] | None = None,
    ) -> SimulationResult:
        """Run ensemble 1D RSOS or RD interface growth from a flat initial condition."""
        self.validate_config(physics_cfg, grid_cfg)

        model = str(physics_cfg.get("model", "rsos")).lower()
        max_slope = int(physics_cfg.get("max_slope", 1))
        p_deposit = float(physics_cfg.get("p_deposit", 0.5))

        n_sites = int(grid_cfg.get("L", 128))
        n_realizations = int(grid_cfg.get("n_realizations", 64))
        n_sweeps = int(grid_cfg.get("n_sweeps", 400))

        # Default growth-regime fit window avoids discrete early-time transients
        # and finite-size saturation (t_sat ~ L^(3/2)).
        default_t_min = max(12, n_sweeps // 20)
        default_t_max = min(n_sweeps, max(default_t_min + 10, int(0.15 * (n_sites ** 1.5))))
        fit_t_min = int(grid_cfg.get("fit_t_min", default_t_min))
        fit_t_max = int(grid_cfg.get("fit_t_max", default_t_max))
        if fit_t_max <= fit_t_min:
            fit_t_min = max(2, n_sweeps // 10)
            fit_t_max = max(fit_t_min + 5, n_sweeps // 2)

        rng = np.random.default_rng(int(seed))
        heights = np.zeros((n_realizations, n_sites), dtype=np.int32)

        # Even/odd sublattice indices and their periodic nearest neighbors
        even_idx = np.arange(0, n_sites, 2, dtype=np.int64)
        odd_idx = np.arange(1, n_sites, 2, dtype=np.int64)
        left_even = (even_idx - 1) % n_sites
        right_even = (even_idx + 1) % n_sites
        left_odd = (odd_idx - 1) % n_sites
        right_odd = (odd_idx + 1) % n_sites

        times = np.arange(1, n_sweeps + 1, dtype=np.float64)
        width_samples = np.zeros((n_realizations, n_sweeps), dtype=np.float64)
        mean_height_curve = np.zeros(n_sweeps, dtype=np.float64)

        # Record 4 spaced snapshots of realization 0 for visual profile inspection
        snapshot_steps = np.unique(
            np.clip(
                np.round(np.linspace(max(1, n_sweeps // 8), n_sweeps, 4)).astype(int),
                1,
                n_sweeps,
            )
        )
        snapshot_list: list[np.ndarray] = []
        snapshot_times_list: list[float] = []

        # Measure height-fluctuation skewness & kurtosis in the scaling growth regime
        fluct_measure_step = min(n_sweeps, max(fit_t_max, int(0.25 * (n_sites ** 1.5))))
        fluct_heights_snapshot: np.ndarray | None = None

        total_accepted = 0
        max_slope_violation = 0
        prev_mean_height = 0.0
        max_monotonicity_violation = 0.0

        half_sites = n_sites // 2
        for step_idx in range(n_sweeps):
            if model == "rsos":
                # Half-sweep 1: update even sites simultaneously (neighbors are fixed odd sites)
                attempt_e = rng.random((n_realizations, half_sites)) < p_deposit
                h_e = heights[:, even_idx]
                can_e = (
                    (h_e + 1 - heights[:, left_even] <= max_slope)
                    & (h_e + 1 - heights[:, right_even] <= max_slope)
                )
                delta_e = attempt_e & can_e
                heights[:, even_idx] = h_e + delta_e

                # Half-sweep 2: update odd sites simultaneously (neighbors are fixed even sites)
                attempt_o = rng.random((n_realizations, half_sites)) < p_deposit
                h_o = heights[:, odd_idx]
                can_o = (
                    (h_o + 1 - heights[:, left_odd] <= max_slope)
                    & (h_o + 1 - heights[:, right_odd] <= max_slope)
                )
                delta_o = attempt_o & can_o
                heights[:, odd_idx] = h_o + delta_o

                total_accepted += int(np.count_nonzero(delta_e)) + int(np.count_nonzero(delta_o))
            else:
                # Random Deposition: independent Bernoulli(+1) increment per site per sweep
                delta_all = rng.random((n_realizations, n_sites)) < p_deposit
                heights += delta_all
                total_accepted += int(np.count_nonzero(delta_all))

            # Per-realization spatial roughness W_r(t) = sqrt(Var_x(h_r(x, t)))
            row_means = np.mean(heights, axis=1, keepdims=True)
            row_vars = np.mean(np.square(heights - row_means), axis=1)
            width_samples[:, step_idx] = np.sqrt(row_vars)

            cur_mean_h = float(np.mean(row_means))
            mean_height_curve[step_idx] = cur_mean_h
            if cur_mean_h < prev_mean_height:
                max_monotonicity_violation = max(
                    max_monotonicity_violation, prev_mean_height - cur_mean_h
                )
            prev_mean_height = cur_mean_h

            step_num = step_idx + 1
            if step_num in snapshot_steps:
                h0 = heights[0].astype(np.float64)
                snapshot_list.append(h0 - float(np.mean(h0)))
                snapshot_times_list.append(float(step_num))

            if step_num == fluct_measure_step:
                fluct_heights_snapshot = heights.astype(np.float64, copy=True)

            if on_step is not None and (step_num == n_sweeps or step_num % max(1, n_sweeps // 10) == 0):
                on_step(
                    step_num,
                    {
                        "width": float(np.sqrt(np.mean(row_vars))),
                        "mean_height": cur_mean_h,
                    },
                )

        # Audit final RSOS slope constraint across all realizations and bonds
        if model == "rsos":
            neighbor_diffs = np.abs(np.roll(heights, -1, axis=1) - heights)
            max_slope_violation = int(max(0, int(np.max(neighbor_diffs)) - max_slope))

        # Audit exact total-height conservation against accepted deposition count
        expected_mean_height = float(total_accepted) / float(n_realizations * n_sites)
        height_conservation_err = abs(float(mean_height_curve[-1]) - expected_mean_height)

        # Ensemble-averaged roughness curve W(t) = sqrt(<Var_x(h)>) and stderr across realizations
        width_mean = np.sqrt(np.mean(np.square(width_samples), axis=0))
        width_stderr = np.std(width_samples, axis=0, ddof=1) / math.sqrt(float(n_realizations))

        # Growth exponent beta via log-log fit + per-realization standard error
        beta_mean = _fit_power_law_exponent(times, width_mean, fit_t_min, fit_t_max)
        per_real_betas = np.array(
            [
                _fit_power_law_exponent(times, width_samples[r], fit_t_min, fit_t_max)
                for r in range(n_realizations)
            ],
            dtype=np.float64,
        )
        beta_stderr = _jackknife_stderr(per_real_betas)

        # Late-time saturation roughness over the final 20% of sweeps
        late_start = max(0, int(0.8 * n_sweeps))
        per_real_sat = np.mean(width_samples[:, late_start:], axis=1)
        sat_width_mean = float(np.mean(width_mean[late_start:]))
        sat_width_stderr = _jackknife_stderr(per_real_sat)

        # Standardized height-fluctuation distribution P(chi)
        # In RSOS, the KPZ nonlinearity lambda is negative (tilted regions grow slower),
        # so chi = -(h - <h>) / sigma_h maps directly onto the positive-skewness TW-GOE convention.
        if fluct_heights_snapshot is None:
            fluct_heights_snapshot = heights.astype(np.float64, copy=True)

        sign_lambda = -1.0 if model == "rsos" else 1.0
        global_mean_h = float(np.mean(fluct_heights_snapshot))
        centered = sign_lambda * (fluct_heights_snapshot - global_mean_h)
        global_std = float(np.std(centered))
        if global_std > 1.0e-12:
            chi_all = centered / global_std
            skewness_val = float(np.mean(np.power(chi_all, 3)))
            kurtosis_val = float(np.mean(np.power(chi_all, 4)) - 3.0)
            per_real_skew = np.mean(np.power(chi_all, 3), axis=1)
            per_real_kurt = np.mean(np.power(chi_all, 4), axis=1) - 3.0
            skewness_stderr = _jackknife_stderr(per_real_skew)
            kurtosis_stderr = _jackknife_stderr(per_real_kurt)
        else:
            chi_all = np.zeros_like(centered)
            skewness_val = 0.0
            kurtosis_val = 0.0
            skewness_stderr = 0.0
            kurtosis_stderr = 0.0

        hist_edges = np.linspace(-4.0, 4.0, 33, dtype=np.float64)
        hist_density, _ = np.histogram(chi_all.ravel(), bins=hist_edges, density=True)
        hist_centers = 0.5 * (hist_edges[:-1] + hist_edges[1:])

        final_profile = heights[0].astype(np.float64) - float(np.mean(heights[0]))
        snapshots_arr = (
            np.stack(snapshot_list, axis=0)
            if snapshot_list
            else final_profile[None, :]
        )
        snapshot_times_arr = np.asarray(
            snapshot_times_list if snapshot_times_list else [float(n_sweeps)],
            dtype=np.float64,
        )
        growth_velocity = float(mean_height_curve[-1]) / float(n_sweeps)

        data: dict[str, Any] = {
            "L": np.asarray(n_sites, dtype=np.int64),
            "max_slope": np.asarray(max_slope, dtype=np.int64),
            "p_deposit": np.asarray(p_deposit, dtype=np.float64),
            "n_realizations": np.asarray(n_realizations, dtype=np.int64),
            "n_sweeps": np.asarray(n_sweeps, dtype=np.int64),
            "model_code": np.asarray(0 if model == "rsos" else 1, dtype=np.int64),
            "fit_t_min": np.asarray(fit_t_min, dtype=np.int64),
            "fit_t_max": np.asarray(fit_t_max, dtype=np.int64),
            "times": times,
            "width_mean": width_mean,
            "width_stderr": width_stderr,
            "mean_height": mean_height_curve,
            "sample_profile": final_profile,
            "sample_profiles_snapshots": snapshots_arr,
            "snapshot_times": snapshot_times_arr,
            "fluct_hist_edges": hist_edges,
            "fluct_hist_centers": hist_centers,
            "fluct_hist_density": hist_density,
            "growth_exponent_beta": np.asarray(beta_mean, dtype=np.float64),
            "growth_exponent_stderr": np.asarray(beta_stderr, dtype=np.float64),
            "saturation_width": np.asarray(sat_width_mean, dtype=np.float64),
            "saturation_width_stderr": np.asarray(sat_width_stderr, dtype=np.float64),
            "height_skewness": np.asarray(skewness_val, dtype=np.float64),
            "height_skewness_stderr": np.asarray(skewness_stderr, dtype=np.float64),
            "height_excess_kurtosis": np.asarray(kurtosis_val, dtype=np.float64),
            "height_excess_kurtosis_stderr": np.asarray(kurtosis_stderr, dtype=np.float64),
            "growth_velocity": np.asarray(growth_velocity, dtype=np.float64),
            "max_rsos_slope_violation": np.asarray(float(max_slope_violation), dtype=np.float64),
            "height_conservation_error": np.asarray(height_conservation_err, dtype=np.float64),
            "monotonicity_violation": np.asarray(max_monotonicity_violation, dtype=np.float64),
        }

        metadata = {
            "model": model,
            "L": n_sites,
            "max_slope": max_slope,
            "p_deposit": p_deposit,
            "n_realizations": n_realizations,
            "n_sweeps": n_sweeps,
            "seed": int(seed),
            "growth_exponent_beta": beta_mean,
            "saturation_width": sat_width_mean,
            "height_skewness": skewness_val,
            "height_excess_kurtosis": kurtosis_val,
            "growth_velocity": growth_velocity,
        }
        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data=data,
            metadata=metadata,
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        """Audit exact RSOS slope bound, deposition count conservation, and height monotonicity."""
        residuals = {
            "rsos_slope_violation": float(result.data["max_rsos_slope_violation"]),
            "height_conservation_error": float(result.data["height_conservation_error"]),
            "monotonicity_violation": float(result.data["monotonicity_violation"]),
        }
        defaults = {
            "rsos_slope_violation": 0.0,
            "height_conservation_error": 1.0e-12,
            "monotonicity_violation": 0.0,
        }
        effective_thresholds = {
            key: float(thresholds.get(key, default_val))
            for key, default_val in defaults.items()
        }
        warnings: list[str] = []
        passed = True
        for key, residual in residuals.items():
            limit = effective_thresholds[key]
            if not math.isfinite(residual) or residual > limit:
                passed = False
                warnings.append(f"{key}={residual:.3e} exceeds threshold {limit:.3e}")

        return AuditReport(
            passed=passed,
            residuals=residuals,
            thresholds=effective_thresholds,
            warnings=tuple(warnings),
        )


class KPZGrowthExponentObservable:
    """Estimated Family-Vicsek early-time growth exponent beta (W(t) ~ t^beta)."""

    name = "statphys.kpz_growth_exponent"
    domain = "statphys"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        val = float(result.data["growth_exponent_beta"])
        stderr = float(result.data["growth_exponent_stderr"])
        return ObservableValue(
            name=self.name,
            value=val,
            units="dimensionless",
            stderr=stderr,
            latex_macro=r"\KPZGrowthExponent",
        )


class KPZSaturationWidthObservable:
    """Late-time interface roughness W_sat (scales as L^alpha with alpha = 1/2 in 1D KPZ)."""

    name = "statphys.kpz_saturation_width"
    domain = "statphys"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        val = float(result.data["saturation_width"])
        stderr = float(result.data["saturation_width_stderr"])
        return ObservableValue(
            name=self.name,
            value=val,
            units="sites",
            stderr=stderr,
            latex_macro=r"\KPZSaturationWidth",
        )


class KPZHeightSkewnessObservable:
    """Standardized KPZ height-fluctuation skewness (TW-GOE benchmark = 0.2935 for flat IC)."""

    name = "statphys.kpz_height_skewness"
    domain = "statphys"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        val = float(result.data["height_skewness"])
        stderr = float(result.data["height_skewness_stderr"])
        return ObservableValue(
            name=self.name,
            value=val,
            units="dimensionless",
            stderr=stderr,
            latex_macro=r"\KPZHeightSkewness",
        )
