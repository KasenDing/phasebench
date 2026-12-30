"""2D square-lattice site percolation solver, cluster statistics, exact exponents, and observables.

Performs Monte Carlo sampling of independent site-occupation configurations on an L x L
square lattice with 4-neighbor connectivity (von Neumann neighborhood), computing
cluster-size distributions, giant-cluster percolation strength P_inf, Cardy horizontal
crossing probability R_h, and mean finite cluster size (susceptibility) chi.
"""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np
from scipy import ndimage

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult

# High-precision 2D square-lattice site percolation threshold (Jacobsen 2015 / Newman-Ziff 2000)
SITE_PERCOLATION_2D_PC: float = 0.59274605079210

# Exact 2D percolation critical exponents (Coulomb gas / SLE_6 / CFT)
PERCOLATION_2D_BETA: float = 5.0 / 36.0
PERCOLATION_2D_GAMMA: float = 43.0 / 18.0
PERCOLATION_2D_NU: float = 4.0 / 3.0
PERCOLATION_2D_TAU: float = 187.0 / 91.0
PERCOLATION_2D_DF: float = 91.0 / 48.0

# Exact Cardy horizontal crossing probability on a square (aspect ratio 1) at p_c
CARDY_SQUARE_CROSSING_PROB: float = 0.5

_CROSS_4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)


def exact_site_percolation_2d_pc() -> float:
    """Return the high-precision 2D square-lattice site percolation threshold p_c."""
    return SITE_PERCOLATION_2D_PC


def exact_percolation_2d_exponents() -> dict[str, float]:
    """Return exact 2D percolation critical exponents {beta, gamma, nu, tau, d_f}."""
    return {
        "beta": PERCOLATION_2D_BETA,
        "gamma": PERCOLATION_2D_GAMMA,
        "nu": PERCOLATION_2D_NU,
        "tau": PERCOLATION_2D_TAU,
        "d_f": PERCOLATION_2D_DF,
    }


def exact_isolated_site_density(p: float) -> float:
    """Exact bulk density of isolated occupied sites (size-1 clusters) n_1(p) = p * (1 - p)^4."""
    if not (0.0 <= p <= 1.0):
        raise ValueError("Occupation probability p must lie in [0, 1]")
    return float(p * ((1.0 - p) ** 4))


class Percolation2DSolver:
    """Monte Carlo 2D square-lattice site percolation solver with exact 4-neighbor labeling."""

    name = "statphys.percolation_2d"
    domain = "statphys"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        p = float(physics_cfg.get("p", SITE_PERCOLATION_2D_PC))
        if not (0.0 <= p <= 1.0):
            raise ValueError("Occupation probability p must lie in [0, 1]")

        lattice_size = int(grid_cfg.get("L", 32))
        n_samples = int(grid_cfg.get("n_samples", 400))
        if lattice_size < 3:
            raise ValueError("Lattice size L must be at least 3")
        if n_samples < 2:
            raise ValueError("n_samples must be at least 2")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, int, dict[str, Any]], None] | None = None,
    ) -> SimulationResult:
        self.validate_config(physics_cfg, grid_cfg)

        p = float(physics_cfg.get("p", SITE_PERCOLATION_2D_PC))
        lattice_size = int(grid_cfg.get("L", 32))
        n_samples = int(grid_cfg.get("n_samples", 400))
        n_sites = lattice_size * lattice_size

        rng = np.random.default_rng(seed)

        occ_fractions = np.empty(n_samples, dtype=np.float64)
        p_inf_samples = np.empty(n_samples, dtype=np.float64)
        crossing_h_samples = np.empty(n_samples, dtype=np.float64)
        crossing_v_samples = np.empty(n_samples, dtype=np.float64)
        spanning_any_samples = np.empty(n_samples, dtype=np.float64)
        mean_cluster_samples = np.empty(n_samples, dtype=np.float64)
        cluster_counts = np.empty(n_samples, dtype=np.float64)
        isolated_density_samples = np.empty(n_samples, dtype=np.float64)
        max_mass_residual = 0.0

        # Log-spaced histogram bins for cluster-size distribution n_s
        n_bins = 28
        bin_edges = np.unique(
            np.round(np.geomspace(1.0, max(float(n_sites), 2.0), n_bins + 1)).astype(np.int64)
        )
        if bin_edges[-1] <= n_sites:
            bin_edges = np.append(bin_edges, n_sites + 1)
        hist_counts = np.zeros(bin_edges.size - 1, dtype=np.float64)

        final_lattice = np.zeros((lattice_size, lattice_size), dtype=np.int8)
        final_labels = np.zeros((lattice_size, lattice_size), dtype=np.int32)
        largest_cluster_mask = np.zeros((lattice_size, lattice_size), dtype=np.int8)

        for idx in range(n_samples):
            occ = rng.random((lattice_size, lattice_size)) < p
            n_occ = int(np.sum(occ))
            occ_fractions[idx] = float(n_occ) / float(n_sites)

            if n_occ == 0:
                p_inf_samples[idx] = 0.0
                crossing_h_samples[idx] = 0.0
                crossing_v_samples[idx] = 0.0
                spanning_any_samples[idx] = 0.0
                mean_cluster_samples[idx] = 0.0
                cluster_counts[idx] = 0.0
                isolated_density_samples[idx] = 0.0
                if idx == n_samples - 1:
                    final_lattice = occ.astype(np.int8)
                    final_labels.fill(0)
                    largest_cluster_mask.fill(0)
                continue

            labels, n_clust = ndimage.label(occ, structure=_CROSS_4)
            sizes = np.bincount(labels.ravel())[1:]
            mass_res = abs(int(np.sum(sizes)) - n_occ)
            if mass_res > max_mass_residual:
                max_mass_residual = float(mass_res)

            max_idx = int(np.argmax(sizes))
            max_size = int(sizes[max_idx])
            p_inf_samples[idx] = float(max_size) / float(n_sites)
            cluster_counts[idx] = float(n_clust)

            # Interior isolated-site check (excludes boundary sites to match bulk p*(1-p)^4)
            interior_labels = labels[1:-1, 1:-1]
            if interior_labels.size > 0:
                size_lookup = np.zeros(n_clust + 1, dtype=np.int64)
                size_lookup[1:] = sizes
                iso_interior = int(np.sum(size_lookup[interior_labels] == 1))
                isolated_density_samples[idx] = float(iso_interior) / float(interior_labels.size)
            else:
                isolated_density_samples[idx] = 0.0

            # Horizontal (left-to-right) and vertical (top-to-bottom) crossing checks
            left_labels = set(np.unique(labels[:, 0]).tolist()) - {0}
            right_labels = set(np.unique(labels[:, -1]).tolist()) - {0}
            crossed_h = len(left_labels & right_labels) > 0

            top_labels = set(np.unique(labels[0, :]).tolist()) - {0}
            bot_labels = set(np.unique(labels[-1, :]).tolist()) - {0}
            crossed_v = len(top_labels & bot_labels) > 0

            crossing_h_samples[idx] = 1.0 if crossed_h else 0.0
            crossing_v_samples[idx] = 1.0 if crossed_v else 0.0
            spanning_any_samples[idx] = 1.0 if (crossed_h or crossed_v) else 0.0

            # Mean finite cluster size chi excluding the largest cluster
            if sizes.size > 1:
                total_mass = float(np.sum(sizes))
                total_s2 = float(np.sum(sizes.astype(np.float64) ** 2))
                finite_mass = total_mass - float(max_size)
                finite_s2 = total_s2 - float(max_size) ** 2
                mean_cluster_samples[idx] = finite_s2 / finite_mass if finite_mass > 0.0 else 0.0
            else:
                mean_cluster_samples[idx] = 0.0

            # Accumulate cluster-size histogram
            c_hist, _ = np.histogram(sizes, bins=bin_edges)
            hist_counts += c_hist

            if idx == n_samples - 1:
                final_lattice = occ.astype(np.int8)
                final_labels = labels.astype(np.int32)
                largest_cluster_mask = (labels == (max_idx + 1)).astype(np.int8)

            if on_step is not None and ((idx + 1) % max(1, n_samples // 10) == 0 or idx + 1 == n_samples):
                on_step(idx + 1, n_samples, {"p_inf": float(p_inf_samples[idx])})

        # Normalized cluster number density n_s per site per bin width
        bin_widths = np.diff(bin_edges).astype(np.float64)
        bin_centers = np.sqrt(bin_edges[:-1].astype(np.float64) * np.maximum(bin_edges[1:] - 1.0, 1.0))
        cluster_size_density = hist_counts / (float(n_samples * n_sites) * np.maximum(bin_widths, 1.0))

        data = {
            "p": np.float64(p),
            "L": np.int64(lattice_size),
            "n_samples": np.int64(n_samples),
            "exact_pc": np.float64(SITE_PERCOLATION_2D_PC),
            "occ_fractions": occ_fractions,
            "p_inf_samples": p_inf_samples,
            "crossing_h_samples": crossing_h_samples,
            "crossing_v_samples": crossing_v_samples,
            "spanning_any_samples": spanning_any_samples,
            "mean_cluster_samples": mean_cluster_samples,
            "cluster_counts": cluster_counts,
            "isolated_density_samples": isolated_density_samples,
            "cluster_mass_residual": np.float64(max_mass_residual),
            "cluster_size_bin_edges": bin_edges,
            "cluster_size_bin_centers": bin_centers,
            "cluster_size_density": cluster_size_density,
            "final_lattice": final_lattice,
            "final_labels": final_labels,
            "largest_cluster_mask": largest_cluster_mask,
        }
        metadata = {
            "p": p,
            "L": lattice_size,
            "n_samples": n_samples,
            "exact_pc": SITE_PERCOLATION_2D_PC,
            "occ_mean": float(np.mean(occ_fractions)),
            "p_inf_mean": float(np.mean(p_inf_samples)),
            "crossing_h_mean": float(np.mean(crossing_h_samples)),
            "spanning_any_mean": float(np.mean(spanning_any_samples)),
            "mean_cluster_size": float(np.mean(mean_cluster_samples)),
            "isolated_density_mean": float(np.mean(isolated_density_samples)),
            "isolated_density_exact": exact_isolated_site_density(p),
        }
        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data=data,
            metadata=metadata,
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        """Audit cluster mass conservation, occupation unbiasedness, and probability bounds."""
        p = float(result.data["p"])
        lattice_size = int(result.data["L"])
        occ = np.asarray(result.data["occ_fractions"], dtype=np.float64)
        p_inf = np.asarray(result.data["p_inf_samples"], dtype=np.float64)
        cross_h = np.asarray(result.data["crossing_h_samples"], dtype=np.float64)
        chi = np.asarray(result.data["mean_cluster_samples"], dtype=np.float64)
        mass_res = float(result.data["cluster_mass_residual"])

        max_mass_res = float(thresholds.get("max_cluster_mass_residual", 1e-12))
        max_occ_z = float(thresholds.get("max_occupation_z_score", 5.0))
        max_bounds_viol = float(thresholds.get("max_bounds_violation", 1e-12))

        applied_thresholds = {
            "max_cluster_mass_residual": max_mass_res,
            "max_occupation_z_score": max_occ_z,
            "max_bounds_violation": max_bounds_viol,
        }

        nonfinite = float(
            np.sum(~np.isfinite(occ))
            + np.sum(~np.isfinite(p_inf))
            + np.sum(~np.isfinite(cross_h))
            + np.sum(~np.isfinite(chi))
        )
        if occ.size < 2 or nonfinite > 0.0:
            return AuditReport(
                passed=False,
                residuals={
                    "nonfinite_count": nonfinite,
                    "cluster_mass_residual": float("inf"),
                    "occupation_z_score": float("inf"),
                    "bounds_violation": float("inf"),
                },
                thresholds=applied_thresholds,
                warnings=("Insufficient or non-finite 2D percolation samples.",),
            )

        occ_mean = float(np.mean(occ))
        n_total_sites = float(occ.size * lattice_size * lattice_size)
        expected_se = math.sqrt(max(p * (1.0 - p), 0.0) / n_total_sites)
        if expected_se > 0.0:
            occ_z = abs(occ_mean - p) / expected_se
        else:
            occ_z = 0.0 if abs(occ_mean - p) == 0.0 else float("inf")

        bounds_viol = float(
            max(
                0.0,
                float(np.max(-p_inf)),
                float(np.max(p_inf - 1.0)),
                float(np.max(-cross_h)),
                float(np.max(cross_h - 1.0)),
                float(np.max(-chi)),
            )
        )

        warnings: list[str] = []
        if mass_res > max_mass_res:
            warnings.append(
                f"Cluster mass conservation residual {mass_res:.2e} exceeds {max_mass_res:.2e}"
            )
        if occ_z > max_occ_z:
            warnings.append(
                f"Occupation density z-score {occ_z:.2f} exceeds {max_occ_z:.2f}"
            )
        if bounds_viol > max_bounds_viol:
            warnings.append(
                f"Probability/susceptibility bounds violation {bounds_viol:.2e} exceeds {max_bounds_viol:.2e}"
            )

        return AuditReport(
            passed=len(warnings) == 0,
            residuals={
                "nonfinite_count": 0.0,
                "cluster_mass_residual": mass_res,
                "occupation_z_score": float(occ_z),
                "bounds_violation": bounds_viol,
            },
            thresholds=applied_thresholds,
            warnings=tuple(warnings),
        )


class PercolationStrengthObservable:
    """Giant-cluster percolation strength P_inf = <s_max> / L^2 with standard error."""

    name = "statphys.percolation_strength"
    domain = "statphys"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        samples = np.asarray(result.data["p_inf_samples"], dtype=np.float64)
        if samples.size < 2 or not np.all(np.isfinite(samples)):
            raise ValueError("p_inf_samples must contain at least 2 finite samples")
        mean = float(np.mean(samples))
        stderr = float(np.std(samples, ddof=1) / math.sqrt(samples.size))
        return ObservableValue(
            name=self.name,
            value=mean,
            stderr=stderr,
            units="dimensionless",
            latex_macro=r"\PercStrength",
        )


class PercolationSpanningProbObservable:
    """Cardy horizontal crossing probability R_h(p, L) with standard error."""

    name = "statphys.percolation_spanning_prob"
    domain = "statphys"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        samples = np.asarray(result.data["crossing_h_samples"], dtype=np.float64)
        if samples.size < 2 or not np.all(np.isfinite(samples)):
            raise ValueError("crossing_h_samples must contain at least 2 finite samples")
        mean = float(np.mean(samples))
        stderr = float(np.std(samples, ddof=1) / math.sqrt(samples.size))
        return ObservableValue(
            name=self.name,
            value=mean,
            stderr=stderr,
            units="dimensionless",
            latex_macro=r"\PercSpanProb",
        )


class PercolationMeanClusterSizeObservable:
    """Mean finite cluster size (percolation susceptibility) chi excluding the largest cluster."""

    name = "statphys.percolation_mean_cluster_size"
    domain = "statphys"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        samples = np.asarray(result.data["mean_cluster_samples"], dtype=np.float64)
        if samples.size < 2 or not np.all(np.isfinite(samples)):
            raise ValueError("mean_cluster_samples must contain at least 2 finite samples")
        mean = float(np.mean(samples))
        stderr = float(np.std(samples, ddof=1) / math.sqrt(samples.size))
        return ObservableValue(
            name=self.name,
            value=mean,
            stderr=stderr,
            units="sites",
            latex_macro=r"\PercMeanCluster",
        )
