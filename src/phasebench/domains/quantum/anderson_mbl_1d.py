"""1D Disordered XXZ Spin-Chain Many-Body & Anderson Localization (MBL) solver.

Simulates the open-boundary spin-1/2 XXZ chain with quenched random on-site
longitudinal fields inside the half-filling (S_tot^z = 0) symmetry sector:

    H = sum_{i=0}^{L-2} [ J (S_i^x S_{i+1}^x + S_i^y S_{i+1}^y) + Delta S_i^z S_{i+1}^z ]
        + sum_{i=0}^{L-1} h_i S_i^z,    h_i ~ Uniform[-W, W].

Key physical regimes audited and measured:
  - Small disorder (W << W_c, Delta != 0): Ergodic/thermal phase exhibiting Wigner-Dyson
    GOE level statistics (<r> ~ 0.531), rapid decay of Neel imbalance I(t) -> 0, and
    ballistic entanglement saturation toward the Page value S_Page.
  - Strong disorder (W >> W_c, Delta != 0): Many-body localized (MBL) phase exhibiting
    Poisson level statistics (<r> = 2 ln 2 - 1 ~ 0.386), persistent memory of the initial
    Neel state I_inf > 0, and slow logarithmic entanglement growth S(t) ~ ln t.
  - Non-interacting limit (Delta = 0): Anderson localization (W > 0) and exact clean
    Jordan-Wigner free-fermion spectrum (W = 0).

References:
  - Oganesyan & Huse, Phys. Rev. B 75, 155111 (2007), DOI: 10.1103/PhysRevB.75.155111
  - Pal & Huse, Phys. Rev. B 82, 174411 (2010), DOI: 10.1103/PhysRevB.82.174411
  - Atas, Bogomolny, Giraud & Roux, Phys. Rev. Lett. 110, 084101 (2013)
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Callable

import numpy as np

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult

# Exact analytical adjacent level-spacing ratio benchmarks
POISSON_MEAN_GAP_RATIO: float = 2.0 * math.log(2.0) - 1.0  # ~0.38629436
GOE_WIGNER_MEAN_GAP_RATIO: float = 4.0 - 2.0 * math.sqrt(3.0)  # ~0.53589838
GOE_EXACT_MEAN_GAP_RATIO: float = 0.5307


def exact_poisson_gap_ratio_pdf(r: np.ndarray | float) -> np.ndarray:
    """Return the exact Poisson adjacent gap-ratio density P_Poisson(r) = 2 / (1 + r)^2."""
    r_arr = np.asarray(r, dtype=np.float64)
    return 2.0 / np.square(1.0 + r_arr)


def exact_goe_gap_ratio_pdf(r: np.ndarray | float) -> np.ndarray:
    """Return the Atas et al. (2013) Wigner-surmise GOE gap-ratio density P_GOE(r)."""
    r_arr = np.asarray(r, dtype=np.float64)
    return (27.0 / 4.0) * (r_arr + r_arr * r_arr) / np.power(1.0 + r_arr + r_arr * r_arr, 2.5)


def exact_page_entropy(n_sites: int) -> float:
    """Return the Page entanglement entropy S_Page = (L/2) ln 2 - 1/2 (in nats)."""
    half = n_sites // 2
    return half * math.log(2.0) - 0.5


def exact_clean_xx_ground_energy(n_sites: int, J: float = 1.0) -> float:
    """Return the exact Jordan-Wigner half-filling ground-state energy for W=0, Delta=0.

    For open boundary conditions with H = J sum (S_i^x S_{i+1}^x + S_i^y S_{i+1}^y),
    the single-particle fermion eigenvalues are epsilon_k = J cos(pi * k / (L + 1))
    for k = 1, ..., L. The S_tot^z = 0 ground state fills the lowest L/2 modes.
    """
    if n_sites < 2 or n_sites % 2 != 0:
        raise ValueError("n_sites must be an even integer >= 2")
    k_vals = np.arange(1, n_sites + 1, dtype=np.float64)
    single_particle = abs(float(J)) * np.cos(np.pi * k_vals / (n_sites + 1.0))
    single_particle.sort()
    return float(np.sum(single_particle[: n_sites // 2]))


def _build_half_filling_basis(n_sites: int) -> tuple[np.ndarray, dict[int, int]]:
    """Construct all L-bit integers with popcount == L/2 (S_tot^z = 0 sector)."""
    half = n_sites // 2
    states: list[int] = []
    for up_sites in itertools.combinations(range(n_sites), half):
        mask = 0
        for site in up_sites:
            mask |= 1 << site
        states.append(mask)
    states.sort()
    basis = np.asarray(states, dtype=np.int64)
    index_map = {int(state): idx for idx, state in enumerate(states)}
    return basis, index_map


def _precompute_sector_operators(
    n_sites: int,
    basis: np.ndarray,
    index_map: dict[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Precompute geometry-dependent diagonal and off-diagonal XXZ sector tables.

    Precomputing these arrays once per (L, J, Delta) keeps the disorder-realization
    loop fast and avoids rebuilding bit-flip tables on every realization.
    """
    dim = int(basis.size)
    half = n_sites // 2
    half_mask = (1 << half) - 1

    # Spin-z eigenvalues s_i in {-0.5, +0.5} for every basis state (shape: dim x L)
    site_shifts = np.arange(n_sites, dtype=np.int64)
    bits = ((basis[:, None] >> site_shifts[None, :]) & 1).astype(np.float64)
    sz_table = bits - 0.5  # +0.5 for spin up (1), -0.5 for spin down (0)

    # Diagonal Ising interaction sum_{i=0}^{L-2} S_i^z S_{i+1}^z
    zz_diag = np.sum(sz_table[:, :-1] * sz_table[:, 1:], axis=1)

    # Staggered Neel magnetization operator I = (1/L) sum_i (-1)^i sigma_i^z
    # Since sigma_i^z = 2 S_i^z, site 0 up (+1), site 1 down (-1), ... gives I = +1.
    stagger = np.where((site_shifts % 2) == 0, 1.0, -1.0)
    neel_diag = (2.0 / float(n_sites)) * (sz_table @ stagger)

    # Neel state bitmask: even sites spin up (bit=1), odd sites spin down (bit=0)
    neel_mask = 0
    for site in range(0, n_sites, 2):
        neel_mask |= 1 << site
    neel_idx = index_map[neel_mask]

    # Off-diagonal flip-flop pairs (row, col) for 0.5 * J * (S_i^+ S_{i+1}^- + h.c.)
    rows: list[int] = []
    cols: list[int] = []
    for idx, state in enumerate(basis.tolist()):
        for site in range(n_sites - 1):
            pair_mask = (1 << site) | (1 << (site + 1))
            pair_bits = state & pair_mask
            # Only anti-parallel neighbors (01 or 10) can flip-flop
            if pair_bits != 0 and pair_bits != pair_mask:
                flipped = state ^ pair_mask
                rows.append(idx)
                cols.append(index_map[flipped])

    left_indices = (basis & half_mask).astype(np.int64)
    right_indices = (basis >> half).astype(np.int64)

    return (
        sz_table,
        zz_diag,
        neel_diag,
        np.asarray(rows, dtype=np.int64),
        np.asarray(cols, dtype=np.int64),
        np.column_stack((left_indices, right_indices)),
        neel_idx,
    )


def _compute_gap_ratios(eigenvalues: np.ndarray, mid_fraction: float) -> np.ndarray:
    """Compute adjacent level-spacing ratios r_n = min(d_n, d_{n+1}) / max(d_n, d_{n+1})."""
    sorted_evals = np.sort(np.asarray(eigenvalues, dtype=np.float64))
    n_levels = sorted_evals.size
    if n_levels < 4:
        return np.empty(0, dtype=np.float64)

    # Restrict to the central energy window to avoid band-edge density anomalies
    trim = int(math.floor(0.5 * (1.0 - mid_fraction) * n_levels))
    lo = max(0, min(trim, n_levels - 4))
    hi = min(n_levels, max(lo + 4, n_levels - trim))
    window = sorted_evals[lo:hi]

    gaps = np.diff(window)
    left_gaps = gaps[:-1]
    right_gaps = gaps[1:]
    denom = np.maximum(left_gaps, right_gaps)
    numer = np.minimum(left_gaps, right_gaps)

    valid = denom > 1.0e-14
    if not np.any(valid):
        return np.empty(0, dtype=np.float64)
    return numer[valid] / denom[valid]


def _half_chain_entanglement_entropy(
    state_vec: np.ndarray,
    bipartition_idx: np.ndarray,
    half_dim: int,
) -> float:
    """Compute half-chain von Neumann entanglement entropy S_vN (in nats) via SVD."""
    psi_matrix = np.zeros((half_dim, half_dim), dtype=np.complex128)
    psi_matrix[bipartition_idx[:, 0], bipartition_idx[:, 1]] = state_vec
    singular_vals = np.linalg.svd(psi_matrix, compute_uv=False)
    probs = singular_vals * singular_vals
    probs = probs[probs > 1.0e-15]
    return float(-np.sum(probs * np.log(probs)))


class AndersonMBL1DSolver:
    """Exact diagonalization solver for 1D disordered XXZ spin-chain MBL & Anderson physics."""

    name = "quantum.anderson_mbl_1d"
    domain = "quantum"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        """Validate physical couplings, disorder strength, and ED grid parameters."""
        n_sites = int(grid_cfg.get("L", 8))
        if n_sites < 4 or n_sites > 12 or n_sites % 2 != 0:
            raise ValueError("grid.L must be an even integer in [4, 12]")

        n_realizations = int(grid_cfg.get("n_realizations", 20))
        if n_realizations < 1:
            raise ValueError("grid.n_realizations must be >= 1")

        n_times = int(grid_cfg.get("n_times", 32))
        if n_times < 4:
            raise ValueError("grid.n_times must be >= 4")

        t_min = float(grid_cfg.get("t_min", 0.1))
        t_max = float(grid_cfg.get("t_max", 100.0))
        if t_min <= 0.0 or t_max <= t_min:
            raise ValueError("grid.t_min and grid.t_max must satisfy 0 < t_min < t_max")

        mid_fraction = float(grid_cfg.get("mid_fraction", 0.5))
        if not (0.1 <= mid_fraction <= 1.0):
            raise ValueError("grid.mid_fraction must lie in [0.1, 1.0]")

        disorder_w = float(physics_cfg.get("W", 1.0))
        if disorder_w < 0.0:
            raise ValueError("physics.W (disorder strength) must be >= 0")

        coupling_j = float(physics_cfg.get("J", 1.0))
        if coupling_j == 0.0:
            raise ValueError("physics.J (XY exchange coupling) must be non-zero")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, dict[str, float]], None] | None = None,
    ) -> SimulationResult:
        """Run disorder-averaged exact diagonalization and Neel-state quench evolution."""
        self.validate_config(physics_cfg, grid_cfg)

        coupling_j = float(physics_cfg.get("J", 1.0))
        delta = float(physics_cfg.get("Delta", 1.0))
        disorder_w = float(physics_cfg.get("W", 1.0))

        n_sites = int(grid_cfg.get("L", 8))
        n_realizations = int(grid_cfg.get("n_realizations", 20))
        n_times = int(grid_cfg.get("n_times", 32))
        t_min = float(grid_cfg.get("t_min", 0.1))
        t_max = float(grid_cfg.get("t_max", 100.0))
        mid_fraction = float(grid_cfg.get("mid_fraction", 0.5))

        rng = np.random.default_rng(int(seed))
        basis, index_map = _build_half_filling_basis(n_sites)
        dim = int(basis.size)
        half_dim = 1 << (n_sites // 2)

        (
            sz_table,
            zz_diag,
            neel_diag,
            flip_rows,
            flip_cols,
            bipartition_idx,
            neel_idx,
        ) = _precompute_sector_operators(n_sites, basis, index_map)

        # Build the disorder-independent XXZ base Hamiltonian once
        h_base = np.zeros((dim, dim), dtype=np.float64)
        h_base[np.arange(dim), np.arange(dim)] = delta * zz_diag
        if flip_rows.size > 0:
            h_base[flip_rows, flip_cols] += 0.5 * coupling_j

        # Include t=0 explicitly for initial-state audit, followed by log-spaced times
        times = np.geomspace(t_min, t_max, n_times, dtype=np.float64)

        all_gap_ratios: list[np.ndarray] = []
        per_real_mean_r = np.zeros(n_realizations, dtype=np.float64)
        imbalance_samples = np.zeros((n_realizations, n_times), dtype=np.float64)
        entropy_samples = np.zeros((n_realizations, n_times), dtype=np.float64)
        ground_energies = np.zeros(n_realizations, dtype=np.float64)

        max_hermiticity_err = 0.0
        max_ortho_err = 0.0
        max_norm_err = 0.0
        max_init_imbalance_err = 0.0

        identity_dim = np.eye(dim, dtype=np.float64)

        for real_idx in range(n_realizations):
            if disorder_w > 0.0:
                fields = rng.uniform(-disorder_w, disorder_w, size=n_sites)
            else:
                fields = np.zeros(n_sites, dtype=np.float64)

            h_mat = h_base.copy()
            h_mat[np.arange(dim), np.arange(dim)] += sz_table @ fields

            herm_err = float(np.max(np.abs(h_mat - h_mat.T)))
            if herm_err > max_hermiticity_err:
                max_hermiticity_err = herm_err

            evals, evecs = np.linalg.eigh(h_mat)
            ground_energies[real_idx] = float(evals[0])

            ortho_err = float(np.max(np.abs(evecs.T @ evecs - identity_dim)))
            if ortho_err > max_ortho_err:
                max_ortho_err = ortho_err

            # Level-spacing ratios in the middle of the spectrum
            ratios = _compute_gap_ratios(evals, mid_fraction=mid_fraction)
            if ratios.size > 0:
                all_gap_ratios.append(ratios)
                per_real_mean_r[real_idx] = float(np.mean(ratios))

            # Exact spectral quench from the Neel state |psi(0)> = e_{neel_idx}
            # Overlaps c_n = <n | psi(0)> are simply row `neel_idx` of `evecs`.
            overlaps = evecs[neel_idx, :]  # shape: (dim,)

            # Audit t = 0 initial state reconstruction
            psi0 = evecs @ overlaps
            init_imb = float(np.sum(np.square(psi0) * neel_diag))
            init_imb_err = abs(init_imb - 1.0)
            if init_imb_err > max_init_imbalance_err:
                max_init_imbalance_err = init_imb_err

            # Vectorized time evolution: phases shape (dim, n_times)
            phases = np.exp(-1j * np.outer(evals, times))
            psi_t = evecs @ (overlaps[:, None] * phases)  # shape: (dim, n_times)

            probs_t = np.real(psi_t * np.conj(psi_t))  # shape: (dim, n_times)
            norms_t = np.sum(probs_t, axis=0)
            norm_err = float(np.max(np.abs(norms_t - 1.0)))
            if norm_err > max_norm_err:
                max_norm_err = norm_err

            imbalance_samples[real_idx, :] = neel_diag @ probs_t

            for t_idx in range(n_times):
                entropy_samples[real_idx, t_idx] = _half_chain_entanglement_entropy(
                    psi_t[:, t_idx],
                    bipartition_idx,
                    half_dim,
                )

            if on_step is not None:
                on_step(
                    real_idx + 1,
                    {
                        "mean_r": float(per_real_mean_r[real_idx]),
                        "late_imbalance": float(np.mean(imbalance_samples[real_idx, -max(1, n_times // 3) :])),
                    },
                )

        concatenated_ratios = (
            np.concatenate(all_gap_ratios) if all_gap_ratios else np.empty(0, dtype=np.float64)
        )

        # Disorder averages and standard errors across realizations
        imbalance_mean = np.mean(imbalance_samples, axis=0)
        entropy_mean = np.mean(entropy_samples, axis=0)
        if n_realizations > 1:
            denom_se = math.sqrt(float(n_realizations))
            imbalance_stderr = np.std(imbalance_samples, axis=0, ddof=1) / denom_se
            entropy_stderr = np.std(entropy_samples, axis=0, ddof=1) / denom_se
            mean_r_val = float(np.mean(per_real_mean_r))
            mean_r_stderr = float(np.std(per_real_mean_r, ddof=1) / denom_se)
        else:
            imbalance_stderr = np.zeros(n_times, dtype=np.float64)
            entropy_stderr = np.zeros(n_times, dtype=np.float64)
            mean_r_val = float(per_real_mean_r[0])
            mean_r_stderr = 0.0

        # Long-time averages over the final third of the log-time window
        late_start = max(0, n_times - max(1, n_times // 3))
        per_real_late_imb = np.mean(imbalance_samples[:, late_start:], axis=1)
        per_real_late_ent = np.mean(entropy_samples[:, late_start:], axis=1)
        late_imbalance_mean = float(np.mean(per_real_late_imb))
        late_entropy_mean = float(np.mean(per_real_late_ent))
        if n_realizations > 1:
            denom_se = math.sqrt(float(n_realizations))
            late_imbalance_stderr = float(np.std(per_real_late_imb, ddof=1) / denom_se)
            late_entropy_stderr = float(np.std(per_real_late_ent, ddof=1) / denom_se)
        else:
            late_imbalance_stderr = 0.0
            late_entropy_stderr = 0.0

        # Precompute gap-ratio histogram for compact plotting
        hist_edges = np.linspace(0.0, 1.0, 21, dtype=np.float64)
        if concatenated_ratios.size > 0:
            hist_density, _ = np.histogram(concatenated_ratios, bins=hist_edges, density=True)
        else:
            hist_density = np.zeros(hist_edges.size - 1, dtype=np.float64)
        hist_centers = 0.5 * (hist_edges[:-1] + hist_edges[1:])

        page_val = exact_page_entropy(n_sites)

        data: dict[str, Any] = {
            "L": np.asarray(n_sites, dtype=np.int64),
            "sector_dim": np.asarray(dim, dtype=np.int64),
            "J": np.asarray(coupling_j, dtype=np.float64),
            "Delta": np.asarray(delta, dtype=np.float64),
            "W": np.asarray(disorder_w, dtype=np.float64),
            "n_realizations": np.asarray(n_realizations, dtype=np.int64),
            "times": times,
            "imbalance_mean": imbalance_mean,
            "imbalance_stderr": imbalance_stderr,
            "entropy_mean": entropy_mean,
            "entropy_stderr": entropy_stderr,
            "gap_ratios": concatenated_ratios,
            "per_real_mean_r": per_real_mean_r,
            "gap_ratio_hist_edges": hist_edges,
            "gap_ratio_hist_centers": hist_centers,
            "gap_ratio_hist_density": hist_density,
            "mean_gap_ratio": np.asarray(mean_r_val, dtype=np.float64),
            "mean_gap_ratio_stderr": np.asarray(mean_r_stderr, dtype=np.float64),
            "late_imbalance": np.asarray(late_imbalance_mean, dtype=np.float64),
            "late_imbalance_stderr": np.asarray(late_imbalance_stderr, dtype=np.float64),
            "late_entropy": np.asarray(late_entropy_mean, dtype=np.float64),
            "late_entropy_stderr": np.asarray(late_entropy_stderr, dtype=np.float64),
            "page_entropy": np.asarray(page_val, dtype=np.float64),
            "ground_energies": ground_energies,
            "max_hermiticity_error": np.asarray(max_hermiticity_err, dtype=np.float64),
            "max_orthonormality_error": np.asarray(max_ortho_err, dtype=np.float64),
            "max_unitarity_norm_error": np.asarray(max_norm_err, dtype=np.float64),
            "initial_neel_imbalance_error": np.asarray(max_init_imbalance_err, dtype=np.float64),
        }

        metadata = {
            "L": n_sites,
            "sector_dim": dim,
            "J": coupling_j,
            "Delta": delta,
            "W": disorder_w,
            "n_realizations": n_realizations,
            "seed": int(seed),
            "mean_gap_ratio": mean_r_val,
            "late_imbalance": late_imbalance_mean,
            "late_entropy": late_entropy_mean,
            "page_entropy": page_val,
        }
        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data=data,
            metadata=metadata,
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        """Audit Hermiticity, eigenbasis orthonormality, unitary norm, and Neel initial state."""
        residuals = {
            "hermiticity_error": float(result.data["max_hermiticity_error"]),
            "orthonormality_error": float(result.data["max_orthonormality_error"]),
            "unitarity_norm_error": float(result.data["max_unitarity_norm_error"]),
            "initial_neel_imbalance_error": float(result.data["initial_neel_imbalance_error"]),
        }
        defaults = {
            "hermiticity_error": 1.0e-12,
            "orthonormality_error": 1.0e-10,
            "unitarity_norm_error": 1.0e-10,
            "initial_neel_imbalance_error": 1.0e-12,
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


class MBLSpacingRatioObservable:
    """Disorder-averaged mid-spectrum adjacent level-spacing ratio <r>."""

    name = "quantum.mbl_level_spacing_ratio"
    domain = "quantum"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        val = float(result.data["mean_gap_ratio"])
        stderr = float(result.data["mean_gap_ratio_stderr"])
        return ObservableValue(
            name=self.name,
            value=val,
            units="dimensionless",
            stderr=stderr,
            latex_macro=r"\MBLLevelSpacingRatio",
        )


class MBLNeelImbalanceObservable:
    """Long-time staggered Neel spin imbalance I_inf after unitary quench."""

    name = "quantum.mbl_neel_imbalance"
    domain = "quantum"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        val = float(result.data["late_imbalance"])
        stderr = float(result.data["late_imbalance_stderr"])
        return ObservableValue(
            name=self.name,
            value=val,
            units="dimensionless",
            stderr=stderr,
            latex_macro=r"\MBLNeelImbalance",
        )


class MBLEntanglementEntropyObservable:
    """Long-time half-chain von Neumann entanglement entropy S_vN (in nats)."""

    name = "quantum.mbl_entanglement_entropy"
    domain = "quantum"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        val = float(result.data["late_entropy"])
        stderr = float(result.data["late_entropy_stderr"])
        return ObservableValue(
            name=self.name,
            value=val,
            units="nats",
            stderr=stderr,
            latex_macro=r"\MBLEntanglementEntropy",
        )
