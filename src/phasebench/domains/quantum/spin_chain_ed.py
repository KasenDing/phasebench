"""1D spin-1/2 chain exact diagonalization solver (TFIM and XXZ/Heisenberg) and observables."""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult


def _build_spin_chain_hamiltonian(
    n_sites: int,
    j_xy: float,
    j_z: float,
    h_x: float,
    h_z: float,
    boundary: str,
) -> sparse.csr_matrix:
    """Construct the 2^N x 2^N sparse CSR Hamiltonian for a 1D spin-1/2 chain.

    Hamiltonian in Pauli-matrix convention:
        H = sum_<i,j> [J_xy (sigma_i^x sigma_j^x + sigma_i^y sigma_j^y) + J_z sigma_i^z sigma_j^z]
            - h_x sum_i sigma_i^x - h_z sum_i sigma_i^z
    """
    dim = 1 << n_sites
    states = np.arange(dim, dtype=np.int64)

    # Bonds (i, j)
    bonds: list[tuple[int, int]] = [(i, i + 1) for i in range(n_sites - 1)]
    if boundary == "periodic" and n_sites > 2:
        bonds.append((n_sites - 1, 0))

    # Diagonal entries: J_z * sigma_i^z * sigma_j^z - h_z * sigma_i^z
    diag = np.zeros(dim, dtype=np.float64)
    if j_z != 0.0:
        for i, j in bonds:
            si = 1.0 - 2.0 * ((states >> i) & 1)
            sj = 1.0 - 2.0 * ((states >> j) & 1)
            diag += j_z * si * sj
    if h_z != 0.0:
        for i in range(n_sites):
            si = 1.0 - 2.0 * ((states >> i) & 1)
            diag -= h_z * si

    rows_list: list[np.ndarray] = [states]
    cols_list: list[np.ndarray] = [states]
    vals_list: list[np.ndarray] = [diag]

    # Transverse field: -h_x * sigma_i^x
    if h_x != 0.0:
        for i in range(n_sites):
            flipped = states ^ (1 << i)
            rows_list.append(flipped)
            cols_list.append(states)
            vals_list.append(np.full(dim, -h_x, dtype=np.float64))

    # XY exchange: J_xy * (sigma_i^x sigma_j^x + sigma_i^y sigma_j^y) = 2 J_xy (S_i^+ S_j^- + h.c.)
    if j_xy != 0.0:
        for i, j in bonds:
            bit_i = (states >> i) & 1
            bit_j = (states >> j) & 1
            mask = bit_i != bit_j
            src = states[mask]
            dst = src ^ ((1 << i) | (1 << j))
            rows_list.append(dst)
            cols_list.append(src)
            vals_list.append(np.full(src.size, 2.0 * j_xy, dtype=np.float64))

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = np.concatenate(vals_list)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(dim, dim), dtype=np.float64)


def _half_chain_entanglement_entropy(ground_state: np.ndarray, n_sites: int) -> float:
    """Compute bipartite von Neumann entanglement entropy across the half-chain cut."""
    n_left = n_sites // 2
    n_right = n_sites - n_left
    psi_mat = np.asarray(ground_state, dtype=np.float64).reshape((1 << n_left, 1 << n_right))
    svals = np.linalg.svd(psi_mat, compute_uv=False)
    probs = svals**2
    probs = probs[probs > 1e-15]
    return float(-np.sum(probs * np.log(probs)))


class SpinChainEDSolver:
    """Exact diagonalization solver for 1D spin-1/2 chains (TFIM and XXZ/Heisenberg)."""

    name = "quantum.spin_chain_ed"
    domain = "quantum"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        for key in ("J_xy", "J_z", "h_x", "h_z"):
            val = float(physics_cfg.get(key, 0.0))
            if not math.isfinite(val):
                raise ValueError(f"{key} must be finite")

        boundary = str(physics_cfg.get("boundary", "periodic"))
        if boundary not in ("periodic", "open"):
            raise ValueError("boundary must be 'periodic' or 'open'")

        n_sites = int(grid_cfg.get("N", 8))
        n_eigs = int(grid_cfg.get("n_eigs", 4))
        if n_sites < 2 or n_sites > 14:
            raise ValueError("N must be an integer between 2 and 14 for exact diagonalization")
        dim = 1 << n_sites
        if n_eigs < 2 or n_eigs > dim:
            raise ValueError(f"n_eigs must be between 2 and 2^N ({dim})")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, int, dict[str, Any]], None] | None = None,
    ) -> SimulationResult:
        self.validate_config(physics_cfg, grid_cfg)

        j_xy = float(physics_cfg.get("J_xy", 0.0))
        j_z = float(physics_cfg.get("J_z", -1.0))
        h_x = float(physics_cfg.get("h_x", 1.0))
        h_z = float(physics_cfg.get("h_z", 0.0))
        boundary = str(physics_cfg.get("boundary", "periodic"))

        n_sites = int(grid_cfg.get("N", 8))
        n_eigs = int(grid_cfg.get("n_eigs", 4))
        dim = 1 << n_sites

        ham = _build_spin_chain_hamiltonian(n_sites, j_xy, j_z, h_x, h_z, boundary)
        herm_diff = ham - ham.T
        hermiticity_error = float(np.max(np.abs(herm_diff.data))) if herm_diff.nnz > 0 else 0.0

        if n_sites <= 8 or n_eigs >= dim - 1:
            evals_all, evecs_all = np.linalg.eigh(ham.toarray())
            evals = np.asarray(evals_all[:n_eigs], dtype=np.float64)
            evecs = np.asarray(evecs_all[:, :n_eigs], dtype=np.float64)
        else:
            rng = np.random.default_rng(seed)
            v0 = rng.standard_normal(dim)
            evals_raw, evecs_raw = eigsh(ham, k=n_eigs, which="SA", v0=v0, tol=1e-12)
            order = np.argsort(evals_raw)
            evals = np.asarray(evals_raw[order], dtype=np.float64)
            evecs = np.asarray(evecs_raw[:, order], dtype=np.float64)

        # Compute exact eigenvalue residuals and orthonormality error
        residuals = np.array(
            [float(np.linalg.norm(ham @ evecs[:, k] - evals[k] * evecs[:, k])) for k in range(n_eigs)],
            dtype=np.float64,
        )
        max_eigen_residual = float(np.max(residuals))
        gram = evecs.T @ evecs
        orthonormality_error = float(np.linalg.norm(gram - np.eye(n_eigs), ord="fro"))

        # Ground-state observables
        gs = evecs[:, 0]
        entanglement_entropy = _half_chain_entanglement_entropy(gs, n_sites)
        gs_prob = gs**2
        states = np.arange(dim, dtype=np.int64)

        # Transverse magnetization <sigma^x> and longitudinal <sigma^z> per site
        mz_vals = np.zeros(n_sites, dtype=np.float64)
        mx_vals = np.zeros(n_sites, dtype=np.float64)
        for i in range(n_sites):
            si = 1.0 - 2.0 * ((states >> i) & 1)
            mz_vals[i] = float(np.dot(gs_prob, si))
            mx_vals[i] = float(np.dot(gs, gs[states ^ (1 << i)]))

        if on_step is not None:
            on_step(
                1,
                1,
                {
                    "ground_energy": float(evals[0]),
                    "spectral_gap": float(evals[1] - evals[0]),
                    "entanglement_entropy": entanglement_entropy,
                },
            )

        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data={
                "eigenvalues": evals,
                "ground_state": gs,
                "eigen_residuals": residuals,
                "entanglement_entropy": np.float64(entanglement_entropy),
                "magnetization_x": np.float64(np.mean(mx_vals)),
                "magnetization_z": np.float64(np.mean(mz_vals)),
                "hermiticity_error": np.float64(hermiticity_error),
                "max_eigen_residual": np.float64(max_eigen_residual),
                "orthonormality_error": np.float64(orthonormality_error),
                "J_xy": np.float64(j_xy),
                "J_z": np.float64(j_z),
                "h_x": np.float64(h_x),
                "h_z": np.float64(h_z),
                "N": np.int64(n_sites),
            },
            metadata={
                "N": n_sites,
                "n_eigs": n_eigs,
                "boundary": boundary,
                "hilbert_dim": dim,
                "seed": seed,
            },
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        herm_err = float(result.data["hermiticity_error"])
        eig_res = float(result.data["max_eigen_residual"])
        ortho_err = float(result.data["orthonormality_error"])
        entropy = float(result.data["entanglement_entropy"])
        n_sites = int(result.data["N"])
        max_possible_entropy = (n_sites // 2) * math.log(2.0)

        max_herm = float(thresholds.get("max_hermiticity_error", 1e-12))
        max_res = float(thresholds.get("max_eigen_residual", 1e-9))
        max_ortho = float(thresholds.get("max_orthonormality_error", 1e-10))
        max_ent_viol = float(thresholds.get("max_entropy_bound_violation", 1e-10))

        applied_thresholds = {
            "max_hermiticity_error": max_herm,
            "max_eigen_residual": max_res,
            "max_orthonormality_error": max_ortho,
            "max_entropy_bound_violation": max_ent_viol,
        }

        entropy_violation = max(0.0, -entropy, entropy - max_possible_entropy)

        warnings: list[str] = []
        if not math.isfinite(herm_err) or herm_err > max_herm:
            warnings.append(f"hermiticity_error={herm_err:.3e} exceeds {max_herm:.3e}")
        if not math.isfinite(eig_res) or eig_res > max_res:
            warnings.append(f"max_eigen_residual={eig_res:.3e} exceeds {max_res:.3e}")
        if not math.isfinite(ortho_err) or ortho_err > max_ortho:
            warnings.append(f"orthonormality_error={ortho_err:.3e} exceeds {max_ortho:.3e}")
        if not math.isfinite(entropy_violation) or entropy_violation > max_ent_viol:
            warnings.append(
                f"entropy_bound_violation={entropy_violation:.3e} exceeds {max_ent_viol:.3e}"
            )

        residuals = {
            "hermiticity_error": herm_err,
            "max_eigen_residual": eig_res,
            "orthonormality_error": ortho_err,
            "entropy_bound_violation": entropy_violation,
        }
        return AuditReport(
            passed=len(warnings) == 0,
            residuals=residuals,
            thresholds=applied_thresholds,
            warnings=tuple(warnings),
        )


class GroundStateEnergyObservable:
    """Ground-state energy per site e0 = E0 / N."""

    name = "quantum.ground_state_energy_per_site"
    domain = "quantum"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        evals = np.asarray(result.data["eigenvalues"], dtype=np.float64)
        n_sites = int(result.data["N"])
        e0_per_site = float(evals[0]) / float(n_sites)
        return ObservableValue(
            name=self.name,
            value=e0_per_site,
            units="J",
            stderr=0.0,
            latex_macro=r"\GroundStateEnergy",
        )


class SpectralGapObservable:
    """First excitation spectral gap Delta = E1 - E0."""

    name = "quantum.spectral_gap"
    domain = "quantum"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        evals = np.asarray(result.data["eigenvalues"], dtype=np.float64)
        gap = float(evals[1] - evals[0])
        return ObservableValue(
            name=self.name,
            value=gap,
            units="J",
            stderr=0.0,
            latex_macro=r"\SpectralGap",
        )


class EntanglementEntropyObservable:
    """Half-chain bipartite von Neumann entanglement entropy S_vN of the ground state."""

    name = "quantum.entanglement_entropy"
    domain = "quantum"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        entropy = float(result.data["entanglement_entropy"])
        return ObservableValue(
            name=self.name,
            value=entropy,
            units="nat",
            stderr=0.0,
            latex_macro=r"\EntanglementEntropy",
        )
