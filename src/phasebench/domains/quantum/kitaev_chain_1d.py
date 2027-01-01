"""1D Kitaev p-wave topological superconductor chain & Majorana zero-mode solver.

Implements the canonical spinless 1D Kitaev chain (Kitaev 2001, Physics-Uspekhi 44, 131;
DOI: 10.1070/1063-7869/44/10S/S29):

    H = -mu sum_{j=1}^L (c_j^dag c_j - 1/2)
        - sum_{j=1}^{L-1} (t c_j^dag c_{j+1} + Delta c_j c_{j+1} + h.c.)

in the 2L x 2L Bogoliubov-de Gennes (BdG) Nambu basis
Psi = (c_1, ..., c_L, c_1^dag, ..., c_L^dag)^T:

    H = (1/2) Psi^dag H_BdG Psi,    H_BdG = [[h, Delta_mat], [Delta_mat^dag, -h^T]].

Exact analytical phase diagram (for t > 0, Delta != 0):
  - |mu| < 2 t : Topologically nontrivial superconductor (BDI winding |W| = 1,
                 Kitaev Z2 invariant nu = 1, Pfaffian sign M = -1) hosting a pair
                 of Majorana zero modes localized exponentially at opposite chain
                 ends with finite-size splitting E_0(L) ~ exp(-L / xi).
  - |mu| > 2 t : Topologically trivial gapped phase (W = 0, nu = 0, M = +1) with
                 no midgap edge modes (E_0 >= Delta_bulk > 0).
  - |mu| = 2 t : Gapless topological quantum phase transition.
  - Sweet spot (mu = 0, |Delta| = t): Exact zero modes (E_0 = 0 to machine
                 precision) with 100% weight on boundary sites j = 1 and j = L.

Physical invariant audits:
  1. BdG Hermiticity error ||H_BdG - H_BdG^dag||_inf.
  2. Particle-hole symmetry error ||C H_BdG C^-1 + H_BdG||_inf (C = tau_x K).
  3. Exact +-E BdG spectrum pairing max_n |E_n + E_{2L-1-n}|.
  4. Bulk BdG gap discrepancy |Delta_num - Delta_exact| on the periodic k-mesh.
  5. Discrete BDI winding number quantization error |W_num - round(W_num)|.
"""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np
from scipy import linalg

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult


def exact_kitaev_dispersion(
    k: np.ndarray,
    mu: float,
    t: float = 1.0,
    delta: float = 1.0,
) -> np.ndarray:
    """Exact positive bulk BdG quasiparticle dispersion E_+(k) = sqrt((mu + 2t cos k)^2 + (2 Delta sin k)^2)."""
    if t <= 0.0:
        raise ValueError("Hopping amplitude t must be positive")
    eps = mu + 2.0 * t * np.cos(k)
    pair = 2.0 * delta * np.sin(k)
    return np.sqrt(eps * eps + pair * pair).astype(np.float64)


def exact_kitaev_bulk_gap(mu: float, t: float = 1.0, delta: float = 1.0) -> float:
    """Exact minimum positive bulk BdG excitation energy min_k E_+(k)."""
    if t <= 0.0:
        raise ValueError("Hopping amplitude t must be positive")
    # Candidate minima at Brillouin-zone boundary points cos(k) = +/- 1
    candidates = [(mu + 2.0 * t) ** 2, (mu - 2.0 * t) ** 2]
    denom = t * t - delta * delta
    if denom > 1e-14:
        c_star = -(t * mu) / (2.0 * denom)
        if abs(c_star) < 1.0:
            val = (mu + 2.0 * t * c_star) ** 2 + 4.0 * (delta * delta) * (1.0 - c_star * c_star)
            candidates.append(max(val, 0.0))
    return float(math.sqrt(min(candidates)))


def exact_kitaev_z2_invariant(mu: float, t: float = 1.0, delta: float = 1.0) -> int:
    """Exact Kitaev Z2 topological index nu in {0, 1} (away from |mu| = 2t or Delta = 0)."""
    if t <= 0.0:
        raise ValueError("Hopping amplitude t must be positive")
    if abs(delta) <= 1e-14:
        return 0
    return 1 if abs(mu) < 2.0 * t else 0


def exact_kitaev_winding_number(mu: float, t: float = 1.0, delta: float = 1.0) -> int:
    """Exact BDI chiral winding number W in {-1, 0, +1} for real pairing Delta."""
    nu = exact_kitaev_z2_invariant(mu=mu, t=t, delta=delta)
    if nu == 0:
        return 0
    return 1 if delta > 0.0 else -1


def compute_bdi_winding_number(
    n_k: int,
    mu: float,
    t: float = 1.0,
    delta: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute discrete BDI winding number W and bulk BdG dispersion on a periodic k-mesh.

    Returns:
        (k_grid, e_plus_k, winding_num, bulk_gap_num)
    """
    k_grid = np.linspace(-math.pi, math.pi, n_k, endpoint=False, dtype=np.float64)
    dz = -(mu + 2.0 * t * np.cos(k_grid))
    dy = -2.0 * delta * np.sin(k_grid)
    e_plus = np.sqrt(dz * dz + dy * dy).astype(np.float64)
    bulk_gap_num = float(np.min(e_plus))

    if abs(delta) <= 1e-14 or bulk_gap_num <= 1e-14:
        return k_grid, e_plus, 0.0, bulk_gap_num

    # Complexified Bloch vector z(k) = d_z(k) + i d_y(k)
    z = (dz + 1.0j * dy) / np.maximum(e_plus, 1e-30)
    z_next = np.roll(z, shift=-1)
    dtheta = np.angle(z_next * np.conj(z))
    # Orientation convention: W = +1 for Delta > 0, |mu| < 2t
    winding_num = float(np.sum(dtheta) / (2.0 * math.pi))
    return k_grid, e_plus, winding_num, bulk_gap_num


def build_kitaev_bdg_hamiltonian(
    length: int,
    mu: float,
    t: float = 1.0,
    delta: float = 1.0,
    periodic: bool = False,
) -> np.ndarray:
    """Construct the 2L x 2L real symmetric BdG Hamiltonian for the 1D Kitaev chain."""
    h_block = np.zeros((length, length), dtype=np.float64)
    d_block = np.zeros((length, length), dtype=np.float64)

    np.fill_diagonal(h_block, -mu)
    for j in range(length - 1):
        h_block[j, j + 1] = -t
        h_block[j + 1, j] = -t
        d_block[j, j + 1] = delta
        d_block[j + 1, j] = -delta

    if periodic and length >= 2:
        h_block[length - 1, 0] += -t
        h_block[0, length - 1] += -t
        d_block[length - 1, 0] += delta
        d_block[0, length - 1] += -delta

    h_bdg = np.block([[h_block, d_block], [d_block.T, -h_block.T]])
    return h_bdg


def decompose_majorana_weights(
    eigvec_pos: np.ndarray,
    eigvec_neg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute basis-invariant Majorana A/B sublattice densities for the +-E_0 BdG pair.

    Averaging the projectors of the particle-hole conjugate pair (psi_+, psi_-) guarantees
    invariance under arbitrary orthogonal rotations in the degenerate zero-mode subspace
    (such as at the Kitaev sweet spot mu = 0, Delta = t where E_0 = 0).

    Using gamma_{j,A} = c_j + c_j^dag and gamma_{j,B} = -i(c_j - c_j^dag):
      a_prob(j) = 1/4 (|u_{+,j} + v_{+,j}|^2 + |u_{-,j} + v_{-,j}|^2),
      b_prob(j) = 1/4 (|u_{+,j} - v_{+,j}|^2 + |u_{-,j} - v_{-,j}|^2),
      total_prob(j) = a_prob(j) + b_prob(j).

    Returns:
        (total_site_prob, majorana_a_prob, majorana_b_prob) each of shape (L,)
    """
    length = eigvec_pos.shape[0] // 2
    u_p, v_p = eigvec_pos[:length], eigvec_pos[length:]
    u_n, v_n = eigvec_neg[:length], eigvec_neg[length:]

    a_prob = 0.25 * (np.abs(u_p + v_p) ** 2 + np.abs(u_n + v_n) ** 2)
    b_prob = 0.25 * (np.abs(u_p - v_p) ** 2 + np.abs(u_n - v_n) ** 2)
    total_prob = a_prob + b_prob

    norm = float(np.sum(total_prob))
    if norm > 1e-30:
        a_prob = a_prob / norm
        b_prob = b_prob / norm
        total_prob = total_prob / norm

    return (
        total_prob.astype(np.float64),
        a_prob.astype(np.float64),
        b_prob.astype(np.float64),
    )


class KitaevChain1DSolver:
    """1D Kitaev p-wave topological superconductor chain & Majorana zero-mode solver."""

    name = "quantum.kitaev_chain_1d"
    domain = "quantum"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        t = float(physics_cfg.get("t", 1.0))
        if t <= 0.0:
            raise ValueError("Hopping scale t must be positive")
        _ = float(physics_cfg.get("mu", 0.5))
        _ = float(physics_cfg.get("Delta", 1.0))
        edge_sites = int(physics_cfg.get("edge_sites", 2))
        if edge_sites < 1:
            raise ValueError("edge_sites must be >= 1")

        length = int(grid_cfg.get("L", 40))
        n_k = int(grid_cfg.get("n_k", 256))
        if length < 6:
            raise ValueError("Chain length L must be >= 6")
        if 2 * edge_sites >= length:
            raise ValueError("2 * edge_sites must be strictly smaller than chain length L")
        if n_k < 32:
            raise ValueError("Brillouin zone mesh n_k must be >= 32")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, int, dict[str, Any]], None] | None = None,
    ) -> SimulationResult:
        del seed  # Deterministic exact BdG spectral & winding solver
        self.validate_config(physics_cfg, grid_cfg)

        t = float(physics_cfg.get("t", 1.0))
        mu = float(physics_cfg.get("mu", 0.5))
        delta = float(physics_cfg.get("Delta", 1.0))
        edge_sites = int(physics_cfg.get("edge_sites", 2))

        length = int(grid_cfg.get("L", 40))
        n_k = int(grid_cfg.get("n_k", 256))

        if on_step is not None:
            on_step(1, 3, {"stage": "bulk_winding"})

        # 1. Bulk BdG dispersion and BDI winding number on periodic k-mesh
        k_grid, e_plus_k, winding_num, bulk_gap_num = compute_bdi_winding_number(
            n_k=n_k, mu=mu, t=t, delta=delta
        )
        bulk_gap_exact = exact_kitaev_bulk_gap(mu=mu, t=t, delta=delta)
        winding_exact = exact_kitaev_winding_number(mu=mu, t=t, delta=delta)
        z2_exact = exact_kitaev_z2_invariant(mu=mu, t=t, delta=delta)

        winding_quant_err = abs(winding_num - round(winding_num))
        # Away from the exact gap-closing critical points |mu| = 2t, compare against exact W
        near_critical = abs(abs(mu) - 2.0 * t) < 1e-6 or abs(delta) < 1e-12
        winding_exact_err = 0.0 if near_critical else abs(winding_num - float(winding_exact))
        z2_num = int(abs(round(winding_num)) % 2) if not near_critical else z2_exact
        bulk_gap_err = abs(bulk_gap_num - bulk_gap_exact)

        if on_step is not None:
            on_step(2, 3, {"stage": "obc_bdg_diagonalization"})

        # 2. Open-boundary BdG Hamiltonian & exact diagonalization
        h_obc = build_kitaev_bdg_hamiltonian(
            length=length, mu=mu, t=t, delta=delta, periodic=False
        )
        hermiticity_err = float(np.max(np.abs(h_obc - h_obc.T)))

        # Particle-hole symmetry C = tau_x K: tau_x H_BdG* tau_x = -H_BdG
        eye_l = np.eye(length, dtype=np.float64)
        tau_x = np.block([[np.zeros((length, length)), eye_l], [eye_l, np.zeros((length, length))]])
        phs_err = float(np.max(np.abs(tau_x @ h_obc @ tau_x + h_obc)))

        evals_obc, evecs_obc = linalg.eigh(h_obc)
        evals_obc = np.asarray(evals_obc, dtype=np.float64)
        spectrum_sym_err = float(np.max(np.abs(evals_obc + evals_obc[::-1])))

        # Lowest positive BdG eigenmode (index L) and its particle-hole partner (index L - 1)
        e0_splitting = float(max(evals_obc[length], 0.0))
        e1_second = float(max(evals_obc[length + 1], 0.0)) if length >= 2 else e0_splitting

        psi_pos = evecs_obc[:, length]
        psi_neg = evecs_obc[:, length - 1]
        total_prob, majorana_a_prob, majorana_b_prob = decompose_majorana_weights(psi_pos, psi_neg)

        left_weight = float(np.sum(total_prob[:edge_sites]))
        right_weight = float(np.sum(total_prob[-edge_sites:]))
        edge_weight = left_weight + right_weight

        # Also extract PBC spectrum for direct OBC-vs-PBC comparison
        h_pbc = build_kitaev_bdg_hamiltonian(
            length=length, mu=mu, t=t, delta=delta, periodic=True
        )
        evals_pbc = np.asarray(linalg.eigvalsh(h_pbc), dtype=np.float64)

        if on_step is not None:
            on_step(3, 3, {"stage": "complete"})

        sites = np.arange(1, length + 1, dtype=np.int64)
        arrays: dict[str, np.ndarray] = {
            "k_grid": k_grid,
            "bulk_e_plus": e_plus_k,
            "obc_eigenvalues": evals_obc,
            "pbc_eigenvalues": evals_pbc,
            "sites": sites,
            "lowest_mode_prob": total_prob,
            "majorana_a_prob": majorana_a_prob,
            "majorana_b_prob": majorana_b_prob,
            "mu": np.array(mu, dtype=np.float64),
            "t": np.array(t, dtype=np.float64),
            "Delta": np.array(delta, dtype=np.float64),
            "L": np.array(length, dtype=np.int64),
            "edge_sites": np.array(edge_sites, dtype=np.int64),
            "z2_invariant": np.array(float(z2_num), dtype=np.float64),
            "winding_number": np.array(winding_num, dtype=np.float64),
            "majorana_splitting": np.array(e0_splitting, dtype=np.float64),
            "second_mode_energy": np.array(e1_second, dtype=np.float64),
            "bulk_gap": np.array(bulk_gap_num, dtype=np.float64),
            "bulk_gap_exact": np.array(bulk_gap_exact, dtype=np.float64),
            "edge_weight": np.array(edge_weight, dtype=np.float64),
            "edge_weight_left": np.array(left_weight, dtype=np.float64),
            "edge_weight_right": np.array(right_weight, dtype=np.float64),
        }

        metadata: dict[str, Any] = {
            "solver": self.name,
            "t": t,
            "mu": mu,
            "Delta": delta,
            "L": length,
            "n_k": n_k,
            "edge_sites": edge_sites,
            "z2_invariant": int(z2_num),
            "z2_exact": int(z2_exact),
            "winding_number": float(winding_num),
            "winding_exact": int(winding_exact),
            "majorana_splitting": e0_splitting,
            "second_mode_energy": e1_second,
            "bulk_gap": bulk_gap_num,
            "bulk_gap_exact": bulk_gap_exact,
            "edge_weight": edge_weight,
            "edge_weight_left": left_weight,
            "edge_weight_right": right_weight,
            "hermiticity_err": hermiticity_err,
            "particle_hole_err": phs_err,
            "spectrum_symmetry_err": spectrum_sym_err,
            "bulk_gap_err": bulk_gap_err,
            "winding_quantization_err": winding_quant_err,
            "winding_exact_err": winding_exact_err,
        }
        return SimulationResult(domain=self.domain, solver_name=self.name, data=arrays, metadata=metadata)

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        meta = result.metadata
        herm_err = float(meta["hermiticity_err"])
        phs_err = float(meta["particle_hole_err"])
        sym_err = float(meta["spectrum_symmetry_err"])
        gap_err = float(meta["bulk_gap_err"])
        w_quant_err = float(meta["winding_quantization_err"])
        w_exact_err = float(meta["winding_exact_err"])

        max_herm = float(thresholds.get("max_hermiticity_err", 1e-12))
        max_phs = float(thresholds.get("max_particle_hole_err", 1e-12))
        max_sym = float(thresholds.get("max_spectrum_symmetry_err", 1e-11))
        max_gap = float(thresholds.get("max_bulk_gap_err", 0.02))
        max_w_quant = float(thresholds.get("max_winding_quant_err", 1e-6))
        max_w_exact = float(thresholds.get("max_winding_exact_err", 1e-6))

        warnings: list[str] = []
        if herm_err > max_herm:
            warnings.append(f"BdG Hermiticity error {herm_err:.3e} exceeds {max_herm:.3e}")
        if phs_err > max_phs:
            warnings.append(f"Particle-hole symmetry error {phs_err:.3e} exceeds {max_phs:.3e}")
        if sym_err > max_sym:
            warnings.append(f"BdG +-E spectrum symmetry error {sym_err:.3e} exceeds {max_sym:.3e}")
        if gap_err > max_gap:
            warnings.append(f"Bulk gap discrepancy {gap_err:.3e} exceeds {max_gap:.3e}")
        if w_quant_err > max_w_quant:
            warnings.append(
                f"BDI winding quantization error {w_quant_err:.3e} exceeds {max_w_quant:.3e}"
            )
        if w_exact_err > max_w_exact:
            warnings.append(f"BDI winding discrepancy {w_exact_err:.3e} exceeds {max_w_exact:.3e}")

        return AuditReport(
            passed=len(warnings) == 0,
            residuals={
                "hermiticity_err": herm_err,
                "particle_hole_err": phs_err,
                "spectrum_symmetry_err": sym_err,
                "bulk_gap_err": gap_err,
                "winding_quantization_err": w_quant_err,
                "winding_exact_err": w_exact_err,
            },
            thresholds={
                "max_hermiticity_err": max_herm,
                "max_particle_hole_err": max_phs,
                "max_spectrum_symmetry_err": max_sym,
                "max_bulk_gap_err": max_gap,
                "max_winding_quant_err": max_w_quant,
                "max_winding_exact_err": max_w_exact,
            },
            warnings=warnings,
        )


class KitaevZ2InvariantObservable:
    """Kitaev Z2 topological invariant nu in {0, 1} derived from the BDI winding number."""

    name = "quantum.kitaev_z2_invariant"
    units = "dimensionless"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        del kwargs
        return ObservableValue(
            name=self.name,
            value=float(result.metadata["z2_invariant"]),
            stderr=float(result.metadata["winding_quantization_err"]),
            units=self.units,
            latex_macro=r"\KitaevZTwoInvariant",
        )


class KitaevMajoranaSplittingObservable:
    """Lowest positive OBC BdG quasiparticle energy E_0 (Majorana zero-mode splitting)."""

    name = "quantum.kitaev_majorana_splitting"
    units = "energy (t)"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        del kwargs
        return ObservableValue(
            name=self.name,
            value=float(result.metadata["majorana_splitting"]),
            stderr=float(result.metadata["spectrum_symmetry_err"]),
            units=self.units,
            latex_macro=r"\KitaevMajoranaSplitting",
        )


class KitaevEdgeWeightObservable:
    """Boundary probability weight of the lowest-energy OBC BdG mode at both chain ends."""

    name = "quantum.kitaev_edge_weight"
    units = "dimensionless"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        del kwargs
        w_left = float(result.metadata["edge_weight_left"])
        w_right = float(result.metadata["edge_weight_right"])
        return ObservableValue(
            name=self.name,
            value=float(result.metadata["edge_weight"]),
            stderr=0.5 * abs(w_left - w_right),
            units=self.units,
            latex_macro=r"\KitaevEdgeWeight",
        )
