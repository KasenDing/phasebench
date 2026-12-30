"""2D Qi-Wu-Zhang (QWZ) Chern insulator topological band & chiral edge solver.

Implements the canonical two-band square-lattice Chern insulator:
    H(k_x, k_y) = d(k) . sigma
                = t sin(k_x) sigma_x + t sin(k_y) sigma_y
                  + t (m + cos(k_x) + cos(k_y)) sigma_z,

where t > 0 is the hopping amplitude and m is the Dirac mass parameter.

Exact analytical phase diagram of the lower (occupied) band:
  - m < -2      : C =  0 (topologically trivial insulator)
  - -2 < m < 0  : C = +1 (Chern insulator; chiral edge crossing at k_x = 0)
  -  0 < m < 2  : C = -1 (Chern insulator; chiral edge crossing at k_x = pi)
  - m >  2      : C =  0 (topologically trivial insulator)
  - m in {-2, 0, +2}: gapless Dirac semimetal topological phase transitions.

Numerical pipeline & physical audits:
  1. Gauge-invariant Fukui-Hatsugai-Suzuki (FHS) discrete Berry curvature and
     quantized Chern number C_FHS on an n_k x n_k Brillouin zone mesh.
  2. Exact continuum Berry curvature Omega_exact(k) = (1 / 2|d|^3) d . (d_kx x d_ky)
     cross-checked against Omega_FHS(k).
  3. Exact bulk energy gap Delta_exact = 2 t min(|m+2|, |m|, |m-2|) audited against
     the discrete BZ spectrum.
  4. Cylinder / ribbon geometry (PBC along x, OBC along y with L_y layers) yielding
     bulk bands, midgap chiral edge dispersion E(k_x), and opposite-edge exponential
     localization profiles |psi_edge(y)|^2 (bulk-boundary correspondence).
"""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np
from scipy import linalg

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult

_SIGMA_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_SIGMA_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_SIGMA_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)


def exact_qwz_chern_number(m: float) -> int:
    """Exact quantized Chern number C of the lower QWZ band (away from m in {-2, 0, 2})."""
    if -2.0 < m < 0.0:
        return 1
    if 0.0 < m < 2.0:
        return -1
    return 0


def exact_qwz_bulk_gap(m: float, t: float = 1.0) -> float:
    """Exact minimum direct bulk gap Delta = 2 t min(|m+2|, |m|, |m-2|)."""
    if t <= 0.0:
        raise ValueError("Hopping scale t must be positive")
    return float(2.0 * t * min(abs(m + 2.0), abs(m), abs(m - 2.0)))


def exact_qwz_d_vector(
    kx: np.ndarray,
    ky: np.ndarray,
    m: float,
    t: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate Bloch vector (d_x, d_y, d_z) on broadcastable (kx, ky) arrays."""
    dx = t * np.sin(kx)
    dy = t * np.sin(ky)
    dz = t * (m + np.cos(kx) + np.cos(ky))
    return dx, dy, dz


def exact_qwz_berry_curvature(
    kx: np.ndarray,
    ky: np.ndarray,
    m: float,
    t: float = 1.0,
) -> np.ndarray:
    """Exact continuum Berry curvature Omega_xy^-(k) = d . (d_kx x d_ky) / (2 |d|^3)."""
    dx, dy, dz = exact_qwz_d_vector(kx, ky, m=m, t=t)
    d_norm = np.sqrt(dx * dx + dy * dy + dz * dz)

    # Analytical derivatives of d(k)
    ddx_dkx = t * np.cos(kx)
    ddz_dkx = -t * np.sin(kx)
    ddy_dky = t * np.cos(ky)
    ddz_dky = -t * np.sin(ky)

    # Cross product (ddx_dkx, 0, ddz_dkx) x (0, ddy_dky, ddz_dky)
    cx = -ddz_dkx * ddy_dky
    cy = -ddx_dkx * ddz_dky
    cz = ddx_dkx * ddy_dky

    triple = dx * cx + dy * cy + dz * cz
    denom = np.maximum(2.0 * (d_norm**3), 1e-30)
    return (triple / denom).astype(np.float64)


def compute_fhs_berry_curvature(
    n_k: int,
    m: float,
    t: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute Fukui-Hatsugai-Suzuki discrete Berry curvature and Chern number.

    Uses periodic BZ grid k_x, k_y in [-pi, pi) with n_k points per axis.
    Returns:
        (kx_1d, ky_1d, omega_fhs, lower_band, upper_band, chern_fhs)
    """
    kx_1d = np.linspace(-math.pi, math.pi, n_k, endpoint=False, dtype=np.float64)
    ky_1d = np.linspace(-math.pi, math.pi, n_k, endpoint=False, dtype=np.float64)
    dk = 2.0 * math.pi / float(n_k)

    kx, ky = np.meshgrid(kx_1d, ky_1d, indexing="ij")
    dx, dy, dz = exact_qwz_d_vector(kx, ky, m=m, t=t)
    d_norm = np.sqrt(dx * dx + dy * dy + dz * dz)

    # Build 2x2 Hermitian Bloch Hamiltonians vectorized: shape (n_k, n_k, 2, 2)
    h_k = np.empty((n_k, n_k, 2, 2), dtype=np.complex128)
    h_k[..., 0, 0] = dz
    h_k[..., 1, 1] = -dz
    h_k[..., 0, 1] = dx - 1.0j * dy
    h_k[..., 1, 0] = dx + 1.0j * dy

    evals, evecs = np.linalg.eigh(h_k)
    lower_band = evals[..., 0].astype(np.float64)
    upper_band = evals[..., 1].astype(np.float64)
    # Lower-band normalized Bloch spinors: shape (n_k, n_k, 2)
    u_minus = evecs[..., :, 0]

    # Gauge-invariant U(1) link variables along +x and +y
    u_x_shift = np.roll(u_minus, shift=-1, axis=0)
    u_y_shift = np.roll(u_minus, shift=-1, axis=1)

    overlap_x = np.sum(np.conj(u_minus) * u_x_shift, axis=-1)
    overlap_y = np.sum(np.conj(u_minus) * u_y_shift, axis=-1)

    link_x = overlap_x / np.maximum(np.abs(overlap_x), 1e-30)
    link_y = overlap_y / np.maximum(np.abs(overlap_y), 1e-30)

    # Plaquette Wilson loop P(k) = U_x(k) U_y(k+x) U_x*(k+y) U_y*(k) ~ exp(-i Omega dk^2)
    plaquette = (
        link_x
        * np.roll(link_y, shift=-1, axis=0)
        * np.conj(np.roll(link_x, shift=-1, axis=1))
        * np.conj(link_y)
    )
    flux = -np.angle(plaquette)
    omega_fhs = (flux / (dk * dk)).astype(np.float64)
    chern_fhs = float(np.sum(flux) / (2.0 * math.pi))

    # Avoid unused d_norm warning while keeping exact dispersion available
    del d_norm
    return kx_1d, ky_1d, omega_fhs, lower_band, upper_band, chern_fhs


def build_qwz_ribbon_hamiltonian(
    kx: float,
    ly: int,
    m: float,
    t: float = 1.0,
) -> np.ndarray:
    """Construct the 2*L_y x 2*L_y Hermitian QWZ ribbon Hamiltonian (PBC x, OBC y)."""
    h_onsite = t * math.sin(kx) * _SIGMA_X + t * (m + math.cos(kx)) * _SIGMA_Z
    t_y = 0.5 * t * (_SIGMA_Z - 1.0j * _SIGMA_Y)
    t_y_dag = t_y.conj().T

    h_rib = np.zeros((2 * ly, 2 * ly), dtype=np.complex128)
    for y in range(ly):
        sl = slice(2 * y, 2 * y + 2)
        h_rib[sl, sl] = h_onsite
        if y + 1 < ly:
            sl_next = slice(2 * (y + 1), 2 * (y + 1) + 2)
            h_rib[sl, sl_next] = t_y
            h_rib[sl_next, sl] = t_y_dag
    return h_rib


def _edge_crossing_kx(m: float) -> float:
    """Return the high-symmetry k_x where chiral edge bands cross E = 0."""
    return 0.0 if m < 0.0 else math.pi


class ChernInsulator2DSolver:
    """2D Qi-Wu-Zhang Chern insulator bulk topology & ribbon chiral-edge solver."""

    name = "quantum.chern_insulator_2d"
    domain = "quantum"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        t = float(physics_cfg.get("t", 1.0))
        if t <= 0.0:
            raise ValueError("Hopping scale t must be positive")
        _ = float(physics_cfg.get("m", -1.0))

        n_k = int(grid_cfg.get("n_k", 32))
        ly = int(grid_cfg.get("L_y", 20))
        n_kx_ribbon = int(grid_cfg.get("n_kx_ribbon", 65))
        if n_k < 8:
            raise ValueError("Brillouin zone mesh n_k must be >= 8")
        if ly < 6:
            raise ValueError("Ribbon width L_y must be >= 6")
        if n_kx_ribbon < 17:
            raise ValueError("n_kx_ribbon must be >= 17")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, int, dict[str, Any]], None] | None = None,
    ) -> SimulationResult:
        del seed  # Deterministic exact spectral & FHS solver
        self.validate_config(physics_cfg, grid_cfg)

        t = float(physics_cfg.get("t", 1.0))
        m = float(physics_cfg.get("m", -1.0))
        edge_layers = int(physics_cfg.get("edge_layers", 2))

        n_k = int(grid_cfg.get("n_k", 32))
        ly = int(grid_cfg.get("L_y", 20))
        n_kx_ribbon = int(grid_cfg.get("n_kx_ribbon", 65))
        edge_layers = max(1, min(edge_layers, ly // 4))

        # Stage 1: Bulk BZ spectrum and FHS Berry curvature
        kx_1d, ky_1d, omega_fhs, lower_band, upper_band, chern_fhs = compute_fhs_berry_curvature(
            n_k=n_k, m=m, t=t
        )
        # Evaluate continuum Berry curvature at plaquette centers (k + dk/2) for O(dk^2) agreement
        dk = 2.0 * math.pi / float(n_k)
        kx_c, ky_c = np.meshgrid(kx_1d + 0.5 * dk, ky_1d + 0.5 * dk, indexing="ij")
        omega_exact = exact_qwz_berry_curvature(kx_c, ky_c, m=m, t=t)

        bulk_gap_num = float(np.min(upper_band - lower_band))
        bulk_gap_exact = exact_qwz_bulk_gap(m=m, t=t)
        bulk_gap_err = float(abs(bulk_gap_num - bulk_gap_exact))

        chern_int = int(round(chern_fhs))
        chern_quant_err = float(abs(chern_fhs - chern_int))
        dist_to_critical = min(abs(m + 2.0), abs(m), abs(m - 2.0))
        chern_exact = exact_qwz_chern_number(m)
        chern_exact_err = (
            float(abs(chern_int - chern_exact)) if dist_to_critical > 1e-3 else 0.0
        )

        omega_exact_norm = float(np.linalg.norm(omega_exact))
        if omega_exact_norm > 1e-12 and dist_to_critical > 1e-2:
            berry_rel_err = float(np.linalg.norm(omega_fhs - omega_exact) / omega_exact_norm)
        else:
            berry_rel_err = 0.0

        if on_step is not None:
            on_step(1, 2, {"stage": "bz_fhs_chern", "chern": chern_int})

        # Stage 2: Ribbon band structure (PBC x, OBC y) & chiral edge localization
        ribbon_kx = np.linspace(-math.pi, math.pi, n_kx_ribbon, dtype=np.float64)
        ribbon_evals = np.empty((n_kx_ribbon, 2 * ly), dtype=np.float64)
        ribbon_edge_weights = np.empty((n_kx_ribbon, 2 * ly), dtype=np.float64)
        herm_err_max = 0.0

        for idx, kx_val in enumerate(ribbon_kx):
            h_rib = build_qwz_ribbon_hamiltonian(kx=float(kx_val), ly=ly, m=m, t=t)
            h_norm = max(float(linalg.norm(h_rib, ord="fro")), 1.0)
            herm_err = float(linalg.norm(h_rib - h_rib.conj().T, ord="fro") / h_norm)
            if herm_err > herm_err_max:
                herm_err_max = herm_err

            evals_r, evecs_r = linalg.eigh(h_rib)
            ribbon_evals[idx] = evals_r
            # Site-resolved probability density per state: shape (ly, 2*ly)
            prob_y = np.abs(evecs_r[0::2, :]) ** 2 + np.abs(evecs_r[1::2, :]) ** 2
            edge_w = np.sum(prob_y[:edge_layers, :], axis=0) + np.sum(
                prob_y[ly - edge_layers :, :], axis=0
            )
            ribbon_edge_weights[idx] = edge_w

        # Inspect the two midgap states at the high-symmetry crossing momentum k_x^*
        kx_star = _edge_crossing_kx(m)
        h_star = build_qwz_ribbon_hamiltonian(kx=kx_star, ly=ly, m=m, t=t)
        evals_star, evecs_star = linalg.eigh(h_star)
        mid_a, mid_b = ly - 1, ly
        # Separate degenerate zero modes into y=0 and y=L_y-1 edge branches by diagonalizing y_op
        subspace = evecs_star[:, [mid_a, mid_b]]
        y_coords = np.repeat(np.arange(ly, dtype=np.float64), 2)
        y_proj = subspace.conj().T @ (y_coords[:, None] * subspace)
        _, rot = linalg.eigh(y_proj)
        edge_modes = subspace @ rot  # column 0: localized near y=0; column 1: near y=L_y-1

        midgap_density_bottom = (
            np.abs(edge_modes[0::2, 0]) ** 2 + np.abs(edge_modes[1::2, 0]) ** 2
        ).astype(np.float64)
        midgap_density_top = (
            np.abs(edge_modes[0::2, 1]) ** 2 + np.abs(edge_modes[1::2, 1]) ** 2
        ).astype(np.float64)

        edge_loc_bottom = float(np.sum(midgap_density_bottom[:edge_layers]))
        edge_loc_top = float(np.sum(midgap_density_top[ly - edge_layers :]))
        edge_localization_weight = 0.5 * (edge_loc_bottom + edge_loc_top)
        midgap_splitting = float(abs(evals_star[mid_b] - evals_star[mid_a]))

        if on_step is not None:
            on_step(2, 2, {"stage": "ribbon_edge_states"})

        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data={
                "kx_grid": kx_1d,
                "ky_grid": ky_1d,
                "berry_curvature_fhs": omega_fhs,
                "berry_curvature_exact": omega_exact,
                "bulk_lower_band": lower_band,
                "bulk_upper_band": upper_band,
                "ribbon_kx": ribbon_kx,
                "ribbon_evals": ribbon_evals,
                "ribbon_edge_weights": ribbon_edge_weights,
                "ribbon_y_indices": np.arange(ly, dtype=np.float64),
                "midgap_edge_density_bottom": midgap_density_bottom,
                "midgap_edge_density_top": midgap_density_top,
            },
            metadata={
                "t": t,
                "m": m,
                "n_k": n_k,
                "L_y": ly,
                "n_kx_ribbon": n_kx_ribbon,
                "edge_layers": edge_layers,
                "chern_fhs_raw": chern_fhs,
                "chern_number": chern_int,
                "chern_exact": chern_exact,
                "chern_quantization_err": chern_quant_err,
                "chern_exact_err": chern_exact_err,
                "bulk_gap": bulk_gap_num,
                "bulk_gap_exact": bulk_gap_exact,
                "bulk_gap_err": bulk_gap_err,
                "berry_curvature_rel_err": berry_rel_err,
                "ribbon_hermiticity_err": herm_err_max,
                "edge_crossing_kx": kx_star,
                "edge_localization_weight": edge_localization_weight,
                "edge_localization_bottom": edge_loc_bottom,
                "edge_localization_top": edge_loc_top,
                "midgap_splitting": midgap_splitting,
            },
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        meta = result.metadata
        quant_err = float(meta["chern_quantization_err"])
        chern_err = float(meta["chern_exact_err"])
        gap_err = float(meta["bulk_gap_err"])
        berry_err = float(meta["berry_curvature_rel_err"])
        herm_err = float(meta["ribbon_hermiticity_err"])

        max_quant = float(thresholds.get("max_chern_quant_err", 1e-10))
        max_chern = float(thresholds.get("max_chern_exact_err", 1e-6))
        max_gap = float(thresholds.get("max_bulk_gap_err", 1e-2))
        max_berry = float(thresholds.get("max_berry_rel_err", 0.08))
        max_herm = float(thresholds.get("max_hermiticity_err", 1e-12))

        warnings: list[str] = []
        if quant_err > max_quant:
            warnings.append(
                f"FHS Chern quantization error {quant_err:.3e} exceeds {max_quant:.3e}"
            )
        if chern_err > max_chern:
            warnings.append(
                f"Chern number discrepancy {chern_err:.3e} exceeds {max_chern:.3e}"
            )
        if gap_err > max_gap:
            warnings.append(
                f"Bulk gap discrepancy {gap_err:.3e} exceeds {max_gap:.3e}"
            )
        if berry_err > max_berry:
            warnings.append(
                f"Berry curvature relative error {berry_err:.3e} exceeds {max_berry:.3e}"
            )
        if herm_err > max_herm:
            warnings.append(
                f"Ribbon Hermiticity error {herm_err:.3e} exceeds {max_herm:.3e}"
            )

        return AuditReport(
            passed=len(warnings) == 0,
            residuals={
                "chern_quantization_err": quant_err,
                "chern_exact_err": chern_err,
                "bulk_gap_err": gap_err,
                "berry_curvature_rel_err": berry_err,
                "ribbon_hermiticity_err": herm_err,
            },
            thresholds={
                "max_chern_quant_err": max_quant,
                "max_chern_exact_err": max_chern,
                "max_bulk_gap_err": max_gap,
                "max_berry_rel_err": max_berry,
                "max_hermiticity_err": max_herm,
            },
            warnings=warnings,
        )


class ChernNumberObservable:
    """Quantized lower-band Chern number C computed via Fukui-Hatsugai-Suzuki plaquettes."""

    name = "quantum.chern_number"
    units = "dimensionless"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        del kwargs
        return ObservableValue(
            name=self.name,
            value=float(result.metadata["chern_number"]),
            stderr=float(result.metadata["chern_quantization_err"]),
            units=self.units,
            latex_macro=r"\ChernNumber",
        )


class BulkGapObservable:
    """Direct bulk energy gap Delta = min_k [E_+(k) - E_-(k)]."""

    name = "quantum.bulk_gap"
    units = "energy (t)"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        del kwargs
        return ObservableValue(
            name=self.name,
            value=float(result.metadata["bulk_gap"]),
            stderr=float(result.metadata["bulk_gap_err"]),
            units=self.units,
            latex_macro=r"\ChernBulkGap",
        )


class EdgeLocalizationWeightObservable:
    """Boundary probability weight of the two midgap ribbon states at the crossing momentum."""

    name = "quantum.edge_localization_weight"
    units = "dimensionless"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        del kwargs
        w_bot = float(result.metadata["edge_localization_bottom"])
        w_top = float(result.metadata["edge_localization_top"])
        return ObservableValue(
            name=self.name,
            value=float(result.metadata["edge_localization_weight"]),
            stderr=0.5 * abs(w_top - w_bot),
            units=self.units,
            latex_macro=r"\ChernEdgeWeight",
        )
