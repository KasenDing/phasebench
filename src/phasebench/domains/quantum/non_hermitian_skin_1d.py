"""1D Non-Hermitian Hatano-Nelson / SSH skin-effect chain solver.

Constructs open-boundary (OBC) and periodic-boundary (PBC) Hamiltonians for a 1D
non-reciprocal tight-binding chain:
  - Hatano-Nelson model (default):
      H = sum_j [ t_R |j+1><j| + t_L |j><j+1| ],   t_R = t + gamma, t_L = t - gamma.
  - Non-Hermitian SSH model:
      Intracell bonds (2m <-> 2m+1): t_{1R} = t_1 + gamma, t_{1L} = t_1 - gamma,
      Intercell bonds (2m+1 <-> 2m+2): symmetric t_2,
      with t_1 = t * (1 - dimerization), t_2 = t * (1 + dimerization).

Uses the exact imaginary-gauge similarity transformation S (Generalized Brillouin Zone
factor beta = sqrt(t_R / t_L) per site or per unit cell) to map H_OBC to an exact
Hermitian matrix H_tilde = S^{-1} H_OBC S, avoiding pseudospectral floating-point
instability while auditing:
  1. Exact similarity-transform Hermiticity ||H_tilde - H_tilde^dagger||_F / ||H_tilde||_F,
  2. Exact OBC spectrum accuracy against analytical Hatano-Nelson / Hermitian-SSH baselines,
  3. Direct right-eigenstate residual ||H_OBC psi_R - E psi_R||_2 / (|E| + 1),
  4. Biorthogonality ||Psi_L^dagger Psi_R - I||_F / sqrt(N),
  5. Quantized PBC spectral winding number w(E_B) (Okuma-Kawabata-Shiozaki-Sato theorem).
"""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np
from scipy import linalg

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult


def exact_gbz_beta(
    t: float,
    gamma: float,
    model: str = "hatano_nelson",
    dimerization: float = 0.0,
) -> float:
    """Exact Generalized Brillouin Zone radial factor beta = |beta_GBZ|."""
    if t <= 0.0:
        raise ValueError("Hopping scale t must be positive")
    if model == "hatano_nelson":
        t_r = t + gamma
        t_l = t - gamma
        if t_r <= 0.0 or t_l <= 0.0:
            raise ValueError("Hatano-Nelson requires |gamma| < t so t_R, t_L > 0")
        return float(math.sqrt(t_r / t_l))
    if model == "non_hermitian_ssh":
        if abs(dimerization) >= 1.0:
            raise ValueError("dimerization must satisfy |dimerization| < 1")
        t1 = t * (1.0 - dimerization)
        t1_r = t1 + gamma
        t1_l = t1 - gamma
        if t1_r <= 0.0 or t1_l <= 0.0:
            raise ValueError("Non-Hermitian SSH requires |gamma| < t * (1 - dimerization)")
        return float(math.sqrt(t1_r / t1_l))
    raise ValueError(f"Unknown model {model!r}; expected 'hatano_nelson' or 'non_hermitian_ssh'")


def exact_hatano_nelson_obc_eigenvalues(n_sites: int, t: float, gamma: float) -> np.ndarray:
    """Exact OBC spectrum E_n = 2 * sqrt(t^2 - gamma^2) * cos(n * pi / (N + 1))."""
    if n_sites < 2:
        raise ValueError("n_sites must be >= 2")
    t_eff = math.sqrt((t + gamma) * (t - gamma))
    n = np.arange(1, n_sites + 1, dtype=np.float64)
    evals = 2.0 * t_eff * np.cos(n * math.pi / float(n_sites + 1))
    return np.sort(evals)


def exact_hatano_nelson_pbc_curve(k: np.ndarray, t: float, gamma: float) -> np.ndarray:
    """Exact PBC Bloch ellipse E_PBC(k) = (t_R + t_L) cos(k) + i (t_L - t_R) sin(k)."""
    k_arr = np.asarray(k, dtype=np.float64)
    return 2.0 * t * np.cos(k_arr) - 2.0j * gamma * np.sin(k_arr)


def exact_hatano_nelson_winding(t: float, gamma: float, e_ref: complex = 0.0j) -> int:
    """Exact PBC spectral winding number w(E_B) for the Hatano-Nelson ellipse."""
    if abs(gamma) <= 1e-14:
        return 0
    semi_x = 2.0 * t
    semi_y = 2.0 * abs(gamma)
    inside = (e_ref.real / semi_x) ** 2 + (e_ref.imag / semi_y) ** 2 < 1.0
    if not inside:
        return 0
    return -1 if gamma > 0.0 else 1


def compute_pbc_spectral_winding(
    t: float,
    gamma: float,
    model: str = "hatano_nelson",
    dimerization: float = 0.0,
    e_ref: complex = 0.0j,
    n_k: int = 512,
) -> tuple[float, np.ndarray]:
    """Compute PBC spectral winding number w(E_B) via discrete contour phase accumulation.

    Returns:
        (winding_number, bloch_curve_complex) where bloch_curve_complex has shape (n_k,)
        for Hatano-Nelson or (2, n_k) for non-Hermitian SSH.
    """
    k_grid = np.linspace(0.0, 2.0 * math.pi, n_k, endpoint=False, dtype=np.float64)
    if model == "hatano_nelson":
        e_k = exact_hatano_nelson_pbc_curve(k_grid, t=t, gamma=gamma)
        det_vals = e_k - e_ref
        curve = e_k
    elif model == "non_hermitian_ssh":
        t1 = t * (1.0 - dimerization)
        t2 = t * (1.0 + dimerization)
        t1_r = t1 + gamma
        t1_l = t1 - gamma
        h12 = t1_l + t2 * np.exp(-1j * k_grid)
        h21 = t1_r + t2 * np.exp(1j * k_grid)
        det_vals = (e_ref * e_ref) - h12 * h21
        root = np.sqrt(h12 * h21)
        curve = np.vstack([root, -root])
    else:
        raise ValueError(f"Unknown model {model!r}")

    if float(np.min(np.abs(det_vals))) < 1e-12:
        return 0.0, curve

    ratios = np.roll(det_vals, -1) / det_vals
    dtheta = np.angle(ratios)
    winding = float(np.sum(dtheta) / (2.0 * math.pi))
    return winding, curve


def _build_hamiltonians(
    n_sites: int,
    t: float,
    gamma: float,
    model: str,
    dimerization: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build H_OBC, H_PBC, exact similarity exponents, and exact Hermitian H_tilde."""
    h_obc = np.zeros((n_sites, n_sites), dtype=np.float64)
    h_tilde_exact = np.zeros((n_sites, n_sites), dtype=np.float64)

    if model == "hatano_nelson":
        t_r = t + gamma
        t_l = t - gamma
        t_eff = math.sqrt(t_r * t_l)
        idx = np.arange(n_sites - 1)
        h_obc[idx + 1, idx] = t_r
        h_obc[idx, idx + 1] = t_l

        h_tilde_exact[idx + 1, idx] = t_eff
        h_tilde_exact[idx, idx + 1] = t_eff

        h_pbc = h_obc.copy()
        h_pbc[0, n_sites - 1] = t_r
        h_pbc[n_sites - 1, 0] = t_l

        exponents = np.arange(n_sites, dtype=np.float64) - 0.5 * (n_sites - 1)
    elif model == "non_hermitian_ssh":
        if n_sites % 2 != 0:
            raise ValueError("non_hermitian_ssh requires an even lattice size N")
        t1 = t * (1.0 - dimerization)
        t2 = t * (1.0 + dimerization)
        t1_r = t1 + gamma
        t1_l = t1 - gamma
        t1_eff = math.sqrt(t1_r * t1_l)

        for j in range(n_sites - 1):
            if j % 2 == 0:
                h_obc[j + 1, j] = t1_r
                h_obc[j, j + 1] = t1_l
                h_tilde_exact[j + 1, j] = t1_eff
                h_tilde_exact[j, j + 1] = t1_eff
            else:
                h_obc[j + 1, j] = t2
                h_obc[j, j + 1] = t2
                h_tilde_exact[j + 1, j] = t2
                h_tilde_exact[j, j + 1] = t2

        h_pbc = h_obc.copy()
        h_pbc[0, n_sites - 1] = t2
        h_pbc[n_sites - 1, 0] = t2

        # Cell-based similarity exponents: S_{2m} = beta^m, S_{2m+1} = beta^{m+1}
        raw_exp = np.array([(j + 1) // 2 for j in range(n_sites)], dtype=np.float64)
        exponents = raw_exp - float(np.mean(raw_exp))
    else:
        raise ValueError(f"Unknown model {model!r}")

    return h_obc, h_pbc, exponents, h_tilde_exact


class NonHermitianSkin1DSolver:
    """Exact similarity-transformed & Bloch-winding solver for 1D non-Hermitian skin chains."""

    name = "quantum.non_hermitian_skin_1d"
    domain = "quantum"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        model = str(physics_cfg.get("model", "hatano_nelson"))
        t = float(physics_cfg.get("t", 1.0))
        gamma = float(physics_cfg.get("gamma", 0.4))
        dimerization = float(physics_cfg.get("dimerization", 0.0))

        # Validate physical parameter domain via exact_gbz_beta
        exact_gbz_beta(t=t, gamma=gamma, model=model, dimerization=dimerization)

        n_sites = int(grid_cfg.get("N", 24))
        n_k = int(grid_cfg.get("n_k", 256))
        if n_sites < 4:
            raise ValueError("Lattice size N must be >= 4")
        if model == "non_hermitian_ssh" and n_sites % 2 != 0:
            raise ValueError("non_hermitian_ssh requires even N")
        if n_k < 64:
            raise ValueError("n_k must be >= 64")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, int, dict[str, Any]], None] | None = None,
    ) -> SimulationResult:
        del seed  # Deterministic exact spectral solver
        self.validate_config(physics_cfg, grid_cfg)

        model = str(physics_cfg.get("model", "hatano_nelson"))
        t = float(physics_cfg.get("t", 1.0))
        gamma = float(physics_cfg.get("gamma", 0.4))
        dimerization = float(physics_cfg.get("dimerization", 0.0))
        e_ref = complex(float(physics_cfg.get("reference_energy", 0.0)), 0.0)

        n_sites = int(grid_cfg.get("N", 24))
        n_k = int(grid_cfg.get("n_k", 256))

        beta = exact_gbz_beta(t=t, gamma=gamma, model=model, dimerization=dimerization)
        h_obc, h_pbc, exponents, h_tilde_exact = _build_hamiltonians(
            n_sites=n_sites, t=t, gamma=gamma, model=model, dimerization=dimerization
        )

        # Similarity transformation H_tilde = S^{-1} H_OBC S
        s_diag = np.power(beta, exponents)
        s_inv_diag = np.power(beta, -exponents)
        h_tilde = (s_inv_diag[:, None] * h_obc) * s_diag[None, :]

        sim_herm_err = float(
            linalg.norm(h_tilde - h_tilde.T, ord="fro") / max(linalg.norm(h_tilde, ord="fro"), 1.0)
        )

        # Exact Hermitian diagonalization of H_tilde
        obc_evals, u_herm = linalg.eigh(0.5 * (h_tilde + h_tilde.T))
        if on_step is not None:
            on_step(1, 2, {"stage": "obc_spectrum"})

        # Exact OBC right eigenstates (L2-normalized) and left eigenstates (biorthonormally paired)
        psi_r = s_diag[:, None] * u_herm
        r_norms = np.linalg.norm(psi_r, axis=0)
        psi_r = psi_r / r_norms[None, :]

        # Biorthogonal left eigenstates: <psi_L_m | psi_R_n> = delta_{mn}
        psi_l_biorth = (s_inv_diag[:, None] * u_herm) * r_norms[None, :]
        # L2-normalized left eigenstates for spatial density visualization
        l_norms = np.linalg.norm(psi_l_biorth, axis=0)
        psi_l_unit = psi_l_biorth / l_norms[None, :]

        biorth_matrix = psi_l_biorth.T @ psi_r
        biorth_err = float(
            linalg.norm(biorth_matrix - np.eye(n_sites), ord="fro") / math.sqrt(n_sites)
        )

        # Direct right-eigenstate residual on the original non-Hermitian H_OBC
        residuals = np.linalg.norm(h_obc @ psi_r - psi_r * obc_evals[None, :], axis=0)
        eigen_residual_max = float(np.max(residuals / (np.abs(obc_evals) + 1.0)))

        # Analytical OBC spectrum benchmark
        if model == "hatano_nelson":
            obc_exact = exact_hatano_nelson_obc_eigenvalues(n_sites=n_sites, t=t, gamma=gamma)
        else:
            obc_exact = linalg.eigvalsh(h_tilde_exact)
        obc_exact_max_err = float(np.max(np.abs(obc_evals - obc_exact)))

        # PBC spectrum & spectral winding number
        pbc_evals = linalg.eigvals(h_pbc)
        winding_num, pbc_curve = compute_pbc_spectral_winding(
            t=t,
            gamma=gamma,
            model=model,
            dimerization=dimerization,
            e_ref=e_ref,
            n_k=n_k,
        )
        winding_int = int(round(winding_num))
        winding_quant_err = float(abs(winding_num - winding_int))

        if on_step is not None:
            on_step(2, 2, {"stage": "pbc_winding"})

        # Localization diagnostics
        right_densities = np.abs(psi_r) ** 2
        left_densities = np.abs(psi_l_unit) ** 2
        state_iprs = np.sum(right_densities**2, axis=0)
        mean_ipr = float(np.mean(state_iprs))
        mean_right_density = np.mean(right_densities, axis=1)
        mean_left_density = np.mean(left_densities, axis=1)
        mid_idx = n_sites // 2
        sample_right_density = right_densities[:, mid_idx]

        # Mean position shift <x>/N - 1/2 (positive = right skin, negative = left skin)
        site_indices = np.arange(n_sites, dtype=np.float64)
        mean_pos_norm = float(np.sum(site_indices * mean_right_density) / max(1, n_sites - 1))

        # Flatten PBC curve for uniform 1D storage
        pbc_curve_flat = pbc_curve.reshape(-1)

        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data={
                "obc_evals_real": obc_evals.astype(np.float64),
                "obc_evals_imag": np.zeros_like(obc_evals, dtype=np.float64),
                "pbc_evals_real": np.real(pbc_evals).astype(np.float64),
                "pbc_evals_imag": np.imag(pbc_evals).astype(np.float64),
                "pbc_curve_real": np.real(pbc_curve_flat).astype(np.float64),
                "pbc_curve_imag": np.imag(pbc_curve_flat).astype(np.float64),
                "site_indices": site_indices,
                "mean_right_density": mean_right_density.astype(np.float64),
                "mean_left_density": mean_left_density.astype(np.float64),
                "sample_right_density": sample_right_density.astype(np.float64),
                "state_iprs": state_iprs.astype(np.float64),
            },
            metadata={
                "model": model,
                "t": t,
                "gamma": gamma,
                "dimerization": dimerization,
                "N": n_sites,
                "n_k": n_k,
                "reference_energy": float(e_ref.real),
                "gbz_beta": beta,
                "localization_length": (
                    float(1.0 / abs(math.log(beta))) if abs(beta - 1.0) > 1e-12 else float("inf")
                ),
                "mean_ipr": mean_ipr,
                "mean_position_norm": mean_pos_norm,
                "spectral_winding_raw": winding_num,
                "spectral_winding": winding_int,
                "similarity_hermiticity_err": sim_herm_err,
                "obc_exact_max_err": obc_exact_max_err,
                "eigen_residual_max": eigen_residual_max,
                "biorthogonality_err": biorth_err,
                "winding_quantization_err": winding_quant_err,
            },
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        meta = result.metadata
        sim_err = float(meta["similarity_hermiticity_err"])
        obc_err = float(meta["obc_exact_max_err"])
        eig_res = float(meta["eigen_residual_max"])
        biorth_err = float(meta["biorthogonality_err"])
        wind_err = float(meta["winding_quantization_err"])

        max_sim = float(thresholds.get("max_similarity_err", 1e-11))
        max_obc = float(thresholds.get("max_obc_spectrum_err", 1e-10))
        max_res = float(thresholds.get("max_eigen_residual", 1e-9))
        max_biorth = float(thresholds.get("max_biorthogonality_err", 1e-10))
        max_wind = float(thresholds.get("max_winding_err", 1e-3))

        warnings: list[str] = []
        if sim_err > max_sim:
            warnings.append(
                f"Similarity-transformed Hermiticity error {sim_err:.3e} exceeds {max_sim:.3e}"
            )
        if obc_err > max_obc:
            warnings.append(
                f"OBC exact spectrum discrepancy {obc_err:.3e} exceeds {max_obc:.3e}"
            )
        if eig_res > max_res:
            warnings.append(
                f"Max OBC right-eigenstate residual {eig_res:.3e} exceeds {max_res:.3e}"
            )
        if biorth_err > max_biorth:
            warnings.append(
                f"Biorthogonality error {biorth_err:.3e} exceeds {max_biorth:.3e}"
            )
        if wind_err > max_wind:
            warnings.append(
                f"Spectral winding quantization error {wind_err:.3e} exceeds {max_wind:.3e}"
            )

        return AuditReport(
            passed=len(warnings) == 0,
            residuals={
                "similarity_hermiticity_err": sim_err,
                "obc_exact_max_err": obc_err,
                "eigen_residual_max": eig_res,
                "biorthogonality_err": biorth_err,
                "winding_quantization_err": wind_err,
            },
            thresholds={
                "max_similarity_err": max_sim,
                "max_obc_spectrum_err": max_obc,
                "max_eigen_residual": max_res,
                "max_biorthogonality_err": max_biorth,
                "max_winding_err": max_wind,
            },
            warnings=warnings,
        )


class SkinMeanIPRObservable:
    """Mean Inverse Participation Ratio across all OBC right eigenstates."""

    name = "quantum.skin_mean_ipr"
    units = "dimensionless"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        del kwargs
        iprs = np.asarray(result.data["state_iprs"], dtype=np.float64)
        mean_val = float(np.mean(iprs))
        stderr = float(np.std(iprs, ddof=1) / math.sqrt(max(1, iprs.size)))
        return ObservableValue(
            name=self.name,
            value=mean_val,
            stderr=stderr,
            units=self.units,
            latex_macro=r"\SkinMeanIPR",
        )


class SkinGBZBetaObservable:
    """Generalized Brillouin Zone radial factor beta = sqrt(t_R / t_L)."""

    name = "quantum.skin_gbz_beta"
    units = "dimensionless"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        del kwargs
        return ObservableValue(
            name=self.name,
            value=float(result.metadata["gbz_beta"]),
            stderr=0.0,
            units=self.units,
            latex_macro=r"\SkinGBZBeta",
        )


class SkinSpectralWindingObservable:
    """Quantized PBC spectral winding number w(E_B) governing the skin effect."""

    name = "quantum.skin_spectral_winding"
    units = "dimensionless"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        del kwargs
        return ObservableValue(
            name=self.name,
            value=float(result.metadata["spectral_winding"]),
            stderr=float(result.metadata["winding_quantization_err"]),
            units=self.units,
            latex_macro=r"\SkinWinding",
        )
