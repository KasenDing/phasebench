"""1D driven-dissipative Floquet-Lindblad steady-state solver.

Constructs the exact one-period CPTP Floquet-Lindblad superoperator P_F for an
N-site AC-driven tight-binding chain coupled to bulk dephasing and boundary
dissipative recycling via symmetric Strang splitting. Extracts the stroboscopic
Floquet non-equilibrium steady state (NESS) rho_ss, the Floquet Liouvillian gap
Delta_L, period-averaged steady-state particle current, purity, and stroboscopic
relaxation dynamics from |0><0|.
"""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np
from scipy import linalg, special

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult

# Exact first and second positive zeros of J_0(alpha) (coherent destruction of tunneling)
FIRST_BESSEL_J0_ZERO: float = float(special.jn_zeros(0, 2)[0])
SECOND_BESSEL_J0_ZERO: float = float(special.jn_zeros(0, 2)[1])


def exact_dimer_static_ness(
    J: float,
    gamma_phi: float,
    gamma_L: float,
    gamma_R: float = 0.0,
    hbar: float = 1.0,
) -> dict[str, float]:
    """Closed-form NESS observables for the static (F0 = 0) N = 2 driven-dissipative dimer.

    Model:
        H = -J (|0><1| + |1><0|)
        L_j^deph = sqrt(gamma_phi) |j><j|,  j in {0, 1}
        L_pump   = sqrt(gamma_L)   |0><1|
        L_rev    = sqrt(gamma_R)   |1><0|

    Returns p0, p1, coherence_im = Im(rho_01), current, and purity.
    """
    if hbar <= 0.0:
        raise ValueError("hbar must be positive")
    if gamma_phi < 0.0 or gamma_L < 0.0 or gamma_R < 0.0:
        raise ValueError("Dissipation rates must be non-negative")
    if gamma_L + gamma_R <= 0.0:
        raise ValueError("At least one boundary rate (gamma_L or gamma_R) must be positive")

    gamma_eff = gamma_phi + 0.5 * (gamma_L + gamma_R)
    g = 2.0 * (J * J) / (hbar * hbar * gamma_eff)
    denom = 2.0 * g + gamma_L + gamma_R

    p0 = (g + gamma_L) / denom
    p1 = (g + gamma_R) / denom
    coherence_im = -J * (p0 - p1) / (hbar * gamma_eff)
    current = gamma_L * p1 - gamma_R * p0
    purity = p0 * p0 + p1 * p1 + 2.0 * coherence_im * coherence_im
    return {
        "p0": float(p0),
        "p1": float(p1),
        "coherence_im": float(coherence_im),
        "current": float(current),
        "purity": float(purity),
    }


def exact_dimer_hf_floquet_ness(
    J: float,
    F0: float,
    omega: float,
    gamma_phi: float,
    gamma_L: float,
    gamma_R: float = 0.0,
    hbar: float = 1.0,
) -> dict[str, float]:
    """High-frequency Floquet-Lindblad NESS for N = 2 via J_eff = J * J_0(F0 / (hbar * omega))."""
    if omega <= 0.0:
        raise ValueError("Driving frequency omega must be positive")
    if hbar <= 0.0:
        raise ValueError("hbar must be positive")
    j_eff = float(J * special.j0(F0 / (hbar * omega)))
    res = exact_dimer_static_ness(
        J=j_eff,
        gamma_phi=gamma_phi,
        gamma_L=gamma_L,
        gamma_R=gamma_R,
        hbar=hbar,
    )
    res["J_eff"] = j_eff
    return res


def _build_static_liouvillian(
    n_sites: int,
    J: float,
    gamma_phi: float,
    gamma_L: float,
    gamma_R: float,
    hbar: float,
) -> np.ndarray:
    """Assemble the N^2 x N^2 static GKSL Liouvillian superoperator in C-order vectorization.

    Uses vec_r(A rho B) = (A kron B^T) vec_r(rho).
    """
    dim = n_sites * n_sites
    eye = np.eye(n_sites, dtype=np.complex128)

    h_hop = np.zeros((n_sites, n_sites), dtype=np.complex128)
    idx = np.arange(n_sites - 1)
    h_hop[idx, idx + 1] = -J
    h_hop[idx + 1, idx] = -J

    liouvillian = (-1j / hbar) * (np.kron(h_hop, eye) - np.kron(eye, h_hop.T))

    # Bulk dephasing: sum_j gamma_phi D[|j><j|](rho) damps all off-diagonals at rate gamma_phi
    if gamma_phi > 0.0:
        off_diag_mask = ~np.eye(n_sites, dtype=bool).reshape(dim)
        liouvillian[off_diag_mask, off_diag_mask] -= gamma_phi

    # Boundary dissipative recycling operators
    jump_ops: list[np.ndarray] = []
    if gamma_L > 0.0:
        l_pump = np.zeros((n_sites, n_sites), dtype=np.complex128)
        l_pump[0, n_sites - 1] = math.sqrt(gamma_L)
        jump_ops.append(l_pump)
    if gamma_R > 0.0:
        l_rev = np.zeros((n_sites, n_sites), dtype=np.complex128)
        l_rev[n_sites - 1, 0] = math.sqrt(gamma_R)
        jump_ops.append(l_rev)

    for op in jump_ops:
        op_dag_op = op.conj().T @ op
        liouvillian += (
            np.kron(op, op.conj())
            - 0.5 * np.kron(op_dag_op, eye)
            - 0.5 * np.kron(eye, op_dag_op.T)
        )

    return liouvillian


def _boundary_current(rho: np.ndarray, gamma_L: float, gamma_R: float) -> float:
    """Instantaneous boundary recycling current I_b = gamma_L * rho_{N-1,N-1} - gamma_R * rho_{0,0}."""
    return float(gamma_L * rho[-1, -1].real - gamma_R * rho[0, 0].real)


def _mean_bulk_current(rho: np.ndarray, J: float, hbar: float) -> float:
    """Mean coherent bond current (1/(N-1)) sum_{j=0}^{N-2} (-2 J / hbar) Im(rho_{j, j+1})."""
    sub = np.diagonal(rho, offset=1)
    return float(np.mean((-2.0 * J / hbar) * np.imag(sub)))


def _trace_distance(rho: np.ndarray, sigma: np.ndarray) -> float:
    """Trace distance (1/2) ||rho - sigma||_1 for Hermitian matrices."""
    diff = 0.5 * ((rho - sigma) + (rho - sigma).conj().T)
    evals = linalg.eigvalsh(diff)
    return float(0.5 * np.sum(np.abs(evals)))


class FloquetLindblad1DSolver:
    """Exact CPTP Strang-split Floquet-Lindblad NESS and relaxation solver."""

    name = "quantum.floquet_lindblad_1d"
    domain = "quantum"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        J = float(physics_cfg.get("J", 1.0))
        omega = float(physics_cfg.get("omega", 8.0))
        gamma_phi = float(physics_cfg.get("gamma_phi", 0.2))
        gamma_L = float(physics_cfg.get("gamma_L", 0.4))
        gamma_R = float(physics_cfg.get("gamma_R", 0.0))
        hbar = float(physics_cfg.get("hbar", 1.0))

        if J < 0.0:
            raise ValueError("Hopping amplitude J must be non-negative")
        if omega <= 0.0:
            raise ValueError("Driving frequency omega must be positive")
        if gamma_phi < 0.0:
            raise ValueError("Bulk dephasing rate gamma_phi must be non-negative")
        if gamma_L < 0.0 or gamma_R < 0.0:
            raise ValueError("Boundary rates gamma_L and gamma_R must be non-negative")
        if gamma_L + gamma_R <= 0.0:
            raise ValueError("At least one boundary rate (gamma_L or gamma_R) must be positive")
        if hbar <= 0.0:
            raise ValueError("hbar must be positive")

        n_sites = int(grid_cfg.get("N", 6))
        n_steps = int(grid_cfg.get("n_steps_per_period", 32))
        n_periods = int(grid_cfg.get("n_periods", 40))

        if n_sites < 2:
            raise ValueError("Lattice size N must be at least 2")
        if n_sites > 12:
            raise ValueError("Lattice size N must be at most 12 for dense superoperator spectralization")
        if n_steps < 8:
            raise ValueError("n_steps_per_period must be at least 8")
        if n_periods < 1:
            raise ValueError("n_periods must be at least 1")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, int, dict[str, Any]], None] | None = None,
    ) -> SimulationResult:
        del seed  # Deterministic CPTP superoperator solver
        self.validate_config(physics_cfg, grid_cfg)

        J = float(physics_cfg.get("J", 1.0))
        F0 = float(physics_cfg.get("F0", 0.0))
        omega = float(physics_cfg.get("omega", 8.0))
        gamma_phi = float(physics_cfg.get("gamma_phi", 0.2))
        gamma_L = float(physics_cfg.get("gamma_L", 0.4))
        gamma_R = float(physics_cfg.get("gamma_R", 0.0))
        hbar = float(physics_cfg.get("hbar", 1.0))

        n_sites = int(grid_cfg.get("N", 6))
        n_steps = int(grid_cfg.get("n_steps_per_period", 32))
        n_periods = int(grid_cfg.get("n_periods", 40))

        period = 2.0 * math.pi / omega
        dt = period / float(n_steps)
        alpha = F0 / (hbar * omega)
        dim = n_sites * n_sites

        site_indices = np.arange(n_sites, dtype=np.float64)
        offsets = site_indices - 0.5 * (n_sites - 1)
        delta_x = (offsets[:, None] - offsets[None, :]).reshape(dim)

        # Static GKSL propagator P_0 = exp(L_0 * dt)
        l_static = _build_static_liouvillian(
            n_sites=n_sites,
            J=J,
            gamma_phi=gamma_phi,
            gamma_L=gamma_L,
            gamma_R=gamma_R,
            hbar=hbar,
        )
        p_static = linalg.expm(l_static * dt)

        # Build exact CPTP one-period Floquet superoperator P_F via symmetric Strang splitting
        p_floquet = np.eye(dim, dtype=np.complex128)
        drive_half_phases = np.empty((n_steps, dim), dtype=np.complex128)
        for step in range(n_steps):
            t_mid = (step + 0.5) * dt
            drive_field = F0 * math.cos(omega * t_mid)
            d_half = np.exp((-0.5j * drive_field * dt / hbar) * delta_x)
            drive_half_phases[step] = d_half
            p_step = (d_half[:, None] * p_static) * d_half[None, :]
            p_floquet = p_step @ p_floquet
            if on_step is not None and ((step + 1) % max(1, n_steps // 4) == 0):
                on_step(step + 1, n_steps + n_periods, {"stage": "floquet_superoperator"})

        # Eigendecomposition of P_F to extract NESS (lambda_0 ~ 1) and Floquet Liouvillian gap
        eigvals, eigvecs = linalg.eig(p_floquet)
        moduli = np.abs(eigvals)
        spectral_radius = float(np.max(moduli))
        spectral_radius_excess = float(max(0.0, spectral_radius - 1.0))

        # Fixed point is the eigenvalue closest to +1
        ss_idx = int(np.argmin(np.abs(eigvals - 1.0)))
        rho_raw = eigvecs[:, ss_idx].reshape((n_sites, n_sites))
        rho_herm = 0.5 * (rho_raw + rho_raw.conj().T)
        tr_raw = complex(np.trace(rho_herm))
        if abs(tr_raw) < 1.0e-14:
            # Fallback to imaginary part if eigenvector carried an overall i phase
            rho_herm = 0.5 * ((-1j * rho_raw) + (-1j * rho_raw).conj().T)
            tr_raw = complex(np.trace(rho_herm))
        rho_ss = rho_herm / tr_raw.real

        # Compute physicality and fixed-point residuals on rho_ss
        trace_error = float(abs(np.trace(rho_ss) - 1.0))
        hermiticity_error = float(linalg.norm(rho_ss - rho_ss.conj().T, ord="fro"))
        ss_evals = linalg.eigvalsh(0.5 * (rho_ss + rho_ss.conj().T))
        min_eigenvalue = float(np.min(ss_evals))
        min_eigenvalue_violation = float(max(0.0, -min_eigenvalue))

        vec_ss = rho_ss.reshape(dim)
        vec_ss_next = p_floquet @ vec_ss
        fixed_point_residual = float(linalg.norm(vec_ss_next - vec_ss) / max(1.0, linalg.norm(vec_ss)))

        # Second-largest eigenvalue modulus determines the Floquet Liouvillian gap
        other_mask = np.ones(dim, dtype=bool)
        other_mask[ss_idx] = False
        lambda_1_mod = float(np.max(moduli[other_mask]))
        lambda_1_clipped = min(max(lambda_1_mod, 1.0e-300), 1.0)
        liouvillian_gap = float(-math.log(lambda_1_clipped) / period)

        # Period-averaged NESS current and purity over one micromotion cycle
        vec_cycle = vec_ss.copy()
        boundary_cycle = np.empty(n_steps, dtype=np.float64)
        bulk_cycle = np.empty(n_steps, dtype=np.float64)
        for step in range(n_steps):
            d_half = drive_half_phases[step]
            vec_mid = p_static @ (d_half * vec_cycle)
            rho_mid = vec_mid.reshape((n_sites, n_sites))
            boundary_cycle[step] = _boundary_current(rho_mid, gamma_L=gamma_L, gamma_R=gamma_R)
            bulk_cycle[step] = _mean_bulk_current(rho_mid, J=J, hbar=hbar)
            vec_cycle = d_half * vec_mid

        ness_current = float(np.mean(boundary_cycle))
        ness_bulk_current = float(np.mean(bulk_cycle))
        stroboscopic_current = _boundary_current(rho_ss, gamma_L=gamma_L, gamma_R=gamma_R)
        ness_purity = float(np.real(np.trace(rho_ss @ rho_ss)))
        ness_populations = np.real(np.diag(rho_ss)).astype(np.float64)

        # Stroboscopic relaxation trajectory from pure localized initial state |0><0|
        rho_t = np.zeros((n_sites, n_sites), dtype=np.complex128)
        rho_t[0, 0] = 1.0
        vec_t = rho_t.reshape(dim)

        stroboscopic_times = np.arange(n_periods + 1, dtype=np.float64) * period
        current_history = np.empty(n_periods + 1, dtype=np.float64)
        purity_history = np.empty(n_periods + 1, dtype=np.float64)
        trace_distance_history = np.empty(n_periods + 1, dtype=np.float64)
        population_history = np.empty((n_periods + 1, n_sites), dtype=np.float64)

        for m in range(n_periods + 1):
            rho_m = vec_t.reshape((n_sites, n_sites))
            current_history[m] = _boundary_current(rho_m, gamma_L=gamma_L, gamma_R=gamma_R)
            purity_history[m] = float(np.real(np.trace(rho_m @ rho_m)))
            trace_distance_history[m] = _trace_distance(rho_m, rho_ss)
            population_history[m] = np.real(np.diag(rho_m))
            if m < n_periods:
                vec_t = p_floquet @ vec_t
                if on_step is not None and ((m + 1) % max(1, n_periods // 4) == 0 or m + 1 == n_periods):
                    on_step(
                        n_steps + m + 1,
                        n_steps + n_periods,
                        {"trace_distance": trace_distance_history[m]},
                    )

        j_eff_hf = float(J * special.j0(alpha))

        data = {
            "J": np.float64(J),
            "F0": np.float64(F0),
            "omega": np.float64(omega),
            "gamma_phi": np.float64(gamma_phi),
            "gamma_L": np.float64(gamma_L),
            "gamma_R": np.float64(gamma_R),
            "hbar": np.float64(hbar),
            "alpha": np.float64(alpha),
            "period": np.float64(period),
            "N": np.int64(n_sites),
            "n_steps_per_period": np.int64(n_steps),
            "n_periods": np.int64(n_periods),
            "site_indices": site_indices,
            "rho_ss_real": np.real(rho_ss).astype(np.float64),
            "rho_ss_imag": np.imag(rho_ss).astype(np.float64),
            "ness_populations": ness_populations,
            "ness_current": np.float64(ness_current),
            "ness_bulk_current": np.float64(ness_bulk_current),
            "stroboscopic_current": np.float64(stroboscopic_current),
            "ness_purity": np.float64(ness_purity),
            "liouvillian_gap": np.float64(liouvillian_gap),
            "lambda_1_modulus": np.float64(lambda_1_mod),
            "floquet_eigvals_real": np.real(eigvals).astype(np.float64),
            "floquet_eigvals_imag": np.imag(eigvals).astype(np.float64),
            "stroboscopic_times": stroboscopic_times,
            "current_history": current_history,
            "purity_history": purity_history,
            "trace_distance_history": trace_distance_history,
            "population_history": population_history,
            "j_eff_hf": np.float64(j_eff_hf),
            "trace_error": np.float64(trace_error),
            "hermiticity_error": np.float64(hermiticity_error),
            "min_eigenvalue": np.float64(min_eigenvalue),
            "min_eigenvalue_violation": np.float64(min_eigenvalue_violation),
            "fixed_point_residual": np.float64(fixed_point_residual),
            "spectral_radius_excess": np.float64(spectral_radius_excess),
        }
        metadata = {
            "J": J,
            "F0": F0,
            "omega": omega,
            "alpha": alpha,
            "gamma_phi": gamma_phi,
            "gamma_L": gamma_L,
            "gamma_R": gamma_R,
            "N": n_sites,
            "n_periods": n_periods,
            "ness_current": ness_current,
            "ness_purity": ness_purity,
            "liouvillian_gap": liouvillian_gap,
            "j_eff_hf": j_eff_hf,
        }
        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data=data,
            metadata=metadata,
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        """Audit NESS trace, Hermiticity, positivity, fixed-point residual, and CPTP spectral bound."""
        trace_err = float(result.data["trace_error"])
        herm_err = float(result.data["hermiticity_error"])
        pos_viol = float(result.data["min_eigenvalue_violation"])
        fp_res = float(result.data["fixed_point_residual"])
        spec_exc = float(result.data["spectral_radius_excess"])

        max_trace = float(thresholds.get("max_trace_error", 1.0e-10))
        max_herm = float(thresholds.get("max_hermiticity_error", 1.0e-10))
        max_pos = float(thresholds.get("max_positivity_violation", 1.0e-10))
        max_fp = float(thresholds.get("max_fixed_point_residual", 1.0e-10))
        max_spec = float(thresholds.get("max_spectral_radius_excess", 1.0e-9))

        applied_thresholds = {
            "max_trace_error": max_trace,
            "max_hermiticity_error": max_herm,
            "max_positivity_violation": max_pos,
            "max_fixed_point_residual": max_fp,
            "max_spectral_radius_excess": max_spec,
        }

        scalars = (trace_err, herm_err, pos_viol, fp_res, spec_exc)
        nonfinite = float(sum(0 if math.isfinite(v) else 1 for v in scalars))
        if nonfinite > 0.0:
            return AuditReport(
                passed=False,
                residuals={
                    "nonfinite_count": nonfinite,
                    "trace_error": float("inf"),
                    "hermiticity_error": float("inf"),
                    "min_eigenvalue_violation": float("inf"),
                    "fixed_point_residual": float("inf"),
                    "spectral_radius_excess": float("inf"),
                },
                thresholds=applied_thresholds,
                warnings=("Non-finite Floquet-Lindblad NESS or superoperator audit values detected.",),
            )

        warnings: list[str] = []
        if trace_err > max_trace:
            warnings.append(f"NESS trace error {trace_err:.2e} exceeds {max_trace:.2e}")
        if herm_err > max_herm:
            warnings.append(f"NESS Hermiticity error {herm_err:.2e} exceeds {max_herm:.2e}")
        if pos_viol > max_pos:
            warnings.append(f"NESS positivity violation {pos_viol:.2e} exceeds {max_pos:.2e}")
        if fp_res > max_fp:
            warnings.append(f"Floquet fixed-point residual {fp_res:.2e} exceeds {max_fp:.2e}")
        if spec_exc > max_spec:
            warnings.append(f"CPTP spectral radius excess {spec_exc:.2e} exceeds {max_spec:.2e}")

        return AuditReport(
            passed=len(warnings) == 0,
            residuals={
                "nonfinite_count": 0.0,
                "trace_error": trace_err,
                "hermiticity_error": herm_err,
                "min_eigenvalue_violation": pos_viol,
                "fixed_point_residual": fp_res,
                "spectral_radius_excess": spec_exc,
            },
            thresholds=applied_thresholds,
            warnings=tuple(warnings),
        )


class FloquetNESSCurrentObservable:
    """Period-averaged Floquet NESS particle current."""

    name = "quantum.floquet_ness_current"
    domain = "quantum"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        del params
        val = float(result.data["ness_current"])
        if not math.isfinite(val):
            raise ValueError("ness_current must be finite")
        return ObservableValue(
            name=self.name,
            value=val,
            stderr=0.0,
            units="1/time",
            latex_macro=r"\FloquetNESSCurrent",
        )


class FloquetLiouvillianGapObservable:
    """Floquet Liouvillian relaxation gap Delta_L = -(1/T) ln |lambda_1|."""

    name = "quantum.floquet_liouvillian_gap"
    domain = "quantum"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        del params
        val = float(result.data["liouvillian_gap"])
        if not math.isfinite(val):
            raise ValueError("liouvillian_gap must be finite")
        return ObservableValue(
            name=self.name,
            value=val,
            stderr=0.0,
            units="1/time",
            latex_macro=r"\FloquetLiouvillianGap",
        )


class FloquetNESSPurityObservable:
    """Floquet NESS state purity Tr(rho_ss^2)."""

    name = "quantum.floquet_ness_purity"
    domain = "quantum"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        del params
        val = float(result.data["ness_purity"])
        if not math.isfinite(val):
            raise ValueError("ness_purity must be finite")
        return ObservableValue(
            name=self.name,
            value=val,
            stderr=0.0,
            units="dimensionless",
            latex_macro=r"\FloquetNESSPurity",
        )
