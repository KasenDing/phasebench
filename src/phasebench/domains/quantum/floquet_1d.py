"""1D periodically driven Floquet tight-binding solver (Dunlap-Kenkre model).

Constructs the exact one-period Floquet time-evolution operator U_F for a 1D tight-binding
chain under an AC electric field F(t) = F0 * cos(omega * t) via symmetric Strang splitting,
extracts the Floquet quasienergy spectrum and eigenstates, and propagates a center-localized
wavepacket stroboscopically to measure coherent destruction of tunneling and dynamical
localization at Bessel zeros J_0(F0 / (hbar * omega)) = 0.
"""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np
from scipy import linalg, special

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult

# Exact first and second positive zeros of J_0(alpha) (Dunlap-Kenkre dynamical localization)
FIRST_BESSEL_J0_ZERO: float = float(special.jn_zeros(0, 2)[0])
SECOND_BESSEL_J0_ZERO: float = float(special.jn_zeros(0, 2)[1])


def exact_floquet_effective_hopping(
    J: float,
    F0: float,
    omega: float,
    hbar: float = 1.0,
) -> float:
    """Exact Dunlap-Kenkre renormalized hopping J_eff = J * J_0(F0 / (hbar * omega))."""
    if omega <= 0.0:
        raise ValueError("Driving frequency omega must be positive")
    if hbar <= 0.0:
        raise ValueError("hbar must be positive")
    alpha = F0 / (hbar * omega)
    return float(J * special.j0(alpha))


def exact_floquet_quasienergy_bandwidth(
    J: float,
    F0: float,
    omega: float,
    hbar: float = 1.0,
) -> float:
    """Exact bulk Floquet quasienergy bandwidth W = min(4 * |J * J_0(alpha)|, hbar * omega)."""
    j_eff = exact_floquet_effective_hopping(J=J, F0=F0, omega=omega, hbar=hbar)
    return float(min(4.0 * abs(j_eff), hbar * omega))


def exact_dunlap_kenkre_msd(
    t: float | np.ndarray,
    J: float,
    F0: float,
    omega: float,
    hbar: float = 1.0,
) -> float | np.ndarray:
    """Exact infinite-chain stroboscopic MSD <(j - j0)^2>(mT) = 2 * (J_eff * mT / hbar)^2."""
    j_eff = exact_floquet_effective_hopping(J=J, F0=F0, omega=omega, hbar=hbar)
    val = 2.0 * ((j_eff * np.asarray(t, dtype=np.float64) / hbar) ** 2)
    return float(val) if np.ndim(t) == 0 else val


def exact_dunlap_kenkre_return_prob(
    t: float | np.ndarray,
    J: float,
    F0: float,
    omega: float,
    hbar: float = 1.0,
) -> float | np.ndarray:
    """Exact infinite-chain stroboscopic return probability P_0(mT) = [J_0(2*J_eff*mT/hbar)]^2."""
    j_eff = exact_floquet_effective_hopping(J=J, F0=F0, omega=omega, hbar=hbar)
    val = special.j0(2.0 * j_eff * np.asarray(t, dtype=np.float64) / hbar) ** 2
    return float(val) if np.ndim(t) == 0 else val


class Floquet1DSolver:
    """Exact Floquet propagator and stroboscopic dynamics solver for 1D AC-driven chains."""

    name = "quantum.floquet_1d"
    domain = "quantum"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        J = float(physics_cfg.get("J", 1.0))
        omega = float(physics_cfg.get("omega", 8.0))
        hbar = float(physics_cfg.get("hbar", 1.0))
        if J <= 0.0:
            raise ValueError("Hopping amplitude J must be positive")
        if omega <= 0.0:
            raise ValueError("Driving frequency omega must be positive")
        if hbar <= 0.0:
            raise ValueError("hbar must be positive")

        n_sites = int(grid_cfg.get("N", 31))
        n_steps = int(grid_cfg.get("n_steps_per_period", 64))
        n_periods = int(grid_cfg.get("n_periods", 20))
        if n_sites < 3:
            raise ValueError("Lattice size N must be at least 3")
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
        del seed  # Deterministic unitary solver
        self.validate_config(physics_cfg, grid_cfg)

        J = float(physics_cfg.get("J", 1.0))
        F0 = float(physics_cfg.get("F0", FIRST_BESSEL_J0_ZERO * 8.0))
        omega = float(physics_cfg.get("omega", 8.0))
        hbar = float(physics_cfg.get("hbar", 1.0))

        n_sites = int(grid_cfg.get("N", 31))
        n_steps = int(grid_cfg.get("n_steps_per_period", 64))
        n_periods = int(grid_cfg.get("n_periods", 20))

        period = 2.0 * math.pi / omega
        dt = period / float(n_steps)
        alpha = F0 / (hbar * omega)

        site_indices = np.arange(n_sites, dtype=np.float64)
        j0 = 0.5 * (n_sites - 1)
        offsets = site_indices - j0

        # Exact unitary propagator for time-independent tight-binding hopping H_hop
        h_hop = np.zeros((n_sites, n_sites), dtype=np.float64)
        off_idx = np.arange(n_sites - 1)
        h_hop[off_idx, off_idx + 1] = -J
        h_hop[off_idx + 1, off_idx] = -J
        evals_hop, evecs_hop = linalg.eigh(h_hop)
        phase_hop = np.exp(-1j * evals_hop * dt / hbar)
        u_hop = (evecs_hop * phase_hop[None, :]) @ evecs_hop.T

        # Build one-period Floquet operator U_F = prod_{n=0}^{n_steps-1} U_step(t_{n+1/2})
        u_floquet = np.eye(n_sites, dtype=np.complex128)
        for step in range(n_steps):
            t_mid = (step + 0.5) * dt
            drive_field = F0 * math.cos(omega * t_mid)
            d_half = np.exp(-0.5j * drive_field * offsets * dt / hbar)
            u_step = (d_half[:, None] * u_hop) * d_half[None, :]
            u_floquet = u_step @ u_floquet
            if on_step is not None and ((step + 1) % max(1, n_steps // 5) == 0):
                on_step(step + 1, n_steps + n_periods, {"stage": "floquet_operator"})

        # Unitarity and Floquet quasienergy spectrum
        eye_n = np.eye(n_sites, dtype=np.complex128)
        unitarity_err = float(
            linalg.norm(u_floquet.conj().T @ u_floquet - eye_n, ord="fro") / math.sqrt(n_sites)
        )
        eigvals, eigvecs = linalg.eig(u_floquet)
        spectral_mod_err = float(np.max(np.abs(np.abs(eigvals) - 1.0)))

        # Quasienergies in [-hbar * omega / 2, +hbar * omega / 2]
        quasienergies = -(hbar / period) * np.angle(eigvals)
        order = np.argsort(quasienergies)
        quasienergies = quasienergies[order].astype(np.float64)
        eigvecs = eigvecs[:, order]

        # Bandwidth of the Floquet quasienergy spectrum
        bandwidth = float(quasienergies[-1] - quasienergies[0])

        # Stroboscopic evolution from a center-localized site |j_center>
        j_center = n_sites // 2
        psi = np.zeros(n_sites, dtype=np.complex128)
        psi[j_center] = 1.0

        stroboscopic_times = np.arange(n_periods + 1, dtype=np.float64) * period
        density_history = np.empty((n_periods + 1, n_sites), dtype=np.float64)
        msd_series = np.empty(n_periods + 1, dtype=np.float64)
        return_prob_series = np.empty(n_periods + 1, dtype=np.float64)
        ipr_series = np.empty(n_periods + 1, dtype=np.float64)
        norm_series = np.empty(n_periods + 1, dtype=np.float64)

        dx2 = (site_indices - float(j_center)) ** 2
        for m in range(n_periods + 1):
            prob = np.abs(psi) ** 2
            density_history[m] = prob
            norm_m = float(np.sum(prob))
            norm_series[m] = norm_m
            msd_series[m] = float(np.sum(prob * dx2))
            return_prob_series[m] = float(prob[j_center])
            ipr_series[m] = float(np.sum(prob * prob))
            if m < n_periods:
                psi = u_floquet @ psi
                if on_step is not None and ((m + 1) % max(1, n_periods // 5) == 0 or m + 1 == n_periods):
                    on_step(n_steps + m + 1, n_steps + n_periods, {"return_prob": return_prob_series[m]})

        norm_drift = float(np.max(np.abs(norm_series - 1.0)))
        j_eff_exact = exact_floquet_effective_hopping(J=J, F0=F0, omega=omega, hbar=hbar)
        bw_exact = exact_floquet_quasienergy_bandwidth(J=J, F0=F0, omega=omega, hbar=hbar)

        data = {
            "J": np.float64(J),
            "F0": np.float64(F0),
            "omega": np.float64(omega),
            "hbar": np.float64(hbar),
            "alpha": np.float64(alpha),
            "period": np.float64(period),
            "N": np.int64(n_sites),
            "n_steps_per_period": np.int64(n_steps),
            "n_periods": np.int64(n_periods),
            "j_center": np.int64(j_center),
            "site_indices": site_indices,
            "quasienergies": quasienergies,
            "floquet_bandwidth": np.float64(bandwidth),
            "exact_j_eff": np.float64(j_eff_exact),
            "exact_bandwidth": np.float64(bw_exact),
            "stroboscopic_times": stroboscopic_times,
            "density_history": density_history,
            "msd_series": msd_series,
            "return_prob_series": return_prob_series,
            "ipr_series": ipr_series,
            "norm_series": norm_series,
            "unitarity_error": np.float64(unitarity_err),
            "spectral_modulus_error": np.float64(spectral_mod_err),
            "norm_drift": np.float64(norm_drift),
            "eigenstate_ipr": np.sum(np.abs(eigvecs) ** 4, axis=0).astype(np.float64),
        }
        metadata = {
            "J": J,
            "F0": F0,
            "omega": omega,
            "alpha": alpha,
            "N": n_sites,
            "n_periods": n_periods,
            "floquet_bandwidth": bandwidth,
            "exact_bandwidth": bw_exact,
            "exact_j_eff": j_eff_exact,
            "mean_return_prob": float(np.mean(return_prob_series[1:])),
            "mean_ipr": float(np.mean(ipr_series[1:])),
        }
        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data=data,
            metadata=metadata,
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        """Audit Floquet operator unitarity, unimodular spectrum, and wavepacket norm conservation."""
        unitarity_err = float(result.data["unitarity_error"])
        spectral_mod_err = float(result.data["spectral_modulus_error"])
        norm_drift = float(result.data["norm_drift"])
        q_e = np.asarray(result.data["quasienergies"], dtype=np.float64)

        max_unit = float(thresholds.get("max_unitarity_error", 1.0e-10))
        max_spec = float(thresholds.get("max_spectral_modulus_error", 1.0e-9))
        max_norm = float(thresholds.get("max_norm_drift", 1.0e-10))

        applied_thresholds = {
            "max_unitarity_error": max_unit,
            "max_spectral_modulus_error": max_spec,
            "max_norm_drift": max_norm,
        }

        nonfinite = float(
            np.sum(~np.isfinite(q_e))
            + (0 if math.isfinite(unitarity_err) else 1)
            + (0 if math.isfinite(spectral_mod_err) else 1)
            + (0 if math.isfinite(norm_drift) else 1)
        )
        if nonfinite > 0.0:
            return AuditReport(
                passed=False,
                residuals={
                    "nonfinite_count": nonfinite,
                    "unitarity_error": float("inf"),
                    "spectral_modulus_error": float("inf"),
                    "norm_drift": float("inf"),
                },
                thresholds=applied_thresholds,
                warnings=("Non-finite Floquet spectrum or propagator values detected.",),
            )

        warnings: list[str] = []
        if unitarity_err > max_unit:
            warnings.append(
                f"Floquet operator unitarity error {unitarity_err:.2e} exceeds {max_unit:.2e}"
            )
        if spectral_mod_err > max_spec:
            warnings.append(
                f"Floquet eigenvalue modulus error {spectral_mod_err:.2e} exceeds {max_spec:.2e}"
            )
        if norm_drift > max_norm:
            warnings.append(f"Stroboscopic norm drift {norm_drift:.2e} exceeds {max_norm:.2e}")

        return AuditReport(
            passed=len(warnings) == 0,
            residuals={
                "nonfinite_count": 0.0,
                "unitarity_error": unitarity_err,
                "spectral_modulus_error": spectral_mod_err,
                "norm_drift": norm_drift,
            },
            thresholds=applied_thresholds,
            warnings=tuple(warnings),
        )


class FloquetBandwidthObservable:
    """Floquet quasienergy bandwidth W = max(eps) - min(eps)."""

    name = "quantum.floquet_bandwidth"
    domain = "quantum"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        del params
        bw = float(result.data["floquet_bandwidth"])
        if not math.isfinite(bw):
            raise ValueError("floquet_bandwidth must be finite")
        return ObservableValue(
            name=self.name,
            value=bw,
            stderr=0.0,
            units="energy",
            latex_macro=r"\FloquetBandwidth",
        )


class FloquetReturnProbObservable:
    """Time-averaged stroboscopic return probability P_0(mT) at the initial site."""

    name = "quantum.floquet_return_prob"
    domain = "quantum"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        del params
        series = np.asarray(result.data["return_prob_series"], dtype=np.float64)[1:]
        if series.size < 1 or not np.all(np.isfinite(series)):
            raise ValueError("return_prob_series must contain finite stroboscopic samples")
        mean = float(np.mean(series))
        stderr = float(np.std(series, ddof=1) / math.sqrt(series.size)) if series.size > 1 else 0.0
        return ObservableValue(
            name=self.name,
            value=mean,
            stderr=stderr,
            units="dimensionless",
            latex_macro=r"\FloquetReturnProb",
        )


class FloquetMeanIPRObservable:
    """Time-averaged stroboscopic Inverse Participation Ratio IPR = sum_j |psi_j(mT)|^4."""

    name = "quantum.floquet_mean_ipr"
    domain = "quantum"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        del params
        series = np.asarray(result.data["ipr_series"], dtype=np.float64)[1:]
        if series.size < 1 or not np.all(np.isfinite(series)):
            raise ValueError("ipr_series must contain finite stroboscopic samples")
        mean = float(np.mean(series))
        stderr = float(np.std(series, ddof=1) / math.sqrt(series.size)) if series.size > 1 else 0.0
        return ObservableValue(
            name=self.name,
            value=mean,
            stderr=stderr,
            units="dimensionless",
            latex_macro=r"\FloquetIPR",
        )
