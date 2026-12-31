"""1D open-boundary Totally Asymmetric Simple Exclusion Process (TASEP) solver.

Implements exact uniformized continuous-time random-sequential open-boundary TASEP
vectorized across independent replicas, alongside the exact finite-size Derrida-Evans-
Hakim-Pasquier (DEHP 1993) Matrix Product Ansatz (MPA) analytical solution for arbitrary
lattice length L and boundary rates (alpha, beta).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult


def dehp_thermodynamic_phase(alpha: float, beta: float) -> tuple[str, float, float]:
    """Return exact thermodynamic-limit (phase_name, J_inf, rho_bulk_inf) for open 1D TASEP."""
    if alpha >= 0.5 and beta >= 0.5:
        return ("MC", 0.25, 0.5)
    if abs(alpha - beta) < 1e-12 and alpha < 0.5:
        return ("shock", alpha * (1.0 - alpha), 0.5)
    if alpha < beta and alpha < 0.5:
        return ("LD", alpha * (1.0 - alpha), alpha)
    return ("HD", beta * (1.0 - beta), 1.0 - beta)


def dehp_exact_finite_size(L: int, alpha: float, beta: float) -> tuple[float, np.ndarray]:
    """Exact finite-L DEHP Matrix Product Ansatz current and site density profile.

    Uses the normal-ordered D^q basis of the DEHP algebra D E = D + E with boundary
    eigenrelations <W| E = (1/alpha) <W| and D |V> = (1/beta) |V>. For a chain of
    length L, the exact state space has dimension L + 1 with zero truncation error for
    any positive (alpha, beta). Rescales vectors at every step in log-space to avoid
    floating-point overflow for large L.
    """
    if L < 1:
        raise ValueError(f"Lattice length L must be >= 1, got {L}")
    if alpha <= 0.0 or beta <= 0.0:
        raise ValueError(f"Boundary rates alpha, beta must be > 0, got ({alpha}, {beta})")

    a = 1.0 / float(alpha)
    b = 1.0 / float(beta)
    dim = L + 1

    def _step_c_left(c: np.ndarray) -> np.ndarray:
        out = np.zeros_like(c)
        out[1:] += c[:-1]
        suffix = np.cumsum(c[::-1])[::-1]
        out[0] += a * suffix[0]
        out[1:] += suffix[1:]
        return out

    def _step_c_right(v: np.ndarray) -> np.ndarray:
        out = np.zeros_like(v)
        out[:-1] += v[1:]
        prefix = np.cumsum(v)
        out += a * v[0]
        out[1:] += prefix[1:] - v[0]
        return out

    def _step_d_right(v: np.ndarray) -> np.ndarray:
        out = np.zeros_like(v)
        out[:-1] = v[1:]
        return out

    c0 = np.zeros(dim, dtype=np.float64)
    c0[0] = 1.0
    left_vecs = [c0]
    left_logs = [0.0]
    for _ in range(L):
        nxt = _step_c_left(left_vecs[-1])
        scale = float(np.max(np.abs(nxt)))
        left_vecs.append(nxt / scale)
        left_logs.append(left_logs[-1] + float(np.log(scale)))

    q = np.arange(dim, dtype=np.float64)
    log_v0 = q * float(np.log(b))
    v0_shift = float(np.max(log_v0))
    v0 = np.exp(log_v0 - v0_shift)
    right_vecs = [v0]
    right_logs = [v0_shift]
    for _ in range(L):
        nxt = _step_c_right(right_vecs[-1])
        scale = float(np.max(np.abs(nxt)))
        right_vecs.append(nxt / scale)
        right_logs.append(right_logs[-1] + float(np.log(scale)))

    log_zL = float(np.log(float(np.dot(left_vecs[L], right_vecs[0])))) + left_logs[L] + right_logs[0]
    log_zLm1 = (
        float(np.log(float(np.dot(left_vecs[L - 1], right_vecs[0]))))
        + left_logs[L - 1]
        + right_logs[0]
    )
    j_exact = float(np.exp(log_zLm1 - log_zL))

    rho = np.zeros(L, dtype=np.float64)
    for i in range(L):
        num = float(np.dot(left_vecs[i], _step_d_right(right_vecs[L - 1 - i])))
        rho[i] = float(
            np.exp(float(np.log(num)) + left_logs[i] + right_logs[L - 1 - i] - log_zL)
        )
    return j_exact, rho


class TASEP1DSolver:
    """Vectorized random-sequential open-boundary 1D TASEP solver with DEHP audits."""

    name = "statphys.tasep_1d"
    domain = "statphys"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        alpha = float(physics_cfg.get("alpha", -1.0))
        beta = float(physics_cfg.get("beta", -1.0))
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must lie in (0, 1], got {alpha}")
        if not (0.0 < beta <= 1.0):
            raise ValueError(f"beta must lie in (0, 1], got {beta}")

        L = int(grid_cfg.get("L", 0))
        n_replicas = int(grid_cfg.get("n_replicas", 32))
        n_burn = int(grid_cfg.get("n_burn", 0))
        n_measure = int(grid_cfg.get("n_measure", 0))
        if L < 4:
            raise ValueError(f"L must be >= 4, got {L}")
        if n_replicas < 4:
            raise ValueError(f"n_replicas must be >= 4, got {n_replicas}")
        if n_burn < 20:
            raise ValueError(f"n_burn must be >= 20, got {n_burn}")
        if n_measure < 50:
            raise ValueError(f"n_measure must be >= 50, got {n_measure}")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
    ) -> SimulationResult:
        self.validate_config(physics_cfg, grid_cfg)
        alpha = float(physics_cfg["alpha"])
        beta = float(physics_cfg["beta"])
        L = int(grid_cfg["L"])
        n_replicas = int(grid_cfg.get("n_replicas", 32))
        n_burn = int(grid_cfg["n_burn"])
        n_measure = int(grid_cfg["n_measure"])
        kymograph_steps = min(int(grid_cfg.get("kymograph_steps", 120)), n_measure)

        rng = np.random.default_rng(int(seed))
        phase_name, j_thermo, rho_bulk_thermo = dehp_thermodynamic_phase(alpha, beta)
        j_exact, rho_exact = dehp_exact_finite_size(L, alpha, beta)

        # Initialize replicas close to bulk density for faster burn-in while keeping randomness
        init_p = float(np.clip(rho_bulk_thermo, 0.1, 0.9))
        occ = (rng.random((n_replicas, L)) < init_p).astype(np.int8)
        rep_idx = np.arange(n_replicas)

        n_channels = L + 1

        def _sweep_mcs(record_jumps: np.ndarray | None) -> None:
            ks = rng.integers(0, n_channels, size=(n_channels, n_replicas))
            us = rng.random((n_channels, n_replicas))
            for step in range(n_channels):
                k = ks[step]
                u = us[step]

                # Channel 0: left-boundary injection with rate alpha
                m_in = (k == 0) & (occ[:, 0] == 0) & (u < alpha)
                if np.any(m_in):
                    occ[m_in, 0] = 1
                    if record_jumps is not None:
                        record_jumps[m_in, 0] += 1

                # Channels 1..L-1: bulk hop from site k-1 to site k with rate 1
                m_bulk = (k >= 1) & (k < L)
                if np.any(m_bulk):
                    r_b = rep_idx[m_bulk]
                    c_b = k[m_bulk]
                    can_hop = (occ[r_b, c_b - 1] == 1) & (occ[r_b, c_b] == 0)
                    if np.any(can_hop):
                        r_h = r_b[can_hop]
                        c_h = c_b[can_hop]
                        occ[r_h, c_h - 1] = 0
                        occ[r_h, c_h] = 1
                        if record_jumps is not None:
                            record_jumps[r_h, c_h] += 1

                # Channel L: right-boundary extraction with rate beta
                m_out = (k == L) & (occ[:, L - 1] == 1) & (u < beta)
                if np.any(m_out):
                    occ[m_out, L - 1] = 0
                    if record_jumps is not None:
                        record_jumps[m_out, L] += 1

        for _ in range(n_burn):
            _sweep_mcs(None)

        bond_jumps = np.zeros((n_replicas, n_channels), dtype=np.int64)
        site_sums = np.zeros((n_replicas, L), dtype=np.float64)
        kymograph = np.zeros((kymograph_steps, L), dtype=np.int8)

        for m in range(n_measure):
            _sweep_mcs(bond_jumps)
            site_sums += occ
            if m < kymograph_steps:
                kymograph[m] = occ[0]

        exclusion_violation = float(
            max(0, int(np.max(occ - 1)), int(np.max(-occ)))
        )

        # Per-replica bond currents (jumps per MCS) and site density profiles
        replica_bond_currents = bond_jumps.astype(np.float64) / float(n_measure)
        replica_mean_current = np.mean(replica_bond_currents, axis=1)
        bond_current_mean = np.mean(replica_bond_currents, axis=0)
        bond_current_stderr = np.std(replica_bond_currents, axis=0, ddof=1) / np.sqrt(n_replicas)

        replica_density_profiles = site_sums / float(n_measure)
        density_profile_mean = np.mean(replica_density_profiles, axis=0)
        density_profile_stderr = np.std(replica_density_profiles, axis=0, ddof=1) / np.sqrt(
            n_replicas
        )

        j_mean = float(np.mean(replica_mean_current))
        j_stderr = float(np.std(replica_mean_current, ddof=1) / np.sqrt(n_replicas))

        lo = max(1, L // 3)
        hi = max(lo + 1, (2 * L) // 3)
        replica_bulk_rho = np.mean(replica_density_profiles[:, lo:hi], axis=1)
        bulk_rho_mean = float(np.mean(replica_bulk_rho))
        bulk_rho_stderr = float(np.std(replica_bulk_rho, ddof=1) / np.sqrt(n_replicas))

        x_norm = np.linspace(0.0, 1.0, L)
        x_int = x_norm[1:-1] if L > 4 else x_norm
        x_centered = x_int - np.mean(x_int)
        denom = float(np.dot(x_centered, x_centered))
        prof_int = replica_density_profiles[:, 1:-1] if L > 4 else replica_density_profiles
        replica_slopes = (prof_int - np.mean(prof_int, axis=1, keepdims=True)) @ x_centered / denom
        grad_mean = float(np.mean(replica_slopes))
        grad_stderr = float(np.std(replica_slopes, ddof=1) / np.sqrt(n_replicas))

        data: dict[str, Any] = {
            "alpha": np.asarray(alpha, dtype=np.float64),
            "beta": np.asarray(beta, dtype=np.float64),
            "L": np.asarray(L, dtype=np.int64),
            "n_replicas": np.asarray(n_replicas, dtype=np.int64),
            "n_burn": np.asarray(n_burn, dtype=np.int64),
            "n_measure": np.asarray(n_measure, dtype=np.int64),
            "x_norm": x_norm,
            "density_profile": density_profile_mean,
            "density_profile_stderr": density_profile_stderr,
            "exact_density_profile": rho_exact,
            "bond_current_profile": bond_current_mean,
            "bond_current_stderr": bond_current_stderr,
            "kymograph": kymograph,
            "current_mean": np.asarray(j_mean, dtype=np.float64),
            "current_stderr": np.asarray(j_stderr, dtype=np.float64),
            "exact_current": np.asarray(j_exact, dtype=np.float64),
            "thermo_current": np.asarray(j_thermo, dtype=np.float64),
            "bulk_density_mean": np.asarray(bulk_rho_mean, dtype=np.float64),
            "bulk_density_stderr": np.asarray(bulk_rho_stderr, dtype=np.float64),
            "thermo_bulk_density": np.asarray(rho_bulk_thermo, dtype=np.float64),
            "density_gradient_mean": np.asarray(grad_mean, dtype=np.float64),
            "density_gradient_stderr": np.asarray(grad_stderr, dtype=np.float64),
            "exclusion_violation": np.asarray(exclusion_violation, dtype=np.float64),
        }
        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data=data,
            metadata={
                "solver": self.name,
                "phase": phase_name,
                "alpha": alpha,
                "beta": beta,
                "L": L,
                "seed": int(seed),
            },
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        bond_j = np.asarray(result.data["bond_current_profile"], dtype=np.float64)
        j_mean = float(result.data["current_mean"])
        j_exact = float(result.data["exact_current"])
        excl_viol = float(result.data["exclusion_violation"])

        denom = max(abs(j_mean), 1e-6)
        current_continuity_error = float(np.max(np.abs(bond_j - j_mean)) / denom)
        boundary_current_balance = float(abs(float(bond_j[0]) - float(bond_j[-1])) / denom)
        dehp_current_rel_error = float(abs(j_mean - j_exact) / max(abs(j_exact), 1e-6))

        residuals = {
            "exclusion_violation": excl_viol,
            "current_continuity_error": current_continuity_error,
            "boundary_current_balance": boundary_current_balance,
            "dehp_current_rel_error": dehp_current_rel_error,
        }
        warnings: list[str] = []
        passed = True
        for key, max_allowed in thresholds.items():
            if key not in residuals:
                continue
            if residuals[key] > float(max_allowed):
                passed = False
                warnings.append(
                    f"{key}={residuals[key]:.4e} exceeded threshold {float(max_allowed):.4e}"
                )

        return AuditReport(
            passed=passed,
            residuals=residuals,
            thresholds=dict(thresholds),
            warnings=tuple(warnings),
        )


class TASEPCurrentObservable:
    """Steady-state particle current J (particles per unit time) with replica stderr."""

    name = "statphys.tasep_current"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        return ObservableValue(
            name=self.name,
            value=float(result.data["current_mean"]),
            stderr=float(result.data["current_stderr"]),
            units="particles/t",
            latex_macro="TASEPCurrent",
        )


class TASEPBulkDensityObservable:
    """Middle-third bulk site occupancy density rho_bulk with replica stderr."""

    name = "statphys.tasep_bulk_density"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        return ObservableValue(
            name=self.name,
            value=float(result.data["bulk_density_mean"]),
            stderr=float(result.data["bulk_density_stderr"]),
            units="1",
            latex_macro="TASEPBulkDensity",
        )


class TASEPDensityGradientObservable:
    """Bulk linear density slope d(rho)/d(x/L) separating flat phases from shock coexistence."""

    name = "statphys.tasep_density_gradient"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        return ObservableValue(
            name=self.name,
            value=float(result.data["density_gradient_mean"]),
            stderr=float(result.data["density_gradient_stderr"]),
            units="1",
            latex_macro="TASEPDensityGrad",
        )
