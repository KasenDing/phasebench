"""1D finite-time double-well Landauer bit erasure stochastic thermodynamics solver.

Implements an overdamped Brownian particle in a time-dependent symmetric quartic
double-well potential undergoing a cyclic three-stage erasure protocol
(Berut et al. 2012, Nature 483, 187; Proesmans, Ehrich & Bechhoefer 2020,
Phys. Rev. Lett. 125, 100602; DOI: 10.1103/PhysRevLett.125.100602):

    U(x, t) = E_b [x^4 - 2 lambda_b(t) x^2 + lambda_b(t)^2] - A_tilt lambda_f(t) x,
    gamma dx/dt = -dU/dx + sqrt(2 gamma k_B T) xi(t).

Protocol schedule (s = t / tau in [0, 1], cyclic U(x, tau) = U(x, 0) = E_b (x^2 - 1)^2):
  1. s in [0, 1/3]  : Lower central barrier (lambda_b: 1 -> 0) while tilting right (lambda_f: 0 -> 1).
  2. s in [1/3, 2/3]: Restore barrier (lambda_b: 0 -> 1) at full tilt (lambda_f = 1), trapping bit in x > 0.
  3. s in [2/3, 1]  : Remove tilt (lambda_f: 1 -> 0) at full barrier (lambda_b = 1).

Exact analytical benchmarks & physical invariant audits:
  1. Exact discrete First Law identity: <Delta U> = <W> + <Q> to machine precision.
  2. Initial equilibrium symmetry: P(x_0 > 0) = 0.5 within statistical tolerance.
  3. Generalized Landauer Second Law bound for finite erasure fidelity p_R = P(x(tau) > 0):
         <W> >= W_Landauer(p_R) = k_B T [ln 2 + p_R ln p_R + (1 - p_R) ln(1 - p_R)].
  4. Finite-time excess dissipation Sigma_ex(tau) = <W> - W_Landauer(p_R) >= 0 scaling as O(1/tau).
  5. Finite trajectory & work statistics audit (zero NaN/Inf).
"""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult

LN2: float = math.log(2.0)


def exact_landauer_bound(fidelity: float, kbt: float = 1.0) -> float:
    """Generalized Landauer lower bound W_L(p_R) = k_B T [ln 2 - H(p_R)] for erasure fidelity p_R."""
    p = min(max(float(fidelity), 0.0), 1.0)
    if p <= 1e-15 or p >= 1.0 - 1e-15:
        return float(kbt * LN2)
    h_final = -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))
    return float(kbt * max(0.0, LN2 - h_final))


def landauer_protocol_schedule(s: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate smooth C^1 cyclic erasure schedule (lambda_b(s), lambda_f(s)) for s in [0, 1]."""
    s_arr = np.asarray(s, dtype=np.float64)
    lam_b = np.ones_like(s_arr)
    lam_f = np.zeros_like(s_arr)

    m1 = s_arr < (1.0 / 3.0)
    m2 = (s_arr >= (1.0 / 3.0)) & (s_arr < (2.0 / 3.0))
    m3 = s_arr >= (2.0 / 3.0)

    lam_b[m1] = 0.5 * (1.0 + np.cos(3.0 * math.pi * s_arr[m1]))
    lam_f[m1] = 0.5 * (1.0 - np.cos(3.0 * math.pi * s_arr[m1]))

    lam_b[m2] = 0.5 * (1.0 - np.cos(3.0 * math.pi * (s_arr[m2] - 1.0 / 3.0)))
    lam_f[m2] = 1.0

    lam_b[m3] = 1.0
    lam_f[m3] = 0.5 * (1.0 + np.cos(3.0 * math.pi * (s_arr[m3] - 2.0 / 3.0)))

    return lam_b, lam_f


def double_well_potential(
    x: np.ndarray,
    lam_b: float,
    lam_f: float,
    e_barrier: float,
    a_tilt: float,
) -> np.ndarray:
    """Evaluate U(x; lam_b, lam_f) = E_b (x^2 - lam_b)^2 - A_tilt lam_f x."""
    diff = x * x - lam_b
    return (e_barrier * diff * diff - a_tilt * lam_f * x).astype(np.float64)


def double_well_force(
    x: np.ndarray,
    lam_b: float,
    lam_f: float,
    e_barrier: float,
    a_tilt: float,
) -> np.ndarray:
    """Evaluate -dU/dx = -4 E_b x (x^2 - lam_b) + A_tilt lam_f."""
    return (-4.0 * e_barrier * x * (x * x - lam_b) + a_tilt * lam_f).astype(np.float64)


def sample_equilibrium_double_well(
    n_samples: int,
    e_barrier: float,
    kbt: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw exact inverse-CDF samples from P_eq(x) propto exp(-E_b (x^2 - 1)^2 / k_B T)."""
    x_grid = np.linspace(-2.5, 2.5, 4001, dtype=np.float64)
    u_grid = double_well_potential(x_grid, lam_b=1.0, lam_f=0.0, e_barrier=e_barrier, a_tilt=0.0)
    log_w = -(u_grid - float(np.min(u_grid))) / kbt
    pdf = np.exp(log_w)
    cdf = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]))
    cdf = np.concatenate([[0.0], cdf / float(cdf[-1])])
    u = rng.random(n_samples, dtype=np.float64)
    return np.interp(u, cdf, x_grid).astype(np.float64)


class LandauerErasure1DSolver:
    """1D overdamped Brownian finite-time Landauer bit erasure solver."""

    name = "thermo.landauer_erasure_1d"
    domain = "thermo"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        e_barrier = float(physics_cfg.get("E_barrier", 6.0))
        a_tilt = float(physics_cfg.get("A_tilt", 4.0))
        kbt = float(physics_cfg.get("kT", 1.0))
        gamma = float(physics_cfg.get("gamma", 1.0))
        tau = float(physics_cfg.get("tau", 8.0))
        if e_barrier <= 0.0:
            raise ValueError("Barrier height E_barrier must be positive")
        if a_tilt <= 0.0:
            raise ValueError("Tilt amplitude A_tilt must be positive")
        if kbt <= 0.0:
            raise ValueError("Thermal energy kT must be positive")
        if gamma <= 0.0:
            raise ValueError("Friction gamma must be positive")
        if tau <= 0.0:
            raise ValueError("Protocol duration tau must be positive")

        n_steps = int(grid_cfg.get("n_steps", 600))
        n_traj = int(grid_cfg.get("n_trajectories", 1000))
        if n_steps < 60:
            raise ValueError("n_steps must be >= 60")
        if n_traj < 100:
            raise ValueError("n_trajectories must be >= 100")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, int, dict[str, Any]], None] | None = None,
    ) -> SimulationResult:
        self.validate_config(physics_cfg, grid_cfg)

        e_barrier = float(physics_cfg.get("E_barrier", 6.0))
        a_tilt = float(physics_cfg.get("A_tilt", 4.0))
        kbt = float(physics_cfg.get("kT", 1.0))
        gamma = float(physics_cfg.get("gamma", 1.0))
        tau = float(physics_cfg.get("tau", 8.0))

        n_steps = int(grid_cfg.get("n_steps", 600))
        n_traj = int(grid_cfg.get("n_trajectories", 1000))
        dt = tau / float(n_steps)
        # Enforce stability for the stiff quartic drift via automatic CFL sub-stepping
        dt_max = 0.004 * gamma / max(e_barrier / 6.0, 1.0)
        n_sub = max(1, int(math.ceil(dt / dt_max)))
        dt_sub = dt / float(n_sub)
        noise_scale = math.sqrt(2.0 * kbt * dt_sub / gamma)

        rng = np.random.default_rng(int(seed))

        if on_step is not None:
            on_step(1, 3, {"stage": "equilibrium_init"})

        x0 = sample_equilibrium_double_well(
            n_samples=n_traj, e_barrier=e_barrier, kbt=kbt, rng=rng
        )
        init_right_frac = float(np.mean(x0 > 0.0))

        s_grid = np.linspace(0.0, 1.0, n_steps + 1, dtype=np.float64)
        lam_b_seq, lam_f_seq = landauer_protocol_schedule(s_grid)

        x = x0.copy()
        u_init = double_well_potential(
            x, lam_b=float(lam_b_seq[0]), lam_f=float(lam_f_seq[0]), e_barrier=e_barrier, a_tilt=a_tilt
        )
        work = np.zeros(n_traj, dtype=np.float64)
        heat = np.zeros(n_traj, dtype=np.float64)

        # Track coarse cumulative mean work and right-well fraction along protocol
        n_track = 41
        track_indices = np.linspace(0, n_steps, n_track, dtype=int)
        track_set = {int(idx): pos for pos, idx in enumerate(track_indices)}
        track_s = np.empty(n_track, dtype=np.float64)
        track_work = np.empty(n_track, dtype=np.float64)
        track_right = np.empty(n_track, dtype=np.float64)
        track_s[0] = 0.0
        track_work[0] = 0.0
        track_right[0] = init_right_frac

        if on_step is not None:
            on_step(2, 3, {"stage": "langevin_erasure"})

        for step in range(n_steps):
            lb_curr = float(lam_b_seq[step])
            lf_curr = float(lam_f_seq[step])
            lb_next = float(lam_b_seq[step + 1])
            lf_next = float(lam_f_seq[step + 1])

            # 1. Exact discrete Sekimoto work during parameter update at fixed x
            u_before = double_well_potential(x, lb_curr, lf_curr, e_barrier, a_tilt)
            u_after_proto = double_well_potential(x, lb_next, lf_next, e_barrier, a_tilt)
            work += u_after_proto - u_before

            # 2. Overdamped Langevin thermal evolution via CFL-safe tamed sub-stepping
            x_curr = x
            for _ in range(n_sub):
                force = double_well_force(x_curr, lb_next, lf_next, e_barrier, a_tilt)
                drift = (dt_sub / gamma) * force
                # Tamed Euler-Maruyama prevents rare quartic-tail overflow while preserving exact SDE limit
                drift = drift / (1.0 + 0.05 * np.abs(drift))
                x_curr = x_curr + drift + noise_scale * rng.standard_normal(n_traj)
            u_after_move = double_well_potential(x_curr, lb_next, lf_next, e_barrier, a_tilt)
            heat += u_after_move - u_after_proto
            x = x_curr

            if (step + 1) in track_set:
                pos = track_set[step + 1]
                track_s[pos] = float(s_grid[step + 1])
                track_work[pos] = float(np.mean(work)) / kbt
                track_right[pos] = float(np.mean(x > 0.0))

        u_final = double_well_potential(
            x, lam_b=float(lam_b_seq[-1]), lam_f=float(lam_f_seq[-1]), e_barrier=e_barrier, a_tilt=a_tilt
        )
        delta_u = u_final - u_init
        first_law_err = float(np.max(np.abs(delta_u - (work + heat))))

        work_kbt = work / kbt
        mean_work = float(np.mean(work_kbt))
        mean_work_stderr = float(np.std(work_kbt, ddof=1) / math.sqrt(float(n_traj)))
        fidelity = float(np.mean(x > 0.0))
        fidelity_stderr = math.sqrt(max(fidelity * (1.0 - fidelity), 0.0) / float(n_traj))

        landauer_bound_kbt = exact_landauer_bound(fidelity, kbt=1.0)
        excess_diss = float(mean_work - landauer_bound_kbt)
        # Error propagation dominated by work stderr
        excess_diss_stderr = mean_work_stderr

        # Histograms for publication figure
        x_hist_edges = np.linspace(-2.0, 2.0, 61, dtype=np.float64)
        x0_hist, _ = np.histogram(x0, bins=x_hist_edges, density=True)
        xf_hist, _ = np.histogram(x, bins=x_hist_edges, density=True)
        x_hist_centers = 0.5 * (x_hist_edges[:-1] + x_hist_edges[1:])

        w_lo = float(np.percentile(work_kbt, 1.0))
        w_hi = float(np.percentile(work_kbt, 99.0))
        if w_hi <= w_lo + 1e-6:
            w_lo, w_hi = mean_work - 1.0, mean_work + 1.0
        w_hist_edges = np.linspace(w_lo, w_hi, 36, dtype=np.float64)
        w_hist_density, _ = np.histogram(work_kbt, bins=w_hist_edges, density=True)
        w_hist_centers = 0.5 * (w_hist_edges[:-1] + w_hist_edges[1:])

        # Potential snapshots for Panel (a)
        x_pot = np.linspace(-1.85, 1.85, 200, dtype=np.float64)
        u_stage0 = double_well_potential(x_pot, 1.0, 0.0, e_barrier, a_tilt) / kbt
        u_stage1 = double_well_potential(x_pot, 0.0, 1.0, e_barrier, a_tilt) / kbt
        u_stage2 = double_well_potential(x_pot, 1.0, 1.0, e_barrier, a_tilt) / kbt

        # Audit metrics
        non_finite = int(np.sum(~np.isfinite(x)) + np.sum(~np.isfinite(work)))
        init_sym_err = abs(init_right_frac - 0.5)
        # Landauer violation: how far <W> falls below W_Landauer(p_R) in units of k_B T
        landauer_violation = float(max(0.0, landauer_bound_kbt - mean_work))

        if on_step is not None:
            on_step(3, 3, {"stage": "complete"})

        arrays: dict[str, np.ndarray] = {
            "x_pot": x_pot,
            "u_stage0": u_stage0,
            "u_stage1": u_stage1,
            "u_stage2": u_stage2,
            "track_s": track_s,
            "track_work": track_work,
            "track_right": track_right,
            "x_hist_centers": x_hist_centers,
            "x_hist_edges": x_hist_edges,
            "x0_hist_density": x0_hist.astype(np.float64),
            "xf_hist_density": xf_hist.astype(np.float64),
            "w_hist_centers": w_hist_centers,
            "w_hist_edges": w_hist_edges,
            "w_hist_density": w_hist_density.astype(np.float64),
            "tau": np.array(tau, dtype=np.float64),
            "E_barrier": np.array(e_barrier, dtype=np.float64),
            "A_tilt": np.array(a_tilt, dtype=np.float64),
            "kT": np.array(kbt, dtype=np.float64),
            "gamma": np.array(gamma, dtype=np.float64),
            "mean_work": np.array(mean_work, dtype=np.float64),
            "mean_work_stderr": np.array(mean_work_stderr, dtype=np.float64),
            "fidelity": np.array(fidelity, dtype=np.float64),
            "fidelity_stderr": np.array(fidelity_stderr, dtype=np.float64),
            "landauer_bound": np.array(landauer_bound_kbt, dtype=np.float64),
            "excess_dissipation": np.array(excess_diss, dtype=np.float64),
            "excess_dissipation_stderr": np.array(excess_diss_stderr, dtype=np.float64),
        }

        metadata: dict[str, Any] = {
            "solver": self.name,
            "E_barrier": e_barrier,
            "A_tilt": a_tilt,
            "kT": kbt,
            "gamma": gamma,
            "tau": tau,
            "n_steps": n_steps,
            "n_trajectories": n_traj,
            "dt": dt,
            "init_right_frac": init_right_frac,
            "mean_work": mean_work,
            "mean_work_stderr": mean_work_stderr,
            "fidelity": fidelity,
            "fidelity_stderr": fidelity_stderr,
            "landauer_bound": landauer_bound_kbt,
            "excess_dissipation": excess_diss,
            "excess_dissipation_stderr": excess_diss_stderr,
            "first_law_err": first_law_err,
            "init_symmetry_err": init_sym_err,
            "landauer_violation": landauer_violation,
            "non_finite_count": float(non_finite),
        }
        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data=arrays,
            metadata=metadata,
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        meta = result.metadata
        fl_err = float(meta["first_law_err"])
        sym_err = float(meta["init_symmetry_err"])
        lan_viol = float(meta["landauer_violation"])
        nf_cnt = float(meta["non_finite_count"])
        w_se = float(meta["mean_work_stderr"])

        max_fl = float(thresholds.get("max_first_law_err", 1e-11))
        max_sym = float(thresholds.get("max_init_symmetry_err", 0.08))
        # Allow up to 3.5 sigma statistical margin below the Landauer bound
        max_lan = float(thresholds.get("max_landauer_violation", max(0.03, 3.5 * w_se)))
        max_nf = float(thresholds.get("max_non_finite_count", 0.0))

        warnings: list[str] = []
        if fl_err > max_fl:
            warnings.append(f"Discrete First Law error {fl_err:.3e} exceeds {max_fl:.3e}")
        if sym_err > max_sym:
            warnings.append(f"Initial well symmetry error {sym_err:.3e} exceeds {max_sym:.3e}")
        if lan_viol > max_lan:
            warnings.append(
                f"Mean work violates generalized Landauer bound by {lan_viol:.3e} (> {max_lan:.3e})"
            )
        if nf_cnt > max_nf:
            warnings.append(f"Non-finite values detected: {nf_cnt:.0f}")

        return AuditReport(
            passed=len(warnings) == 0,
            residuals={
                "first_law_err": fl_err,
                "init_symmetry_err": sym_err,
                "landauer_violation": lan_viol,
                "non_finite_count": nf_cnt,
            },
            thresholds={
                "max_first_law_err": max_fl,
                "max_init_symmetry_err": max_sym,
                "max_landauer_violation": max_lan,
                "max_non_finite_count": max_nf,
            },
            warnings=warnings,
        )


class LandauerMeanWorkObservable:
    """Mean bit erasure work <W> / (k_B T) along the cyclic double-well protocol."""

    name = "thermo.landauer_mean_work"
    units = "k_B T"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        del kwargs
        return ObservableValue(
            name=self.name,
            value=float(result.metadata["mean_work"]),
            stderr=float(result.metadata["mean_work_stderr"]),
            units=self.units,
            latex_macro=r"\LandauerMeanWork",
        )


class LandauerErasureFidelityObservable:
    """Final bit erasure fidelity p_R = P(x(tau) > 0) in the target logical well."""

    name = "thermo.landauer_erasure_fidelity"
    units = "dimensionless"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        del kwargs
        return ObservableValue(
            name=self.name,
            value=float(result.metadata["fidelity"]),
            stderr=float(result.metadata["fidelity_stderr"]),
            units=self.units,
            latex_macro=r"\LandauerErasureFidelity",
        )


class LandauerExcessDissipationObservable:
    """Irreversible finite-time excess dissipation Sigma_ex = (<W> - W_Landauer) / (k_B T)."""

    name = "thermo.landauer_excess_dissipation"
    units = "k_B T"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        del kwargs
        return ObservableValue(
            name=self.name,
            value=float(result.metadata["excess_dissipation"]),
            stderr=float(result.metadata["excess_dissipation_stderr"]),
            units=self.units,
            latex_macro=r"\LandauerExcessDissipation",
        )
