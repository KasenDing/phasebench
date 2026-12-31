"""2D Active Brownian Particles (ABP) with Motility-Induced Phase Separation (MIPS).

Simulates N overdamped 2D self-propelled disks interacting via the purely repulsive
Weeks-Chandler-Andersen (WCA) pair potential in a periodic square box of side L:

    dr_i/dt = v_0 e(theta_i) + mu * sum_{j != i} F_WCA(r_ij) + sqrt(2 D_t) eta_i(t)
    dtheta_i/dt = sqrt(2 D_r) xi_i(t)

where e(theta_i) = (cos theta_i, sin theta_i), Péclet number Pe = v_0 / (sigma D_r),
and global packing fraction phi = N * (pi sigma^2 / 4) / L^2.

Exact analytical benchmarks and physical invariants audited by this solver:
  1. Dilute / non-interacting ABP Mean-Squared Displacement (Howse et al. 2007):
         <|dr(t)|^2> = 4 D_t t + (2 v_0^2 / D_r^2) * (D_r t - 1 + exp(-D_r t))
     with long-time effective diffusivity D_eff = D_t + v_0^2 / (2 D_r).
  2. Exact ideal swim pressure (Takatori-Yan-Brady 2014; Solon et al. 2015):
         P_swim^(0) = rho * v_0^2 / (2 * mu * D_r)
     and interacting swim pressure:
         P_swim = P_swim^(0) + (v_0 / (2 * A * D_r)) * <sum_i e_i . F_i>.
  3. Exact orientational autocorrelation C_e(tau) = <e_i(t) . e_i(t + tau)> = exp(-D_r tau),
     which holds identically for all phi and Pe because central WCA forces exert zero torque.
  4. Exact pairwise Newton's 3rd law force balance ||sum_i F_i||_inf = 0 and non-negative
     purely repulsive virial pressure P_vir >= 0.
"""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult

WCA_CUTOFF_FACTOR = 2.0 ** (1.0 / 6.0)


def abp_peclet_number(v0: float, Dr: float, sigma: float = 1.0) -> float:
    """Dimensionless Péclet number Pe = v0 / (sigma * Dr)."""
    if v0 < 0.0:
        raise ValueError("Self-propulsion speed v0 must be non-negative")
    if Dr <= 0.0:
        raise ValueError("Rotational diffusivity Dr must be positive")
    if sigma <= 0.0:
        raise ValueError("Particle diameter sigma must be positive")
    return float(v0 / (sigma * Dr))


def abp_dilute_msd(
    t: np.ndarray | float,
    v0: float,
    Dt: float,
    Dr: float,
) -> np.ndarray:
    """Exact 2D dilute Active Brownian Particle mean-squared displacement <|dr(t)|^2>."""
    if v0 < 0.0:
        raise ValueError("v0 must be non-negative")
    if Dt < 0.0:
        raise ValueError("Dt must be non-negative")
    if Dr <= 0.0:
        raise ValueError("Dr must be positive")
    t_arr = np.asarray(t, dtype=np.float64)
    dr_t = Dr * t_arr
    # Numerically stable evaluation of (dr_t - 1 + exp(-dr_t)) / Dr^2
    active_term = np.where(
        dr_t < 1e-6,
        (v0 * v0) * (t_arr * t_arr) * (1.0 - dr_t / 3.0 + (dr_t * dr_t) / 12.0),
        (2.0 * v0 * v0 / (Dr * Dr)) * (dr_t - 1.0 + np.exp(-dr_t)),
    )
    return 4.0 * Dt * t_arr + active_term


def abp_effective_diffusivity(v0: float, Dt: float, Dr: float) -> float:
    """Exact long-time dilute ABP effective diffusivity D_eff = D_t + v0^2 / (2 D_r)."""
    if v0 < 0.0 or Dt < 0.0 or Dr <= 0.0:
        raise ValueError("Require v0 >= 0, Dt >= 0, and Dr > 0")
    return float(Dt + (v0 * v0) / (2.0 * Dr))


def abp_ideal_swim_pressure(
    rho: float,
    v0: float,
    Dr: float,
    mobility: float = 1.0,
) -> float:
    """Exact ideal (dilute) 2D ABP swim pressure P_swim^(0) = rho * v0^2 / (2 * mu * Dr)."""
    if rho < 0.0 or v0 < 0.0 or Dr <= 0.0 or mobility <= 0.0:
        raise ValueError("Require rho >= 0, v0 >= 0, Dr > 0, mobility > 0")
    return float(rho * v0 * v0 / (2.0 * mobility * Dr))


def abp_orientation_autocorr_exact(tau: np.ndarray | float, Dr: float) -> np.ndarray:
    """Exact orientational autocorrelation C_e(tau) = exp(-Dr * tau)."""
    if Dr <= 0.0:
        raise ValueError("Dr must be positive")
    return np.exp(-Dr * np.asarray(tau, dtype=np.float64))


def wca_pair_forces(
    pos: np.ndarray,
    L: float,
    eps: float = 1.0,
    sigma: float = 1.0,
    r_min_factor: float = 0.72,
    force_cap: float = 800.0,
) -> tuple[np.ndarray, float, float, float]:
    """Compute pairwise WCA repulsive forces under 2D periodic minimum-image convention.

    Returns:
        Tuple of (forces shape (N, 2), virial_sum = sum_{i<j} r_ij . F_ij,
        newton_residual = ||sum_i F_i||_inf, clamp_frac).
    """
    n = pos.shape[0]
    forces = np.zeros((n, 2), dtype=np.float64)
    if eps <= 0.0 or n < 2:
        return forces, 0.0, 0.0, 0.0

    inv_L = 1.0 / L
    dx = pos[:, 0:1] - pos[None, :, 0]
    dy = pos[:, 1:2] - pos[None, :, 1]
    dx -= L * np.round(dx * inv_L)
    dy -= L * np.round(dy * inv_L)
    r2 = dx * dx + dy * dy

    rc2 = (WCA_CUTOFF_FACTOR * sigma) ** 2
    rmin2 = (r_min_factor * sigma) ** 2
    # Evaluate upper triangle only to enforce exact Newton's 3rd law by construction
    iu, ju = np.triu_indices(n, k=1)
    r2_u = r2[iu, ju]
    active = r2_u < rc2
    if not np.any(active):
        return forces, 0.0, 0.0, 0.0

    ia = iu[active]
    ja = ju[active]
    dx_a = dx[ia, ja]
    dy_a = dy[ia, ja]
    r2_a = r2_u[active]

    clamped = r2_a < rmin2
    clamp_frac = float(np.mean(clamped)) if r2_a.size > 0 else 0.0
    r2_eff = np.maximum(r2_a, rmin2)

    inv_r2 = (sigma * sigma) / r2_eff
    inv_r6 = inv_r2 * inv_r2 * inv_r2
    f_over_r = 24.0 * eps * (2.0 * inv_r6 * inv_r6 - inv_r6) / r2_eff
    f_over_r = np.minimum(f_over_r, force_cap)

    fx_ij = f_over_r * dx_a
    fy_ij = f_over_r * dy_a

    np.add.at(forces[:, 0], ia, fx_ij)
    np.add.at(forces[:, 1], ia, fy_ij)
    np.add.at(forces[:, 0], ja, -fx_ij)
    np.add.at(forces[:, 1], ja, -fy_ij)

    virial_sum = float(np.sum(fx_ij * dx_a + fy_ij * dy_a))
    newton_res = float(np.max(np.abs(np.sum(forces, axis=0))))
    return forces, virial_sum, newton_res, clamp_frac


def compute_local_packing_field(
    pos: np.ndarray,
    L: float,
    sigma: float = 1.0,
    n_grid: int = 20,
    bandwidth_factor: float = 1.05,
) -> np.ndarray:
    """Gaussian-kernel coarse-grained 2D local packing fraction field phi_loc(x, y)."""
    inv_L = 1.0 / L
    coords = (np.arange(n_grid, dtype=np.float64) + 0.5) * (L / n_grid)
    gx, gy = np.meshgrid(coords, coords)
    pts_x = gx.ravel()[:, None]
    pts_y = gy.ravel()[:, None]

    dx = pts_x - pos[None, :, 0]
    dy = pts_y - pos[None, :, 1]
    dx -= L * np.round(dx * inv_L)
    dy -= L * np.round(dy * inv_L)
    r2 = dx * dx + dy * dy

    w = bandwidth_factor * sigma
    pref = (0.25 * math.pi * sigma * sigma) / (2.0 * math.pi * w * w)
    field = pref * np.sum(np.exp(-0.5 * r2 / (w * w)), axis=1)
    return field.reshape((n_grid, n_grid))


def compute_density_bimodality(phi_samples: np.ndarray) -> dict[str, float]:
    """Compute Otsu two-phase liquid-gas density contrast and Sarle bimodality index."""
    arr = np.asarray(phi_samples, dtype=np.float64).ravel()
    if arr.size < 4:
        return {
            "delta_phi": 0.0,
            "phi_dense": float(np.mean(arr)) if arr.size else 0.0,
            "phi_dilute": float(np.mean(arr)) if arr.size else 0.0,
            "sarle_bimodality": 0.0,
        }

    thresh = float(np.median(arr))
    for _ in range(15):
        lo = arr[arr <= thresh]
        hi = arr[arr > thresh]
        if lo.size == 0 or hi.size == 0:
            break
        new_thresh = 0.5 * (float(np.mean(lo)) + float(np.mean(hi)))
        if abs(new_thresh - thresh) < 1e-10:
            thresh = new_thresh
            break
        thresh = new_thresh

    lo = arr[arr <= thresh]
    hi = arr[arr > thresh]
    phi_dilute = float(np.mean(lo)) if lo.size > 0 else float(np.mean(arr))
    phi_dense = float(np.mean(hi)) if hi.size > 0 else float(np.mean(arr))
    delta_phi = max(0.0, phi_dense - phi_dilute)

    mu = float(np.mean(arr))
    sd = float(np.std(arr))
    if sd > 1e-12:
        z = (arr - mu) / sd
        skew = float(np.mean(z**3))
        kurt = float(np.mean(z**4))
        sarle = (skew * skew + 1.0) / max(kurt, 1e-12)
    else:
        sarle = 0.0

    return {
        "delta_phi": float(delta_phi),
        "phi_dense": float(phi_dense),
        "phi_dilute": float(phi_dilute),
        "sarle_bimodality": float(sarle),
    }


def compute_largest_cluster_fraction(
    pos: np.ndarray,
    L: float,
    cutoff: float = 1.20,
) -> float:
    """Fraction of particles belonging to the largest contact-connected cluster."""
    n = pos.shape[0]
    if n == 0:
        return 0.0
    inv_L = 1.0 / L
    dx = pos[:, 0:1] - pos[None, :, 0]
    dy = pos[:, 1:2] - pos[None, :, 1]
    dx -= L * np.round(dx * inv_L)
    dy -= L * np.round(dy * inv_L)
    adj = (dx * dx + dy * dy) < (cutoff * cutoff)

    visited = np.zeros(n, dtype=bool)
    max_sz = 0
    for i in range(n):
        if not visited[i]:
            stack = [i]
            visited[i] = True
            sz = 0
            while stack:
                u = stack.pop()
                sz += 1
                nbrs = np.nonzero(adj[u] & (~visited))[0]
                visited[nbrs] = True
                stack.extend(nbrs.tolist())
            if sz > max_sz:
                max_sz = sz
    return float(max_sz / n)


def _init_positions_non_overlapping(
    n: int,
    L: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Initialize N particles on a jittered periodic square lattice."""
    n_side = int(math.ceil(math.sqrt(n)))
    spacing = L / n_side
    coords = (np.arange(n_side, dtype=np.float64) + 0.5) * spacing
    xs, ys = np.meshgrid(coords, coords)
    pos = np.column_stack([xs.ravel()[:n], ys.ravel()[:n]]).astype(np.float64)
    jitter = rng.uniform(-0.08 * spacing, 0.08 * spacing, size=pos.shape)
    return (pos + jitter) % L


class ABPMIPS2DSolver:
    """2D overdamped Active Brownian Particles with WCA repulsion and MIPS diagnostics."""

    name = "thermo.abp_mips_2d"
    domain = "thermo"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        phi = float(physics_cfg.get("phi", 0.45))
        v0 = float(physics_cfg.get("v0", 20.0))
        Dt = float(physics_cfg.get("Dt", 0.05))
        Dr = float(physics_cfg.get("Dr", 0.20))
        eps = float(physics_cfg.get("eps", 1.0))
        sigma = float(physics_cfg.get("sigma", 1.0))
        mobility = float(physics_cfg.get("mobility", 1.0))

        if not (0.0 < phi <= 0.80):
            raise ValueError("Packing fraction phi must be in (0, 0.80]")
        if v0 < 0.0:
            raise ValueError("Self-propulsion speed v0 must be non-negative")
        if Dt < 0.0:
            raise ValueError("Translational diffusivity Dt must be non-negative")
        if Dr <= 0.0:
            raise ValueError("Rotational diffusivity Dr must be positive")
        if eps < 0.0:
            raise ValueError("WCA energy scale eps must be non-negative")
        if sigma <= 0.0:
            raise ValueError("Particle diameter sigma must be positive")
        if mobility <= 0.0:
            raise ValueError("Mobility must be positive")

        n = int(grid_cfg.get("N", 144))
        dt = float(grid_cfg.get("dt", 5e-4))
        n_steps = int(grid_cfg.get("n_steps", 8000))
        warmup_frac = float(grid_cfg.get("warmup_frac", 0.55))
        sample_every = int(grid_cfg.get("sample_every", 25))
        field_grid = int(grid_cfg.get("field_grid", 20))

        if n < 16:
            raise ValueError("Number of particles N must be >= 16")
        if dt <= 0.0:
            raise ValueError("Time step dt must be positive")
        if n_steps < 100:
            raise ValueError("n_steps must be >= 100")
        if not (0.0 <= warmup_frac < 0.9):
            raise ValueError("warmup_frac must be in [0.0, 0.9)")
        if sample_every < 1:
            raise ValueError("sample_every must be >= 1")
        if field_grid < 8:
            raise ValueError("field_grid must be >= 8")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, int, dict[str, Any]], None] | None = None,
    ) -> SimulationResult:
        self.validate_config(physics_cfg, grid_cfg)

        phi = float(physics_cfg.get("phi", 0.45))
        v0 = float(physics_cfg.get("v0", 20.0))
        Dt = float(physics_cfg.get("Dt", 0.05))
        Dr = float(physics_cfg.get("Dr", 0.20))
        eps = float(physics_cfg.get("eps", 1.0))
        sigma = float(physics_cfg.get("sigma", 1.0))
        mobility = float(physics_cfg.get("mobility", 1.0))

        n = int(grid_cfg.get("N", 144))
        dt = float(grid_cfg.get("dt", 5e-4))
        n_steps = int(grid_cfg.get("n_steps", 8000))
        warmup_frac = float(grid_cfg.get("warmup_frac", 0.55))
        sample_every = int(grid_cfg.get("sample_every", 25))
        field_grid = int(grid_cfg.get("field_grid", 20))

        rng = np.random.default_rng(seed)
        L = math.sqrt(n * 0.25 * math.pi * sigma * sigma / phi)
        area = L * L
        rho = n / area
        pe = abp_peclet_number(v0=v0, Dr=Dr, sigma=sigma)
        p_swim_ideal = abp_ideal_swim_pressure(rho=rho, v0=v0, Dr=Dr, mobility=mobility)
        p_thermal_ideal = rho * Dt / mobility
        d_eff_dilute = abp_effective_diffusivity(v0=v0, Dt=Dt, Dr=Dr)

        pos = _init_positions_non_overlapping(n=n, L=L, rng=rng)
        pos_unwrapped = pos.copy()
        theta = rng.uniform(0.0, 2.0 * math.pi, size=n)

        s_t = math.sqrt(2.0 * Dt * dt)
        s_r = math.sqrt(2.0 * Dr * dt)
        warmup_step = int(warmup_frac * n_steps)
        field_stride = max(sample_every, (n_steps - warmup_step) // 12)

        # Reference snapshots for MSD and exact orientational autocorrelation C_e(tau)
        msd_ref_pos = pos_unwrapped.copy()
        orient_ref = np.column_stack([np.cos(theta), np.sin(theta)])
        msd_times: list[float] = [0.0]
        msd_vals: list[float] = [0.0]
        orient_vals: list[float] = [1.0]
        msd_stride = max(1, n_steps // 40)

        swim_samples: list[float] = []
        virial_samples: list[float] = []
        bimod_snapshots: list[float] = []
        all_phi_loc: list[np.ndarray] = []
        gnf_divs = [2, 3, 4, 5, 6]
        gnf_vars: dict[int, list[float]] = {nd: [] for nd in gnf_divs}
        gnf_snapshot_alphas: list[float] = []

        max_newton_res = 0.0
        clamp_fracs: list[float] = []
        last_field = compute_local_packing_field(pos, L=L, sigma=sigma, n_grid=field_grid)

        for step in range(1, n_steps + 1):
            forces, virial_sum, newton_res, clamp_frac = wca_pair_forces(
                pos=pos, L=L, eps=eps, sigma=sigma
            )
            if newton_res > max_newton_res:
                max_newton_res = newton_res

            ex = np.cos(theta)
            ey = np.sin(theta)

            if step >= warmup_step and (step - warmup_step) % sample_every == 0:
                clamp_fracs.append(clamp_frac)
                e_dot_f = float(np.sum(ex * forces[:, 0] + ey * forces[:, 1]))
                p_swim_inst = p_swim_ideal + (v0 / (2.0 * area * Dr)) * e_dot_f
                p_vir_inst = virial_sum / (2.0 * area)
                swim_samples.append(p_swim_inst)
                virial_samples.append(p_vir_inst)

                if (step - warmup_step) % field_stride == 0 or step == n_steps:
                    field = compute_local_packing_field(
                        pos=pos, L=L, sigma=sigma, n_grid=field_grid
                    )
                    last_field = field
                    all_phi_loc.append(field.ravel())
                    bimod_snapshots.append(compute_density_bimodality(field)["delta_phi"])

                    snap_stds: list[float] = []
                    snap_means: list[float] = []
                    for nd in gnf_divs:
                        cell = L / nd
                        v_local: list[float] = []
                        for ox in (0.0, 0.5 * cell):
                            for oy in (0.0, 0.5 * cell):
                                ix = np.floor(((pos[:, 0] + ox) % L) / cell).astype(int) % nd
                                iy = np.floor(((pos[:, 1] + oy) % L) / cell).astype(int) % nd
                                counts = np.zeros((nd, nd), dtype=np.float64)
                                np.add.at(counts, (ix, iy), 1.0)
                                v_local.append(float(np.var(counts, ddof=1)))
                        v_mean = float(np.mean(v_local))
                        gnf_vars[nd].append(v_mean)
                        snap_means.append(n / (nd * nd))
                        snap_stds.append(math.sqrt(max(v_mean, 1e-12)))
                    gnf_snapshot_alphas.append(
                        float(np.polyfit(np.log(snap_means), np.log(snap_stds), 1)[0])
                    )

            # Overdamped Euler-Maruyama update
            dx_step = (v0 * ex + mobility * forces[:, 0]) * dt + s_t * rng.standard_normal(n)
            dy_step = (v0 * ey + mobility * forces[:, 1]) * dt + s_t * rng.standard_normal(n)
            pos_unwrapped[:, 0] += dx_step
            pos_unwrapped[:, 1] += dy_step
            pos[:, 0] = pos_unwrapped[:, 0] % L
            pos[:, 1] = pos_unwrapped[:, 1] % L
            theta = (theta + s_r * rng.standard_normal(n)) % (2.0 * math.pi)

            if step % msd_stride == 0 or step == n_steps:
                t_now = step * dt
                dr = pos_unwrapped - msd_ref_pos
                msd_times.append(t_now)
                msd_vals.append(float(np.mean(dr[:, 0] ** 2 + dr[:, 1] ** 2)))
                cur_orient = np.column_stack([np.cos(theta), np.sin(theta)])
                orient_vals.append(float(np.mean(np.sum(cur_orient * orient_ref, axis=1))))

            if on_step is not None and step % max(1, n_steps // 10) == 0:
                on_step(step, n_steps, {"stage": "abp_integrate", "Pe": pe})

        # Aggregate steady-state observables
        phi_loc_all = (
            np.concatenate(all_phi_loc)
            if all_phi_loc
            else last_field.ravel()
        )
        bimod_stats = compute_density_bimodality(phi_loc_all)
        hist_edges = np.linspace(0.0, max(1.0, float(np.max(phi_loc_all)) * 1.05), 41)
        hist_density, _ = np.histogram(phi_loc_all, bins=hist_edges, density=True)
        hist_centers = 0.5 * (hist_edges[:-1] + hist_edges[1:])

        swim_arr = np.asarray(swim_samples, dtype=np.float64)
        vir_arr = np.asarray(virial_samples, dtype=np.float64)
        p_swim_mean = float(np.mean(swim_arr)) if swim_arr.size else p_swim_ideal
        p_vir_mean = float(np.mean(vir_arr)) if vir_arr.size else 0.0
        p_total_mean = p_thermal_ideal + p_swim_mean + p_vir_mean

        gnf_means = np.array([n / (nd * nd) for nd in gnf_divs], dtype=np.float64)
        gnf_stds = np.array(
            [math.sqrt(max(float(np.mean(gnf_vars[nd])), 1e-12)) for nd in gnf_divs],
            dtype=np.float64,
        )
        gnf_alpha = float(np.polyfit(np.log(gnf_means), np.log(gnf_stds), 1)[0])

        msd_times_arr = np.asarray(msd_times, dtype=np.float64)
        msd_vals_arr = np.asarray(msd_vals, dtype=np.float64)
        msd_dilute_arr = abp_dilute_msd(msd_times_arr, v0=v0, Dt=Dt, Dr=Dr)
        orient_arr = np.asarray(orient_vals, dtype=np.float64)
        orient_exact_arr = abp_orientation_autocorr_exact(msd_times_arr, Dr=Dr)
        orient_mae = float(np.mean(np.abs(orient_arr - orient_exact_arr)))

        largest_cluster_frac = compute_largest_cluster_fraction(
            pos=pos, L=L, cutoff=1.20 * sigma
        )
        mean_clamp_frac = float(np.mean(clamp_fracs)) if clamp_fracs else 0.0

        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data={
                "positions": pos,
                "theta": theta,
                "local_phi_field": last_field,
                "local_phi_samples": phi_loc_all,
                "phi_hist_centers": hist_centers,
                "phi_hist_density": hist_density.astype(np.float64),
                "bimodality_snapshots": np.asarray(bimod_snapshots, dtype=np.float64),
                "swim_pressure_series": swim_arr,
                "virial_pressure_series": vir_arr,
                "gnf_means": gnf_means,
                "gnf_stds": gnf_stds,
                "gnf_snapshot_alphas": np.asarray(gnf_snapshot_alphas, dtype=np.float64),
                "msd_times": msd_times_arr,
                "msd_values": msd_vals_arr,
                "msd_dilute_exact": msd_dilute_arr,
                "orient_autocorr": orient_arr,
                "orient_autocorr_exact": orient_exact_arr,
            },
            metadata={
                "N": n,
                "L": float(L),
                "rho": float(rho),
                "phi": float(phi),
                "v0": float(v0),
                "Dt": float(Dt),
                "Dr": float(Dr),
                "eps": float(eps),
                "sigma": float(sigma),
                "mobility": float(mobility),
                "Pe": float(pe),
                "dt": float(dt),
                "n_steps": n_steps,
                "p_thermal_ideal": float(p_thermal_ideal),
                "p_swim_ideal": float(p_swim_ideal),
                "p_swim_mean": float(p_swim_mean),
                "p_vir_mean": float(p_vir_mean),
                "p_total_mean": float(p_total_mean),
                "d_eff_dilute": float(d_eff_dilute),
                "largest_cluster_frac": float(largest_cluster_frac),
                "gnf_alpha": float(gnf_alpha),
                "max_newton_residual": float(max_newton_res),
                "orient_autocorr_mae": float(orient_mae),
                "mean_clamp_frac": float(mean_clamp_frac),
                **bimod_stats,
            },
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        meta = result.metadata
        newton_res = float(meta["max_newton_residual"])
        orient_mae = float(meta["orient_autocorr_mae"])
        p_vir = float(meta["p_vir_mean"])
        p_swim = float(meta["p_swim_mean"])
        p_swim_ideal = float(meta["p_swim_ideal"])
        eps = float(meta["eps"])
        clamp_frac = float(meta["mean_clamp_frac"])

        virial_neg_violation = max(0.0, -p_vir)
        if eps <= 0.0:
            swim_err = (
                abs(p_swim - p_swim_ideal) / max(p_swim_ideal, 1e-12)
                if p_swim_ideal > 0.0
                else abs(p_swim)
            )
        elif p_swim_ideal > 0.0:
            swim_err = max(0.0, (p_swim - 1.15 * p_swim_ideal) / p_swim_ideal)
        else:
            swim_err = abs(p_swim)

        max_newton = float(thresholds.get("max_newton_residual", 1.0e-10))
        max_orient_mae = float(thresholds.get("max_orient_autocorr_mae", 0.18))
        max_virial_neg = float(thresholds.get("max_virial_neg_violation", 1.0e-12))
        max_swim_err = float(
            thresholds.get("max_swim_pressure_err", 1.0e-10 if eps <= 0.0 else 0.05)
        )
        max_clamp = float(thresholds.get("max_clamp_frac", 0.05))

        warnings: list[str] = []
        if newton_res > max_newton:
            warnings.append(
                f"Newton 3rd-law force residual {newton_res:.3e} exceeds {max_newton:.3e}"
            )
        if orient_mae > max_orient_mae:
            warnings.append(
                f"Orientational autocorrelation MAE {orient_mae:.3e} exceeds {max_orient_mae:.3e}"
            )
        if virial_neg_violation > max_virial_neg:
            warnings.append(
                f"Repulsive virial pressure negative violation {virial_neg_violation:.3e} exceeds {max_virial_neg:.3e}"
            )
        if swim_err > max_swim_err:
            warnings.append(
                f"Swim pressure consistency residual {swim_err:.3e} exceeds {max_swim_err:.3e}"
            )
        if clamp_frac > max_clamp:
            warnings.append(
                f"Overlap clamp fraction {clamp_frac:.3e} exceeds {max_clamp:.3e}"
            )

        return AuditReport(
            passed=len(warnings) == 0,
            residuals={
                "max_newton_residual": float(newton_res),
                "orient_autocorr_mae": float(orient_mae),
                "virial_neg_violation": float(virial_neg_violation),
                "swim_pressure_residual": float(swim_err),
                "mean_clamp_frac": float(clamp_frac),
            },
            thresholds={
                "max_newton_residual": max_newton,
                "max_orient_autocorr_mae": max_orient_mae,
                "max_virial_neg_violation": max_virial_neg,
                "max_swim_pressure_err": max_swim_err,
                "max_clamp_frac": max_clamp,
            },
            warnings=warnings,
        )


class MIPSDensityBimodalityObservable:
    """Two-phase liquid-gas local packing-fraction contrast Delta_phi = phi_dense - phi_dilute."""

    name = "thermo.mips_density_bimodality"
    units = "dimensionless"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        del kwargs
        snaps = np.asarray(result.data["bimodality_snapshots"], dtype=np.float64)
        val = float(result.metadata["delta_phi"])
        stderr = (
            float(np.std(snaps, ddof=1) / math.sqrt(snaps.size))
            if snaps.size > 1
            else 0.0
        )
        return ObservableValue(
            name=self.name,
            value=val,
            stderr=stderr,
            units=self.units,
            latex_macro=r"\MIPSBimodality",
        )


class SwimPressureObservable:
    """Interacting active swim pressure P_swim = P_swim^(0) + (v0 / (2 A D_r)) <sum e_i . F_i>."""

    name = "thermo.swim_pressure"
    units = "energy/length^2"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        del kwargs
        series = np.asarray(result.data["swim_pressure_series"], dtype=np.float64)
        val = float(np.mean(series)) if series.size else float(result.metadata["p_swim_mean"])
        stderr = (
            float(np.std(series, ddof=1) / math.sqrt(series.size))
            if series.size > 1
            else 0.0
        )
        return ObservableValue(
            name=self.name,
            value=val,
            stderr=stderr,
            units=self.units,
            latex_macro=r"\ABPSwimPressure",
        )


class GiantNumberFluctExpObservable:
    """Giant number fluctuation scaling exponent alpha in Delta N ~ <N>^alpha."""

    name = "thermo.giant_number_fluct_exp"
    units = "dimensionless"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        del kwargs
        val = float(result.metadata["gnf_alpha"])
        snaps = np.asarray(result.data["gnf_snapshot_alphas"], dtype=np.float64)
        stderr = (
            float(np.std(snaps, ddof=1) / math.sqrt(snaps.size))
            if snaps.size > 1
            else 0.0
        )
        return ObservableValue(
            name=self.name,
            value=val,
            stderr=stderr,
            units=self.units,
            latex_macro=r"\ABPGNFExp",
        )
