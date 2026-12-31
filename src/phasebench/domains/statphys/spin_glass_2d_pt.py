"""2D Edwards-Anderson +/-J spin glass with parallel tempering (replica exchange MC).

Simulates two independent replica copies (A and B) of an L x L periodic 2D
Edwards-Anderson spin glass across a geometric ladder of M temperatures
T_0 < T_1 < ... < T_{M-1}:

    H = - sum_{<i,j>} J_{ij} s_i s_j,    s_i in {-1, +1}

Supports three quenched bond distributions (`bond_mode`):
  - "bimodal":  J_{ij} in {+J, -J} with P(J_{ij} = -J) = p_afm (default 0.5)
  - "mattis":   zero-frustration Mattis gauge J_{ij} = J * tau_i * tau_j
                (thermodynamically identical to the 2D ferromagnetic Ising model
                 under the exact gauge transformation s_i' = tau_i s_i)
  - "gaussian": J_{ij} ~ Normal(0, J^2)

Each Monte Carlo sweep uses vectorized red-black checkerboard Metropolis updates
simultaneously across all (2, M, L, L) spins, interleaved with alternating
even/odd adjacent-temperature replica exchanges (parallel tempering):

    P_swap(k <-> k+1) = min(1, exp((beta_k - beta_{k+1}) * (E_k - E_{k+1})))

Audits physical invariants directly:
  1. Exact periodic-torus plaquette frustration parity (even number of frustrated plaquettes)
  2. Exact zero frustration & Kaufman (1949) 2D Ising energy identity in the Mattis gauge limit
  3. Z_2 spin-flip overlap symmetry |<q>| ~ 0 at T_min
  4. Parallel-tempering ladder connectivity (minimum adjacent swap acceptance)
  5. Thermodynamic energy monotonicity du/dT >= 0 and observable bounds
"""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult
from phasebench.domains.statphys.wang_landau_ising_2d import (
    exact_kaufman_ising_2d_thermo,
)

VALID_BOND_MODES = ("bimodal", "mattis", "gaussian")


def generate_bonds_2d(
    L: int,
    bond_mode: str,
    p_afm: float,
    J: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate horizontal J_h and vertical J_v bond arrays of shape (L, L).

    Convention:
      - J_h[r, c] couples site (r, c) to (r, (c + 1) % L)
      - J_v[r, c] couples site (r, c) to ((r + 1) % L, c)

    Returns (J_h, J_v, gauge_tau) where gauge_tau is the Mattis gauge field (+1/-1)
    for "mattis" mode or ones otherwise.
    """
    if bond_mode == "bimodal":
        signs_h = np.where(rng.random((L, L)) < p_afm, -1.0, 1.0)
        signs_v = np.where(rng.random((L, L)) < p_afm, -1.0, 1.0)
        return J * signs_h, J * signs_v, np.ones((L, L), dtype=np.float64)
    if bond_mode == "mattis":
        tau = np.where(rng.random((L, L)) < 0.5, -1.0, 1.0)
        J_h = J * tau * np.roll(tau, shift=-1, axis=1)
        J_v = J * tau * np.roll(tau, shift=-1, axis=0)
        return J_h, J_v, tau
    if bond_mode == "gaussian":
        J_h = rng.normal(loc=0.0, scale=J, size=(L, L))
        J_v = rng.normal(loc=0.0, scale=J, size=(L, L))
        return J_h, J_v, np.ones((L, L), dtype=np.float64)
    raise ValueError(f"Unsupported bond_mode {bond_mode!r}; expected one of {VALID_BOND_MODES}")


def count_frustrated_plaquettes(
    J_h: np.ndarray,
    J_v: np.ndarray,
) -> tuple[int, float, np.ndarray]:
    """Compute plaquette frustration map P_square < 0 on an L x L periodic lattice.

    Each plaquette (r, c) has Wilson loop:
        P_square[r, c] = J_h[r, c] * J_v[r, (c+1)%L] * J_h[(r+1)%L, c] * J_v[r, c]
    """
    wilson = J_h * np.roll(J_v, shift=-1, axis=1) * np.roll(J_h, shift=-1, axis=0) * J_v
    frustrated = wilson < 0.0
    n_frust = int(np.sum(frustrated))
    frac = float(n_frust) / float(J_h.size)
    return n_frust, frac, frustrated.astype(np.float64)


def exact_ea_2d_instance_thermo(
    J_h: np.ndarray,
    J_v: np.ndarray,
    temperatures: np.ndarray,
) -> dict[str, np.ndarray]:
    """Exact full-enumeration thermodynamics for a single L=4 (2^16 states) 2D EA instance.

    Computes exact internal energy per spin u(T), specific heat C_v(T), Edwards-Anderson
    overlap parameter q_EA(T) = <q^2> = (1/N^2) sum_{i,j} <s_i s_j>^2, and spin-glass
    susceptibility chi_SG(T) = N * q_EA(T).
    """
    L = int(J_h.shape[0])
    if L != 4 or J_h.shape != (4, 4) or J_v.shape != (4, 4):
        raise ValueError("exact_ea_2d_instance_thermo only supports L=4 (16 spins)")

    n_spins = 16
    n_states = 1 << n_spins
    states_int = np.arange(n_states, dtype=np.uint32)
    bits = ((states_int[:, None] >> np.arange(n_spins, dtype=np.uint32)) & 1).astype(np.int8)
    spins = (2 * bits - 1).astype(np.float64)  # (65536, 16)

    # Accumulate exact energy E(s) for all 65536 states
    energies = np.zeros(n_states, dtype=np.float64)
    for r in range(L):
        for c in range(L):
            i = r * L + c
            j_right = r * L + ((c + 1) % L)
            j_down = ((r + 1) % L) * L + c
            energies -= float(J_h[r, c]) * spins[:, i] * spins[:, j_right]
            energies -= float(J_v[r, c]) * spins[:, i] * spins[:, j_down]

    temps = np.asarray(temperatures, dtype=np.float64)
    u_arr = np.empty_like(temps)
    cv_arr = np.empty_like(temps)
    q_ea_arr = np.empty_like(temps)
    chi_sg_arr = np.empty_like(temps)

    for idx, T in enumerate(temps):
        beta = 1.0 / float(T)
        lw = -beta * energies
        lw -= float(np.max(lw))
        w = np.exp(lw)
        p = w / float(np.sum(w))

        mean_e = float(np.dot(p, energies))
        var_e = float(np.dot(p, (energies - mean_e) ** 2))
        u_arr[idx] = mean_e / float(n_spins)
        cv_arr[idx] = max(0.0, (beta * beta * var_e) / float(n_spins))

        # Exact spin-spin correlation matrix C_{ij} = <s_i s_j>
        corr = (spins * p[:, None]).T @ spins  # (16, 16)
        q_ea = float(np.mean(corr * corr))
        q_ea_arr[idx] = q_ea
        chi_sg_arr[idx] = float(n_spins) * q_ea

    return {
        "energy_per_spin": u_arr,
        "specific_heat": cv_arr,
        "q_ea": q_ea_arr,
        "chi_sg": chi_sg_arr,
    }


def _compute_energies_batch(
    spins: np.ndarray,
    J_h: np.ndarray,
    J_v: np.ndarray,
) -> np.ndarray:
    """Compute exact Ising Hamiltonian E for spin array of shape (2, M, L, L)."""
    right = np.roll(spins, shift=-1, axis=-1)
    down = np.roll(spins, shift=-1, axis=-2)
    e_h = np.sum(J_h[None, None, :, :] * spins * right, axis=(-2, -1))
    e_v = np.sum(J_v[None, None, :, :] * spins * down, axis=(-2, -1))
    return -(e_h + e_v)


def _checkerboard_metropolis_sweep(
    spins: np.ndarray,
    J_h: np.ndarray,
    J_v: np.ndarray,
    J_h_left: np.ndarray,
    J_v_up: np.ndarray,
    betas_4d: np.ndarray,
    red_mask: np.ndarray,
    black_mask: np.ndarray,
    rng: np.random.Generator,
) -> None:
    """In-place vectorized red-black checkerboard Metropolis sweep across (2, M, L, L)."""
    for mask in (red_mask, black_mask):
        h_loc = (
            J_h * np.roll(spins, shift=-1, axis=-1)
            + J_h_left * np.roll(spins, shift=1, axis=-1)
            + J_v * np.roll(spins, shift=-1, axis=-2)
            + J_v_up * np.roll(spins, shift=1, axis=-2)
        )
        dE = 2.0 * spins * h_loc
        # Exact Metropolis acceptance: accept if dE <= 0 or u < exp(-beta * dE)
        u = rng.random(spins.shape)
        accept = (dE <= 0.0) | (u < np.exp(-betas_4d * np.maximum(dE, 0.0)))
        flip = accept & mask
        spins[flip] = -spins[flip]


class SpinGlass2DPTSolver:
    """2D Edwards-Anderson +/-J spin glass parallel tempering solver."""

    name = "statphys.spin_glass_2d_pt"

    def validate_config(
        self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]
    ) -> None:
        J = float(physics_cfg.get("J", 1.0))
        bond_mode = str(physics_cfg.get("bond_mode", "bimodal"))
        p_afm = float(physics_cfg.get("p_afm", 0.5))
        t_min = float(physics_cfg.get("T_min", 0.5))
        t_max = float(physics_cfg.get("T_max", 3.2))

        if J <= 0.0:
            raise ValueError("Coupling scale J must be positive")
        if bond_mode not in VALID_BOND_MODES:
            raise ValueError(f"bond_mode must be one of {VALID_BOND_MODES}, got {bond_mode!r}")
        if not (0.0 <= p_afm <= 1.0):
            raise ValueError("p_afm must lie in [0, 1]")
        if not (0.0 < t_min < t_max):
            raise ValueError("Require 0 < T_min < T_max")

        L = int(grid_cfg.get("L", 6))
        n_temps = int(grid_cfg.get("n_temps", 12))
        n_disorder = int(grid_cfg.get("n_disorder", 6))
        n_therm = int(grid_cfg.get("n_therm", 250))
        n_measure = int(grid_cfg.get("n_measure", 500))
        swap_interval = int(grid_cfg.get("swap_interval", 2))

        if L < 4 or L % 2 != 0:
            raise ValueError("L must be an even integer >= 4 for checkerboard PT updates")
        if n_temps < 2:
            raise ValueError("n_temps must be >= 2 for parallel tempering")
        if n_disorder < 1:
            raise ValueError("n_disorder must be >= 1")
        if n_therm < 10 or n_measure < 20:
            raise ValueError("Require n_therm >= 10 and n_measure >= 20")
        if swap_interval < 1:
            raise ValueError("swap_interval must be >= 1")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int = 42,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> SimulationResult:
        self.validate_config(physics_cfg, grid_cfg)

        J = float(physics_cfg.get("J", 1.0))
        bond_mode = str(physics_cfg.get("bond_mode", "bimodal"))
        p_afm = float(physics_cfg.get("p_afm", 0.5))
        t_min = float(physics_cfg.get("T_min", 0.5))
        t_max = float(physics_cfg.get("T_max", 3.2))

        L = int(grid_cfg.get("L", 6))
        n_temps = int(grid_cfg.get("n_temps", 12))
        n_disorder = int(grid_cfg.get("n_disorder", 6))
        n_therm = int(grid_cfg.get("n_therm", 250))
        n_measure = int(grid_cfg.get("n_measure", 500))
        swap_interval = int(grid_cfg.get("swap_interval", 2))
        measure_interval = int(grid_cfg.get("measure_interval", 2))

        n_spins = L * L
        rng = np.random.default_rng(seed)
        temperatures = np.geomspace(t_min, t_max, n_temps).astype(np.float64)
        betas = 1.0 / temperatures
        betas_4d = betas[None, :, None, None]

        # Precompute checkerboard masks
        rr, cc = np.indices((L, L))
        red_mask = ((rr + cc) % 2 == 0)[None, None, :, :]
        black_mask = ~red_mask

        # Disorder-level accumulators
        u_samples = np.zeros((n_disorder, n_temps), dtype=np.float64)
        cv_samples = np.zeros((n_disorder, n_temps), dtype=np.float64)
        q2_samples = np.zeros((n_disorder, n_temps), dtype=np.float64)
        q4_samples = np.zeros((n_disorder, n_temps), dtype=np.float64)
        qabs_samples = np.zeros((n_disorder, n_temps), dtype=np.float64)
        qmean_samples = np.zeros((n_disorder, n_temps), dtype=np.float64)
        bare_m2_samples = np.zeros((n_disorder, n_temps), dtype=np.float64)
        swap_acc_total = np.zeros(n_temps - 1, dtype=np.float64)
        swap_att_total = np.zeros(n_temps - 1, dtype=np.float64)
        frust_fracs = np.zeros(n_disorder, dtype=np.float64)
        frust_parity_errs = np.zeros(n_disorder, dtype=np.float64)

        # Overlap histograms across all disorder realizations at T_min, T_mid, T_max
        n_hist_bins = 25
        hist_edges = np.linspace(-1.0 - 1e-6, 1.0 + 1e-6, n_hist_bins + 1)
        q_hist_low = np.zeros(n_hist_bins, dtype=np.float64)
        q_hist_mid = np.zeros(n_hist_bins, dtype=np.float64)
        q_hist_high = np.zeros(n_hist_bins, dtype=np.float64)
        mid_idx = n_temps // 2

        last_spins_a = np.ones((L, L), dtype=np.float64)
        last_spins_b = np.ones((L, L), dtype=np.float64)
        last_frust_map = np.zeros((L, L), dtype=np.float64)
        replica_temp_trace: list[np.ndarray] = []

        for d_idx in range(n_disorder):
            J_h, J_v, _tau = generate_bonds_2d(L, bond_mode, p_afm, J, rng)
            n_frust, f_frac, f_map = count_frustrated_plaquettes(J_h, J_v)
            frust_fracs[d_idx] = f_frac
            # On a periodic 2D torus, product of all Wilson loops is +1 => n_frust is always even
            frust_parity_errs[d_idx] = float(n_frust % 2)

            J_h_left = np.roll(J_h, shift=1, axis=1)
            J_v_up = np.roll(J_v, shift=1, axis=0)

            spins = rng.choice(np.array([-1.0, 1.0]), size=(2, n_temps, L, L))
            # Track which physical walker occupies temperature slot k in copy A
            walker_at_slot = np.arange(n_temps, dtype=np.int64)
            slot_of_walker = np.arange(n_temps, dtype=np.int64)

            total_sweeps = n_therm + n_measure
            e_sum = np.zeros(n_temps, dtype=np.float64)
            e2_sum = np.zeros(n_temps, dtype=np.float64)
            q_sum = np.zeros(n_temps, dtype=np.float64)
            qabs_sum = np.zeros(n_temps, dtype=np.float64)
            q2_sum = np.zeros(n_temps, dtype=np.float64)
            q4_sum = np.zeros(n_temps, dtype=np.float64)
            m2_sum = np.zeros(n_temps, dtype=np.float64)
            n_obs = 0

            record_trace = d_idx == (n_disorder - 1)
            trace_stride = max(1, n_measure // 120)

            for sweep in range(total_sweeps):
                _checkerboard_metropolis_sweep(
                    spins,
                    J_h,
                    J_v,
                    J_h_left,
                    J_v_up,
                    betas_4d,
                    red_mask,
                    black_mask,
                    rng,
                )

                # Exact Z_2 global spin-flip symmetry move at the hottest replica (Delta E = 0)
                for copy_i in (0, 1):
                    if rng.random() < 0.5:
                        spins[copy_i, -1] = -spins[copy_i, -1]

                # Parallel tempering adjacent-temperature swaps (alternating even/odd pairs)
                if (sweep + 1) % swap_interval == 0:
                    energies = _compute_energies_batch(spins, J_h, J_v)  # (2, M)
                    parity = (sweep // swap_interval) % 2
                    for copy_i in (0, 1):
                        for k in range(parity, n_temps - 1, 2):
                            d_beta = betas[k] - betas[k + 1]  # > 0 since T_k < T_{k+1}
                            d_e = energies[copy_i, k] - energies[copy_i, k + 1]
                            log_acc = d_beta * d_e
                            if sweep >= n_therm:
                                swap_att_total[k] += 1.0
                            if log_acc >= 0.0 or rng.random() < math.exp(log_acc):
                                # Swap spin configurations between temperature slots k and k+1
                                tmp = spins[copy_i, k].copy()
                                spins[copy_i, k] = spins[copy_i, k + 1]
                                spins[copy_i, k + 1] = tmp
                                energies[copy_i, k], energies[copy_i, k + 1] = (
                                    energies[copy_i, k + 1],
                                    energies[copy_i, k],
                                )
                                if sweep >= n_therm:
                                    swap_acc_total[k] += 1.0
                                if record_trace and copy_i == 0:
                                    w0 = walker_at_slot[k]
                                    w1 = walker_at_slot[k + 1]
                                    walker_at_slot[k] = w1
                                    walker_at_slot[k + 1] = w0
                                    slot_of_walker[w0] = k + 1
                                    slot_of_walker[w1] = k

                if sweep >= n_therm and ((sweep - n_therm) % measure_interval == 0):
                    energies = _compute_energies_batch(spins, J_h, J_v)  # (2, M)
                    e_mean_copies = 0.5 * (energies[0] + energies[1])
                    e2_mean_copies = 0.5 * (energies[0] ** 2 + energies[1] ** 2)
                    e_sum += e_mean_copies
                    e2_sum += e2_mean_copies

                    # Replica overlap q_k = (1/N) sum_i s_i^(A) s_i^(B)
                    q_k = np.mean(spins[0] * spins[1], axis=(-2, -1))
                    q_sum += q_k
                    qabs_sum += np.abs(q_k)
                    q2_sum += q_k * q_k
                    q4_sum += q_k ** 4

                    # Bare squared magnetization (zero in Mattis gauge despite Ising ordering)
                    m_a = np.mean(spins[0], axis=(-2, -1))
                    m_b = np.mean(spins[1], axis=(-2, -1))
                    m2_sum += 0.5 * (m_a * m_a + m_b * m_b)

                    # Accumulate overlap histograms
                    idx_low = int(np.searchsorted(hist_edges, q_k[0], side="right") - 1)
                    idx_low = min(max(idx_low, 0), n_hist_bins - 1)
                    q_hist_low[idx_low] += 1.0

                    idx_mid = int(np.searchsorted(hist_edges, q_k[mid_idx], side="right") - 1)
                    idx_mid = min(max(idx_mid, 0), n_hist_bins - 1)
                    q_hist_mid[idx_mid] += 1.0

                    idx_hi = int(np.searchsorted(hist_edges, q_k[-1], side="right") - 1)
                    idx_hi = min(max(idx_hi, 0), n_hist_bins - 1)
                    q_hist_high[idx_hi] += 1.0

                    n_obs += 1
                    if record_trace and ((sweep - n_therm) % trace_stride == 0):
                        replica_temp_trace.append(slot_of_walker.copy())

            inv_obs = 1.0 / float(max(1, n_obs))
            mean_e = e_sum * inv_obs
            mean_e2 = e2_sum * inv_obs
            var_e = np.maximum(0.0, mean_e2 - mean_e * mean_e)

            u_samples[d_idx] = mean_e / float(n_spins)
            cv_samples[d_idx] = (betas * betas * var_e) / float(n_spins)
            q2_samples[d_idx] = q2_sum * inv_obs
            q4_samples[d_idx] = q4_sum * inv_obs
            qabs_samples[d_idx] = qabs_sum * inv_obs
            qmean_samples[d_idx] = q_sum * inv_obs
            bare_m2_samples[d_idx] = m2_sum * inv_obs

            if record_trace:
                last_spins_a = spins[0, 0].copy()
                last_spins_b = spins[1, 0].copy()
                last_frust_map = f_map

            if progress_cb is not None:
                progress_cb((d_idx + 1) / float(n_disorder), f"disorder {d_idx + 1}/{n_disorder}")

        # Disorder averages and standard errors
        u_mean = np.mean(u_samples, axis=0)
        u_se = (
            np.std(u_samples, axis=0, ddof=1) / math.sqrt(n_disorder)
            if n_disorder > 1
            else np.zeros(n_temps, dtype=np.float64)
        )
        cv_mean = np.mean(cv_samples, axis=0)
        q_ea_vs_T = np.mean(q2_samples, axis=0)
        q_ea_se_vs_T = (
            np.std(q2_samples, axis=0, ddof=1) / math.sqrt(n_disorder)
            if n_disorder > 1
            else np.zeros(n_temps, dtype=np.float64)
        )
        q4_mean = np.mean(q4_samples, axis=0)
        q_abs_vs_T = np.mean(qabs_samples, axis=0)
        q_mean_vs_T = np.mean(qmean_samples, axis=0)
        bare_m2_vs_T = np.mean(bare_m2_samples, axis=0)

        chi_sg_vs_T = float(n_spins) * q_ea_vs_T
        chi_sg_se_vs_T = float(n_spins) * q_ea_se_vs_T
        binder_sg_vs_T = 0.5 * (3.0 - q4_mean / np.maximum(q_ea_vs_T * q_ea_vs_T, 1e-12))

        swap_acc = np.divide(
            swap_acc_total,
            np.maximum(swap_att_total, 1.0),
        )
        mean_swap_acc = float(np.mean(swap_acc))
        min_swap_acc = float(np.min(swap_acc))
        swap_acc_std = float(np.std(swap_acc)) if len(swap_acc) > 1 else 0.0

        # Normalize overlap histograms to probability densities
        bin_w = float(hist_edges[1] - hist_edges[0])
        hist_centers = 0.5 * (hist_edges[:-1] + hist_edges[1:])
        q_hist_low_dens = q_hist_low / max(float(np.sum(q_hist_low)) * bin_w, 1e-12)
        q_hist_mid_dens = q_hist_mid / max(float(np.sum(q_hist_mid)) * bin_w, 1e-12)
        q_hist_high_dens = q_hist_high / max(float(np.sum(q_hist_high)) * bin_w, 1e-12)

        # Audit metrics
        overlap_sym_err = float(abs(q_mean_vs_T[0]))
        energy_diffs = np.diff(u_mean)
        energy_mono_err = float(max(0.0, -float(np.min(energy_diffs))))
        frust_frac_mean = float(np.mean(frust_fracs))
        frust_parity_err = float(np.max(frust_parity_errs))

        # Exact Mattis / zero-frustration Kaufman (1949) benchmark when applicable
        is_unfrustrated = (bond_mode == "mattis") or (bond_mode == "bimodal" and p_afm == 0.0)
        if is_unfrustrated:
            kf = exact_kaufman_ising_2d_thermo(L, temperatures, J=J)
            kaufman_u = kf["energy_per_spin"]
            mattis_kaufman_u_err = float(np.max(np.abs(u_mean - kaufman_u)))
            mattis_frust_err = float(abs(frust_frac_mean))
        else:
            kaufman_u = np.full_like(temperatures, np.nan)
            mattis_kaufman_u_err = 0.0
            mattis_frust_err = 0.0

        bound_viol = 0.0
        if np.any(q_ea_vs_T < -1e-9) or np.any(q_ea_vs_T > 1.0 + 1e-9):
            bound_viol = 1.0
        if np.any(swap_acc < -1e-9) or np.any(swap_acc > 1.0 + 1e-9):
            bound_viol = 1.0

        trace_arr = (
            np.stack(replica_temp_trace, axis=0)
            if replica_temp_trace
            else np.zeros((1, n_temps), dtype=np.int64)
        )

        return SimulationResult(
            domain="statphys",
            solver_name=self.name,
            data={
                "temperatures": temperatures,
                "energy_per_spin": u_mean,
                "energy_per_spin_se": u_se,
                "specific_heat": cv_mean,
                "q_ea_vs_T": q_ea_vs_T,
                "q_ea_se_vs_T": q_ea_se_vs_T,
                "q_abs_vs_T": q_abs_vs_T,
                "q_mean_vs_T": q_mean_vs_T,
                "chi_sg_vs_T": chi_sg_vs_T,
                "chi_sg_se_vs_T": chi_sg_se_vs_T,
                "binder_sg_vs_T": binder_sg_vs_T,
                "bare_m2_vs_T": bare_m2_vs_T,
                "swap_acceptance": swap_acc,
                "q_hist_centers": hist_centers,
                "q_hist_low_density": q_hist_low_dens,
                "q_hist_mid_density": q_hist_mid_dens,
                "q_hist_high_density": q_hist_high_dens,
                "last_spins_a": last_spins_a,
                "last_spins_b": last_spins_b,
                "last_overlap_field": last_spins_a * last_spins_b,
                "last_frustration_map": last_frust_map,
                "replica_temp_trace": trace_arr,
                "kaufman_exact_u": kaufman_u,
            },
            metadata={
                "L": L,
                "n_spins": n_spins,
                "J": J,
                "bond_mode": bond_mode,
                "p_afm": p_afm,
                "T_min": t_min,
                "T_max": t_max,
                "n_temps": n_temps,
                "n_disorder": n_disorder,
                "n_therm": n_therm,
                "n_measure": n_measure,
                "q_ea_low": float(q_ea_vs_T[0]),
                "q_ea_low_se": float(q_ea_se_vs_T[0]),
                "chi_sg_low": float(chi_sg_vs_T[0]),
                "chi_sg_low_se": float(chi_sg_se_vs_T[0]),
                "chi_sg_high": float(chi_sg_vs_T[-1]),
                "mean_swap_acceptance": mean_swap_acc,
                "min_swap_acceptance": min_swap_acc,
                "swap_acceptance_std": swap_acc_std,
                "frustration_frac": frust_frac_mean,
                "frustration_parity_err": frust_parity_err,
                "overlap_symmetry_err": overlap_sym_err,
                "energy_monotonicity_err": energy_mono_err,
                "mattis_kaufman_energy_err": mattis_kaufman_u_err,
                "mattis_frustration_err": mattis_frust_err,
                "bound_violation_err": bound_viol,
            },
        )

    def audit(
        self,
        result: SimulationResult,
        thresholds: dict[str, float],
    ) -> AuditReport:
        meta = result.metadata
        sym_err = float(meta["overlap_symmetry_err"])
        min_swap = float(meta["min_swap_acceptance"])
        mono_err = float(meta["energy_monotonicity_err"])
        parity_err = float(meta["frustration_parity_err"])
        mattis_u_err = float(meta["mattis_kaufman_energy_err"])
        mattis_f_err = float(meta["mattis_frustration_err"])
        bound_err = float(meta["bound_violation_err"])

        min_swap_req = float(thresholds.get("min_swap_acceptance", 0.15))
        swap_deficit = max(0.0, min_swap_req - min_swap)

        max_sym = float(thresholds.get("max_overlap_symmetry_err", 0.18))
        max_swap_def = float(thresholds.get("max_swap_acceptance_deficit", 0.0))
        max_mono = float(thresholds.get("max_energy_monotonicity_err", 0.05))
        max_mattis_u = float(thresholds.get("max_mattis_energy_err", 0.08))

        warnings: list[str] = []
        if parity_err > 0.0:
            warnings.append(
                f"Periodic-torus plaquette frustration parity violated ({parity_err:.1f})"
            )
        if bound_err > 0.0:
            warnings.append("Observable or swap-acceptance physical bounds violated")
        if sym_err > max_sym:
            warnings.append(
                f"Overlap Z_2 symmetry error |<q>|={sym_err:.3e} exceeds {max_sym:.3e}"
            )
        if swap_deficit > max_swap_def:
            warnings.append(
                f"Minimum PT swap acceptance {min_swap:.3f} below target {min_swap_req:.3f}"
            )
        if mono_err > max_mono:
            warnings.append(
                f"Energy monotonicity violation {mono_err:.3e} exceeds {max_mono:.3e}"
            )
        if mattis_f_err > 0.0:
            warnings.append(
                f"Zero-frustration Mattis gauge has nonzero frustration {mattis_f_err:.3e}"
            )
        if mattis_u_err > max_mattis_u:
            warnings.append(
                f"Mattis-gauge energy max error vs Kaufman {mattis_u_err:.3e} exceeds {max_mattis_u:.3e}"
            )

        return AuditReport(
            passed=len(warnings) == 0,
            residuals={
                "frustration_parity_err": parity_err,
                "overlap_symmetry_err": sym_err,
                "swap_acceptance_deficit": swap_deficit,
                "energy_monotonicity_err": mono_err,
                "mattis_kaufman_energy_err": mattis_u_err,
                "mattis_frustration_err": mattis_f_err,
                "bound_violation_err": bound_err,
            },
            thresholds={
                "min_swap_acceptance": min_swap_req,
                "max_overlap_symmetry_err": max_sym,
                "max_swap_acceptance_deficit": max_swap_def,
                "max_energy_monotonicity_err": max_mono,
                "max_mattis_energy_err": max_mattis_u,
            },
            warnings=warnings,
        )


class EAOrderParameterObservable:
    """Edwards-Anderson spin-glass order parameter q_EA = [<q^2>]_J at T_min."""

    name = "statphys.ea_order_parameter"
    units = "dimensionless"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        del kwargs
        return ObservableValue(
            name=self.name,
            value=float(result.metadata["q_ea_low"]),
            stderr=float(result.metadata["q_ea_low_se"]),
            units=self.units,
            latex_macro=r"\SpinGlassQEA",
        )


class SGSusceptibilityObservable:
    """Spin-glass susceptibility chi_SG = N * [<q^2>]_J at T_min."""

    name = "statphys.sg_susceptibility"
    units = "dimensionless"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        del kwargs
        return ObservableValue(
            name=self.name,
            value=float(result.metadata["chi_sg_low"]),
            stderr=float(result.metadata["chi_sg_low_se"]),
            units=self.units,
            latex_macro=r"\SpinGlassChiSG",
        )


class PTSwapAcceptanceObservable:
    """Mean adjacent-temperature replica-exchange acceptance rate across the PT ladder."""

    name = "statphys.pt_swap_acceptance"
    units = "dimensionless"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        del kwargs
        return ObservableValue(
            name=self.name,
            value=float(result.metadata["mean_swap_acceptance"]),
            stderr=float(result.metadata["swap_acceptance_std"]),
            units=self.units,
            latex_macro=r"\SpinGlassPTSwap",
        )
