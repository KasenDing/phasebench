"""2D Ising Wang-Landau density-of-states sampler with exact Beale & Kaufman benchmarks.

Estimates the microcanonical log density of states ln g(E) for the L x L periodic
2D ferromagnetic Ising model using the Wang-Landau flat-histogram random walk:
  - Proposes single-spin flips with acceptance probability min(1, exp(ln g(E_old) - ln g(E_new)))
  - Updates ln g(E) <- ln g(E) + ln f and H(E) <- H(E) + 1
  - Halves ln f <- ln f / 2 whenever histogram flatness min(H) / mean(H) >= flatness_target
  - Anchors ln g(E_min) = ln 2 (ferromagnetic ground-state degeneracy g(-2 N J) = 2)

From a single flat-histogram run, performs numerically stable log-sum-exp canonical
reweighting across all temperatures T to obtain f(T), u(T), C_v(T), and s(T), and
audits directly against:
  1. Exact total microstate sum rule ln(sum_E g(E)) = N ln 2,
  2. Exact bipartite energy symmetry ln g(E) = ln g(-E) (even L),
  3. Exact finite-size Kaufman (1949) / Beale (1996) partition function & specific heat C_v(T),
  4. Histogram flatness convergence across Wang-Landau stages.
"""

from __future__ import annotations

from collections.abc import Callable
import math
import random
from typing import Any

import numpy as np

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult

# Exact Onsager critical temperature T_c = 2 / ln(1 + sqrt(2)) (J = k_B = 1)
ONSAGER_TC: float = 2.0 / math.log(1.0 + math.sqrt(2.0))

# Exact Beale (1996, PRL 76, 78) integer density of states g(E) for 4x4 periodic 2D Ising (J = 1)
EXACT_BEALE_L4_DOS: dict[int, int] = {
    -32: 2,
    -24: 32,
    -20: 64,
    -16: 424,
    -12: 1728,
    -8: 6688,
    -4: 13568,
    0: 20524,
    4: 13568,
    8: 6688,
    12: 1728,
    16: 424,
    20: 64,
    24: 32,
    32: 2,
}


def allowed_ising_2d_energies(L: int) -> np.ndarray:
    """Allowed integer Ising energies E / J on an L x L periodic square lattice (even L >= 4)."""
    if L < 4 or L % 2 != 0:
        raise ValueError("Wang-Landau 2D Ising requires an even lattice size L >= 4")
    n_spins = L * L
    e_max = 2 * n_spins
    # All multiples of 4 in [-2N, 2N] except -2N + 4 and +2N - 4
    raw = list(range(-e_max, e_max + 1, 4))
    raw.remove(-e_max + 4)
    raw.remove(e_max - 4)
    return np.array(raw, dtype=np.int64)


def exact_kaufman_log_z(L: int, beta: float, J: float = 1.0) -> float:
    """Exact finite-size Kaufman (1949) log partition function ln Z_L(beta) for even L >= 4."""
    if L < 4 or L % 2 != 0:
        raise ValueError("Kaufman exact partition function requires even L >= 4")
    if beta <= 0.0:
        raise ValueError("Inverse temperature beta must be positive")
    if J <= 0.0:
        raise ValueError("Coupling J must be positive")

    K = beta * J
    gamma0 = 2.0 * K + math.log(math.tanh(K))  # = 2K - 2K*, sign changes at T_c
    c2 = math.cosh(2.0 * K)
    s2 = math.sinh(2.0 * K)
    base = (c2 * c2) / s2

    def _gamma_r(r: int) -> float:
        if r == 0:
            return gamma0
        val = base - math.cos(math.pi * r / L)
        return math.acosh(max(1.0, val))

    def _log_prod_cosh(r_list: list[int]) -> float:
        tot = 0.0
        for r in r_list:
            x = 0.5 * L * abs(_gamma_r(r))
            tot += x + math.log1p(math.exp(-2.0 * x))
        return tot

    def _log_prod_sinh(r_list: list[int]) -> tuple[float, float]:
        sign = 1.0
        tot = 0.0
        for r in r_list:
            g = _gamma_r(r)
            if abs(g) < 1e-15:
                return 0.0, -math.inf
            if g < 0.0:
                sign = -sign
            x = 0.5 * L * abs(g)
            tot += x + math.log(-math.expm1(-2.0 * x))
        return sign, tot

    odds = [2 * m + 1 for m in range(L)]
    evens = [2 * m for m in range(L)]
    lz1 = _log_prod_cosh(odds)
    s2_sign, lz2 = _log_prod_sinh(odds)
    lz3 = _log_prod_cosh(evens)
    s4_sign, lz4 = _log_prod_sinh(evens)

    m_max = max(lz1, lz2, lz3, lz4)
    val = (
        math.exp(lz1 - m_max)
        + s2_sign * math.exp(lz2 - m_max)
        + math.exp(lz3 - m_max)
        + s4_sign * math.exp(lz4 - m_max)
    )
    pref = 0.5 * (L * L) * math.log(2.0 * s2) - math.log(2.0)
    return float(pref + m_max + math.log(val))


def exact_kaufman_ising_2d_thermo(
    L: int,
    temperatures: np.ndarray,
    J: float = 1.0,
) -> dict[str, np.ndarray]:
    """Exact finite-L 2D Ising canonical thermodynamics via Kaufman ln Z_L(beta)."""
    temps = np.asarray(temperatures, dtype=np.float64)
    n_spins = float(L * L)
    free_e = np.empty_like(temps)
    u_arr = np.empty_like(temps)
    cv_arr = np.empty_like(temps)
    s_arr = np.empty_like(temps)

    for idx, T in enumerate(temps):
        beta = 1.0 / float(T)
        db = max(1e-5, 1e-4 * beta)
        lz0 = exact_kaufman_log_z(L, beta, J=J)
        lzm = exact_kaufman_log_z(L, beta - db, J=J)
        lzp = exact_kaufman_log_z(L, beta + db, J=J)

        mean_e = -(lzp - lzm) / (2.0 * db)
        var_e = (lzp - 2.0 * lz0 + lzm) / (db * db)
        f_per_spin = -(float(T) * lz0) / n_spins
        u_per_spin = mean_e / n_spins
        cv_per_spin = max(0.0, var_e * (beta * beta) / n_spins)
        s_per_spin = (u_per_spin - f_per_spin) / float(T)

        free_e[idx] = f_per_spin
        u_arr[idx] = u_per_spin
        cv_arr[idx] = cv_per_spin
        s_arr[idx] = s_per_spin

    return {
        "free_energy_per_spin": free_e,
        "energy_per_spin": u_arr,
        "specific_heat": cv_arr,
        "entropy_per_spin": s_arr,
    }


def reweight_canonical_from_dos(
    energies: np.ndarray,
    log_g: np.ndarray,
    temperatures: np.ndarray,
    n_spins: int,
) -> dict[str, np.ndarray]:
    """All-temperature canonical reweighting from microcanonical ln g(E) via log-sum-exp."""
    e_arr = np.asarray(energies, dtype=np.float64)
    lg_arr = np.asarray(log_g, dtype=np.float64)
    temps = np.asarray(temperatures, dtype=np.float64)
    n_f = float(n_spins)

    free_e = np.empty_like(temps)
    u_arr = np.empty_like(temps)
    cv_arr = np.empty_like(temps)
    s_arr = np.empty_like(temps)

    for idx, T in enumerate(temps):
        beta = 1.0 / float(T)
        log_w = lg_arr - beta * e_arr
        m = float(np.max(log_w))
        w = np.exp(log_w - m)
        z_scaled = float(np.sum(w))
        probs = w / z_scaled
        log_z = m + math.log(z_scaled)

        mean_e = float(np.sum(probs * e_arr))
        var_e = float(np.sum(probs * ((e_arr - mean_e) ** 2)))
        f_per_spin = -(float(T) * log_z) / n_f
        u_per_spin = mean_e / n_f
        cv_per_spin = max(0.0, var_e * (beta * beta) / n_f)
        s_per_spin = (u_per_spin - f_per_spin) / float(T)

        free_e[idx] = f_per_spin
        u_arr[idx] = u_per_spin
        cv_arr[idx] = cv_per_spin
        s_arr[idx] = s_per_spin

    return {
        "free_energy_per_spin": free_e,
        "energy_per_spin": u_arr,
        "specific_heat": cv_arr,
        "entropy_per_spin": s_arr,
    }


def _run_wang_landau_walk(
    L: int,
    ln_f_min: float,
    flatness_target: float,
    check_interval_sweeps: int,
    max_sweeps_per_stage: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tight pure-Python Wang-Landau flat-histogram walk for 2D periodic Ising (J=1)."""
    n_spins = L * L
    allowed_e = allowed_ising_2d_energies(L)
    n_levels = int(allowed_e.size)
    e_to_idx = {int(e): idx for idx, e in enumerate(allowed_e)}

    # Precompute 4-neighbor indices for fast inner loop
    nb0 = [0] * n_spins
    nb1 = [0] * n_spins
    nb2 = [0] * n_spins
    nb3 = [0] * n_spins
    for r in range(L):
        rm = (r - 1) % L
        rp = (r + 1) % L
        for c in range(L):
            cm = (c - 1) % L
            cp = (c + 1) % L
            i = r * L + c
            nb0[i] = rm * L + c
            nb1[i] = rp * L + c
            nb2[i] = r * L + cm
            nb3[i] = r * L + cp

    rng = random.Random(seed)
    spins = [1 if rng.random() < 0.5 else -1 for _ in range(n_spins)]

    # Compute initial integer energy E / J
    energy = 0
    for i in range(n_spins):
        energy -= spins[i] * (spins[nb1[i]] + spins[nb3[i]])
    e_idx = e_to_idx[energy]

    log_g = [0.0] * n_levels
    ln_f = 1.0
    stage_ln_f: list[float] = []
    stage_flatness: list[float] = []
    stage_sweeps: list[int] = []
    final_hist = [0] * n_levels

    rand_fn = rng.random
    rand_int = rng.randrange
    exp_fn = math.exp

    while ln_f > ln_f_min:
        hist = [0] * n_levels
        sweeps_done = 0
        flatness = 0.0

        while sweeps_done < max_sweeps_per_stage:
            n_trials = check_interval_sweeps * n_spins
            for _ in range(n_trials):
                site = rand_int(n_spins)
                s_i = spins[site]
                nb_sum = spins[nb0[site]] + spins[nb1[site]] + spins[nb2[site]] + spins[nb3[site]]
                new_energy = energy + 2 * s_i * nb_sum
                new_idx = e_to_idx[new_energy]
                d_lg = log_g[e_idx] - log_g[new_idx]
                if d_lg >= 0.0 or rand_fn() < exp_fn(d_lg):
                    spins[site] = -s_i
                    energy = new_energy
                    e_idx = new_idx
                log_g[e_idx] += ln_f
                hist[e_idx] += 1

            sweeps_done += check_interval_sweeps
            h_min = min(hist)
            h_mean = sum(hist) / float(n_levels)
            flatness = (h_min / h_mean) if h_mean > 0.0 else 0.0
            if h_min > 0 and flatness >= flatness_target:
                break

        stage_ln_f.append(ln_f)
        stage_flatness.append(flatness)
        stage_sweeps.append(sweeps_done)
        final_hist = hist
        ln_f *= 0.5

    # Anchor ln g(E_min) = ln 2 (exact ferromagnetic ground-state degeneracy g(-2 N J) = 2)
    lg_arr = np.array(log_g, dtype=np.float64)
    lg_arr = lg_arr - lg_arr[0] + math.log(2.0)

    return (
        allowed_e,
        lg_arr,
        np.array(final_hist, dtype=np.int64),
        np.array(stage_ln_f, dtype=np.float64),
        np.array(stage_flatness, dtype=np.float64),
        np.array(stage_sweeps, dtype=np.int64),
    )


class WangLandauIsing2DSolver:
    """Flat-histogram Wang-Landau density-of-states solver for the 2D periodic Ising model."""

    name = "statphys.wang_landau_ising_2d"
    domain = "statphys"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        J = float(physics_cfg.get("J", 1.0))
        t_min = float(physics_cfg.get("T_min", 0.8))
        t_max = float(physics_cfg.get("T_max", 4.5))
        if J <= 0.0:
            raise ValueError("Coupling J must be positive")
        if t_min <= 0.0 or t_max <= t_min:
            raise ValueError("Require 0 < T_min < T_max")

        L = int(grid_cfg.get("L", 6))
        ln_f_min = float(grid_cfg.get("ln_f_min", 1e-5))
        flatness_target = float(grid_cfg.get("flatness_target", 0.80))
        check_interval = int(grid_cfg.get("check_interval_sweeps", 100))
        max_sweeps = int(grid_cfg.get("max_sweeps_per_stage", 50000))
        n_temps = int(grid_cfg.get("n_temps", 120))

        if L < 4 or L % 2 != 0:
            raise ValueError("Lattice size L must be an even integer >= 4")
        if not (0.0 < ln_f_min < 1.0):
            raise ValueError("ln_f_min must lie in (0, 1)")
        if not (0.5 <= flatness_target < 1.0):
            raise ValueError("flatness_target must lie in [0.5, 1.0)")
        if check_interval < 10:
            raise ValueError("check_interval_sweeps must be >= 10")
        if max_sweeps < check_interval:
            raise ValueError("max_sweeps_per_stage must be >= check_interval_sweeps")
        if n_temps < 20:
            raise ValueError("n_temps must be >= 20")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, int, dict[str, Any]], None] | None = None,
    ) -> SimulationResult:
        self.validate_config(physics_cfg, grid_cfg)

        J = float(physics_cfg.get("J", 1.0))
        t_min = float(physics_cfg.get("T_min", 0.8))
        t_max = float(physics_cfg.get("T_max", 4.5))

        L = int(grid_cfg.get("L", 6))
        ln_f_min = float(grid_cfg.get("ln_f_min", 1e-5))
        flatness_target = float(grid_cfg.get("flatness_target", 0.80))
        check_interval = int(grid_cfg.get("check_interval_sweeps", 100))
        max_sweeps = int(grid_cfg.get("max_sweeps_per_stage", 50000))
        n_temps = int(grid_cfg.get("n_temps", 120))

        n_spins = L * L
        (
            energies_unit,
            log_g,
            final_hist,
            stage_ln_f,
            stage_flatness,
            stage_sweeps,
        ) = _run_wang_landau_walk(
            L=L,
            ln_f_min=ln_f_min,
            flatness_target=flatness_target,
            check_interval_sweeps=check_interval,
            max_sweeps_per_stage=max_sweeps,
            seed=seed,
        )
        energies = energies_unit.astype(np.float64) * J
        if on_step is not None:
            on_step(1, 2, {"stage": "wang_landau_walk", "n_stages": int(stage_ln_f.size)})

        # Exact microcanonical sum-rule & bipartite symmetry diagnostics
        m_lg = float(np.max(log_g))
        log_total_states = m_lg + math.log(float(np.sum(np.exp(log_g - m_lg))))
        exact_log_total = float(n_spins) * math.log(2.0)
        state_count_log_rel_err = abs(log_total_states - exact_log_total) / exact_log_total
        dos_symmetry_rel_err = float(np.max(np.abs(log_g - log_g[::-1])) / exact_log_total)

        # Canonical reweighting across temperature grid vs. exact finite-L Kaufman benchmark
        temperatures = np.linspace(t_min, t_max, n_temps, dtype=np.float64)
        wl_thermo = reweight_canonical_from_dos(
            energies=energies,
            log_g=log_g,
            temperatures=temperatures,
            n_spins=n_spins,
        )
        exact_thermo = exact_kaufman_ising_2d_thermo(L=L, temperatures=temperatures, J=J)

        cv_wl = wl_thermo["specific_heat"]
        cv_exact = exact_thermo["specific_heat"]
        peak_idx_wl = int(np.argmax(cv_wl))
        peak_idx_exact = int(np.argmax(cv_exact))
        cv_peak_wl = float(cv_wl[peak_idx_wl])
        cv_peak_exact = float(cv_exact[peak_idx_exact])
        t_peak_wl = float(temperatures[peak_idx_wl])
        t_peak_exact = float(temperatures[peak_idx_exact])

        cv_peak_rel_err = abs(cv_peak_wl - cv_peak_exact) / max(cv_peak_exact, 1e-12)
        t_peak_rel_err = abs(t_peak_wl - t_peak_exact) / max(t_peak_exact, 1e-12)
        final_flatness = float(stage_flatness[-1]) if stage_flatness.size > 0 else 0.0
        flatness_deficit = max(0.0, flatness_target - final_flatness)

        # Entropy span per spin: (ln g(0) - ln g(E_min)) / N
        zero_idx = int(np.argmin(np.abs(energies_unit)))
        dos_entropy_span = float((log_g[zero_idx] - log_g[0]) / float(n_spins))

        if on_step is not None:
            on_step(2, 2, {"stage": "canonical_reweighting"})

        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data={
                "energies": energies,
                "log_g": log_g,
                "final_histogram": final_hist,
                "stage_ln_f": stage_ln_f,
                "stage_flatness": stage_flatness,
                "stage_sweeps": stage_sweeps,
                "temperatures": temperatures,
                "energy_per_spin": wl_thermo["energy_per_spin"],
                "specific_heat": cv_wl,
                "entropy_per_spin": wl_thermo["entropy_per_spin"],
                "free_energy_per_spin": wl_thermo["free_energy_per_spin"],
                "exact_energy_per_spin": exact_thermo["energy_per_spin"],
                "exact_specific_heat": cv_exact,
            },
            metadata={
                "L": L,
                "J": J,
                "n_spins": n_spins,
                "n_energy_levels": int(energies.size),
                "n_stages": int(stage_ln_f.size),
                "total_sweeps": int(np.sum(stage_sweeps)),
                "flatness_target": flatness_target,
                "final_flatness": final_flatness,
                "flatness_deficit": flatness_deficit,
                "log_total_states": log_total_states,
                "exact_log_total_states": exact_log_total,
                "state_count_log_rel_err": state_count_log_rel_err,
                "dos_symmetry_rel_err": dos_symmetry_rel_err,
                "cv_peak_wl": cv_peak_wl,
                "cv_peak_exact": cv_peak_exact,
                "t_peak_wl": t_peak_wl,
                "t_peak_exact": t_peak_exact,
                "cv_peak_rel_err": cv_peak_rel_err,
                "t_peak_rel_err": t_peak_rel_err,
                "dos_entropy_span": dos_entropy_span,
                "onsager_tc": ONSAGER_TC * J,
            },
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        meta = result.metadata
        state_err = float(meta["state_count_log_rel_err"])
        sym_err = float(meta["dos_symmetry_rel_err"])
        cv_err = float(meta["cv_peak_rel_err"])
        tp_err = float(meta["t_peak_rel_err"])
        flat_def = float(meta["flatness_deficit"])

        max_state = float(thresholds.get("max_state_count_log_rel_err", 0.03))
        max_sym = float(thresholds.get("max_dos_symmetry_rel_err", 0.04))
        max_cv = float(thresholds.get("max_cv_peak_rel_err", 0.08))
        max_tp = float(thresholds.get("max_t_peak_rel_err", 0.05))
        max_flat = float(thresholds.get("max_flatness_deficit", 0.05))

        warnings: list[str] = []
        if state_err > max_state:
            warnings.append(
                f"Microstate sum-rule log error {state_err:.3e} exceeds {max_state:.3e}"
            )
        if sym_err > max_sym:
            warnings.append(
                f"DOS bipartite symmetry error {sym_err:.3e} exceeds {max_sym:.3e}"
            )
        if cv_err > max_cv:
            warnings.append(
                f"Specific-heat peak relative error {cv_err:.3e} exceeds {max_cv:.3e}"
            )
        if tp_err > max_tp:
            warnings.append(
                f"Peak temperature relative error {tp_err:.3e} exceeds {max_tp:.3e}"
            )
        if flat_def > max_flat:
            warnings.append(
                f"Final histogram flatness deficit {flat_def:.3e} exceeds {max_flat:.3e}"
            )

        return AuditReport(
            passed=len(warnings) == 0,
            residuals={
                "state_count_log_rel_err": state_err,
                "dos_symmetry_rel_err": sym_err,
                "cv_peak_rel_err": cv_err,
                "t_peak_rel_err": tp_err,
                "flatness_deficit": flat_def,
            },
            thresholds={
                "max_state_count_log_rel_err": max_state,
                "max_dos_symmetry_rel_err": max_sym,
                "max_cv_peak_rel_err": max_cv,
                "max_t_peak_rel_err": max_tp,
                "max_flatness_deficit": max_flat,
            },
            warnings=warnings,
        )


class WLCvPeakObservable:
    """Peak specific heat C_v^max(L) from Wang-Landau canonical reweighting."""

    name = "statphys.wl_cv_peak"
    units = "k_B"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        del kwargs
        cv_wl = float(result.metadata["cv_peak_wl"])
        cv_ex = float(result.metadata["cv_peak_exact"])
        return ObservableValue(
            name=self.name,
            value=cv_wl,
            stderr=abs(cv_wl - cv_ex),
            units=self.units,
            latex_macro=r"\WLCvPeak",
        )


class WLTPeakObservable:
    """Pseudocritical specific-heat peak temperature T_peak(L) from Wang-Landau reweighting."""

    name = "statphys.wl_t_peak"
    units = "J/k_B"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        del kwargs
        t_wl = float(result.metadata["t_peak_wl"])
        t_ex = float(result.metadata["t_peak_exact"])
        return ObservableValue(
            name=self.name,
            value=t_wl,
            stderr=abs(t_wl - t_ex),
            units=self.units,
            latex_macro=r"\WLTPeak",
        )


class WLDOSEntropySpanObservable:
    """Microcanonical entropy span per spin (ln g(0) - ln g(E_min)) / N."""

    name = "statphys.wl_dos_entropy_span"
    units = "k_B"

    def compute(self, result: SimulationResult, **kwargs: Any) -> ObservableValue:
        del kwargs
        return ObservableValue(
            name=self.name,
            value=float(result.metadata["dos_entropy_span"]),
            stderr=float(result.metadata["state_count_log_rel_err"]),
            units=self.units,
            latex_macro=r"\WLEntropySpan",
        )
