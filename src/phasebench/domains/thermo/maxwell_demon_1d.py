"""1D feedback-controlled Brownian Maxwell's demon (Sagawa-Ueda information engine).

Simulates an overdamped Brownian particle in a 1D harmonic trap subjected to noisy
binary position measurement (error rate epsilon) and instantaneous feedback trap shift
(+-Delta lambda), followed by overdamped Langevin thermal relaxation. Audits the exact
Sagawa-Ueda generalized Jarzynski equality <exp(-beta*W - I)> = 1, generalized second
law <W_ext> <= k_B T <I>, exact mutual information, and post-feedback equipartition.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult


def sagawa_ueda_exact_mutual_info(error_rate: float) -> float:
    """Exact Shannon mutual information <I> = ln 2 - H_b(epsilon) in nats."""
    eps = float(error_rate)
    if eps <= 0.0:
        return math.log(2.0)
    if eps >= 0.5:
        return 0.0
    hb = -(eps * math.log(eps) + (1.0 - eps) * math.log(1.0 - eps))
    return max(0.0, math.log(2.0) - hb)


def sagawa_ueda_optimal_shift(stiffness: float, temperature: float, error_rate: float) -> float:
    """Exact optimal feedback trap shift Delta lambda* maximizing extracted work."""
    sigma = math.sqrt(float(temperature) / float(stiffness))
    return (1.0 - 2.0 * float(error_rate)) * sigma * math.sqrt(2.0 / math.pi)


def sagawa_ueda_exact_work(
    stiffness: float,
    temperature: float,
    trap_shift: float,
    error_rate: float,
) -> float:
    """Exact mean extracted work <W_ext> for binary threshold feedback in a harmonic trap."""
    k = float(stiffness)
    t = float(temperature)
    dl = float(trap_shift)
    eps = float(error_rate)
    sigma = math.sqrt(t / k)
    return k * dl * (1.0 - 2.0 * eps) * sigma * math.sqrt(2.0 / math.pi) - 0.5 * k * dl * dl


def sagawa_ueda_exact_efficacy(
    stiffness: float,
    temperature: float,
    trap_shift: float,
    error_rate: float,
) -> float:
    """Exact Sagawa-Ueda feedback efficacy gamma = <exp(-beta*W)> = 1 + (1-2*eps)*erf(dl/(sqrt(2)*sigma))."""
    sigma = math.sqrt(float(temperature) / float(stiffness))
    z = float(trap_shift) / (math.sqrt(2.0) * sigma)
    return 1.0 + (1.0 - 2.0 * float(error_rate)) * math.erf(z)


def sagawa_ueda_exact_gje(
    stiffness: float,
    temperature: float,
    trap_shift: float,
    error_rate: float,
) -> float:
    """Exact <exp(-beta*W - I)> accounting for absolute irreversibility at error_rate == 0.

    For any non-singular measurement (error_rate > 0), <exp(-beta*W - I)> == 1 identically
    (Sagawa & Ueda, PRL 104, 090602 (2010)). At error_rate == 0, the zero-probability error
    branch introduces the exact Murashita-Funo-Ueda absolute irreversibility deficit
    lambda_S = 0.5 * erfc(Delta_lambda / (sqrt(2) * sigma)), giving 1 - lambda_S.
    """
    if float(error_rate) > 0.0:
        return 1.0
    sigma = math.sqrt(float(temperature) / float(stiffness))
    z = float(trap_shift) / (math.sqrt(2.0) * sigma)
    return 0.5 * (1.0 + math.erf(z))


class MaxwellDemon1DSolver:
    """Overdamped 1D harmonic-trap feedback information engine (Sagawa-Ueda 2010)."""

    name = "thermo.maxwell_demon_1d"
    domain = "thermo"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        k = float(physics_cfg.get("stiffness", -1.0))
        t = float(physics_cfg.get("temperature", -1.0))
        dl = float(physics_cfg.get("trap_shift", -1.0))
        eps = float(physics_cfg.get("error_rate", -1.0))
        gamma = float(physics_cfg.get("gamma", 1.0))
        if k <= 0.0:
            raise ValueError(f"stiffness must be > 0, got {k}")
        if t <= 0.0:
            raise ValueError(f"temperature must be > 0, got {t}")
        if dl < 0.0:
            raise ValueError(f"trap_shift must be >= 0, got {dl}")
        if not (0.0 <= eps <= 0.5):
            raise ValueError(f"error_rate must lie in [0, 0.5], got {eps}")
        if gamma <= 0.0:
            raise ValueError(f"gamma must be > 0, got {gamma}")

        n_traj = int(grid_cfg.get("n_trajectories", 0))
        n_relax = int(grid_cfg.get("n_relax_steps", 0))
        dt = float(grid_cfg.get("dt", -1.0))
        if n_traj < 200:
            raise ValueError(f"n_trajectories must be >= 200, got {n_traj}")
        if n_relax < 10:
            raise ValueError(f"n_relax_steps must be >= 10, got {n_relax}")
        if dt <= 0.0 or (k * dt / gamma) >= 0.5:
            raise ValueError(f"dt must satisfy 0 < k*dt/gamma < 0.5, got dt={dt}")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
    ) -> SimulationResult:
        self.validate_config(physics_cfg, grid_cfg)
        k = float(physics_cfg["stiffness"])
        t = float(physics_cfg["temperature"])
        dl = float(physics_cfg["trap_shift"])
        eps = float(physics_cfg["error_rate"])
        gamma = float(physics_cfg.get("gamma", 1.0))

        n_traj = int(grid_cfg["n_trajectories"])
        n_relax = int(grid_cfg["n_relax_steps"])
        dt = float(grid_cfg["dt"])

        rng = np.random.default_rng(int(seed))
        beta = 1.0 / t
        sigma = math.sqrt(t / k)

        # 1. Equilibrium sampling in U(x; 0) = 0.5 * k * x^2
        x0 = rng.normal(0.0, sigma, size=n_traj)
        true_sign = np.where(x0 >= 0.0, 1.0, -1.0)

        # 2. Noisy binary measurement m in {-1, +1} with flip probability eps
        if eps <= 0.0:
            is_error = np.zeros(n_traj, dtype=bool)
        elif eps >= 0.5:
            is_error = rng.random(n_traj) < 0.5
        else:
            is_error = rng.random(n_traj) < eps
        meas = np.where(is_error, -true_sign, true_sign)

        # Trajectory-level pointwise mutual information I(x0; m)
        if eps <= 0.0:
            mi_traj = np.full(n_traj, math.log(2.0), dtype=np.float64)
        elif eps >= 0.5:
            mi_traj = np.zeros(n_traj, dtype=np.float64)
        else:
            mi_traj = np.where(
                is_error,
                math.log(2.0 * eps),
                math.log(2.0 * (1.0 - eps)),
            )

        # 3. Instantaneous feedback trap shift lambda_1 = m * dl
        lam1 = meas * dl
        w_ext = k * lam1 * x0 - 0.5 * k * dl * dl

        # 4. Overdamped Langevin thermal relaxation in shifted trap U(x; lam1)
        x = x0.copy()
        drift_fac = (k / gamma) * dt
        noise_std = math.sqrt(2.0 * t * dt / gamma)
        for _ in range(n_relax):
            x = x - drift_fac * (x - lam1) + noise_std * rng.standard_normal(n_traj)

        final_potential_mean = float(0.5 * k * np.mean((x - lam1) ** 2))
        equipartition_target = 0.5 * t

        # 5. Exponential averages (naive Jarzynski efficacy gamma vs. Sagawa-Ueda GJE)
        exp_naive = np.exp(beta * w_ext)
        exp_gje = np.exp(beta * w_ext - mi_traj)

        w_mean = float(np.mean(w_ext))
        w_stderr = float(np.std(w_ext, ddof=1) / math.sqrt(n_traj))
        mi_mean = float(np.mean(mi_traj))
        mi_stderr = float(np.std(mi_traj, ddof=1) / math.sqrt(n_traj))

        gamma_sim = float(np.mean(exp_naive))
        gamma_stderr = float(np.std(exp_naive, ddof=1) / math.sqrt(n_traj))
        gje_sim = float(np.mean(exp_gje))
        gje_stderr = float(np.std(exp_gje, ddof=1) / math.sqrt(n_traj))

        mi_exact = sagawa_ueda_exact_mutual_info(eps)
        w_exact = sagawa_ueda_exact_work(k, t, dl, eps)
        dl_opt = sagawa_ueda_optimal_shift(k, t, eps)
        gamma_exact = sagawa_ueda_exact_efficacy(k, t, dl, eps)
        gje_exact = sagawa_ueda_exact_gje(k, t, dl, eps)

        if mi_mean > 1e-9:
            info_eff = w_mean / (t * mi_mean)
            info_eff_stderr = w_stderr / (t * mi_mean)
        else:
            info_eff = 0.0
            info_eff_stderr = 0.0

        # Cumulative convergence curves (log-spaced prefix sizes)
        n_pts = 32
        prefix_ns = np.unique(
            np.geomspace(min(100, n_traj), n_traj, n_pts).astype(np.int64)
        )
        cum_naive = np.cumsum(exp_naive)[prefix_ns - 1] / prefix_ns
        cum_gje = np.cumsum(exp_gje)[prefix_ns - 1] / prefix_ns

        # Work histograms split by correct vs. error measurement
        w_lo = float(np.percentile(w_ext, 0.5))
        w_hi = float(np.percentile(w_ext, 99.5))
        if w_hi - w_lo < 1e-6:
            w_lo, w_hi = w_mean - 1.0, w_mean + 1.0
        hist_edges = np.linspace(w_lo, w_hi, 41)
        hist_centers = 0.5 * (hist_edges[:-1] + hist_edges[1:])
        bin_w = float(hist_edges[1] - hist_edges[0])

        w_correct = w_ext[~is_error]
        w_err = w_ext[is_error]
        counts_correct, _ = np.histogram(w_correct, bins=hist_edges)
        counts_err, _ = np.histogram(w_err, bins=hist_edges)
        pdf_correct = counts_correct.astype(np.float64) / (n_traj * bin_w)
        pdf_error = counts_err.astype(np.float64) / (n_traj * bin_w)

        data: dict[str, Any] = {
            "stiffness": np.asarray(k, dtype=np.float64),
            "temperature": np.asarray(t, dtype=np.float64),
            "trap_shift": np.asarray(dl, dtype=np.float64),
            "error_rate": np.asarray(eps, dtype=np.float64),
            "gamma": np.asarray(gamma, dtype=np.float64),
            "n_trajectories": np.asarray(n_traj, dtype=np.int64),
            "work_mean": np.asarray(w_mean, dtype=np.float64),
            "work_stderr": np.asarray(w_stderr, dtype=np.float64),
            "exact_work": np.asarray(w_exact, dtype=np.float64),
            "optimal_shift": np.asarray(dl_opt, dtype=np.float64),
            "mutual_info_mean": np.asarray(mi_mean, dtype=np.float64),
            "mutual_info_stderr": np.asarray(mi_stderr, dtype=np.float64),
            "exact_mutual_info": np.asarray(mi_exact, dtype=np.float64),
            "info_efficiency": np.asarray(info_eff, dtype=np.float64),
            "info_efficiency_stderr": np.asarray(info_eff_stderr, dtype=np.float64),
            "efficacy_sim": np.asarray(gamma_sim, dtype=np.float64),
            "efficacy_stderr": np.asarray(gamma_stderr, dtype=np.float64),
            "efficacy_exact": np.asarray(gamma_exact, dtype=np.float64),
            "gje_sim": np.asarray(gje_sim, dtype=np.float64),
            "gje_stderr": np.asarray(gje_stderr, dtype=np.float64),
            "gje_exact": np.asarray(gje_exact, dtype=np.float64),
            "final_potential_mean": np.asarray(final_potential_mean, dtype=np.float64),
            "equipartition_target": np.asarray(equipartition_target, dtype=np.float64),
            "prefix_ns": prefix_ns,
            "cum_naive": cum_naive,
            "cum_gje": cum_gje,
            "hist_centers": hist_centers,
            "hist_edges": hist_edges,
            "pdf_correct": pdf_correct,
            "pdf_error": pdf_error,
        }
        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data=data,
            metadata={
                "solver": self.name,
                "stiffness": k,
                "temperature": t,
                "trap_shift": dl,
                "error_rate": eps,
                "seed": int(seed),
            },
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        t = float(result.data["temperature"])
        w_mean = float(result.data["work_mean"])
        mi_mean = float(result.data["mutual_info_mean"])
        mi_exact = float(result.data["exact_mutual_info"])
        gje_sim = float(result.data["gje_sim"])
        gje_exact = float(result.data.get("gje_exact", 1.0))
        u_final = float(result.data["final_potential_mean"])
        u_target = float(result.data["equipartition_target"])

        sagawa_ueda_gje_error = abs(gje_sim - gje_exact)
        second_law_info_violation = max(0.0, w_mean - t * mi_mean)
        mutual_info_error = abs(mi_mean - mi_exact)
        relaxation_equipartition_error = abs(u_final - u_target) / max(abs(u_target), 1e-12)

        residuals = {
            "sagawa_ueda_gje_error": sagawa_ueda_gje_error,
            "second_law_info_violation": second_law_info_violation,
            "mutual_info_error": mutual_info_error,
            "relaxation_equipartition_error": relaxation_equipartition_error,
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


class DemonExtractedWorkObservable:
    """Mean extracted work <W_ext> per feedback cycle."""

    name = "thermo.demon_extracted_work"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        return ObservableValue(
            name=self.name,
            value=float(result.data["work_mean"]),
            stderr=float(result.data["work_stderr"]),
            units="k_B T",
            latex_macro="DemonExtractedWork",
        )


class DemonMutualInfoObservable:
    """Mean measurement mutual information <I(x; m)> in nats."""

    name = "thermo.demon_mutual_info"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        return ObservableValue(
            name=self.name,
            value=float(result.data["mutual_info_mean"]),
            stderr=float(result.data["mutual_info_stderr"]),
            units="nats",
            latex_macro="DemonMutualInfo",
        )


class DemonInfoEfficiencyObservable:
    """Information-to-work conversion efficiency eta_info = <W_ext> / (k_B T <I>)."""

    name = "thermo.demon_info_efficiency"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        return ObservableValue(
            name=self.name,
            value=float(result.data["info_efficiency"]),
            stderr=float(result.data["info_efficiency_stderr"]),
            units="1",
            latex_macro="DemonInfoEff",
        )
