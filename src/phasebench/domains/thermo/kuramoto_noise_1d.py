"""Stochastic Kuramoto Oscillator Synchronization solver (Sakaguchi-Kuramoto model).

Simulates an all-to-all ensemble of N globally coupled phase oscillators subject to
quenched natural frequencies and additive Gaussian white thermal noise:

    d(theta_j) = [omega_j + (K / N) * sum_k sin(theta_k - theta_j)] dt + sqrt(2 * D) dW_j(t)

Using the exact complex Kuramoto order parameter:

    R(t) * exp(i * psi(t)) = (1 / N) * sum_k exp(i * theta_k(t))

the mean-field coupling reduces to O(N) per time step:

    d(theta_j) = [omega_j + K * R(t) * sin(psi(t) - theta_j)] dt + sqrt(2 * D) dW_j(t)

Time integration uses the stochastic Heun (predictor-corrector RK2) scheme for additive
noise, which is second-order accurate in the deterministic drift while remaining fast in
pure NumPy.

Exact thermodynamic-limit benchmarks (N -> infinity):
  - Lorentzian (Cauchy) natural frequencies g(omega) = (gamma / pi) / (omega^2 + gamma^2):
      * Exact Sakaguchi-Kuramoto critical coupling:  K_c = 2 * (gamma + D)
      * Exact steady-state order parameter R_exact(K, gamma, D) obtained from the
        Risken/Sakaguchi Fourier continued fraction:
            (D * n + gamma) * c_n = (K * R / 2) * (c_{n-1} - c_{n+1}),  c_0 = 1,  R = c_1.
        In the noiseless limit (D = 0) this reduces to R = sqrt(1 - 2 * gamma / K) for K > 2*gamma.
        In the identical-oscillator limit (gamma = 0, D > 0) it reduces to the exact
        equilibrium self-consistency equation R = I_1(K * R / D) / I_0(K * R / D).
  - Gaussian natural frequencies g(omega) = N(0, gamma^2):
      * Exact critical coupling K_c = 2 / [sqrt(pi / 2) / gamma * erfcx(D / (sqrt(2) * gamma))].
  - Stochastic thermodynamics (nonequilibrium entropy production):
      * Because the coupling force derives from the symmetric potential
        V(theta) = -(K / 2N) sum_{j,k} cos(theta_j - theta_k) while the quenched natural
        frequencies omega_j act as non-conservative torques, the steady-state medium
        entropy production rate per oscillator (in units of k_B / time, with k_B T = D) is:
            sigma_dot = (1 / (N * D)) * sum_j omega_j * <d(theta_j)/dt> >= 0.
      * Uncoupled limit (K = 0, D > 0): sigma_dot = <omega^2> / D.
      * Identical-oscillator limit (omega_j = 0, D > 0): detailed balance holds and sigma_dot = 0.
      * Above K_c, frequency locking suppresses entropy production relative to the uncoupled gas.

References:
  - Kuramoto, Lecture Notes in Physics 39, 420 (1975)
  - Sakaguchi, Prog. Theor. Phys. 79, 39 (1988), DOI: 10.1143/PTP.79.39
  - Acebron, Bonilla, Perez Vicente, Ritort & Spigler, Rev. Mod. Phys. 77, 137 (2005),
    DOI: 10.1103/RevModPhys.77.137
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from scipy.optimize import brentq
from scipy.special import erfcx, iv

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult


def exact_sakaguchi_kc(freq_width: float, noise_d: float, freq_dist: str = "lorentzian") -> float:
    """Return the exact thermodynamic-limit critical coupling K_c.

    Parameters
    ----------
    freq_width:
        Half-width gamma (Lorentzian) or standard deviation sigma (Gaussian) of the
        natural frequency distribution. Ignored when ``freq_dist == "identical"``.
    noise_d:
        Phase diffusion coefficient D >= 0 (temperature k_B T = D in unit-mobility units).
    freq_dist:
        One of ``"lorentzian"``, ``"gaussian"``, or ``"identical"``.
    """
    dist = str(freq_dist).lower()
    d_val = max(0.0, float(noise_d))
    g_val = max(0.0, float(freq_width))

    if dist == "identical" or g_val == 0.0:
        return 2.0 * d_val

    if dist == "lorentzian":
        return 2.0 * (g_val + d_val)

    if dist == "gaussian":
        if d_val == 0.0:
            return math.sqrt(8.0 / math.pi) * g_val
        integral = math.sqrt(math.pi / 2.0) / g_val * float(erfcx(d_val / (math.sqrt(2.0) * g_val)))
        return 2.0 / integral

    raise ValueError(f"Unsupported freq_dist: {freq_dist!r}")


def _lorentzian_first_fourier_mode(
    mean_field_kr: float,
    freq_width: float,
    noise_d: float,
    n_terms: int = 40,
) -> float:
    """Evaluate c_1 = <cos(theta)> averaged over Lorentzian g(omega) via continued fraction.

    Solves the exact stationary Fokker-Planck recurrence at the upper-half-plane pole
    omega = +i * gamma:
        (D * n + gamma) * c_n = (K * R / 2) * (c_{n-1} - c_{n+1}),  c_0 = 1.
    """
    a = 0.5 * float(mean_field_kr)
    if a <= 0.0:
        return 0.0
    # Backward evaluation of ratio s_n = c_n / c_{n-1} from n = n_terms down to 1
    ratio = 0.0
    for n in range(n_terms, 0, -1):
        denom = float(noise_d) * float(n) + float(freq_width) + a * ratio
        ratio = a / denom
    return float(ratio)


def exact_sakaguchi_order_parameter(
    coupling_k: float,
    freq_width: float,
    noise_d: float,
    freq_dist: str = "lorentzian",
) -> float:
    """Return the exact thermodynamic-limit steady-state order parameter R_exact.

    Supports ``"lorentzian"`` (arbitrary K, gamma, D via Sakaguchi continued fraction),
    ``"identical"`` (exact modified Bessel self-consistency R = I_1(KR/D)/I_0(KR/D)),
    and ``"gaussian"`` (exact numerical quadrature for D = 0, or mean-field estimate).
    """
    k_val = float(coupling_k)
    g_val = max(0.0, float(freq_width))
    d_val = max(0.0, float(noise_d))
    dist = str(freq_dist).lower()

    k_c = exact_sakaguchi_kc(g_val, d_val, dist)
    if k_val <= k_c:
        return 0.0

    if dist == "identical" or g_val == 0.0:
        if d_val == 0.0:
            return 1.0

        def residual_identical(r_val: float) -> float:
            x = k_val * r_val / d_val
            return float(iv(1, x) / iv(0, x)) - r_val

        return float(brentq(residual_identical, 1.0e-12, 1.0 - 1.0e-12, xtol=1.0e-12))

    if dist == "lorentzian":
        if d_val == 0.0:
            return math.sqrt(max(0.0, 1.0 - 2.0 * g_val / k_val))

        def residual_lorentzian(r_val: float) -> float:
            return _lorentzian_first_fourier_mode(k_val * r_val, g_val, d_val) - r_val

        return float(brentq(residual_lorentzian, 1.0e-12, 1.0 - 1.0e-12, xtol=1.0e-12))

    if dist == "gaussian":
        # Exact self-consistency at D = 0: 1 = K * int_{-1}^{1} sqrt(1 - u^2) g(K R u) du
        u_grid = np.linspace(-1.0, 1.0, 401)
        weights = np.sqrt(np.maximum(0.0, 1.0 - u_grid * u_grid))
        if d_val == 0.0:
            def residual_gauss_zero_noise(r_val: float) -> float:
                omega = k_val * r_val * u_grid
                g_vals = np.exp(-0.5 * np.square(omega / g_val)) / (math.sqrt(2.0 * math.pi) * g_val)
                rhs = k_val * float(np.trapezoid(weights * g_vals, u_grid))
                return rhs - 1.0

            return float(brentq(residual_gauss_zero_noise, 1.0e-9, 1.0 - 1.0e-9, xtol=1.0e-10))

        # General Gaussian with D > 0: integrate c_1(omega) against g(omega) on Gauss-Hermite nodes
        nodes, gh_weights = np.polynomial.hermite.hermgauss(48)
        omegas = math.sqrt(2.0) * g_val * nodes
        prob_w = gh_weights / math.sqrt(math.pi)

        def residual_gauss_noisy(r_val: float) -> float:
            a = 0.5 * k_val * r_val
            ratio = np.zeros_like(omegas, dtype=np.complex128)
            for n in range(32, 0, -1):
                denom = (d_val * float(n) - 1j * omegas) + a * ratio
                ratio = a / denom
            return float(np.sum(prob_w * np.real(ratio))) - r_val

        return float(brentq(residual_gauss_noisy, 1.0e-10, 1.0 - 1.0e-10, xtol=1.0e-10))

    raise ValueError(f"Unsupported freq_dist: {freq_dist!r}")


def _sample_natural_frequencies(
    n_oscillators: int,
    freq_width: float,
    freq_dist: str,
    omega_clip_factor: float = 16.0,
) -> np.ndarray:
    """Generate deterministic zero-mean stratified natural frequencies omega_j.

    Stratified quantile sampling eliminates sample-to-sample frequency-mean drift and
    gives clean finite-N convergence to the thermodynamic-limit Sakaguchi curve.
    For Lorentzian (Cauchy) frequencies, extreme outer quantiles are smoothly capped at
    ``+/- omega_clip_factor * freq_width`` so the explicit time step remains well resolved.
    """
    dist = str(freq_dist).lower()
    g_val = float(freq_width)
    if dist == "identical" or g_val == 0.0:
        return np.zeros(n_oscillators, dtype=np.float64)

    # Symmetric quantile grid u_j in (0, 1)
    quantiles = (np.arange(n_oscillators, dtype=np.float64) + 0.5) / float(n_oscillators)
    if dist == "lorentzian":
        omegas = g_val * np.tan(math.pi * (quantiles - 0.5))
        max_omega = float(omega_clip_factor) * g_val
        omegas = np.clip(omegas, -max_omega, max_omega)
    elif dist == "gaussian":
        from scipy.special import erfinv

        omegas = math.sqrt(2.0) * g_val * erfinv(2.0 * quantiles - 1.0)
    else:
        raise ValueError(f"Unsupported freq_dist: {freq_dist!r}")

    # Enforce exact zero-mean co-moving frame
    omegas = omegas - float(np.mean(omegas))
    return omegas.astype(np.float64)


def _block_stderr(series: np.ndarray, n_blocks: int = 8) -> float:
    """Estimate standard error of the time average using non-overlapping blocks."""
    arr = np.asarray(series, dtype=np.float64)
    if arr.size < 2 * n_blocks:
        return float(np.std(arr, ddof=1) / math.sqrt(max(1, arr.size))) if arr.size > 1 else 0.0
    usable = (arr.size // n_blocks) * n_blocks
    block_means = arr[:usable].reshape(n_blocks, -1).mean(axis=1)
    return float(np.std(block_means, ddof=1) / math.sqrt(float(n_blocks)))


class KuramotoNoise1DSolver:
    """All-to-all stochastic Kuramoto oscillator synchronization solver (Heun SDE)."""

    name = "thermo.kuramoto_noise_1d"
    domain = "thermo"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        """Validate coupling, noise strength, frequency distribution, and integration grid."""
        coupling_k = float(physics_cfg.get("coupling_K", 3.0))
        if coupling_k < 0.0:
            raise ValueError("physics.coupling_K must be >= 0")

        noise_d = float(physics_cfg.get("noise_D", 0.3))
        if noise_d < 0.0:
            raise ValueError("physics.noise_D must be >= 0")

        freq_width = float(physics_cfg.get("freq_width", 0.5))
        if freq_width < 0.0:
            raise ValueError("physics.freq_width must be >= 0")

        freq_dist = str(physics_cfg.get("freq_dist", "lorentzian")).lower()
        if freq_dist not in ("lorentzian", "gaussian", "identical"):
            raise ValueError("physics.freq_dist must be 'lorentzian', 'gaussian', or 'identical'")

        n_osc = int(grid_cfg.get("n_oscillators", 400))
        if n_osc < 16:
            raise ValueError("grid.n_oscillators must be >= 16")

        dt = float(grid_cfg.get("dt", 0.02))
        if not (0.0 < dt <= 0.1):
            raise ValueError("grid.dt must lie in (0, 0.1]")

        n_steps = int(grid_cfg.get("n_steps", 2000))
        if n_steps < 100:
            raise ValueError("grid.n_steps must be >= 100")

        burn_in_frac = float(grid_cfg.get("burn_in_frac", 0.4))
        if not (0.05 <= burn_in_frac <= 0.85):
            raise ValueError("grid.burn_in_frac must lie in [0.05, 0.85]")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, dict[str, float]], None] | None = None,
    ) -> SimulationResult:
        """Integrate the stochastic Kuramoto SDE and measure synchronization & dissipation."""
        self.validate_config(physics_cfg, grid_cfg)

        coupling_k = float(physics_cfg.get("coupling_K", 3.0))
        noise_d = float(physics_cfg.get("noise_D", 0.3))
        freq_width = float(physics_cfg.get("freq_width", 0.5))
        freq_dist = str(physics_cfg.get("freq_dist", "lorentzian")).lower()

        n_osc = int(grid_cfg.get("n_oscillators", 400))
        dt = float(grid_cfg.get("dt", 0.02))
        n_steps = int(grid_cfg.get("n_steps", 2000))
        burn_in_frac = float(grid_cfg.get("burn_in_frac", 0.4))
        burn_in_steps = max(10, int(round(burn_in_frac * n_steps)))
        measure_steps = n_steps - burn_in_steps

        rng = np.random.default_rng(int(seed))
        omegas = _sample_natural_frequencies(n_osc, freq_width, freq_dist)
        freq_symmetry_err = abs(float(np.mean(omegas)))

        # Start from uniform random phases on [0, 2*pi)
        theta = rng.uniform(0.0, 2.0 * math.pi, size=n_osc)
        theta_unwrapped = theta.copy()

        times = np.arange(n_steps + 1, dtype=np.float64) * dt
        order_r_t = np.zeros(n_steps + 1, dtype=np.float64)
        order_psi_t = np.zeros(n_steps + 1, dtype=np.float64)

        # Initial order parameter
        z0 = np.mean(np.exp(1j * theta))
        order_r_t[0] = float(np.abs(z0))
        order_psi_t[0] = float(np.angle(z0))

        sqrt_2d_dt = math.sqrt(2.0 * noise_d * dt) if noise_d > 0.0 else 0.0
        max_r_bounds_viol = 0.0

        # Track unwrapped phase displacement during the steady-state measurement window
        theta_at_burn_in: np.ndarray | None = None
        ep_inst_series = np.zeros(measure_steps, dtype=np.float64)

        for step in range(n_steps):
            if step == burn_in_steps:
                theta_at_burn_in = theta_unwrapped.copy()

            # Drift at current state using exact O(N) mean-field order parameter
            cos_th = np.cos(theta)
            sin_th = np.sin(theta)
            mean_cos = float(np.mean(cos_th))
            mean_sin = float(np.mean(sin_th))
            # K * R * sin(psi - theta_j) = K * (mean_sin * cos_j - mean_cos * sin_j)
            drift_1 = omegas + coupling_k * (mean_sin * cos_th - mean_cos * sin_th)

            if sqrt_2d_dt > 0.0:
                d_noise = sqrt_2d_dt * rng.standard_normal(n_osc)
            else:
                d_noise = 0.0

            # Heun predictor step
            theta_pred = theta + drift_1 * dt + d_noise
            cos_p = np.cos(theta_pred)
            sin_p = np.sin(theta_pred)
            mean_cos_p = float(np.mean(cos_p))
            mean_sin_p = float(np.mean(sin_p))
            drift_2 = omegas + coupling_k * (mean_sin_p * cos_p - mean_cos_p * sin_p)

            # Heun corrector increment (preserves unwrapped phase for velocity & work)
            d_theta = 0.5 * (drift_1 + drift_2) * dt + d_noise
            theta_unwrapped = theta_unwrapped + d_theta
            theta = np.mod(theta_unwrapped, 2.0 * math.pi)

            # Order parameter at step + 1
            mean_cos_new = float(np.mean(np.cos(theta)))
            mean_sin_new = float(np.mean(np.sin(theta)))
            r_now = math.hypot(mean_cos_new, mean_sin_new)
            psi_now = math.atan2(mean_sin_new, mean_cos_new)
            order_r_t[step + 1] = r_now
            order_psi_t[step + 1] = psi_now

            r_viol = max(0.0, -r_now, r_now - 1.0 - 1.0e-12)
            if r_viol > max_r_bounds_viol:
                max_r_bounds_viol = r_viol

            if step >= burn_in_steps:
                # Stratonovich work rate: omega_j * d_theta_j / dt
                # Since omega_j is constant, Ito and Stratonovich products are identical.
                if noise_d > 0.0:
                    ep_inst_series[step - burn_in_steps] = float(
                        np.mean(omegas * (d_theta / dt)) / noise_d
                    )
                else:
                    ep_inst_series[step - burn_in_steps] = 0.0

            if on_step is not None and ((step + 1) % max(1, n_steps // 10) == 0 or step == n_steps - 1):
                on_step(step + 1, {"order_parameter_R": r_now})

        assert theta_at_burn_in is not None
        measure_duration = float(measure_steps) * dt
        effective_velocities = (theta_unwrapped - theta_at_burn_in) / measure_duration

        # Steady-state observables and block-averaged uncertainties
        r_steady_series = order_r_t[burn_in_steps:]
        order_r_mean = float(np.mean(r_steady_series))
        order_r_stderr = _block_stderr(r_steady_series, n_blocks=8)

        if noise_d > 0.0:
            entropy_prod_rate = float(np.mean(omegas * effective_velocities) / noise_d)
            entropy_prod_stderr = _block_stderr(ep_inst_series, n_blocks=8)
            uncoupled_ep_rate = float(np.mean(np.square(omegas)) / noise_d)
        else:
            entropy_prod_rate = 0.0
            entropy_prod_stderr = 0.0
            uncoupled_ep_rate = 0.0

        # Exact analytical benchmarks
        k_c_exact = exact_sakaguchi_kc(freq_width, noise_d, freq_dist)
        r_exact = exact_sakaguchi_order_parameter(coupling_k, freq_width, noise_d, freq_dist)

        # Physical invariant residuals stored in data for audit()
        finite_state_error = (
            0.0
            if (np.all(np.isfinite(theta)) and np.all(np.isfinite(order_r_t)))
            else 1.0
        )
        phase_wrap_error = float(
            max(0.0, float(-np.min(theta)), float(np.max(theta) - 2.0 * math.pi))
        )
        second_law_violation = float(max(0.0, -entropy_prod_rate))

        data: dict[str, np.ndarray] = {
            "times": times,
            "order_r_t": order_r_t,
            "order_psi_t": order_psi_t,
            "omegas": omegas,
            "final_phases": theta,
            "effective_velocities": effective_velocities,
            "coupling_K": np.asarray(coupling_k, dtype=np.float64),
            "noise_D": np.asarray(noise_d, dtype=np.float64),
            "freq_width": np.asarray(freq_width, dtype=np.float64),
            "freq_dist_code": np.asarray(
                0 if freq_dist == "lorentzian" else (1 if freq_dist == "gaussian" else 2),
                dtype=np.int64,
            ),
            "n_oscillators": np.asarray(n_osc, dtype=np.int64),
            "burn_in_time": np.asarray(float(burn_in_steps) * dt, dtype=np.float64),
            "order_r_mean": np.asarray(order_r_mean, dtype=np.float64),
            "order_r_stderr": np.asarray(order_r_stderr, dtype=np.float64),
            "k_c_exact": np.asarray(k_c_exact, dtype=np.float64),
            "r_exact": np.asarray(r_exact, dtype=np.float64),
            "entropy_prod_rate": np.asarray(entropy_prod_rate, dtype=np.float64),
            "entropy_prod_stderr": np.asarray(entropy_prod_stderr, dtype=np.float64),
            "uncoupled_ep_rate": np.asarray(uncoupled_ep_rate, dtype=np.float64),
            "order_param_bounds_violation": np.asarray(float(max_r_bounds_viol), dtype=np.float64),
            "second_law_violation": np.asarray(second_law_violation, dtype=np.float64),
            "phase_wrap_error": np.asarray(float(max(phase_wrap_error, finite_state_error)), dtype=np.float64),
            "frequency_symmetry_error": np.asarray(float(freq_symmetry_err), dtype=np.float64),
        }

        metadata = {
            "solver": self.name,
            "freq_dist": freq_dist,
            "coupling_K": coupling_k,
            "noise_D": noise_d,
            "freq_width": freq_width,
            "n_oscillators": n_osc,
            "dt": dt,
            "n_steps": n_steps,
            "seed": int(seed),
            "k_c_exact": k_c_exact,
            "r_exact": r_exact,
            "order_r_mean": order_r_mean,
            "entropy_prod_rate": entropy_prod_rate,
        }
        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data=data,
            metadata=metadata,
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        """Audit R(t) in [0, 1], thermodynamic Second Law, phase wrapping, and frame symmetry."""
        residuals = {
            "order_param_bounds_violation": float(result.data["order_param_bounds_violation"]),
            "second_law_violation": float(result.data["second_law_violation"]),
            "phase_wrap_error": float(result.data["phase_wrap_error"]),
            "frequency_symmetry_error": float(result.data["frequency_symmetry_error"]),
        }
        defaults = {
            "order_param_bounds_violation": 1.0e-12,
            "second_law_violation": 1.0e-2,
            "phase_wrap_error": 1.0e-12,
            "frequency_symmetry_error": 1.0e-12,
        }
        effective_thresholds = {
            key: float(thresholds.get(key, default_val))
            for key, default_val in defaults.items()
        }
        warnings: list[str] = []
        passed = True
        for key, residual in residuals.items():
            limit = effective_thresholds[key]
            if not math.isfinite(residual) or residual > limit:
                passed = False
                warnings.append(f"{key}={residual:.3e} exceeds threshold {limit:.3e}")

        return AuditReport(
            passed=passed,
            residuals=residuals,
            thresholds=effective_thresholds,
            warnings=tuple(warnings),
        )


class KuramotoOrderParameterObservable:
    """Steady-state synchronization order parameter R = |<exp(i * theta)>|."""

    name = "thermo.kuramoto_order_parameter"
    domain = "thermo"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        return ObservableValue(
            name=self.name,
            value=float(result.data["order_r_mean"]),
            units="dimensionless",
            stderr=float(result.data["order_r_stderr"]),
            latex_macro=r"\KuramotoOrderParameter",
        )


class KuramotoCriticalCouplingObservable:
    """Exact Sakaguchi-Kuramoto critical coupling K_c = 2 * (gamma + D)."""

    name = "thermo.kuramoto_critical_coupling"
    domain = "thermo"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        return ObservableValue(
            name=self.name,
            value=float(result.data["k_c_exact"]),
            units="rad/time",
            stderr=0.0,
            latex_macro=r"\KuramotoCriticalCoupling",
        )


class KuramotoEntropyProductionObservable:
    """Steady-state nonequilibrium entropy production rate per oscillator sigma_dot."""

    name = "thermo.kuramoto_entropy_production"
    domain = "thermo"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        return ObservableValue(
            name=self.name,
            value=float(result.data["entropy_prod_rate"]),
            units="k_B/time",
            stderr=float(result.data["entropy_prod_stderr"]),
            latex_macro=r"\KuramotoEntropyProduction",
        )
