"""2D Gross-Pitaevskii Equation (BEC quantized vortex) split-step Fourier solver.

Solves the 2D repulsive Gross-Pitaevskii equation in a harmonic trap:
    i hbar dpsi/dt = [ -hbar^2/(2m) laplacian + 0.5*m*omega^2*r^2 + g |psi|^2 ] psi

Prepares the trapped BEC ground state via imaginary-time Strang split-step relaxation,
imprints Padé-regularized quantized vortices (single_vortex, vortex_pair, or vortex_dipole),
and evolves in real time with exact plaquette phase-winding vortex detection.

Audits norm conservation, GPE energy conservation, angular momentum conservation L_z,
and exact integer topological winding-number conservation.
"""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult


def thomas_fermi_2d_params(
    g: float,
    norm: float,
    omega: float,
    mass: float = 1.0,
    hbar: float = 1.0,
) -> tuple[float, float, float, float]:
    """Exact 2D harmonic-trap Thomas-Fermi (mu_TF, R_TF, xi_0, E_TF) baselines.

    Returns:
        mu_tf: chemical potential omega * sqrt(m * g * N / pi)
        r_tf: Thomas-Fermi radius sqrt(2 * mu_tf / (m * omega^2))
        xi_0: central healing length hbar / sqrt(2 * m * mu_tf)
        e_tf: Thomas-Fermi ground-state energy (2 / 3) * N * mu_tf
    """
    if g <= 0.0:
        raise ValueError("Repulsive BEC requires g > 0")
    if norm <= 0.0:
        raise ValueError("norm must be positive")
    if omega <= 0.0:
        raise ValueError("omega must be positive")
    if mass <= 0.0 or hbar <= 0.0:
        raise ValueError("mass and hbar must be positive")

    mu_tf = float(omega * math.sqrt(mass * g * norm / math.pi))
    r_tf = float(math.sqrt(2.0 * mu_tf / (mass * omega * omega)))
    xi_0 = float(hbar / math.sqrt(2.0 * mass * mu_tf))
    e_tf = float((2.0 / 3.0) * norm * mu_tf)
    return mu_tf, r_tf, xi_0, e_tf


def _wrap_phase(dtheta: np.ndarray) -> np.ndarray:
    """Wrap phase differences into (-pi, pi]."""
    return (dtheta + np.pi) % (2.0 * np.pi) - np.pi


def detect_quantized_vortices(
    psi: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    mask_radius: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detect quantized vortices via gauge-invariant plaquette phase winding.

    Returns:
        vx: 1D array of vortex x-coordinates
        vy: 1D array of vortex y-coordinates
        vq: 1D int array of integer topological charges in {-1, +1}
    """
    theta = np.angle(psi)
    # Plaquette corners: (i, j) -> (i, j+1) -> (i+1, j+1) -> (i+1, j) -> (i, j)
    # Convention: axis 0 is y, axis 1 is x (meshgrid indexing='xy')
    d1 = _wrap_phase(theta[:-1, 1:] - theta[:-1, :-1])
    d2 = _wrap_phase(theta[1:, 1:] - theta[:-1, 1:])
    d3 = _wrap_phase(theta[1:, :-1] - theta[1:, 1:])
    d4 = _wrap_phase(theta[:-1, :-1] - theta[1:, :-1])
    winding = np.rint((d1 + d2 + d3 + d4) / (2.0 * np.pi)).astype(np.int32)

    xc = 0.5 * (x[:-1] + x[1:])
    yc = 0.5 * (y[:-1] + y[1:])
    xc_grid, yc_grid = np.meshgrid(xc, yc, indexing="xy")
    r_grid = np.hypot(xc_grid, yc_grid)

    valid = (winding != 0) & (r_grid <= mask_radius)
    iy, ix = np.where(valid)
    if ix.size == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int32),
        )
    return xc[ix].astype(np.float64), yc[iy].astype(np.float64), winding[iy, ix].astype(np.int32)


def _compute_energy_2d(
    psi: np.ndarray,
    potential: np.ndarray,
    kinetic_k: np.ndarray,
    g: float,
    da: float,
) -> float:
    psi_k = np.fft.fft2(psi)
    k_psi = np.fft.ifft2(kinetic_k * psi_k)
    dens = np.abs(psi) ** 2
    e_kin = float(np.real(np.sum(np.conj(psi) * k_psi)) * da)
    e_pot = float(np.sum(potential * dens) * da)
    e_int = float(0.5 * g * np.sum(dens * dens) * da)
    return float(e_kin + e_pot + e_int)


def _compute_lz_2d(
    psi: np.ndarray,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    kx_grid: np.ndarray,
    ky_grid: np.ndarray,
    hbar: float,
    da: float,
) -> float:
    """Expectation value <L_z> = <psi | -i hbar (x d_y - y d_x) | psi>."""
    psi_k = np.fft.fft2(psi)
    dpsi_dx = np.fft.ifft2(1j * kx_grid * psi_k)
    dpsi_dy = np.fft.ifft2(1j * ky_grid * psi_k)
    lz_psi = -1j * hbar * (x_grid * dpsi_dy - y_grid * dpsi_dx)
    return float(np.real(np.sum(np.conj(psi) * lz_psi)) * da)


def _vortex_seeds(physics_cfg: dict[str, Any]) -> list[tuple[float, float, int]]:
    cfg = str(physics_cfg.get("vortex_config", "vortex_pair"))
    sep = float(physics_cfg.get("vortex_sep", 2.4))
    if cfg == "single_vortex":
        x0 = float(physics_cfg.get("vortex_x0", 0.0))
        y0 = float(physics_cfg.get("vortex_y0", 0.0))
        charge = int(physics_cfg.get("vortex_charge", 1))
        return [(x0, y0, charge)]
    if cfg == "vortex_pair":
        return [(-0.5 * sep, 0.0, 1), (0.5 * sep, 0.0, 1)]
    if cfg == "vortex_dipole":
        return [(0.0, 0.5 * sep, 1), (0.0, -0.5 * sep, -1)]
    raise ValueError(f"Unsupported vortex_config: {cfg!r}")


class GPE2DVortexSolver:
    """2D Strang split-step Fourier solver for trapped BEC quantized vortex dynamics."""

    name = "quantum.gpe_2d_vortex"
    domain = "quantum"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        mass = float(physics_cfg.get("mass", 1.0))
        hbar = float(physics_cfg.get("hbar", 1.0))
        g = float(physics_cfg.get("g", 120.0))
        omega = float(physics_cfg.get("omega", 1.0))
        norm = float(physics_cfg.get("norm", 1.0))
        cfg = str(physics_cfg.get("vortex_config", "vortex_pair"))

        if mass <= 0.0 or hbar <= 0.0:
            raise ValueError("mass and hbar must be positive")
        if g <= 0.0:
            raise ValueError("g must be positive for repulsive 2D BEC vortices")
        if omega <= 0.0:
            raise ValueError("omega must be positive")
        if norm <= 0.0:
            raise ValueError("norm must be positive")
        if cfg not in ("single_vortex", "vortex_pair", "vortex_dipole"):
            raise ValueError(f"Unsupported vortex_config: {cfg!r}")
        if cfg == "single_vortex":
            q = int(physics_cfg.get("vortex_charge", 1))
            if q not in (-1, 1):
                raise ValueError("vortex_charge must be -1 or +1")
        else:
            sep = float(physics_cfg.get("vortex_sep", 2.4))
            if sep <= 0.0:
                raise ValueError("vortex_sep must be positive")

        n_grid = int(grid_cfg.get("n_grid", 96))
        box_half = float(grid_cfg.get("box_half", 8.0))
        dt = float(grid_cfg.get("dt", 0.005))
        n_steps = int(grid_cfg.get("n_steps", 400))
        n_imag_steps = int(grid_cfg.get("n_imag_steps", 80))
        record_every = int(grid_cfg.get("record_every", 10))

        if n_grid < 32:
            raise ValueError("n_grid must be >= 32")
        if box_half <= 0.0:
            raise ValueError("box_half must be positive")
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        if n_steps <= 0:
            raise ValueError("n_steps must be positive")
        if n_imag_steps < 10:
            raise ValueError("n_imag_steps must be >= 10")
        if record_every <= 0:
            raise ValueError("record_every must be positive")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, int, dict[str, Any]], None] | None = None,
    ) -> SimulationResult:
        del seed  # Deterministic spectral PDE solver.
        self.validate_config(physics_cfg, grid_cfg)

        mass = float(physics_cfg.get("mass", 1.0))
        hbar = float(physics_cfg.get("hbar", 1.0))
        g = float(physics_cfg.get("g", 120.0))
        omega = float(physics_cfg.get("omega", 1.0))
        norm = float(physics_cfg.get("norm", 1.0))
        vortex_cfg = str(physics_cfg.get("vortex_config", "vortex_pair"))

        n_grid = int(grid_cfg.get("n_grid", 96))
        box_half = float(grid_cfg.get("box_half", 8.0))
        dt = float(grid_cfg.get("dt", 0.005))
        n_steps = int(grid_cfg.get("n_steps", 400))
        n_imag_steps = int(grid_cfg.get("n_imag_steps", 80))
        record_every = max(1, int(grid_cfg.get("record_every", 10)))

        dx = float(2.0 * box_half / n_grid)
        x = np.linspace(-box_half, box_half, n_grid, endpoint=False, dtype=np.float64) + 0.5 * dx
        y = np.linspace(-box_half, box_half, n_grid, endpoint=False, dtype=np.float64) + 0.5 * dx
        da = dx * dx
        x_grid, y_grid = np.meshgrid(x, y, indexing="xy")

        k1d = 2.0 * np.pi * np.fft.fftfreq(n_grid, d=dx)
        kx_grid, ky_grid = np.meshgrid(k1d, k1d, indexing="xy")
        kinetic_k = (hbar * hbar) * (kx_grid**2 + ky_grid**2) / (2.0 * mass)
        potential = 0.5 * mass * (omega**2) * (x_grid**2 + y_grid**2)

        mu_tf, r_tf, xi_0, e_tf = thomas_fermi_2d_params(g, norm, omega, mass=mass, hbar=hbar)
        mask_radius = 0.85 * r_tf

        # 1. Ground state via imaginary-time Strang split-step relaxation
        dt_imag = min(0.02, 0.25 * dx * dx * mass / hbar)
        k_imag = np.exp(-kinetic_k * dt_imag / hbar)
        tf_dens = np.maximum(0.0, (mu_tf - potential) / g)
        psi_gs = np.sqrt(tf_dens + 1e-6 * np.exp(-(x_grid**2 + y_grid**2) / max(r_tf**2, 1.0))).astype(
            np.complex128
        )
        psi_gs *= math.sqrt(norm / float(np.sum(np.abs(psi_gs) ** 2) * da))

        for _ in range(n_imag_steps):
            psi_gs = psi_gs * np.exp(-0.5 * dt_imag * (potential + g * (np.abs(psi_gs) ** 2)) / hbar)
            psi_gs = np.fft.ifft2(k_imag * np.fft.fft2(psi_gs))
            psi_gs = psi_gs * np.exp(-0.5 * dt_imag * (potential + g * (np.abs(psi_gs) ** 2)) / hbar)
            cur_norm = float(np.sum(np.abs(psi_gs) ** 2) * da)
            psi_gs *= math.sqrt(norm / max(cur_norm, 1e-15))

        # 2. Imprint Padé-regularized quantized vortices
        psi = psi_gs.copy()
        seeds = _vortex_seeds(physics_cfg)
        for vx0, vy0, q0 in seeds:
            rx = x_grid - vx0
            ry = y_grid - vy0
            r2 = rx * rx + ry * ry
            core = np.sqrt(r2 / (r2 + 2.0 * xi_0 * xi_0))
            phase = np.arctan2(ry, rx)
            psi = psi * core * np.exp(1j * q0 * phase)
        psi *= math.sqrt(norm / float(np.sum(np.abs(psi) ** 2) * da))

        psi0 = psi.copy()
        density_initial = np.abs(psi0) ** 2
        phase_initial = np.angle(psi0)

        # 3. Real-time Strang split-step evolution
        k_phase = np.exp(-1j * kinetic_k * dt / hbar)
        half_factor = -0.5j * dt / hbar

        times: list[float] = [0.0]
        norm_hist: list[float] = [float(np.sum(density_initial) * da)]
        energy_hist: list[float] = [_compute_energy_2d(psi, potential, kinetic_k, g, da)]
        lz_hist: list[float] = [
            _compute_lz_2d(psi, x_grid, y_grid, kx_grid, ky_grid, hbar, da) / (hbar * norm)
        ]

        vx_init, vy_init, vq_init = detect_quantized_vortices(psi, x, y, mask_radius)
        charge_hist: list[int] = [int(np.sum(vq_init))]
        count_hist: list[int] = [int(vq_init.size)]

        # Track primary positive vortex (or first vortex) for orbital precession angle
        track_x: list[float] = []
        track_y: list[float] = []
        track_phi: list[float] = []
        if vx_init.size > 0:
            # Choose vortex with largest x (for pair/dipole consistency)
            idx0 = int(np.argmax(vx_init + 0.1 * vy_init))
            track_x.append(float(vx_init[idx0]))
            track_y.append(float(vy_init[idx0]))
            track_phi.append(float(math.atan2(vy_init[idx0], vx_init[idx0])))
        else:
            track_x.append(float("nan"))
            track_y.append(float("nan"))
            track_phi.append(float("nan"))

        for step in range(1, n_steps + 1):
            psi = psi * np.exp(half_factor * (potential + g * (np.abs(psi) ** 2)))
            psi = np.fft.ifft2(k_phase * np.fft.fft2(psi))
            psi = psi * np.exp(half_factor * (potential + g * (np.abs(psi) ** 2)))

            if step % record_every == 0 or step == n_steps:
                t_curr = step * dt
                dens = np.abs(psi) ** 2
                n_val = float(np.sum(dens) * da)
                e_val = _compute_energy_2d(psi, potential, kinetic_k, g, da)
                lz_val = (
                    _compute_lz_2d(psi, x_grid, y_grid, kx_grid, ky_grid, hbar, da)
                    / (hbar * max(n_val, 1e-15))
                )
                vx, vy, vq = detect_quantized_vortices(psi, x, y, mask_radius)

                times.append(t_curr)
                norm_hist.append(n_val)
                energy_hist.append(e_val)
                lz_hist.append(lz_val)
                charge_hist.append(int(np.sum(vq)))
                count_hist.append(int(vq.size))

                if vx.size > 0 and math.isfinite(track_x[-1]):
                    dists = (vx - track_x[-1]) ** 2 + (vy - track_y[-1]) ** 2
                    nearest = int(np.argmin(dists))
                    track_x.append(float(vx[nearest]))
                    track_y.append(float(vy[nearest]))
                    track_phi.append(float(math.atan2(vy[nearest], vx[nearest])))
                else:
                    track_x.append(float("nan"))
                    track_y.append(float("nan"))
                    track_phi.append(float("nan"))

                if on_step is not None:
                    on_step(step, n_steps, {"norm": n_val, "lz": lz_val, "q_net": charge_hist[-1]})

        vx_final, vy_final, vq_final = detect_quantized_vortices(psi, x, y, mask_radius)
        times_arr = np.asarray(times, dtype=np.float64)
        phi_arr = np.asarray(track_phi, dtype=np.float64)
        valid_phi = np.isfinite(phi_arr)
        if np.sum(valid_phi) >= 2 and times_arr[-1] > 0.0:
            unwrapped = np.unwrap(phi_arr[valid_phi])
            t_valid = times_arr[valid_phi]
            omega_prec = float((unwrapped[-1] - unwrapped[0]) / max(t_valid[-1] - t_valid[0], 1e-12))
        else:
            omega_prec = 0.0

        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data={
                "x": x,
                "y": y,
                "times": times_arr,
                "norm_history": np.asarray(norm_hist, dtype=np.float64),
                "energy_history": np.asarray(energy_hist, dtype=np.float64),
                "lz_history": np.asarray(lz_hist, dtype=np.float64),
                "vortex_charge_history": np.asarray(charge_hist, dtype=np.int32),
                "vortex_count_history": np.asarray(count_hist, dtype=np.int32),
                "track_x": np.asarray(track_x, dtype=np.float64),
                "track_y": np.asarray(track_y, dtype=np.float64),
                "track_phi": phi_arr,
                "density_initial": density_initial,
                "phase_initial": phase_initial,
                "density_final": np.abs(psi) ** 2,
                "phase_final": np.angle(psi),
                "vortex_x_final": vx_final,
                "vortex_y_final": vy_final,
                "vortex_q_final": vq_final,
                "vortex_precession_rate": np.float64(omega_prec),
                "mu_tf": np.float64(mu_tf),
                "r_tf": np.float64(r_tf),
                "xi_0": np.float64(xi_0),
                "e_tf": np.float64(e_tf),
            },
            metadata={
                "solver": self.name,
                "g": g,
                "omega": omega,
                "mass": mass,
                "hbar": hbar,
                "norm": norm,
                "vortex_config": vortex_cfg,
                "n_grid": n_grid,
                "box_half": box_half,
                "dt": dt,
                "n_steps": n_steps,
                "mu_tf": mu_tf,
                "r_tf": r_tf,
                "xi_0": xi_0,
                "e_tf": e_tf,
                "expected_net_charge": int(sum(q for _, _, q in seeds)),
            },
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        norms = np.asarray(result.data["norm_history"], dtype=np.float64)
        energies = np.asarray(result.data["energy_history"], dtype=np.float64)
        lzs = np.asarray(result.data["lz_history"], dtype=np.float64)
        charges = np.asarray(result.data["vortex_charge_history"], dtype=np.int32)

        max_norm_err = float(thresholds.get("max_norm_error", 1e-10))
        max_energy_drift = float(thresholds.get("max_energy_drift", 5e-3))
        max_lz_drift = float(thresholds.get("max_lz_drift", 2e-2))
        max_charge_err = float(thresholds.get("max_charge_error", 0.0))

        applied = {
            "max_norm_error": max_norm_err,
            "max_energy_drift": max_energy_drift,
            "max_lz_drift": max_lz_drift,
            "max_charge_error": max_charge_err,
        }

        nonfinite = float(
            np.sum(~np.isfinite(norms)) + np.sum(~np.isfinite(energies)) + np.sum(~np.isfinite(lzs))
        )
        if nonfinite > 0.0 or norms.size == 0 or norms[0] <= 0.0:
            return AuditReport(
                passed=False,
                residuals={
                    "norm_error": float("inf"),
                    "energy_drift": float("inf"),
                    "lz_drift": float("inf"),
                    "topological_charge_error": float("inf"),
                },
                thresholds=applied,
                warnings=("Non-finite wavefunction or empty norm history.",),
            )

        norm_err = float(np.max(np.abs(norms - norms[0])) / norms[0])
        energy_drift = float(np.max(np.abs(energies - energies[0])) / max(abs(float(energies[0])), 1.0))
        lz_drift = float(np.max(np.abs(lzs - lzs[0])))
        expected_q = int(result.metadata.get("expected_net_charge", int(charges[0])))
        charge_err = float(np.max(np.abs(charges - expected_q)))

        warnings: list[str] = []
        if norm_err > max_norm_err:
            warnings.append(f"norm_error={norm_err:.3e} exceeds {max_norm_err:.3e}")
        if energy_drift > max_energy_drift:
            warnings.append(f"energy_drift={energy_drift:.3e} exceeds {max_energy_drift:.3e}")
        if lz_drift > max_lz_drift:
            warnings.append(f"lz_drift={lz_drift:.3e} exceeds {max_lz_drift:.3e}")
        if charge_err > max_charge_err:
            warnings.append(
                f"topological_charge_error={charge_err:.1f} exceeds {max_charge_err:.1f}"
            )

        return AuditReport(
            passed=len(warnings) == 0,
            residuals={
                "norm_error": norm_err,
                "energy_drift": energy_drift,
                "lz_drift": lz_drift,
                "topological_charge_error": charge_err,
            },
            thresholds=applied,
            warnings=tuple(warnings),
        )


class GPE2DAngularMomentumObservable:
    """Mean orbital angular momentum per particle <L_z> / (hbar N) with drift RMS."""

    name = "quantum.gpe_2d_angular_momentum"
    domain = "quantum"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        del params
        lzs = np.asarray(result.data["lz_history"], dtype=np.float64)
        val = float(np.mean(lzs))
        stderr = float(np.sqrt(np.mean((lzs - lzs[0]) ** 2))) if lzs.size > 0 else 0.0
        return ObservableValue(
            name=self.name,
            value=val,
            stderr=stderr,
            units="hbar",
            latex_macro=r"\GPEAngularMomentum",
        )


class GPE2DVortexChargeObservable:
    """Net quantized topological winding number Q_net inside the condensate."""

    name = "quantum.gpe_2d_vortex_charge"
    domain = "quantum"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        del params
        charges = np.asarray(result.data["vortex_charge_history"], dtype=np.int32)
        val = float(charges[-1])
        stderr = float(np.max(np.abs(charges - charges[0]))) if charges.size > 0 else 0.0
        return ObservableValue(
            name=self.name,
            value=val,
            stderr=stderr,
            units="dimensionless",
            latex_macro=r"\GPEVortexCharge",
        )


class GPE2DVortexPrecessionObservable:
    """Measured vortex orbital precession angular rate Omega (rad / time)."""

    name = "quantum.gpe_2d_vortex_precession"
    domain = "quantum"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        del params
        omega_prec = float(result.data["vortex_precession_rate"])
        return ObservableValue(
            name=self.name,
            value=omega_prec,
            stderr=0.0,
            units="rad/time",
            latex_macro=r"\GPEVortexPrecession",
        )
