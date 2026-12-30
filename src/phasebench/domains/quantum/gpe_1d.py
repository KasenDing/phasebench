"""1D Time-Dependent Gross-Pitaevskii Equation (BEC soliton) split-step Fourier solver."""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult


def exact_bright_soliton_width(g: float, norm: float, mass: float = 1.0, hbar: float = 1.0) -> float:
    """Inverse width kappa = m * |g| * N / (2 * hbar^2) of a 1D attractive bright soliton."""
    if g >= 0.0:
        raise ValueError("Bright soliton requires attractive nonlinearity g < 0")
    if norm <= 0.0:
        raise ValueError("norm must be positive")
    return float(mass * abs(g) * norm / (2.0 * hbar * hbar))


def exact_bright_soliton_energy(
    g: float,
    norm: float,
    velocity: float = 0.0,
    mass: float = 1.0,
    hbar: float = 1.0,
) -> float:
    """Exact GPE energy E = 0.5*m*N*v^2 - m*g^2*N^3 / (24*hbar^2) for a 1D bright soliton."""
    if g >= 0.0:
        raise ValueError("Bright soliton requires attractive nonlinearity g < 0")
    return float(
        0.5 * mass * norm * (velocity**2) - mass * (g**2) * (norm**3) / (24.0 * hbar * hbar)
    )


def exact_bright_soliton_wavefunction(
    x: np.ndarray,
    t: float,
    g: float,
    norm: float,
    x0: float = 0.0,
    velocity: float = 0.0,
    mass: float = 1.0,
    hbar: float = 1.0,
    phase0: float = 0.0,
) -> np.ndarray:
    """Exact analytical 1D bright soliton wavefunction psi(x, t) for V(x) = 0, g < 0."""
    kappa = exact_bright_soliton_width(g, norm, mass=mass, hbar=hbar)
    amp = math.sqrt(0.5 * norm * kappa)
    xi = x - x0 - velocity * t
    omega = (0.5 * mass * (velocity**2) - (hbar**2) * (kappa**2) / (2.0 * mass)) / hbar
    phase = (mass * velocity / hbar) * (x - x0) - omega * t + phase0
    return (amp / np.cosh(kappa * xi)) * np.exp(1j * phase)


def exact_dark_soliton_params(
    g: float,
    n0: float,
    mass: float = 1.0,
    hbar: float = 1.0,
) -> tuple[float, float, float]:
    """Return (chemical_potential mu, sound_speed c_s, healing_length xi_h) for g > 0, n0 > 0."""
    if g <= 0.0:
        raise ValueError("Dark soliton requires repulsive nonlinearity g > 0")
    if n0 <= 0.0:
        raise ValueError("background_density n0 must be positive")
    mu = float(g * n0)
    c_s = float(math.sqrt(g * n0 / mass))
    xi_h = float(hbar / math.sqrt(mass * g * n0))
    return mu, c_s, xi_h


def exact_dark_soliton_pair_wavefunction(
    x: np.ndarray,
    t: float,
    g: float,
    n0: float,
    x_sep: float,
    velocity: float = 0.0,
    mass: float = 1.0,
    hbar: float = 1.0,
    x_center: float = 0.0,
) -> np.ndarray:
    """Periodic-compatible counter-propagating dark/gray soliton pair for V(x) = 0, g > 0.

    Places solitons at x1 = x_center - x_sep/2 (velocity +v) and x2 = x_center + x_sep/2
    (velocity -v) using conjugate profiles so psi(x) -> sqrt(n0) * exp(-i*mu*t/hbar) at both
    domain boundaries with zero phase discontinuity.
    """
    mu, c_s, xi_h = exact_dark_soliton_params(g, n0, mass=mass, hbar=hbar)
    if abs(velocity) >= c_s:
        raise ValueError(f"|velocity|={abs(velocity):.4g} must be strictly less than c_s={c_s:.4g}")
    beta = math.sqrt(max(0.0, 1.0 - (velocity / c_s) ** 2))
    x1 = x_center - 0.5 * x_sep + velocity * t
    x2 = x_center + 0.5 * x_sep - velocity * t
    f1 = 1j * (velocity / c_s) + beta * np.tanh(beta * (x - x1) / xi_h)
    f2 = -1j * (velocity / c_s) + beta * np.tanh(beta * (x - x2) / xi_h)
    return (math.sqrt(n0) * f1 * f2 * np.exp(-1j * mu * t / hbar)).astype(np.complex128)


def _build_gpe_potential(x: np.ndarray, physics_cfg: dict[str, Any]) -> np.ndarray:
    potential_type = str(physics_cfg.get("potential_type", "free"))
    if potential_type == "free":
        return np.zeros_like(x, dtype=np.float64)
    if potential_type == "harmonic":
        mass = float(physics_cfg.get("mass", 1.0))
        omega = float(physics_cfg.get("omega", 0.5))
        center = float(physics_cfg.get("trap_center", 0.0))
        return 0.5 * mass * (omega**2) * ((x - center) ** 2)
    raise ValueError(f"Unsupported potential_type: {potential_type!r}")


def _compute_gpe_energy(
    psi: np.ndarray,
    potential: np.ndarray,
    kinetic_k: np.ndarray,
    g: float,
    dx: float,
) -> float:
    psi_k = np.fft.fft(psi)
    k_psi = np.fft.ifft(kinetic_k * psi_k)
    density = np.abs(psi) ** 2
    e_kin = float(np.real(np.sum(np.conj(psi) * k_psi)) * dx)
    e_pot = float(np.sum(potential * density) * dx)
    e_int = float(0.5 * g * np.sum(density * density) * dx)
    return float(e_kin + e_pot + e_int)


class GPE1DSolver:
    """Strang split-step Fourier solver for the 1D time-dependent Gross-Pitaevskii equation."""

    name = "quantum.gpe_1d_split_step"
    domain = "quantum"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        mass = float(physics_cfg.get("mass", 1.0))
        hbar = float(physics_cfg.get("hbar", 1.0))
        g = float(physics_cfg.get("g", -2.0))
        initial_state = str(physics_cfg.get("initial_state", "bright_soliton"))

        if mass <= 0.0:
            raise ValueError("mass must be positive")
        if hbar <= 0.0:
            raise ValueError("hbar must be positive")

        if initial_state in ("bright_soliton", "bright_collision"):
            if g >= 0.0:
                raise ValueError(f"{initial_state} requires attractive g < 0")
            norm = float(physics_cfg.get("norm", 2.0))
            if norm <= 0.0:
                raise ValueError("norm must be positive")
        elif initial_state == "dark_soliton_pair":
            if g <= 0.0:
                raise ValueError("dark_soliton_pair requires repulsive g > 0")
            n0 = float(physics_cfg.get("background_density", 1.0))
            vel = float(physics_cfg.get("soliton_velocity", 0.0))
            _, c_s, _ = exact_dark_soliton_params(g, n0, mass=mass, hbar=hbar)
            if abs(vel) >= c_s:
                raise ValueError("soliton_velocity magnitude must be strictly less than sound speed c_s")
        elif initial_state == "gaussian":
            sigma0 = float(physics_cfg.get("sigma0", 1.0))
            norm = float(physics_cfg.get("norm", 1.0))
            if sigma0 <= 0.0 or norm <= 0.0:
                raise ValueError("sigma0 and norm must be positive")
        else:
            raise ValueError(f"Unsupported initial_state: {initial_state!r}")

        nx = int(grid_cfg.get("nx", 512))
        n_steps = int(grid_cfg.get("n_steps", 800))
        dt = float(grid_cfg.get("dt", 0.005))
        x_min = float(grid_cfg.get("x_min", -20.0))
        x_max = float(grid_cfg.get("x_max", 20.0))
        record_every = int(grid_cfg.get("record_every", 20))

        if nx < 16 or (nx & (nx - 1)) != 0:
            raise ValueError("nx must be a power of 2 and >= 16")
        if n_steps <= 0:
            raise ValueError("n_steps must be positive")
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        if x_max <= x_min:
            raise ValueError("x_max must be greater than x_min")
        if record_every <= 0:
            raise ValueError("record_every must be positive")

    def _build_initial_and_exact(
        self,
        x: np.ndarray,
        t_final: float,
        physics_cfg: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray | None]:
        mass = float(physics_cfg.get("mass", 1.0))
        hbar = float(physics_cfg.get("hbar", 1.0))
        g = float(physics_cfg.get("g", -2.0))
        initial_state = str(physics_cfg.get("initial_state", "bright_soliton"))
        potential_type = str(physics_cfg.get("potential_type", "free"))

        if initial_state == "bright_soliton":
            norm = float(physics_cfg.get("norm", 2.0))
            x0 = float(physics_cfg.get("x0", -4.0))
            vel = float(physics_cfg.get("soliton_velocity", 1.0))
            psi0 = exact_bright_soliton_wavefunction(
                x, 0.0, g=g, norm=norm, x0=x0, velocity=vel, mass=mass, hbar=hbar
            )
            psi_exact = (
                exact_bright_soliton_wavefunction(
                    x, t_final, g=g, norm=norm, x0=x0, velocity=vel, mass=mass, hbar=hbar
                )
                if potential_type == "free"
                else None
            )
            return psi0.astype(np.complex128), psi_exact

        if initial_state == "bright_collision":
            norm = float(physics_cfg.get("norm", 2.0))
            x_sep = float(physics_cfg.get("x_sep", 10.0))
            vel = float(physics_cfg.get("soliton_velocity", 1.5))
            rel_phase = float(physics_cfg.get("relative_phase", 0.0))
            psi_l = exact_bright_soliton_wavefunction(
                x, 0.0, g=g, norm=norm, x0=-0.5 * x_sep, velocity=vel, mass=mass, hbar=hbar, phase0=0.0
            )
            psi_r = exact_bright_soliton_wavefunction(
                x, 0.0, g=g, norm=norm, x0=0.5 * x_sep, velocity=-vel, mass=mass, hbar=hbar, phase0=rel_phase
            )
            return (psi_l + psi_r).astype(np.complex128), None

        if initial_state == "dark_soliton_pair":
            n0 = float(physics_cfg.get("background_density", 1.0))
            x_sep = float(physics_cfg.get("x_sep", 16.0))
            vel = float(physics_cfg.get("soliton_velocity", 0.0))
            x_center = float(physics_cfg.get("x0", 0.0))
            psi0 = exact_dark_soliton_pair_wavefunction(
                x, 0.0, g=g, n0=n0, x_sep=x_sep, velocity=vel, mass=mass, hbar=hbar, x_center=x_center
            )
            psi_exact = (
                exact_dark_soliton_pair_wavefunction(
                    x, t_final, g=g, n0=n0, x_sep=x_sep, velocity=vel, mass=mass, hbar=hbar, x_center=x_center
                )
                if potential_type == "free"
                else None
            )
            return psi0, psi_exact

        # Gaussian wavepacket
        norm = float(physics_cfg.get("norm", 1.0))
        x0 = float(physics_cfg.get("x0", 0.0))
        sigma0 = float(physics_cfg.get("sigma0", 1.0))
        vel = float(physics_cfg.get("soliton_velocity", 0.0))
        dx = float(x[1] - x[0])
        raw = np.exp(-((x - x0) ** 2) / (4.0 * sigma0**2) + 1j * (mass * vel / hbar) * x)
        raw = raw * math.sqrt(norm / float(np.sum(np.abs(raw) ** 2) * dx))
        return raw.astype(np.complex128), None

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, int, dict[str, Any]], None] | None = None,
    ) -> SimulationResult:
        del seed  # Deterministic PDE solver; seed accepted per Solver contract.
        self.validate_config(physics_cfg, grid_cfg)

        mass = float(physics_cfg.get("mass", 1.0))
        hbar = float(physics_cfg.get("hbar", 1.0))
        g = float(physics_cfg.get("g", -2.0))
        initial_state = str(physics_cfg.get("initial_state", "bright_soliton"))

        nx = int(grid_cfg.get("nx", 512))
        n_steps = int(grid_cfg.get("n_steps", 800))
        dt = float(grid_cfg.get("dt", 0.005))
        x_min = float(grid_cfg.get("x_min", -20.0))
        x_max = float(grid_cfg.get("x_max", 20.0))
        record_every = max(1, int(grid_cfg.get("record_every", 20)))

        x = np.linspace(x_min, x_max, nx, endpoint=False, dtype=np.float64)
        dx = float((x_max - x_min) / nx)
        k = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
        kinetic_k = (hbar**2) * (k**2) / (2.0 * mass)
        k_phase = np.exp(-1j * kinetic_k * dt / hbar)

        potential = _build_gpe_potential(x, physics_cfg)
        t_final = n_steps * dt
        psi0, psi_exact = self._build_initial_and_exact(x, t_final, physics_cfg)
        psi = psi0.copy()

        times: list[float] = [0.0]
        norm_hist: list[float] = [float(np.sum(np.abs(psi) ** 2) * dx)]
        energy_hist: list[float] = [_compute_gpe_energy(psi, potential, kinetic_k, g, dx)]
        com_hist: list[float] = [float(np.sum(x * (np.abs(psi) ** 2)) * dx / max(norm_hist[0], 1e-12))]
        density_snapshots: list[np.ndarray] = [np.abs(psi) ** 2]

        half_factor = -0.5j * dt / hbar

        for step in range(1, n_steps + 1):
            # Time-symmetric Strang split-step for nonlinear Gross-Pitaevskii equation
            psi = psi * np.exp(half_factor * (potential + g * (np.abs(psi) ** 2)))
            psi = np.fft.ifft(k_phase * np.fft.fft(psi))
            psi = psi * np.exp(half_factor * (potential + g * (np.abs(psi) ** 2)))

            if step % record_every == 0 or step == n_steps:
                t_curr = step * dt
                dens = np.abs(psi) ** 2
                n_val = float(np.sum(dens) * dx)
                e_val = _compute_gpe_energy(psi, potential, kinetic_k, g, dx)
                com_val = float(np.sum(x * dens) * dx / max(n_val, 1e-12))
                times.append(t_curr)
                norm_hist.append(n_val)
                energy_hist.append(e_val)
                com_hist.append(com_val)
                density_snapshots.append(dens)
                if on_step is not None:
                    on_step(step, n_steps, {"norm": n_val, "energy": e_val})

        if psi_exact is not None:
            dens_num = np.abs(psi) ** 2
            dens_ref = np.abs(psi_exact) ** 2
            denom = float(np.linalg.norm(dens_ref))
            rel_l2 = float(np.linalg.norm(dens_num - dens_ref) / max(denom, 1e-12))
            soliton_fidelity = float(max(0.0, 1.0 - rel_l2))
            psi_exact_out = psi_exact
        else:
            soliton_fidelity = float("nan")
            psi_exact_out = np.full_like(psi, np.nan)

        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data={
                "x": x,
                "psi0": psi0,
                "psi": psi,
                "psi_exact": psi_exact_out,
                "potential": potential,
                "times": np.asarray(times, dtype=np.float64),
                "norm_history": np.asarray(norm_hist, dtype=np.float64),
                "energy_history": np.asarray(energy_hist, dtype=np.float64),
                "com_history": np.asarray(com_hist, dtype=np.float64),
                "density_snapshots": np.asarray(density_snapshots, dtype=np.float64),
                "soliton_fidelity": np.float64(soliton_fidelity),
                "g": np.float64(g),
                "mass": np.float64(mass),
                "hbar": np.float64(hbar),
                "dx": np.float64(dx),
                "t_final": np.float64(t_final),
                "initial_state": np.asarray(initial_state),
            },
            metadata={
                "nx": nx,
                "n_steps": n_steps,
                "dt": dt,
                "x_min": x_min,
                "x_max": x_max,
                "record_every": record_every,
                "initial_state": initial_state,
            },
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        norms = np.asarray(result.data["norm_history"], dtype=np.float64)
        energies = np.asarray(result.data["energy_history"], dtype=np.float64)
        psi = np.asarray(result.data["psi"])

        max_norm_err = float(thresholds.get("max_norm_error", 1e-10))
        max_energy_drift = float(thresholds.get("max_energy_drift", 1e-4))
        applied_thresholds = {
            "max_norm_error": max_norm_err,
            "max_energy_drift": max_energy_drift,
        }

        nonfinite = float(
            np.sum(~np.isfinite(psi.real))
            + np.sum(~np.isfinite(psi.imag))
            + np.sum(~np.isfinite(norms))
            + np.sum(~np.isfinite(energies))
        )
        if nonfinite > 0.0 or norms.size == 0 or norms[0] <= 0.0:
            return AuditReport(
                passed=False,
                residuals={
                    "nonfinite_count": nonfinite,
                    "norm_error": float("inf"),
                    "energy_drift": float("inf"),
                },
                thresholds=applied_thresholds,
                warnings=("Non-finite wavefunction or invalid norm history.",),
            )

        norm_err = float(np.max(np.abs(norms - norms[0])) / norms[0])
        energy_scale = max(abs(float(energies[0])), 1.0)
        energy_drift = float(np.max(np.abs(energies - energies[0])) / energy_scale)

        warnings: list[str] = []
        if norm_err > max_norm_err:
            warnings.append(f"norm_error={norm_err:.3e} exceeds threshold {max_norm_err:.3e}")
        if energy_drift > max_energy_drift:
            warnings.append(
                f"energy_drift={energy_drift:.3e} exceeds threshold {max_energy_drift:.3e}"
            )

        return AuditReport(
            passed=len(warnings) == 0,
            residuals={
                "nonfinite_count": 0.0,
                "norm_error": norm_err,
                "energy_drift": energy_drift,
            },
            thresholds=applied_thresholds,
            warnings=tuple(warnings),
        )


class GPESolitonFidelityObservable:
    """Computes final density-profile fidelity against the analytical soliton solution."""

    name = "quantum.gpe_soliton_fidelity"
    domain = "quantum"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        del params
        fidelity = float(result.data["soliton_fidelity"])
        if not math.isfinite(fidelity):
            raise ValueError(
                "soliton_fidelity is unavailable for this configuration (requires analytical free soliton)"
            )
        return ObservableValue(
            name=self.name,
            value=fidelity,
            units="dimensionless",
            stderr=0.0,
            latex_macro=r"\SolitonFidelity",
        )


class GPEEnergyObservable:
    """Computes final Gross-Pitaevskii energy functional E[psi] with numerical drift RMS."""

    name = "quantum.gpe_energy"
    domain = "quantum"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        del params
        energies = np.asarray(result.data["energy_history"], dtype=np.float64)
        if energies.size == 0 or not np.all(np.isfinite(energies)):
            raise ValueError("energy_history must be non-empty and finite")
        e_final = float(energies[-1])
        drift_rms = float(np.sqrt(np.mean((energies - energies[0]) ** 2)))
        return ObservableValue(
            name=self.name,
            value=e_final,
            units="energy",
            stderr=drift_rms,
            latex_macro=r"\GPEEnergy",
        )
