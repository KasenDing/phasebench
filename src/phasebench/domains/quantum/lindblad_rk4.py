"""Open quantum system Lindblad master equation RK4 solver for a two-level qubit."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from phasebench.core.contracts import AuditReport, ObservableValue, SimulationResult

_SIGMA_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_SIGMA_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_SIGMA_MINUS = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)

_VALID_INITIAL_STATES = frozenset({"ground", "excited", "superposition"})


def _build_initial_density_matrix(initial_state: str) -> np.ndarray:
    """Construct the initial 2x2 density matrix for a named basis/superposition state."""
    if initial_state == "ground":
        psi = np.array([1.0, 0.0], dtype=np.complex128)
    elif initial_state == "excited":
        psi = np.array([0.0, 1.0], dtype=np.complex128)
    elif initial_state == "superposition":
        psi = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    else:
        raise ValueError(
            f"Unsupported initial_state: {initial_state!r}. "
            f"Expected one of {sorted(_VALID_INITIAL_STATES)}."
        )
    return np.outer(psi, np.conj(psi))


def _dissipator(jump_op: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Compute the GKSL dissipator L rho L^dagger - 0.5 * {L^dagger L, rho}."""
    jump_dag = jump_op.conj().T
    l_dag_l = jump_dag @ jump_op
    return jump_op @ rho @ jump_dag - 0.5 * (l_dag_l @ rho + rho @ l_dag_l)


def _lindblad_rhs(
    rho: np.ndarray,
    hamiltonian: np.ndarray,
    jump_ops: tuple[np.ndarray, ...],
    hbar: float = 1.0,
) -> np.ndarray:
    """Evaluate d(rho)/dt = -(i/hbar) [H, rho] + sum_k D[L_k](rho)."""
    drho = (-1j / hbar) * (hamiltonian @ rho - rho @ hamiltonian)
    for op in jump_ops:
        drho = drho + _dissipator(op, rho)
    return drho


def _rk4_step(
    rho: np.ndarray,
    dt: float,
    hamiltonian: np.ndarray,
    jump_ops: tuple[np.ndarray, ...],
    hbar: float = 1.0,
) -> np.ndarray:
    """Advance the density matrix by one classical 4th-order Runge-Kutta step."""
    k1 = _lindblad_rhs(rho, hamiltonian, jump_ops, hbar)
    k2 = _lindblad_rhs(rho + 0.5 * dt * k1, hamiltonian, jump_ops, hbar)
    k3 = _lindblad_rhs(rho + 0.5 * dt * k2, hamiltonian, jump_ops, hbar)
    k4 = _lindblad_rhs(rho + dt * k3, hamiltonian, jump_ops, hbar)
    return rho + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _record_diagnostics(rho: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """Return (pop_excited, coherence_abs, purity, trace_err, herm_err, min_eig)."""
    pop_excited = float(np.real(rho[1, 1]))
    coherence_abs = float(np.abs(rho[0, 1]))
    purity = float(np.real(np.trace(rho @ rho)))
    trace_err = float(np.abs(np.trace(rho) - 1.0))
    rho_herm_diff = rho - rho.conj().T
    herm_err = float(np.linalg.norm(rho_herm_diff, ord="fro"))
    rho_sym = 0.5 * (rho + rho.conj().T)
    min_eig = float(np.min(np.linalg.eigvalsh(rho_sym)))
    return pop_excited, coherence_abs, purity, trace_err, herm_err, min_eig


class LindbladRK4Solver:
    """4th-order Runge-Kutta Lindblad master equation solver for a damped/dephased qubit."""

    name = "quantum.lindblad_rk4"
    domain = "quantum"

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        hbar = float(physics_cfg.get("hbar", 1.0))
        gamma_1 = float(physics_cfg.get("gamma_1", 0.0))
        gamma_phi = float(physics_cfg.get("gamma_phi", 0.0))
        initial_state = str(physics_cfg.get("initial_state", "excited"))

        if hbar <= 0.0:
            raise ValueError("hbar must be positive")
        if gamma_1 < 0.0:
            raise ValueError("gamma_1 must be non-negative")
        if gamma_phi < 0.0:
            raise ValueError("gamma_phi must be non-negative")
        if initial_state not in _VALID_INITIAL_STATES:
            raise ValueError(
                f"Unsupported initial_state: {initial_state!r}. "
                f"Expected one of {sorted(_VALID_INITIAL_STATES)}."
            )

        n_steps = int(grid_cfg.get("n_steps", 200))
        dt = float(grid_cfg.get("dt", 0.01))
        record_every = int(grid_cfg.get("record_every", 1))
        if n_steps <= 0:
            raise ValueError("n_steps must be positive")
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        if record_every <= 0:
            raise ValueError("record_every must be positive")

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, dict[str, float]], None] | None = None,
    ) -> SimulationResult:
        del seed
        self.validate_config(physics_cfg, grid_cfg)

        hbar = float(physics_cfg.get("hbar", 1.0))
        omega = float(physics_cfg.get("omega", 0.0))
        drive = float(physics_cfg.get("drive", 0.0))
        gamma_1 = float(physics_cfg.get("gamma_1", 0.0))
        gamma_phi = float(physics_cfg.get("gamma_phi", 0.0))
        initial_state = str(physics_cfg.get("initial_state", "excited"))

        n_steps = int(grid_cfg.get("n_steps", 200))
        dt = float(grid_cfg.get("dt", 0.01))
        record_every = int(grid_cfg.get("record_every", 1))

        hamiltonian = 0.5 * omega * _SIGMA_Z + 0.5 * drive * _SIGMA_X
        jump_ops: list[np.ndarray] = []
        if gamma_1 > 0.0:
            jump_ops.append(np.sqrt(gamma_1) * _SIGMA_MINUS)
        if gamma_phi > 0.0:
            jump_ops.append(np.sqrt(gamma_phi / 2.0) * _SIGMA_Z)
        jump_ops_tuple = tuple(jump_ops)

        rho = _build_initial_density_matrix(initial_state)

        times: list[float] = [0.0]
        pop0, coh0, pur0, tr_err0, h_err0, min_eig0 = _record_diagnostics(rho)
        pop_excited: list[float] = [pop0]
        coherence_abs: list[float] = [coh0]
        purity: list[float] = [pur0]
        trace_errors: list[float] = [tr_err0]
        hermiticity_errors: list[float] = [h_err0]
        min_eigenvalues: list[float] = [min_eig0]

        for step in range(1, n_steps + 1):
            rho = _rk4_step(rho, dt, hamiltonian, jump_ops_tuple, hbar=hbar)

            if step % record_every == 0 or step == n_steps:
                t = step * dt
                pop, coh, pur, tr_err, h_err, min_eig = _record_diagnostics(rho)
                times.append(t)
                pop_excited.append(pop)
                coherence_abs.append(coh)
                purity.append(pur)
                trace_errors.append(tr_err)
                hermiticity_errors.append(h_err)
                min_eigenvalues.append(min_eig)
                if on_step is not None:
                    on_step(
                        step,
                        {
                            "t": t,
                            "pop_excited": pop,
                            "coherence_abs": coh,
                            "purity": pur,
                            "trace_error": tr_err,
                            "hermiticity_error": h_err,
                            "min_eigenvalue": min_eig,
                        },
                    )

        return SimulationResult(
            domain=self.domain,
            solver_name=self.name,
            data={
                "times": np.asarray(times, dtype=np.float64),
                "rho_final": rho.copy(),
                "pop_excited": np.asarray(pop_excited, dtype=np.float64),
                "coherence_abs": np.asarray(coherence_abs, dtype=np.float64),
                "purity": np.asarray(purity, dtype=np.float64),
                "trace_errors": np.asarray(trace_errors, dtype=np.float64),
                "hermiticity_errors": np.asarray(hermiticity_errors, dtype=np.float64),
                "min_eigenvalues": np.asarray(min_eigenvalues, dtype=np.float64),
            },
            metadata={
                "n_steps": n_steps,
                "dt": dt,
                "hbar": hbar,
                "omega": omega,
                "drive": drive,
                "gamma_1": gamma_1,
                "gamma_phi": gamma_phi,
                "initial_state": initial_state,
            },
        )

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        trace_errors = np.asarray(result.data["trace_errors"], dtype=np.float64)
        hermiticity_errors = np.asarray(result.data["hermiticity_errors"], dtype=np.float64)
        min_eigenvalues = np.asarray(result.data["min_eigenvalues"], dtype=np.float64)

        applied_thresholds = {
            "max_trace_error": float(thresholds.get("max_trace_error", 1e-8)),
            "max_hermiticity_error": float(thresholds.get("max_hermiticity_error", 1e-8)),
            "max_negativity": float(thresholds.get("max_negativity", 1e-8)),
        }

        if trace_errors.size == 0 or hermiticity_errors.size == 0 or min_eigenvalues.size == 0:
            return AuditReport(
                passed=False,
                residuals={
                    "max_trace_error": float("inf"),
                    "max_hermiticity_error": float("inf"),
                    "max_negativity": float("inf"),
                },
                thresholds=applied_thresholds,
                warnings=("Empty diagnostic history.",),
            )

        max_trace_error = float(np.max(trace_errors))
        max_hermiticity_error = float(np.max(hermiticity_errors))
        max_negativity = float(np.max(np.maximum(0.0, -min_eigenvalues)))

        residuals = {
            "max_trace_error": max_trace_error,
            "max_hermiticity_error": max_hermiticity_error,
            "max_negativity": max_negativity,
        }

        warnings: list[str] = []
        passed = True
        for key, limit in applied_thresholds.items():
            val = residuals[key]
            if not np.isfinite(val) or val > limit:
                passed = False
                warnings.append(f"{key}={val:.3e} exceeds threshold {limit:.3e}")

        return AuditReport(
            passed=passed,
            residuals=residuals,
            thresholds=applied_thresholds,
            warnings=tuple(warnings),
        )


class FinalExcitedPopObservable:
    """Computes the final excited-state population rho_11(t_final)."""

    name = "quantum.excited_population"
    domain = "quantum"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        del params
        rho_final = np.asarray(result.data["rho_final"], dtype=np.complex128)
        value = float(np.real(rho_final[1, 1]))
        return ObservableValue(
            name=self.name,
            value=value,
            units="1",
            latex_macro="PExc",
        )


class FinalPurityObservable:
    """Computes the final state purity Tr(rho_final^2)."""

    name = "quantum.purity"
    domain = "quantum"

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        del params
        rho_final = np.asarray(result.data["rho_final"], dtype=np.complex128)
        value = float(np.real(np.trace(rho_final @ rho_final)))
        return ObservableValue(
            name=self.name,
            value=value,
            units="1",
            latex_macro="Purity",
        )
