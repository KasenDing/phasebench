"""Opt-in JIT acceleration hooks (Numba / JAX) for Monte Carlo and Langevin inner loops.

Pure NumPy/SciPy remains the default zero-compilation execution path (``backend="numpy"``).
Users can opt into compiled kernels per experiment via ``compute_profiles.<profile>.accel``
or globally via the ``PHASEBENCH_ACCEL`` environment variable (``"numpy"``, ``"auto"``,
``"numba"``, or ``"jax"``).

Every kernel accepts pre-drawn random arrays from the caller's ``np.random.Generator``
so that pure NumPy, Numba ``@njit``, and JAX ``@jax.jit`` produce identical physical
trajectories for the same seed.
"""

from __future__ import annotations

import importlib.util
import os
from typing import Any

import numpy as np

SUPPORTED_ACCEL_BACKENDS: tuple[str, ...] = ("numpy", "auto", "numba", "jax")

# Potential identifiers for fused Langevin BAOAB kernels (avoids string dispatch in Numba/JAX).
POTENTIAL_HARMONIC: int = 0
POTENTIAL_DOUBLE_WELL: int = 1

_NUMBA_ISING_KERNEL: Any = None
_NUMBA_BAOAB_KERNEL: Any = None
_JAX_ISING_KERNEL: Any = None
_JAX_BAOAB_KERNEL: Any = None


def numba_available() -> bool:
    """Return True if the optional ``numba`` package is importable."""
    return importlib.util.find_spec("numba") is not None


def jax_available() -> bool:
    """Return True if the optional ``jax`` package is importable."""
    return importlib.util.find_spec("jax") is not None


def accel_capabilities() -> dict[str, bool]:
    """Report availability of all acceleration backends in the current Python environment."""
    return {
        "numpy": True,
        "numba": numba_available(),
        "jax": jax_available(),
    }


def resolve_accel_backend(
    requested: str | None = None,
    *,
    strict: bool = True,
) -> str:
    """Resolve an acceleration backend request to ``"numpy"``, ``"numba"``, or ``"jax"``.

    Args:
        requested: Explicit backend name (``"numpy"``, ``"auto"``, ``"numba"``, ``"jax"``).
            When None, falls back to ``PHASEBENCH_ACCEL`` env var or ``"numpy"``.
        strict: If True, requesting an unavailable explicit backend (``"numba"`` or
            ``"jax"``) raises ``ImportError``. If False, gracefully falls back to ``"numpy"``.

    Returns:
        Concrete runtime backend name: ``"numpy"``, ``"numba"``, or ``"jax"``.

    Raises:
        ValueError: If ``requested`` is not in ``SUPPORTED_ACCEL_BACKENDS``.
        ImportError: If ``strict=True`` and an explicitly requested JIT library is missing.
    """
    raw = requested if requested is not None else os.environ.get("PHASEBENCH_ACCEL", "numpy")
    name = str(raw).strip().lower() or "numpy"
    if name not in SUPPORTED_ACCEL_BACKENDS:
        raise ValueError(
            f"Unsupported accel backend {raw!r}; expected one of {SUPPORTED_ACCEL_BACKENDS}"
        )

    if name == "numpy":
        return "numpy"

    if name == "auto":
        if numba_available():
            return "numba"
        if jax_available():
            return "jax"
        return "numpy"

    if name == "numba":
        if numba_available():
            return "numba"
        if strict:
            raise ImportError(
                "Requested accel='numba', but numba is not installed. "
                "Install it with: pip install 'phasebench[numba]'"
            )
        return "numpy"

    if name == "jax":
        if jax_available():
            return "jax"
        if strict:
            raise ImportError(
                "Requested accel='jax', but jax is not installed. "
                "Install it with: pip install 'phasebench[jax]'"
            )
        return "numpy"

    return "numpy"


def _get_numba_ising_kernel() -> Any:
    """Lazily compile and cache the Numba 2D Ising checkerboard sweep kernel."""
    global _NUMBA_ISING_KERNEL
    if _NUMBA_ISING_KERNEL is not None:
        return _NUMBA_ISING_KERNEL

    from numba import njit

    @njit(cache=False)
    def _ising_checkerboard_numba(
        spins: np.ndarray,
        beta_j: float,
        draws_even: np.ndarray,
        draws_odd: np.ndarray,
    ) -> None:
        n_rows, n_cols = spins.shape
        for parity in range(2):
            draws = draws_even if parity == 0 else draws_odd
            for i in range(n_rows):
                up = n_rows - 1 if i == 0 else i - 1
                down = 0 if i == n_rows - 1 else i + 1
                for j in range(n_cols):
                    if ((i + j) & 1) != parity:
                        continue
                    left = n_cols - 1 if j == 0 else j - 1
                    right = 0 if j == n_cols - 1 else j + 1
                    s = spins[i, j]
                    neighbors = spins[up, j] + spins[down, j] + spins[i, left] + spins[i, right]
                    delta_beta_e = 2.0 * beta_j * s * neighbors
                    if delta_beta_e <= 0.0 or draws[i, j] < np.exp(-delta_beta_e):
                        spins[i, j] = -s

    _NUMBA_ISING_KERNEL = _ising_checkerboard_numba
    return _NUMBA_ISING_KERNEL


def _get_jax_ising_kernel() -> Any:
    """Lazily compile and cache the JAX 2D Ising checkerboard sweep kernel."""
    global _JAX_ISING_KERNEL
    if _JAX_ISING_KERNEL is not None:
        return _JAX_ISING_KERNEL

    import jax
    import jax.numpy as jnp

    @jax.jit
    def _ising_checkerboard_jax(
        spins: Any,
        beta_j: float,
        mask_even: Any,
        mask_odd: Any,
        draws_even: Any,
        draws_odd: Any,
    ) -> Any:
        for mask, draws in ((mask_even, draws_even), (mask_odd, draws_odd)):
            neighbors = (
                jnp.roll(spins, shift=1, axis=0)
                + jnp.roll(spins, shift=-1, axis=0)
                + jnp.roll(spins, shift=1, axis=1)
                + jnp.roll(spins, shift=-1, axis=1)
            )
            delta_beta_e = 2.0 * beta_j * spins * neighbors
            accept_prob = jnp.exp(-jnp.maximum(delta_beta_e, 0.0))
            flip = mask & ((delta_beta_e <= 0.0) | (draws < accept_prob))
            spins = jnp.where(flip, -spins, spins)
        return spins

    _JAX_ISING_KERNEL = _ising_checkerboard_jax
    return _JAX_ISING_KERNEL


def ising_2d_checkerboard_step(
    spins: np.ndarray,
    beta_j: float,
    mask_even: np.ndarray,
    mask_odd: np.ndarray,
    draws_even: np.ndarray,
    draws_odd: np.ndarray,
    *,
    backend: str = "numpy",
) -> None:
    """Execute one full 2D Ising checkerboard Metropolis sweep in place.

    Args:
        spins: 2D ``int8`` spin lattice of shape ``(L, L)``, updated in place.
        beta_j: Dimensionless inverse-temperature coupling ``J / (kB * T)``.
        mask_even: Boolean checkerboard mask where ``(i + j) % 2 == 0``.
        mask_odd: Boolean checkerboard mask where ``(i + j) % 2 == 1``.
        draws_even: Uniform ``[0, 1)`` random array of shape ``(L, L)`` for even sublattice.
        draws_odd: Uniform ``[0, 1)`` random array of shape ``(L, L)`` for odd sublattice.
        backend: Concrete backend returned by :func:`resolve_accel_backend`.
    """
    if backend == "numba":
        kernel = _get_numba_ising_kernel()
        kernel(spins, float(beta_j), draws_even, draws_odd)
        return

    if backend == "jax":
        kernel = _get_jax_ising_kernel()
        updated = kernel(spins, float(beta_j), mask_even, mask_odd, draws_even, draws_odd)
        spins[...] = np.asarray(updated, dtype=np.int8)
        return

    # Default zero-compilation pure NumPy path.
    for mask, draws in ((mask_even, draws_even), (mask_odd, draws_odd)):
        neighbors = (
            np.roll(spins, shift=1, axis=0)
            + np.roll(spins, shift=-1, axis=0)
            + np.roll(spins, shift=1, axis=1)
            + np.roll(spins, shift=-1, axis=1)
        )
        delta_beta_e = 2.0 * beta_j * spins * neighbors
        accept_prob = np.exp(-np.maximum(delta_beta_e, 0.0))
        flip = mask & ((delta_beta_e <= 0.0) | (draws < accept_prob))
        spins[flip] *= -1


def _get_numba_baoab_kernel() -> Any:
    """Lazily compile and cache the Numba fused 1D Langevin BAOAB step kernel."""
    global _NUMBA_BAOAB_KERNEL
    if _NUMBA_BAOAB_KERNEL is not None:
        return _NUMBA_BAOAB_KERNEL

    from numba import njit

    @njit(cache=False)
    def _baoab_step_numba(
        q: np.ndarray,
        p: np.ndarray,
        force: np.ndarray,
        noise: np.ndarray,
        mass: float,
        half_dt: float,
        c1: float,
        c2: float,
        potential_code: int,
        param1: float,
        param2: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = q.shape[0]
        inv_mass = 1.0 / mass
        u_vals = np.empty(n, dtype=np.float64)
        new_force = np.empty(n, dtype=np.float64)
        well_x0_sq = param2 * param2

        for i in range(n):
            pi = p[i] + half_dt * force[i]
            qi = q[i] + half_dt * (pi * inv_mass)
            pi = c1 * pi + c2 * noise[i]
            qi = qi + half_dt * (pi * inv_mass)

            if potential_code == POTENTIAL_HARMONIC:
                ui = 0.5 * param1 * qi * qi
                fi = -param1 * qi
            else:
                diff = qi * qi - well_x0_sq
                ui = param1 * diff * diff
                fi = -4.0 * param1 * qi * diff

            pi = pi + half_dt * fi
            q[i] = qi
            p[i] = pi
            u_vals[i] = ui
            new_force[i] = fi

        return q, p, u_vals, new_force

    _NUMBA_BAOAB_KERNEL = _baoab_step_numba
    return _NUMBA_BAOAB_KERNEL


def _get_jax_baoab_kernel() -> Any:
    """Lazily compile and cache the JAX 1D Langevin BAOAB step kernel."""
    global _JAX_BAOAB_KERNEL
    if _JAX_BAOAB_KERNEL is not None:
        return _JAX_BAOAB_KERNEL

    import jax
    import jax.numpy as jnp

    @jax.jit
    def _baoab_step_jax(
        q: Any,
        p: Any,
        force: Any,
        noise: Any,
        mass: float,
        half_dt: float,
        c1: float,
        c2: float,
        is_double_well: bool,
        param1: float,
        param2: float,
    ) -> tuple[Any, Any, Any, Any]:
        p = p + half_dt * force
        q = q + half_dt * (p / mass)
        p = c1 * p + c2 * noise
        q = q + half_dt * (p / mass)

        u_harm = 0.5 * param1 * (q * q)
        f_harm = -param1 * q
        diff = q * q - param2 * param2
        u_dw = param1 * (diff * diff)
        f_dw = -4.0 * param1 * q * diff

        u_vals = jnp.where(is_double_well, u_dw, u_harm)
        new_force = jnp.where(is_double_well, f_dw, f_harm)
        p = p + half_dt * new_force
        return q, p, u_vals, new_force

    _JAX_BAOAB_KERNEL = _baoab_step_jax
    return _JAX_BAOAB_KERNEL


def langevin_baoab_step(
    q: np.ndarray,
    p: np.ndarray,
    force: np.ndarray,
    noise: np.ndarray,
    *,
    mass: float,
    half_dt: float,
    c1: float,
    c2: float,
    potential_code: int,
    param1: float,
    param2: float = 1.0,
    backend: str = "numpy",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Execute one symmetric BAOAB Langevin integration step across all trajectories.

    Args:
        q: Position array of shape ``(n_trajectories,)``.
        p: Momentum array of shape ``(n_trajectories,)``.
        force: Current force array ``F(q) = -dU/dq`` of shape ``(n_trajectories,)``.
        noise: Standard normal draws ``N(0, 1)`` of shape ``(n_trajectories,)``.
        mass: Particle mass.
        half_dt: Half time step ``0.5 * dt``.
        c1: Ornstein-Uhlenbeck damping factor ``exp(-gamma * dt)``.
        c2: Thermal noise amplitude ``sqrt(m * kBT * (1 - c1^2))``.
        potential_code: ``POTENTIAL_HARMONIC`` (0) or ``POTENTIAL_DOUBLE_WELL`` (1).
        param1: ``k_spring`` (harmonic) or ``barrier_a`` (double well).
        param2: ``well_x0`` (double well; ignored for harmonic).
        backend: Concrete backend returned by :func:`resolve_accel_backend`.

    Returns:
        Tuple ``(q_next, p_next, u_vals, force_next)`` as ``float64`` NumPy arrays.
    """
    if backend == "numba":
        kernel = _get_numba_baoab_kernel()
        return kernel(
            q,
            p,
            force,
            noise,
            float(mass),
            float(half_dt),
            float(c1),
            float(c2),
            int(potential_code),
            float(param1),
            float(param2),
        )

    if backend == "jax":
        kernel = _get_jax_baoab_kernel()
        q_j, p_j, u_j, f_j = kernel(
            q,
            p,
            force,
            noise,
            float(mass),
            float(half_dt),
            float(c1),
            float(c2),
            bool(potential_code == POTENTIAL_DOUBLE_WELL),
            float(param1),
            float(param2),
        )
        return (
            np.asarray(q_j, dtype=np.float64),
            np.asarray(p_j, dtype=np.float64),
            np.asarray(u_j, dtype=np.float64),
            np.asarray(f_j, dtype=np.float64),
        )

    # Default zero-compilation pure NumPy path.
    p = p + half_dt * force
    q = q + half_dt * (p / mass)
    p = c1 * p + c2 * noise
    q = q + half_dt * (p / mass)
    if potential_code == POTENTIAL_HARMONIC:
        u_vals = 0.5 * param1 * (q * q)
        new_force = -param1 * q
    else:
        diff = q * q - param2 * param2
        u_vals = param1 * (diff * diff)
        new_force = -4.0 * param1 * q * diff
    p = p + half_dt * new_force
    return q, p, u_vals, new_force
