"""Unified finite-size scaling (FSS) data-collapse and bootstrap confidence-band helper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from matplotlib.axes import Axes
from scipy.optimize import minimize

from phasebench.viz.styles import DEFAULT_PALETTE


@dataclass(frozen=True)
class FSSCurve:
    """Single system-size observable curve for finite-size scaling analysis.

    Parameters
    ----------
    L:
        Linear system size (must be strictly positive).
    x:
        1D control-parameter array (e.g., temperature ``T`` or occupation ``p``).
    y:
        1D observable array measured at each ``x``.
    yerr:
        Optional 1D standard-error array matching ``y``.
    """

    L: float
    x: np.ndarray
    y: np.ndarray
    yerr: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.L <= 0.0:
            raise ValueError(f"System size L must be positive, got {self.L}")
        x_arr = np.asarray(self.x, dtype=float)
        y_arr = np.asarray(self.y, dtype=float)
        if x_arr.ndim != 1 or y_arr.ndim != 1:
            raise ValueError("x and y must be 1D arrays.")
        if x_arr.shape != y_arr.shape:
            raise ValueError(f"x and y must share shape, got {x_arr.shape} vs {y_arr.shape}")
        if x_arr.size < 2:
            raise ValueError("Each FSSCurve requires at least 2 points.")
        object.__setattr__(self, "x", x_arr)
        object.__setattr__(self, "y", y_arr)
        if self.yerr is not None:
            err_arr = np.asarray(self.yerr, dtype=float)
            if err_arr.shape != y_arr.shape:
                raise ValueError(
                    f"yerr must match y shape, got {err_arr.shape} vs {y_arr.shape}"
                )
            if np.any(err_arr < 0.0):
                raise ValueError("yerr must be non-negative.")
            object.__setattr__(self, "yerr", err_arr)


@dataclass(frozen=True)
class FSSCollapseResult:
    """Optimized finite-size scaling collapse parameters and master-curve band."""

    x_c: float
    inv_nu: float
    y_exp: float
    residual: float
    n_overlap_points: int
    x_c_err: float | None = None
    inv_nu_err: float | None = None
    y_exp_err: float | None = None
    master_x: np.ndarray | None = None
    master_y: np.ndarray | None = None
    master_low: np.ndarray | None = None
    master_high: np.ndarray | None = None


def scale_curve(
    curve: FSSCurve,
    x_c: float,
    inv_nu: float,
    y_exp: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Transform a single curve into scaled FSS coordinates sorted by ``x_scaled``.

    Computes ``x_scaled = (x - x_c) * L**inv_nu`` and ``y_scaled = y * L**y_exp``.
    """
    x_factor = float(curve.L) ** float(inv_nu)
    y_factor = float(curve.L) ** float(y_exp)
    x_scaled = (curve.x - float(x_c)) * x_factor
    y_scaled = curve.y * y_factor
    order = np.argsort(x_scaled)
    x_sorted = x_scaled[order]
    y_sorted = y_scaled[order]
    err_sorted = None if curve.yerr is None else (curve.yerr * y_factor)[order]
    return x_sorted, y_sorted, err_sorted


def collapse_residual(
    curves: Sequence[FSSCurve],
    x_c: float,
    inv_nu: float,
    y_exp: float = 0.0,
) -> tuple[float, int]:
    """Compute dimensionless Houdayer–Hartmann pairwise data-collapse quality ``S``.

    For every curve ``p`` and every point ``x_{p,j}`` inside the scaled domain of
    another curve ``q != p``, linearly interpolates curve ``q`` at ``x_{p,j}`` and
    accumulates squared discrepancies normalized by combined variance (when all
    curves supply positive ``yerr``) or by the global scaled-``y`` variance
    (preventing trivial scale shrinkage when ``yerr`` is omitted).
    """
    if len(curves) < 2:
        raise ValueError("At least two system sizes L are required for FSS collapse.")

    scaled = [scale_curve(c, x_c, inv_nu, y_exp) for c in curves]
    use_weights = all(
        err is not None and np.all(err > 0.0) for _, _, err in scaled
    )
    all_y = np.concatenate([ys for _, ys, _ in scaled])
    global_var = float(np.var(all_y))
    if global_var <= 1e-18:
        global_var = 1.0

    total_chi2 = 0.0
    n_overlap = 0

    for i, (xi, yi, ei) in enumerate(scaled):
        for j, (xj, yj, ej) in enumerate(scaled):
            if i == j:
                continue
            xmin, xmax = float(xj[0]), float(xj[-1])
            if xmax <= xmin:
                continue
            mask = (xi >= xmin) & (xi <= xmax)
            if not np.any(mask):
                continue
            xq = xi[mask]
            yq = yi[mask]
            idx = np.clip(np.searchsorted(xj, xq, side="right") - 1, 0, len(xj) - 2)
            dx = xj[idx + 1] - xj[idx]
            safe_dx = np.where(dx > 0.0, dx, 1.0)
            w = np.where(dx > 0.0, (xq - xj[idx]) / safe_dx, 0.0)
            y_interp = (1.0 - w) * yj[idx] + w * yj[idx + 1]
            diff2 = (yq - y_interp) ** 2

            if use_weights and ei is not None and ej is not None:
                eq = ei[mask]
                var_interp = ((1.0 - w) * ej[idx]) ** 2 + (w * ej[idx + 1]) ** 2
                denom = np.maximum(eq**2 + var_interp, 1e-18)
                total_chi2 += float(np.sum(diff2 / denom))
            else:
                total_chi2 += float(np.sum(diff2 / global_var))
            n_overlap += int(xq.size)

    if n_overlap == 0:
        return float("inf"), 0
    return total_chi2 / float(n_overlap), n_overlap


def bootstrap_curve_band(
    x_grid: np.ndarray,
    samples: np.ndarray,
    confidence: float = 0.68,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute pointwise median and central percentile confidence band.

    Parameters
    ----------
    x_grid:
        1D evaluation grid of length ``M``.
    samples:
        2D array of shape ``(n_samples, M)`` containing bootstrap curve evaluations
        (NaNs are ignored column-wise).
    confidence:
        Central coverage probability in ``(0, 1)``, e.g., ``0.68`` or ``0.95``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(median, lower_band, upper_band)`` arrays of length ``M``.
    """
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must lie in (0, 1), got {confidence}")
    x_arr = np.asarray(x_grid, dtype=float)
    s_arr = np.asarray(samples, dtype=float)
    if s_arr.ndim != 2 or s_arr.shape[1] != x_arr.size:
        raise ValueError(
            f"samples must have shape (n_samples, {x_arr.size}), got {s_arr.shape}"
        )
    alpha = 0.5 * (1.0 - confidence)
    med = np.nanpercentile(s_arr, 50.0, axis=0)
    low = np.nanpercentile(s_arr, 100.0 * alpha, axis=0)
    high = np.nanpercentile(s_arr, 100.0 * (1.0 - alpha), axis=0)
    return med, low, high


def _evaluate_master_curve(
    curves: Sequence[FSSCurve],
    x_c: float,
    inv_nu: float,
    y_exp: float,
    x_grid: np.ndarray,
) -> np.ndarray:
    """Evaluate weighted average master curve across all scaled curves on ``x_grid``."""
    scaled = [scale_curve(c, x_c, inv_nu, y_exp) for c in curves]
    num = np.zeros_like(x_grid, dtype=float)
    den = np.zeros_like(x_grid, dtype=float)

    for xs, ys, es in scaled:
        xmin, xmax = float(xs[0]), float(xs[-1])
        if xmax <= xmin:
            continue
        mask = (x_grid >= xmin) & (x_grid <= xmax)
        if not np.any(mask):
            continue
        y_eval = np.interp(x_grid[mask], xs, ys)
        if es is not None and np.all(es > 0.0):
            e_eval = np.interp(x_grid[mask], xs, es)
            w = 1.0 / np.maximum(e_eval**2, 1e-18)
        else:
            w = np.ones_like(y_eval)
        num[mask] += w * y_eval
        den[mask] += w

    out = np.full_like(x_grid, np.nan, dtype=float)
    valid = den > 0.0
    out[valid] = num[valid] / den[valid]
    return out


def _fit_single(
    curves: Sequence[FSSCurve],
    x_c_init: float,
    inv_nu_init: float,
    y_exp_init: float,
    fit_y_exp: bool,
    bounds: Sequence[tuple[float | None, float | None]] | None,
) -> tuple[float, float, float, float, int]:
    if fit_y_exp:
        p0 = np.array([x_c_init, inv_nu_init, y_exp_init], dtype=float)

        def obj(p: np.ndarray) -> float:
            res, _ = collapse_residual(curves, float(p[0]), float(p[1]), float(p[2]))
            return res if np.isfinite(res) else 1e12

    else:
        p0 = np.array([x_c_init, inv_nu_init], dtype=float)

        def obj(p: np.ndarray) -> float:
            res, _ = collapse_residual(curves, float(p[0]), float(p[1]), y_exp_init)
            return res if np.isfinite(res) else 1e12

    opt = minimize(
        obj,
        p0,
        method="Nelder-Mead",
        bounds=bounds,
        options={"xatol": 1e-5, "fatol": 1e-6, "maxiter": 600},
    )
    x_c_hat = float(opt.x[0])
    inv_nu_hat = float(opt.x[1])
    y_exp_hat = float(opt.x[2]) if fit_y_exp else float(y_exp_init)
    res, n_ov = collapse_residual(curves, x_c_hat, inv_nu_hat, y_exp_hat)
    return x_c_hat, inv_nu_hat, y_exp_hat, res, n_ov


def fit_fss_collapse(
    curves: Sequence[FSSCurve],
    x_c_init: float,
    inv_nu_init: float,
    y_exp_init: float = 0.0,
    *,
    fit_y_exp: bool = False,
    bounds: Sequence[tuple[float | None, float | None]] | None = None,
    n_bootstrap: int = 0,
    confidence: float = 0.68,
    seed: int = 42,
    n_master_grid: int = 80,
) -> FSSCollapseResult:
    """Optimize FSS collapse exponents and optionally compute bootstrap bands.

    Parameters
    ----------
    curves:
        Sequence of two or more ``FSSCurve`` instances at distinct system sizes ``L``.
    x_c_init, inv_nu_init, y_exp_init:
        Initial guesses for critical point ``x_c``, inverse correlation-length
        exponent ``1/nu``, and observable scaling exponent ``y_exp``.
    fit_y_exp:
        If ``True``, optimize ``y_exp`` jointly with ``(x_c, inv_nu)``.
    bounds:
        Optional per-parameter ``(low, high)`` bounds passed to Nelder–Mead.
    n_bootstrap:
        Number of bootstrap resamples for parameter uncertainties and master-curve
        confidence bands (``0`` disables bootstrap).
    confidence:
        Central coverage probability for ``master_low`` / ``master_high``.
    seed:
        Deterministic RNG seed for bootstrap reproducibility.
    n_master_grid:
        Number of grid points on which the master scaling curve is evaluated.
    """
    if len(curves) < 2:
        raise ValueError("At least two system sizes L are required for FSS collapse.")
    if n_bootstrap < 0:
        raise ValueError(f"n_bootstrap must be non-negative, got {n_bootstrap}")
    if n_master_grid < 5:
        raise ValueError(f"n_master_grid must be >= 5, got {n_master_grid}")

    x_c_hat, inv_nu_hat, y_exp_hat, res, n_ov = _fit_single(
        curves, x_c_init, inv_nu_init, y_exp_init, fit_y_exp, bounds
    )

    scaled = [scale_curve(c, x_c_hat, inv_nu_hat, y_exp_hat) for c in curves]
    lows = [float(xs[0]) for xs, _, _ in scaled]
    highs = [float(xs[-1]) for xs, _, _ in scaled]
    ov_min = max(lows)
    ov_max = min(highs)
    if ov_max <= ov_min:
        ov_min = min(lows)
        ov_max = max(highs)
    master_x = np.linspace(ov_min, ov_max, int(n_master_grid))
    master_y = _evaluate_master_curve(curves, x_c_hat, inv_nu_hat, y_exp_hat, master_x)

    if n_bootstrap == 0:
        return FSSCollapseResult(
            x_c=x_c_hat,
            inv_nu=inv_nu_hat,
            y_exp=y_exp_hat,
            residual=res,
            n_overlap_points=n_ov,
            master_x=master_x,
            master_y=master_y,
        )

    rng = np.random.default_rng(seed)
    boot_xc = np.empty(n_bootstrap, dtype=float)
    boot_inv_nu = np.empty(n_bootstrap, dtype=float)
    boot_y_exp = np.empty(n_bootstrap, dtype=float)
    boot_master = np.full((n_bootstrap, master_x.size), np.nan, dtype=float)

    for b in range(n_bootstrap):
        resampled: list[FSSCurve] = []
        for c in curves:
            if c.yerr is not None and np.any(c.yerr > 0.0):
                y_draw = c.y + rng.normal(0.0, c.yerr)
                resampled.append(FSSCurve(L=c.L, x=c.x, y=y_draw, yerr=c.yerr))
            else:
                # Pairwise residual bootstrap around the fitted master curve
                xs, ys, _ = scale_curve(c, x_c_hat, inv_nu_hat, y_exp_hat)
                y_ref = np.interp(
                    xs, master_x, np.nan_to_num(master_y, nan=float(np.nanmedian(master_y)))
                )
                resid = ys - y_ref
                noise = rng.choice(resid, size=c.y.size, replace=True) / (
                    float(c.L) ** y_exp_hat
                )
                resampled.append(FSSCurve(L=c.L, x=c.x, y=c.y + noise, yerr=None))

        b_xc, b_inv_nu, b_yexp, _, _ = _fit_single(
            resampled, x_c_hat, inv_nu_hat, y_exp_hat, fit_y_exp, bounds
        )
        boot_xc[b] = b_xc
        boot_inv_nu[b] = b_inv_nu
        boot_y_exp[b] = b_yexp
        boot_master[b] = _evaluate_master_curve(resampled, b_xc, b_inv_nu, b_yexp, master_x)

    _, master_low, master_high = bootstrap_curve_band(
        master_x, boot_master, confidence=confidence
    )

    return FSSCollapseResult(
        x_c=x_c_hat,
        inv_nu=inv_nu_hat,
        y_exp=y_exp_hat,
        residual=res,
        n_overlap_points=n_ov,
        x_c_err=float(np.std(boot_xc, ddof=1)) if n_bootstrap > 1 else 0.0,
        inv_nu_err=float(np.std(boot_inv_nu, ddof=1)) if n_bootstrap > 1 else 0.0,
        y_exp_err=(
            (float(np.std(boot_y_exp, ddof=1)) if n_bootstrap > 1 else 0.0)
            if fit_y_exp
            else None
        ),
        master_x=master_x,
        master_y=master_y,
        master_low=master_low,
        master_high=master_high,
    )


def plot_fss_collapse(
    ax: Axes,
    curves: Sequence[FSSCurve],
    result: FSSCollapseResult,
    *,
    xlabel: str | None = None,
    ylabel: str | None = None,
    show_master_band: bool = True,
    band_alpha: float = 0.20,
    palette: Sequence[str] | None = None,
    marker_cycle: Sequence[str] = ("o", "s", "^", "D", "v", "P"),
) -> Axes:
    """Plot finite-size scaling data collapse with optional bootstrap confidence band."""
    colors = tuple(palette) if palette is not None else DEFAULT_PALETTE

    if (
        show_master_band
        and result.master_x is not None
        and result.master_low is not None
        and result.master_high is not None
    ):
        valid = np.isfinite(result.master_low) & np.isfinite(result.master_high)
        if np.any(valid):
            ax.fill_between(
                result.master_x[valid],
                result.master_low[valid],
                result.master_high[valid],
                color=colors[0],
                alpha=band_alpha,
                linewidth=0.0,
                label="Bootstrap band",
                zorder=1,
            )

    if show_master_band and result.master_x is not None and result.master_y is not None:
        valid_m = np.isfinite(result.master_y)
        if np.any(valid_m):
            ax.plot(
                result.master_x[valid_m],
                result.master_y[valid_m],
                color="#334155",
                linestyle="--",
                linewidth=1.0,
                zorder=2,
            )

    sorted_curves = sorted(curves, key=lambda c: c.L)
    for idx, curve in enumerate(sorted_curves):
        xs, ys, es = scale_curve(curve, result.x_c, result.inv_nu, result.y_exp)
        color = colors[idx % len(colors)]
        marker = marker_cycle[idx % len(marker_cycle)]
        l_label = f"$L={int(curve.L)}$" if float(curve.L).is_integer() else f"$L={curve.L:g}$"
        if es is not None:
            ax.errorbar(
                xs,
                ys,
                yerr=es,
                fmt=marker,
                color=color,
                markersize=3.6,
                elinewidth=0.75,
                capsize=1.8,
                label=l_label,
                zorder=3,
            )
        else:
            ax.plot(
                xs,
                ys,
                marker=marker,
                linestyle="none",
                color=color,
                markersize=3.8,
                label=l_label,
                zorder=3,
            )

    ax.set_xlabel(xlabel or r"$(x - x_c)\,L^{1/\nu}$")
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    elif abs(result.y_exp) < 1e-9:
        ax.set_ylabel(r"$y$")
    else:
        ax.set_ylabel(rf"$y\,L^{{{result.y_exp:.2f}}}$")
    ax.legend(loc="best")
    return ax
