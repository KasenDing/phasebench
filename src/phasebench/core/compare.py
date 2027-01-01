"""Multi-run comparison, observable diffing, and 1:1 comparison plate renderer.

This module compares any two persisted PhaseBench run directories (or run IDs)
by reading their ``metadata.json`` records, computing:
  - Physics parameter differences between run A and run B.
  - Audit status and per-metric residual deltas.
  - Observable value deltas, relative percentage changes, and combined-error
    z-scores when standard errors (``stderr``) are available.
  - A formatted Markdown comparison table suitable for CLI output, PR reviews,
    or agent tool responses.
  - An optional 1:1 publication side-by-side comparison plate (PDF/SVG/PNG)
    rendered with explicit ``subplots_adjust`` margins and automated layout QC.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phasebench.core.runner import _repo_root
from phasebench.viz.qc import inspect_figure
from phasebench.viz.recipes import resolve_style
from phasebench.viz.styles import apply_journal_style, mm_to_inches


def resolve_run_dir(run_ref: str | Path, runs_dir: Path | None = None) -> Path:
    """Resolve a run directory path or bare ``run_id`` to a directory with ``metadata.json``.

    Args:
        run_ref: Direct path to a run directory or bare run ID inside ``runs_dir``.
        runs_dir: Optional runs root directory (defaults to ``<repo_root>/runs``).

    Returns:
        Resolved ``Path`` containing ``metadata.json``.

    Raises:
        FileNotFoundError: If neither the direct path nor ``runs_dir / run_ref``
            contains ``metadata.json``.
    """
    direct = Path(run_ref)
    if (direct / "metadata.json").is_file():
        return direct.resolve()
    base_dir = Path(runs_dir) if runs_dir is not None else (_repo_root() / "runs")
    candidate = base_dir / str(run_ref)
    if (candidate / "metadata.json").is_file():
        return candidate.resolve()
    raise FileNotFoundError(
        f"Run metadata.json not found for {str(run_ref)!r} "
        f"(checked {direct} and {candidate})"
    )


def _as_finite_float(value: Any) -> float | None:
    """Return a finite float if ``value`` is a numeric scalar (excluding bool), else None."""
    if isinstance(value, (int, float, np.number)) and not isinstance(value, bool):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    return None


def _summarize_run_metadata(meta: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    """Extract compact run provenance summary fields from a ``metadata.json`` payload."""
    spec = meta.get("spec") or {}
    audit = meta.get("audit") or {}
    ensemble = meta.get("ensemble") or {}
    n_seeds = int(ensemble.get("n_seeds", 1)) if isinstance(ensemble, dict) else 1
    return {
        "run_id": str(meta.get("run_id", run_dir.name)),
        "experiment_id": str(spec.get("experiment_id", "")),
        "solver": str(spec.get("solver", "")),
        "profile": str(meta.get("profile", "")),
        "audit_passed": bool(audit.get("passed", False)),
        "n_seeds": n_seeds,
        "arxiv_doi": meta.get("arxiv_doi") or spec.get("arxiv_doi"),
        "run_dir": str(run_dir),
    }


def _short_label(name: str, max_len: int = 28) -> str:
    """Strip domain prefix and truncate long observable names for compact figure axes."""
    short = name.split(".", 1)[-1] if "." in name else name
    if len(short) <= max_len:
        return short
    return short[: max_len - 1] + "…"


def _format_num(value: float | None, precision: int = 5) -> str:
    """Format an optional float concisely for Markdown tables."""
    if value is None:
        return "—"
    return f"{value:.{precision}g}"


def format_comparison_markdown(report: dict[str, Any]) -> str:
    """Render a structured ``compare_runs`` report as a clean Markdown table."""
    run_a = report["run_a"]
    run_b = report["run_b"]
    status_a = "PASS" if run_a["audit_passed"] else "FAIL"
    status_b = "PASS" if run_b["audit_passed"] else "FAIL"

    lines: list[str] = [
        f"### Run Comparison: `{run_a['run_id']}` vs `{run_b['run_id']}`",
        "",
        f"- **Run A**: `{run_a['run_id']}` ({run_a['solver']}, profile=`{run_a['profile']}`, "
        f"seeds={run_a['n_seeds']}, audit=**{status_a}**)",
        f"- **Run B**: `{run_b['run_id']}` ({run_b['solver']}, profile=`{run_b['profile']}`, "
        f"seeds={run_b['n_seeds']}, audit=**{status_b}**)",
        "",
    ]

    changed_physics = [row for row in report["physics_diff"] if row["changed"]]
    if changed_physics:
        lines.extend(
            [
                "#### Changed Physics Parameters",
                "",
                "| Parameter | Run A | Run B |",
                "| :--- | :---: | :---: |",
            ]
        )
        for row in changed_physics:
            lines.append(f"| `{row['key']}` | `{row['value_a']}` | `{row['value_b']}` |")
        lines.append("")

    obs_rows = report["observable_diffs"]
    if obs_rows:
        lines.extend(
            [
                "#### Observable Diff",
                "",
                "| Observable | Run A | Run B | Delta (B - A) | Rel. Change | z-score |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for row in obs_rows:
            val_a = _format_num(row["value_a"])
            if row["stderr_a"] is not None:
                val_a += f" +/- {_format_num(row['stderr_a'], 3)}"
            val_b = _format_num(row["value_b"])
            if row["stderr_b"] is not None:
                val_b += f" +/- {_format_num(row['stderr_b'], 3)}"
            delta_str = _format_num(row["delta"])
            rel_str = (
                f"{row['rel_change_pct']:+.2f}%"
                if row["rel_change_pct"] is not None
                else "—"
            )
            z_str = f"{row['z_score']:+.2f}" if row["z_score"] is not None else "—"
            unit_suffix = f" ({row['units']})" if row["units"] else ""
            lines.append(
                f"| `{row['name']}`{unit_suffix} | {val_a} | {val_b} | "
                f"{delta_str} | {rel_str} | {z_str} |"
            )
        lines.append("")

    audit_rows = report["audit_diff"]
    if audit_rows:
        lines.extend(
            [
                "#### Audit Residuals",
                "",
                "| Metric | Run A | Run B | Delta (B - A) |",
                "| :--- | :---: | :---: | :---: |",
            ]
        )
        for row in audit_rows:
            res_a = f"{row['residual_a']:.3e}" if row["residual_a"] is not None else "—"
            res_b = f"{row['residual_b']:.3e}" if row["residual_b"] is not None else "—"
            d_res = f"{row['delta']:+.3e}" if row["delta"] is not None else "—"
            lines.append(f"| `{row['metric']}` | {res_a} | {res_b} | {d_res} |")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _render_comparison_plate(
    report: dict[str, Any],
    out_dir: Path,
    style_name: str,
) -> dict[str, Any]:
    """Render a 1:1 publication side-by-side comparison plate without tight_layout warnings."""
    style = resolve_style(style_name)
    resolved = apply_journal_style(style)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shared_obs = [
        row
        for row in report["observable_diffs"]
        if row["value_a"] is not None and row["value_b"] is not None
    ]
    n_items = max(1, len(shared_obs))

    width_in = mm_to_inches(resolved.width_mm)
    height_in = max(2.8, min(5.5, 1.65 + 0.44 * n_items))
    fig, (ax_val, ax_delta) = plt.subplots(1, 2, figsize=(width_in, height_in))
    fig.subplots_adjust(left=0.26, right=0.97, top=0.76, bottom=0.18, wspace=0.34)

    color_a = "#162D4C"  # Deep academic navy
    color_b = "#0F766E"  # Teal
    color_pos = "#0F766E"
    color_neg = "#9E2A2B"

    if shared_obs:
        y_pos = np.arange(len(shared_obs), dtype=np.float64)
        labels = [_short_label(row["name"]) for row in shared_obs]
        vals_a = np.asarray([row["value_a"] for row in shared_obs], dtype=np.float64)
        vals_b = np.asarray([row["value_b"] for row in shared_obs], dtype=np.float64)
        errs_a = np.asarray(
            [row["stderr_a"] if row["stderr_a"] is not None else 0.0 for row in shared_obs],
            dtype=np.float64,
        )
        errs_b = np.asarray(
            [row["stderr_b"] if row["stderr_b"] is not None else 0.0 for row in shared_obs],
            dtype=np.float64,
        )

        bar_h = 0.34
        ax_val.barh(
            y_pos + bar_h / 2.0,
            vals_a,
            height=bar_h,
            color=color_a,
            alpha=0.9,
            xerr=errs_a if np.any(errs_a > 0) else None,
            capsize=2.0,
            label="Run A",
        )
        ax_val.barh(
            y_pos - bar_h / 2.0,
            vals_b,
            height=bar_h,
            color=color_b,
            alpha=0.9,
            xerr=errs_b if np.any(errs_b > 0) else None,
            capsize=2.0,
            label="Run B",
        )
        ax_val.set_yticks(y_pos)
        ax_val.set_yticklabels(labels)
        ax_val.invert_yaxis()
        ax_val.axvline(0.0, color="#64748B", linewidth=0.7, linestyle="--")
        ax_val.set_xlabel("Observable value")
        ax_val.set_title("(a) Side-by-side observables", loc="left", pad=6)
        ax_val.legend(frameon=False, loc="best")

        use_rel = all(row["rel_change_pct"] is not None for row in shared_obs)
        deltas = np.asarray(
            [
                row["rel_change_pct"] if use_rel else row["delta"]
                for row in shared_obs
            ],
            dtype=np.float64,
        )
        delta_colors = [color_pos if d >= 0.0 else color_neg for d in deltas]
        ax_delta.barh(y_pos, deltas, height=0.5, color=delta_colors, alpha=0.9)
        ax_delta.set_yticks(y_pos)
        ax_delta.set_yticklabels([])
        ax_delta.invert_yaxis()
        ax_delta.axvline(0.0, color="#334155", linewidth=0.8)
        ax_delta.set_xlabel("Relative change (%)" if use_rel else "Delta (B - A)")
        ax_delta.set_title("(b) Change from Run A to Run B", loc="left", pad=6)
    else:
        ax_val.text(0.5, 0.5, "No shared scalar observables", ha="center", va="center")
        ax_val.set_axis_off()
        ax_delta.text(0.5, 0.5, "No delta data", ha="center", va="center")
        ax_delta.set_axis_off()

    status_a = "PASS" if report["run_a"]["audit_passed"] else "FAIL"
    status_b = "PASS" if report["run_b"]["audit_passed"] else "FAIL"
    fig.suptitle(
        f"Run A ({status_a}) vs Run B ({status_b})  |  {report['run_a']['solver']}",
        fontsize=resolved.font_size_pt + 0.5,
        y=0.96,
    )

    qc_passed, qc_issues = inspect_figure(fig)
    stem = "comparison_plate"
    pdf_path = out_dir / f"{stem}.pdf"
    svg_path = out_dir / f"{stem}.svg"
    png_path = out_dir / f"{stem}.png"

    fig.savefig(pdf_path, dpi=300)
    fig.savefig(svg_path, dpi=300)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)

    return {
        "style": resolved.name,
        "pdf_path": str(pdf_path.resolve()),
        "svg_path": str(svg_path.resolve()),
        "preview_png": str(png_path.resolve()),
        "qc_passed": bool(qc_passed),
        "qc_issues": list(qc_issues),
    }


def compare_runs(
    run_a: str | Path,
    run_b: str | Path,
    *,
    runs_dir: Path | None = None,
    plot_out_dir: str | Path | None = None,
    style: str = "nature_double",
) -> dict[str, Any]:
    """Compare two PhaseBench runs and optionally render a 1:1 comparison plate.

    Args:
        run_a: Baseline run directory path or run ID.
        run_b: Candidate run directory path or run ID.
        runs_dir: Optional runs directory used when resolving bare run IDs.
        plot_out_dir: Optional directory where ``comparison_plate.pdf/.svg/.png``
            are rendered.
        style: Journal style preset used for the comparison plate.

    Returns:
        JSON-serializable comparison dictionary containing run metadata summaries,
        physics diffs, audit residual diffs, observable deltas/z-scores, a formatted
        Markdown table, and optional figure artifact paths + QC results.
    """
    dir_a = resolve_run_dir(run_a, runs_dir=runs_dir)
    dir_b = resolve_run_dir(run_b, runs_dir=runs_dir)

    meta_a = json.loads((dir_a / "metadata.json").read_text(encoding="utf-8"))
    meta_b = json.loads((dir_b / "metadata.json").read_text(encoding="utf-8"))

    summary_a = _summarize_run_metadata(meta_a, dir_a)
    summary_b = _summarize_run_metadata(meta_b, dir_b)

    phys_a = (meta_a.get("spec") or {}).get("physics") or {}
    phys_b = (meta_b.get("spec") or {}).get("physics") or {}
    physics_keys = sorted(set(phys_a.keys()) | set(phys_b.keys()))
    physics_diff = [
        {
            "key": key,
            "value_a": phys_a.get(key),
            "value_b": phys_b.get(key),
            "changed": phys_a.get(key) != phys_b.get(key),
        }
        for key in physics_keys
    ]

    audit_a = meta_a.get("audit") or {}
    audit_b = meta_b.get("audit") or {}
    res_a = audit_a.get("residuals") or {}
    res_b = audit_b.get("residuals") or {}
    thr_a = audit_a.get("thresholds") or {}
    thr_b = audit_b.get("thresholds") or {}
    audit_metrics = sorted(set(res_a.keys()) | set(res_b.keys()))
    audit_diff = []
    for metric in audit_metrics:
        ra = _as_finite_float(res_a.get(metric))
        rb = _as_finite_float(res_b.get(metric))
        audit_diff.append(
            {
                "metric": metric,
                "residual_a": ra,
                "residual_b": rb,
                "delta": (rb - ra) if (ra is not None and rb is not None) else None,
                "threshold_a": _as_finite_float(thr_a.get(metric)),
                "threshold_b": _as_finite_float(thr_b.get(metric)),
            }
        )

    obs_a = meta_a.get("observables") or {}
    obs_b = meta_b.get("observables") or {}
    obs_names = sorted(set(obs_a.keys()) | set(obs_b.keys()))
    observable_diffs = []
    for name in obs_names:
        raw_a = obs_a.get(name) if isinstance(obs_a.get(name), dict) else {}
        raw_b = obs_b.get(name) if isinstance(obs_b.get(name), dict) else {}
        val_a = _as_finite_float(raw_a.get("value"))
        val_b = _as_finite_float(raw_b.get("value"))
        err_a = _as_finite_float(raw_a.get("stderr"))
        err_b = _as_finite_float(raw_b.get("stderr"))
        units = str(raw_a.get("units") or raw_b.get("units") or "")

        delta = (val_b - val_a) if (val_a is not None and val_b is not None) else None
        rel_change_pct: float | None = None
        if delta is not None and val_a is not None and abs(val_a) > 1e-15:
            rel_change_pct = 100.0 * delta / abs(val_a)

        z_score: float | None = None
        if delta is not None and err_a is not None and err_b is not None:
            combined_err = math.hypot(err_a, err_b)
            if combined_err > 1e-15:
                z_score = delta / combined_err

        observable_diffs.append(
            {
                "name": name,
                "units": units,
                "value_a": val_a,
                "value_b": val_b,
                "stderr_a": err_a,
                "stderr_b": err_b,
                "delta": delta,
                "rel_change_pct": rel_change_pct,
                "z_score": z_score,
            }
        )

    report: dict[str, Any] = {
        "run_a": summary_a,
        "run_b": summary_b,
        "same_solver": summary_a["solver"] == summary_b["solver"],
        "both_audit_passed": bool(summary_a["audit_passed"] and summary_b["audit_passed"]),
        "audit_status_changed": bool(summary_a["audit_passed"] != summary_b["audit_passed"]),
        "physics_diff": physics_diff,
        "audit_diff": audit_diff,
        "observable_diffs": observable_diffs,
    }
    report["markdown_table"] = format_comparison_markdown(report)

    if plot_out_dir is not None:
        report["figure"] = _render_comparison_plate(report, Path(plot_out_dir), style)

    return report
