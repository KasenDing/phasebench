"""Post-render visual QC inspection for Matplotlib figures."""

from __future__ import annotations

from dataclasses import dataclass

from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.transforms import Bbox


@dataclass(frozen=True)
class _TextBox:
    label: str
    bbox: Bbox
    artist: Text
    kind: str  # "text" | "tick" | "legend"


def _shorten(text: str, limit: int = 32) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= limit else compact[: limit - 3] + "..."


def _intersection_area(a: Bbox, b: Bbox) -> float:
    x0 = max(a.x0, b.x0)
    y0 = max(a.y0, b.y0)
    x1 = min(a.x1, b.x1)
    y1 = min(a.y1, b.y1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float((x1 - x0) * (y1 - y0))


def _is_meaningful_overlap(a: Bbox, b: Bbox, min_frac: float = 0.08, min_px: float = 2.0) -> bool:
    inter = _intersection_area(a, b)
    if inter <= 0.0:
        return False
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    if w < min_px or h < min_px:
        return False
    min_area = min(a.width * a.height, b.width * b.height)
    if min_area <= 0.0:
        return False
    return (inter / min_area) >= min_frac


def _collect_text_boxes(fig: Figure, renderer) -> tuple[list[_TextBox], list[tuple[str, Bbox]]]:
    """Collect visible text artist bounding boxes and legend bounding boxes."""
    boxes: list[_TextBox] = []
    legend_boxes: list[tuple[str, Bbox]] = []
    seen_ids: set[int] = set()

    def _add_text(artist: Text, kind: str, prefix: str = "") -> None:
        if id(artist) in seen_ids or not artist.get_visible():
            return
        raw = artist.get_text().strip()
        if not raw:
            return
        try:
            bb = artist.get_window_extent(renderer=renderer)
        except Exception:
            return
        if bb.width <= 0.5 or bb.height <= 0.5:
            return
        seen_ids.add(id(artist))
        label = f"{prefix}{_shorten(raw)}"
        boxes.append(_TextBox(label=label, bbox=bb, artist=artist, kind=kind))

    # Figure-level suptitle and texts
    for t in fig.texts:
        _add_text(t, kind="text", prefix="fig:")

    # Axes-level titles, labels, annotations, ticks, legends
    for idx, ax in enumerate(fig.axes):
        if not ax.get_visible():
            continue
        ax_prefix = f"ax{idx}:"
        _add_text(ax.title, kind="text", prefix=f"{ax_prefix}title:")
        _add_text(ax._left_title, kind="text", prefix=f"{ax_prefix}ltitle:")
        _add_text(ax._right_title, kind="text", prefix=f"{ax_prefix}rtitle:")
        _add_text(ax.xaxis.label, kind="text", prefix=f"{ax_prefix}xlabel:")
        _add_text(ax.yaxis.label, kind="text", prefix=f"{ax_prefix}ylabel:")

        for t in ax.texts:
            _add_text(t, kind="text", prefix=f"{ax_prefix}text:")

        # Only include tick labels that fall within the axis view limits
        xlo, xhi = sorted(ax.get_xlim())
        ylo, yhi = sorted(ax.get_ylim())
        eps_x = max((xhi - xlo) * 1e-6, 1e-9)
        eps_y = max((yhi - ylo) * 1e-6, 1e-9)

        for tick in ax.xaxis.get_major_ticks():
            loc = tick.get_loc()
            if xlo - eps_x <= loc <= xhi + eps_x:
                _add_text(tick.label1, kind="tick", prefix=f"{ax_prefix}xtick:")
                _add_text(tick.label2, kind="tick", prefix=f"{ax_prefix}xtick2:")

        for tick in ax.yaxis.get_major_ticks():
            loc = tick.get_loc()
            if ylo - eps_y <= loc <= yhi + eps_y:
                _add_text(tick.label1, kind="tick", prefix=f"{ax_prefix}ytick:")
                _add_text(tick.label2, kind="tick", prefix=f"{ax_prefix}ytick2:")

        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            try:
                lbb = leg.get_window_extent(renderer=renderer)
                if lbb.width > 0.5 and lbb.height > 0.5:
                    legend_boxes.append((f"{ax_prefix}legend", lbb))
            except Exception:
                pass
            for t in leg.get_texts():
                _add_text(t, kind="legend", prefix=f"{ax_prefix}leg:")

    # Figure-level legends
    for lidx, leg in enumerate(fig.legends):
        if leg.get_visible():
            try:
                lbb = leg.get_window_extent(renderer=renderer)
                if lbb.width > 0.5 and lbb.height > 0.5:
                    legend_boxes.append((f"fig:legend{lidx}", lbb))
            except Exception:
                pass
            for t in leg.get_texts():
                _add_text(t, kind="legend", prefix=f"fig:leg{lidx}:")

    return boxes, legend_boxes


def inspect_figure(
    fig: Figure,
    *,
    boundary_tol_px: float = 2.5,
    overlap_frac: float = 0.08,
    overlap_min_px: float = 2.0,
) -> tuple[bool, tuple[str, ...]]:
    """Inspect a rendered Matplotlib figure for text overlap, clipping, and legend collisions.

    Parameters
    ----------
    fig:
        Matplotlib ``Figure`` to audit.
    boundary_tol_px:
        Allowed pixel tolerance beyond the figure canvas boundary before flagging clipping.
    overlap_frac:
        Minimum fractional intersection area (relative to the smaller bbox) to flag overlap.
    overlap_min_px:
        Minimum overlap width and height in pixels to ignore sub-pixel hairline grazing.

    Returns
    -------
    tuple[bool, tuple[str, ...]]
        ``(qc_passed, qc_issues)`` matching ``FigureArtifact``.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bbox = Bbox.from_bounds(
        0.0,
        0.0,
        fig.get_figwidth() * fig.dpi,
        fig.get_figheight() * fig.dpi,
    )

    text_boxes, legend_boxes = _collect_text_boxes(fig, renderer)
    issues: list[str] = []

    # 1. Check out-of-bounds clipped text artists
    for tb in text_boxes:
        if (
            tb.bbox.x0 < fig_bbox.x0 - boundary_tol_px
            or tb.bbox.y0 < fig_bbox.y0 - boundary_tol_px
            or tb.bbox.x1 > fig_bbox.x1 + boundary_tol_px
            or tb.bbox.y1 > fig_bbox.y1 + boundary_tol_px
        ):
            issues.append(f"clipped_text: '{tb.label}' extends outside figure bounds")

    # 2. Check pairwise overlapping text bounding boxes
    n = len(text_boxes)
    for i in range(n):
        a = text_boxes[i]
        for j in range(i + 1, n):
            b = text_boxes[j]
            # Legend entries are checked against external text, not each other
            if a.kind == "legend" and b.kind == "legend":
                continue
            if _is_meaningful_overlap(a.bbox, b.bbox, min_frac=overlap_frac, min_px=overlap_min_px):
                issues.append(f"text_overlap: '{a.label}' overlaps '{b.label}'")

    # 3. Check legend clipping and legend vs. non-legend text/axes-label overlap
    for leg_name, lbb in legend_boxes:
        if (
            lbb.x0 < fig_bbox.x0 - boundary_tol_px
            or lbb.y0 < fig_bbox.y0 - boundary_tol_px
            or lbb.x1 > fig_bbox.x1 + boundary_tol_px
            or lbb.y1 > fig_bbox.y1 + boundary_tol_px
        ):
            issues.append(f"clipped_legend: '{leg_name}' extends outside figure bounds")

        for tb in text_boxes:
            if tb.kind == "legend":
                continue
            if _is_meaningful_overlap(lbb, tb.bbox, min_frac=overlap_frac, min_px=overlap_min_px):
                issues.append(f"legend_overlap: '{leg_name}' overlaps '{tb.label}'")

    unique_issues = tuple(dict.fromkeys(issues))
    return (len(unique_issues) == 0, unique_issues)
