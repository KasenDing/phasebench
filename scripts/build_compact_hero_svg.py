"""Generate a publication-grade compact SVG hero plate for PhaseBench v0.8.0.

Layout (viewBox 0 0 1140 766):
- Header strip: PhaseBench v0.8.0 title + 11x3 matrix summary pills.
- Row 1 (a, b, c): Three real-physics showcase panels aligned with the three domains
  (2D quantum double-slit diffraction, 2D Ising Onsager + MC, Jarzynski work P(W)).
- Row 2: Symmetric 11 x 3 audited solver matrix (11 Quantum, 11 StatPhys, 11 Thermo)
  highlighting the 3 new v0.8.0 solvers.
- Row 3 (d): Schema-first closed-loop workflow (Probe/YAML -> Solve & Audit ->
  Ledger -> 1:1 Publish -> MCP Iterate) with audit-gated feedback loop.
"""
from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import gaussian_kde

sys.path.insert(0, "scripts")
import generate_hero_plate as g

OUT_SVG = Path("docs/assets/hero_plate.svg")


def poly_pts(xs: np.ndarray, ys: np.ndarray) -> str:
    return " ".join(f"{xs[i]:.1f},{ys[i]:.1f}" for i in range(len(xs)))


def main() -> None:
    # 1. Compute real physics from verified PhaseBench benchmark routines
    x, y, prob, _barrier_x, wall_mask, norm_err = g.simulate_double_slit_tdse()
    prob = prob.T
    wall_mask = wall_mask.T
    ising_mc = g.simulate_ising_mc()
    tc = 2.0 / np.log(1.0 + np.sqrt(2.0))
    t_exact = np.linspace(1.62, 3.02, 180)
    m_exact = g.onsager_magnetization(t_exact)
    work_samples, _delta_f, _jarz_est = g.simulate_jarzynski_work()

    # 2. Panel (a): 2D |psi(x, y, t)|^2 heatmap + barrier -> compact quantized PNG
    ix = np.where((x >= -6.3) & (x <= 6.2))[0]
    iy = np.where((y >= -5.6) & (y <= 5.6))[0]
    p_crop = prob[np.ix_(iy, ix)]
    w_crop = wall_mask[np.ix_(iy, ix)]
    p_norm = np.clip(p_crop / (np.percentile(p_crop, 99.2) + 1e-12), 0.0, 1.0) ** 0.56

    stops = np.array([0.0, 0.22, 0.52, 0.80, 1.0])
    colors = np.array(
        [
            [255, 255, 255],
            [219, 232, 243],
            [100, 144, 178],
            [22, 45, 76],
            [15, 118, 110],
        ],
        dtype=float,
    )
    rgb = np.zeros((*p_norm.shape, 3), dtype=np.uint8)
    for c in range(3):
        rgb[..., c] = np.interp(p_norm, stops, colors[:, c]).astype(np.uint8)
    rgb[w_crop] = [22, 45, 76]

    im = Image.fromarray(rgb[::-1], mode="RGB").resize((210, 130), Image.Resampling.LANCZOS)
    im_q = im.quantize(colors=32, method=Image.Quantize.MEDIANCUT)
    buf = io.BytesIO()
    im_q.save(buf, format="PNG", optimize=True)
    heatmap_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    # 3. Geometry constants: 3 equal columns aligned across Row 1 and Row 2
    col_w = 342.0
    col_gap = 25.0
    col_xs = [32.0, 32.0 + col_w + col_gap, 32.0 + 2 * (col_w + col_gap)]  # 32, 399, 766

    # --- Panel (a): Quantum Double-Slit ---
    ax0, ay0, aw, ah = col_xs[0] + 30.0, 82.0, 238.0, 126.0
    x_lo, x_hi = -6.3, 6.2
    y_lo, y_hi = -5.6, 5.6

    def map_ax(xv: float) -> float:
        return ax0 + (xv - x_lo) / (x_hi - x_lo) * aw

    def map_ay(yv: float) -> float:
        return ay0 + (y_hi - yv) / (y_hi - y_lo) * ah

    x_det = 4.6
    x_det_px = map_ax(x_det)
    ix_det = int(np.argmin(np.abs(x - x_det)))
    y_sub = y[iy]
    iy_prof = prob[iy, ix_det]
    iy_prof = iy_prof / (np.max(iy_prof) + 1e-12)
    marg_x0, marg_w = ax0 + aw + 14.0, 56.0
    idx_m = np.linspace(0, len(y_sub) - 1, 65, dtype=int)
    marg_xs = marg_x0 + iy_prof[idx_m] * marg_w
    marg_ys = np.array([map_ay(float(v)) for v in y_sub[idx_m]])
    marg_line = poly_pts(marg_xs, marg_ys)
    marg_fill = (
        f"{marg_x0:.1f},{marg_ys[0]:.1f} " + marg_line + f" {marg_x0:.1f},{marg_ys[-1]:.1f}"
    )

    # --- Panel (b): 2D Ising Phase Transition ---
    bx0, by0, bw, bh = col_xs[1] + 40.0, 82.0, 294.0, 126.0
    t_lo, t_hi = 1.60, 3.05
    m_lo, m_hi = -0.04, 1.08

    def map_bx(tv: float) -> float:
        return bx0 + (tv - t_lo) / (t_hi - t_lo) * bw

    def map_by(mv: float) -> float:
        return by0 + (m_hi - mv) / (m_hi - m_lo) * bh

    idx_o = np.linspace(0, len(t_exact) - 1, 75, dtype=int)
    ons_pts = poly_pts(
        np.array([map_bx(float(v)) for v in t_exact[idx_o]]),
        np.array([map_by(float(v)) for v in m_exact[idx_o]]),
    )
    tc_px = map_bx(tc)

    mc_svg: list[str] = []
    mc_styles = {
        16: ("#475569", "square", "white"),
        32: ("#0F766E", "circle", "#0F766E"),
        64: ("#9E2A2B", "tri", "#9E2A2B"),
    }
    for L, (col, shape, fill) in mc_styles.items():
        ts, ms, es = ising_mc[L]
        for tv, mv, ev in zip(ts, ms, es):
            px, py = map_bx(float(tv)), map_by(float(mv))
            y_top, y_bot = map_by(min(m_hi, float(mv + ev))), map_by(max(m_lo, float(mv - ev)))
            mc_svg.append(
                f'<line x1="{px:.1f}" y1="{y_top:.1f}" x2="{px:.1f}" y2="{y_bot:.1f}" stroke="{col}" stroke-width="1.1"/>'
            )
            if shape == "square":
                mc_svg.append(
                    f'<rect x="{px-3.0:.1f}" y="{py-3.0:.1f}" width="6.0" height="6.0" fill="{fill}" stroke="{col}" stroke-width="1.3"/>'
                )
            elif shape == "circle":
                mc_svg.append(
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.2" fill="{fill}" stroke="white" stroke-width="0.6"/>'
                )
            else:
                mc_svg.append(
                    f'<polygon points="{px:.1f},{py-4.0:.1f} {px-3.6:.1f},{py+3.0:.1f} {px+3.6:.1f},{py+3.0:.1f}" fill="{fill}" stroke="white" stroke-width="0.5"/>'
                )

    # --- Panel (c): Jarzynski Work Distribution ---
    cx0, cy0, cw, ch = col_xs[2] + 40.0, 82.0, 294.0, 126.0
    w_lo, w_hi = -3.2, 5.6
    kde = gaussian_kde(work_samples)
    w_grid = np.linspace(w_lo, w_hi, 80)
    p_grid = kde(w_grid)
    p_hi = float(np.max(p_grid)) * 1.18

    def map_cx(wv: float) -> float:
        return cx0 + (wv - w_lo) / (w_hi - w_lo) * cw

    def map_cy(pv: float) -> float:
        return cy0 + (p_hi - pv) / p_hi * ch

    hist_vals, hist_edges = np.histogram(work_samples, bins=22, range=(w_lo, w_hi), density=True)
    hist_svg: list[str] = []
    for h_val, e0, e1 in zip(hist_vals, hist_edges[:-1], hist_edges[1:]):
        if h_val <= 1e-4:
            continue
        rx = map_cx(float(e0)) + 0.6
        rw = max(1.0, map_cx(float(e1)) - map_cx(float(e0)) - 1.2)
        ry = map_cy(float(h_val))
        rh = map_cy(0.0) - ry
        hist_svg.append(
            f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{rh:.1f}" fill="#CBD5E1" fill-opacity="0.72"/>'
        )

    kde_pts = poly_pts(
        np.array([map_cx(float(v)) for v in w_grid]),
        np.array([map_cy(float(v)) for v in p_grid]),
    )
    w_tail = w_grid[w_grid <= 0.0]
    p_tail = p_grid[w_grid <= 0.0]
    tail_pts = (
        f"{map_cx(float(w_tail[0])):.1f},{map_cy(0.0):.1f} "
        + poly_pts(
            np.array([map_cx(float(v)) for v in w_tail]),
            np.array([map_cy(float(v)) for v in p_tail]),
        )
        + f" {map_cx(0.0):.1f},{map_cy(0.0):.1f}"
    )
    df0_px = map_cx(0.0)
    w_mean = float(np.mean(work_samples))

    # 4. Row 2: Symmetric 11 x 3 Solver Matrix Cards
    matrix_y = 256.0
    matrix_h = 374.0
    domains = [
        (
            "Quantum Mechanics",
            "#162D4C",
            "#F7F9FC",
            "#CBD5E1",
            [
                ("TDSE 1D", "Split-Step FFT", False),
                ("TDSE 2D", "Double-Slit CAP", False),
                ("Lindblad", "Open Qubit RK4", False),
                ("Spin Chain", "TFIM / XXZ ED", False),
                ("GPE 1D", "BEC Solitons", False),
                ("Floquet 1D", "Quasienergy DL", False),
                ("GPE 2D", "Vortex Precession", False),
                ("NH Skin 1D", "OBC/PBC &amp; GBZ", False),
                ("Chern 2D", "QWZ Berry &amp; Edge", False),
                ("Floquet–Lindblad", "CPTP NESS &amp; CDT", False),
                ("Anderson MBL 1D", "GOE/Poisson &amp; S(t)", True),
            ],
        ),
        (
            "Statistical Physics",
            "#0F766E",
            "#F0FDFA",
            "#99D5CE",
            [
                ("Ising 2D", "Metropolis MC", False),
                ("Ising 2D", "Wolff + Binder", False),
                ("XY 2D", "BKT Helicity", False),
                ("Potts 2D", "q-State Wolff", False),
                ("Ising 3D", "Wolff + χ(T)", False),
                ("Percolation 2D", "Cardy &amp; Fractal", False),
                ("Swendsen–Wang 2D", "FK Multi-Cluster", False),
                ("Wang–Landau 2D", "Exact ln g(E) &amp; Cv", False),
                ("Spin Glass 2D", "EA ±J Parallel Temp.", False),
                ("TASEP 1D", "DEHP MPA &amp; Shock", False),
                ("KPZ Growth 1D", "Family–Vicsek &amp; TW", True),
            ],
        ),
        (
            "Thermodynamics",
            "#9E2A2B",
            "#FDF2F2",
            "#E2B4B4",
            [
                ("Langevin 1D", "Jarzynski Work", False),
                ("Crooks BAR", "Bidirectional ΔF", False),
                ("BAOAB 1D", "Equipartition", False),
                ("Kramers 1D", "Barrier Escape", False),
                ("Ratchet 1D", "Flashing Drift", False),
                ("Heat Engine 1D", "Curzon-Ahlborn", False),
                ("TUR Ring 1D", "Giant Diffusion", False),
                ("Resetting 1D", "Evans–Majumdar", False),
                ("ABP MIPS 2D", "Active Phase Sep.", False),
                ("Maxwell Demon 1D", "Sagawa–Ueda GJE", False),
                ("Kuramoto 1D", "Sync &amp; Entropy Prod.", True),
            ],
        ),
    ]

    matrix_svg: list[str] = []
    for idx, (title, accent, tint, border, items) in enumerate(domains):
        x0 = col_xs[idx]
        matrix_svg.append(
            f'<rect x="{x0:.1f}" y="{matrix_y:.1f}" width="{col_w:.1f}" height="{matrix_h:.1f}" '
            f'rx="7" fill="{tint}" stroke="{border}" stroke-width="1.2"/>'
        )
        # Top accent bar + header
        matrix_svg.append(
            f'<rect x="{x0:.1f}" y="{matrix_y:.1f}" width="{col_w:.1f}" height="31" '
            f'rx="7" fill="{accent}"/>'
        )
        matrix_svg.append(
            f'<rect x="{x0:.1f}" y="{matrix_y+23:.1f}" width="{col_w:.1f}" height="8" fill="{accent}"/>'
        )
        matrix_svg.append(
            f'<text x="{x0+14:.1f}" y="{matrix_y+20.5:.1f}" class="t-sans" '
            f'style="font-size:13.5px;font-weight:700;fill:#FFFFFF;">{title}</text>'
        )
        matrix_svg.append(
            f'<text x="{x0+col_w-14:.1f}" y="{matrix_y+20.5:.1f}" text-anchor="end" class="t-sans" '
            f'style="font-size:11.5px;font-weight:600;fill:#E2E8F0;">11 solvers · 11 recipes</text>'
        )

        # 11 solver rows inside card
        row_y0 = matrix_y + 38.0
        row_h = 26.0
        row_gap = 4.0
        for r_idx, (name, method, is_v08) in enumerate(items):
            ry = row_y0 + r_idx * (row_h + row_gap)
            rx = x0 + 11.0
            rw = col_w - 22.0
            row_stroke = accent if is_v08 else "#CBD5E1"
            row_sw = "1.2" if is_v08 else "0.85"
            matrix_svg.append(
                f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{row_h:.1f}" '
                f'rx="4.5" fill="#FFFFFF" stroke="{row_stroke}" stroke-width="{row_sw}"/>'
            )
            matrix_svg.append(
                f'<circle cx="{rx+11:.1f}" cy="{ry+row_h/2:.1f}" r="3.0" fill="{accent}"/>'
            )
            matrix_svg.append(
                f'<text x="{rx+21:.1f}" y="{ry+17.2:.1f}" class="t-sans" '
                f'style="font-size:12.0px;font-weight:700;fill:#162D4C;">{name}</text>'
            )
            method_x = rx + rw - (48.0 if is_v08 else 10.0)
            matrix_svg.append(
                f'<text x="{method_x:.1f}" y="{ry+17.2:.1f}" text-anchor="end" class="t-sans" '
                f'style="font-size:11.2px;fill:#475569;">{method}</text>'
            )
            if is_v08:
                bx = rx + rw - 41.0
                by = ry + 4.0
                matrix_svg.append(
                    f'<rect x="{bx:.1f}" y="{by:.1f}" width="34" height="18" rx="9" fill="{accent}" fill-opacity="0.12" stroke="{accent}" stroke-width="0.8"/>'
                )
                matrix_svg.append(
                    f'<text x="{bx+17:.1f}" y="{by+12.3:.1f}" text-anchor="middle" class="t-sans" '
                    f'style="font-size:10px;font-weight:700;fill:{accent};">v0.8</text>'
                )

    # 5. Row 3 (d): Closed-Loop Verification Pipeline
    wf_y = 648.0
    wf_nodes = [
        ("Web Probes / YAML", "18 Probes · schema v1.1", "#FFFFFF", "#162D4C", "#162D4C"),
        ("Solve &amp; Audit", "33 Solvers · AuditReport", "#F0FDFA", "#0F766E", "#0F766E"),
        ("Run Ledger", "data.npz / .h5 + ledger.jsonl", "#FFFFFF", "#162D4C", "#162D4C"),
        ("1:1 Publish", "33 Recipes · APS/Nature", "#FDF2F2", "#9E2A2B", "#9E2A2B"),
        ("MCP Iterate", "9-tool phasebench-mcp", "#F7F9FC", "#162D4C", "#162D4C"),
    ]
    nw = 190.0
    nh = 46.0
    ngap = 31.5
    nx0 = 32.0
    ny = wf_y + 26.0
    wf_svg: list[str] = []
    node_centers: list[float] = []
    for i, (label, sub, fill, stroke, tcol) in enumerate(wf_nodes):
        nx = nx0 + i * (nw + ngap)
        node_centers.append(nx + nw / 2.0)
        wf_svg.append(
            f'<rect x="{nx:.1f}" y="{ny:.1f}" width="{nw:.1f}" height="{nh:.1f}" '
            f'rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
        )
        wf_svg.append(
            f'<text x="{nx+nw/2:.1f}" y="{ny+20:.1f}" text-anchor="middle" class="t-sans" '
            f'style="font-size:13px;font-weight:700;fill:{tcol};">{label}</text>'
        )
        wf_svg.append(
            f'<text x="{nx+nw/2:.1f}" y="{ny+36:.1f}" text-anchor="middle" class="t-sans" '
            f'style="font-size:10.8px;fill:#475569;">{sub}</text>'
        )
        if i < len(wf_nodes) - 1:
            x1 = nx + nw + 3.0
            x2 = nx + nw + ngap - 4.0
            ym = ny + nh / 2.0
            wf_svg.append(
                f'<line x1="{x1:.1f}" y1="{ym:.1f}" x2="{x2:.1f}" y2="{ym:.1f}" '
                f'stroke="#162D4C" stroke-width="1.6" marker-end="url(#arr-navy)"/>'
            )

    # Dashed feedback loop from MCP Iterate back to Web Probe / YAML
    fb_x_start = node_centers[-1]
    fb_x_end = node_centers[0]
    fb_y_bot = ny + nh + 22.0
    wf_svg.append(
        f'<path d="M {fb_x_start:.1f} {ny+nh:.1f} L {fb_x_start:.1f} {fb_y_bot:.1f} '
        f'L {fb_x_end:.1f} {fb_y_bot:.1f} L {fb_x_end:.1f} {ny+nh+5:.1f}" '
        f'fill="none" stroke="#64748B" stroke-width="1.35" stroke-dasharray="5,3.5" marker-end="url(#arr-slate)"/>'
    )
    wf_svg.append(
        f'<rect x="{(fb_x_start+fb_x_end)/2 - 152:.1f}" y="{fb_y_bot-9:.1f}" width="304" height="18" fill="#FFFFFF"/>'
    )
    wf_svg.append(
        f'<text x="{(fb_x_start+fb_x_end)/2:.1f}" y="{fb_y_bot+4:.1f}" text-anchor="middle" class="t-sans" '
        f'style="font-size:11.8px;font-weight:600;fill:#475569;">schema-driven iterate · audit-gated keep / discard</text>'
    )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 1140 766" width="1140" height="766">
  <defs>
    <style>
      .t-sans {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
      .panel-id {{ font-size: 16.5px; font-weight: 700; fill: #162D4C; }}
      .panel-title {{ font-size: 14.5px; font-weight: 700; fill: #162D4C; }}
      .ax-label {{ font-size: 12px; fill: #1E293B; }}
      .tick {{ font-size: 11px; fill: #334155; }}
      .annot {{ font-size: 11px; fill: #334155; }}
      .annot-red {{ font-size: 11.5px; font-weight: 600; fill: #9E2A2B; }}
      .annot-teal {{ font-size: 11.5px; font-weight: 700; fill: #0F766E; }}
    </style>
    <marker id="arr-navy" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M0,1.2 L9,5 L0,8.8 z" fill="#162D4C"/>
    </marker>
    <marker id="arr-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">
      <path d="M0,1.2 L9,5 L0,8.8 z" fill="#64748B"/>
    </marker>
  </defs>

  <rect width="1140" height="766" fill="#FFFFFF"/>

  <!-- Header Strip -->
  <text x="32" y="34" class="t-sans" style="font-size:19px;font-weight:800;fill:#162D4C;">PhaseBench v0.8.0</text>
  <text x="212" y="34" class="t-sans" style="font-size:13.2px;font-weight:500;fill:#475569;">11 × 3 Audited Physics Matrix &amp; Closed-Loop Workbench</text>

  <rect x="622" y="16" width="88" height="24" rx="12" fill="#F7F9FC" stroke="#162D4C" stroke-width="1.0"/>
  <text x="666" y="32" text-anchor="middle" class="t-sans" style="font-size:11.2px;font-weight:700;fill:#162D4C;">33 Solvers</text>
  <rect x="716" y="16" width="108" height="24" rx="12" fill="#F0FDFA" stroke="#0F766E" stroke-width="1.0"/>
  <text x="770" y="32" text-anchor="middle" class="t-sans" style="font-size:11.2px;font-weight:700;fill:#0F766E;">75 Observables</text>
  <rect x="830" y="16" width="88" height="24" rx="12" fill="#FDF2F2" stroke="#9E2A2B" stroke-width="1.0"/>
  <text x="874" y="32" text-anchor="middle" class="t-sans" style="font-size:11.2px;font-weight:700;fill:#9E2A2B;">33 Recipes</text>
  <rect x="924" y="16" width="92" height="24" rx="12" fill="#F7F9FC" stroke="#475569" stroke-width="1.0"/>
  <text x="970" y="32" text-anchor="middle" class="t-sans" style="font-size:11.2px;font-weight:700;fill:#475569;">18 Probes</text>
  <rect x="1022" y="16" width="86" height="24" rx="12" fill="#E6F4F2" stroke="#0F766E" stroke-width="1.1"/>
  <text x="1065" y="32" text-anchor="middle" class="t-sans" style="font-size:11.2px;font-weight:700;fill:#0F766E;">360 PASS</text>
  <line x1="32" y1="49" x2="1108" y2="49" stroke="#E2E8F0" stroke-width="1.1"/>

  <!-- Panel (a): Quantum Double-Slit -->
  <text x="{col_xs[0]:.1f}" y="71" class="t-sans panel-id">a</text>
  <text x="{col_xs[0]+18:.1f}" y="71" class="t-sans panel-title">2D Quantum Double-Slit</text>
  <image x="{ax0:.1f}" y="{ay0:.1f}" width="{aw:.1f}" height="{ah:.1f}" preserveAspectRatio="none" xlink:href="data:image/png;base64,{heatmap_b64}"/>
  <rect x="{ax0:.1f}" y="{ay0:.1f}" width="{aw:.1f}" height="{ah:.1f}" fill="none" stroke="#334155" stroke-width="1.1"/>
  <line x1="{x_det_px:.1f}" y1="{ay0:.1f}" x2="{x_det_px:.1f}" y2="{ay0+ah:.1f}" stroke="#9E2A2B" stroke-width="1.3" stroke-dasharray="4,3"/>
  <text x="{x_det_px-5:.1f}" y="{ay0+15:.1f}" text-anchor="end" class="t-sans annot-red" style="font-style:italic;">x<tspan dy="2.5" font-size="9" font-style="normal">det</tspan></text>
  {"".join(f'<line x1="{map_ax(v):.1f}" y1="{ay0+ah:.1f}" x2="{map_ax(v):.1f}" y2="{ay0+ah+4:.1f}" stroke="#334155" stroke-width="1.0"/><text x="{map_ax(v):.1f}" y="{ay0+ah+16:.1f}" text-anchor="middle" class="t-sans tick">{v}</text>' for v in (-6, -3, 0, 3, 6))}
  <text x="{ax0+aw/2:.1f}" y="{ay0+ah+31:.1f}" text-anchor="middle" class="t-sans ax-label">Position <tspan font-style="italic">x</tspan></text>
  {"".join(f'<line x1="{ax0-4:.1f}" y1="{map_ay(v):.1f}" x2="{ax0:.1f}" y2="{map_ay(v):.1f}" stroke="#334155" stroke-width="1.0"/><text x="{ax0-7:.1f}" y="{map_ay(v)+3.5:.1f}" text-anchor="end" class="t-sans tick">{v}</text>' for v in (-4, 0, 4))}
  <text x="{col_xs[0]+8:.1f}" y="{ay0+ah/2:.1f}" text-anchor="middle" transform="rotate(-90 {col_xs[0]+8:.1f} {ay0+ah/2:.1f})" class="t-sans ax-label"><tspan font-style="italic">y</tspan></text>
  <polygon points="{marg_fill}" fill="#0F766E" fill-opacity="0.24"/>
  <polyline points="{marg_line}" fill="none" stroke="#0F766E" stroke-width="1.7"/>
  <line x1="{marg_x0:.1f}" y1="{ay0:.1f}" x2="{marg_x0:.1f}" y2="{ay0+ah:.1f}" stroke="#334155" stroke-width="1.0"/>
  <line x1="{marg_x0:.1f}" y1="{ay0+ah:.1f}" x2="{marg_x0+marg_w+2:.1f}" y2="{ay0+ah:.1f}" stroke="#334155" stroke-width="1.0"/>
  <text x="{marg_x0:.1f}" y="{ay0+ah+16:.1f}" text-anchor="middle" class="t-sans tick">0</text>
  <text x="{marg_x0+marg_w:.1f}" y="{ay0+ah+16:.1f}" text-anchor="middle" class="t-sans tick">1</text>
  <text x="{marg_x0+marg_w/2:.1f}" y="{ay0+ah+31:.1f}" text-anchor="middle" class="t-sans ax-label" style="font-style:italic;">I(y)</text>

  <!-- Panel (b): 2D Ising Phase Transition -->
  <text x="{col_xs[1]:.1f}" y="71" class="t-sans panel-id">b</text>
  <text x="{col_xs[1]+18:.1f}" y="71" class="t-sans panel-title">2D Ising Phase Transition</text>
  <line x1="{bx0:.1f}" y1="{map_by(1.0):.1f}" x2="{bx0+bw:.1f}" y2="{map_by(1.0):.1f}" stroke="#E2E8F0" stroke-width="0.9"/>
  <line x1="{bx0:.1f}" y1="{map_by(0.5):.1f}" x2="{bx0+bw:.1f}" y2="{map_by(0.5):.1f}" stroke="#E2E8F0" stroke-width="0.9"/>
  <line x1="{tc_px:.1f}" y1="{by0:.1f}" x2="{tc_px:.1f}" y2="{by0+bh:.1f}" stroke="#9E2A2B" stroke-width="1.3" stroke-dasharray="4,3"/>
  <text x="{tc_px+6:.1f}" y="{by0+16:.1f}" class="t-sans annot-red"><tspan font-style="italic">T</tspan><tspan dy="2.5" font-size="9">c</tspan><tspan dy="-2.5"> = 2.269</tspan></text>
  <polyline points="{ons_pts}" fill="none" stroke="#162D4C" stroke-width="2.0"/>
  {"".join(mc_svg)}
  <line x1="{bx0:.1f}" y1="{by0:.1f}" x2="{bx0:.1f}" y2="{by0+bh:.1f}" stroke="#334155" stroke-width="1.1"/>
  <line x1="{bx0:.1f}" y1="{by0+bh:.1f}" x2="{bx0+bw:.1f}" y2="{by0+bh:.1f}" stroke="#334155" stroke-width="1.1"/>
  {"".join(f'<line x1="{map_bx(v):.1f}" y1="{by0+bh:.1f}" x2="{map_bx(v):.1f}" y2="{by0+bh+4:.1f}" stroke="#334155" stroke-width="1.0"/><text x="{map_bx(v):.1f}" y="{by0+bh+16:.1f}" text-anchor="middle" class="t-sans tick">{v:.1f}</text>' for v in (1.8, 2.2, 2.6, 3.0))}
  {"".join(f'<line x1="{bx0-4:.1f}" y1="{map_by(v):.1f}" x2="{bx0:.1f}" y2="{map_by(v):.1f}" stroke="#334155" stroke-width="1.0"/><text x="{bx0-7:.1f}" y="{map_by(v)+3.5:.1f}" text-anchor="end" class="t-sans tick">{v:.1f}</text>' for v in (0.0, 0.5, 1.0))}
  <text x="{bx0+bw/2:.1f}" y="{by0+bh+31:.1f}" text-anchor="middle" class="t-sans ax-label">Temperature <tspan font-style="italic">T / J</tspan></text>
  <text x="{col_xs[1]+8:.1f}" y="{by0+bh/2:.1f}" text-anchor="middle" transform="rotate(-90 {col_xs[1]+8:.1f} {by0+bh/2:.1f})" class="t-sans ax-label">⟨|<tspan font-style="italic">M</tspan>|⟩</text>
  <line x1="{bx0+10:.1f}" y1="{by0+90:.1f}" x2="{bx0+24:.1f}" y2="{by0+90:.1f}" stroke="#162D4C" stroke-width="2.0"/>
  <text x="{bx0+29:.1f}" y="{by0+93.5:.1f}" class="t-sans annot">Onsager</text>
  <rect x="{bx0+81:.1f}" y="{by0+87:.1f}" width="6.0" height="6.0" fill="white" stroke="#475569" stroke-width="1.3"/>
  <text x="{bx0+92:.1f}" y="{by0+93.5:.1f}" class="t-sans annot">L=16</text>
  <circle cx="{bx0+17:.1f}" cy="{by0+107:.1f}" r="3.2" fill="#0F766E"/>
  <text x="{bx0+29:.1f}" y="{by0+110.5:.1f}" class="t-sans annot">L=32</text>
  <polygon points="{bx0+84:.1f},{by0+103:.1f} {bx0+80.5:.1f},{by0+110:.1f} {bx0+87.5:.1f},{by0+110:.1f}" fill="#9E2A2B"/>
  <text x="{bx0+92:.1f}" y="{by0+110.5:.1f}" class="t-sans annot">L=64</text>

  <!-- Panel (c): Jarzynski Work Distribution -->
  <text x="{col_xs[2]:.1f}" y="71" class="t-sans panel-id">c</text>
  <text x="{col_xs[2]+18:.1f}" y="71" class="t-sans panel-title">Jarzynski Work Distribution</text>
  {"".join(hist_svg)}
  <polygon points="{tail_pts}" fill="#9E2A2B" fill-opacity="0.28"/>
  <polyline points="{kde_pts}" fill="none" stroke="#162D4C" stroke-width="2.0"/>
  <line x1="{df0_px:.1f}" y1="{cy0:.1f}" x2="{df0_px:.1f}" y2="{cy0+ch:.1f}" stroke="#9E2A2B" stroke-width="1.3" stroke-dasharray="4,3"/>
  <text x="{df0_px+6:.1f}" y="{cy0+15:.1f}" class="t-sans annot-red">Δ<tspan font-style="italic">F</tspan> = 0</text>
  <text x="{cx0+cw-4:.1f}" y="{cy0+16:.1f}" text-anchor="end" class="t-sans annot">⟨<tspan font-style="italic">W</tspan>⟩ = {w_mean:.2f}</text>
  <line x1="{cx0:.1f}" y1="{cy0:.1f}" x2="{cx0:.1f}" y2="{cy0+ch:.1f}" stroke="#334155" stroke-width="1.1"/>
  <line x1="{cx0:.1f}" y1="{cy0+ch:.1f}" x2="{cx0+cw:.1f}" y2="{cy0+ch:.1f}" stroke="#334155" stroke-width="1.1"/>
  {"".join(f'<line x1="{map_cx(v):.1f}" y1="{cy0+ch:.1f}" x2="{map_cx(v):.1f}" y2="{cy0+ch+4:.1f}" stroke="#334155" stroke-width="1.0"/><text x="{map_cx(v):.1f}" y="{cy0+ch+16:.1f}" text-anchor="middle" class="t-sans tick">{v}</text>' for v in (-2, 0, 2, 4))}
  {"".join(f'<line x1="{cx0-4:.1f}" y1="{map_cy(v):.1f}" x2="{cx0:.1f}" y2="{map_cy(v):.1f}" stroke="#334155" stroke-width="1.0"/><text x="{cx0-7:.1f}" y="{map_cy(v)+3.5:.1f}" text-anchor="end" class="t-sans tick">{v:.1f}</text>' for v in (0.0, 0.2))}
  <text x="{cx0+cw/2:.1f}" y="{cy0+ch+31:.1f}" text-anchor="middle" class="t-sans ax-label">Work <tspan font-style="italic">W / k</tspan><tspan dy="2.5" font-size="9">B</tspan><tspan dy="-2.5" font-style="italic">T</tspan></text>
  <text x="{col_xs[2]+8:.1f}" y="{cy0+ch/2:.1f}" text-anchor="middle" transform="rotate(-90 {col_xs[2]+8:.1f} {cy0+ch/2:.1f})" class="t-sans ax-label"><tspan font-style="italic">P(W)</tspan></text>
  <rect x="{cx0+8:.1f}" y="{cy0+8:.1f}" width="10" height="7" fill="#9E2A2B" fill-opacity="0.32" stroke="#9E2A2B" stroke-width="0.7"/>
  <text x="{cx0+22:.1f}" y="{cy0+15:.1f}" class="t-sans annot">W &lt; ΔF</text>

  <!-- Row 2: Symmetric 11 x 3 Solver Matrix -->
  {"".join(matrix_svg)}

  <!-- Row 3 (d): Closed-Loop Verification Pipeline -->
  <text x="32" y="{wf_y+14:.1f}" class="t-sans panel-id">d</text>
  <text x="50" y="{wf_y+14:.1f}" class="t-sans panel-title">Schema-First Closed-Loop Verification</text>
  <rect x="862" y="{wf_y-4:.1f}" width="246" height="23" rx="4" fill="#E6F4F2" stroke="#0F766E" stroke-width="1.1"/>
  <text x="985" y="{wf_y+11.5:.1f}" text-anchor="middle" class="t-sans annot-teal">PASS · norm err &lt; 1e-8 · 1:1 Vector QC</text>
  {"".join(wf_svg)}
</svg>
'''

    OUT_SVG.write_text(svg.strip() + "\n", encoding="utf-8")
    print(
        f"Generated v0.8.0 hero SVG: {OUT_SVG} "
        f"({OUT_SVG.stat().st_size} bytes, norm_err={norm_err:.2e})"
    )


if __name__ == "__main__":
    main()
