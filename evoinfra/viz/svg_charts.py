"""Pure-stdlib crisp inline SVG chart generators for EvoInfra dashboards."""
from __future__ import annotations

import html
from typing import Any, Dict, List, Optional, Tuple


PALETTE = [
    "#2563eb",  # blue
    "#10b981",  # emerald
    "#f59e0b",  # amber
    "#8b5cf6",  # violet
    "#ef4444",  # rose
    "#06b6d4",  # cyan
]


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _nice_bounds(vals: List[float], pad_frac: float = 0.14) -> Tuple[float, float]:
    if not vals:
        return 0.0, 1.0
    lo, hi = min(vals), max(vals)
    if lo == hi:
        delta = abs(lo) * 0.15 if lo != 0 else 1.0
        return lo - delta, hi + delta
    span = hi - lo
    return lo - span * pad_frac, hi + span * pad_frac


def svg_pareto_scatter(
    points: List[Dict[str, Any]],
    baseline: Optional[Dict[str, float]] = None,
    x_key: str = "e2e_p99",
    y_key: str = "vram_peak_gb",
    x_label: str = "E2E p99 Latency (ms)  ← lower is better",
    y_label: str = "VRAM Peak (GB)  ← lower is better",
    width: int = 580,
    height: int = 340,
) -> str:
    """Render an E2E vs VRAM Pareto scatter plot with baseline crosshair and Pareto frontier line."""
    valid = [p for p in points if p.get(x_key) is not None and p.get(y_key) is not None]
    xs = [float(p[x_key]) for p in valid]
    ys = [float(p[y_key]) for p in valid]
    bx = float(baseline[x_key]) if (baseline and baseline.get(x_key) is not None) else None
    by = float(baseline[y_key]) if (baseline and baseline.get(y_key) is not None) else None
    if bx is not None:
        xs.append(bx)
    if by is not None:
        ys.append(by)

    if not xs or not ys:
        return (
            f'<svg viewBox="0 0 {width} {height}" class="chart-svg">'
            f'<text x="{width/2}" y="{height/2}" text-anchor="middle" fill="#64748b" font-size="13">'
            "No verified hardware points yet (all candidates pruned or skipped).</text></svg>"
        )

    ml, mr, mt, mb = 64, 28, 24, 52
    pw, ph = width - ml - mr, height - mt - mb
    x_lo, x_hi = _nice_bounds(xs, 0.14)
    y_lo, y_hi = _nice_bounds(ys, 0.16)

    def sx(v: float) -> float:
        return ml + (v - x_lo) / max(1e-9, (x_hi - x_lo)) * pw

    def sy(v: float) -> float:
        return mt + ph - (v - y_lo) / max(1e-9, (y_hi - y_lo)) * ph

    elems: List[str] = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="Pareto scatter">',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" rx="6" fill="#f8fafc" stroke="#e2e8f0"/>',
    ]

    # Grid lines & ticks
    for i in range(5):
        frac = i / 4.0
        gx = ml + frac * pw
        xv = x_lo + frac * (x_hi - x_lo)
        elems.append(f'<line x1="{gx:.1f}" y1="{mt}" x2="{gx:.1f}" y2="{mt+ph}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        elems.append(f'<text x="{gx:.1f}" y="{mt+ph+18}" text-anchor="middle" fill="#64748b" font-size="11">{xv:.0f}</text>')
        gy = mt + ph - frac * ph
        yv = y_lo + frac * (y_hi - y_lo)
        elems.append(f'<line x1="{ml}" y1="{gy:.1f}" x2="{ml+pw}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        elems.append(f'<text x="{ml-8}" y="{gy+4:.1f}" text-anchor="end" fill="#64748b" font-size="11">{yv:.1f}</text>')

    # Highlight Pareto-dominant win quadrant (lower X and lower Y than baseline)
    if bx is not None and by is not None:
        bsx, bsy = sx(bx), sy(by)
        elems.append(
            f'<rect x="{ml}" y="{bsy:.1f}" width="{max(0.0, bsx - ml):.1f}" height="{max(0.0, mt + ph - bsy):.1f}" '
            'fill="#10b981" fill-opacity="0.08"/>'
        )
        elems.append(f'<line x1="{bsx:.1f}" y1="{mt}" x2="{bsx:.1f}" y2="{mt+ph}" stroke="#94a3b8" stroke-dasharray="5,4"/>')
        elems.append(f'<line x1="{ml}" y1="{bsy:.1f}" x2="{ml+pw}" y2="{bsy:.1f}" stroke="#94a3b8" stroke-dasharray="5,4"/>')
        # Baseline diamond
        elems.append(
            f'<polygon points="{bsx:.1f},{bsy-7:.1f} {bsx+7:.1f},{bsy:.1f} {bsx:.1f},{bsy+7:.1f} {bsx-7:.1f},{bsy:.1f}" '
            'fill="#475569" stroke="#ffffff" stroke-width="1.5"/>'
        )
        elems.append(
            f'<text x="{bsx-8:.1f}" y="{bsy-10:.1f}" text-anchor="end" fill="#334155" font-size="11" font-weight="600">'
            f'Baseline ({bx:.0f}ms, {by:.1f}GB)</text>'
        )

    # Compute 2D non-dominated frontier (minimize both x and y)
    all_pts = list(valid)
    if bx is not None and by is not None:
        all_pts.append({x_key: bx, y_key: by, "_is_base": True})
    frontier = []
    for p in sorted(all_pts, key=lambda d: (float(d[x_key]), float(d[y_key]))):
        if not frontier or float(p[y_key]) < float(frontier[-1][y_key]) - 1e-6:
            frontier.append(p)
    if len(frontier) >= 2:
        pts_str = " ".join(f"{sx(float(p[x_key])):.1f},{sy(float(p[y_key])):.1f}" for p in frontier)
        elems.append(
            f'<polyline points="{pts_str}" fill="none" stroke="#10b981" stroke-width="2" stroke-dasharray="4,3"/>'
        )

    # Data points
    group_colors: Dict[str, str] = {}
    for idx, p in enumerate(valid):
        grp = str(p.get("group", "run"))
        if grp not in group_colors:
            group_colors[grp] = p.get("color") or PALETTE[len(group_colors) % len(PALETTE)]
        color = group_colors[grp]
        px, py = sx(float(p[x_key])), sy(float(p[y_key]))
        r = 7 if p.get("highlight") else 5.5
        label = str(p.get("label", f"c{idx}"))
        title = f"{label}: {x_key}={p[x_key]}, {y_key}={p[y_key]}, reward={p.get('reward', 0)}"
        elems.append(
            f'<g><title>{_esc(title)}</title>'
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{color}" stroke="#ffffff" stroke-width="1.8"/>'
        )
        dx = 9 if px < ml + pw * 0.72 else -9
        anchor = "start" if dx > 0 else "end"
        dy = -8 if (idx % 2 == 0) else 14
        elems.append(
            f'<text x="{px+dx:.1f}" y="{py+dy:.1f}" text-anchor="{anchor}" fill="#0f172a" font-size="10.5" font-weight="600">'
            f'{_esc(label)}</text></g>'
        )

    # Axis labels
    elems.append(
        f'<text x="{ml + pw/2:.1f}" y="{height - 10}" text-anchor="middle" fill="#334155" font-size="11.5" font-weight="600">'
        f'{_esc(x_label)}</text>'
    )
    elems.append(
        f'<text x="16" y="{mt + ph/2:.1f}" text-anchor="middle" fill="#334155" font-size="11.5" font-weight="600" '
        f'transform="rotate(-90 16 {mt + ph/2:.1f})">{_esc(y_label)}</text>'
    )
    elems.append("</svg>")
    return "\n".join(elems)


def svg_reward_trajectory(
    steps: List[Dict[str, Any]],
    width: int = 580,
    height: int = 340,
) -> str:
    """Render per-candidate reward trajectory + best-so-far envelope + 0-GPU prune markers."""
    if not steps:
        return (
            f'<svg viewBox="0 0 {width} {height}" class="chart-svg">'
            f'<text x="{width/2}" y="{height/2}" text-anchor="middle" fill="#64748b" font-size="13">'
            "No trajectories recorded.</text></svg>"
        )

    ml, mr, mt, mb = 60, 28, 24, 52
    pw, ph = width - ml - mr, height - mt - mb
    rewards = [float(s.get("reward", 0.0)) for s in steps]
    y_lo, y_hi = _nice_bounds(rewards + [0.0], 0.18)
    n = len(steps)

    def sx(i: int) -> float:
        return ml + (pw / 2.0 if n == 1 else (i / (n - 1)) * pw)

    def sy(v: float) -> float:
        return mt + ph - (v - y_lo) / max(1e-9, (y_hi - y_lo)) * ph

    elems: List[str] = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="Reward trajectory">',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" rx="6" fill="#f8fafc" stroke="#e2e8f0"/>',
    ]

    for i in range(5):
        frac = i / 4.0
        gy = mt + ph - frac * ph
        yv = y_lo + frac * (y_hi - y_lo)
        elems.append(f'<line x1="{ml}" y1="{gy:.1f}" x2="{ml+pw}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        elems.append(f'<text x="{ml-8}" y="{gy+4:.1f}" text-anchor="end" fill="#64748b" font-size="11">{yv:+.2f}</text>')

    # Zero baseline
    zy = sy(0.0)
    elems.append(f'<line x1="{ml}" y1="{zy:.1f}" x2="{ml+pw}" y2="{zy:.1f}" stroke="#64748b" stroke-width="1.2" stroke-dasharray="5,4"/>')

    # Best-so-far envelope (only verified ok points count as best)
    best_line: List[str] = []
    cur_best = 0.0
    raw_line: List[str] = []
    for i, s in enumerate(steps):
        r = float(s.get("reward", 0.0))
        if s.get("verdict") == "ok" and r > cur_best:
            cur_best = r
        best_line.append(f"{sx(i):.1f},{sy(cur_best):.1f}")
        raw_line.append(f"{sx(i):.1f},{sy(r):.1f}")

    if n >= 2:
        elems.append(f'<polyline points="{" ".join(raw_line)}" fill="none" stroke="#94a3b8" stroke-width="1.5"/>')
        elems.append(f'<polyline points="{" ".join(best_line)}" fill="none" stroke="#10b981" stroke-width="2.5"/>')

    for i, s in enumerate(steps):
        px, py = sx(i), sy(float(s.get("reward", 0.0)))
        verdict = str(s.get("verdict", "ok"))
        color = "#10b981" if verdict == "ok" else ("#f59e0b" if verdict == "critique_reject" else "#ef4444")
        lbl = str(s.get("label", f"#{i}"))
        tip = f"{lbl} ({verdict}): reward={s.get('reward', 0):+.4f}"
        elems.append(
            f'<g><title>{_esc(tip)}</title>'
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="{color}" stroke="#ffffff" stroke-width="1.6"/>'
            f'<text x="{px:.1f}" y="{mt+ph+18}" text-anchor="middle" fill="#64748b" font-size="10">{_esc(lbl)}</text></g>'
        )

    elems.append(
        f'<text x="{ml + pw/2:.1f}" y="{height - 10}" text-anchor="middle" fill="#334155" font-size="11.5" font-weight="600">'
        'Candidate Evaluation Order (Green=Verified OK, Amber=0-GPU Pruned, Green Line=Best-So-Far)</text>'
    )
    elems.append(
        f'<text x="16" y="{mt + ph/2:.1f}" text-anchor="middle" fill="#334155" font-size="11.5" font-weight="600" '
        f'transform="rotate(-90 16 {mt + ph/2:.1f})">Multi-Objective Reward</text>'
    )
    elems.append("</svg>")
    return "\n".join(elems)


def svg_horizontal_bars(
    items: List[Tuple[str, float, str, str]],
    title: str = "",
    width: int = 580,
    bar_h: int = 28,
) -> str:
    """Render clean horizontal comparison bars: items = [(label, value, formatted_val, color)]."""
    if not items:
        return ""
    ml, mr, mt, mb = 165, 86, 30 if title else 14, 16
    gap = 12
    height = mt + mb + len(items) * (bar_h + gap)
    pw = width - ml - mr
    max_val = max((abs(v) for _, v, _, _ in items), default=1.0) or 1.0

    elems: List[str] = [f'<svg viewBox="0 0 {width} {height}" class="chart-svg">']
    if title:
        elems.append(f'<text x="{ml}" y="18" fill="#0f172a" font-size="12.5" font-weight="700">{_esc(title)}</text>')

    for idx, (label, val, val_text, color) in enumerate(items):
        y = mt + idx * (bar_h + gap)
        w = max(2.0, (abs(val) / max_val) * pw)
        elems.append(f'<text x="{ml - 10}" y="{y + bar_h * 0.65:.1f}" text-anchor="end" fill="#334155" font-size="11.5" font-weight="600">{_esc(label)}</text>')
        elems.append(f'<rect x="{ml}" y="{y}" width="{pw}" height="{bar_h}" rx="5" fill="#f1f5f9"/>')
        elems.append(f'<rect x="{ml}" y="{y}" width="{w:.1f}" height="{bar_h}" rx="5" fill="{color}"/>')
        elems.append(f'<text x="{ml + w + 8:.1f}" y="{y + bar_h * 0.65:.1f}" fill="#0f172a" font-size="11.5" font-weight="700">{_esc(val_text)}</text>')
    elems.append("</svg>")
    return "\n".join(elems)
