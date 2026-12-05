"""Self-contained HTML + SVG Dashboard generators for single runs and multi-run comparisons."""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from evoinfra.memory.store import ExperimentStore
from evoinfra.stages import ALL_STAGES, evaluate_stage_readiness
from evoinfra.viz.svg_charts import PALETTE, svg_horizontal_bars, svg_pareto_scatter, svg_reward_trajectory

_BASE_CSS = """
:root {
  --bg: #f8fafc;
  --card: #ffffff;
  --ink: #0f172a;
  --muted: #64748b;
  --border: #e2e8f0;
  --accent: #2563eb;
  --ok: #10b981;
  --warn: #f59e0b;
  --bad: #ef4444;
}
* { box-sizing: border-box; }
body {
  margin: 0; padding: 28px 24px 48px;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Hiragino Sans GB", sans-serif;
  background: var(--bg); color: var(--ink); line-height: 1.5;
}
.wrap { max-width: 1240px; margin: 0 auto; }
header {
  background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #1d4ed8 100%);
  color: #f8fafc; padding: 24px 28px; border-radius: 14px; margin-bottom: 20px;
  box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
}
header h1 { margin: 0 0 6px; font-size: 22px; letter-spacing: -0.01em; }
.meta { display: flex; flex-wrap: wrap; gap: 10px; font-size: 12.5px; color: #cbd5e1; margin-top: 8px; }
.pill {
  display: inline-block; padding: 2px 10px; border-radius: 999px;
  background: rgba(255,255,255,0.14); color: #f8fafc; font-weight: 600;
}
.kpi-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 14px; margin-bottom: 20px;
}
.kpi {
  background: var(--card); border: 1px solid var(--border); border-radius: 12px;
  padding: 16px 18px; box-shadow: 0 1px 3px rgba(15,23,42,0.04);
}
.kpi .label { font-size: 12px; color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; }
.kpi .val { font-size: 24px; font-weight: 800; margin: 4px 0 2px; color: var(--ink); }
.kpi .sub { font-size: 12px; color: var(--muted); }
.kpi .pos { color: #059669; font-weight: 700; }
.kpi .neg { color: #dc2626; font-weight: 700; }
.grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 18px; margin-bottom: 20px; }
.card {
  background: var(--card); border: 1px solid var(--border); border-radius: 12px;
  padding: 18px 20px; box-shadow: 0 1px 3px rgba(15,23,42,0.04); margin-bottom: 18px;
}
.card h2 { margin: 0 0 12px; font-size: 16px; color: var(--ink); display: flex; align-items: center; gap: 8px; }
.chart-svg { width: 100%; height: auto; display: block; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { padding: 10px 10px; text-align: left; border-bottom: 1px solid var(--border); vertical-align: top; }
th { background: #f8fafc; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.03em; color: var(--muted); }
.badge {
  display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 700;
}
.b-ok { background: #d1fae5; color: #065f46; }
.b-warn { background: #fef3c7; color: #92400e; }
.b-bad { background: #fee2e2; color: #991b1b; }
.b-info { background: #dbeafe; color: #1e40af; }
details { margin-top: 6px; }
summary { cursor: pointer; color: var(--accent); font-weight: 600; font-size: 12px; }
pre {
  background: #0f172a; color: #e2e8f0; padding: 12px 14px; border-radius: 8px;
  overflow-x: auto; font-size: 11.5px; line-height: 1.45; margin: 8px 0 0;
}
.stage-bar { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
.stage-step {
  padding: 6px 12px; border-radius: 8px; font-size: 12px; font-weight: 700;
  border: 1px solid var(--border); background: #f1f5f9; color: #475569;
}
.stage-step.active { background: #dbeafe; border-color: #3b82f6; color: #1d4ed8; }
.stage-step.ready { background: #d1fae5; border-color: #10b981; color: #065f46; }
footer { text-align: center; color: var(--muted); font-size: 12px; margin-top: 24px; }
"""


def _esc(x: Any) -> str:
    return html.escape(str(x), quote=True)


def _verdict_badge(verdict: str) -> str:
    cls = "b-ok" if verdict == "ok" else ("b-warn" if verdict in ("critique_reject", "skipped") else "b-bad")
    return f'<span class="badge {cls}">{_esc(verdict)}</span>'


def _fmt_pct(val: Optional[float], lower_better: bool = True) -> str:
    if val is None:
        return "—"
    good = (val < 0) if lower_better else (val > 0)
    cls = "pos" if good else ("neg" if val != 0 else "")
    return f'<span class="{cls}">{val:+.1f}%</span>'


def render_run_dashboard(
    summary: Dict[str, Any],
    store: ExperimentStore,
    out_path: str | Path,
) -> Path:
    """Generate a self-contained HTML + inline SVG dashboard for one EvoInfra run."""
    trajs = store.list_trajectories(workload=summary.get("workload", ""), limit=500)
    baseline = {}
    if trajs and isinstance(trajs[0].state_packet, dict):
        baseline = (trajs[0].state_packet.get("task") or {}).get("baseline_metrics") or {}
    if not baseline:
        for f in summary.get("frontier") or []:
            if f.get("id") == "baseline":
                baseline = f.get("metrics") or {}
                break

    # Pick best verified trajectory
    ok_trajs = [t for t in trajs if t.verdict == "ok"]
    best_t = max(ok_trajs, key=lambda t: t.reward) if ok_trajs else None
    best_m = (best_t.verify_result or {}).get("metrics", {}) if best_t else {}
    best_d = (best_t.verify_result or {}).get("delta_vs_baseline", {}) if best_t else {}

    # Scatter points
    scatter_pts: List[Dict[str, Any]] = []
    traj_steps: List[Dict[str, Any]] = []
    for t in trajs:
        cid = str((t.candidate or {}).get("candidate_id", t.round_id))
        m = (t.verify_result or {}).get("metrics") or {}
        traj_steps.append({"label": cid, "reward": t.reward, "verdict": t.verdict})
        if t.verdict == "ok" and m.get("e2e_p99") is not None and m.get("vram_peak_gb") is not None:
            scatter_pts.append(
                {
                    "label": cid,
                    "e2e_p99": float(m["e2e_p99"]),
                    "vram_peak_gb": float(m["vram_peak_gb"]),
                    "reward": t.reward,
                    "group": summary.get("run_name", "run"),
                    "highlight": (best_t is not None and t.trajectory_id == best_t.trajectory_id),
                }
            )

    pareto_svg = svg_pareto_scatter(scatter_pts, baseline=baseline)
    traj_svg = svg_reward_trajectory(traj_steps)

    # Cost & funnel bars
    stats = summary.get("stats") or {}
    costs_by_role = (summary.get("costs") or {}).get("by_role") or {}
    funnel_items = [
        ("Total Proposed", float(stats.get("total_candidates", 0)), str(stats.get("total_candidates", 0)), "#2563eb"),
        ("0-GPU Critique Retries", float(stats.get("critique_revisions", 0)), str(stats.get("critique_revisions", 0)), "#8b5cf6"),
        ("Pruned Before GPU", float(stats.get("critique_rejects", 0) + stats.get("static_fails", 0)), str(stats.get("critique_rejects", 0) + stats.get("static_fails", 0)), "#f59e0b"),
        ("Hardware Verified", float(stats.get("verified_candidates", 0)), str(stats.get("verified_candidates", 0)), "#06b6d4"),
        ("Strict OK", float(stats.get("strict_ok", 0)), str(stats.get("strict_ok", 0)), "#10b981"),
    ]
    funnel_svg = svg_horizontal_bars(funnel_items, title="Two-Stage Verification & 0-GPU Critique Funnel")

    role_items = []
    for idx, (role, info) in enumerate(sorted(costs_by_role.items())):
        toks = int(info.get("prompt_tokens", 0)) + int(info.get("completion_tokens", 0))
        wall = float(info.get("wall_time_s", 0.0))
        label = f"{role} ({info.get('calls', 0)} calls)"
        val_txt = f"{wall:.1f}s · {toks:,} tok" if toks else f"{wall:.1f}s · {info.get('gpu_seconds', 0):.1f}s GPU"
        role_items.append((label, wall, val_txt, PALETTE[idx % len(PALETTE)]))
    cost_svg = svg_horizontal_bars(role_items, title="Wall-Time & Token Cost Breakdown by Role")

    # Stage readiness badge
    stage = str(summary.get("stage", "training_free"))
    readiness = evaluate_stage_readiness(store, stage if stage in ALL_STAGES else "training_free", workload=summary.get("workload", ""))
    stage_pills = []
    for st in ALL_STAGES:
        cls = "active" if st == stage else ""
        if st == stage and readiness["ready_to_promote"]:
            cls = "ready"
        stage_pills.append(f'<span class="stage-step {cls}">{_esc(st)}</span>')
    promote_txt = (
        f"Ready to promote → <b>{_esc(readiness['next_stage'])}</b>"
        if readiness["ready_to_promote"]
        else f"Need strict_ok {readiness['counts']['strict_ok']}/{readiness['gates']['min_strict_ok']} to promote → {_esc(readiness['next_stage'])}"
    )

    # Trajectory table rows
    rows_html: List[str] = []
    for t in trajs:
        cid = str((t.candidate or {}).get("candidate_id", t.round_id))
        rev = (t.candidate or {}).get("revision", 0)
        steer_h = (t.adapter_packet or {}).get("residual_hypothesis") or "—"
        crit = t.critique or {}
        crit_str = f"{crit.get('verdict', 'pass')} (p={float(crit.get('win_prob', 0.0)):.2f})"
        m = (t.verify_result or {}).get("metrics") or {}
        d = (t.verify_result or {}).get("delta_vs_baseline") or {}
        metrics_str = (
            f"E2E: <b>{m['e2e_p99']}ms</b> ({_fmt_pct(d.get('e2e_p99_pct'))})<br>"
            f"TTFT: {m.get('ttft_p99', '—')}ms ({_fmt_pct(d.get('ttft_p99_pct'))})<br>"
            f"VRAM: {m.get('vram_peak_gb', '—')}GB ({_fmt_pct(d.get('vram_peak_gb_pct'))}) · RPS: {m.get('throughput_rps', '—')}"
            if m.get("e2e_p99") is not None
            else f'<span style="color:#64748b">{_esc((t.verify_result or {}).get("error") or "Pruned before GPU")}</span>'
        )
        lesson_rule = (t.lesson or {}).get("rule") or "—"
        payload_block = ""
        payload = (t.candidate or {}).get("payload") or {}
        if t.artifact_kind == "patch_s2" and payload.get("files"):
            files = payload["files"]
            code_parts = []
            if isinstance(files, dict):
                for fp, content in files.items():
                    code_parts.append(f"# {fp}\n{content}")
            elif isinstance(files, list):
                for item in files:
                    code_parts.append(f"# {item.get('path')}\n{item.get('content')}")
            payload_block = f"<details><summary>View evolved Python patch</summary><pre>{_esc(''.join(code_parts))}</pre></details>"
        else:
            payload_block = f"<details><summary>View payload</summary><pre>{_esc(json.dumps(payload, indent=2, ensure_ascii=False))}</pre></details>"

        rows_html.append(
            "<tr>"
            f"<td><b>{_esc(cid)}</b><br><span style='color:#64748b;font-size:11px'>rev {rev}</span></td>"
            f"<td>{_verdict_badge(t.verdict)}<br><b>{t.reward:+.4f}</b></td>"
            f"<td>{_esc(steer_h[:220])}{payload_block}</td>"
            f"<td>{_esc(crit_str)}<br><span style='color:#64748b;font-size:11px'>{_esc(', '.join(crit.get('risk_flags') or []))}</span></td>"
            f"<td>{metrics_str}</td>"
            f"<td style='font-size:12px'>{_esc(lesson_rule[:220])}</td>"
            "</tr>"
        )

    totals = (summary.get("costs") or {}).get("totals") or {}
    e2e_val = f"{best_m['e2e_p99']:.1f} ms" if "e2e_p99" in best_m else "—"
    ttft_val = f"{best_m['ttft_p99']:.1f} ms" if "ttft_p99" in best_m else "—"
    vram_val = f"{best_m['vram_peak_gb']:.2f} GB" if "vram_peak_gb" in best_m else "—"

    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>EvoInfra Dashboard · {_esc(summary.get('run_name', 'run'))}</title>
<style>{_BASE_CSS}</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>EvoInfra Dashboard · {_esc(summary.get('run_name', 'run'))}</h1>
    <div class="meta">
      <span class="pill">Stage: {_esc(stage)}</span>
      <span class="pill">Workload: {_esc(summary.get('workload', ''))} ({_esc(summary.get('artifact_kind', ''))})</span>
      <span class="pill">IWM (SLM): {_esc(summary.get('small_model', ''))}</span>
      <span class="pill">Large: {_esc(summary.get('large_executor', ''))}</span>
      <span class="pill">Verifier: {_esc(summary.get('verifier', ''))}</span>
      <span class="pill">Archive: {_esc(summary.get('archive_strategy', ''))}</span>
    </div>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="label">Best Reward</div>
      <div class="val">{float(summary.get('best_reward', 0.0)):+.4f}</div>
      <div class="sub">Stop: {_esc(summary.get('stop_reason', ''))}</div>
    </div>
    <div class="kpi">
      <div class="label">Best E2E p99</div>
      <div class="val">{e2e_val}</div>
      <div class="sub">vs baseline: {_fmt_pct(best_d.get('e2e_p99_pct'))}</div>
    </div>
    <div class="kpi">
      <div class="label">Best TTFT p99</div>
      <div class="val">{ttft_val}</div>
      <div class="sub">vs baseline: {_fmt_pct(best_d.get('ttft_p99_pct'))}</div>
    </div>
    <div class="kpi">
      <div class="label">Best VRAM Peak</div>
      <div class="val">{vram_val}</div>
      <div class="sub">vs baseline: {_fmt_pct(best_d.get('vram_peak_gb_pct'))}</div>
    </div>
    <div class="kpi">
      <div class="label">GPU Time & Cost</div>
      <div class="val">{float(totals.get('gpu_seconds', 0.0)):.1f} s</div>
      <div class="sub">API Est: ${float(totals.get('usd_estimate', 0.0)):.4f} · Verified: {stats.get('verified_candidates', 0)}/{stats.get('total_candidates', 0)}</div>
    </div>
  </div>

  <div class="card">
    <h2>Three-Stage Evolution Gate</h2>
    <div class="stage-bar">
      {' → '.join(stage_pills)}
      <span style="margin-left:10px;font-size:13px;color:#334155">{promote_txt}</span>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2>Pareto Frontier (E2E p99 vs VRAM Peak)</h2>
      {pareto_svg}
    </div>
    <div class="card">
      <h2>Evolution Reward Trajectory</h2>
      {traj_svg}
    </div>
  </div>

  <div class="grid-2">
    <div class="card">{funnel_svg}</div>
    <div class="card">{cost_svg}</div>
  </div>

  <div class="card">
    <h2>Candidate Trajectories, Critique Decisions & Distilled InfraLessons ({len(trajs)})</h2>
    <table>
      <thead>
        <tr>
          <th style="width:95px">Candidate</th>
          <th style="width:105px">Verdict / Reward</th>
          <th style="width:270px">IWM Steer & Payload</th>
          <th style="width:150px">IWM Critique (0-GPU)</th>
          <th style="width:220px">Hardware Telemetry</th>
          <th>Hook ③ Distilled Lesson</th>
        </tr>
      </thead>
      <tbody>
        {''.join(rows_html) if rows_html else '<tr><td colspan="6" style="text-align:center;color:#64748b">No trajectories yet.</td></tr>'}
      </tbody>
    </table>
  </div>

  <footer>Generated automatically by EvoInfra Built-in Visualizer · Self-contained offline HTML + inline SVG</footer>
</div>
</body>
</html>
"""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(doc, encoding="utf-8")
    return p


def render_run_dashboard_from_dir(run_dir: str | Path, out_path: Optional[str | Path] = None) -> Path:
    """Render dashboard.html from an existing EvoInfra run directory containing summary.json & memory.db."""
    rd = Path(run_dir)
    summary_path = rd / "summary.json"
    db_path = rd / "memory.db"
    if not summary_path.exists() or not db_path.exists():
        raise FileNotFoundError(f"Expected summary.json and memory.db inside {rd}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    store = ExperimentStore(db_path)
    target = Path(out_path) if out_path else (rd / "dashboard.html")
    return render_run_dashboard(summary, store, target)


def render_comparison_dashboard(
    runs: List[Tuple[str, Path]],
    out_path: str | Path,
    title: str = "EvoInfra Multi-Run / Ablation Comparison",
) -> Path:
    """Render a side-by-side comparison HTML + SVG dashboard across multiple run directories."""
    loaded: List[Dict[str, Any]] = []
    baseline: Dict[str, float] = {}
    scatter_pts: List[Dict[str, Any]] = []

    for idx, (label, run_dir) in enumerate(runs):
        rd = Path(run_dir)
        summary = json.loads((rd / "summary.json").read_text(encoding="utf-8"))
        store = ExperimentStore(rd / "memory.db")
        trajs = store.list_trajectories(limit=500)
        if not baseline and trajs and isinstance(trajs[0].state_packet, dict):
            baseline = (trajs[0].state_packet.get("task") or {}).get("baseline_metrics") or {}
        ok_trajs = [t for t in trajs if t.verdict == "ok"]
        best_t = max(ok_trajs, key=lambda t: t.reward) if ok_trajs else None
        best_m = (best_t.verify_result or {}).get("metrics", {}) if best_t else {}
        best_d = (best_t.verify_result or {}).get("delta_vs_baseline", {}) if best_t else {}
        color = PALETTE[idx % len(PALETTE)]

        for t in ok_trajs:
            m = (t.verify_result or {}).get("metrics") or {}
            if m.get("e2e_p99") is not None and m.get("vram_peak_gb") is not None:
                is_best = best_t is not None and t.trajectory_id == best_t.trajectory_id
                scatter_pts.append(
                    {
                        "label": f"{label}" if is_best else f"{label}:{t.round_id}",
                        "e2e_p99": float(m["e2e_p99"]),
                        "vram_peak_gb": float(m["vram_peak_gb"]),
                        "reward": t.reward,
                        "group": label,
                        "color": color,
                        "highlight": is_best,
                    }
                )
        loaded.append(
            {
                "label": label,
                "color": color,
                "summary": summary,
                "best_metrics": best_m,
                "best_delta": best_d,
                "totals": (summary.get("costs") or {}).get("totals") or {},
                "stats": summary.get("stats") or {},
            }
        )

    pareto_svg = svg_pareto_scatter(scatter_pts, baseline=baseline, width=640, height=360)

    reward_bars = [
        (r["label"], float(r["summary"].get("best_reward", 0.0)), f"{float(r['summary'].get('best_reward', 0.0)):+.4f}", r["color"])
        for r in loaded
    ]
    e2e_bars = []
    vram_bars = []
    if baseline.get("e2e_p99") is not None:
        e2e_bars.append(("Baseline", float(baseline["e2e_p99"]), f"{float(baseline['e2e_p99']):.1f} ms", "#64748b"))
    if baseline.get("vram_peak_gb") is not None:
        vram_bars.append(("Baseline", float(baseline["vram_peak_gb"]), f"{float(baseline['vram_peak_gb']):.2f} GB", "#64748b"))
    for r in loaded:
        if r["best_metrics"].get("e2e_p99") is not None:
            v = float(r["best_metrics"]["e2e_p99"])
            e2e_bars.append((r["label"], v, f"{v:.1f} ms", r["color"]))
        if r["best_metrics"].get("vram_peak_gb") is not None:
            v = float(r["best_metrics"]["vram_peak_gb"])
            vram_bars.append((r["label"], v, f"{v:.2f} GB", r["color"]))
    gpu_bars = [
        (r["label"], float(r["totals"].get("gpu_seconds", 0.0)), f"{float(r['totals'].get('gpu_seconds', 0.0)):.1f} s", r["color"])
        for r in loaded
    ]

    table_rows = []
    if baseline:
        table_rows.append(
            "<tr>"
            "<td><b>Baseline</b></td><td>fixed</td><td>—</td>"
            f"<td>{baseline.get('throughput_rps', '—')}</td>"
            f"<td>{baseline.get('ttft_p99', '—')} ms</td>"
            f"<td>{baseline.get('e2e_p99', '—')} ms</td>"
            f"<td>{baseline.get('vram_peak_gb', '—')} GB</td>"
            "<td>0.0000</td></tr>"
        )
    for r in loaded:
        bm = r["best_metrics"]
        bd = r["best_delta"]
        s = r["summary"]
        table_rows.append(
            "<tr>"
            f"<td><span style='display:inline-block;width:10px;height:10px;border-radius:50%;background:{r['color']};margin-right:6px'></span><b>{_esc(r['label'])}</b></td>"
            f"<td>{_esc(s.get('artifact_kind', ''))} · {_esc(s.get('small_model', ''))}</td>"
            f"<td>{float(r['totals'].get('gpu_seconds', 0.0)):.1f} s</td>"
            f"<td>{bm.get('throughput_rps', '—')} ({_fmt_pct(bd.get('throughput_rps_pct'), lower_better=False)})</td>"
            f"<td>{bm.get('ttft_p99', '—')} ms ({_fmt_pct(bd.get('ttft_p99_pct'))})</td>"
            f"<td><b>{bm.get('e2e_p99', '—')} ms</b> ({_fmt_pct(bd.get('e2e_p99_pct'))})</td>"
            f"<td><b>{bm.get('vram_peak_gb', '—')} GB</b> ({_fmt_pct(bd.get('vram_peak_gb_pct'))})</td>"
            f"<td><b>{float(s.get('best_reward', 0.0)):+.4f}</b></td>"
            "</tr>"
        )

    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{_esc(title)}</title>
<style>{_BASE_CSS}</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>{_esc(title)}</h1>
    <div class="meta">
      <span class="pill">Compared Runs: {len(loaded)}</span>
      <span class="pill">Baseline E2E: {baseline.get('e2e_p99', '—')} ms</span>
      <span class="pill">Baseline VRAM: {baseline.get('vram_peak_gb', '—')} GB</span>
    </div>
  </header>

  <div class="card">
    <h2>Side-by-Side Comparison Summary</h2>
    <table>
      <thead>
        <tr>
          <th>Run / Arm</th>
          <th>Mode & Small Model</th>
          <th>GPU Time</th>
          <th>Throughput (rps)</th>
          <th>TTFT p99</th>
          <th>E2E p99</th>
          <th>VRAM Peak</th>
          <th>Best Reward</th>
        </tr>
      </thead>
      <tbody>{''.join(table_rows)}</tbody>
    </table>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2>Combined Pareto Frontier (E2E p99 vs VRAM Peak)</h2>
      {pareto_svg}
    </div>
    <div class="card">
      {svg_horizontal_bars(reward_bars, title="Best Multi-Objective Reward (higher is better)")}
      <div style="height:14px"></div>
      {svg_horizontal_bars(gpu_bars, title="Total GPU Time Spent (lower is better)")}
    </div>
  </div>

  <div class="grid-2">
    <div class="card">{svg_horizontal_bars(e2e_bars, title="Best E2E p99 Latency (ms, lower is better)")}</div>
    <div class="card">{svg_horizontal_bars(vram_bars, title="Best VRAM Peak (GB, lower is better)")}</div>
  </div>

  <footer>Generated automatically by EvoInfra Built-in Visualizer · Self-contained offline HTML + inline SVG</footer>
</div>
</body>
</html>
"""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(doc, encoding="utf-8")
    return p
