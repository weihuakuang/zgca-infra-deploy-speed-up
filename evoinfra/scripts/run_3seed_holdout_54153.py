"""3-Seed Paired Holdout Benchmark + Contiguous Time-Block Bootstrap 95% CI (D5/D14).

Compares `evodeploy-hybrid` (Roofline+UCB1 warm-start -> Open #EVOLVE-BLOCK synthesis),
`evodeploy-heuristic-only` (Roofline+UCB1), and `openevolve-deploy-matched` across 3
independent disjoint holdout seeds on 54153 GPU1, reporting:
  - All paired per-seed outcomes (HV, valid_steps/min, dollars/$, TTFT p90, wall_s, total_usd)
  - Run-level median & min-max range
  - Contiguous time-block bootstrap 95% CI across verified step metrics
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

from evoinfra.metrics_pareto import block_bootstrap_ci


def summarize_3seed(out_root: Path, seeds: List[int], arms: List[str]) -> Dict[str, Any]:
    by_arm: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms}
    for s in seeds:
        sp = out_root / f"seed_{s}" / "parity_summary.json"
        if not sp.exists():
            continue
        rows = {r["arm"]: r for r in json.loads(sp.read_text(encoding="utf-8"))}
        for a in arms:
            if a in rows:
                r = dict(rows[a])
                r["seed"] = s
                by_arm[a].append(r)

    summary: Dict[str, Any] = {"seeds": seeds, "arms": {}}
    lines = [
        "# EvoDeploy Paper 1 — 3-Seed Paired Holdout Report (D5/D14)",
        "",
        "| Arm | Runs | HV Median [Min–Max] | HV Block-Bootstrap 95% CI | `steps/min` Median | `dollars/$` Median | TTFT p90 Median (ms) | Wall Median (s) | Cost Median ($) |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for a in arms:
        runs = by_arm[a]
        if not runs:
            continue
        hvs = [float(r["pareto_hv"]) for r in runs]
        steps = [float(r["best_metrics"].get("valid_steps_per_min", 0.0)) for r in runs]
        dpds = [float(r["best_metrics"].get("dollars_per_dollar", 0.0)) for r in runs]
        t90s = [float(r["best_metrics"].get("ttft_p90_ms", 0.0)) for r in runs]
        walls = [float(r["wall_seconds"]) for r in runs]
        usds = [float(r["cost_ledger"]["total_usd"]) for r in runs]
        ci_hv = block_bootstrap_ci(hvs, block_size=2, n_resamples=2000, seed=42)
        ci_dpd = block_bootstrap_ci(dpds, block_size=2, n_resamples=2000, seed=42)
        summary["arms"][a] = {
            "n_runs": len(runs),
            "per_seed": [
                {
                    "seed": r["seed"],
                    "hv": r["pareto_hv"],
                    "steps_per_min": r["best_metrics"].get("valid_steps_per_min"),
                    "dollars_per_dollar": r["best_metrics"].get("dollars_per_dollar"),
                    "ttft_p90_ms": r["best_metrics"].get("ttft_p90_ms"),
                    "wall_s": r["wall_seconds"],
                    "total_usd": r["cost_ledger"]["total_usd"],
                }
                for r in runs
            ],
            "hv_median": round(statistics.median(hvs), 4),
            "hv_minmax": [round(min(hvs), 4), round(max(hvs), 4)],
            "hv_ci95": ci_hv,
            "dpd_median": round(statistics.median(dpds), 4),
            "dpd_ci95": ci_dpd,
            "steps_median": round(statistics.median(steps), 2),
            "wall_median": round(statistics.median(walls), 1),
            "usd_median": round(statistics.median(usds), 4),
        }
        lines.append(
            f"| `{a}` | `{len(runs)}` | `{statistics.median(hvs):.4f}` [`{min(hvs):.4f}`–`{max(hvs):.4f}`] "
            f"| `[`{ci_hv['ci_low']:.4f}`, `{ci_hv['ci_high']:.4f}`]` "
            f"| `{statistics.median(steps):.2f}` | `${statistics.median(dpds):.4f}` "
            f"| `{statistics.median(t90s):.1f}` | `{statistics.median(walls):.1f}` | `${statistics.median(usds):.4f}` |"
        )

    lines.append("")
    lines.append("## Per-Seed Paired Outcomes")
    lines.append("| Seed | Arm | 3D HV | `steps/min` | `dollars/$` | TTFT p90 (ms) | Wall (s) | Total Cost ($) |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
    for s in seeds:
        for a in arms:
            for r in by_arm[a]:
                if r["seed"] == s:
                    bm = r["best_metrics"]
                    lines.append(
                        f"| `{s}` | `{a}` | `{r['pareto_hv']:.4f}` | `{bm.get('valid_steps_per_min', 0):.2f}` "
                        f"| `${bm.get('dollars_per_dollar', 0):.4f}` | `{bm.get('ttft_p90_ms', 0):.1f}` "
                        f"| `{r['wall_seconds']:.1f}` | `${r['cost_ledger']['total_usd']:.4f}` |"
                    )

    (out_root / "HOLDOUT_3SEED_SUMMARY.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_root / "HOLDOUT_3SEED_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="evoinfra/runs/holdout_3seed_hybrid_54153_20261206")
    ap.add_argument("--arms", default="evodeploy-hybrid,evodeploy-heuristic-only,openevolve-deploy-matched")
    ap.add_argument("--seeds", default="6026,7026,8026")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--executor", default="codex", choices=["codex", "agy"])
    ap.add_argument("--model-name", default="qwen3-8b")
    ap.add_argument("--backend-port", type=int, default=8011)
    ap.add_argument("--gateway-port", type=int, default=8091)
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]

    for s in seeds:
        seed_dir = out_root / f"seed_{s}"
        print(f"\n================ [3-SEED HOLDOUT] Running seed={s} ================", flush=True)
        cmd = [
            sys.executable,
            "-u",
            "evoinfra/scripts/run_gateway_s2_parity_54153.py",
            "--arms",
            ",".join(arms),
            "--executor",
            args.executor,
            "--model-name",
            args.model_name,
            "--rounds",
            str(args.rounds),
            "--candidates",
            "1",
            "--seed",
            str(s),
            "--backend-port",
            str(args.backend_port),
            "--gateway-port",
            str(args.gateway_port),
            "--out",
            str(seed_dir),
        ]
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            print(f"[WARN] seed={s} exited with code {proc.returncode}", flush=True)
        summarize_3seed(out_root, seeds, arms)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
