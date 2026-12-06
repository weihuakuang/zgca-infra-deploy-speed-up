"""Parity-locked live 54153 (2xA100-80GB) S2 benchmark comparing:
  1. evodeploy-heuristic-only  (Roofline+UCB1 Typed Action DSL, 0 GPU0 SLM, D1/D9)
  2. openevolve-deploy-matched (parity-locked OpenEvolve: same Codex, EVOLVE-BLOCK, StaticGate, smoke, island, 0 GPU0 SLM, D2/D8)
  3. evodeploy-full            (live GPU0 Qwen3.5-4B guided_json + 0-GPU Critique + HERO, GPU0 full wall-clock billed, D3/D10)

All arms share:
  - Identical S2 target: `evoinfra/s2_targets/vllm_agent_scheduler_policy.py` with `# EVOLVE-BLOCK-START/END`
  - Exclusive GPU1 concurrency=1 verification (`vLLM 0.30.0 + Qwen3-8B-ms`, `agent_tool`)
  - Cold-start M3 memory DB per arm
  - Frozen 3D Pareto HV + C-metric + Full-Stack Resource Ledger ($1.64/hr per A100 + API $)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

from evoinfra.config import EvoInfraConfig, apply_ablation_preset
from evoinfra.contracts import VERDICT_OK
from evoinfra.metrics_pareto import (
    DEFAULT_A100_USD_PER_HOUR,
    ParetoScalingSpec,
    compute_c_metric,
    compute_full_stack_usd,
    compute_pareto_hv,
    pareto_nondominated_3d,
)
from evoinfra.runner import EvoInfraRunner

ARM_PRESETS = {
    "evodeploy-heuristic-only": ("heuristic_ucb1", False),
    "openevolve-deploy-matched": ("openevolve_matched", False),
    "evodeploy-full": ("full", True),
}


def build_base_s2_config(
    base_cfg_path: Path,
    rounds: int,
    candidates_per_round: int,
    seed: int,
) -> EvoInfraConfig:
    cfg = EvoInfraConfig.from_dict(json.loads(base_cfg_path.read_text(encoding="utf-8")))
    # Sync baseline file content directly from disk so EVOLVE-BLOCK markers match byte-for-byte
    target_rel = "evoinfra/s2_targets/vllm_agent_scheduler_policy.py"
    target_src = Path(target_rel).read_text(encoding="utf-8")
    cfg.task.whitelist_paths = [target_rel]
    cfg.task.baseline_payload = {
        "summary": "Baseline conservative vllm_agent_scheduler_policy.py (TARGET_SESSION_SLOTS=16, BLOCK_SIZE=64, VRAM_UTIL=0.85)",
        "files": {target_rel: target_src},
    }
    cfg.small_model.use_guided_json = True
    cfg.loop.rounds = rounds
    cfg.loop.candidates_per_round = candidates_per_round
    cfg.loop.seed = seed
    cfg.loop.patience_rounds = max(3, rounds)
    return cfg


def run_arm(
    base_cfg: EvoInfraConfig,
    arm_name: str,
    out_root: Path,
) -> Dict[str, Any]:
    preset, uses_gpu0_slm = ARM_PRESETS[arm_name]
    cfg = apply_ablation_preset(base_cfg, preset)
    cfg.run_name = f"parity_s2_{arm_name.replace('-', '_')}"
    cfg.output_dir = str(out_root / arm_name)
    cfg.db_path = ""  # cold-start memory DB inside arm dir

    t0 = time.monotonic()
    runner = EvoInfraRunner(cfg)
    summary = runner.run()
    wall_s = time.monotonic() - t0

    scaling = ParetoScalingSpec.from_baseline(cfg.task.baseline_metrics)
    records: List[Dict[str, Any]] = [dict(cfg.task.baseline_metrics, strict_ok=True)]
    best_metrics: Dict[str, Any] = dict(cfg.task.baseline_metrics)
    best_reward = 0.0

    for rec in runner.store.list_trajectories(workload=cfg.task.workload, limit=500):
        vr = rec.verify_result or {}
        metrics = dict(vr.get("metrics") or {})
        if metrics:
            metrics["strict_ok"] = rec.verdict == VERDICT_OK
            records.append(metrics)
            if rec.verdict == VERDICT_OK and float(rec.reward) > best_reward:
                best_reward = float(rec.reward)
                best_metrics = metrics

    hv = compute_pareto_hv(records, scaling)
    norm_pts = pareto_nondominated_3d(
        [pt for pt in (scaling.normalize(r) for r in records) if pt is not None]
    )

    costs = summary.get("costs", {}).get("totals", {})
    by_role = summary.get("costs", {}).get("by_role", {})
    gpu1_s = float((by_role.get("verifier") or {}).get("gpu_seconds", 0.0))
    api_usd = float(costs.get("usd_estimate", 0.0))
    ledger = compute_full_stack_usd(
        api_usd=api_usd,
        gpu1_verify_seconds=gpu1_s,
        run_wall_seconds=wall_s,
        uses_gpu0_slm=uses_gpu0_slm,
        gpu_usd_per_hour=DEFAULT_A100_USD_PER_HOUR,
    )

    return {
        "arm": arm_name,
        "preset": preset,
        "uses_gpu0_slm": uses_gpu0_slm,
        "wall_seconds": round(wall_s, 2),
        "pareto_hv": hv,
        "baseline_hv": compute_pareto_hv([records[0]], scaling),
        "delta_hv": round(hv - compute_pareto_hv([records[0]], scaling), 6),
        "best_reward": round(best_reward, 4),
        "best_metrics": best_metrics,
        "stats": summary.get("stats", {}),
        "cost_ledger": ledger,
        "norm_frontier": [list(p) for p in norm_pts],
        "run_dir": cfg.output_dir,
        "dashboard": summary.get("dashboard", ""),
    }


def write_markdown_report(results: List[Dict[str, Any]], out_path: Path) -> None:
    by_arm = {r["arm"]: r for r in results}
    lines = [
        "# EvoDeploy Paper 1 — Live 54153 (2×A100-80GB) S2 Parity Experiment",
        "",
        "> Target: `evoinfra/s2_targets/vllm_agent_scheduler_policy.py` (`# EVOLVE-BLOCK-START/END`, strict `batch<=8192`)  ",
        "> Hardware: Exclusive GPU1 concurrency=1 (`vLLM 0.30.0 + Qwen3-8B-ms`), GPU0 `Qwen3.5-4B` billed at `$1.64/hr` full wall-clock for SLM arm.",
        "",
        "| Arm | Pareto HV (Δ vs Base) | Best Reward | E2E p99 (ms) | TTFT p99 (ms) | VRAM (GB) | Verified / Strict | Pruned (Crit/Stat/Dup) | Wall (s) | GPU0+GPU1 (s) | Total Cost ($) |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for r in results:
        bm = r["best_metrics"]
        st = r["stats"]
        ld = r["cost_ledger"]
        lines.append(
            f"| `{r['arm']}` | `{r['pareto_hv']:.4f}` (`+{r['delta_hv']:.4f}`) | `{r['best_reward']:+.4f}` "
            f"| `{bm.get('e2e_p99', 0):.1f}` | `{bm.get('ttft_p99', 0):.1f}` | `{bm.get('vram_peak_gb', 0):.2f}` "
            f"| `{st.get('verified_candidates', 0)} / {st.get('strict_ok', 0)}` "
            f"| `{st.get('critique_rejects', 0)} / {st.get('static_fails', 0)} / {st.get('duplicates_skipped', 0)}` "
            f"| `{r['wall_seconds']:.1f}` | `{ld['gpu0_slm_seconds']:.1f} + {ld['gpu1_verifier_seconds']:.1f}` "
            f"| `${ld['total_usd']:.4f}` |"
        )
    if "evodeploy-full" in by_arm:
        lines.append("")
        lines.append("## Pairwise Frontier Coverage (C-Metric)")
        f_full = [tuple(p) for p in by_arm["evodeploy-full"]["norm_frontier"]]
        for other_name in ("evodeploy-heuristic-only", "openevolve-deploy-matched"):
            if other_name in by_arm:
                f_oth = [tuple(p) for p in by_arm[other_name]["norm_frontier"]]
                c_ab = compute_c_metric(f_full, f_oth)
                c_ba = compute_c_metric(f_oth, f_full)
                lines.append(
                    f"- `C(evodeploy-full, {other_name}) = {c_ab:.3f}` | `C({other_name}, evodeploy-full) = {c_ba:.3f}`"
                )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="evoinfra/configs/case2_s2_patch_54153.json")
    ap.add_argument("--out", default="evoinfra/runs/parity_s2_54153_20261206")
    ap.add_argument("--arms", default="evodeploy-heuristic-only,openevolve-deploy-matched,evodeploy-full")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--candidates", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    base_cfg = build_base_s2_config(Path(args.config), args.rounds, args.candidates, args.seed)

    results_path = out_root / "parity_summary.json"
    existing: Dict[str, Dict[str, Any]] = {}
    if results_path.exists():
        try:
            for item in json.loads(results_path.read_text(encoding="utf-8")):
                existing[item["arm"]] = item
        except Exception:
            pass

    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    for arm_name in arm_list:
        print(f"\n========== [54153 LIVE PARITY] Starting arm: {arm_name} ==========", flush=True)
        res = run_arm(base_cfg, arm_name, out_root)
        existing[arm_name] = res
        ordered = [existing[a] for a in ARM_PRESETS if a in existing]
        results_path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")
        write_markdown_report(ordered, out_root / "PARITY_REPORT.md")
        print(
            f"[DONE] {arm_name}: HV={res['pareto_hv']:.4f} (+{res['delta_hv']:.4f}), "
            f"reward={res['best_reward']:+.4f}, total_usd=${res['cost_ledger']['total_usd']:.4f}, "
            f"wall={res['wall_seconds']:.1f}s",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
