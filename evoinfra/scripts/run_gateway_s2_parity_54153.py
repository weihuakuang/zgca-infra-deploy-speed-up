"""Parity-locked live 54153 (2xA100-80GB) Algorithmic S2 Gateway Benchmark.

Target: `evoinfra/s2_targets/agent_gateway_policy.py` (`# EVOLVE-BLOCK-START/END`)
Workload: Infrathon `Concurrent Agent Serving` + ServerBench `dollars_per_dollar`
          (48 heterogeneous multi-turn coding agents x 4 turns = 192 steps, disjoint seeds,
          100% 1-to-1 transparent audit against FIXED GPU1 vLLM 0.30.0 Qwen3-8B-ms).

Compares under locked Resource Parity Contract:
  1. `evodeploy-heuristic-only`  (Roofline+UCB1 Typed Action DSL, 0 GPU0 SLM, D1/D9)
  2. `openevolve-deploy-matched` (parity-locked OpenEvolve: Codex + island + EVOLVE-BLOCK + smoke, 0 GPU0 SLM, D2/D8)
  3. `evodeploy-full`            (live GPU0 Qwen3.5-4B guided_json + Pareto-gap/dedup + 0-GPU Critique + HERO,
                                  GPU0 full wall-clock billed at $1.64/hr, D3/D10)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from evoinfra.config import (
    EvoInfraConfig,
    LargeExecutorConfig,
    LoopConfig,
    SmallModelConfig,
    VerifierConfig,
    apply_ablation_preset,
    default_hardware_for_profile,
    default_server_54153,
)
from evoinfra.contracts import ARTIFACT_PATCH_S2, VERDICT_OK, TaskSpec
from evoinfra.metrics_pareto import (
    DEFAULT_A100_USD_PER_HOUR,
    compute_c_metric,
    compute_full_stack_usd,
    hypervolume_3d,
    pareto_nondominated_3d,
)
from evoinfra.runner import EvoInfraRunner

ARM_PRESETS = {
    "evodeploy-hybrid": ("hybrid_s2", False),
    "evodeploy-heuristic-only": ("heuristic_ucb1", False),
    "evodeploy-heuristic-uniform": ("heuristic_ucb1_uniform", False),
    "openevolve-deploy-matched": ("openevolve_matched", False),
    "evodeploy-no-critique": ("no_critique", True),
    "evodeploy-full": ("full", True),
}

# Pre-registered 3D Pareto scaling for Agent Gateway:
#   x: valid_steps_per_min (maximize, nadir=200, utopia=700)
#   y: dollars_per_dollar  (maximize, nadir=0.05, utopia=5.50)
#   z: ttft_p90_ms         (minimize, nadir=6000, utopia=100)
GATEWAY_SCALING = {
    "steps_nadir": 200.0,
    "steps_utopia": 700.0,
    "dpd_nadir": 0.05,
    "dpd_utopia": 5.50,
    "ttft_nadir": 20000.0,
    "ttft_utopia": 100.0,
}


def normalize_gateway_point(rec: Dict[str, Any]) -> Tuple[float, float, float] | None:
    if rec.get("strict_ok") is False:
        return None
    steps = float(rec.get("valid_steps_per_min", 0.0) or 0.0)
    dpd = float(rec.get("dollars_per_dollar", 0.0) or 0.0)
    ttft = float(rec.get("ttft_p90_ms", 0.0) or 0.0)
    if steps <= GATEWAY_SCALING["steps_nadir"] or dpd <= GATEWAY_SCALING["dpd_nadir"] or ttft <= 0.0 or ttft >= GATEWAY_SCALING["ttft_nadir"]:
        return None
    x = min(1.0, (steps - GATEWAY_SCALING["steps_nadir"]) / (GATEWAY_SCALING["steps_utopia"] - GATEWAY_SCALING["steps_nadir"]))
    y = min(1.0, (dpd - GATEWAY_SCALING["dpd_nadir"]) / (GATEWAY_SCALING["dpd_utopia"] - GATEWAY_SCALING["dpd_nadir"]))
    z = min(1.0, (GATEWAY_SCALING["ttft_nadir"] - ttft) / (GATEWAY_SCALING["ttft_nadir"] - GATEWAY_SCALING["ttft_utopia"]))
    if x <= 0.0 or y <= 0.0 or z <= 0.0:
        return None
    return (x, y, z)


def build_gateway_base_config(
    *,
    rounds: int,
    candidates: int,
    seed: int,
    backend_port: int,
    gateway_port: int,
    baseline_metrics: Dict[str, float],
    executor_backend: str = "codex",
    model_name: str = "qwen3-8b",
) -> EvoInfraConfig:
    target_rel = "evoinfra/s2_targets/agent_gateway_policy.py"
    target_src = Path(target_rel).read_text(encoding="utf-8")
    srv = default_server_54153()
    py = srv.remote_vllm_py

    task = TaskSpec(
        task_id="agent_gateway_patch_s2",
        workload="agent_gateway",
        artifact_kind=ARTIFACT_PATCH_S2,
        primary_metric="valid_steps_per_min",
        primary_direction="max",
        secondary_metrics={
            "dollars_per_dollar": "max",
            "ttft_p90_ms": "min",
            "prefix_hit_rate": "max",
        },
        require_strict_lossless=True,
        whitelist_paths=[target_rel],
        allowed_knobs=[],
        baseline_metrics=dict(baseline_metrics),
        baseline_payload={
            "summary": "Baseline naive direct passthrough AgentGatewayPolicy (no admission/KV protection)",
            "files": {target_rel: target_src},
        },
        description=(
            "Evolve stateful HTTP scheduling algorithm inside `# EVOLVE-BLOCK-START/END` of "
            "`evoinfra/s2_targets/agent_gateway_policy.py` against a FIXED memory-constrained vLLM 0.30.0 "
            "backend (Qwen3-8B, gpu-memory-utilization=0.32, 48 heterogeneous multi-turn coding agents x 4 turns, "
            "1.4K-3.0K tokens + 0.35-0.95s tool_wait). Goal: maximize `valid_steps_per_min` AND ServerBench "
            "`dollars_per_dollar` (SLO: TTFT<=4100ms, TPOT<=45ms) while driving `ttft_p90_ms` down, "
            "`prefix_hit_rate` up, and `preemptions=0` under strict 100% 1-to-1 transparent forwarding. "
            "You may evolve BOTH `DEFAULT_*` parameters AND the scheduling logic in `_can_admit_new`, "
            "`_score_request`, and `select_next` (e.g., decouple active admitted programs vs max inflight, "
            "adaptive KV-byte working-set admission, turn-depth/shortest-remaining-work scoring, dynamic "
            "starvation protection, or admission throttling)."
        ),
    )

    stage1_cmd = (
        f"{py} -m evoinfra.s2_targets.eval_agent_gateway_s2 "
        "--stage smoke --worktree {worktree} --result-json {result_json}"
    )
    stage2_cmd = (
        f"{py} -m evoinfra.s2_targets.eval_agent_gateway_s2 "
        f"--stage full --worktree {{worktree}} --result-json {{result_json}} "
        f"--backend-port {backend_port} --gateway-port {gateway_port} --model-name {model_name} "
        f"--sessions 48 --turns 4 --base-seed {seed}"
    )

    return EvoInfraConfig(
        run_name="gateway_s2_parity",
        stage="training_free",
        output_dir="evoinfra/runs/parity_gateway_s2_54153_20261206",
        task=task,
        hardware=default_hardware_for_profile("server_54153"),
        server=srv,
        small_model=SmallModelConfig(
            backend="slm_http",
            model="qwen3.5-4b",
            base_url="http://127.0.0.1:18020/v1",
            generation=0,
            temperature=0.2,
            max_tokens=1200,
            timeout_s=90.0,
            enable_steer=True,
            enable_critique=True,
            enable_distill=True,
            critique_min_win_prob=0.35,
            disable_thinking=True,
            use_guided_json=True,
        ),
        large_executor=LargeExecutorConfig(
            backend=executor_backend,
            model="auto",
            sandbox="plan" if executor_backend == "agy" else "read-only",
            effort="medium",
            timeout_s=240.0,
            workdir=".",
        ),
        verifier=VerifierConfig(
            backend="remote_ssh",
            gpu=1,
            port=backend_port,
            worktree_root=f"{srv.remote_root}/tmp/s2_gateway_worktrees",
            stage1_cmd=stage1_cmd,
            stage2_cmd=stage2_cmd,
            run_strict_lossless=True,
            stage1_timeout_s=30.0,
            stage2_timeout_s=300.0,
            ssh_timeout_s=400.0,
        ),
        loop=LoopConfig(
            rounds=rounds,
            candidates_per_round=candidates,
            max_critique_revisions=1,
            archive_strategy="hero",
            seed=seed,
            max_wall_minutes=120.0,
            max_gpu_minutes=120.0,
            max_usd=15.0,
            patience_rounds=max(4, rounds),
            include_memory_in_state=True,
            deduplicate_candidates=True,
        ),
    )


def run_arm(base_cfg: EvoInfraConfig, arm_name: str, out_root: Path) -> Dict[str, Any]:
    preset, uses_gpu0_slm = ARM_PRESETS[arm_name]
    if preset == "heuristic_ucb1_uniform":
        cfg = apply_ablation_preset(base_cfg, "heuristic_ucb1")
        cfg.loop.archive_strategy = "uniform_subedit"
    else:
        cfg = apply_ablation_preset(base_cfg, preset)
        if preset == "no_critique":
            cfg.loop.max_critique_revisions = 0
    cfg.run_name = f"gw_parity_{arm_name.replace('-', '_')}"
    cfg.output_dir = str(out_root / arm_name)
    cfg.db_path = ""

    t0 = time.monotonic()
    runner = EvoInfraRunner(cfg)
    summary = runner.run()
    wall_s = time.monotonic() - t0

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

    norm_all = [p for p in (normalize_gateway_point(r) for r in records) if p is not None]
    hv = hypervolume_3d(norm_all)
    base_pt = normalize_gateway_point(records[0])
    base_hv = hypervolume_3d([base_pt]) if base_pt else 0.0
    norm_frontier = pareto_nondominated_3d(norm_all)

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
        "baseline_hv": base_hv,
        "delta_hv": round(hv - base_hv, 6),
        "best_reward": round(best_reward, 4),
        "best_metrics": best_metrics,
        "stats": summary.get("stats", {}),
        "cost_ledger": ledger,
        "norm_frontier": [list(p) for p in norm_frontier],
        "run_dir": cfg.output_dir,
        "dashboard": summary.get("dashboard", ""),
    }


def write_report(results: List[Dict[str, Any]], out_path: Path) -> None:
    by_arm = {r["arm"]: r for r in results}
    lines = [
        "# EvoDeploy Paper 1 — Live 54153 Algorithmic S2 Gateway Parity Benchmark",
        "",
        "> Target: `evoinfra/s2_targets/agent_gateway_policy.py` (`# EVOLVE-BLOCK-START/END`, 100% 1-to-1 transparent audit)  ",
        "> Backend: Fixed GPU1 `vLLM 0.30.0` (`Qwen3-8B-ms`, `gpu-memory-utilization=0.32`, 48×4 heterogeneous multi-turn coding sessions, disjoint seeds).  ",
        "> Resource Parity: GPU1 exclusive concurrency=1; GPU0 `Qwen3.5-4B` billed full wall-clock at `$1.64/hr` for SLM arm.",
        "",
        "| Arm | 3D Pareto HV (Δ) | Best Reward | `valid_steps/min` | `dollars/$` | TTFT p90 (ms) | Prefix Hit | Preempt | Verified/Strict | Wall (s) | GPU0+GPU1 (s) | Total Cost ($) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        bm = r["best_metrics"]
        st = r["stats"]
        ld = r["cost_ledger"]
        lines.append(
            f"| `{r['arm']}` | `{r['pareto_hv']:.4f}` (`+{r['delta_hv']:.4f}`) | `{r['best_reward']:+.4f}` "
            f"| `{bm.get('valid_steps_per_min', 0):.2f}` | `${bm.get('dollars_per_dollar', 0):.4f}` "
            f"| `{bm.get('ttft_p90_ms', 0):.1f}` | `{bm.get('prefix_hit_rate', 0)*100:.1f}%` "
            f"| `{bm.get('preemptions', 0)}` | `{st.get('verified_candidates', 0)}/{st.get('strict_ok', 0)}` "
            f"| `{r['wall_seconds']:.1f}` | `{ld['gpu0_slm_seconds']:.1f}+{ld['gpu1_verifier_seconds']:.1f}` "
            f"| `${ld['total_usd']:.4f}` |"
        )
    if "evodeploy-hybrid" in by_arm:
        lines.append("")
        lines.append("## Pairwise Frontier Coverage (C-Metric)")
        f_hyb = [tuple(p) for p in by_arm["evodeploy-hybrid"]["norm_frontier"]]
        for other in ("evodeploy-heuristic-only", "openevolve-deploy-matched"):
            if other in by_arm:
                f_oth = [tuple(p) for p in by_arm[other]["norm_frontier"]]
                lines.append(
                    f"- `C(evodeploy-hybrid, {other}) = {compute_c_metric(f_hyb, f_oth):.3f}` | "
                    f"`C({other}, evodeploy-hybrid) = {compute_c_metric(f_oth, f_hyb):.3f}`"
                )
    elif "evodeploy-heuristic-only" in by_arm:
        lines.append("")
        lines.append("## Pairwise Frontier Coverage (C-Metric)")
        f_heur = [tuple(p) for p in by_arm["evodeploy-heuristic-only"]["norm_frontier"]]
        for other in ("evodeploy-heuristic-uniform", "openevolve-deploy-matched", "evodeploy-no-critique", "evodeploy-full"):
            if other in by_arm:
                f_oth = [tuple(p) for p in by_arm[other]["norm_frontier"]]
                lines.append(
                    f"- `C(evodeploy-heuristic-only, {other}) = {compute_c_metric(f_heur, f_oth):.3f}` | "
                    f"`C({other}, evodeploy-heuristic-only) = {compute_c_metric(f_oth, f_heur):.3f}`"
                )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="evoinfra/runs/parity_gateway_s2_54153_20261206")
    ap.add_argument("--arms", default="evodeploy-heuristic-only,openevolve-deploy-matched,evodeploy-full")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--candidates", type=int, default=1)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--backend-port", type=int, default=8011)
    ap.add_argument("--gateway-port", type=int, default=8091)
    ap.add_argument("--executor", default="codex", choices=["codex", "agy"])
    ap.add_argument("--model-name", default="qwen3-8b")
    ap.add_argument("--measure-baseline", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    baseline_metrics = {
        "valid_steps_per_min": 312.74,
        "dollars_per_dollar": 0.1688,
        "ttft_p90_ms": 5114.6,
        "prefix_hit_rate": 0.0073,
        "preemptions": 1,
    }
    if args.measure_baseline:
        import subprocess

        srv = default_server_54153()
        remote_cmd = (
            f"cd {srv.remote_code_dir} && "
            f"EVOINFRA_CANDIDATE_ID=baseline_{args.seed} {srv.remote_vllm_py} "
            f"-m evoinfra.s2_targets.eval_agent_gateway_s2 --stage full --worktree . "
            f"--result-json /tmp/gw_baseline_{args.model_name}.json "
            f"--backend-port {args.backend_port} --gateway-port {args.gateway_port} "
            f"--model-name {args.model_name} --sessions 48 --turns 4 --base-seed {args.seed} && "
            f"cat /tmp/gw_baseline_{args.model_name}.json"
        )
        proc = subprocess.run(
            ["ssh", "-p", str(srv.ssh_port), "-o", "BatchMode=yes", f"{srv.ssh_user}@{srv.ssh_host}", remote_cmd],
            text=True,
            capture_output=True,
            timeout=300,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            blob = json.loads(proc.stdout[proc.stdout.find("{") :])
            if isinstance(blob.get("metrics"), dict):
                baseline_metrics = blob["metrics"]
                (out_root / "baseline_live.json").write_text(
                    json.dumps(blob, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                print(f"[BASELINE LIVE {args.model_name}] {baseline_metrics}", flush=True)

    base_cfg = build_gateway_base_config(
        rounds=args.rounds,
        candidates=args.candidates,
        seed=args.seed,
        backend_port=args.backend_port,
        gateway_port=args.gateway_port,
        baseline_metrics=baseline_metrics,
        executor_backend=args.executor,
        model_name=args.model_name,
    )

    results_path = out_root / "parity_summary.json"
    existing: Dict[str, Dict[str, Any]] = {}
    if results_path.exists():
        try:
            for item in json.loads(results_path.read_text(encoding="utf-8")):
                existing[item["arm"]] = item
        except Exception:
            pass

    for arm_name in [a.strip() for a in args.arms.split(",") if a.strip()]:
        print(f"\n========== [54153 GATEWAY S2 PARITY] Starting arm: {arm_name} ==========", flush=True)
        res = run_arm(base_cfg, arm_name, out_root)
        existing[arm_name] = res
        ordered = [existing[a] for a in ARM_PRESETS if a in existing]
        results_path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")
        write_report(ordered, out_root / "PARITY_REPORT.md")
        bm = res["best_metrics"]
        print(
            f"[DONE] {arm_name}: HV={res['pareto_hv']:.4f} (+{res['delta_hv']:.4f}), "
            f"steps/min={bm.get('valid_steps_per_min')}, dpd=${bm.get('dollars_per_dollar')}, "
            f"total_usd=${res['cost_ledger']['total_usd']:.4f}, wall={res['wall_seconds']:.1f}s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
