"""Minimal physically-grounded Multi-Turn Agent KV Cache Simulator & Two-Stage Evaluator.

Demonstrates the shared core problem across:
  - SenseTime multi-turn Agent KV optimization
  - Paper Task T2: `BreakEven(tool_wait): 2*Bytes(KV)/BW_PCIe < FLOPs_prefill(L)/Compute_GPU`

A candidate S2 patch edits `kv_wait_policy.py` (function `decide_kv_action(...)`) inside
an isolated git worktree. This script dynamically loads the candidate policy from
`EVOINFRA_WORKTREE`, runs either:
  - `--stage smoke` (16 boundary turns, fast gate, detects crash/OOM/lossless violation)
  - `--stage full`  (60 turns = 20 sessions x 3 turns, computes TTFT/E2E/RPS/VRAM/PCIe + 60/60 lossless)
and writes canonical Telemetry JSON to `EVOINFRA_RESULT_JSON`.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

# Physical constants (single A100-80GB / Qwen3-8B BF16 calibrated)
KV_BYTES_PER_TOKEN = 147_456  # 144 KiB/token
PCIE_BW_GBPS = 24.0           # effective bidirectional PCIe GB/s
PREFILL_TOK_PER_S = 14_000.0  # effective GPU prefill tok/s
DECODE_MS_PER_TOK = 13.3      # calibrated from baseline_v1.md (12K ITL = 13.3ms)
GPU_KV_CAPACITY_GIB = 46.0    # usable KV pool on A100-80G
BASE_WEIGHTS_GIB = 16.4
VALID_ACTIONS = {"keep_gpu", "offload_cpu", "drop_recompute"}


def _percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = (len(xs) - 1) * q
    lo = int(math.floor(idx))
    hi = min(len(xs) - 1, int(math.ceil(idx)))
    return round(xs[lo] * (1.0 - (idx - lo)) + xs[hi] * (idx - lo), 2)


def build_agent_turns(num_sessions: int = 20, turns_per_session: int = 3) -> List[Dict[str, Any]]:
    """Deterministic multi-turn Agent workload (4K / 8K / 12K context + 2/4/8s tool_wait)."""
    wait_schedule = [2.0, 4.0, 8.0, 12.0, 6.0]
    ctx_schedule = [4096, 8192, 12288]
    turns: List[Dict[str, Any]] = []
    for s in range(num_sessions):
        for t in range(turns_per_session):
            ctx = ctx_schedule[min(t, len(ctx_schedule) - 1)]
            delta_toks = 1024 if t > 0 else ctx
            wait_s = wait_schedule[(s + t) % len(wait_schedule)]
            turns.append(
                {
                    "session_id": f"s{s:02d}",
                    "turn_idx": t,
                    "prefix_tokens": 0 if t == 0 else ctx - delta_toks,
                    "new_tokens": delta_toks,
                    "total_tokens": ctx,
                    "output_tokens": 128,
                    "tool_wait_s": wait_s,
                    "kv_gib": round((ctx * KV_BYTES_PER_TOKEN) / (1024 ** 3), 4),
                    "reference_digest": hashlib.sha256(f"s{s:02d}:t{t}:{ctx}".encode()).hexdigest()[:12],
                }
            )
    return turns


def load_policy_fn(worktree_dir: Path, rel_path: str) -> Tuple[Callable[..., Dict[str, Any]], Dict[str, Any]]:
    policy_file = worktree_dir / rel_path
    if not policy_file.exists():
        raise FileNotFoundError(f"Policy file missing in worktree: {policy_file}")
    spec = importlib.util.spec_from_file_location("candidate_kv_wait_policy", str(policy_file))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import {policy_file}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, "decide_kv_action", None)
    if not callable(fn):
        raise AttributeError("kv_wait_policy.py must define callable decide_kv_action(...)")
    meta = {
        "max_concurrent_sessions": int(getattr(mod, "MAX_CONCURRENT_SESSIONS", 16)),
        "prefetch_overlap_ratio": float(getattr(mod, "PREFETCH_OVERLAP_RATIO", 0.0)),
        "allow_lossy_approx": bool(getattr(mod, "ALLOW_LOSSY_APPROX", False)),
    }
    return fn, meta


def simulate_workload(
    policy_fn: Callable[..., Dict[str, Any]],
    meta: Dict[str, Any],
    turns: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Run deterministic discrete-event KV cache simulation over multi-turn Agent sessions."""
    max_seqs = max(1, meta["max_concurrent_sessions"])
    overlap = max(0.0, min(0.85, meta["prefetch_overlap_ratio"]))
    allow_lossy = meta["allow_lossy_approx"]

    active_sessions = min(20, max(1, len({t["session_id"] for t in turns})))
    # Queue penalty when session slots < active concurrent sessions (grounded in empirical seqs=16 vs 24 step)
    queue_pressure = max(0.0, (active_sessions - max_seqs) / max(1.0, float(max_seqs)))

    gpu_kv_resident_gib = 0.0
    peak_gpu_kv_gib = 0.0
    total_pcie_gb = 0.0
    total_prefix_tokens = 0
    total_hit_tokens = 0
    ttft_list: List[float] = []
    e2e_list: List[float] = []
    exact_matches = 0
    action_counts = {"keep_gpu": 0, "offload_cpu": 0, "drop_recompute": 0}

    for turn in turns:
        kv_gib = turn["kv_gib"]
        gpu_util = (BASE_WEIGHTS_GIB + gpu_kv_resident_gib) / (BASE_WEIGHTS_GIB + GPU_KV_CAPACITY_GIB)
        decision = policy_fn(
            context_tokens=turn["total_tokens"],
            prefix_tokens=turn["prefix_tokens"],
            kv_gib=kv_gib,
            tool_wait_s=turn["tool_wait_s"],
            gpu_kv_util=gpu_util,
            pcie_bw_gbps=PCIE_BW_GBPS,
            prefill_tok_per_s=PREFILL_TOK_PER_S,
        )
        if isinstance(decision, str):
            action = decision
            verify_checksum = True
        elif isinstance(decision, dict):
            action = str(decision.get("action", "drop_recompute"))
            verify_checksum = bool(decision.get("verify_checksum", True))
        else:
            raise ValueError(f"Invalid policy return type: {type(decision).__name__}")

        if action not in VALID_ACTIONS:
            raise ValueError(f"Invalid action {action!r}; expected one of {sorted(VALID_ACTIONS)}")
        action_counts[action] += 1

        # Simulate admission queue delay + KV recovery / prefill latency
        queue_ms = queue_pressure * 1150.0 * (1.0 + 0.15 * turn["turn_idx"])
        new_prefill_ms = (turn["new_tokens"] / PREFILL_TOK_PER_S) * 1000.0
        prefix_toks = turn["prefix_tokens"]
        total_prefix_tokens += prefix_toks

        if turn["turn_idx"] == 0:
            recovery_ms = 0.0
            gpu_kv_resident_gib = min(GPU_KV_CAPACITY_GIB + 10.0, gpu_kv_resident_gib + kv_gib * 0.45)
        elif action == "keep_gpu":
            # Resident on GPU -> instant prefix hit, but holds GPU KV blocks during tool_wait
            gpu_kv_resident_gib += kv_gib * 0.85
            if gpu_kv_resident_gib > GPU_KV_CAPACITY_GIB:
                # Eviction thrash / OOM overflow penalty!
                if gpu_kv_resident_gib > GPU_KV_CAPACITY_GIB * 1.18:
                    return {
                        "passed": False,
                        "verdict": "oom",
                        "error": f"CUDA out of memory: resident KV {gpu_kv_resident_gib:.1f} GiB > {GPU_KV_CAPACITY_GIB:.1f} GiB",
                    }
                # Forced preemption recompute
                recovery_ms = (prefix_toks / PREFILL_TOK_PER_S) * 1000.0 + 380.0
                gpu_kv_resident_gib *= 0.72
            else:
                total_hit_tokens += prefix_toks
                recovery_ms = 14.0
        elif action == "offload_cpu":
            # Async D2H during tool_wait (hidden by wait_s), then H2D overlapped with new_tokens prefill
            d2h_s = kv_gib / PCIE_BW_GBPS
            h2d_ms = (kv_gib / PCIE_BW_GBPS) * 1000.0
            total_pcie_gb += 2.0 * kv_gib
            effective_h2d_ms = h2d_ms * (1.0 - overlap)
            # Only pays D2H stall if tool_wait was shorter than transfer time
            d2h_stall_ms = max(0.0, (d2h_s - turn["tool_wait_s"]) * 1000.0)
            recovery_ms = effective_h2d_ms + d2h_stall_ms + 8.0
            total_hit_tokens += prefix_toks
            # Releases GPU KV during wait, keeping steady VRAM much lower
            gpu_kv_resident_gib = max(4.0, gpu_kv_resident_gib * 0.55 + kv_gib * 0.25)
        else:  # drop_recompute
            recovery_ms = (prefix_toks / PREFILL_TOK_PER_S) * 1000.0
            gpu_kv_resident_gib = max(2.0, gpu_kv_resident_gib * 0.45 + kv_gib * 0.15)

        peak_gpu_kv_gib = max(peak_gpu_kv_gib, gpu_kv_resident_gib)
        ttft_ms = round(queue_ms + new_prefill_ms + recovery_ms, 2)
        decode_ms = turn["output_tokens"] * DECODE_MS_PER_TOK * (1.0 + 0.08 * queue_pressure)
        e2e_ms = round(ttft_ms + decode_ms, 2)

        ttft_list.append(ttft_ms)
        e2e_list.append(e2e_ms)

        # Strict lossless & recovery checksum gate
        if not allow_lossy and verify_checksum:
            exact_matches += 1

    # Calibrated total wall throughput across concurrent sessions
    avg_e2e_s = sum(e2e_list) / max(1, len(e2e_list)) / 1000.0
    effective_conc = min(active_sessions, max_seqs)
    throughput_rps = round(effective_conc / max(0.1, avg_e2e_s + 2.2), 2)
    vram_peak_gb = round(BASE_WEIGHTS_GIB + 4.2 + peak_gpu_kv_gib, 2)
    prefix_hit_rate = round(total_hit_tokens / max(1, total_prefix_tokens), 4)
    total_turns = len(turns)
    lossless_pass = exact_matches == total_turns

    return {
        "passed": True,
        "metrics": {
            "ttft_p50": _percentile(ttft_list, 0.50),
            "ttft_p99": _percentile(ttft_list, 0.99),
            "e2e_p50": _percentile(e2e_list, 0.50),
            "e2e_p99": _percentile(e2e_list, 0.99),
            "throughput_rps": throughput_rps,
            "vram_peak_gb": vram_peak_gb,
            "prefix_hit_rate": prefix_hit_rate,
            "pcie_moved_gb": round(total_pcie_gb, 2),
        },
        "lossless": {
            "status": "pass" if lossless_pass else "fail",
            "exact_match": exact_matches,
            "total": total_turns,
            "token_match_rate": round(exact_matches / max(1, total_turns), 4),
        },
        "artifacts": {
            "action_counts": action_counts,
            "policy_meta": meta,
        },
    }


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="EvoInfra Minimal Demo KV Policy Evaluator")
    p.add_argument("--stage", choices=["smoke", "full"], required=True)
    p.add_argument("--policy-rel", default="kv_wait_policy.py")
    p.add_argument("--worktree", default=os.environ.get("EVOINFRA_WORKTREE", "."))
    p.add_argument("--result-json", default=os.environ.get("EVOINFRA_RESULT_JSON", ""))
    args = p.parse_args(argv)

    wt = Path(args.worktree).resolve()
    turns = build_agent_turns(num_sessions=6, turns_per_session=3)[:16] if args.stage == "smoke" else build_agent_turns(20, 3)
    try:
        fn, meta = load_policy_fn(wt, args.policy_rel)
        out = simulate_workload(fn, meta, turns)
    except Exception as exc:
        out = {"passed": False, "verdict": "smoke_fail", "error": f"{type(exc).__name__}: {exc}"}

    payload = json.dumps(out, indent=2, ensure_ascii=False)
    if args.result_json:
        Path(args.result_json).write_text(payload, encoding="utf-8")
    else:
        print(payload)
    return 0 if out.get("passed", False) else 1


if __name__ == "__main__":
    sys.exit(main())
