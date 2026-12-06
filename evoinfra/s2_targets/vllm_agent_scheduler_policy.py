"""Evolvable S2 Middleware Policy for vLLM 0.30.0 Multi-Turn Agent Workloads.

WHITELISTED FOR S2 CODE EVOLUTION (`patch_s2`).
EvoInfra's Small-Model Infra-LoRA (Qwen3.5-4B/9B) steers Codex/AGY to evolve
the Python decision logic below. Every patch is verified inside an isolated
worktree sandbox through:
  Stage 1: Fast AST + Roofline + determinism smoke check (<2s, 0 GPU)
  Stage 2: Real vLLM 0.30.0 + Qwen3-8B GPU1 benchmark on 54153
"""
from __future__ import annotations

from typing import Any, Dict

# EVOLVE-BLOCK-START
# Tunable policy constants (baseline mirrors conservative 32K vLLM defaults)
TARGET_SESSION_SLOTS = 16
BLOCK_SIZE = 64
BATCHED_TOKEN_CAP = 8192
VRAM_UTIL = 0.85
ENABLE_PREFIX_CACHING = True
STRICT_MAX_BATCHED_TOKENS = 8192


def should_enable_offload(
    tool_wait_s: float,
    kv_gib: float,
    pcie_bw_gbps: float,
    prefix_hit_rate: float,
) -> float:
    """Return CPU KV offload pool size in GiB based on Roofline break-even.

    Baseline: keep offload disabled (0.0) unless explicit evidence justifies PCIe transfer.
    """
    del tool_wait_s, kv_gib, pcie_bw_gbps, prefix_hit_rate
    return 0.0


def build_runtime_policy(
    workload_stats: Dict[str, Any],
    hw_profile: Dict[str, Any],
) -> Dict[str, Any]:
    """Synthesize concrete vLLM runtime middleware settings from workload & hardware physics."""
    active_sessions = int(workload_stats.get("concurrency", 20))
    prefix_hit_rate = float(workload_stats.get("prefix_hit_rate", 0.99))
    avg_tool_wait_s = float(workload_stats.get("avg_tool_wait_s", 4.0))
    require_strict = bool(workload_stats.get("require_strict_lossless", True))
    max_model_len = int(workload_stats.get("max_model_len", 32768))
    pcie_bw = float(hw_profile.get("pcie_bw_gbps", 32.0))

    # Baseline keeps conservative fixed slot cap (causes queueing when active_sessions > 16)
    del active_sessions
    max_num_seqs = int(TARGET_SESSION_SLOTS)
    batched_tokens = int(BATCHED_TOKEN_CAP)
    if require_strict:
        batched_tokens = min(batched_tokens, STRICT_MAX_BATCHED_TOKENS)

    offload_gib = should_enable_offload(
        tool_wait_s=avg_tool_wait_s,
        kv_gib=1.8,
        pcie_bw_gbps=pcie_bw,
        prefix_hit_rate=prefix_hit_rate,
    )

    return {
        "block_size": int(BLOCK_SIZE),
        "max_num_seqs": max_num_seqs,
        "max_num_batched_tokens": batched_tokens,
        "gpu_memory_utilization": float(VRAM_UTIL),
        "enable_prefix_caching": bool(ENABLE_PREFIX_CACHING),
        "kv_offloading_size_gib": float(offload_gib),
        "max_model_len": max_model_len,
        "scheduling_policy": "fcfs",
        "kv_cache_dtype": "auto",
    }
# EVOLVE-BLOCK-END
