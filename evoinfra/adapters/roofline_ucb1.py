"""Competitive Typed-Action Deterministic Baseline: Roofline Bottleneck Router + UCB1 Bandit.

Implements Kill Criterion 1 / Defense D1 & D9:
- Zero SLM calls (0 GPU0 seconds, $0 API).
- Shares the exact same Typed Action DSL (`proposed_delta`, `edit_scope`, `hard_guardrails`),
  EVOLVE-BLOCK StaticGate, telemetry schema, and 25s smoke verifier as `evodeploy-guided-dsl`.
- Classifies the active hardware bottleneck via deterministic Roofline rules, then selects
  legal typed actions using UCB1 over observed empirical rewards in `StatePacket.recent_runs`.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from evoinfra.adapters.heuristic import HeuristicInfraAdapter
from evoinfra.config import SmallModelConfig
from evoinfra.contracts import (
    ARTIFACT_PATCH_S2,
    CandidateArtifact,
    CostEntry,
    CritiqueDecision,
    GateResult,
    InfraAdapterPacket,
    InfraLesson,
    StatePacket,
    VerifyResult,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _arm_key(delta: Dict[str, Any]) -> str:
    return json.dumps(delta, sort_keys=True, separators=(",", ":"))


class RooflineUCB1Adapter(HeuristicInfraAdapter):
    """Roofline bottleneck router + UCB1 multi-armed bandit over legal Typed Action DSL arms."""

    name: str = "roofline_ucb1"

    def __init__(self, cfg: SmallModelConfig, exploration_c: float = 0.35) -> None:
        super().__init__(cfg)
        self.model_name = "roofline-ucb1-typed-dsl-v1"
        self.exploration_c = float(exploration_c)

    def _classify_bottleneck(self, state: StatePacket) -> Tuple[str, str]:
        hw = state.hardware or {}
        metrics = state.anchor_metrics or {}
        vram_cap = float(hw.get("vram_gb_per_gpu", 80.0) or 80.0) * max(1, int(hw.get("gpu_count", 1) or 1))
        vram_peak = float(metrics.get("vram_peak_gb", 0.0) or 0.0)
        ttft = float(metrics.get("ttft_p99", 0.0) or 0.0)
        e2e = float(metrics.get("e2e_p99", 0.0) or 0.0)
        prefix_hit = float(metrics.get("prefix_hit_rate", 1.0) if metrics.get("prefix_hit_rate") is not None else 1.0)

        if vram_cap > 0 and vram_peak / vram_cap >= 0.88:
            return (
                "vram_headroom",
                f"Peak VRAM {vram_peak:.1f}GB >= 88% of {vram_cap:.0f}GB capacity; prioritize KV memory efficiency.",
            )
        if e2e > 0 and ttft / e2e >= 0.40:
            return (
                "concurrency_queue_ttft",
                f"TTFT p99 ({ttft:.1f}ms) accounts for {100.0 * ttft / e2e:.1f}% of E2E ({e2e:.1f}ms); queueing/concurrency bound.",
            )
        if prefix_hit < 0.50:
            return (
                "kv_thrashing_prefix",
                f"Low prefix hit ({prefix_hit:.2%}); prevent KV eviction thrashing during multi-turn tool_wait.",
            )
        return (
            "pareto_balance",
            "Near latency plateau; jointly balance concurrency slots and KV VRAM utilization.",
        )

    def _candidate_action_menu(self, state: StatePacket, bottleneck: str) -> List[Tuple[str, Dict[str, Any]]]:
        task = state.task or {}
        workload = str(task.get("workload", "agent_tool"))
        kind = str(task.get("artifact_kind", "param_s1"))
        allowed = set(task.get("allowed_knobs") or [])
        require_strict = bool(task.get("require_strict_lossless", True))

        if kind == ARTIFACT_PATCH_S2:
            if workload == "agent_gateway":
                return [
                    (
                        "prog_aware_k16_inf16_fifo",
                        {
                            "DEFAULT_MODE": "program_aware",
                            "DEFAULT_MAX_ACTIVE_PROGRAMS": 16,
                            "DEFAULT_MAX_INFLIGHT_REQUESTS": 16,
                            "DEFAULT_PRIORITY_RULE": "admitted_fifo",
                        },
                    ),
                    (
                        "prog_aware_k20_inf16_deep",
                        {
                            "DEFAULT_MODE": "program_aware",
                            "DEFAULT_MAX_ACTIVE_PROGRAMS": 20,
                            "DEFAULT_MAX_INFLIGHT_REQUESTS": 16,
                            "DEFAULT_PRIORITY_RULE": "deepest_turn_first",
                        },
                    ),
                    (
                        "prog_aware_k12_inf12_short",
                        {
                            "DEFAULT_MODE": "program_aware",
                            "DEFAULT_MAX_ACTIVE_PROGRAMS": 12,
                            "DEFAULT_MAX_INFLIGHT_REQUESTS": 12,
                            "DEFAULT_PRIORITY_RULE": "shortest_prompt_first",
                        },
                    ),
                    (
                        "kv_budget_180k_k20_inf16",
                        {
                            "DEFAULT_MODE": "kv_budget_aware",
                            "DEFAULT_MAX_ACTIVE_PROGRAMS": 20,
                            "DEFAULT_MAX_INFLIGHT_REQUESTS": 16,
                            "DEFAULT_KV_BUDGET_BYTES": 180_000,
                            "DEFAULT_PRIORITY_RULE": "deepest_turn_first",
                        },
                    ),
                ]
            menu: List[Tuple[str, Dict[str, Any]]] = [
                (
                    "decouple_slots_deepest_turn",
                    {
                        "TARGET_SESSION_SLOTS": 24,
                        "VRAM_UTIL": 0.78,
                        "BLOCK_SIZE": 32,
                        "priority_rule": "deepest_turn_first",
                    },
                ),
                (
                    "decouple_slots_shortest_prompt",
                    {
                        "TARGET_SESSION_SLOTS": 24,
                        "VRAM_UTIL": 0.76,
                        "BLOCK_SIZE": 16,
                        "priority_rule": "shortest_prompt_first",
                    },
                ),
                (
                    "roofline_kv_trim_20slots",
                    {
                        "TARGET_SESSION_SLOTS": 20,
                        "VRAM_UTIL": 0.75,
                        "BLOCK_SIZE": 32,
                        "STRICT_MAX_BATCHED_TOKENS": 8192 if require_strict else 16384,
                    },
                ),
                (
                    "high_concurrency_32slots",
                    {
                        "TARGET_SESSION_SLOTS": 32,
                        "VRAM_UTIL": 0.82,
                        "BLOCK_SIZE": 16,
                        "priority_rule": "admitted_fifo",
                    },
                ),
            ]
            if bottleneck == "vram_headroom":
                menu.reverse()
            return menu

        # S1 Typed Action Menu filtered strictly to task.allowed_knobs
        if workload == "agent_tool":
            raw_arms = [
                ("raise_seqs_24_b16", {"max_num_seqs": 24, "block_size": 16}),
                ("raise_seqs_32_b16", {"max_num_seqs": 32, "block_size": 16}),
                ("raise_seqs_24_vram78", {"max_num_seqs": 24, "gpu_memory_utilization": 0.78}),
                ("raise_seqs_32_vram80", {"max_num_seqs": 32, "gpu_memory_utilization": 0.80}),
                ("trim_vram_76_b32", {"max_num_seqs": 20, "block_size": 32, "gpu_memory_utilization": 0.76}),
            ]
        elif workload == "short_chat":
            batch_cap = 8192 if require_strict else 16384
            raw_arms = [
                ("strict_vram78_s128", {"max_num_seqs": 128, "max_num_batched_tokens": batch_cap, "gpu_memory_utilization": 0.78}),
                ("strict_vram80_s96", {"max_num_seqs": 96, "max_num_batched_tokens": batch_cap, "gpu_memory_utilization": 0.80}),
                ("strict_b32_s128", {"max_num_seqs": 128, "block_size": 32, "max_num_batched_tokens": batch_cap}),
                ("strict_vram75_s128", {"max_num_seqs": 128, "max_num_batched_tokens": batch_cap, "gpu_memory_utilization": 0.75}),
            ]
        else:
            raw_arms = [
                ("vram78_b32", {"gpu_memory_utilization": 0.78, "block_size": 32}),
                ("vram76_s24", {"gpu_memory_utilization": 0.76, "max_num_seqs": 24}),
                ("vram82_s32", {"gpu_memory_utilization": 0.82, "max_num_seqs": 32}),
            ]

        filtered: List[Tuple[str, Dict[str, Any]]] = []
        for label, delta in raw_arms:
            legal = {k: v for k, v in delta.items() if (not allowed or k in allowed)}
            if legal:
                filtered.append((label, legal))
        return filtered or [("fallback_vram78", {"gpu_memory_utilization": 0.78})]

    def _select_ucb1_arm(
        self,
        menu: List[Tuple[str, Dict[str, Any]]],
        recent_runs: List[Dict[str, Any]],
        round_idx: int,
    ) -> Tuple[str, Dict[str, Any], str]:
        counts: Dict[str, int] = {lbl: 0 for lbl, _ in menu}
        sums: Dict[str, float] = {lbl: 0.0 for lbl, _ in menu}
        total_pulls = 0

        for rec in recent_runs or []:
            payload = rec.get("payload") if isinstance(rec.get("payload"), dict) else {}
            reward = float(rec.get("reward", 0.0) or 0.0)
            for lbl, delta in menu:
                if delta and all(payload.get(k) == v for k, v in delta.items()):
                    counts[lbl] += 1
                    sums[lbl] += reward
                    total_pulls += 1

        # Explore any untried arm first (deterministic round-robin tie break)
        untried = [(lbl, delta) for lbl, delta in menu if counts[lbl] == 0]
        if untried:
            lbl, delta = untried[round_idx % len(untried)]
            return lbl, delta, f"UCB1 cold-explore arm={lbl} (pulls=0, total={total_pulls})"

        best_score = float("-inf")
        best_pair = menu[0]
        for lbl, delta in menu:
            n = counts[lbl]
            mean_r = sums[lbl] / n
            bonus = self.exploration_c * math.sqrt(math.log(max(2, total_pulls + 1)) / n)
            ucb = mean_r + bonus
            if ucb > best_score:
                best_score = ucb
                best_pair = (lbl, delta)
        lbl, delta = best_pair
        return (
            lbl,
            delta,
            f"UCB1 exploit/explore arm={lbl} (mean={sums[lbl]/counts[lbl]:+.4f}, n={counts[lbl]}, ucb={best_score:+.4f})",
        )

    def steer(self, state: StatePacket) -> Tuple[InfraAdapterPacket, CostEntry]:
        round_id = f"r{state.round_idx:03d}"
        bottleneck, diag = self._classify_bottleneck(state)
        menu = self._candidate_action_menu(state, bottleneck)
        arm_label, delta, ucb_note = self._select_ucb1_arm(menu, state.recent_runs, state.round_idx)

        guardrails = list(state.hard_guardrails)
        if state.task.get("require_strict_lossless", True):
            guardrails.append("Keep max_num_batched_tokens <= 8192 and preserve declared invariant envelope E.")
        guardrails.append("Modify ONLY whitelisted EVOLVE-BLOCK regions or allowed_knobs.")

        pkt = InfraAdapterPacket(
            packet_id=f"pkt_{round_id}_ucb1_{arm_label}",
            adapter_name=self.name,
            adapter_model=self.model_name,
            generation=self.generation,
            bottleneck_diagnosis=f"[{bottleneck}] {diag}",
            roofline_note=ucb_note,
            anchor_id=state.anchor_id,
            residual_hypothesis=f"Roofline+UCB1 selects typed action `{arm_label}`: {delta}",
            proposed_delta=delta,
            hard_guardrails=list(dict.fromkeys(guardrails)),
            edit_scope=list(delta.keys()),
            expected_delta={"e2e_p99_pct": -20.0, "vram_peak_gb_pct": -5.0},
            recommended_executor="auto",
            confidence=0.80,
        )
        cost = CostEntry(
            round_id=round_id,
            candidate_id="",
            role="slm_steer",
            backend=self.name,
            model=self.model_name,
            wall_time_s=0.001,
            gpu_seconds=0.0,
            usd_estimate=0.0,
            ts=_utc_now(),
        )
        return pkt, cost
