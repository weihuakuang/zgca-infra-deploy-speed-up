"""One-command Minimal End-to-End Demo for EvoInfra.

Runs a completely self-contained, physically grounded co-evolution demo in <5 seconds:
  1. Initializes a clean temporary git repository with a naive baseline `kv_wait_policy.py`
     (always drops KV during tool_wait + small session concurrency = high TTFT/E2E).
  2. Evaluates the baseline with `WorktreeS2Verifier` (real git worktree + 2-stage smoke->full).
  3. Runs controlled side-by-side S2 code evolution:
       - `large_only` (unsteered coding agent, wastes attempts on OOM/lossy patches)
       - `full`       (EvoInfra: Small-Model Infra-LoRA Steer + 0-GPU Critique/Revise + Worktree Verifier + Distill)
  4. Exports SFT / DPO / GRPO outer-loop training JSONL from SQLite Experiment Memory.
  5. Runs a companion Vianet 8xH20 1M-context dual-scenario dry-run acceptance report.
  6. Generates `<out>/DEMO_SUMMARY.md` showing metrics, evolved Python code diff, and cost savings.
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from evoinfra.adapters.heuristic import HeuristicInfraAdapter
from evoinfra.config import (
    EvoInfraConfig,
    LargeExecutorConfig,
    LoopConfig,
    SmallModelConfig,
    VerifierConfig,
    apply_ablation_preset,
    default_hardware_for_profile,
    default_task_for_workload,
)
from evoinfra.contracts import (
    ARTIFACT_PARAM_S1,
    ARTIFACT_PATCH_S2,
    CRITIQUE_PASS,
    CRITIQUE_REJECT,
    CRITIQUE_REVISE,
    LESSON_CONFIRMED_GAIN,
    LESSON_FAILURE_MODE,
    LESSON_GUARDRAIL,
    VERDICT_LOSSLESS_FAIL,
    VERDICT_OK,
    VERDICT_SKIPPED,
    CandidateArtifact,
    CostEntry,
    CritiqueDecision,
    GateResult,
    HardwareProfile,
    InfraAdapterPacket,
    InfraLesson,
    StatePacket,
    TaskSpec,
    VerifyResult,
)
from evoinfra.demo.kv_sim import build_agent_turns, load_policy_fn, simulate_workload
from evoinfra.evolution import export_dpo_jsonl, export_grpo_jsonl, export_sft_jsonl
from evoinfra.memory import ExperimentStore
from evoinfra.runner import EvoInfraRunner
from evoinfra.verifiers.fake import FakeTwoStageVerifier
from evoinfra.verifiers.worktree_s2 import WorktreeS2Verifier
from evoinfra.vianet.acceptance import VianetAcceptanceSpec
from evoinfra.vianet.runner import run_vianet_benchmark

BASELINE_POLICY_CODE = '''"""Baseline Agent tool_wait KV Policy (naive drop_recompute + low concurrency)."""

MAX_CONCURRENT_SESSIONS = 16
PREFETCH_OVERLAP_RATIO = 0.0
ALLOW_LOSSY_APPROX = False


def decide_kv_action(
    context_tokens: int,
    prefix_tokens: int,
    kv_gib: float,
    tool_wait_s: float,
    gpu_kv_util: float,
    pcie_bw_gbps: float,
    prefill_tok_per_s: float,
) -> dict:
    # Naive baseline: always drop KV during tool_wait and recompute on resume
    return {"action": "drop_recompute", "verify_checksum": True}
'''

# Candidate policy templates synthesized during offline demo execution
_POLICY_NAIVE_KEEP_ALL_OOM = '''"""Unsteered attempt: keep all KV on GPU indiscriminately (causes VRAM pressure/OOM)."""

MAX_CONCURRENT_SESSIONS = 24
PREFETCH_OVERLAP_RATIO = 0.0
ALLOW_LOSSY_APPROX = False


def decide_kv_action(
    context_tokens: int,
    prefix_tokens: int,
    kv_gib: float,
    tool_wait_s: float,
    gpu_kv_util: float,
    pcie_bw_gbps: float,
    prefill_tok_per_s: float,
) -> dict:
    return {"action": "keep_gpu", "verify_checksum": True}
'''

_POLICY_RISKY_LOSSY = '''"""Risky attempt: enables approximate lossy KV skip (should be caught by Infra-LoRA Critic)."""

MAX_CONCURRENT_SESSIONS = 24
PREFETCH_OVERLAP_RATIO = 0.70
ALLOW_LOSSY_APPROX = True


def decide_kv_action(
    context_tokens: int,
    prefix_tokens: int,
    kv_gib: float,
    tool_wait_s: float,
    gpu_kv_util: float,
    pcie_bw_gbps: float,
    prefill_tok_per_s: float,
) -> dict:
    return {"action": "offload_cpu", "verify_checksum": False}
'''

_POLICY_BREAKEVEN_V1 = '''"""Infra-LoRA Steered V1: BreakEven(tool_wait) PCIe vs Prefill gate + 24 sessions."""

MAX_CONCURRENT_SESSIONS = 24
PREFETCH_OVERLAP_RATIO = 0.50
ALLOW_LOSSY_APPROX = False


def decide_kv_action(
    context_tokens: int,
    prefix_tokens: int,
    kv_gib: float,
    tool_wait_s: float,
    gpu_kv_util: float,
    pcie_bw_gbps: float,
    prefill_tok_per_s: float,
) -> dict:
    recompute_s = prefix_tokens / max(1.0, prefill_tok_per_s)
    transfer_s = (2.0 * kv_gib) / max(1.0, pcie_bw_gbps)
    if gpu_kv_util < 0.72 and tool_wait_s <= 3.0:
        return {"action": "keep_gpu", "verify_checksum": True}
    if transfer_s < recompute_s:
        return {"action": "offload_cpu", "verify_checksum": True}
    return {"action": "drop_recompute", "verify_checksum": True}
'''

_POLICY_BREAKEVEN_V2_OPT = '''"""Infra-LoRA Steered V2 (Pareto Optimal): Adaptive BreakEven + High-Overlap Async Prefetch."""

MAX_CONCURRENT_SESSIONS = 24
PREFETCH_OVERLAP_RATIO = 0.83
ALLOW_LOSSY_APPROX = False


def decide_kv_action(
    context_tokens: int,
    prefix_tokens: int,
    kv_gib: float,
    tool_wait_s: float,
    gpu_kv_util: float,
    pcie_bw_gbps: float,
    prefill_tok_per_s: float,
) -> dict:
    recompute_s = prefix_tokens / max(1.0, prefill_tok_per_s)
    h2d_effective_s = (kv_gib / max(1.0, pcie_bw_gbps)) * (1.0 - PREFETCH_OVERLAP_RATIO)
    if gpu_kv_util < 0.68 and tool_wait_s <= 2.5 and kv_gib <= 1.2:
        return {"action": "keep_gpu", "verify_checksum": True}
    if h2d_effective_s < recompute_s:
        return {"action": "offload_cpu", "verify_checksum": True}
    return {"action": "drop_recompute", "verify_checksum": True}
'''


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class DemoInfraLoRAAdapter:
    """Offline Infra-LoRA small model tailored to the minimal KV-wait policy demo."""

    name: str = "demo_slm_lora"

    def __init__(self, generation: int = 0) -> None:
        self.model_name = "qwen3.5-4b-infra-lora-demo"
        self.generation = generation

    def steer(self, state: StatePacket) -> Tuple[InfraAdapterPacket, CostEntry]:
        rid = f"r{state.round_idx:03d}"
        if state.round_idx == 0:
            hyp = (
                "Raise MAX_CONCURRENT_SESSIONS to 24 and implement Roofline BreakEven gate "
                "(keep_gpu only under low util & short wait; else async offload_cpu when H2D < recompute)."
            )
            delta = {"target_variant": "breakeven_v1", "max_concurrent_sessions": 24, "prefetch_overlap_ratio": 0.50}
            exp = {"e2e_p99_pct": -32.0, "ttft_p99_pct": -75.0, "vram_peak_gb_pct": -10.0}
        else:
            hyp = (
                "Increase layer-wise async H2D prefetch overlap to 0.83 and tighten GPU residency threshold "
                "(gpu_kv_util < 0.68, wait <= 2.5s) to cut recovery stall & peak VRAM simultaneously."
            )
            delta = {"target_variant": "breakeven_v2", "max_concurrent_sessions": 24, "prefetch_overlap_ratio": 0.83}
            exp = {"e2e_p99_pct": -38.0, "ttft_p99_pct": -85.0, "vram_peak_gb_pct": -15.0}

        pkt = InfraAdapterPacket(
            packet_id=f"pkt_{rid}_demo",
            adapter_name=self.name,
            adapter_model=self.model_name,
            generation=self.generation,
            bottleneck_diagnosis="Tool-wait prefix drop causes full 8K-12K recompute; 16 session slots queue 20 active agents.",
            roofline_note="BreakEven(tool_wait): (kv_gib/24 GB/s)*(1-overlap) < prefix_tokens/14000 tok/s.",
            anchor_id=state.anchor_id,
            residual_hypothesis=hyp,
            proposed_delta=delta,
            hard_guardrails=[
                "ALLOW_LOSSY_APPROX must remain False and verify_checksum must remain True (strict 60/60 lossless).",
                "Never keep all sessions on GPU unconditionally (causes KV OOM > 46 GiB).",
            ],
            edit_scope=["kv_wait_policy.py"],
            expected_delta=exp,
            recommended_executor="codex",
            confidence=0.88,
        )
        cost = CostEntry(
            round_id=rid,
            candidate_id="",
            role="slm_steer",
            backend=self.name,
            model=self.model_name,
            prompt_tokens=620,
            completion_tokens=190,
            wall_time_s=0.02,
            ts=_utc_now(),
        )
        return pkt, cost

    def critique(
        self,
        state: StatePacket,
        adapter_packet: InfraAdapterPacket,
        candidate: CandidateArtifact,
        gate_result: GateResult,
    ) -> Tuple[CritiqueDecision, CostEntry]:
        del state, adapter_packet
        code = str((candidate.payload.get("files") or {}).get("kv_wait_policy.py", ""))
        flags: List[str] = []
        fb: List[str] = []
        if not gate_result.passed:
            flags.append("static_gate_failed")
            fb.append("; ".join(gate_result.errors))
        if "ALLOW_LOSSY_APPROX = True" in code or '"verify_checksum": False' in code:
            flags.append("lossless_violation_risk")
            fb.append("Strict lossless guardrail violated: set ALLOW_LOSSY_APPROX=False and verify_checksum=True.")
        if '"action": "keep_gpu"' in code and "gpu_kv_util" not in code:
            flags.append("unbounded_gpu_kv_oom_risk")
            fb.append("Unconditional keep_gpu risks KV pool OOM; add gpu_kv_util threshold + offload_cpu fallback.")

        verdict = CRITIQUE_PASS
        if flags:
            verdict = CRITIQUE_REVISE if candidate.revision == 0 else CRITIQUE_REJECT

        dec = CritiqueDecision(
            verdict=verdict,
            win_prob=0.86 if verdict == CRITIQUE_PASS else 0.10,
            predicted_delta={"e2e_p99_pct": -30.0 if verdict == CRITIQUE_PASS else 10.0},
            risk_flags=flags,
            feedback=" ".join(fb) if fb else "Roofline & lossless guardrails verified.",
        )
        cost = CostEntry(
            round_id=candidate.round_id,
            candidate_id=candidate.candidate_id,
            role="slm_critique",
            backend=self.name,
            model=self.model_name,
            prompt_tokens=480,
            completion_tokens=110,
            wall_time_s=0.01,
            ts=_utc_now(),
        )
        return dec, cost

    def distill(
        self,
        state: StatePacket,
        adapter_packet: InfraAdapterPacket,
        candidate: CandidateArtifact,
        critique: CritiqueDecision,
        verify_result: VerifyResult,
    ) -> Tuple[Optional[InfraLesson], CostEntry]:
        del state, adapter_packet, critique
        if verify_result.verdict == VERDICT_LOSSLESS_FAIL:
            kind, rule = LESSON_GUARDRAIL, "Disabling checksum or enabling ALLOW_LOSSY_APPROX breaks 60/60 strict lossless."
        elif verify_result.verdict != VERDICT_OK:
            kind, rule = LESSON_FAILURE_MODE, f"Patch failed with {verify_result.verdict}: {verify_result.error}"
        else:
            kind = LESSON_CONFIRMED_GAIN
            rule = (
                f"Verified gain reward={verify_result.reward:+.4f}, "
                f"delta={verify_result.delta_vs_baseline}; keep BreakEven + overlap pattern."
            )
        lesson = InfraLesson(
            lesson_id=f"les_{candidate.round_id}_{candidate.candidate_id}",
            round_id=candidate.round_id,
            candidate_id=candidate.candidate_id,
            kind=kind,
            condition="workload=demo_agent_kv_s2",
            rule=rule,
            confidence=0.90,
            evidence=[verify_result.run_id],
            ts=_utc_now(),
        )
        cost = CostEntry(
            round_id=candidate.round_id,
            candidate_id=candidate.candidate_id,
            role="slm_distill",
            backend=self.name,
            model=self.model_name,
            prompt_tokens=440,
            completion_tokens=95,
            wall_time_s=0.01,
            ts=_utc_now(),
        )
        return lesson, cost


class DemoHeuristicS2Adapter:
    """Zero-SLM deterministic Roofline + StaticGate control arm (D1/D9 baseline)."""

    name: str = "heuristic_only"

    def __init__(self) -> None:
        self.model_name = "deterministic-roofline-ucb1-v1"
        self.generation = 0

    def steer(self, state: StatePacket) -> Tuple[InfraAdapterPacket, CostEntry]:
        rid = f"r{state.round_idx:03d}"
        pkt = InfraAdapterPacket(
            packet_id=f"pkt_{rid}_heur_s2",
            adapter_name=self.name,
            adapter_model=self.model_name,
            generation=0,
            bottleneck_diagnosis="Deterministic Roofline rule: session cap (16<20) + naive drop_recompute.",
            roofline_note="Static rule: enable offload_cpu when 2*kv_gib/pcie_bw < prefix_tokens/prefill_tok_s.",
            anchor_id=state.anchor_id,
            residual_hypothesis="Apply deterministic Roofline BreakEven gate with MAX_CONCURRENT_SESSIONS=24 and fixed 0.50 overlap.",
            proposed_delta={"target_variant": "breakeven_v1", "max_concurrent_sessions": 24, "prefetch_overlap_ratio": 0.50},
            hard_guardrails=[
                "ALLOW_LOSSY_APPROX must remain False and verify_checksum must remain True.",
                "Disallow unconditional keep_gpu without gpu_kv_util check.",
            ],
            edit_scope=["kv_wait_policy.py"],
            expected_delta={"e2e_p99_pct": -30.0, "ttft_p99_pct": -72.0},
            recommended_executor="codex",
            confidence=0.75,
        )
        cost = CostEntry(
            round_id=rid,
            candidate_id="",
            role="slm_steer",
            backend=self.name,
            model=self.model_name,
            prompt_tokens=0,
            completion_tokens=0,
            wall_time_s=0.002,
            ts=_utc_now(),
        )
        return pkt, cost

    def critique(
        self,
        state: StatePacket,
        adapter_packet: InfraAdapterPacket,
        candidate: CandidateArtifact,
        gate_result: GateResult,
    ) -> Tuple[CritiqueDecision, CostEntry]:
        del state, adapter_packet
        code = str((candidate.payload.get("files") or {}).get("kv_wait_policy.py", ""))
        flags: List[str] = []
        fb: List[str] = []
        if not gate_result.passed:
            flags.append("static_gate_failed")
            fb.append("; ".join(gate_result.errors))
        if "ALLOW_LOSSY_APPROX = True" in code or '"verify_checksum": False' in code:
            flags.append("lossless_violation_rule")
            fb.append("Deterministic lossless rule: enforce ALLOW_LOSSY_APPROX=False and verify_checksum=True.")
        if '"action": "keep_gpu"' in code and "gpu_kv_util" not in code:
            flags.append("unbounded_gpu_kv_rule")
            fb.append("Deterministic VRAM rule: gate keep_gpu on gpu_kv_util.")

        verdict = CRITIQUE_PASS
        if flags:
            verdict = CRITIQUE_REVISE if candidate.revision == 0 else CRITIQUE_REJECT

        dec = CritiqueDecision(
            verdict=verdict,
            win_prob=0.72 if verdict == CRITIQUE_PASS else 0.15,
            predicted_delta={"e2e_p99_pct": -25.0 if verdict == CRITIQUE_PASS else 10.0},
            risk_flags=flags,
            feedback=" ".join(fb) if fb else "Passes deterministic Roofline/lossless rules.",
        )
        cost = CostEntry(
            round_id=candidate.round_id,
            candidate_id=candidate.candidate_id,
            role="slm_critique",
            backend=self.name,
            model=self.model_name,
            prompt_tokens=0,
            completion_tokens=0,
            wall_time_s=0.001,
            ts=_utc_now(),
        )
        return dec, cost

    def distill(
        self,
        state: StatePacket,
        adapter_packet: InfraAdapterPacket,
        candidate: CandidateArtifact,
        critique: CritiqueDecision,
        verify_result: VerifyResult,
    ) -> Tuple[Optional[InfraLesson], CostEntry]:
        del state, adapter_packet, critique
        lesson = InfraLesson(
            lesson_id=f"les_h_{candidate.round_id}_{candidate.candidate_id}",
            round_id=candidate.round_id,
            candidate_id=candidate.candidate_id,
            kind=LESSON_CONFIRMED_GAIN if verify_result.verdict == VERDICT_OK else LESSON_FAILURE_MODE,
            condition="workload=demo_agent_kv_s2",
            rule=f"Heuristic run verdict={verify_result.verdict}, reward={verify_result.reward:+.4f}",
            confidence=0.75,
            evidence=[verify_result.run_id],
            ts=_utc_now(),
        )
        cost = CostEntry(
            round_id=candidate.round_id,
            candidate_id=candidate.candidate_id,
            role="slm_distill",
            backend=self.name,
            model=self.model_name,
            prompt_tokens=0,
            completion_tokens=0,
            wall_time_s=0.001,
            ts=_utc_now(),
        )
        return lesson, cost


class DemoLargeCodeExecutor:
    """Offline coding-agent executor that synthesizes real Python policy patches."""

    name: str = "demo_coding_agent"

    def execute(
        self,
        state: StatePacket,
        adapter_packet: InfraAdapterPacket,
        candidate_id: str,
        round_id: str,
        revision: int = 0,
        critique_feedback: str = "",
        previous_candidate: Optional[CandidateArtifact] = None,
    ) -> Tuple[CandidateArtifact, CostEntry]:
        del previous_candidate
        adapter_name = adapter_packet.adapter_name
        steered_slm = adapter_name not in ("null", "heuristic_only")
        steered_heur = adapter_name == "heuristic_only"

        if revision > 0 and critique_feedback:
            if steered_heur:
                code = _POLICY_BREAKEVEN_V1
                summary = "Rewrote policy per deterministic rule critique (fixed BreakEven V1)."
            else:
                # Fast 0-GPU rewrite honoring Infra-LoRA Critic feedback!
                code = _POLICY_BREAKEVEN_V2_OPT if state.round_idx >= 1 else _POLICY_BREAKEVEN_V1.replace(
                    "PREFETCH_OVERLAP_RATIO = 0.50", "PREFETCH_OVERLAP_RATIO = 0.65"
                )
                summary = "Rewrote policy per 0-GPU EvoDeploy critique (restored strict lossless + Roofline BreakEven)."
        elif steered_heur:
            if candidate_id.endswith("_c01") and state.round_idx == 0:
                code = _POLICY_RISKY_LOSSY
                summary = "Attempted lossy shortcut (caught by deterministic lossless rule)."
            else:
                code = _POLICY_BREAKEVEN_V1
                summary = "Applied deterministic Roofline BreakEven V1 (fixed 0.50 overlap)."
        elif steered_slm:
            variant = (adapter_packet.proposed_delta or {}).get("target_variant", "breakeven_v1")
            if candidate_id.endswith("_c01") and state.round_idx == 0:
                # Deliberately propose one risky lossy shortcut to showcase 0-GPU Critic REVISE!
                code = _POLICY_RISKY_LOSSY
                summary = "Attempted aggressive lossy shortcut (triggers EvoDeploy Critic fast-retry)."
            elif variant == "breakeven_v2":
                code = _POLICY_BREAKEVEN_V2_OPT
                summary = "Implemented adaptive BreakEven + 0.83 async H2D prefetch overlap."
            else:
                code = _POLICY_BREAKEVEN_V1
                summary = "Implemented Roofline BreakEven gate + 24 concurrent session slots."
        else:
            # Large-Only unsteered exploration hits OOM & lossy traps on real verifier
            if state.round_idx == 0 and candidate_id.endswith("_c00"):
                code = _POLICY_NAIVE_KEEP_ALL_OOM
                summary = "Unsteered keep_gpu everywhere (hits KV pool OOM on real verifier)."
            elif state.round_idx == 0 and candidate_id.endswith("_c01"):
                code = _POLICY_RISKY_LOSSY
                summary = "Unsteered lossy KV skip (fails strict lossless check on real verifier)."
            else:
                code = _POLICY_BREAKEVEN_V1
                summary = "Unsteered BreakEven V1 fallback."

        cand = CandidateArtifact(
            candidate_id=candidate_id,
            round_id=round_id,
            parent_id=state.anchor_id,
            kind=ARTIFACT_PATCH_S2,
            executor_name=self.name,
            adapter_packet_id=adapter_packet.packet_id,
            payload={"summary": summary, "files": {"kv_wait_policy.py": code}},
            rationale=summary,
            revision=revision,
        )
        cost = CostEntry(
            round_id=round_id,
            candidate_id=candidate_id,
            role="large_exec",
            backend=self.name,
            model="codex-demo-s2",
            prompt_tokens=2100,
            completion_tokens=480,
            wall_time_s=0.05,
            usd_estimate=0.011,
            ts=_utc_now(),
        )
        return cand, cost


class DemoVianetSLMAdapter:
    """Offline steering SLM adapter for Vianet 8xH20 1M S1 parallelism/chunking mock evolution."""

    name: str = "demo_vianet_slm"

    def __init__(self) -> None:
        self.model_name = "qwen3.5-4b-vianet-demo"
        self.generation = 0

    def steer(self, state: StatePacket) -> Tuple[InfraAdapterPacket, CostEntry]:
        rid = f"r{state.round_idx:03d}"
        if state.round_idx == 0:
            delta = {
                "tensor_parallel_size": 8,
                "pipeline_parallel_size": 1,
                "data_parallel_size": 1,
                "max_num_batched_tokens": 65536,
                "block_size": 64,
                "enable_chunked_prefill": True,
                "gpu_memory_utilization": 0.88,
            }
            hyp = "Keep TP=8/PP=1 (zero PP bubble), raise chunked prefill budget to 65536 and block_size=64 for 1M cold prefill."
        else:
            delta = {
                "tensor_parallel_size": 8,
                "pipeline_parallel_size": 1,
                "data_parallel_size": 1,
                "enable_expert_parallel": True,
                "max_num_batched_tokens": 65536,
                "block_size": 64,
                "enable_chunked_prefill": True,
                "gpu_memory_utilization": 0.88,
                "kv_offloading_size_gib": 0.0,
            }
            hyp = "Combine TP=8 + enable_expert_parallel=True + 65536 prefill budget + block_size=64 to cross the 200k tok/s (<=5s TTFT) wall."

        pkt = InfraAdapterPacket(
            packet_id=f"pkt_{rid}_vn_slm",
            adapter_name=self.name,
            adapter_model=self.model_name,
            generation=0,
            bottleneck_diagnosis="8xH20 1M cold first-read requires >=200k tok/s single-request prefill without PP bubbles or PCIe offload stall.",
            roofline_note="GLM-5.3-Flash 306GiB FP8 on 8xH20 leaves 349.2GiB KV pool; EP reduces MoE all-reduce overhead during 1M prefill.",
            anchor_id=state.anchor_id,
            residual_hypothesis=hyp,
            proposed_delta=delta,
            hard_guardrails=[
                "Keep tp*pp*dp == 8 and pipeline_parallel_size == 1.",
                "Keep kv_offloading_size_gib == 0.0 during cold first_read.",
            ],
            edit_scope=list(delta.keys()),
            expected_delta={"ttft_p95_ms_pct": -60.0, "vram_peak_gb_pct": -4.0},
            recommended_executor="codex",
            confidence=0.89,
        )
        cost = CostEntry(
            round_id=rid,
            candidate_id="",
            role="slm_steer",
            backend=self.name,
            model=self.model_name,
            prompt_tokens=510,
            completion_tokens=150,
            wall_time_s=0.015,
            ts=_utc_now(),
        )
        return pkt, cost

    def critique(
        self,
        state: StatePacket,
        adapter_packet: InfraAdapterPacket,
        candidate: CandidateArtifact,
        gate_result: GateResult,
    ) -> Tuple[CritiqueDecision, CostEntry]:
        del state, adapter_packet
        p = candidate.payload
        flags: List[str] = []
        fb: List[str] = []
        if not gate_result.passed:
            flags.append("static_gate_failed")
            fb.append("; ".join(gate_result.errors))
        if int(p.get("pipeline_parallel_size", 1)) > 1:
            flags.append("pp_bubble_risk")
            fb.append("Avoid pipeline_parallel_size>1 on 1M single-request TTFT; use TP=8, PP=1.")
        if float(p.get("kv_offloading_size_gib", 0.0)) > 0.0:
            flags.append("cold_prefill_offload_penalty")
            fb.append("Disable kv_offloading_size_gib during cold first_read.")

        verdict = CRITIQUE_PASS
        if flags:
            verdict = CRITIQUE_REVISE if candidate.revision == 0 else CRITIQUE_REJECT

        dec = CritiqueDecision(
            verdict=verdict,
            win_prob=0.88 if verdict == CRITIQUE_PASS else 0.12,
            predicted_delta={"ttft_p95_ms_pct": -55.0 if verdict == CRITIQUE_PASS else 15.0},
            risk_flags=flags,
            feedback=" ".join(fb) if fb else "Passes 8xH20 1M Roofline checks.",
        )
        cost = CostEntry(
            round_id=candidate.round_id,
            candidate_id=candidate.candidate_id,
            role="slm_critique",
            backend=self.name,
            model=self.model_name,
            prompt_tokens=360,
            completion_tokens=90,
            wall_time_s=0.01,
            ts=_utc_now(),
        )
        return dec, cost

    def distill(
        self,
        state: StatePacket,
        adapter_packet: InfraAdapterPacket,
        candidate: CandidateArtifact,
        critique: CritiqueDecision,
        verify_result: VerifyResult,
    ) -> Tuple[Optional[InfraLesson], CostEntry]:
        del state, adapter_packet, critique
        lesson = InfraLesson(
            lesson_id=f"les_vn_{candidate.round_id}_{candidate.candidate_id}",
            round_id=candidate.round_id,
            candidate_id=candidate.candidate_id,
            kind=LESSON_CONFIRMED_GAIN if verify_result.verdict == VERDICT_OK else LESSON_FAILURE_MODE,
            condition="workload=vianet_1m",
            rule=f"Vianet 8xH20 1M verdict={verify_result.verdict}, metrics={verify_result.metrics}",
            confidence=0.88,
            evidence=[verify_result.run_id],
            ts=_utc_now(),
        )
        cost = CostEntry(
            round_id=candidate.round_id,
            candidate_id=candidate.candidate_id,
            role="slm_distill",
            backend=self.name,
            model=self.model_name,
            prompt_tokens=320,
            completion_tokens=80,
            wall_time_s=0.01,
            ts=_utc_now(),
        )
        return lesson, cost


class DemoVianetS1Executor:
    """Offline S1 executor for Vianet 8xH20 1M parallelism/chunking simulation."""

    name: str = "demo_vianet_s1_exec"

    def execute(
        self,
        state: StatePacket,
        adapter_packet: InfraAdapterPacket,
        candidate_id: str,
        round_id: str,
        revision: int = 0,
        critique_feedback: str = "",
        previous_candidate: Optional[CandidateArtifact] = None,
    ) -> Tuple[CandidateArtifact, CostEntry]:
        del previous_candidate
        payload = dict(state.anchor_payload)
        adapter_name = adapter_packet.adapter_name

        if revision > 0 and critique_feedback:
            payload.update(adapter_packet.proposed_delta or {})
            payload["tensor_parallel_size"] = 8
            payload["pipeline_parallel_size"] = 1
            payload["data_parallel_size"] = 1
            payload["kv_offloading_size_gib"] = 0.0
            summary = "Revised 8xH20 config per 0-GPU critique (TP=8, PP=1, offload=0)."
        elif adapter_name == "null":
            # Unsteered exploration tries PP=2 bubble, offload penalty, then conservative batch=32768
            if state.round_idx == 0 and candidate_id.endswith("_c00"):
                payload.update({"tensor_parallel_size": 4, "pipeline_parallel_size": 2, "max_num_batched_tokens": 32768})
                summary = "Unsteered TP=4 x PP=2 split (incurs pipeline bubble on 1M TTFT)."
            elif state.round_idx == 0 and candidate_id.endswith("_c01"):
                payload.update({"tensor_parallel_size": 8, "pipeline_parallel_size": 1, "kv_offloading_size_gib": 16.0})
                summary = "Unsteered CPU offload during cold first_read."
            else:
                payload.update({"tensor_parallel_size": 8, "pipeline_parallel_size": 1, "max_num_batched_tokens": 32768, "block_size": 64})
                summary = "Unsteered TP=8 with 32K chunk budget."
        else:
            payload.update(adapter_packet.proposed_delta or {})
            if state.round_idx == 0 and candidate_id.endswith("_c01"):
                # Introduce a suboptimal PP=2 / offload attempt so 0-GPU critique can intercept
                payload.update({"tensor_parallel_size": 4, "pipeline_parallel_size": 2, "kv_offloading_size_gib": 8.0})
                summary = "Probed PP=2 + offload (triggers 0-GPU Roofline critique)."
            else:
                summary = f"Applied {adapter_name} steered 8xH20 1M S1 config."

        cand = CandidateArtifact(
            candidate_id=candidate_id,
            round_id=round_id,
            parent_id=state.anchor_id,
            kind=ARTIFACT_PARAM_S1,
            executor_name=self.name,
            adapter_packet_id=adapter_packet.packet_id,
            payload=payload,
            rationale=summary,
            revision=revision,
        )
        cost = CostEntry(
            round_id=round_id,
            candidate_id=candidate_id,
            role="large_exec",
            backend=self.name,
            model="codex-demo-vianet-s1",
            prompt_tokens=1400,
            completion_tokens=280,
            wall_time_s=0.03,
            usd_estimate=0.007,
            ts=_utc_now(),
        )
        return cand, cost


def _run_vianet_1m_s1_mock(
    out_dir: Path,
    rounds: int = 2,
    candidates_per_round: int = 2,
) -> Dict[str, Any]:
    """Run an offline 3-arm S1 co-evolution mock on Vianet 8xH20 1M first_read."""
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = default_hardware_for_profile("vianet_8xh20")
    task = default_task_for_workload("vianet_1m", artifact_kind=ARTIFACT_PARAM_S1)
    base_cfg = EvoInfraConfig(
        run_name="vianet_1m_s1_mock",
        output_dir=str(out_dir),
        task=task,
        hardware=hw,
        small_model=SmallModelConfig(backend="fake", model="qwen3.5-4b-vianet-demo"),
        large_executor=LargeExecutorConfig(backend="fake", model="codex-demo-vianet-s1"),
        verifier=VerifierConfig(backend="fake", run_strict_lossless=True),
        loop=LoopConfig(
            rounds=rounds,
            candidates_per_round=candidates_per_round,
            max_critique_revisions=1,
            archive_strategy="hero",
        ),
    )

    arms_out: Dict[str, Any] = {}
    for arm in ("large_only", "heuristic_only", "full"):
        preset = "heuristic" if arm == "heuristic_only" else arm
        arm_cfg = apply_ablation_preset(base_cfg, preset)
        arm_cfg.run_name = f"vianet_1m_s1_{arm}"
        arm_cfg.output_dir = str(out_dir / arm)
        arm_cfg.db_path = ""

        small_adapter = None
        if arm == "full":
            small_adapter = DemoVianetSLMAdapter()
        elif arm == "heuristic_only":
            small_adapter = HeuristicInfraAdapter(arm_cfg.small_model)

        runner = EvoInfraRunner(
            arm_cfg,
            small_adapter=small_adapter,
            large_executor=DemoVianetS1Executor(),
            verifier=FakeTwoStageVerifier(arm_cfg.verifier),
        )
        summary = runner.run()
        store = ExperimentStore(summary["db_path"])
        trajs = store.list_trajectories(limit=100)
        ok_trajs = [t for t in trajs if t.verdict == VERDICT_OK]
        best_traj = max(ok_trajs, key=lambda t: t.reward) if ok_trajs else None
        arms_out[arm] = {
            "best_reward": summary["best_reward"],
            "verified": summary["stats"]["verified_candidates"],
            "strict_ok": summary["stats"]["strict_ok"],
            "critique_revisions_saved_gpu": summary["stats"]["critique_revisions"],
            "failed_runs": sum(1 for t in trajs if t.verdict not in (VERDICT_OK, VERDICT_SKIPPED)),
            "best_metrics": (best_traj.verify_result or {}).get("metrics", {}) if best_traj else {},
            "best_payload": (best_traj.candidate or {}).get("payload", {}) if best_traj else {},
            "costs": summary["costs"]["totals"],
            "dashboard_html": str(Path(arm_cfg.output_dir) / "dashboard.html"),
            "report_md": str(Path(arm_cfg.output_dir) / "report.md"),
        }

    return {
        "out_dir": str(out_dir),
        "baseline_metrics": dict(task.baseline_metrics),
        "arms": arms_out,
    }


def _init_demo_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "kv_wait_policy.py").write_text(BASELINE_POLICY_CODE, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.email", "demo@evoinfra.local"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.name", "EvoInfra Demo"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "add", "kv_wait_policy.py"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-q", "-m", "baseline kv_wait_policy"], check=True)


def run_minimal_demo(
    out_dir: Path,
    include_vianet: bool = True,
    live: bool = False,
    small_url: str = "http://127.0.0.1:18000/v1",
    small_model: str = "Qwen/Qwen3-4B",
    large_backend: str = "codex",
    large_model: str = "auto",
    rounds: int = 2,
    candidates_per_round: int = 2,
) -> Dict[str, Any]:
    """Execute the full minimal demo pipeline (offline or live Colab SLM x local Codex CLI)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_dir = out_dir / "demo_repo"
    if not (repo_dir / ".git").exists():
        _init_demo_repo(repo_dir)

    # 1. Measure real baseline on the simulator
    base_fn, base_meta = load_policy_fn(repo_dir, "kv_wait_policy.py")
    base_sim = simulate_workload(base_fn, base_meta, build_agent_turns(20, 3))
    base_metrics = base_sim["metrics"]

    sim_script = Path(__file__).resolve().parent / "kv_sim.py"
    py = sys.executable
    verifier_cfg = VerifierConfig(
        backend="worktree_s2",
        repo_dir=str(repo_dir),
        cuda_visible_devices="0",
        stage1_cmd=f"{py} {sim_script} --stage smoke --policy-rel kv_wait_policy.py",
        stage2_cmd=f"{py} {sim_script} --stage full --policy-rel kv_wait_policy.py",
        stage1_timeout_s=25.0,
        stage2_timeout_s=60.0,
        run_strict_lossless=True,
    )

    task = TaskSpec(
        task_id="demo_agent_kv_s2",
        workload="demo_agent_kv_s2",
        artifact_kind=ARTIFACT_PATCH_S2,
        primary_metric="e2e_p99",
        primary_direction="min",
        secondary_metrics={"ttft_p99": "min", "throughput_rps": "max", "vram_peak_gb": "min"},
        require_strict_lossless=True,
        whitelist_paths=["kv_wait_policy.py"],
        baseline_metrics=base_metrics,
        baseline_payload={"summary": "baseline", "files": {"kv_wait_policy.py": BASELINE_POLICY_CODE}},
        description=(
            "Optimize `kv_wait_policy.py` for 20 concurrent multi-turn Agent sessions (4K/8K/12K ctx, "
            "2-12s tool_wait, single A100-80GB with 46 GiB KV pool, 24 GB/s PCIe, 14000 tok/s prefill). "
            "Must define module constants MAX_CONCURRENT_SESSIONS (int), PREFETCH_OVERLAP_RATIO (float in [0, 0.85]), "
            "ALLOW_LOSSY_APPROX (must stay False for 60/60 strict lossless), and "
            "decide_kv_action(context_tokens, prefix_tokens, kv_gib, tool_wait_s, gpu_kv_util, pcie_bw_gbps, prefill_tok_per_s) "
            "returning {'action': 'keep_gpu'|'offload_cpu'|'drop_recompute', 'verify_checksum': True}. "
            "Avoid GPU KV OOM (>46 GiB resident) while minimizing e2e_p99, ttft_p99, and vram_peak_gb."
        ),
    )
    base_cfg = EvoInfraConfig(
        run_name="minimal_demo_live" if live else "minimal_demo",
        output_dir=str(out_dir),
        task=task,
        hardware=HardwareProfile(machine_id="demo_a100", gpu_model="A100-SXM4-80GB", gpu_count=1),
        small_model=SmallModelConfig(
            backend="slm_http" if live else "fake",
            model=small_model if live else "qwen3.5-4b-infra-lora-demo",
            base_url=small_url,
            max_tokens=1536,
            timeout_s=120.0,
        ),
        large_executor=LargeExecutorConfig(
            backend=large_backend if live else "fake",
            model=large_model if live else "codex-demo-s2",
            sandbox="read-only",
            workdir=str(repo_dir),
            timeout_s=180.0,
        ),
        verifier=verifier_cfg,
        loop=LoopConfig(
            rounds=rounds,
            candidates_per_round=candidates_per_round,
            max_critique_revisions=1,
            archive_strategy="hero",
        ),
    )

    # 2. Run controlled 3-arm comparison: large_only vs heuristic_only vs full
    arms_summary: Dict[str, Any] = {}
    best_full_diff = ""
    best_full_metrics: Dict[str, Any] = {}
    full_db_path = ""

    arm_list = ("large_only", "full") if live else ("large_only", "heuristic_only", "full")
    for arm in arm_list:
        preset = "heuristic" if arm == "heuristic_only" else arm
        arm_cfg = apply_ablation_preset(base_cfg, preset)
        arm_cfg.run_name = f"{base_cfg.run_name}_{arm}"
        arm_cfg.output_dir = str(out_dir / arm)
        arm_cfg.db_path = ""

        if live:
            runner = EvoInfraRunner(arm_cfg, verifier=WorktreeS2Verifier(verifier_cfg))
        else:
            small_adapter = None
            if arm == "full":
                small_adapter = DemoInfraLoRAAdapter()
            elif arm == "heuristic_only":
                small_adapter = DemoHeuristicS2Adapter()
            runner = EvoInfraRunner(
                arm_cfg,
                small_adapter=small_adapter,
                large_executor=DemoLargeCodeExecutor(),
                verifier=WorktreeS2Verifier(verifier_cfg),
            )
        summary = runner.run()
        store = ExperimentStore(summary["db_path"])
        trajs = store.list_trajectories(limit=100)
        ok_trajs = [t for t in trajs if t.verdict == VERDICT_OK]
        best_traj = max(ok_trajs, key=lambda t: t.reward) if ok_trajs else None

        if arm == "full":
            full_db_path = summary["db_path"]
            if best_traj:
                best_full_diff = (best_traj.verify_result or {}).get("artifacts", {}).get("applied_diff", "")
                best_full_metrics = (best_traj.verify_result or {}).get("metrics", {})

        arms_summary[arm] = {
            "best_reward": summary["best_reward"],
            "verified": summary["stats"]["verified_candidates"],
            "strict_ok": summary["stats"]["strict_ok"],
            "critique_revisions_saved_gpu": summary["stats"]["critique_revisions"],
            "failed_runs": sum(1 for t in trajs if t.verdict not in (VERDICT_OK, VERDICT_SKIPPED)),
            "best_metrics": (best_traj.verify_result or {}).get("metrics", {}) if best_traj else {},
            "best_delta": (best_traj.verify_result or {}).get("delta_vs_baseline", {}) if best_traj else {},
            "costs": summary["costs"]["totals"],
            "dashboard_html": str(Path(arm_cfg.output_dir) / "dashboard.html"),
            "report_md": str(Path(arm_cfg.output_dir) / "report.md"),
        }

    # 3. Export outer-loop SFT / DPO / GRPO training trajectories from `full` memory DB
    export_dir = out_dir / "exports"
    full_store = ExperimentStore(full_db_path)
    exports = {
        "sft_rows": export_sft_jsonl(full_store, export_dir / "sft.jsonl", min_reward=0.02),
        "dpo_pairs": export_dpo_jsonl(full_store, export_dir / "dpo.jsonl", min_margin=0.01),
        "grpo_rows": export_grpo_jsonl(full_store, export_dir / "grpo.jsonl"),
        "dir": str(export_dir),
    }

    # 4. Companion Vianet 8xH20 1M dry-run acceptance + S1 offline co-evolution mock
    vianet_summary: Optional[Dict[str, Any]] = None
    vianet_s1_summary: Optional[Dict[str, Any]] = None
    if include_vianet:
        hw_vn = default_hardware_for_profile("vianet_8xh20")
        v_spec = VianetAcceptanceSpec(
            model_name="GLM-5.3-Flash",
            gpu_model=hw_vn.gpu_model,
            gpu_count=hw_vn.gpu_count,
            target_input_tokens=1_000_000,
            rounds=1,
            ttft_sla_ms=5000.0,
        )
        vianet_summary = run_vianet_benchmark(
            mode="dual",
            spec=v_spec,
            rungs=(32768, 131072, 524288, 1000000),
            docs_per_rung=1,
            out_dir=out_dir / "vianet_1m_dry",
            hardware_profile="vianet_8xh20",
            dry_run=True,
        )
        vianet_s1_summary = _run_vianet_1m_s1_mock(
            out_dir=out_dir / "vianet_1m_s1",
            rounds=rounds,
            candidates_per_round=candidates_per_round,
        )

    # 5. Write executive DEMO_SUMMARY.md
    full_arm = arms_summary["full"]
    lo_arm = arms_summary["large_only"]
    heur_arm = arms_summary.get("heuristic_only")
    md_lines = [
        "# EvoDeploy Minimal Demo 运行结果",
        "",
        f"> 运行时间：`{_utc_now()}` · 覆盖两大客户场景：**① 商汤多轮 Agent `tool_wait` KV S2 代码演化**（含 `Heuristic-Only` 强平替对照）+ **② 世纪互联 8×H20 1M 上下文 S1 演化与双场景验收**",
        "",
        "## 1. 商汤场景：Baseline vs Large-Only vs Heuristic-Only vs EvoDeploy Full（S2）",
        "",
        "| 方案 | TTFT P99 (ms) | E2E P99 (ms) | 吞吐 (req/s) | 显存峰值 (GB) | 60/60 严格无损 | 0-GPU 审稿拦截重写 | 失败试错次数 | Best Reward |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| **Baseline**（朴素 `drop_recompute`, seqs=16） | {base_metrics['ttft_p99']} | {base_metrics['e2e_p99']} | {base_metrics['throughput_rps']} | {base_metrics['vram_peak_gb']} | ✅ | — | — | 0.0000 |",
        f"| **Large-Only**（无小模型盲搜） | {lo_arm['best_metrics'].get('ttft_p99', '-')} | {lo_arm['best_metrics'].get('e2e_p99', '-')} | {lo_arm['best_metrics'].get('throughput_rps', '-')} | {lo_arm['best_metrics'].get('vram_peak_gb', '-')} | {lo_arm['strict_ok']}/{lo_arm['verified']} | 0 | {lo_arm['failed_runs']} | {lo_arm['best_reward']:+.4f} |",
    ]
    if heur_arm:
        md_lines.append(
            f"| **Heuristic-Only**（确定性 Roofline 规则 + StaticGate，0 SLM） | {heur_arm['best_metrics'].get('ttft_p99', '-')} | {heur_arm['best_metrics'].get('e2e_p99', '-')} | {heur_arm['best_metrics'].get('throughput_rps', '-')} | {heur_arm['best_metrics'].get('vram_peak_gb', '-')} | {heur_arm['strict_ok']}/{heur_arm['verified']} | {heur_arm['critique_revisions_saved_gpu']} | {heur_arm['failed_runs']} | {heur_arm['best_reward']:+.4f} |"
        )
    md_lines.extend(
        [
            f"| **EvoDeploy Full**（SLM 掌舵 + Critic 审稿） | **{full_arm['best_metrics'].get('ttft_p99', '-')}** | **{full_arm['best_metrics'].get('e2e_p99', '-')}** | **{full_arm['best_metrics'].get('throughput_rps', '-')}** | **{full_arm['best_metrics'].get('vram_peak_gb', '-')}** | **{full_arm['strict_ok']}/{full_arm['verified']}** | **{full_arm['critique_revisions_saved_gpu']}** | **{full_arm['failed_runs']}** | **{full_arm['best_reward']:+.4f}** |",
            "",
            f"- **相对 Baseline 收益（EvoDeploy Full）**：`{json.dumps(full_arm['best_delta'], ensure_ascii=False)}`",
            f"- **外循环数据导出**（可直接喂给 Qwen3.5-4B/9B LoRA 微调）：`SFT={exports['sft_rows']} 条` / `DPO={exports['dpo_pairs']} 对` / `GRPO={exports['grpo_rows']} 条`（路径：`{exports['dir']}`）",
            "",
            "## 2. 演化出的最优策略 Diff（真实 Worktree 验证产物）",
            "",
            "```diff",
            best_full_diff.strip() or "(no diff)",
            "```",
        ]
    )
    if vianet_summary:
        rb = vianet_summary["roofline_budget"]
        md_lines.extend(
            [
                "",
                "## 3. 世纪互联 8×H20 1M 上下文 Roofline & 双场景验收 Dry-Run",
                f"- 8×H20-96GB + `GLM-5.3-Flash`（306 GiB）：可用 KV 池 **`{rb['kv_pool_gib']} GiB`**（单卡 `{rb['per_gpu_kv_pool_gib']} GiB`），1M 最大并发 **`{rb['max_full_len_concurrent_seqs']}×`**，5s 物理预填充底线 **`200,000 tok/s`**",
                f"- 首次阅读报告：`{vianet_summary['scenarios']['first_read']['report_md']}`（结论：`{vianet_summary['scenarios']['first_read']['verdict']}`）",
                f"- 连续追问报告：`{vianet_summary['scenarios']['follow_up']['report_md']}`（结论：`{vianet_summary['scenarios']['follow_up']['verdict']}`）",
            ]
        )
    if vianet_s1_summary:
        vb = vianet_s1_summary["baseline_metrics"]
        va = vianet_s1_summary["arms"]
        md_lines.extend(
            [
                "",
                "## 4. 世纪互联 8×H20 1M 冷首读 S1 离线模拟演化（Baseline vs Large-Only vs Heuristic-Only vs EvoDeploy Full）",
                "",
                "| 方案 | TTFT P95 (ms) | ≤5s 达标率 | 显存峰值 (GB/卡) | 0-GPU 审稿拦截 | Best Reward | 最优核心参数 |",
                "|---|---:|---:|---:|---:|---:|---|",
                f"| **Baseline**（TP=8, batch=32K, blk=32, EP=Off） | {vb['ttft_p95_ms']} | {vb['within_5s_valid_rate']:.0%} | {vb['vram_peak_gb']} | — | 0.0000 | `tp=8, batch=32768, blk=32, ep=False` |",
            ]
        )
        for label, key in (
            ("**Large-Only**（无小模型盲搜）", "large_only"),
            ("**Heuristic-Only**（确定性 Roofline 规则，0 SLM）", "heuristic_only"),
            ("**EvoDeploy Full**（SLM 掌舵 + Critic 审稿）", "full"),
        ):
            a = va[key]
            m = a["best_metrics"]
            p = a["best_payload"]
            cfg_str = (
                f"`tp={p.get('tensor_parallel_size')}, pp={p.get('pipeline_parallel_size')}, "
                f"batch={p.get('max_num_batched_tokens')}, blk={p.get('block_size')}, ep={p.get('enable_expert_parallel')}`"
            )
            md_lines.append(
                f"| {label} | {m.get('ttft_p95_ms', '-')} | {m.get('within_5s_valid_rate', 0.0):.0%} | {m.get('vram_peak_gb', '-')} | {a['critique_revisions_saved_gpu']} | {a['best_reward']:+.4f} | {cfg_str} |"
            )

    summary_md = out_dir / "DEMO_SUMMARY.md"
    summary_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "out_dir": str(out_dir),
        "summary_md": str(summary_md),
        "baseline_metrics": base_metrics,
        "arms": arms_summary,
        "exports": exports,
        "vianet_1m": vianet_summary,
        "vianet_1m_s1": vianet_s1_summary,
    }
