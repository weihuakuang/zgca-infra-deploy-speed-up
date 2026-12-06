"""Heuristic / Rule-based Infra Adapter grounded in empirical vLLM 0.30.0 findings.

Useful as an interpretable zero-GPU baseline and for validating the Steer/Critique/Distill
hooks against known physical laws (e.g., strict batch<=8192 boundary, agent_tool seqs>=24 step).
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from evoinfra.config import SmallModelConfig
from evoinfra.contracts import (
    CRITIQUE_PASS,
    CRITIQUE_REJECT,
    CRITIQUE_REVISE,
    LESSON_CONFIRMED_GAIN,
    LESSON_FAILURE_MODE,
    LESSON_GUARDRAIL,
    LESSON_REFUTED,
    VERDICT_LOSSLESS_FAIL,
    VERDICT_OK,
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


class HeuristicInfraAdapter:
    name: str = "heuristic"

    def __init__(self, cfg: SmallModelConfig) -> None:
        self.cfg = cfg
        self.model_name = "heuristic-infra-v1"
        self.generation = cfg.generation

    def steer(self, state: StatePacket) -> Tuple[InfraAdapterPacket, CostEntry]:
        round_id = f"r{state.round_idx:03d}"
        workload = state.task.get("workload", "agent_tool")
        require_strict = bool(state.task.get("require_strict_lossless", True))
        anchor = dict(state.anchor_payload)

        guardrails: List[str] = list(state.hard_guardrails)
        if require_strict:
            guardrails.append("Keep max_num_batched_tokens <= 8192 to preserve 100% strict token lossless.")
        guardrails.append("Keep enable_prefix_caching=True on multi-turn workloads (99.3% prefix hit).")

        if workload == "agent_tool":
            seqs = int(anchor.get("max_num_seqs", 16))
            mem = float(anchor.get("gpu_memory_utilization", 0.85))
            if seqs < 24:
                delta: Dict[str, Any] = {"max_num_seqs": 24, "block_size": 16}
                hyp = "Raise max_num_seqs from 16 to 24 with block_size=16 to keep 20 multi-turn sessions resident during tool_wait without increasing VRAM."
                exp = {"e2e_p99_pct": -35.0, "ttft_p99_pct": -75.0, "vram_peak_gb_pct": 0.0}
                diag = "Session residency bottleneck during tool_wait pauses (16 slots < 20 active sessions)."
            elif mem > 0.85:
                delta = {"gpu_memory_utilization": 0.85}
                hyp = "Reduce gpu_memory_utilization back to 0.85; prefix hit is already 99.3% so extra KV pool does not reduce latency."
                exp = {"e2e_p99_pct": 0.0, "vram_peak_gb_pct": -3.5}
                diag = "Over-provisioned KV pool with plateaued E2E latency."
            else:
                target_seqs = 32 if state.round_idx % 2 == 0 else 24
                target_mem = 0.82 if state.round_idx % 2 == 1 else 0.85
                delta = {"max_num_seqs": target_seqs, "gpu_memory_utilization": target_mem}
                hyp = "Probe agent_tool plateau boundary while testing lower VRAM utilization."
                exp = {"e2e_p99_pct": -2.0, "vram_peak_gb_pct": -3.0}
                diag = "Near latency plateau; optimize VRAM Pareto frontier."
        elif workload == "short_chat":
            mem = float(anchor.get("gpu_memory_utilization", 0.85))
            if require_strict:
                delta = {"max_num_seqs": 128, "max_num_batched_tokens": 8192, "gpu_memory_utilization": max(0.78, round(mem - 0.04, 2))}
                hyp = "Under strict lossless (batch<=8192), reduce VRAM utilization toward 0.78 while keeping seqs=128."
                exp = {"e2e_p99_pct": -1.0, "vram_peak_gb_pct": -8.0}
                diag = "Strict batch boundary caps latency speedup; VRAM reduction is a clean strict-safe Pareto win."
            else:
                delta = {"max_num_seqs": 128, "max_num_batched_tokens": 16384, "block_size": 64}
                hyp = "Increase batched tokens to 16384 and seqs to 128 to reduce E2E p99 when strict is relaxed."
                exp = {"e2e_p99_pct": -17.0, "vram_peak_gb_pct": 0.5}
                diag = "Chunked prefill / decode batching bottleneck at C=64."
        elif workload in ("vianet_1m", "vianet_1m_followup"):
            guardrails = list(state.hard_guardrails)
            guardrails.append("Keep tensor_parallel_size=8, pipeline_parallel_size=1 on 8xH20 1M to avoid PP bubbles.")
            if workload == "vianet_1m_followup":
                guardrails.append("Keep enable_prefix_caching=True on vianet_1m_followup.")
                delta = {
                    "tensor_parallel_size": 8,
                    "pipeline_parallel_size": 1,
                    "data_parallel_size": 1,
                    "max_num_batched_tokens": 65536 if state.round_idx >= 1 else 32768,
                    "block_size": 64,
                    "enable_prefix_caching": True,
                    "gpu_memory_utilization": 0.88,
                }
                hyp = "Use TP=8 + exact prefix caching + block_size=64 + large prefill budget to cut 1M follow-up TTFT well below 5s."
                exp = {"ttft_p95_ms_pct": -70.0, "vram_peak_gb_pct": -3.0}
                diag = "Warm 1M follow-up is prefix-lookup and suffix-prefill bound."
            else:
                # Deterministic Roofline rule: raise prefill chunk budget & block size, keep TP=8/PP=1 (does not toggle EP)
                delta = {
                    "tensor_parallel_size": 8,
                    "pipeline_parallel_size": 1,
                    "data_parallel_size": 1,
                    "max_num_batched_tokens": 65536 if state.round_idx >= 1 else 32768,
                    "block_size": 64,
                    "enable_chunked_prefill": True,
                    "gpu_memory_utilization": 0.88,
                }
                hyp = "Roofline rule: maximize chunked prefill token budget (65536) and block_size=64 under TP=8/PP=1 to reduce cold 1M TTFT."
                exp = {"ttft_p95_ms_pct": -45.0, "vram_peak_gb_pct": -3.0}
                diag = "Cold 1M first-read requires >=200k tok/s single-request prefill throughput."
        else:
            delta = {"gpu_memory_utilization": 0.78, "max_num_seqs": max(16, int(anchor.get("max_num_seqs", 16)))}
            hyp = "Trim KV headroom to 0.78 on long_context to save ~7.7% VRAM without latency regression."
            exp = {"e2e_p99_pct": 0.0, "vram_peak_gb_pct": -7.7}
            diag = "Prefill-bound long context with excess KV reservation."

        pkt = InfraAdapterPacket(
            packet_id=f"pkt_{round_id}_heur",
            adapter_name=self.name,
            adapter_model=self.model_name,
            generation=self.generation,
            bottleneck_diagnosis=diag,
            roofline_note="Qwen3-8B KV = 144 KiB/tok; 80GB A100 @ 0.85 leaves ~50 GiB KV pool.",
            anchor_id=state.anchor_id,
            residual_hypothesis=hyp,
            proposed_delta=delta,
            hard_guardrails=list(dict.fromkeys(guardrails)),
            edit_scope=list(delta.keys()),
            expected_delta=exp,
            recommended_executor="auto",
            confidence=0.82,
        )
        cost = CostEntry(
            round_id=round_id,
            candidate_id="",
            role="slm_steer",
            backend=self.name,
            model=self.model_name,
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
        del adapter_packet
        payload = candidate.payload
        flags: List[str] = []
        feedback_parts: List[str] = []
        win_prob = 0.78

        if not gate_result.passed:
            return (
                CritiqueDecision(
                    verdict=CRITIQUE_REVISE,
                    win_prob=0.05,
                    risk_flags=["static_gate_failed"],
                    feedback="Fix static gate errors: " + "; ".join(gate_result.errors),
                ),
                CostEntry(
                    round_id=candidate.round_id,
                    candidate_id=candidate.candidate_id,
                    role="slm_critique",
                    backend=self.name,
                    model=self.model_name,
                    ts=_utc_now(),
                ),
            )

        workload = state.task.get("workload", "")
        if state.task.get("require_strict_lossless", True) and not workload.startswith("vianet_1m"):
            batch = int(payload.get("max_num_batched_tokens", 8192))
            if batch > 8192:
                flags.append("strict_batch_boundary")
                feedback_parts.append(
                    f"max_num_batched_tokens={batch} exceeds verified strict-lossless boundary 8192; set <=8192."
                )
                win_prob = 0.15

        if workload.startswith("vianet_1m"):
            if int(payload.get("pipeline_parallel_size", 1)) > 1:
                flags.append("pp_bubble_on_1m_ttft")
                feedback_parts.append("pipeline_parallel_size>1 adds stage bubble latency on 1M TTFT; use TP=8, PP=1.")
                win_prob = min(win_prob, 0.20)
            if workload == "vianet_1m_followup" and payload.get("enable_prefix_caching") is False:
                flags.append("prefix_cache_disabled_on_vianet_followup")
                feedback_parts.append("vianet_1m_followup requires enable_prefix_caching=True.")
                win_prob = 0.05

        if state.task.get("workload") == "agent_tool" and payload.get("enable_prefix_caching") is False:
            flags.append("prefix_cache_disabled_on_agent_tool")
            feedback_parts.append("Disabling prefix caching causes +114% TTFT regression on agent_tool; keep True.")
            win_prob = 0.05

        if float(payload.get("kv_offloading_size_gib", 0.0)) > 0:
            flags.append("ineffective_cpu_offload")
            feedback_parts.append("CPU KV offload regressed latency on single A100; prefer 0.0 unless VRAM-starved.")
            win_prob = min(win_prob, 0.30)

        verdict = CRITIQUE_PASS
        if flags:
            verdict = CRITIQUE_REVISE if candidate.revision == 0 else CRITIQUE_REJECT

        decision = CritiqueDecision(
            verdict=verdict,
            win_prob=win_prob,
            predicted_delta={"e2e_p99_pct": -10.0 if verdict == CRITIQUE_PASS else 5.0},
            risk_flags=flags,
            feedback=" ".join(feedback_parts) if feedback_parts else "Passes empirical infra guardrails.",
        )
        cost = CostEntry(
            round_id=candidate.round_id,
            candidate_id=candidate.candidate_id,
            role="slm_critique",
            backend=self.name,
            model=self.model_name,
            ts=_utc_now(),
        )
        return decision, cost

    def distill(
        self,
        state: StatePacket,
        adapter_packet: InfraAdapterPacket,
        candidate: CandidateArtifact,
        critique: CritiqueDecision,
        verify_result: VerifyResult,
    ) -> Tuple[Optional[InfraLesson], CostEntry]:
        del adapter_packet, critique
        workload = state.task.get("workload", "unknown")
        if verify_result.verdict == VERDICT_LOSSLESS_FAIL:
            kind = LESSON_GUARDRAIL
            rule = f"Candidate {candidate.payload} broke strict lossless on {workload}; block this region."
            conf = 0.95
        elif verify_result.verdict != VERDICT_OK:
            kind = LESSON_FAILURE_MODE
            rule = f"Verdict {verify_result.verdict} for {candidate.payload}: {verify_result.error}"
            conf = 0.85
        elif verify_result.reward > 0.02:
            kind = LESSON_CONFIRMED_GAIN
            rule = f"Reward +{verify_result.reward:.3f} with delta {verify_result.delta_vs_baseline}; keep in frontier."
            conf = 0.85
        else:
            kind = LESSON_REFUTED
            rule = f"No significant gain (reward={verify_result.reward:.3f}) for {candidate.payload}; deprioritize."
            conf = 0.70

        lesson = InfraLesson(
            lesson_id=f"les_{candidate.round_id}_{candidate.candidate_id}",
            round_id=candidate.round_id,
            candidate_id=candidate.candidate_id,
            kind=kind,
            condition=f"workload={workload}",
            rule=rule,
            confidence=conf,
            evidence=[verify_result.run_id],
            ts=_utc_now(),
        )
        cost = CostEntry(
            round_id=candidate.round_id,
            candidate_id=candidate.candidate_id,
            role="slm_distill",
            backend=self.name,
            model=self.model_name,
            ts=_utc_now(),
        )
        return lesson, cost
