"""Deterministic Fake SLM Adapter for fast offline end-to-end tests."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional, Tuple

from evoinfra.adapters.heuristic import HeuristicInfraAdapter
from evoinfra.config import SmallModelConfig
from evoinfra.contracts import (
    ARTIFACT_PATCH_S2,
    CRITIQUE_PASS,
    CRITIQUE_REVISE,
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


class FakeSLMAdapter(HeuristicInfraAdapter):
    """Simulates a local Qwen3.5-4B/9B Infra-LoRA with realistic token accounting and S1/S2 support."""

    name: str = "fake_slm"

    def __init__(self, cfg: SmallModelConfig) -> None:
        super().__init__(cfg)
        self.model_name = cfg.model or "qwen3.5-4b-fake"

    def steer(self, state: StatePacket) -> Tuple[InfraAdapterPacket, CostEntry]:
        if state.task.get("artifact_kind") == ARTIFACT_PATCH_S2:
            round_id = f"r{state.round_idx:03d}"
            wl = state.task.get("whitelist_paths") or ["engine/middleware/scheduler_hook.py"]
            pkt = InfraAdapterPacket(
                packet_id=f"pkt_{round_id}_fakes2",
                adapter_name=self.name,
                adapter_model=self.model_name,
                generation=self.generation,
                bottleneck_diagnosis="Scheduler admission stalls multi-turn sessions during tool_wait.",
                roofline_note="PCIe offload break-even requires tool_wait > 2*KV_bytes/BW_eff.",
                anchor_id=state.anchor_id,
                residual_hypothesis=f"Round {state.round_idx}: tune admission threshold in {wl[0]} while keeping strict token determinism.",
                proposed_delta={"target_file": wl[0], "threshold_delta": -0.05 * (state.round_idx + 1)},
                hard_guardrails=list(state.hard_guardrails) + ["Only edit whitelisted paths; no subprocess calls."],
                edit_scope=list(wl),
                expected_delta={"e2e_p99_pct": -15.0, "vram_peak_gb_pct": -2.0},
                recommended_executor="codex",
                confidence=0.80,
            )
            cost = CostEntry(
                round_id=round_id,
                candidate_id="",
                role="slm_steer",
                backend=self.name,
                model=self.model_name,
                prompt_tokens=620,
                completion_tokens=180,
                wall_time_s=0.02,
                ts=_utc_now(),
            )
            return pkt, cost

        pkt, cost = super().steer(state)
        cost.backend = self.name
        cost.model = self.model_name
        cost.prompt_tokens = 540
        cost.completion_tokens = 160
        cost.wall_time_s = 0.01
        return pkt, cost

    def critique(
        self,
        state: StatePacket,
        adapter_packet: InfraAdapterPacket,
        candidate: CandidateArtifact,
        gate_result: GateResult,
    ) -> Tuple[CritiqueDecision, CostEntry]:
        if state.task.get("artifact_kind") == ARTIFACT_PATCH_S2:
            if not gate_result.passed:
                dec = CritiqueDecision(
                    verdict=CRITIQUE_REVISE,
                    win_prob=0.05,
                    risk_flags=["static_gate_failed"],
                    feedback="Repair static gate errors: " + "; ".join(gate_result.errors),
                )
            else:
                dec = CritiqueDecision(
                    verdict=CRITIQUE_PASS,
                    win_prob=0.82,
                    predicted_delta={"e2e_p99_pct": -12.0},
                    feedback="Patch stays within whitelist and preserves determinism.",
                )
            return dec, CostEntry(
                round_id=candidate.round_id,
                candidate_id=candidate.candidate_id,
                role="slm_critique",
                backend=self.name,
                model=self.model_name,
                prompt_tokens=480,
                completion_tokens=90,
                wall_time_s=0.01,
                ts=_utc_now(),
            )

        dec, cost = super().critique(state, adapter_packet, candidate, gate_result)
        cost.backend = self.name
        cost.model = self.model_name
        cost.prompt_tokens = 410
        cost.completion_tokens = 85
        cost.wall_time_s = 0.01
        return dec, cost

    def distill(
        self,
        state: StatePacket,
        adapter_packet: InfraAdapterPacket,
        candidate: CandidateArtifact,
        critique: CritiqueDecision,
        verify_result: VerifyResult,
    ) -> Tuple[Optional[InfraLesson], CostEntry]:
        lesson, cost = super().distill(state, adapter_packet, candidate, critique, verify_result)
        cost.backend = self.name
        cost.model = self.model_name
        cost.prompt_tokens = 450
        cost.completion_tokens = 95
        cost.wall_time_s = 0.01
        return lesson, cost
