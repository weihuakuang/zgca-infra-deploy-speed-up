"""Null Infra Adapter for Large-Only / Large-RAG ablation experiments."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional, Tuple

from evoinfra.config import SmallModelConfig
from evoinfra.contracts import (
    CRITIQUE_PASS,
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


class NullInfraAdapter:
    """Disables small-model Steer/Critique/Distill so Large Agent runs solo."""

    name: str = "null"

    def __init__(self, cfg: SmallModelConfig) -> None:
        self.cfg = cfg
        self.model_name = "none"
        self.generation = 0

    def steer(self, state: StatePacket) -> Tuple[InfraAdapterPacket, CostEntry]:
        round_id = f"r{state.round_idx:03d}"
        pkt = InfraAdapterPacket(
            packet_id=f"pkt_{round_id}_null",
            adapter_name=self.name,
            adapter_model=self.model_name,
            generation=0,
            anchor_id=state.anchor_id,
            residual_hypothesis="",
            hard_guardrails=[],
            edit_scope=list(state.task.get("allowed_knobs") or state.task.get("whitelist_paths") or []),
            confidence=0.0,
        )
        return pkt, CostEntry(round_id=round_id, candidate_id="", role="slm_steer", backend=self.name, model="none", ts=_utc_now())

    def critique(
        self,
        state: StatePacket,
        adapter_packet: InfraAdapterPacket,
        candidate: CandidateArtifact,
        gate_result: GateResult,
    ) -> Tuple[CritiqueDecision, CostEntry]:
        del state, adapter_packet, gate_result
        return (
            CritiqueDecision(verdict=CRITIQUE_PASS, win_prob=1.0, feedback="Null adapter bypasses critique."),
            CostEntry(
                round_id=candidate.round_id,
                candidate_id=candidate.candidate_id,
                role="slm_critique",
                backend=self.name,
                model="none",
                ts=_utc_now(),
            ),
        )

    def distill(
        self,
        state: StatePacket,
        adapter_packet: InfraAdapterPacket,
        candidate: CandidateArtifact,
        critique: CritiqueDecision,
        verify_result: VerifyResult,
    ) -> Tuple[Optional[InfraLesson], CostEntry]:
        del state, adapter_packet, critique, verify_result
        return (
            None,
            CostEntry(
                round_id=candidate.round_id,
                candidate_id=candidate.candidate_id,
                role="slm_distill",
                backend=self.name,
                model="none",
                ts=_utc_now(),
            ),
        )
