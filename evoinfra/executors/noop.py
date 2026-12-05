"""NoOp Large Executor for Small-Model-Only ablation (applies SLM delta directly)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional, Tuple

from evoinfra.config import LargeExecutorConfig
from evoinfra.contracts import (
    ARTIFACT_PARAM_S1,
    CandidateArtifact,
    CostEntry,
    InfraAdapterPacket,
    StatePacket,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class NoOpExecutor:
    """Bypasses Codex/AGY and materializes the Small Model's proposed_delta directly."""

    name: str = "noop"

    def __init__(self, cfg: LargeExecutorConfig) -> None:
        self.cfg = cfg
        self.model_name = "none"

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
        del critique_feedback, previous_candidate
        artifact_kind = state.task.get("artifact_kind", ARTIFACT_PARAM_S1)
        payload = dict(state.anchor_payload)
        if artifact_kind == ARTIFACT_PARAM_S1 and isinstance(adapter_packet.proposed_delta, dict):
            for k, v in adapter_packet.proposed_delta.items():
                if k in payload or k in (state.task.get("allowed_knobs") or []):
                    payload[k] = v
        else:
            payload = {
                "summary": adapter_packet.residual_hypothesis or "direct_slm_delta",
                "files": {},
                "diff": "",
            }

        cand = CandidateArtifact(
            candidate_id=candidate_id,
            round_id=round_id,
            parent_id=state.anchor_id,
            kind=artifact_kind,
            executor_name=self.name,
            adapter_packet_id=adapter_packet.packet_id,
            payload=payload,
            rationale=f"Direct SLM delta applied without large agent: {adapter_packet.residual_hypothesis}",
            revision=revision,
        )
        cost = CostEntry(
            round_id=round_id,
            candidate_id=candidate_id,
            role="large_exec",
            backend=self.name,
            model="none",
            ts=_utc_now(),
        )
        return cand, cost
