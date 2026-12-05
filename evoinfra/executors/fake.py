"""Deterministic Fake Large Executor simulating Codex / AGY for offline testing."""
from __future__ import annotations

import hashlib
import random
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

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


class FakeLargeExecutor:
    """Simulates Codex/AGY synthesis with realistic adherence to Infra-LoRA steering & critique retries."""

    name: str = "fake_large"

    def __init__(self, cfg: LargeExecutorConfig) -> None:
        self.cfg = cfg
        self.model_name = cfg.model if cfg.model != "auto" else "codex-fake-v1"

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
        artifact_kind = state.task.get("artifact_kind", ARTIFACT_PARAM_S1)
        seed_int = int(hashlib.sha256(f"{round_id}:{candidate_id}:{revision}".encode()).hexdigest()[:8], 16)
        rng = random.Random(seed_int)

        if artifact_kind == ARTIFACT_PARAM_S1:
            payload = dict(previous_candidate.payload if (revision > 0 and previous_candidate) else state.anchor_payload)

            if revision > 0 and critique_feedback:
                # Honor Infra-LoRA Critic fast-retry feedback (0 GPU cost!)
                if "8192" in critique_feedback:
                    payload["max_num_batched_tokens"] = 8192
                if "prefix caching" in critique_feedback.lower():
                    payload["enable_prefix_caching"] = True
                if "offload" in critique_feedback.lower():
                    payload["kv_offloading_size_gib"] = 0.0
                rationale = f"Revised per Infra-LoRA critique: {critique_feedback}"
            elif adapter_packet.adapter_name != "null" and adapter_packet.proposed_delta:
                # Follow Small Model steering closely, with slight diversity across candidates
                for k, v in adapter_packet.proposed_delta.items():
                    if k in payload or k in (state.task.get("allowed_knobs") or []):
                        payload[k] = v
                if candidate_id.endswith("_c01"):
                    # Intentionally probe a risky batch=16384 once to exercise Critic REVISE hook
                    if state.round_idx == 1 and state.task.get("require_strict_lossless", True):
                        payload["max_num_batched_tokens"] = 16384
                    else:
                        payload["block_size"] = rng.choice([16, 32, 64])
                rationale = f"Synthesized S1 config guided by Infra-LoRA: {adapter_packet.residual_hypothesis}"
            else:
                # Unsteered Large-Only exploration (broader, noisier jumps)
                payload["block_size"] = rng.choice([16, 32, 64, 128])
                payload["max_num_seqs"] = rng.choice([16, 24, 32, 48, 64, 96, 128])
                payload["max_num_batched_tokens"] = rng.choice([4096, 8192, 16384])
                payload["gpu_memory_utilization"] = rng.choice([0.78, 0.82, 0.85, 0.88, 0.90])
                rationale = "Unsteered Large-Only exploration proposal."
        else:
            wl = state.task.get("whitelist_paths") or ["engine/middleware/scheduler_hook.py"]
            target_file = wl[0]
            threshold = round(max(0.55, 0.85 - 0.05 * (state.round_idx + 1) - 0.02 * revision), 3)
            code = (
                f'"""Auto-evolved middleware hook (round={round_id}, cand={candidate_id}, rev={revision})."""\n'
                f"ADMISSION_HEADROOM = {threshold}\n\n"
                "def should_admit(active_seqs: int, kv_util: float, max_seqs: int = 24) -> bool:\n"
                "    return active_seqs < max_seqs and kv_util < ADMISSION_HEADROOM\n"
            )
            payload = {
                "summary": f"Set ADMISSION_HEADROOM={threshold} in {target_file}",
                "files": {target_file: code},
                "diff": f"--- a/{target_file}\n+++ b/{target_file}\n@@ -1 +1 @@\n+ADMISSION_HEADROOM = {threshold}\n",
            }
            rationale = f"Synthesized S2 patch targeting {target_file} (rev={revision})."

        cand = CandidateArtifact(
            candidate_id=candidate_id,
            round_id=round_id,
            parent_id=state.anchor_id,
            kind=artifact_kind,
            executor_name=self.name,
            adapter_packet_id=adapter_packet.packet_id,
            payload=payload,
            rationale=rationale,
            revision=revision,
        )
        cost = CostEntry(
            round_id=round_id,
            candidate_id=candidate_id,
            role="large_exec",
            backend=self.name,
            model=self.model_name,
            prompt_tokens=1800,
            completion_tokens=420,
            wall_time_s=0.03,
            usd_estimate=0.0087,
            ts=_utc_now(),
        )
        return cand, cost
