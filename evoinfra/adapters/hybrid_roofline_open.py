"""Two-Stage Hybrid Steering Adapter: Roofline+UCB1 Warm-Start -> Open Algorithmic Synthesis.

Synthesizes the empirical cross-axis finding from Paper 1:
  - Stage A (Rounds 0..warm_start_rounds-1): Deterministic Roofline+UCB1 Typed Action DSL
    achieves fast, low-cost, high-floor convergence (~1.6-2.2x faster synthesis, 0 SLM GPU tax).
  - Stage B (Rounds >= warm_start_rounds): Unlocks open algorithmic synthesis inside
    `# EVOLVE-BLOCK-START/END` anchored on the verified warm-start elite, providing ONLY
    physical guardrails, contrastive telemetry, and Pareto-axis gaps without clamping the
    frontier executor to a discrete knob menu (breaking tail-latency TTFT p90 & HV ceilings).
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Tuple

from evoinfra.adapters.roofline_ucb1 import RooflineUCB1Adapter
from evoinfra.config import SmallModelConfig
from evoinfra.contracts import (
    CostEntry,
    InfraAdapterPacket,
    StatePacket,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class HybridRooflineOpenAdapter(RooflineUCB1Adapter):
    """Rounds < warm_start_rounds: Roofline+UCB1; Rounds >= warm_start_rounds: open algorithmic evolution."""

    name: str = "hybrid_roofline_open"

    def __init__(
        self,
        cfg: SmallModelConfig,
        warm_start_rounds: int = 1,
        exploration_c: float = 0.35,
    ) -> None:
        super().__init__(cfg, exploration_c=exploration_c)
        self.model_name = f"hybrid-roofline-open-w{warm_start_rounds}-v1"
        self.warm_start_rounds = max(1, int(warm_start_rounds))

    def steer(self, state: StatePacket) -> Tuple[InfraAdapterPacket, CostEntry]:
        if state.round_idx < self.warm_start_rounds:
            pkt, cost = super().steer(state)
            pkt.adapter_name = self.name
            pkt.adapter_model = self.model_name
            pkt.residual_hypothesis = f"[Warm-Start R{state.round_idx}] " + pkt.residual_hypothesis
            cost.backend = self.name
            cost.model = self.model_name
            return pkt, cost

        # Stage B: Open algorithmic synthesis inside # EVOLVE-BLOCK anchored on warm-start elite
        round_id = f"r{state.round_idx:03d}"
        bottleneck, diag = self._classify_bottleneck(state)
        exp = state.experience or {}
        gaps = exp.get("pareto_axis_gaps") or []
        gap_hint = (
            " Focus on untapped Pareto axes: " + "; ".join(g.get("metric", "") for g in gaps)
            if gaps
            else " Jointly push throughput, economic dollars/$, and tail TTFT p90 beyond discrete knob plateaus."
        )
        guardrails = list(state.hard_guardrails)
        if state.task.get("require_strict_lossless", True):
            guardrails.append("Preserve 100% strict lossless / 1-to-1 transparent audit and declared invariant envelope E.")
        guardrails.append("Modify ONLY code inside `# EVOLVE-BLOCK-START/END` (keep outside lines byte-for-byte identical).")
        guardrails.append("Do NOT repeat previously tested deltas; invent genuinely stronger stateful algorithmic logic.")

        pkt = InfraAdapterPacket(
            packet_id=f"pkt_{round_id}_hybrid_open",
            adapter_name=self.name,
            adapter_model=self.model_name,
            generation=self.generation,
            bottleneck_diagnosis=f"[Open-Algorithmic R{state.round_idx} / {bottleneck}] {diag}",
            roofline_note=(
                "Warm-start physical floor established. You now have FULL algorithmic freedom inside `# EVOLVE-BLOCK`: "
                "evolve stateful scheduling/admission/growth-reserve/priority/KV-budget code directly from empirical "
                "telemetry (contrast best_verified vs lower/thrashing runs) rather than restricting to fixed presets."
            ),
            anchor_id=state.anchor_id,
            residual_hypothesis=(
                f"Starting from verified elite `{state.anchor_id}`, synthesize a superior stateful scheduling "
                f"algorithm inside `# EVOLVE-BLOCK` that strictly Pareto-dominates the warm-start floor.{gap_hint}"
            ),
            proposed_delta={},  # Deliberately empty so frontier executor is NOT clamped to a discrete menu!
            hard_guardrails=list(dict.fromkeys(guardrails)),
            edit_scope=list(state.task.get("whitelist_paths") or []),
            expected_delta={"valid_steps_per_min_pct": 12.0, "ttft_p90_ms_pct": -25.0},
            recommended_executor="auto",
            confidence=0.85,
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
