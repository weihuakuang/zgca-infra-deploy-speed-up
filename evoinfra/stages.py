"""Three-stage EvoInfra lifecycle aligned with the BP & 30-day paper roadmap:
Stage 0: training_free  -> Zero-shot Qwen3.5-4B/9B + Non-parametric Experiment Memory
Stage 1: sft            -> Cold-start LoRA SFT (PRs + Roofline + Stage 0 winners) => Gen 0
Stage 2: rl             -> Offline DPO + Online GRPO self-evolution => Gen 1..K
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

from evoinfra.contracts import VERDICT_OK
from evoinfra.memory.store import ExperimentStore

STAGE_TRAINING_FREE = "training_free"
STAGE_SFT = "sft"
STAGE_RL = "rl"

ALL_STAGES = (STAGE_TRAINING_FREE, STAGE_SFT, STAGE_RL)


@dataclass
class StageSpec:
    stage: str
    title: str
    goal: str
    slm_mode: str
    training_method: str
    min_strict_ok_to_promote: int
    min_dpo_pairs_to_promote: int = 0
    recommended_gpu_layout: str = ""
    artifacts_produced: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


STAGE_SPECS: Dict[str, StageSpec] = {
    STAGE_TRAINING_FREE: StageSpec(
        stage=STAGE_TRAINING_FREE,
        title="Stage 0 · Training-Free (Memory-Guided Infra-LoRA)",
        goal=(
            "Validate end-to-end dual-model loop (Qwen3.5-4B/9B Steer/Critique/Distill x Codex/AGY) "
            "using non-parametric Experiment Memory + Hard Guardrails, with zero weight updates."
        ),
        slm_mode="Base Qwen3.5-4B/9B (zero-shot + Experiment Memory & Lessons)",
        training_method="none",
        min_strict_ok_to_promote=6,
        recommended_gpu_layout="54153 GPU0: Qwen3.5-4B/9B vLLM (:8020) | GPU1: Target Verifier (:8011)",
        artifacts_produced=[
            "memory.db (verified hardware rollouts + lessons)",
            "exports/sft_seed.jsonl (positive-reward verified trajectories)",
            "baseline vs training-free ablation report",
        ],
    ),
    STAGE_SFT: StageSpec(
        stage=STAGE_SFT,
        title="Stage 1 · Cold-Start SFT (Infra-LoRA Gen 0)",
        goal=(
            "Fine-tune Qwen3.5-4B/9B LoRA on open-source engine PRs + Roofline physics problems + "
            "Stage 0 verified winners so the small model internalizes hardware bottlenecks and guardrails."
        ),
        slm_mode="Qwen3.5-4B/9B + SFT LoRA adapter (Gen 0, hot-loaded via vLLM --enable-lora)",
        training_method="LoRA SFT (peft/trl on 54153 GPU0 or 2xA100)",
        min_strict_ok_to_promote=12,
        min_dpo_pairs_to_promote=10,
        recommended_gpu_layout="Day: GPU0 SFT-LoRA (:8020) + GPU1 Verifier (:8011) | Off-peak: GPU0/1 LoRA SFT",
        artifacts_produced=[
            "checkpoints/qwen3.5_infralora_sft_gen0/",
            "exports/dpo.jsonl (same-workload chosen vs rejected preference pairs)",
            "exports/grpo.jsonl (grounded hardware reward rollouts)",
            "training-free vs SFT Gen 0 efficiency comparison",
        ],
    ),
    STAGE_RL: StageSpec(
        stage=STAGE_RL,
        title="Stage 2 · RL Self-Evolution (Offline DPO + Online GRPO Gen 1..K)",
        goal=(
            "Train Critic/Policy via offline DPO preference pairs, then run alternating day/night "
            "online GRPO updates from real hardware rewards (Gen 1 -> Gen 2 -> Gen 3) and test zero-shot transfer."
        ),
        slm_mode="Qwen3.5-4B/9B + RL LoRA adapter (Gen 1..K, iteratively promoted)",
        training_method="Offline DPO + Online GRPO (hardware-grounded multi-objective reward)",
        min_strict_ok_to_promote=20,
        min_dpo_pairs_to_promote=20,
        recommended_gpu_layout="Day: GPU0 RL-LoRA Gen t (:8020) + GPU1 Verifier (:8011) | Night: GPU0 GRPO -> Gen t+1",
        artifacts_produced=[
            "checkpoints/qwen3.5_infralora_rl_gen{1..K}/",
            "Gen 0 -> Gen K self-evolution curve & 4B vs 9B scaling table",
            "Codex vs AGY cross-executor transfer + MoE zero-shot transfer report",
        ],
    ),
}


def evaluate_stage_readiness(store: ExperimentStore, current_stage: str, workload: str = "") -> Dict[str, Any]:
    """Check whether ExperimentStore has met promotion gates for the next stage."""
    if current_stage not in STAGE_SPECS:
        raise ValueError(f"Unknown stage {current_stage!r}; expected one of {ALL_STAGES}")
    spec = STAGE_SPECS[current_stage]
    trajs = store.list_trajectories(workload=workload, limit=10000)
    ok_trajs = [t for t in trajs if t.verdict == VERDICT_OK]
    pos_trajs = [t for t in ok_trajs if t.reward >= 0.02]

    # Estimate pairwise DPO count (winner reward - loser reward >= 0.05)
    dpo_pairs = 0
    ranked = sorted(trajs, key=lambda r: r.reward, reverse=True)
    for i, w in enumerate(ranked):
        if w.verdict != VERDICT_OK:
            continue
        for l in ranked[i + 1 :]:
            if (w.reward - l.reward) >= 0.05:
                dpo_pairs += 1

    ready = (
        len(ok_trajs) >= spec.min_strict_ok_to_promote
        and dpo_pairs >= spec.min_dpo_pairs_to_promote
    )
    next_stage = (
        STAGE_SFT
        if current_stage == STAGE_TRAINING_FREE
        else (STAGE_RL if current_stage == STAGE_SFT else "release_blind_eval")
    )
    return {
        "current_stage": current_stage,
        "next_stage": next_stage,
        "ready_to_promote": ready,
        "counts": {
            "total_trajectories": len(trajs),
            "strict_ok": len(ok_trajs),
            "positive_sft_candidates": len(pos_trajs),
            "estimated_dpo_pairs": dpo_pairs,
            "lessons": len(store.list_lessons(limit=500)),
        },
        "gates": {
            "min_strict_ok": spec.min_strict_ok_to_promote,
            "min_dpo_pairs": spec.min_dpo_pairs_to_promote,
        },
        "spec": spec.to_dict(),
    }
