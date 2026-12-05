"""Export ExperimentStore trajectories into SFT, DPO, and GRPO JSONL datasets
to fine-tune the local Qwen3.5-4B / 9B Infra-LoRA weights across generations.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from evoinfra.adapters.prompts import SYSTEM_PROMPT_INFRA_LORA, build_steer_messages
from evoinfra.contracts import VERDICT_OK, StatePacket, TrajectoryRecord
from evoinfra.memory.store import ExperimentStore


def _steer_completion(rec: TrajectoryRecord) -> str:
    pkt = rec.adapter_packet or {}
    clean = {
        "bottleneck_diagnosis": pkt.get("bottleneck_diagnosis", ""),
        "roofline_note": pkt.get("roofline_note", ""),
        "residual_hypothesis": pkt.get("residual_hypothesis", ""),
        "proposed_delta": pkt.get("proposed_delta", {}),
        "hard_guardrails": pkt.get("hard_guardrails", []),
        "edit_scope": pkt.get("edit_scope", []),
        "expected_delta": pkt.get("expected_delta", {}),
        "recommended_executor": pkt.get("recommended_executor", "auto"),
        "confidence": pkt.get("confidence", 0.5),
    }
    return json.dumps(clean, ensure_ascii=False)


def export_sft_jsonl(
    store: ExperimentStore,
    out_path: str | Path,
    min_reward: float = 0.02,
    workload: str = "",
) -> int:
    """Export positive-reward verified trajectories as chat-format SFT samples for Qwen3.5 LoRA."""
    records = store.list_trajectories(workload=workload, limit=10000)
    rows: List[Dict[str, Any]] = []
    for rec in records:
        if rec.verdict != VERDICT_OK or rec.reward < min_reward:
            continue
        state = StatePacket.from_dict(rec.state_packet)
        sys_p, user_p = build_steer_messages(state)
        rows.append(
            {
                "trajectory_id": rec.trajectory_id,
                "generation": rec.generation,
                "workload": rec.workload,
                "reward": rec.reward,
                "messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": user_p},
                    {"role": "assistant", "content": _steer_completion(rec)},
                ],
            }
        )
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def export_dpo_jsonl(
    store: ExperimentStore,
    out_path: str | Path,
    min_margin: float = 0.05,
    workload: str = "",
) -> int:
    """Export (prompt, chosen, rejected) DPO preference pairs grouped by workload."""
    records = store.list_trajectories(workload=workload, limit=10000)
    by_wl: Dict[str, List[TrajectoryRecord]] = defaultdict(list)
    for rec in records:
        by_wl[rec.workload].append(rec)

    pairs: List[Dict[str, Any]] = []
    for wl, items in by_wl.items():
        ranked = sorted(items, key=lambda r: r.reward, reverse=True)
        for i, winner in enumerate(ranked):
            if winner.verdict != VERDICT_OK:
                continue
            for loser in ranked[i + 1 :]:
                margin = winner.reward - loser.reward
                if margin < min_margin:
                    continue
                w_comp = _steer_completion(winner)
                l_comp = _steer_completion(loser)
                if w_comp == l_comp:
                    continue
                state = StatePacket.from_dict(winner.state_packet)
                _, user_p = build_steer_messages(state)
                pairs.append(
                    {
                        "workload": wl,
                        "system": SYSTEM_PROMPT_INFRA_LORA,
                        "prompt": user_p,
                        "chosen": w_comp,
                        "rejected": l_comp,
                        "chosen_reward": winner.reward,
                        "rejected_reward": loser.reward,
                        "margin": round(margin, 4),
                        "chosen_id": winner.trajectory_id,
                        "rejected_id": loser.trajectory_id,
                    }
                )
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for row in pairs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(pairs)


def export_grpo_jsonl(
    store: ExperimentStore,
    out_path: str | Path,
    workload: str = "",
) -> int:
    """Export all trajectories with grounded hardware rewards for online GRPO updates."""
    records = store.list_trajectories(workload=workload, limit=10000)
    rows: List[Dict[str, Any]] = []
    for rec in records:
        state = StatePacket.from_dict(rec.state_packet)
        sys_p, user_p = build_steer_messages(state)
        rows.append(
            {
                "trajectory_id": rec.trajectory_id,
                "generation": rec.generation,
                "workload": rec.workload,
                "verdict": rec.verdict,
                "reward": rec.reward,
                "system": sys_p,
                "prompt": user_p,
                "completion": _steer_completion(rec),
                "delta_vs_baseline": (rec.verify_result or {}).get("delta_vs_baseline", {}),
            }
        )
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)
