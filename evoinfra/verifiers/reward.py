"""Multi-objective reward computation against baseline with strict-lossless gating."""
from __future__ import annotations

from typing import Any, Dict, Tuple

from evoinfra.contracts import TaskSpec


def compute_deltas_and_reward(
    metrics: Dict[str, Any],
    task: TaskSpec,
    strict_passed: bool = True,
) -> Tuple[Dict[str, float], float]:
    """Compute percentage deltas vs task.baseline_metrics and scalar reward for DPO/GRPO."""
    deltas: Dict[str, float] = {}
    base = task.baseline_metrics or {}
    for k, bval in base.items():
        if bval and k in metrics and metrics[k] is not None:
            deltas[f"{k}_pct"] = round(((float(metrics[k]) - float(bval)) / float(bval)) * 100.0, 2)

    if task.require_strict_lossless and not strict_passed:
        return deltas, -1.0

    # Primary metric contributes 70%, secondary metrics split 30%
    def _signed_gain(metric: str, direction: str) -> float:
        pct = deltas.get(f"{metric}_pct", 0.0)
        return (-pct if direction == "min" else pct) / 100.0

    reward = 0.70 * _signed_gain(task.primary_metric, task.primary_direction)
    sec = task.secondary_metrics or {}
    if sec:
        w = 0.30 / len(sec)
        for m, d in sec.items():
            reward += w * _signed_gain(m, d)
    return deltas, round(reward, 4)
