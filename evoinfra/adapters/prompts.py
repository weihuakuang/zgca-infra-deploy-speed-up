"""Prompt builders and resilient JSON extraction for Qwen3.5-4B / 9B Infra-LoRA hooks."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Tuple

from evoinfra.contracts import (
    ARTIFACT_PARAM_S1,
    CandidateArtifact,
    CritiqueDecision,
    GateResult,
    InfraAdapterPacket,
    StatePacket,
    VerifyResult,
)
from evoinfra.memory.experience import diff_tunables

SYSTEM_PROMPT_INFRA_LORA = (
    "You are EvoInfra-SLM, a specialized small model acting as the 'LoRA of Infra Knowledge' "
    "for a frontier coding agent (Codex / AGY). You reason rigorously from hardware rooflines, "
    "KV-cache physics, empirical telemetry, and strict lossless boundaries. "
    "Always reply with a SINGLE valid JSON object matching the requested schema, with no extra prose."
)

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.S | re.I)
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", flags=re.S | re.I)


def extract_json_object(text: str) -> Dict[str, Any]:
    """Strip <think> blocks and markdown fences, then extract the first valid JSON object."""
    cleaned = _THINK_RE.sub("", text or "").strip()
    if not cleaned:
        return {}
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    m = _FENCE_RE.search(cleaned)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return {}


def _compact_state_for_slm(state: StatePacket) -> Dict[str, Any]:
    """Strip duplicate full file blobs so 4B/9B SLMs get dense, high-signal context (<1500 tok)."""
    task_compact = {k: v for k, v in state.task.items() if k != "baseline_payload"}
    frontier_compact = [
        {
            "id": item.get("id"),
            "reward": item.get("reward"),
            "metrics": item.get("metrics"),
        }
        for item in (state.pareto_frontier or [])[:4]
    ]
    recent_compact = [
        {
            "candidate_id": r.get("candidate_id"),
            "verdict": r.get("verdict"),
            "reward": r.get("reward"),
            "delta_vs_baseline": r.get("delta_vs_baseline"),
        }
        for r in (state.recent_runs or [])[-5:]
    ]
    anchor_payload = dict(state.anchor_payload or {})
    allowed_knobs = set(state.task.get("allowed_knobs") or [])
    if state.task.get("artifact_kind") == ARTIFACT_PARAM_S1 and allowed_knobs:
        tunable_anchor = {k: v for k, v in anchor_payload.items() if k in allowed_knobs}
        frozen_context = {k: v for k, v in anchor_payload.items() if k not in allowed_knobs}
    else:
        tunable_anchor = anchor_payload
        frozen_context = {}
    return {
        "round_idx": state.round_idx,
        "task": task_compact,
        "hardware": state.hardware,
        "anchor_id": state.anchor_id,
        "anchor_metrics": state.anchor_metrics,
        "tunable_anchor_payload": tunable_anchor,
        "frozen_immutable_fields": frozen_context,
        "pareto_frontier": frontier_compact,
        "recent_runs": recent_compact,
        "active_lessons": (state.active_lessons or [])[-5:],
        "hard_guardrails": state.hard_guardrails,
        "experience": state.experience,
    }


def build_steer_messages(state: StatePacket) -> Tuple[str, str]:
    compact = _compact_state_for_slm(state)
    user = (
        "Task: Perform Hook 1 (STEER) as a Training-Free Infra-LoRA to guide the large coding agent.\n"
        "Requirements:\n"
        "1. Inspect EVERY tunable constant/knob in `experience.anchor_profile` and `experience.anchor_diff_vs_baseline`.\n"
        "   Explicitly check whether any STILL-UNCHANGED baseline tunable (e.g., concurrency/session cap, overlap ratio, "
        "batch/block size, eviction/offload threshold) is causing queueing, bandwidth, or VRAM bottlenecks.\n"
        "2. Optimize the EXACT multi-objective `experience.reward_formula` (70% primary metric + 30% secondary metrics).\n"
        "   Do NOT leave huge primary-metric gains on the table (e.g. queueing from low concurrency), AND do NOT blow up "
        "VRAM when intelligent offloading/thresholding can achieve low latency AND low VRAM simultaneously.\n"
        "3. Learn contrastively from `experience.best_verified` vs `experience.contrast_lower_or_failed` and `active_lessons`.\n"
        "   If `experience.hero_recombination_pair` is present, explicitly recombine Parent A's latency/primary win with "
        "Parent B's VRAM/secondary win to Pareto-dominate both.\n"
        "4. Follow `experience.candidate_slot_directive` if present so candidates explore complementary directions "
        "without repeating already-tested configurations.\n"
        "5. PARETO GAP & DEDUP DISCIPLINE: Inspect `experience.pareto_axis_gaps` — if any secondary axis "
        "(e.g., VRAM peak, SLO dollars/$, or TTFT) still has <3% gain, explicitly improve that untouched axis "
        "while preserving primary-metric gains. NEVER repeat any knob/constant delta already listed in "
        "`experience.already_tried_deltas`.\n"
        "6. Respect every item in `hard_guardrails` (strict lossless / whitelist / VRAM budget).\n"
        "7. FROZEN FIELD GUARD: For `param_s1`, ONLY propose knobs listed in `task.allowed_knobs`! "
        "NEVER propose changing fixed baseline fields outside `task.allowed_knobs` "
        "(e.g., `scheduling_policy`, `max_model_len`, `kv_cache_dtype`).\n\n"
        f"StatePacket JSON:\n{json.dumps(compact, ensure_ascii=False, indent=2)}\n\n"
        "Return JSON with exact keys:\n"
        "{\n"
        '  "bottleneck_diagnosis": "concrete quantitative diagnosis naming every active bottleneck",\n'
        '  "roofline_note": "hardware / bandwidth / concurrency / VRAM math",\n'
        '  "residual_hypothesis": "specific actionable change vs anchor_payload to strictly beat current best",\n'
        '  "proposed_delta": {"knob_or_constant_name": "concrete_target_value_or_rule"},\n'
        '  "hard_guardrails": ["string"],\n'
        '  "edit_scope": ["knob_or_file"],\n'
        '  "expected_delta": {"e2e_p99_pct": -30.0, "vram_peak_gb_pct": 10.0},\n'
        '  "recommended_executor": "auto | codex | agy",\n'
        '  "confidence": 0.8\n'
        "}"
    )
    return SYSTEM_PROMPT_INFRA_LORA, user


def build_critique_messages(
    state: StatePacket,
    adapter_packet: InfraAdapterPacket,
    candidate: CandidateArtifact,
    gate_result: GateResult,
) -> Tuple[str, str]:
    artifact_kind = str(state.task.get("artifact_kind", ARTIFACT_PARAM_S1))
    base_payload = state.task.get("baseline_payload") or state.anchor_payload
    cand_diff = diff_tunables(candidate.payload, base_payload, artifact_kind)
    best_frontier = None
    if state.pareto_frontier:
        bf = state.pareto_frontier[0]
        best_frontier = {"id": bf.get("id"), "reward": bf.get("reward"), "metrics": bf.get("metrics")}

    task_compact = {k: v for k, v in state.task.items() if k != "baseline_payload"}
    payload = {
        "task": task_compact,
        "hardware": state.hardware,
        "reward_formula": (state.experience or {}).get("reward_formula", {}),
        "best_frontier_to_beat": best_frontier,
        "hard_guardrails": list(dict.fromkeys(state.hard_guardrails + adapter_packet.hard_guardrails)),
        "steer_packet": {
            "bottleneck_diagnosis": adapter_packet.bottleneck_diagnosis,
            "residual_hypothesis": adapter_packet.residual_hypothesis,
            "proposed_delta": adapter_packet.proposed_delta,
        },
        "candidate": candidate.to_dict(),
        "candidate_diff_vs_baseline": cand_diff,
        "static_gate": gate_result.to_dict(),
    }
    user = (
        "Task: Perform Hook 2 (COMPARATIVE CRITIQUE) BEFORE burning hardware verification time.\n"
        "You must critically audit the candidate against `steer_packet`, `candidate_diff_vs_baseline`, "
        "`hard_guardrails`, and `best_frontier_to_beat`.\n"
        "Strict Revision Rules (MUST return verdict='revise' with exact line/constant fix when ANY applies):\n"
        "1. `static_gate.passed` is False, or candidate violates any strict lossless / whitelist / VRAM guardrail.\n"
        "2. Candidate ignored an ALLOWED knob/constant change requested in `steer_packet.proposed_delta` "
        "(check `candidate_diff_vs_baseline.unchanged_baseline_tunables`! NEVER demand changes to frozen fields "
        "outside `task.allowed_knobs` such as `scheduling_policy`, `max_model_len`, or `kv_cache_dtype`).\n"
        "3. Candidate leaves an obvious primary bottleneck untouched (e.g., concurrency cap still below active workload "
        "sessions) OR aggressively keeps everything in GPU VRAM without offloading/bounds (risking huge VRAM regression).\n"
        "4. Candidate looks strictly weaker than `best_frontier_to_beat` without offering a meaningful Pareto trade-off.\n"
        "Only return verdict='pass' if the candidate cleanly addresses the bottlenecks and is likely to beat or "
        "Pareto-improve `best_frontier_to_beat`.\n\n"
        f"Input JSON:\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
        "Return JSON with exact keys:\n"
        "{\n"
        '  "verdict": "pass | revise | reject",\n'
        '  "win_prob": 0.72,\n'
        '  "predicted_delta": {"e2e_p99_pct": -25.0, "vram_peak_gb_pct": 10.0},\n'
        '  "risk_flags": ["string"],\n'
        '  "feedback": "concrete physical/infra reason or exact constant/code revision instruction"\n'
        "}"
    )
    return SYSTEM_PROMPT_INFRA_LORA, user


def build_distill_messages(
    state: StatePacket,
    adapter_packet: InfraAdapterPacket,
    candidate: CandidateArtifact,
    critique: CritiqueDecision,
    verify_result: VerifyResult,
) -> Tuple[str, str]:
    artifact_kind = str(state.task.get("artifact_kind", ARTIFACT_PARAM_S1))
    base_payload = state.task.get("baseline_payload") or state.anchor_payload
    cand_diff = diff_tunables(candidate.payload, base_payload, artifact_kind)
    payload = {
        "workload": state.task.get("workload"),
        "steer_hypothesis": adapter_packet.residual_hypothesis,
        "expected_delta": adapter_packet.expected_delta,
        "changed_vs_unchanged_tunables": cand_diff,
        "critique": critique.to_dict(),
        "verify_result": verify_result.to_dict(),
    }
    user = (
        "Task: Perform Hook 3 (DISTILL) after hardware verification.\n"
        "Compare expected vs actual telemetry and distill ONE concrete numeric cause-and-effect InfraLesson "
        "(naming exact constants/knobs that helped or hurt primary latency and VRAM, plus any untouched tunable still limiting performance).\n\n"
        f"Evidence JSON:\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
        "Return JSON with exact keys:\n"
        "{\n"
        '  "kind": "confirmed_gain | refuted_hypothesis | hard_guardrail | prediction_error | failure_mode",\n'
        '  "condition": "when this rule applies",\n'
        '  "rule": "concise quantitative actionable infra rule",\n'
        '  "confidence": 0.85\n'
        "}"
    )
    return SYSTEM_PROMPT_INFRA_LORA, user
