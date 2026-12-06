"""OpenAI-compatible HTTP Infra-LoRA adapter for locally hosted Qwen3.5-4B / 9B.

Works with vLLM (`vllm serve`), SGLang, Ollama (`/v1`), llama-server, or mlx_lm.server
using only Python's standard library.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

from evoinfra.adapters.prompts import (
    build_critique_messages,
    build_distill_messages,
    build_steer_messages,
    extract_json_object,
)
from evoinfra.config import SmallModelConfig
from evoinfra.contracts import (
    CRITIQUE_PASS,
    CRITIQUE_REJECT,
    CRITIQUE_REVISE,
    LESSON_CONFIRMED_GAIN,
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


_S1_KNOB_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "block_size": {"type": "integer", "enum": [16, 32, 64, 128]},
    "max_num_seqs": {"type": "integer", "enum": [8, 16, 24, 32, 48, 64, 96, 128]},
    "max_num_batched_tokens": {"type": "integer", "enum": [4096, 8192, 16384, 32768, 65536]},
    "gpu_memory_utilization": {"type": "number", "enum": [0.75, 0.78, 0.80, 0.82, 0.85, 0.88, 0.90]},
    "enable_prefix_caching": {"type": "boolean"},
    "enable_chunked_prefill": {"type": "boolean"},
    "enable_expert_parallel": {"type": "boolean"},
    "kv_offloading_size_gib": {"type": "number", "enum": [0.0, 8.0, 16.0]},
    "tensor_parallel_size": {"type": "integer", "enum": [1, 2, 4, 8]},
    "pipeline_parallel_size": {"type": "integer", "enum": [1, 2, 4]},
    "data_parallel_size": {"type": "integer", "enum": [1, 2, 4]},
}


def build_steer_json_schema(state: StatePacket) -> Dict[str, Any]:
    """Dynamically bind Typed Action DSL JSON Schema to the task's legal knobs/whitelist."""
    artifact_kind = str(state.task.get("artifact_kind") or "param_s1")
    allowed_knobs = [str(k) for k in (state.task.get("allowed_knobs") or [])]
    whitelist_paths = [str(p) for p in (state.task.get("whitelist_paths") or [])]
    workload = str(state.task.get("workload") or "")
    require_strict = bool(state.task.get("require_strict_lossless", True))

    scope_enum = allowed_knobs if artifact_kind == "param_s1" and allowed_knobs else whitelist_paths
    edit_scope_items: Dict[str, Any] = {"type": "string"}
    if scope_enum:
        edit_scope_items["enum"] = scope_enum

    if artifact_kind == "param_s1" and allowed_knobs:
        delta_props: Dict[str, Any] = {}
        for knob in allowed_knobs:
            spec = dict(_S1_KNOB_SCHEMAS.get(knob, {"type": ["number", "integer", "boolean", "string"]}))
            if knob == "max_num_batched_tokens" and require_strict and not workload.startswith("vianet_1m"):
                spec = {"type": "integer", "enum": [4096, 8192]}
            delta_props[knob] = spec
        proposed_delta_schema: Dict[str, Any] = {
            "type": "object",
            "properties": delta_props,
            "additionalProperties": False,
        }
    else:
        proposed_delta_schema = {"type": "object"}

    return {
        "type": "object",
        "properties": {
            "bottleneck_type": {
                "type": "string",
                "enum": [
                    "kv_capacity",
                    "prefill_compute",
                    "decode_bw",
                    "pcie_offload",
                    "scheduler_queue",
                    "strict_boundary",
                ],
            },
            "bottleneck_diagnosis": {"type": "string"},
            "roofline_note": {"type": "string"},
            "residual_hypothesis": {"type": "string"},
            "proposed_delta": proposed_delta_schema,
            "hard_guardrails": {"type": "array", "items": {"type": "string"}},
            "edit_scope": {"type": "array", "items": edit_scope_items},
            "recommended_executor": {
                "type": "string",
                "enum": ["direct_apply", "codex", "agy", "auto"],
            },
            "confidence": {"type": "number"},
        },
        "required": [
            "bottleneck_type",
            "bottleneck_diagnosis",
            "residual_hypothesis",
            "proposed_delta",
            "hard_guardrails",
            "edit_scope",
            "recommended_executor",
            "confidence",
        ],
        "additionalProperties": False,
    }


def build_critique_json_schema() -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": [CRITIQUE_PASS, CRITIQUE_REVISE, CRITIQUE_REJECT]},
            "win_prob": {"type": "number"},
            "risk_flags": {"type": "array", "items": {"type": "string"}},
            "feedback": {"type": "string"},
        },
        "required": ["verdict", "win_prob", "risk_flags", "feedback"],
        "additionalProperties": False,
    }


def build_distill_json_schema() -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": ["confirmed_gain", "failure_mode", "guardrail", "refuted"]},
            "condition": {"type": "string"},
            "rule": {"type": "string"},
            "confidence": {"type": "number"},
        },
        "required": ["kind", "condition", "rule", "confidence"],
        "additionalProperties": False,
    }


class SLMHttpAdapter:
    """Calls a local Qwen3.5-4B / 9B OpenAI-compatible server for Steer / Critique / Distill."""

    name: str = "slm_http"

    def __init__(self, cfg: SmallModelConfig) -> None:
        self.cfg = cfg
        self.model_name = cfg.model
        self.generation = cfg.generation

    def _chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        role: str,
        round_id: str,
        candidate_id: str = "",
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], str, CostEntry]:
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        api_key = os.environ.get(self.cfg.api_key_env, "EMPTY")
        body: Dict[str, Any] = {
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
        }
        if getattr(self.cfg, "disable_thinking", True):
            body["chat_template_kwargs"] = {"enable_thinking": False}
        use_guided = bool(getattr(self.cfg, "use_guided_json", True)) and bool(json_schema)
        if use_guided:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": f"evodeploy_{role}", "strict": True, "schema": json_schema},
            }

        def _post(payload_body: Dict[str, Any]) -> Dict[str, Any]:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload_body).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))

        t0 = time.monotonic()
        raw_content = ""
        prompt_toks = 0
        comp_toks = 0
        try:
            try:
                data = _post(body)
            except urllib.error.HTTPError as exc:
                if use_guided and exc.code in (400, 422):
                    # Graceful fallback for servers that do not support json_schema response_format
                    body.pop("response_format", None)
                    data = _post(body)
                else:
                    raise
            choices = data.get("choices") or []
            if choices:
                msg = choices[0].get("message") or {}
                raw_content = (msg.get("content") or "") or (msg.get("reasoning_content") or "")
            usage = data.get("usage") or {}
            prompt_toks = int(usage.get("prompt_tokens", 0) or 0)
            comp_toks = int(usage.get("completion_tokens", 0) or 0)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raw_content = json.dumps({"error": str(exc)})
        dt = time.monotonic() - t0
        parsed = extract_json_object(raw_content)
        cost = CostEntry(
            round_id=round_id,
            candidate_id=candidate_id,
            role=role,
            backend=self.name,
            model=self.model_name,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            wall_time_s=round(dt, 4),
            gpu_seconds=round(dt, 4),
            usd_estimate=0.0,  # local SLM inference
            ts=_utc_now(),
        )
        return parsed, raw_content, cost

    def steer(self, state: StatePacket) -> Tuple[InfraAdapterPacket, CostEntry]:
        round_id = f"r{state.round_idx:03d}"
        sys_p, user_p = build_steer_messages(state)
        parsed, raw, cost = self._chat_json(
            sys_p,
            user_p,
            role="slm_steer",
            round_id=round_id,
            json_schema=build_steer_json_schema(state),
        )
        raw_delta = parsed.get("proposed_delta") if isinstance(parsed.get("proposed_delta"), dict) else {}
        allowed_knobs = set(state.task.get("allowed_knobs") or [])
        if state.task.get("artifact_kind") == "param_s1" and allowed_knobs:
            raw_delta = {k: v for k, v in raw_delta.items() if k in allowed_knobs}

        pkt = InfraAdapterPacket(
            packet_id=f"pkt_{round_id}_g{self.generation}",
            adapter_name=self.name,
            adapter_model=self.model_name,
            generation=self.generation,
            bottleneck_diagnosis=str(parsed.get("bottleneck_diagnosis", "")),
            roofline_note=str(parsed.get("roofline_note", "")),
            anchor_id=state.anchor_id,
            residual_hypothesis=str(parsed.get("residual_hypothesis", "")),
            proposed_delta=raw_delta,
            hard_guardrails=[str(x) for x in (parsed.get("hard_guardrails") or [])],
            edit_scope=[str(x) for x in (parsed.get("edit_scope") or [])],
            expected_delta=parsed.get("expected_delta") if isinstance(parsed.get("expected_delta"), dict) else {},
            recommended_executor=str(parsed.get("recommended_executor", "auto")),
            confidence=float(parsed.get("confidence", 0.5) or 0.5),
            raw_response=raw,
        )
        return pkt, cost

    def critique(
        self,
        state: StatePacket,
        adapter_packet: InfraAdapterPacket,
        candidate: CandidateArtifact,
        gate_result: GateResult,
    ) -> Tuple[CritiqueDecision, CostEntry]:
        sys_p, user_p = build_critique_messages(state, adapter_packet, candidate, gate_result)
        parsed, raw, cost = self._chat_json(
            sys_p,
            user_p,
            role="slm_critique",
            round_id=candidate.round_id,
            candidate_id=candidate.candidate_id,
            json_schema=build_critique_json_schema(),
        )
        verdict = str(parsed.get("verdict", CRITIQUE_PASS)).lower()
        if verdict not in (CRITIQUE_PASS, CRITIQUE_REVISE, CRITIQUE_REJECT):
            verdict = CRITIQUE_PASS
        win_prob = float(parsed.get("win_prob", 0.5) or 0.5)
        if verdict == CRITIQUE_PASS and win_prob < self.cfg.critique_min_win_prob:
            verdict = CRITIQUE_REVISE
        decision = CritiqueDecision(
            verdict=verdict,
            win_prob=win_prob,
            predicted_delta=parsed.get("predicted_delta") if isinstance(parsed.get("predicted_delta"), dict) else {},
            risk_flags=[str(x) for x in (parsed.get("risk_flags") or [])],
            feedback=str(parsed.get("feedback", "")),
            raw_response=raw,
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
        sys_p, user_p = build_distill_messages(state, adapter_packet, candidate, critique, verify_result)
        parsed, _, cost = self._chat_json(
            sys_p,
            user_p,
            role="slm_distill",
            round_id=candidate.round_id,
            candidate_id=candidate.candidate_id,
            json_schema=build_distill_json_schema(),
        )
        if not parsed or "rule" not in parsed:
            return None, cost
        lesson = InfraLesson(
            lesson_id=f"les_{candidate.round_id}_{candidate.candidate_id}",
            round_id=candidate.round_id,
            candidate_id=candidate.candidate_id,
            kind=str(parsed.get("kind", LESSON_CONFIRMED_GAIN)),
            condition=str(parsed.get("condition", state.task.get("workload", ""))),
            rule=str(parsed.get("rule", "")),
            confidence=float(parsed.get("confidence", 0.6) or 0.6),
            evidence=[verify_result.run_id],
            ts=_utc_now(),
        )
        return lesson, cost
