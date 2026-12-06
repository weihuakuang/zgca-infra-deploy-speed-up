"""Prompt & JSON Schema builders for Codex CLI and AGY CLI executors."""
from __future__ import annotations

import json
from typing import Any, Dict, Optional

from evoinfra.contracts import (
    ARTIFACT_PARAM_S1,
    CandidateArtifact,
    InfraAdapterPacket,
    StatePacket,
)


def candidate_output_schema(artifact_kind: str) -> Dict[str, Any]:
    """OpenAI-strict JSON Schema enforced via `codex exec --output-schema` or `agy --json-schema`."""
    if artifact_kind == ARTIFACT_PARAM_S1:
        s1_props = {
            "block_size": {"type": ["integer", "null"]},
            "max_num_seqs": {"type": ["integer", "null"]},
            "max_num_batched_tokens": {"type": ["integer", "null"]},
            "gpu_memory_utilization": {"type": ["number", "null"]},
            "enable_prefix_caching": {"type": ["boolean", "null"]},
            "kv_offloading_size_gib": {"type": ["number", "null"]},
            "max_model_len": {"type": ["integer", "null"]},
            "scheduling_policy": {"type": ["string", "null"]},
            "kv_cache_dtype": {"type": ["string", "null"]},
        }
        return {
            "type": "object",
            "additionalProperties": False,
            "required": ["rationale", "payload"],
            "properties": {
                "rationale": {"type": "string"},
                "payload": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": list(s1_props.keys()),
                    "properties": s1_props,
                },
            },
        }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["rationale", "payload"],
        "properties": {
            "rationale": {"type": "string"},
            "payload": {
                "type": "object",
                "additionalProperties": False,
                "required": ["summary", "files"],
                "properties": {
                    "summary": {"type": "string"},
                    "files": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["path", "content"],
                            "properties": {
                                "path": {"type": "string"},
                                "content": {"type": "string"},
                            },
                        },
                    },
                },
            },
        },
    }


def build_executor_prompt(
    state: StatePacket,
    adapter_packet: InfraAdapterPacket,
    revision: int = 0,
    critique_feedback: str = "",
    previous_candidate: Optional[CandidateArtifact] = None,
) -> str:
    """Assemble the execution prompt injecting Infra-LoRA steering (or raw state if null)."""
    task_compact = {k: v for k, v in state.task.items() if k != "baseline_payload"}
    sections = [
        "You are executing one optimization step inside EvoInfra.",
        f"Artifact kind: {state.task.get('artifact_kind')}",
        f"Task: {json.dumps(task_compact, ensure_ascii=False)}",
        f"Hardware: {json.dumps(state.hardware, ensure_ascii=False)}",
        f"Anchor ({state.anchor_id}): {json.dumps(state.anchor_payload, ensure_ascii=False)}",
    ]

    if adapter_packet.adapter_name != "null" and (
        adapter_packet.bottleneck_diagnosis or adapter_packet.residual_hypothesis or adapter_packet.hard_guardrails
    ):
        sections.append(
            "=== INFRA-LORA ADAPTER STEERING (from local Qwen3.5 SLM) ===\n"
            + json.dumps(
                {
                    "bottleneck_diagnosis": adapter_packet.bottleneck_diagnosis,
                    "roofline_note": adapter_packet.roofline_note,
                    "residual_hypothesis": adapter_packet.residual_hypothesis,
                    "proposed_delta": adapter_packet.proposed_delta,
                    "hard_guardrails": adapter_packet.hard_guardrails,
                    "edit_scope": adapter_packet.edit_scope,
                    "expected_delta": adapter_packet.expected_delta,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    elif state.recent_runs:
        sections.append(
            "=== RECENT RUN HISTORY ===\n"
            + json.dumps(state.recent_runs[-6:], ensure_ascii=False, indent=2)
        )

    if revision > 0 and critique_feedback:
        sections.append(
            f"=== CRITIQUE REVISION #{revision} (0-GPU FAST RETRY) ===\n"
            f"Previous candidate: {json.dumps(previous_candidate.payload if previous_candidate else {}, ensure_ascii=False)}\n"
            f"Infra-LoRA Critic feedback: {critique_feedback}\n"
            "Fix EVERY issue raised above before returning the revised JSON."
        )

    sections.append(
        "Important: Do NOT run shell commands or modify files on disk; synthesize the complete candidate directly from the context above. "
        "When INFRA-LORA ADAPTER STEERING specifies concrete allowed knob values in `proposed_delta`, follow them faithfully "
        "(do NOT clamp `max_num_seqs` down to worst-case 0%-prefix-sharing KV estimates on high-prefix-hit workloads). "
        "For patch_s2, return complete, syntactically valid Python file content inside payload.files=[{\"path\": \"...\", \"content\": \"...\"}] "
        "touching ONLY whitelisted paths. If the anchor file contains `# EVOLVE-BLOCK-START` and `# EVOLVE-BLOCK-END`, "
        "you MUST preserve every single line outside those markers byte-for-byte identically and ONLY modify code inside the EVOLVE-BLOCK. "
        "Return ONLY a JSON object with keys {\"rationale\": \"...\", \"payload\": {...}} matching the enforced JSON Schema."
    )
    return "\n\n".join(sections)
