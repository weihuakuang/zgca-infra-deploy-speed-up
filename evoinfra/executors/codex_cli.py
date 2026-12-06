"""Codex CLI Large Executor (`codex exec --output-schema --json`)."""
from __future__ import annotations

import json
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from evoinfra.adapters.prompts import extract_json_object
from evoinfra.config import LargeExecutorConfig
from evoinfra.contracts import (
    ARTIFACT_PARAM_S1,
    CandidateArtifact,
    CostEntry,
    InfraAdapterPacket,
    StatePacket,
)
from evoinfra.executors.prompts import build_executor_prompt, candidate_output_schema


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_codex_jsonl_usage(stdout: str) -> Tuple[int, int]:
    """Extract cumulative input/output token counts from `codex exec --json` JSONL events."""
    prompt_toks = 0
    comp_toks = 0
    for line in (stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            continue
        usage = evt.get("usage")
        if isinstance(usage, dict):
            prompt_toks += int(usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0)
            comp_toks += int(usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0)
    return prompt_toks, comp_toks


def _extract_codex_jsonl_message(stdout: str) -> str:
    """Fallback: extract the last assistant text from `codex exec --json` JSONL events."""
    last_text = ""
    for line in (stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            continue
        item = evt.get("item") if isinstance(evt.get("item"), dict) else None
        if item and item.get("type") in ("agent_message", "message"):
            text = item.get("text") or item.get("content")
            if isinstance(text, str) and text.strip():
                last_text = text
    return last_text


def _extract_codex_error(stdout: str, stderr: str, returncode: int) -> str:
    """Surface actionable Codex errors instead of leading plugin WARN lines."""
    json_errors: List[str] = []
    for line in (stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            continue
        etype = str(evt.get("type", ""))
        if etype in ("error", "turn.failed") or evt.get("error"):
            msg = evt.get("message") or evt.get("error") or evt
            json_errors.append(str(msg))
    if json_errors:
        return " | ".join(json_errors)[-500:]

    stderr_lines = [
        ln.strip()
        for ln in (stderr or "").splitlines()
        if ln.strip() and " WARN " not in ln
    ]
    if stderr_lines:
        return "\n".join(stderr_lines)[-500:]
    fallback = (stderr or stdout or f"codex exited with code {returncode}").strip()
    return fallback[-500:]


class CodexCLIExecutor:
    """Runs `codex exec` non-interactively with strict JSON Schema enforcement."""

    name: str = "codex"

    def __init__(self, cfg: LargeExecutorConfig) -> None:
        self.cfg = cfg
        self.binary = cfg.binary or "codex"
        self.model_name = cfg.model or "auto"

    def build_command(
        self,
        schema_path: Path,
        out_path: Path,
    ) -> List[str]:
        cmd = [
            self.binary,
            "exec",
            "--ephemeral",
            "--skip-git-repo-check",
            "--json",
            "--output-schema",
            str(schema_path),
            "-o",
            str(out_path),
            "-C",
            str(Path(self.cfg.workdir).resolve()),
            "-s",
            self.cfg.sandbox or "read-only",
        ]
        if self.cfg.model and self.cfg.model != "auto":
            cmd.extend(["-m", self.cfg.model])
        if self.cfg.use_worktree:
            cmd.append("--worktree")
        if self.cfg.extra_args:
            cmd.extend(self.cfg.extra_args)
        cmd.append("-")  # read prompt from stdin
        return cmd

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
        prompt = build_executor_prompt(
            state,
            adapter_packet,
            revision=revision,
            critique_feedback=critique_feedback,
            previous_candidate=previous_candidate,
        )
        t0 = time.monotonic()
        raw_message = ""
        stdout = ""
        err_msg = ""

        with tempfile.TemporaryDirectory(prefix="evoinfra_codex_") as td:
            schema_path = Path(td) / "schema.json"
            out_path = Path(td) / "last_message.json"
            schema_path.write_text(
                json.dumps(candidate_output_schema(artifact_kind), indent=2),
                encoding="utf-8",
            )
            cmd = self.build_command(schema_path, out_path)
            total_prompt_toks = 0
            total_comp_toks = 0
            for attempt in range(3):
                try:
                    proc = subprocess.run(
                        cmd,
                        input=prompt,
                        text=True,
                        capture_output=True,
                        timeout=self.cfg.timeout_s,
                        check=False,
                    )
                    stdout = proc.stdout or ""
                    pt, ct = _parse_codex_jsonl_usage(stdout)
                    total_prompt_toks += pt
                    total_comp_toks += ct
                    if out_path.exists():
                        raw_message = out_path.read_text(encoding="utf-8")
                    if not raw_message.strip():
                        raw_message = _extract_codex_jsonl_message(stdout)
                    if raw_message.strip():
                        err_msg = ""
                        break
                    err_msg = _extract_codex_error(stdout, proc.stderr or "", proc.returncode)
                except (OSError, subprocess.TimeoutExpired) as exc:
                    err_msg = str(exc)
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))

        dt = time.monotonic() - t0
        prompt_toks, comp_toks = total_prompt_toks, total_comp_toks
        parsed = extract_json_object(raw_message)
        payload = parsed.get("payload") if isinstance(parsed.get("payload"), dict) else {}
        if artifact_kind == ARTIFACT_PARAM_S1 and payload:
            merged = dict(state.anchor_payload)
            merged.update({k: v for k, v in payload.items() if v is not None})
            payload = merged
        elif isinstance(payload.get("files"), list):
            # Normalize OpenAI-strict [{path, content}] array into canonical {path: content} dict
            files_map: Dict[str, str] = {}
            for item in payload["files"]:
                if isinstance(item, dict) and item.get("path"):
                    files_map[str(item["path"])] = str(item.get("content", ""))
            payload = dict(payload)
            payload["files"] = files_map

        rationale = str(parsed.get("rationale", "")) or (f"codex_error: {err_msg}" if err_msg else "")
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
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            wall_time_s=round(dt, 4),
            usd_estimate=round((prompt_toks * 2.5 + comp_toks * 10.0) / 1_000_000, 6),
            ts=_utc_now(),
        )
        return cand, cost
