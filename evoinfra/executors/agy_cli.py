"""Antigravity (`agy`) CLI Large Executor (`agy -p --output-format json --json-schema`)."""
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


class AGYCLIExecutor:
    """Runs `agy -p` non-interactively with JSON Schema output enforcement."""

    name: str = "agy"

    def __init__(self, cfg: LargeExecutorConfig) -> None:
        self.cfg = cfg
        self.binary = cfg.binary or "agy"
        self.model_name = cfg.model or "auto"

    def build_command(self, prompt: str, schema_path: Path) -> List[str]:
        mode = self.cfg.sandbox if self.cfg.sandbox in ("plan", "accept-edits", "auto") else "plan"
        cmd = [
            self.binary,
            "-p",
            prompt,
            "--output-format",
            "json",
            "--json-schema",
            str(schema_path),
            "--mode",
            mode,
            "--print-timeout",
            f"{int(self.cfg.timeout_s)}s",
            "--disable-slash-commands",
        ]
        if self.cfg.model and self.cfg.model != "auto":
            cmd.extend(["--model", self.cfg.model])
        if self.cfg.effort:
            cmd.extend(["--effort", self.cfg.effort])
        if self.cfg.extra_args:
            cmd.extend(self.cfg.extra_args)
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
        stdout = ""
        err_msg = ""

        with tempfile.TemporaryDirectory(prefix="evoinfra_agy_") as td:
            schema_path = Path(td) / "schema.json"
            schema_path.write_text(
                json.dumps(candidate_output_schema(artifact_kind), indent=2),
                encoding="utf-8",
            )
            cmd = self.build_command(prompt, schema_path)
            for attempt in range(2):
                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=str(Path(self.cfg.workdir).resolve()),
                        text=True,
                        capture_output=True,
                        timeout=self.cfg.timeout_s + 15.0,
                        check=False,
                    )
                    stdout = proc.stdout or ""
                    if stdout.strip():
                        err_msg = ""
                        break
                    if proc.returncode != 0:
                        err_msg = (proc.stderr or "")[-500:]
                except (OSError, subprocess.TimeoutExpired) as exc:
                    err_msg = str(exc)
                if attempt == 0:
                    time.sleep(2.0)

        dt = time.monotonic() - t0
        envelope = extract_json_object(stdout)
        # agy --output-format json --json-schema provides parsed `structured_output` directly
        inner_raw = (
            envelope.get("structured_output")
            or envelope.get("result")
            or envelope.get("response")
            or envelope.get("text")
        )
        if isinstance(inner_raw, str):
            parsed = extract_json_object(inner_raw)
        elif isinstance(inner_raw, dict):
            parsed = inner_raw
        else:
            parsed = envelope

        usage = envelope.get("usage") if isinstance(envelope.get("usage"), dict) else {}
        prompt_toks = int(usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0)
        comp_toks = int(usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0)

        payload = parsed.get("payload") if isinstance(parsed.get("payload"), dict) else {}
        if artifact_kind == ARTIFACT_PARAM_S1 and payload:
            merged = dict(state.anchor_payload)
            merged.update({k: v for k, v in payload.items() if v is not None})
            payload = merged
        elif isinstance(payload.get("files"), list):
            files_map: Dict[str, str] = {}
            for item in payload["files"]:
                if isinstance(item, dict) and item.get("path"):
                    files_map[str(item["path"])] = str(item.get("content", ""))
            payload = dict(payload)
            payload["files"] = files_map

        rationale = str(parsed.get("rationale", "")) or (f"agy_error: {err_msg}" if err_msg else "")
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
