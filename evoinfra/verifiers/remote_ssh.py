"""Remote SSH Two-Stage Verifier dispatching GPU1 jobs to a configured GPU server (e.g., 54153)."""
from __future__ import annotations

import json
import shlex
import subprocess
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from evoinfra.config import ServerConfig, VerifierConfig, default_server_54153
from evoinfra.contracts import (
    VERDICT_EXEC_FAIL,
    CandidateArtifact,
    CostEntry,
    HardwareProfile,
    TaskSpec,
    VerifyResult,
)
from evoinfra.verifiers.remote_worker import RESULT_BEGIN, RESULT_END


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_framed_result(stdout: str) -> Optional[Dict[str, Any]]:
    start = stdout.rfind(RESULT_BEGIN)
    if start == -1:
        return None
    end = stdout.find(RESULT_END, start)
    if end == -1:
        return None
    blob = stdout[start + len(RESULT_BEGIN) : end].strip()
    try:
        data = json.loads(blob)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


class RemoteSSHVerifier:
    """Runs real GPU verification on a remote server (e.g., 54153 GPU1) while orchestrator + Codex/AGY run locally."""

    name: str = "remote_ssh"

    def __init__(self, cfg: VerifierConfig, server: Optional[ServerConfig] = None) -> None:
        self.cfg = cfg
        self.server = server if (server and server.ssh_host) else default_server_54153()

    def build_ssh_command(self) -> List[str]:
        srv = self.server
        cmd = [
            "ssh",
            "-p",
            str(srv.ssh_port),
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=15",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=6",
        ]
        if srv.ssh_key:
            cmd.extend(["-i", srv.ssh_key])
        target = f"{srv.ssh_user}@{srv.ssh_host}"
        py_bin = srv.remote_vllm_py or "python3"
        parts = ["set -e"]
        if srv.remote_env_script:
            parts.append(f"source {shlex.quote(srv.remote_env_script)}")
        if srv.remote_code_dir:
            parts.append(f"cd {shlex.quote(srv.remote_code_dir)}")
        parts.append(f"PYTHONDONTWRITEBYTECODE=1 {shlex.quote(py_bin)} -m evoinfra.verifiers.remote_worker")
        remote_shell = " && ".join(parts)
        cmd.extend([target, remote_shell])
        return cmd

    def _remote_verifier_config(self, candidate: CandidateArtifact) -> Dict[str, Any]:
        srv = self.server
        remote_backend = "worktree_s2" if candidate.kind == "patch_s2" else "autotune_bridge"
        return {
            "backend": remote_backend,
            "gpu": srv.verifier_gpu,
            "gpu_count": self.cfg.gpu_count,
            "cuda_visible_devices": str(srv.verifier_gpu),
            "port": self.cfg.port or srv.verifier_port,
            "model_path": self.cfg.model_path or srv.target_model_path,
            "vllm_bin": self.cfg.vllm_bin if self.cfg.vllm_bin != "vllm" else srv.remote_vllm_bin,
            "root_dir": self.cfg.root_dir if self.cfg.root_dir != "." else srv.remote_root,
            "repo_dir": srv.remote_code_dir or ".",
            "worktree_root": self.cfg.worktree_root or f"{srv.remote_root}/tmp/s2_worktrees",
            "stage1_cmd": self.cfg.stage1_cmd,
            "stage2_cmd": self.cfg.stage2_cmd,
            "stage1_smoke_limit": self.cfg.stage1_smoke_limit,
            "stage2_full_limit": self.cfg.stage2_full_limit,
            "run_strict_lossless": self.cfg.run_strict_lossless,
            "stage1_timeout_s": self.cfg.stage1_timeout_s,
            "stage2_timeout_s": self.cfg.stage2_timeout_s,
            "smoke_max_regression_pct": self.cfg.smoke_max_regression_pct,
        }

    def verify(
        self,
        candidate: CandidateArtifact,
        task: TaskSpec,
        hardware: HardwareProfile,
    ) -> Tuple[VerifyResult, CostEntry]:
        job = {
            "candidate": candidate.to_dict(),
            "task": task.to_dict(),
            "hardware": hardware.to_dict(),
            "verifier_config": self._remote_verifier_config(candidate),
        }
        cmd = self.build_ssh_command()
        t0 = time.monotonic()
        err = ""
        for attempt in range(2):
            try:
                proc = subprocess.run(
                    cmd,
                    input=json.dumps(job, ensure_ascii=False),
                    text=True,
                    capture_output=True,
                    timeout=self.cfg.ssh_timeout_s,
                    check=False,
                )
                dt = time.monotonic() - t0
                parsed = parse_framed_result(proc.stdout or "")
                if parsed and "verify_result" in parsed:
                    res = VerifyResult.from_dict(parsed["verify_result"])
                    cost_dict = parsed.get("cost") or {}
                    cost = CostEntry.from_dict(cost_dict) if cost_dict else CostEntry(
                        round_id=candidate.round_id,
                        candidate_id=candidate.candidate_id,
                        role="verifier",
                        backend=self.name,
                        model=f"{self.server.name}:gpu{self.server.verifier_gpu}",
                        wall_time_s=round(dt, 2),
                        gpu_seconds=round(dt, 2),
                        ts=_utc_now(),
                    )
                    return res, cost

                err = (proc.stderr or proc.stdout or f"ssh exited {proc.returncode}")[-800:]
                # Retry once on transient SSH transport drop (exit code 255, no framed output)
                if proc.returncode == 255 and attempt == 0:
                    time.sleep(2.0)
                    continue
                break
            except (OSError, subprocess.TimeoutExpired) as exc:
                dt = time.monotonic() - t0
                err = str(exc)
                break
        dt = time.monotonic() - t0

        return (
            VerifyResult(
                run_id=f"ssh_fail_{candidate.round_id}_{candidate.candidate_id}",
                candidate_id=candidate.candidate_id,
                verdict=VERDICT_EXEC_FAIL,
                error=f"remote_ssh verifier error on {self.server.name}: {err}",
            ),
            CostEntry(
                round_id=candidate.round_id,
                candidate_id=candidate.candidate_id,
                role="verifier",
                backend=self.name,
                model=f"{self.server.name}:gpu{self.server.verifier_gpu}",
                wall_time_s=round(dt, 2),
                gpu_seconds=0.0,
                ts=_utc_now(),
            ),
        )
