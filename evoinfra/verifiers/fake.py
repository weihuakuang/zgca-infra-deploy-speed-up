"""Empirically-calibrated Fake Two-Stage Verifier for offline end-to-end tests.

Encodes the real Qwen3-8B / vLLM 0.30.0 physics discovered on 54153:
- agent_tool: max_num_seqs >= 24 unlocks the -38% E2E / -81% TTFT step; prefix_caching=False +114% TTFT.
- short_chat: max_num_batched_tokens > 8192 gives -17% E2E but fails strict lossless (115/120).
- gpu_memory_utilization = 0.78 saves ~8% VRAM without latency regression.
"""
from __future__ import annotations

import hashlib
import random
from datetime import datetime, timezone
from typing import Any, Dict, Tuple

from evoinfra.config import VerifierConfig
from evoinfra.contracts import (
    ARTIFACT_PARAM_S1,
    VERDICT_LOSSLESS_FAIL,
    VERDICT_OK,
    VERDICT_OOM,
    VERDICT_SMOKE_FAIL,
    CandidateArtifact,
    CostEntry,
    HardwareProfile,
    TaskSpec,
    VerifyResult,
)
from evoinfra.verifiers.reward import compute_deltas_and_reward


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class FakeTwoStageVerifier:
    """Two-stage verifier simulator (Stage 1 smoke + Stage 2 full + strict lossless)."""

    name: str = "fake_two_stage"

    def __init__(self, cfg: VerifierConfig) -> None:
        self.cfg = cfg

    def verify(
        self,
        candidate: CandidateArtifact,
        task: TaskSpec,
        hardware: HardwareProfile,
    ) -> Tuple[VerifyResult, CostEntry]:
        del hardware
        h = int(hashlib.sha256(f"{task.workload}:{candidate.canonical_key}".encode()).hexdigest()[:8], 16)
        rng = random.Random(h)
        run_id = f"run_{candidate.round_id}_{candidate.candidate_id}"
        payload = candidate.payload

        # Stage 1: Fast smoke (~25s simulated as 0.01s wall, 25s gpu_seconds)
        if candidate.kind == ARTIFACT_PARAM_S1:
            mem_util = float(payload.get("gpu_memory_utilization", 0.85))
            if mem_util > 0.94:
                res = VerifyResult(
                    run_id=run_id,
                    candidate_id=candidate.candidate_id,
                    verdict=VERDICT_OOM,
                    stage1_passed=False,
                    stage1_duration_s=18.0,
                    stage1_detail="Simulated OOM during Stage 1 smoke boot",
                    error="CUDA OOM",
                )
                cost = CostEntry(
                    round_id=candidate.round_id,
                    candidate_id=candidate.candidate_id,
                    role="verifier",
                    backend=self.name,
                    model="sim-a100",
                    wall_time_s=0.01,
                    gpu_seconds=18.0,
                    ts=_utc_now(),
                )
                return res, cost

            # Stage 2 physics model calibrated to 54153 empirical runs
            seqs = int(payload.get("max_num_seqs", 64))
            batch = int(payload.get("max_num_batched_tokens", 8192))
            prefix = bool(payload.get("enable_prefix_caching", True))
            offload = float(payload.get("kv_offloading_size_gib", 0.0))

            vram = round(68.1 * (mem_util / 0.85) + rng.uniform(-0.15, 0.15), 2)
            strict_ok = True
            strict_passed = 60 if task.workload == "agent_tool" else 120
            strict_total = strict_passed

            if task.workload == "agent_tool":
                if not prefix:
                    e2e = 6300.0
                    ttft = 4200.0
                    rps = 2.80
                elif seqs >= 24:
                    e2e = 2102.0 + rng.uniform(-12.0, 12.0) + (offload * 18.0)
                    ttft = 374.0 + rng.uniform(-10.0, 10.0)
                    rps = 4.55 + rng.uniform(-0.04, 0.04)
                else:
                    e2e = 3405.0 + rng.uniform(-25.0, 25.0)
                    ttft = 1976.0 + rng.uniform(-20.0, 20.0)
                    rps = 4.16 + rng.uniform(-0.03, 0.03)
                if batch > 8192 and task.require_strict_lossless:
                    strict_ok = False
                    strict_passed = strict_total - 3
            elif task.workload == "short_chat":
                if batch > 8192:
                    e2e = 4975.0 + rng.uniform(-15.0, 15.0)
                    ttft = 2450.0
                    rps = 13.07
                    if task.require_strict_lossless:
                        strict_ok = False
                        strict_passed = 115
                else:
                    e2e = 5940.0 + rng.uniform(-35.0, 35.0) + (offload * 15.0)
                    ttft = 2900.0
                    rps = 13.00 + rng.uniform(-0.05, 0.05)
            else:
                e2e = 4188.0 + rng.uniform(-20.0, 20.0)
                ttft = 1245.0
                rps = 2.41

            metrics: Dict[str, Any] = {
                "throughput_rps": round(rps, 2),
                "ttft_p99": round(ttft, 1),
                "e2e_p99": round(e2e, 1),
                "vram_peak_gb": vram,
            }
        else:
            # S2 Patch simulation: parse ADMISSION_HEADROOM if present
            files = payload.get("files") or {}
            if not files:
                res = VerifyResult(
                    run_id=run_id,
                    candidate_id=candidate.candidate_id,
                    verdict=VERDICT_SMOKE_FAIL,
                    stage1_passed=False,
                    stage1_duration_s=15.0,
                    stage1_detail="No files in patch",
                    error="empty_patch",
                )
                return res, CostEntry(
                    round_id=candidate.round_id,
                    candidate_id=candidate.candidate_id,
                    role="verifier",
                    backend=self.name,
                    model="sim-a100",
                    wall_time_s=0.01,
                    gpu_seconds=15.0,
                    ts=_utc_now(),
                )
            blob = "\n".join(files.values())
            gain = 0.22 if "ADMISSION_HEADROOM" in blob else 0.05
            base_e2e = float(task.baseline_metrics.get("e2e_p99", 3405.0))
            base_vram = float(task.baseline_metrics.get("vram_peak_gb", 68.1))
            base_rps = float(task.baseline_metrics.get("throughput_rps", 4.16))
            strict_ok = True
            strict_passed, strict_total = 60, 60
            metrics = {
                "throughput_rps": round(base_rps * (1.0 + gain * 0.4), 2),
                "ttft_p99": round(float(task.baseline_metrics.get("ttft_p99", 1976.0)) * (1.0 - gain * 1.5), 1),
                "e2e_p99": round(base_e2e * (1.0 - gain) + rng.uniform(-15.0, 15.0), 1),
                "vram_peak_gb": round(base_vram * 0.96, 2),
            }

        deltas, reward = compute_deltas_and_reward(metrics, task, strict_passed=strict_ok)
        verdict = VERDICT_OK if strict_ok else VERDICT_LOSSLESS_FAIL
        res = VerifyResult(
            run_id=run_id,
            candidate_id=candidate.candidate_id,
            verdict=verdict,
            stage1_passed=True,
            stage1_duration_s=22.0,
            stage1_detail="Stage 1 smoke passed (16/16)",
            stage2_executed=True,
            stage2_duration_s=140.0,
            metrics=metrics,
            lossless={
                "status": "pass" if strict_ok else "fail",
                "passed": strict_passed,
                "total": strict_total,
            },
            delta_vs_baseline=deltas,
            reward=reward,
            error="" if strict_ok else f"strict lossless failed ({strict_passed}/{strict_total})",
        )
        cost = CostEntry(
            round_id=candidate.round_id,
            candidate_id=candidate.candidate_id,
            role="verifier",
            backend=self.name,
            model="sim-a100",
            wall_time_s=0.02,
            gpu_seconds=162.0,
            ts=_utc_now(),
        )
        return res, cost
