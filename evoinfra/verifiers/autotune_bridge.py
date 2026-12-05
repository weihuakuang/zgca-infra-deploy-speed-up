"""Real GPU Verifier bridge reusing existing autotune.evaluate & bench/ harness."""
from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Tuple

from evoinfra.config import VerifierConfig
from evoinfra.contracts import (
    ARTIFACT_PARAM_S1,
    VERDICT_OK,
    VERDICT_SKIPPED,
    CandidateArtifact,
    CostEntry,
    HardwareProfile,
    TaskSpec,
    VerifyResult,
)
from evoinfra.verifiers.reward import compute_deltas_and_reward


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class AutotuneVerifierBridge:
    """Wraps existing `autotune.evaluate.RealEvaluator` so EvoInfra runs on real GPUs without duplicating bench logic."""

    name: str = "autotune_bridge"

    def __init__(self, cfg: VerifierConfig) -> None:
        self.cfg = cfg

    def verify(
        self,
        candidate: CandidateArtifact,
        task: TaskSpec,
        hardware: HardwareProfile,
    ) -> Tuple[VerifyResult, CostEntry]:
        del hardware
        if candidate.kind != ARTIFACT_PARAM_S1:
            return (
                VerifyResult(
                    run_id=f"run_{candidate.round_id}_{candidate.candidate_id}",
                    candidate_id=candidate.candidate_id,
                    verdict=VERDICT_SKIPPED,
                    error="AutotuneVerifierBridge currently supports param_s1; patch_s2 requires a worktree verifier.",
                ),
                CostEntry(
                    round_id=candidate.round_id,
                    candidate_id=candidate.candidate_id,
                    role="verifier",
                    backend=self.name,
                    model="gpu",
                    ts=_utc_now(),
                ),
            )

        from autotune.contracts import Candidate as ATCandidate
        from autotune.contracts import Policy as ATPolicy
        from autotune.evaluate import RealEvaluator

        policy = ATPolicy.from_dict(candidate.payload)
        at_cand = ATCandidate(
            id=candidate.candidate_id,
            policy=policy,
            source="evoinfra",
            reason=candidate.rationale,
        )
        evaluator = RealEvaluator(
            workload=task.workload,
            gpu=self.cfg.gpu,
            port=self.cfg.port,
            model=self.cfg.model_path,
            vllm_bin=self.cfg.vllm_bin,
            root=self.cfg.root_dir,
            no_sanity=not self.cfg.run_strict_lossless,
        )
        t0 = time.monotonic()
        at_res = evaluator.evaluate(at_cand)
        dt = time.monotonic() - t0

        strict_ok = at_res.verdict == VERDICT_OK
        deltas, reward = compute_deltas_and_reward(at_res.metrics, task, strict_passed=strict_ok)
        res = VerifyResult(
            run_id=at_res.run_id,
            candidate_id=candidate.candidate_id,
            verdict=at_res.verdict,
            stage1_passed=at_res.verdict != "boot_fail",
            stage1_duration_s=0.0,
            stage2_executed=at_res.verdict == VERDICT_OK,
            stage2_duration_s=round(dt, 2),
            metrics=dict(at_res.metrics),
            lossless={"status": "pass" if strict_ok else "fail"},
            delta_vs_baseline=deltas,
            reward=reward,
            artifacts=dict(at_res.artifacts),
            error=at_res.error,
        )
        cost = CostEntry(
            round_id=candidate.round_id,
            candidate_id=candidate.candidate_id,
            role="verifier",
            backend=self.name,
            model=f"gpu:{self.cfg.gpu}",
            wall_time_s=round(dt, 2),
            gpu_seconds=round(dt, 2),
            ts=_utc_now(),
        )
        return res, cost
