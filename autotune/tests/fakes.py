"""离线 fake：让 A/B/C/D/E 五条流可以并行开发与测试，不碰 GPU。

合成响应面的目的不是“模拟真实性能”，而是验证自迭代 harness 的机制：
- 候选族是否被 lesson 改变；
- 停止策略是否触发；
- 空间快照/轮次记录是否可审计。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from autotune.contracts import (
    Candidate,
    EvalResult,
    Policy,
    RunRecord,
    VERDICT_OK,
)

MACHINE = {"id": "fake", "gpu": "A100-80G", "vram_gb": 80}
WORKLOAD = {"name": "short_chat", "mode": "closed", "concurrency": 64, "limit": 120}


class FakeEvaluator:
    """确定性的合成评估器；同一 policy 永远得到同一 metrics。

    mode:
      - seqs_high_best: max_num_seqs 越高越好（用于验证“强制高并发”）
      - block_no_effect: block_size 无影响（验证维度冻结）
      - offload_bad: offload 让 E2E 变差（验证 offload 降权）
      - flat: 所有候选一样（验证 patience 停止）
    """

    def __init__(self, mode: str = "seqs_high_best") -> None:
        self.mode = mode

    def _metrics(self, policy: Policy) -> Dict[str, Any]:
        seqs = float(policy.max_num_seqs)
        batch = float(policy.max_num_batched_tokens)
        block = float(policy.block_size)
        util = float(policy.gpu_memory_utilization)
        offload = float(policy.kv_offloading_size_gib)
        prefix = bool(policy.enable_prefix_caching)

        if self.mode == "seqs_high_best":
            e2e = 8200.0 - 28.0 * min(seqs, 128.0)
        elif self.mode == "block_no_effect":
            e2e = 6000.0
        elif self.mode == "offload_bad":
            e2e = 6000.0 + 600.0 * offload
        else:
            e2e = 6000.0

        # 轻微扰动，让不同候选不是完全相同；仍然是 policy 的纯函数
        e2e += 0.8 * (batch - 8192.0) / 1024.0 + 0.5 * (block - 16.0)
        if not prefix:
            e2e *= 1.15
        e2e = max(1000.0, e2e)

        ttft = e2e * 0.45
        throughput = max(1.0, 64.0 * 1000.0 / max(e2e, 1.0))
        vram = min(79.0, 80.0 * util + 1.0)
        return {
            "ttft_p50": round(ttft * 0.7, 1),
            "ttft_p99": round(ttft, 1),
            "e2e_p50": round(e2e * 0.7, 1),
            "e2e_p99": round(e2e, 1),
            "throughput_rps": round(throughput, 3),
            "output_tps": round(throughput * 128.0, 1),
            "itl_mean": round(10.0 + 20.0 * min(seqs, 128.0) / 128.0, 2),
            "vram_peak_gb": round(vram, 2),
            "failures": 0,
            "boot_s": 40.0,
            "sanity_lossless": True,
        }

    def evaluate(self, candidate: Candidate) -> EvalResult:
        return EvalResult(
            run_id=f"fake_{candidate.id}",
            candidate_id=candidate.id,
            verdict=VERDICT_OK,
            metrics=self._metrics(candidate.policy),
            artifacts={"fake": True, "candidate_id": candidate.id},
            budget={"fake": True, "wall_s": 0.0, "budget_min": 0},
            argv=[],
        )


def make_candidate(cid: str, policy: Policy, source: str = "mutation") -> Candidate:
    return Candidate(id=cid, policy=policy, source=source, reason="fake")


def synthetic_record(
    run_id: str,
    policy: Policy,
    e2e_p99: float = 6000.0,
    throughput_rps: float = 13.0,
    vram_peak_gb: float = 69.0,
    verdict: str = VERDICT_OK,
) -> RunRecord:
    return RunRecord(
        run_id=run_id,
        ts="2026-11-14T00:00:00+00:00",
        machine=dict(MACHINE),
        workload=dict(WORKLOAD),
        policy=policy.to_dict(),
        argv=[],
        metrics={
            "e2e_p99": e2e_p99,
            "throughput_rps": throughput_rps,
            "vram_peak_gb": vram_peak_gb,
            "failures": 0,
        },
        verdict=verdict,
        artifacts={"fake": True},
        budget={"fake": True},
    )


def synthetic_records(n: int = 6) -> List[RunRecord]:
    out: List[RunRecord] = []
    for i in range(n):
        p = Policy(
            block_size=16,
            max_num_seqs=[32, 48, 64, 96, 128, 64][i % 6],
            max_num_batched_tokens=[4096, 8192, 16384][i % 3],
            gpu_memory_utilization=[0.80, 0.85, 0.88][i % 3],
        )
        out.append(synthetic_record(
            f"seed_{i}", p,
            e2e_p99=8000.0 - 20.0 * p.max_num_seqs,
            throughput_rps=8.0 + 0.04 * p.max_num_seqs,
            vram_peak_gb=60.0 + 10.0 * p.gpu_memory_utilization,
        ))
    return out
