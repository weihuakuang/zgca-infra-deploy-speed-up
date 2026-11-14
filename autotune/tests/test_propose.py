"""propose.py 单测（不依赖 GPU / 网络 / 真实 Space）。

Space 用本文件内的 StubSpace 模拟，验证的是 propose.py 自己的生成/排序逻辑。
如果 Agent A 的 space.py / memory.py 已经落地，额外跑一个集成测试。
"""
from __future__ import annotations

import importlib.util
import json
import random
import tempfile
import unittest
from pathlib import Path

from autotune.contracts import Candidate, Policy, RunRecord
from autotune.propose import (
    Proposer,
    build_candidates,
    load_candidates,
    rank_candidates,
    save_candidates,
)

WORKLOAD = "short_chat"
METRIC_KEYS = ("e2e_p99", "ttft_p99", "vram_peak_gb", "throughput_rps")

BLOCK_SIZES = [16, 32, 64, 128]
SEQ_COUNTS = [32, 48, 64, 96, 128]
BATCH_TOKENS = [4096, 8192, 16384]
GPU_MEMS = [0.78, 0.80, 0.82, 0.85, 0.88, 0.90]
OFFLOADS = [0.0, 8.0, 16.0]


class StubSpace:
    """与 CONTRACT §4.1 同签名的轻量替身。"""

    def __init__(self, workload: str = WORKLOAD) -> None:
        self.workload = workload

    def anchors(self):
        return [
            Policy(),
            Policy(max_num_seqs=96, gpu_memory_utilization=0.88),
            Policy(
                block_size=32,
                max_num_seqs=48,
                max_num_batched_tokens=4096,
                gpu_memory_utilization=0.80,
            ),
        ]

    def validate(self, policy: Policy):
        if policy.block_size not in BLOCK_SIZES:
            return False, "block_size 非法"
        if policy.max_num_seqs not in SEQ_COUNTS:
            return False, "max_num_seqs 非法"
        if policy.max_num_batched_tokens not in BATCH_TOKENS:
            return False, "max_num_batched_tokens 非法"
        if policy.max_num_batched_tokens < policy.max_num_seqs:
            return False, "max_num_batched_tokens < max_num_seqs"
        if not (0.75 <= policy.gpu_memory_utilization <= 0.92):
            return False, "gpu_memory_utilization 越界"
        if float(policy.kv_offloading_size_gib) not in OFFLOADS:
            return False, "kv_offloading_size_gib 非法"
        return True, ""

    def kv_budget(self, policy: Policy, profile=None):
        return {
            "kv_bytes_per_token": 147456,
            "kv_pool_gib": 50.3,
            "max_concurrent_8k": 44.7,
            "vram_gb": 80,
            "weights_gib": 16.4,
            "headroom_gib": 3.0,
        }

    def mutate(self, policy: Policy, rng: random.Random) -> Policy:
        """随机改 1–2 个字段，最多重试 20 次；保持与契约一致的语义。"""
        for _ in range(20):
            candidate = Policy.from_dict(policy.to_dict())
            for _ in range(rng.choice([1, 2])):
                field = rng.choice(
                    [
                        "block_size",
                        "max_num_seqs",
                        "max_num_batched_tokens",
                        "gpu_memory_utilization",
                        "enable_prefix_caching",
                        "kv_offloading_size_gib",
                    ]
                )
                if field == "block_size":
                    candidate.block_size = rng.choice(BLOCK_SIZES)
                elif field == "max_num_seqs":
                    candidate.max_num_seqs = rng.choice(SEQ_COUNTS)
                elif field == "max_num_batched_tokens":
                    candidate.max_num_batched_tokens = rng.choice(BATCH_TOKENS)
                elif field == "gpu_memory_utilization":
                    candidate.gpu_memory_utilization = rng.choice(GPU_MEMS)
                elif field == "enable_prefix_caching":
                    candidate.enable_prefix_caching = rng.choice([True, False])
                else:
                    candidate.kv_offloading_size_gib = rng.choice(OFFLOADS)
            candidate.max_num_batched_tokens = max(
                candidate.max_num_batched_tokens, candidate.max_num_seqs
            )
            if self.validate(candidate)[0]:
                return candidate
        return Policy.from_dict(policy.to_dict())

    def canonical(self, policy: Policy) -> str:
        return policy.canonical()


class StubMemory:
    def __init__(self, rows=None) -> None:
        self.rows = list(rows or [])

    def query(self, workload: str, machine: str = "", k: int = 8):
        return self.rows[:k]

    def insert(self, record) -> None:
        self.rows.append(record)

    def add_lesson(self, run_id: str, kind: str, text: str) -> None:
        return None

    def list_runs(self, prefix: str = ""):
        return [r for r in self.rows if r.run_id.startswith(prefix)]


def make_record(run_id, policy, metrics, verdict="ok") -> RunRecord:
    return RunRecord(
        run_id=run_id,
        ts="2026-11-14T00:00:00+00:00",
        machine={"id": "test"},
        workload={"name": WORKLOAD},
        policy=policy.to_dict(),
        argv=[],
        metrics=dict(metrics),
        verdict=verdict,
        artifacts={},
        budget={},
    )


class ProposerBuildTest(unittest.TestCase):
    def setUp(self) -> None:
        self.space = StubSpace()
        self.proposer = Proposer(self.space, StubMemory(), WORKLOAD)

    def test_build_shape_counts_and_ids(self):
        candidates = self.proposer.build(n=24, seed=42)
        self.assertEqual(len(candidates), 24)
        self.assertEqual([c.id for c in candidates], [f"c{i:03d}" for i in range(24)])

        sources = [c.source for c in candidates]
        self.assertEqual(sources.count("anchor"), 3)
        self.assertEqual(sources.count("mutation"), 18)
        self.assertEqual(sources.count("diverse"), 3)
        self.assertTrue(set(sources) <= {"anchor", "mutation", "diverse", "random"})

        canonicals = [c.policy.canonical() for c in candidates]
        self.assertEqual(len(canonicals), len(set(canonicals)), "候选必须去重")

        for candidate in candidates:
            ok, why = self.space.validate(candidate.policy)
            self.assertTrue(ok, why)
            self.assertTrue(candidate.valid)

    def test_diverse_covers_four_dimensions(self):
        candidates = self.proposer.build(n=24, seed=42)
        diverse = [c.policy for c in candidates if c.source == "diverse"]
        baseline = self.space.anchors()[0]
        for field in (
            "block_size",
            "max_num_seqs",
            "max_num_batched_tokens",
            "gpu_memory_utilization",
        ):
            values = {getattr(p, field) for p in diverse}
            self.assertGreater(
                len(values - {getattr(baseline, field)}), 0, f"{field} 没有覆盖新值"
            )

    def test_build_is_reproducible_by_seed(self):
        first = self.proposer.build(n=24, seed=42)
        second = Proposer(StubSpace(), StubMemory(), WORKLOAD).build(n=24, seed=42)
        self.assertEqual(
            [c.to_dict() for c in first],
            [c.to_dict() for c in second],
            "同 (n, seed) 必须逐字段一致",
        )

        other = self.proposer.build(n=24, seed=7)
        self.assertNotEqual(
            [c.policy.canonical() for c in first],
            [c.policy.canonical() for c in other],
            "不同 seed 应产生不同候选集",
        )

    def test_build_respects_custom_n(self):
        candidates = self.proposer.build(n=8, seed=1)
        self.assertEqual(len(candidates), 8)
        self.assertEqual(len({c.id for c in candidates}), 8)
        self.assertEqual(len({c.policy.canonical() for c in candidates}), 8)
        self.assertEqual(candidates[0].source, "anchor")


class ProposerRankTest(unittest.TestCase):
    def setUp(self) -> None:
        self.space = StubSpace()
        self.proposer = Proposer(self.space, StubMemory(), WORKLOAD)
        self.candidates = self.proposer.build(n=24, seed=42)

    def test_rank_without_history_contains_baseline_and_diverse(self):
        original_ids = [c.id for c in self.candidates]
        original_predicted = [dict(c.predicted) for c in self.candidates]

        top = self.proposer.rank(self.candidates, top_k=5)

        self.assertEqual(len(top), 5)
        baseline = self.space.anchors()[0]
        self.assertTrue(
            any(c.policy.canonical() == baseline.canonical() for c in top),
            "top_k 必须包含 baseline",
        )
        self.assertTrue(
            any(c.source == "diverse" for c in top),
            "top_k 必须包含 diverse",
        )
        for candidate in top:
            for key in METRIC_KEYS + ("uncertainty", "score"):
                self.assertIn(key, candidate.predicted)
            self.assertIsInstance(candidate.predicted["score"], float)
            self.assertTrue(0.0 <= candidate.predicted["uncertainty"] <= 1.0)

        # 不修改入参：顺序、predicted 都不变
        self.assertEqual([c.id for c in self.candidates], original_ids)
        self.assertEqual([dict(c.predicted) for c in self.candidates], original_predicted)

    def test_rank_top_k_larger_than_population(self):
        top = self.proposer.rank(self.candidates, top_k=99)
        self.assertEqual(len(top), len(self.candidates))
        self.assertEqual(len({c.id for c in top}), len(top))

    def test_rank_top_k_one_keeps_baseline(self):
        top = self.proposer.rank(self.candidates, top_k=1)
        self.assertEqual(len(top), 1)
        self.assertEqual(
            top[0].policy.canonical(), self.space.anchors()[0].canonical()
        )

    def test_rank_with_history_uses_knn(self):
        history_policy = Policy()
        metrics = {
            "e2e_p99": 11.0,
            "ttft_p99": 0.5,
            "vram_peak_gb": 70.0,
            "throughput_rps": 30.0,
            "sanity_lossless": True,
        }
        rows = [
            make_record("hist-1", history_policy, metrics),
            make_record(
                "hist-2",
                Policy(max_num_seqs=96),
                {**metrics, "e2e_p99": 11.0},
            ),
        ]
        proposer = Proposer(self.space, StubMemory(rows), WORKLOAD)
        top = proposer.rank(self.candidates, top_k=5)

        for candidate in top:
            self.assertTrue(str(candidate.predicted["method"]).startswith("knn:"))
            self.assertAlmostEqual(candidate.predicted["e2e_p99"], 11.0, places=4)
            self.assertAlmostEqual(candidate.predicted["throughput_rps"], 30.0, places=4)

    def test_module_rank_candidates_works_without_space(self):
        baseline = Candidate(id="b", policy=Policy(), source="anchor")
        diverse = Candidate(
            id="d",
            policy=Policy(block_size=128, max_num_seqs=128, max_num_batched_tokens=16384),
            source="diverse",
        )
        other = Candidate(id="o", policy=Policy(max_num_seqs=32), source="mutation")
        candidates = [baseline, diverse, other]
        before = [c.to_dict() for c in candidates]

        top = rank_candidates(candidates, [], top_k=2)
        self.assertEqual(len(top), 2)
        self.assertTrue(any(c.policy.canonical() == Policy().canonical() for c in top))
        self.assertTrue(any(c.source == "diverse" for c in top))
        for candidate in top:
            for key in METRIC_KEYS + ("uncertainty", "score"):
                self.assertIn(key, candidate.predicted)
        self.assertEqual([c.to_dict() for c in candidates], before)


class CandidateIOTest(unittest.TestCase):
    def test_save_and_load_roundtrip(self):
        proposer = Proposer(StubSpace(), StubMemory(), WORKLOAD)
        candidates = proposer.build(n=24, seed=42)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "candidates.json"
            save_candidates(candidates, path)
            self.assertTrue(path.exists())
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["count"], 24)

            loaded = load_candidates(path)
            self.assertEqual(len(loaded), 24)
            self.assertEqual(
                [c.to_dict() for c in loaded],
                [c.to_dict() for c in candidates],
            )

    def test_load_accepts_plain_list(self):
        candidate = Candidate(id="c000", policy=Policy(), source="anchor")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "list.json"
            path.write_text(json.dumps([candidate.to_dict()]), encoding="utf-8")
            loaded = load_candidates(path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].policy.canonical(), Policy().canonical())


@unittest.skipUnless(
    importlib.util.find_spec("autotune.space") is not None
    and importlib.util.find_spec("autotune.memory") is not None,
    "Agent A 的 space.py / memory.py 尚未落地",
)
class AgentAIntegrationTest(unittest.TestCase):
    def test_build_candidates_with_real_space_and_memory(self):
        from autotune.memory import init_db

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mvp.db"
            init_db(db)
            candidates = build_candidates(db, WORKLOAD, n=24, seed=42)
            self.assertEqual(len(candidates), 24)
            self.assertEqual(candidates[0].id, "c000")
            self.assertEqual(len({c.policy.canonical() for c in candidates}), 24)
            top = rank_candidates(candidates, [], top_k=5)
            self.assertEqual(len(top), 5)


if __name__ == "__main__":
    unittest.main()
