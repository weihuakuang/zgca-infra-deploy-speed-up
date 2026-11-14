"""propose.py v0.5 扩展单测：lesson 驱动的高并发强制、维度冻结、baseline 保留、
seed 复现、surrogate 排序与回退。

不依赖 GPU / 网络 / 真实 Memory；lesson 全部是合成数据（不调用 analyze.py）。
"""
from __future__ import annotations

import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

from autotune.contracts import Candidate, Lesson, Policy
from autotune.propose import Proposer, build_candidates
from autotune.space import HIGH_CONC_MIN_SEQS, Space, anchors

ROOT = Path(__file__).resolve().parents[2]
YAML_PATH = ROOT / "autotune" / "search_space.yaml"


def lesson(kind: str, text: str, lesson_id: str = "l001", **kwargs: Any) -> Lesson:
    return Lesson(
        lesson_id=lesson_id,
        round_id=kwargs.get("round_id", "r1"),
        kind=kind,
        condition=kwargs.get("condition", text),
        action=kwargs.get("action", ""),
        expected_effect=kwargs.get("expected_effect", ""),
        confidence=kwargs.get("confidence", 0.8),
        evidence=kwargs.get("evidence", ["run_1"]),
    )


def low_throughput_lesson() -> Lesson:
    return lesson("low_throughput_family", "max_num_seqs 低并发族吞吐明显低于 baseline")


def no_effect_lesson(field: str = "block_size") -> Lesson:
    return lesson("no_effect_dimension", f"{field} 对 E2E p99 无显著影响", lesson_id="ne1")


def fresh_space() -> Space:
    return Space.from_yaml(YAML_PATH)


def baseline_policy() -> Policy:
    return anchors()[0]


def high_conc_count(candidates: List[Candidate], threshold: int = HIGH_CONC_MIN_SEQS) -> int:
    return sum(1 for c in candidates if int(c.policy.max_num_seqs) >= int(threshold))


class StubMemory:
    """最小 Memory 替身：空历史即可（本文件只测 lesson 机制）。"""

    def __init__(self, rows: Optional[List[Any]] = None) -> None:
        self.rows = list(rows or [])

    def query(self, workload: str, machine: str = "", k: int = 8):
        return self.rows[:k]

    def insert(self, record: Any) -> None:
        self.rows.append(record)

    def add_lesson(self, run_id: str, kind: str, text: str) -> None:
        return None

    def list_runs(self, prefix: str = ""):
        return list(self.rows)


class StubSurrogate:
    """按策略决定分数的 surrogate；baseline 可被压到最低分。"""

    def __init__(self, worst_baseline: bool = False) -> None:
        self.worst_baseline = worst_baseline
        self.calls = 0

    def predict(self, candidates: List[Candidate]) -> List[Dict[str, Any]]:
        self.calls += 1
        base = baseline_policy().canonical()
        out: List[Dict[str, Any]] = []
        for index, candidate in enumerate(candidates):
            is_base = candidate.policy.canonical() == base
            score = 0.0 if (self.worst_baseline and is_base) else 1.0 - 0.001 * index
            out.append(
                {
                    "e2e_p99": 5000.0 + index,
                    "ttft_p99": 300.0 + index,
                    "vram_peak_gb": 70.0,
                    "throughput_rps": 20.0 - 0.1 * index,
                    "uncertainty": 0.2,
                    "score": score,
                }
            )
        return out


class BuildLessonTest(unittest.TestCase):
    def test_forced_high_concurrency_from_lesson_only(self) -> None:
        space = fresh_space()
        proposer = Proposer(space, None)
        candidates = proposer.build(space, None, [low_throughput_lesson()], 24, 42)

        self.assertEqual(len(candidates), 24)
        self.assertEqual(len({c.id for c in candidates}), 24)
        self.assertEqual(len({c.policy.canonical() for c in candidates}), 24)
        self.assertGreaterEqual(high_conc_count(candidates), 2)
        for candidate in candidates:
            ok, reason = space.validate(candidate.policy)
            self.assertTrue(ok, reason)

    def test_forced_high_concurrency_from_updated_space(self) -> None:
        space = fresh_space()
        space.update([low_throughput_lesson()])
        proposer = Proposer(space, None)
        candidates = proposer.build(n=24, seed=42)
        self.assertGreaterEqual(high_conc_count(candidates), 2)
        # 空间权重已降为 0：变异不再采样低并发族
        seen = {c.policy.max_num_seqs for c in candidates if c.source != "anchor"}
        self.assertTrue(seen <= {96, 128}, seen)

    def test_forced_respects_small_n(self) -> None:
        space = fresh_space()
        proposer = Proposer(space, None)
        candidates = proposer.build(space, None, [low_throughput_lesson()], 3, 1)
        self.assertEqual(len(candidates), 3)
        # 3 个 anchor 中已有 1 个 96，但 top 预算只放 anchor；至少 baseline 在
        self.assertTrue(
            any(c.policy.canonical() == baseline_policy().canonical() for c in candidates)
        )

    def test_frozen_dimension_not_mutated_with_lessons_only(self) -> None:
        space = fresh_space()
        proposer = Proposer(space, None)
        candidates = proposer.build(space, None, [no_effect_lesson("block_size")], 24, 7)
        non_anchor = [c for c in candidates if c.source != "anchor"]
        self.assertTrue(non_anchor)
        for candidate in non_anchor:
            self.assertEqual(candidate.policy.block_size, 16)
        self.assertGreaterEqual(high_conc_count(candidates), 1)

    def test_frozen_dimension_not_mutated_after_space_update(self) -> None:
        space = fresh_space()
        space.update([no_effect_lesson("block_size")])
        proposer = Proposer(space, None)
        candidates = proposer.build(space=space, lessons=[no_effect_lesson("block_size")], n=24, seed=11)
        self.assertTrue(space.is_frozen("block_size"))
        for candidate in candidates:
            if candidate.source != "anchor":
                self.assertEqual(candidate.policy.block_size, 16)

    def test_frozen_and_forced_combined(self) -> None:
        space = fresh_space()
        lessons = [low_throughput_lesson(), no_effect_lesson("block_size")]
        space.update(lessons)
        proposer = Proposer(space, None)
        candidates = proposer.build(space, None, lessons, 24, 2026)
        self.assertGreaterEqual(high_conc_count(candidates), 2)
        for candidate in candidates:
            if candidate.source != "anchor":
                self.assertEqual(candidate.policy.block_size, 16)

    def test_lesson_number_never_relaxes_below_96(self) -> None:
        item = lesson("low_throughput_family", "max_num_seqs<=48 的低并发族吞吐最低")
        candidates = Proposer(fresh_space(), None).build(
            fresh_space(), None, [item], 12, 9
        )
        self.assertGreaterEqual(high_conc_count(candidates), 2)

    def test_baseline_always_included(self) -> None:
        space = fresh_space()
        proposer = Proposer(space, None)
        baseline = baseline_policy().canonical()

        single = proposer.build(n=1, seed=42)
        self.assertEqual(len(single), 1)
        self.assertEqual(single[0].policy.canonical(), baseline)

        full = proposer.build(space, None, [low_throughput_lesson()], 17, 42)
        self.assertTrue(any(c.policy.canonical() == baseline for c in full))
        self.assertEqual(full[0].policy.canonical(), baseline)
        self.assertEqual(full[0].source, "anchor")

    def test_build_reproducible_by_seed(self) -> None:
        lessons = [low_throughput_lesson(), no_effect_lesson("block_size")]
        first_space = fresh_space()
        first_space.update(lessons)
        second_space = fresh_space()
        second_space.update(lessons)

        first = Proposer(first_space, None).build(first_space, None, lessons, 24, 42)
        again = Proposer(second_space, None).build(second_space, None, lessons, 24, 42)
        self.assertEqual(
            [c.to_dict() for c in first],
            [c.to_dict() for c in again],
            "同一 (n, seed, space, lessons) 必须逐字段一致",
        )

        other = Proposer(fresh_space(), None).build(
            fresh_space(), None, lessons, 24, 43
        )
        self.assertNotEqual(
            [c.policy.canonical() for c in first],
            [c.policy.canonical() for c in other],
        )

    def test_build_accepts_single_lesson_positional(self) -> None:
        candidates = Proposer(fresh_space(), None).build(
            fresh_space(), None, low_throughput_lesson(), 8, 2
        )
        self.assertEqual(len(candidates), 8)
        self.assertGreaterEqual(high_conc_count(candidates), 2)

    def test_build_accepts_contract_and_legacy_signatures(self) -> None:
        space = fresh_space()
        lessons = [low_throughput_lesson()]
        positional = Proposer(space, None).build(space, None, lessons, 12, 5)
        keyword = Proposer(fresh_space(), None).build(
            space=fresh_space(), memory=None, lessons=lessons, n=12, seed=5
        )
        self.assertEqual([c.to_dict() for c in positional], [c.to_dict() for c in keyword])
        self.assertEqual(len(positional), 12)

        legacy = Proposer(fresh_space(), None).build(n=12, seed=5)
        contract_no_lessons = Proposer(fresh_space(), None).build(
            fresh_space(), None, [], 12, 5
        )
        self.assertEqual([c.to_dict() for c in legacy],
                         [c.to_dict() for c in contract_no_lessons])


class RankSurrogateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.space = fresh_space()
        self.proposer = Proposer(self.space, None)
        self.candidates = self.proposer.build(space=self.space, n=16, seed=3)

    def test_rank_uses_surrogate_score(self) -> None:
        before = [c.to_dict() for c in self.candidates]
        surrogate = StubSurrogate()
        top = self.proposer.rank(self.candidates, surrogate, 5)

        self.assertEqual(surrogate.calls, 1)
        self.assertEqual(len(top), 5)
        for candidate in top:
            self.assertIn("surrogate", str(candidate.predicted["method"]))
            self.assertEqual(candidate.predicted["score_source"], "surrogate")
            self.assertIsInstance(candidate.predicted["score"], float)
            for key in ("e2e_p99", "ttft_p99", "vram_peak_gb", "throughput_rps", "uncertainty"):
                self.assertIn(key, candidate.predicted)
        self.assertEqual([c.to_dict() for c in self.candidates], before, "不修改入参")
        self.assertTrue(all(not c.predicted for c in self.candidates))

    def test_rank_keeps_baseline_even_if_surrogate_ranks_it_worst(self) -> None:
        surrogate = StubSurrogate(worst_baseline=True)
        top = self.proposer.rank(self.candidates, surrogate, 3)
        self.assertTrue(
            any(c.policy.canonical() == baseline_policy().canonical() for c in top),
            "surrogate 把 baseline 排最低也必须进 top_k",
        )
        self.assertEqual(top[0].predicted["score_source"], "surrogate")

    def test_rank_legacy_positional_top_k(self) -> None:
        top = self.proposer.rank(self.candidates, 4)
        self.assertEqual(len(top), 4)
        for candidate in top:
            self.assertEqual(candidate.predicted["method"], "heuristic")
            self.assertIn("score", candidate.predicted)
            self.assertEqual(candidate.predicted["score_source"], "heuristic")

    def test_surrogate_without_score_falls_back_to_heuristic_scoring(self) -> None:
        class MetricsOnly:
            def predict(self, candidates):
                return [
                    {"e2e_p99": 100.0, "ttft_p99": 10.0, "vram_peak_gb": 60.0,
                     "throughput_rps": 30.0, "uncertainty": 0.3}
                    for _ in candidates
                ]

        top = self.proposer.rank(self.candidates, MetricsOnly(), 3)
        for candidate in top:
            self.assertIn("surrogate", str(candidate.predicted["method"]))
            self.assertEqual(candidate.predicted["score_source"], "heuristic")
            self.assertAlmostEqual(candidate.predicted["e2e_p99"], 100.0, places=4)

    def test_rank_falls_back_when_surrogate_raises(self) -> None:
        class Broken:
            def predict(self, candidates):
                raise RuntimeError("boom")

        before = [c.to_dict() for c in self.candidates]
        top = self.proposer.rank(self.candidates, Broken(), 3)
        self.assertEqual(len(top), 3)
        for candidate in top:
            self.assertIn(candidate.predicted["method"], ("heuristic",))
            self.assertEqual(candidate.predicted["score_source"], "heuristic")
        self.assertEqual([c.to_dict() for c in self.candidates], before)

    def test_rank_falls_back_on_shape_mismatch(self) -> None:
        class Short:
            def predict(self, candidates):
                return [{"score": 1.0}]

        top = self.proposer.rank(self.candidates, Short(), 2)
        self.assertEqual(len(top), 2)
        for candidate in top:
            self.assertNotIn("surrogate", str(candidate.predicted["method"]))

    def test_surrogate_dict_keyed_by_candidate_id(self) -> None:
        class ById:
            def predict(self, candidates):
                return {
                    candidate.id: {"score": 1.0 - 0.01 * index, "e2e_p99": 1234.0}
                    for index, candidate in enumerate(candidates)
                }

        top = self.proposer.rank(self.candidates, ById(), 2)
        self.assertEqual(len(top), 2)
        for candidate in top:
            self.assertEqual(candidate.predicted["score_source"], "surrogate")
            self.assertAlmostEqual(candidate.predicted["e2e_p99"], 1234.0, places=4)

    def test_object_without_predict_is_ignored(self) -> None:
        class NotASurrogate:
            predict = None

        top = self.proposer.rank(self.candidates, NotASurrogate(), 2)
        self.assertEqual(len(top), 2)
        for candidate in top:
            self.assertEqual(candidate.predicted["score_source"], "heuristic")

    def test_module_build_candidates_still_works(self) -> None:
        import tempfile

        from autotune.memory import init_db

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mvp.db"
            init_db(db)
            candidates = build_candidates(db, "short_chat", n=8, seed=42)
        self.assertEqual(len(candidates), 8)
        self.assertEqual(candidates[0].id, "c000")
        self.assertEqual(candidates[0].policy.canonical(), baseline_policy().canonical())


if __name__ == "__main__":
    unittest.main()
