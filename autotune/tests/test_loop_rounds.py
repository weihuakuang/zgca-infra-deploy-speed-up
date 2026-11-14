"""HarnessLoop 单元测试：轮次、patience、预算、失败、落库与懒加载降级。

不碰 GPU、不联网；评估器全部注入 fake。
"""
from __future__ import annotations

import unittest
from typing import Any, Dict, List, Optional

from autotune.contracts import (
    VERDICT_BOOT_FAIL,
    VERDICT_INVALID,
    VERDICT_OK,
    EvalResult,
    Lesson,
    LoopReport,
    RunRecord,
)
from autotune.loop import (
    STOP_BUDGET,
    STOP_FAILURES,
    STOP_MAX_ROUNDS,
    STOP_PATIENCE,
    HarnessLoop,
)
from autotune.space import Space
from autotune.tests.fakes import FakeEvaluator


# ---------------------------------------------------------------------------
# 测试替身
# ---------------------------------------------------------------------------
class FakeMemory:
    """内存版 memory：同时实现 v0.1 与 v0.5 接口。"""

    def __init__(self, records: Optional[List[RunRecord]] = None) -> None:
        self.records: List[RunRecord] = list(records or [])
        self.rounds: List[Any] = []
        self.snapshots: List[Any] = []
        self.lessons: List[Any] = []

    def insert(self, record: RunRecord) -> None:
        self.records.append(record)

    def query(self, workload: str, machine: str = "", k: int = 8) -> List[RunRecord]:
        rows = [r for r in self.records if (r.workload or {}).get("name") == workload]
        if not rows:
            rows = list(self.records)
        return rows[-k:]

    def add_lesson(self, run_id: str, kind: str, text: str) -> None:
        self.lessons.append((run_id, kind, text))

    def list_runs(self, prefix: str = "") -> List[RunRecord]:
        return list(self.records)

    def insert_round(self, record: Any) -> None:
        self.rounds.append(record)

    def insert_snapshot(self, snapshot: Any) -> None:
        self.snapshots.append(snapshot)


class PlainMemory:
    """只有 v0.1 接口的 memory，用于验证 loop 不会因缺少 insert_round 崩溃。"""

    def __init__(self) -> None:
        self.records: List[RunRecord] = []

    def insert(self, record: RunRecord) -> None:
        self.records.append(record)

    def query(self, workload: str, machine: str = "", k: int = 8) -> List[RunRecord]:
        return self.records[-k:]

    def add_lesson(self, run_id: str, kind: str, text: str) -> None:
        return None

    def list_runs(self, prefix: str = "") -> List[RunRecord]:
        return list(self.records)


class ConstantEvaluator:
    """所有候选指标完全一样：用于稳定触发 patience。"""

    def __init__(self) -> None:
        self.calls = 0

    def evaluate(self, candidate: Any) -> EvalResult:
        self.calls += 1
        return EvalResult(
            run_id="const_%03d" % self.calls,
            candidate_id=candidate.id,
            verdict=VERDICT_OK,
            metrics={
                "e2e_p99": 6000.0,
                "ttft_p99": 2700.0,
                "throughput_rps": 10.0,
                "vram_peak_gb": 69.0,
                "sanity_lossless": True,
            },
            artifacts={"fake": True},
            budget={"fake": True},
        )


class FailEvaluator:
    """始终 boot_fail：用于验证 consecutive_failures 停止。"""

    def __init__(self) -> None:
        self.calls = 0

    def evaluate(self, candidate: Any) -> EvalResult:
        self.calls += 1
        return EvalResult(
            run_id="fail_%03d" % self.calls,
            candidate_id=candidate.id,
            verdict=VERDICT_BOOT_FAIL,
            metrics={"e2e_p99": 0.0},
            error="boot failed",
        )


class RaisingEvaluator:
    """抛异常：loop 必须把它归一化成 invalid 且不崩。"""

    def evaluate(self, candidate: Any) -> EvalResult:
        raise RuntimeError("evaluator exploded")


class StepClock:
    """每次调用前进固定秒数；用于确定性触发预算停止。"""

    def __init__(self, step: float) -> None:
        self.step = float(step)
        self.now = 0.0

    def __call__(self) -> float:
        self.now += self.step
        return self.now


class ScriptedAnalyzer:
    """返回固定 lesson，验证 lessons 被写入轮次记录。"""

    def extract_lessons(self, records: List[RunRecord], baseline: Optional[RunRecord], round_id: str) -> List[Lesson]:
        return [
            Lesson(
                lesson_id="%s_l000" % round_id,
                round_id=round_id,
                kind="low_throughput_family",
                condition="seqs < 64",
                action="force high concurrency",
                expected_effect="throughput up",
                confidence=0.6,
                evidence=[],
            )
        ]


class RecordingSpace(Space):
    """记录 update 调用；返回 None 以验证 loop 手工建快照。"""

    def __init__(self, workload: str = "short_chat") -> None:
        super().__init__(workload)
        self.update_calls: List[List[Lesson]] = []

    def update(self, lessons: List[Lesson]) -> None:  # type: ignore[override]
        self.update_calls.append(list(lessons))
        return None


# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------
class TestHarnessLoop(unittest.TestCase):
    def _loop(self, evaluator: Any, memory: Any, **kwargs: Any) -> HarnessLoop:
        params: Dict[str, Any] = dict(
            db_path="",
            space=Space("short_chat"),
            workload="short_chat",
            evaluator=evaluator,
            memory=memory,
            budget_min=90,
            patience=99,
            rounds=3,
            no_sanity=True,
            fake=True,
        )
        params.update(kwargs)
        return HarnessLoop(**params)

    def test_three_rounds(self) -> None:
        memory = FakeMemory()
        loop = self._loop(FakeEvaluator("seqs_high_best"), memory, rounds=3, patience=99)
        report = loop.run()

        self.assertIsInstance(report, LoopReport)
        self.assertEqual(len(report.rounds), 3)
        self.assertEqual(report.stop_reason, STOP_MAX_ROUNDS)
        self.assertIsNotNone(report.best_run_id)
        self.assertTrue(report.best_run_id.startswith("fake_"))
        self.assertGreaterEqual(len(report.pareto), 1)
        round_lesson_ids = {lid for record in report.rounds for lid in record.lessons}
        self.assertEqual(round_lesson_ids, {lesson.lesson_id for lesson in report.lessons})

        for index, record in enumerate(report.rounds, start=1):
            self.assertEqual(record.round_id, "r%03d" % index)
            self.assertEqual(record.workload, "short_chat")
            self.assertGreaterEqual(len(record.candidates), 3)
            self.assertEqual(len(record.evaluated), 5)
            self.assertGreaterEqual(record.budget["evaluated"], 1)
            self.assertEqual(record.budget["ok"], record.budget["evaluated"])
        self.assertEqual(loop.last_report, report)

    def test_round_and_snapshot_written(self) -> None:
        memory = FakeMemory()
        loop = self._loop(FakeEvaluator("seqs_high_best"), memory, rounds=2)
        report = loop.run()

        self.assertEqual(len(memory.rounds), len(report.rounds))
        self.assertEqual(len(memory.snapshots), len(report.rounds))
        self.assertEqual([r.round_id for r in memory.rounds], [r.round_id for r in report.rounds])

        versions = [snapshot.version for snapshot in memory.snapshots]
        self.assertTrue(all(version for version in versions))
        self.assertNotEqual(versions[0], versions[1])
        for previous, current in zip(memory.snapshots, memory.snapshots[1:]):
            self.assertEqual(current.parent, previous.version)
        for snapshot, record in zip(memory.snapshots, memory.rounds):
            self.assertEqual(snapshot.version, record.space_version)
            self.assertIsInstance(snapshot.space, dict)
            self.assertTrue(snapshot.space)
            self.assertIsInstance(record.plan, dict)
            self.assertIn("direction", record.plan)
        self.assertTrue(all(run.run_id for run in memory.records))

    def test_patience_stops_on_flat_surface(self) -> None:
        memory = FakeMemory()
        loop = self._loop(ConstantEvaluator(), memory, rounds=6, patience=2)
        report = loop.run()

        self.assertEqual(len(report.rounds), 3)
        self.assertEqual(report.stop_reason, STOP_PATIENCE)
        self.assertEqual(report.rounds[-1].stop_reason, STOP_PATIENCE)
        self.assertEqual(report.rounds[-1].budget["no_improve_rounds"], 2)

    def test_budget_stops(self) -> None:
        memory = FakeMemory()
        loop = self._loop(
            ConstantEvaluator(),
            memory,
            rounds=5,
            patience=99,
            budget_min=1,
            clock=StepClock(70.0),
        )
        report = loop.run()

        self.assertEqual(len(report.rounds), 1)
        self.assertEqual(report.stop_reason, STOP_BUDGET)
        self.assertEqual(report.rounds[0].stop_reason, STOP_BUDGET)

    def test_consecutive_failures_stop(self) -> None:
        memory = FakeMemory()
        loop = self._loop(FailEvaluator(), memory, rounds=5, patience=2)
        report = loop.run()

        self.assertEqual(len(report.rounds), 2)
        self.assertEqual(report.stop_reason, STOP_FAILURES)
        self.assertIsNone(report.best_run_id)
        self.assertEqual(report.pareto, [])
        self.assertTrue(memory.records)
        self.assertTrue(all(r.verdict == VERDICT_BOOT_FAIL for r in memory.records))

    def test_evaluator_exception_does_not_crash(self) -> None:
        memory = FakeMemory()
        loop = self._loop(RaisingEvaluator(), memory, rounds=5, patience=2)
        report = loop.run()

        self.assertEqual(len(report.rounds), 2)
        self.assertEqual(report.stop_reason, STOP_FAILURES)
        self.assertTrue(memory.records)
        self.assertTrue(all(r.verdict == VERDICT_INVALID for r in memory.records))

    def test_safe_defaults_without_optional_modules(self) -> None:
        memory = FakeMemory()
        loop = HarnessLoop(
            db_path="",
            space=None,
            workload="short_chat",
            evaluator=FakeEvaluator("seqs_high_best"),
            proposer=None,
            analyzer=None,
            surrogate=None,
            meta=None,
            memory=memory,
            budget_min=90,
            patience=99,
            rounds=1,
            fake=True,
        )
        report = loop.run()

        self.assertEqual(len(report.rounds), 1)
        self.assertGreaterEqual(len(report.rounds[0].candidates), 3)
        self.assertGreaterEqual(len(report.rounds[0].evaluated), 1)
        self.assertIsNotNone(report.best_run_id)

    def test_memory_without_round_tables(self) -> None:
        memory = PlainMemory()
        loop = self._loop(FakeEvaluator("seqs_high_best"), memory, rounds=1)
        report = loop.run()

        self.assertEqual(len(report.rounds), 1)
        # 没有 insert_round/insert_snapshot 时仍保留本地审计
        self.assertEqual(len(loop.rounds_log), 1)
        self.assertEqual(len(loop.snapshots), 1)
        self.assertTrue(memory.records)

    def test_analyzer_lessons_are_recorded(self) -> None:
        memory = FakeMemory()
        space = RecordingSpace("short_chat")
        loop = self._loop(
            FakeEvaluator("seqs_high_best"),
            memory,
            space=space,
            analyzer=ScriptedAnalyzer(),
            rounds=2,
        )
        report = loop.run()

        self.assertEqual(len(space.update_calls), 2)
        self.assertEqual(report.rounds[0].lessons, ["r001_l000"])
        self.assertEqual(report.rounds[1].lessons, ["r002_l000"])
        self.assertEqual(len(report.lessons), 2)
        self.assertIn("low_throughput_family", report.lessons[0].kind)
        self.assertEqual(len(memory.rounds), 2)

    def test_should_stop_matrix(self) -> None:
        loop = self._loop(FakeEvaluator(), FakeMemory(), rounds=3, patience=2)

        stop, reason = loop._should_stop(
            {"rounds_done": 3, "max_rounds": 3, "budget_s": 0}
        )
        self.assertEqual((stop, reason), (True, STOP_MAX_ROUNDS))

        stop, reason = loop._should_stop(
            {
                "rounds_done": 1,
                "max_rounds": 5,
                "elapsed_s": 61,
                "budget_s": 60,
            }
        )
        self.assertEqual((stop, reason), (True, STOP_BUDGET))

        stop, reason = loop._should_stop(
            {
                "rounds_done": 1,
                "max_rounds": 5,
                "consecutive_failures": 2,
                "patience": 2,
            }
        )
        self.assertEqual((stop, reason), (True, STOP_FAILURES))

        stop, reason = loop._should_stop(
            {
                "rounds_done": 1,
                "max_rounds": 5,
                "no_improve_rounds": 2,
                "patience": 2,
            }
        )
        self.assertEqual((stop, reason), (True, STOP_PATIENCE))

        stop, reason = loop._should_stop(
            {
                "rounds_done": 1,
                "max_rounds": 5,
                "elapsed_s": 1,
                "budget_s": 60,
                "no_improve_rounds": 0,
                "consecutive_failures": 0,
                "patience": 2,
            }
        )
        self.assertEqual((stop, reason), (False, ""))


if __name__ == "__main__":
    unittest.main()
