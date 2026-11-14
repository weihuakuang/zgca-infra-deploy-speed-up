"""analyze.extract_lessons 的规则级单元测试（纯离线、确定性）。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, Optional

from autotune.analyze import (
    NO_EFFECT_TOLERANCE,
    PREDICTOR_BIAS_THRESHOLD,
    extract_lessons,
)
from autotune.contracts import Policy, RunRecord, VERDICT_OOM, VERDICT_OK
from autotune.memory import init_db, insert_run, list_runs
from autotune.tests.fakes import synthetic_records


def _record(
    run_id: str,
    *,
    seqs: int = 64,
    block: int = 16,
    e2e: float = 6000.0,
    throughput: float = 10.0,
    util: float = 0.85,
    verdict: str = VERDICT_OK,
    metrics: Optional[Dict[str, Any]] = None,
    artifacts: Optional[Dict[str, Any]] = None,
) -> RunRecord:
    """构造最小可分析 RunRecord。"""
    policy = Policy(max_num_seqs=seqs, block_size=block, gpu_memory_utilization=util)
    payload: Dict[str, Any] = {
        "e2e_p99": e2e,
        "throughput_rps": throughput,
        "vram_peak_gb": 70.0,
        "failures": 0,
    }
    if metrics:
        payload.update(metrics)
    return RunRecord(
        run_id=run_id,
        ts="2026-11-14T00:00:00+00:00",
        machine={"id": "fake"},
        workload={"name": "short_chat"},
        policy=policy.to_dict(),
        argv=[],
        metrics=payload,
        verdict=verdict,
        artifacts=dict(artifacts or {}),
        budget={},
    )


def _kinds(lessons) -> list:
    return [lesson.kind for lesson in lessons]


def _by_kind(lessons, kind):
    return [lesson for lesson in lessons if lesson.kind == kind]


class TestLowThroughputFamily(unittest.TestCase):
    def test_low_concurrency_family_emits_lesson(self) -> None:
        baseline = _record("base", seqs=64, throughput=10.0, e2e=6000.0)
        records = [
            _record("low1", seqs=16, throughput=7.0, e2e=7000.0),
            _record("low2", seqs=24, throughput=6.5, e2e=7200.0),
            _record("mid", seqs=64, throughput=10.2, e2e=5900.0),
        ]
        lessons = extract_lessons(records, baseline, "r1")
        self.assertIn("low_throughput_family", _kinds(lessons))
        lesson = _by_kind(lessons, "low_throughput_family")[0]
        self.assertEqual(lesson.round_id, "r1")
        self.assertEqual(sorted(lesson.evidence), ["low1", "low2"])
        self.assertIn("seqs_le_32", lesson.lesson_id)
        self.assertIn("high-concurrency", lesson.action)
        self.assertGreaterEqual(lesson.confidence, 0.55)
        self.assertLessEqual(lesson.confidence, 0.95)
        self.assertTrue(lesson.expected_effect)

    def test_single_low_record_is_not_enough(self) -> None:
        baseline = _record("base", seqs=64, throughput=10.0)
        records = [_record("low1", seqs=16, throughput=5.0)]
        self.assertEqual(_kinds(extract_lessons(records, baseline, "r1")), [])

    def test_ten_percent_drop_boundary_is_exclusive(self) -> None:
        baseline = _record("base", seqs=64, throughput=10.0)
        records = [
            _record("low1", seqs=16, throughput=9.0),
            _record("low2", seqs=24, throughput=9.0),
        ]
        self.assertEqual(_kinds(extract_lessons(records, baseline, "r1")), [])

    def test_failed_runs_do_not_count_toward_family(self) -> None:
        baseline = _record("base", seqs=64, throughput=10.0)
        records = [
            _record("low1", seqs=16, throughput=5.0),
            _record("low2", seqs=24, throughput=4.0, verdict=VERDICT_OOM),
        ]
        kinds = _kinds(extract_lessons(records, baseline, "r1"))
        self.assertNotIn("low_throughput_family", kinds)
        self.assertIn("oom_condition", kinds)


class TestNoEffectDimension(unittest.TestCase):
    def test_block_size_no_effect_emits_lesson(self) -> None:
        records = [
            _record("b16a", block=16, e2e=6000.0, throughput=10.0),
            _record("b16b", block=16, e2e=6005.0, throughput=10.0),
            _record("b32a", block=32, e2e=5990.0, throughput=10.0),
            _record("b32b", block=32, e2e=6000.0, throughput=10.0),
            _record("b64a", block=64, e2e=6010.0, throughput=10.0),
            _record("b64b", block=64, e2e=6000.0, throughput=10.0),
        ]
        lessons = extract_lessons(records, None, "r2")
        block = [l for l in _by_kind(lessons, "no_effect_dimension")
                 if l.lesson_id.endswith("-block_size")]
        self.assertEqual(len(block), 1)
        lesson = block[0]
        self.assertEqual(lesson.lesson_id, "L-r2-no_effect_dimension-block_size")
        self.assertEqual(sorted(lesson.evidence), [r.run_id for r in records])
        self.assertIn("freeze block_size", lesson.action)
        self.assertLess(lesson.confidence, 0.95)

    def test_block_size_real_effect_does_not_emit(self) -> None:
        records = [
            _record("b16a", block=16, e2e=6000.0),
            _record("b16b", block=16, e2e=6000.0),
            _record("b64a", block=64, e2e=9000.0),  # +50%
            _record("b64b", block=64, e2e=9000.0),
        ]
        lessons = extract_lessons(records, None, "r2")
        self.assertFalse(any(l.lesson_id.endswith("-block_size") for l in lessons))

    def test_tolerance_constant_matches_contract(self) -> None:
        self.assertEqual(NO_EFFECT_TOLERANCE, 0.02)


class TestOOMCondition(unittest.TestCase):
    def test_oom_verdict_emits_lesson(self) -> None:
        records = [_record("boom", seqs=128, util=0.92, verdict=VERDICT_OOM)]
        lessons = extract_lessons(records, None, "r3")
        self.assertEqual(_kinds(lessons), ["oom_condition"])
        lesson = lessons[0]
        self.assertEqual(lesson.evidence, ["boom"])
        self.assertIn("gpu_memory_utilization<=0.90", lesson.action)
        self.assertGreaterEqual(lesson.confidence, 0.8)

    def test_oom_text_in_artifacts_emits_lesson(self) -> None:
        records = [
            _record("boot", verdict=VERDICT_OK,
                    artifacts={"engine_log": "CUDA out of memory. Tried to allocate"}),
        ]
        lessons = extract_lessons(records, None, "r3")
        self.assertEqual(_kinds(lessons), ["oom_condition"])
        self.assertLess(lessons[0].confidence, 0.8)  # 文本证据弱于 verdict

    def test_non_oom_text_does_not_emit(self) -> None:
        records = [
            _record("room", verdict=VERDICT_OK,
                    artifacts={"engine_log": "room temperature is fine"}),
        ]
        self.assertEqual(extract_lessons(records, None, "r3"), [])


class TestWinnerFamily(unittest.TestCase):
    def test_faster_family_with_equal_throughput_wins(self) -> None:
        baseline = _record("base", seqs=64, e2e=6000.0, throughput=10.0)
        records = [
            _record("hi1", seqs=128, e2e=5000.0, throughput=10.2),
            _record("hi2", seqs=128, e2e=5200.0, throughput=10.1),
        ]
        lessons = extract_lessons(records, baseline, "r4")
        winner = _by_kind(lessons, "winner_family")
        self.assertEqual(len(winner), 1)
        self.assertEqual(winner[0].evidence, ["hi1", "hi2"])
        self.assertIn("seqs_ge_97", winner[0].lesson_id)
        self.assertIn("anchor", winner[0].action)

    def test_throughput_regression_disqualifies_winner(self) -> None:
        baseline = _record("base", seqs=64, e2e=6000.0, throughput=10.0)
        records = [
            _record("hi1", seqs=128, e2e=4000.0, throughput=8.0),
            _record("hi2", seqs=128, e2e=4200.0, throughput=8.1),
        ]
        lessons = extract_lessons(records, baseline, "r4")
        self.assertFalse(_by_kind(lessons, "winner_family"))


class TestPredictorBias(unittest.TestCase):
    def test_systematic_overprediction_emits_lesson(self) -> None:
        records = [
            _record("p1", e2e=6000.0, artifacts={"predicted": {"e2e_p99": 5000.0}}),
            _record("p2", e2e=5900.0, artifacts={"predicted": {"e2e_p99": 4800.0}}),
        ]
        lessons = extract_lessons(records, None, "r5")
        bias = _by_kind(lessons, "predictor_bias")
        self.assertEqual(len(bias), 1)
        lesson = bias[0]
        self.assertEqual(lesson.evidence, ["p1", "p2"])
        self.assertIn("under-predicts", lesson.condition)
        self.assertIn("multiply predicted e2e_p99", lesson.action)

    def test_inline_predicted_metric_is_supported(self) -> None:
        records = [
            _record("p1", e2e=6000.0, metrics={"predicted_e2e_p99": 5000.0}),
            _record("p2", e2e=6000.0, metrics={"predicted_e2e_p99": 5100.0}),
        ]
        self.assertEqual(_kinds(extract_lessons(records, None, "r5")), ["predictor_bias"])

    def test_small_bias_is_ignored(self) -> None:
        records = [
            _record("p1", e2e=6000.0, artifacts={"predicted": {"e2e_p99": 5800.0}}),
            _record("p2", e2e=6000.0, artifacts={"predicted": {"e2e_p99": 5900.0}}),
        ]
        self.assertEqual(_kinds(extract_lessons(records, None, "r5")), [])
        self.assertEqual(PREDICTOR_BIAS_THRESHOLD, 0.15)

    def test_no_prediction_means_no_lesson(self) -> None:
        records = [_record("p1", e2e=6000.0), _record("p2", e2e=5900.0)]
        self.assertEqual(extract_lessons(records, None, "r5"), [])


class TestDeterminismAndEdgeCases(unittest.TestCase):
    def test_same_input_same_output(self) -> None:
        baseline = _record("base", seqs=64, e2e=6000.0, throughput=10.0)
        records = [
            _record("low1", seqs=16, e2e=7000.0, throughput=6.0),
            _record("low2", seqs=24, e2e=7100.0, throughput=6.1),
            _record("hi1", seqs=128, e2e=5000.0, throughput=10.5),
            _record("hi2", seqs=128, e2e=5100.0, throughput=10.4),
            _record("boom", seqs=128, util=0.92, verdict=VERDICT_OOM),
        ]
        first = extract_lessons(records, baseline, "r6")
        second = extract_lessons(list(records), baseline, "r6")
        self.assertEqual([l.to_dict() for l in first], [l.to_dict() for l in second])
        ids = [l.lesson_id for l in first]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(l.evidence for l in first))

    def test_empty_and_missing_baseline(self) -> None:
        self.assertEqual(extract_lessons([], None, "r0"), [])
        baseline = _record("base", seqs=64, throughput=10.0, e2e=6000.0)
        records = [_record("low", seqs=16, throughput=1.0, e2e=9000.0)]
        # 没有 baseline 时性能类规则全部跳过
        self.assertEqual(extract_lessons(records, None, "r0"), [])
        # baseline 存在但只有一个低并发样本时仍然不下结论
        self.assertEqual(extract_lessons(records, baseline, "r0"), [])

    def test_lessons_from_records_loaded_from_sqlite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mvp.db"
            init_db(db)
            baseline = _record("base", seqs=64, throughput=9.5, e2e=7200.0)
            insert_run(db, baseline)
            for record in synthetic_records(6):
                insert_run(db, record)
            rows = list_runs(db)
            lessons = extract_lessons(rows, baseline, "r7")
            self.assertTrue(lessons)
            self.assertIn("winner_family", _kinds(lessons))
            for lesson in lessons:
                self.assertTrue(lesson.evidence)
                self.assertTrue(lesson.lesson_id.startswith("L-r7-"))


if __name__ == "__main__":
    unittest.main()
