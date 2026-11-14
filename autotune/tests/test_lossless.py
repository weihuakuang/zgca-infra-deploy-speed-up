"""lossless.py 测试：四态、容差、strict、映射/序列对齐；不碰 GPU。"""
from __future__ import annotations

import unittest

from autotune.contracts import (
    LOSSLESS_FAIL,
    LOSSLESS_PASS,
    LOSSLESS_SKIPPED,
    LOSSLESS_TOLERANCE,
    VERDICT_LOSSLESS_FAIL,
    VERDICT_OK,
    VERDICT_SKIPPED,
    LosslessResult,
    Policy,
)
from autotune.lossless import LosslessGate, compare_outputs, lossless_verdict
from autotune.tests.fakes import make_candidate


class TestSkipped(unittest.TestCase):
    def test_no_reference(self) -> None:
        gate = LosslessGate()
        result = gate.check({"outputs": ["a"]})
        self.assertEqual(result.status, LOSSLESS_SKIPPED)
        self.assertEqual(result.diffs, [])
        self.assertIn("参考", result.detail)

    def test_reference_none_explicit(self) -> None:
        result = LosslessGate().check(["a"], None)
        self.assertEqual(result.status, LOSSLESS_SKIPPED)

    def test_candidate_without_outputs(self) -> None:
        candidate = make_candidate("c0", Policy())
        result = LosslessGate().check(candidate, {"outputs": ["a"]})
        self.assertEqual(result.status, LOSSLESS_SKIPPED)
        self.assertIn("候选", result.detail)

    def test_candidate_none(self) -> None:
        result = LosslessGate().check(None, {"outputs": ["a"]})
        self.assertEqual(result.status, LOSSLESS_SKIPPED)

    def test_reference_plain_mapping(self) -> None:
        # 普通 dict 被视为 {请求ID: 输出} 映射，与候选映射逐条比较。
        result = LosslessGate().check({"r1": "x"}, {"r1": "x"})
        self.assertEqual(result.status, LOSSLESS_PASS)

    def test_reference_outputs_none(self) -> None:
        result = LosslessGate().check(["a"], {"outputs": None})
        self.assertEqual(result.status, LOSSLESS_SKIPPED)


class TestPassFail(unittest.TestCase):
    def test_pass_sequence(self) -> None:
        result = LosslessGate().check(["a", "b"], {"outputs": ["a", "b"]})
        self.assertEqual(result.status, LOSSLESS_PASS)
        self.assertEqual(result.diffs, [])
        self.assertTrue(result.detail)

    def test_pass_bare_lists(self) -> None:
        result = LosslessGate().check(["a", "b"], ["a", "b"])
        self.assertEqual(result.status, LOSSLESS_PASS)

    def test_pass_tuple_and_str(self) -> None:
        self.assertEqual(
            LosslessGate().check(("a",), ("a",)).status, LOSSLESS_PASS
        )
        self.assertEqual(LosslessGate().check("a", "a").status, LOSSLESS_PASS)

    def test_pass_empty(self) -> None:
        self.assertEqual(LosslessGate().check([], []).status, LOSSLESS_PASS)

    def test_fail_different(self) -> None:
        result = LosslessGate().check(["a", "b"], ["a", "X"])
        self.assertEqual(result.status, LOSSLESS_FAIL)
        self.assertEqual(result.diffs, [1])

    def test_fail_length_mismatch(self) -> None:
        result = LosslessGate().check(["a"], ["a", "b"])
        self.assertEqual(result.status, LOSSLESS_FAIL)
        self.assertEqual(result.diffs, [1])

    def test_fail_default_tolerance_is_zero(self) -> None:
        result = LosslessGate().check(["a", "b"], ["a", "X"])
        self.assertEqual(result.status, LOSSLESS_FAIL)

    def test_mapping_pass(self) -> None:
        result = LosslessGate().check(
            {"r1": "x", "r2": "y"}, {"r1": "x", "r2": "y"}
        )
        self.assertEqual(result.status, LOSSLESS_PASS)

    def test_mapping_fail_positions_sorted(self) -> None:
        result = LosslessGate().check(
            {"r2": "y", "r1": "x"}, {"r1": "x", "r2": "Z"}
        )
        self.assertEqual(result.status, LOSSLESS_FAIL)
        # 排序后的 key 为 r1, r2，差异在第二个位置。
        self.assertEqual(result.diffs, [1])
        self.assertIn("r2", result.detail)

    def test_mapping_vs_sequence(self) -> None:
        result = LosslessGate().check({"r1": "x"}, ["x"])
        self.assertEqual(result.status, LOSSLESS_FAIL)
        self.assertIn("类型", result.detail)


class TestTolerance(unittest.TestCase):
    def test_within_tolerance(self) -> None:
        gate = LosslessGate(tolerance=0.25)
        result = gate.check(["a", "b", "c", "d"], ["a", "X", "c", "d"])
        self.assertEqual(result.status, LOSSLESS_TOLERANCE)
        self.assertEqual(result.diffs, [1])

    def test_exceeds_tolerance(self) -> None:
        gate = LosslessGate(tolerance=0.2)
        result = gate.check(["a", "b", "c", "d"], ["a", "X", "c", "d"])
        self.assertEqual(result.status, LOSSLESS_FAIL)

    def test_tolerance_one_always_tolerates(self) -> None:
        gate = LosslessGate(tolerance=1.0)
        result = gate.check(["a", "b"], ["X", "Y"])
        self.assertEqual(result.status, LOSSLESS_TOLERANCE)

    def test_tolerance_zero_still_fails(self) -> None:
        gate = LosslessGate(tolerance=0.0)
        result = gate.check(["a", "b"], ["a", "X"])
        self.assertEqual(result.status, LOSSLESS_FAIL)

    def test_invalid_tolerance(self) -> None:
        for bad in (-0.1, 1.5, "0.1", True):
            with self.assertRaises(ValueError):
                LosslessGate(tolerance=bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            compare_outputs(["a"], ["a"], tolerance=2.0)


class TestStrict(unittest.TestCase):
    def test_strict_ignores_tolerance(self) -> None:
        gate = LosslessGate(tolerance=1.0, strict=True)
        result = gate.check(["a", "b"], ["a", "X"])
        self.assertEqual(result.status, LOSSLESS_FAIL)

    def test_check_strict(self) -> None:
        gate = LosslessGate(tolerance=1.0)
        self.assertEqual(gate.check_strict(["a", "b"], ["a", "X"]).status, LOSSLESS_FAIL)
        self.assertEqual(gate.check_strict(["a"], ["a"]).status, LOSSLESS_PASS)

    def test_strict_still_skips_without_reference(self) -> None:
        result = LosslessGate(strict=True).check(["a"])
        self.assertEqual(result.status, LOSSLESS_SKIPPED)


class TestReferenceId(unittest.TestCase):
    def test_reference_id_from_dict(self) -> None:
        result = LosslessGate().check(
            ["a"], {"reference_id": "baseline_run_1", "outputs": ["a"]}
        )
        self.assertEqual(result.reference_id, "baseline_run_1")

    def test_reference_id_from_run_id(self) -> None:
        result = LosslessGate().check(["a"], {"run_id": "run_9", "outputs": ["a"]})
        self.assertEqual(result.reference_id, "run_9")

    def test_gate_reference_id_fallback(self) -> None:
        gate = LosslessGate(reference_id="gate_ref")
        result = gate.check({"r1": "x"}, {"r1": "x"})
        self.assertEqual(result.reference_id, "gate_ref")

    def test_make_reference_shape(self) -> None:
        gate = LosslessGate(reference_id="r0")
        ref = gate.make_reference(["a"])
        self.assertEqual(ref, {"reference_id": "r0", "outputs": ["a"]})
        self.assertEqual(gate.check(["a"], ref).status, LOSSLESS_PASS)


class TestCompareOutputs(unittest.TestCase):
    def test_equal(self) -> None:
        out = compare_outputs(["a", "b"], ["a", "b"])
        self.assertEqual(out["status"], LOSSLESS_PASS)
        self.assertEqual(out["diffs"], [])
        self.assertEqual(out["n"], 2)
        self.assertEqual(out["mismatches"], 0)
        self.assertEqual(out["ratio"], 0.0)

    def test_diffs(self) -> None:
        out = compare_outputs(["a", "b", "c"], ["a", "X", "Y"])
        self.assertEqual(out["status"], LOSSLESS_FAIL)
        self.assertEqual(out["diffs"], [1, 2])
        self.assertEqual(out["mismatches"], 2)

    def test_length_difference(self) -> None:
        out = compare_outputs(["a"], ["a", "b", "c"])
        self.assertEqual(out["n"], 3)
        self.assertEqual(out["diffs"], [1, 2])

    def test_type_mismatch(self) -> None:
        out = compare_outputs({"r1": "x"}, ["x"])
        self.assertEqual(out["status"], LOSSLESS_FAIL)
        self.assertEqual(out["diffs"], [0])

    def test_missing_outputs(self) -> None:
        self.assertEqual(compare_outputs(None, ["a"])["status"], LOSSLESS_SKIPPED)
        self.assertEqual(compare_outputs(["a"], None)["status"], LOSSLESS_SKIPPED)

    def test_tolerance_ratio(self) -> None:
        out = compare_outputs(["a", "b", "c"], ["a", "X", "Y"], tolerance=0.67)
        self.assertEqual(out["status"], LOSSLESS_TOLERANCE)
        self.assertEqual(out["mismatches"], 2)
        self.assertAlmostEqual(out["ratio"], 2 / 3, places=6)

    def test_pure_no_mutation(self) -> None:
        left = ["a", "b"]
        right = ["a", "X"]
        compare_outputs(left, right)
        self.assertEqual(left, ["a", "b"])
        self.assertEqual(right, ["a", "X"])

    def test_mapping_keys_union(self) -> None:
        out = compare_outputs({"r1": "x"}, {"r1": "x", "r2": "y"})
        self.assertEqual(out["status"], LOSSLESS_FAIL)
        self.assertEqual(out["n"], 2)
        self.assertEqual(out["diffs"], [1])


class TestVerdictMapping(unittest.TestCase):
    def test_mapping(self) -> None:
        self.assertEqual(
            lossless_verdict(LosslessResult(status=LOSSLESS_PASS)), VERDICT_OK
        )
        self.assertEqual(
            lossless_verdict(LosslessResult(status=LOSSLESS_TOLERANCE)), VERDICT_OK
        )
        self.assertEqual(
            lossless_verdict(LosslessResult(status=LOSSLESS_FAIL)), VERDICT_LOSSLESS_FAIL
        )
        self.assertEqual(
            lossless_verdict(LosslessResult(status=LOSSLESS_SKIPPED)), VERDICT_SKIPPED
        )

    def test_result_roundtrip(self) -> None:
        result = LosslessGate(tolerance=0.5).check(
            ["a", "b"], {"reference_id": "r1", "outputs": ["a", "X"]}
        )
        d = result.to_dict()
        self.assertEqual(d["status"], LOSSLESS_TOLERANCE)
        self.assertEqual(LosslessResult.from_dict(d).to_dict(), d)


if __name__ == "__main__":
    unittest.main()
