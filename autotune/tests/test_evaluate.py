"""evaluate.py 离线单测：fake 闭环、失败分类、预算/跳过、1:1 返回。

不依赖 GPU/网络：真实路径的 preflight / gpu_lock / 策略落盘全部打桩，
launch / 就绪轮询 / run_baseline 由 `_StubEvaluator` 覆写，绝不会起 vLLM。
"""
from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from autotune.contracts import (
    SOURCE_ANCHOR,
    SOURCE_BASELINE,
    VERDICT_BOOT_FAIL,
    VERDICT_INVALID,
    VERDICT_LOSSLESS_FAIL,
    VERDICT_OK,
    VERDICT_OOM,
    VERDICT_SKIPPED,
    VERDICT_TIMEOUT,
    Candidate,
    Policy,
)
from autotune.evaluate import (
    REQUIRED_METRICS,
    Evaluator,
    fake_evaluate,
    run_candidates,
)

SUMMARY = {
    "请求数": 120,
    "完成数": 118,
    "失败数": 2,
    "请求吞吐_rps": 25.123,
    "输出token吞吐_tps": 4321.5,
    "首token_ms": {"p50": 210.0, "p95": 450.0, "p99": 810.0},
    "完成_ms": {"p50": 2200.0, "p95": 3800.0, "p99": 5000.0},
    "ITL均值_中位": 12.5,
    "显存峰值_GB": 70.25,
}


def make_candidate(cid: str = "c000", source: str = SOURCE_ANCHOR, **policy_kw) -> Candidate:
    return Candidate(id=cid, policy=Policy(**policy_kw), source=source)


@contextmanager
def _null_lock(path, timeout_s=60):
    """替身 GPU 锁：不碰文件系统/不阻塞。"""
    yield None


class TestFakeEvaluate(unittest.TestCase):
    def test_required_metrics_and_verdict(self) -> None:
        result = fake_evaluate(make_candidate("c000"))
        self.assertEqual(result.verdict, VERDICT_OK)
        self.assertEqual(result.candidate_id, "c000")
        self.assertEqual(result.artifacts, {"fake": True})
        self.assertTrue(result.run_id)
        for key in REQUIRED_METRICS:
            self.assertIn(key, result.metrics, f"缺少指标 {key}")
        self.assertEqual(result.metrics["failures"], 0)
        self.assertEqual(result.metrics["sanity_lossless"], True)

    def test_deterministic(self) -> None:
        candidate = make_candidate("c007", max_num_seqs=96, block_size=32)
        first = fake_evaluate(candidate)
        second = fake_evaluate(candidate)
        self.assertEqual(first.metrics, second.metrics)
        self.assertEqual(first.run_id, second.run_id)
        self.assertEqual(first.verdict, second.verdict)

    def test_policy_sensitivity(self) -> None:
        base = fake_evaluate(make_candidate("c000")).metrics
        high_conc = fake_evaluate(make_candidate("c001", max_num_seqs=96)).metrics
        offload = fake_evaluate(
            make_candidate("c002", kv_offloading_size_gib=16.0)).metrics
        more_vram = fake_evaluate(
            make_candidate("c003", gpu_memory_utilization=0.92)).metrics

        self.assertLess(high_conc["e2e_p99"], base["e2e_p99"])
        self.assertGreater(high_conc["throughput_rps"], base["throughput_rps"])
        self.assertGreater(offload["e2e_p99"], base["e2e_p99"])
        self.assertGreater(more_vram["vram_peak_gb"], base["vram_peak_gb"])
        for metrics in (base, high_conc, offload, more_vram):
            self.assertGreater(metrics["e2e_p99"], 0)
            self.assertGreater(metrics["throughput_rps"], 0)

    def test_out_dir_writes_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = fake_evaluate(make_candidate("c009"), out_dir=tmp)
            path = Path(tmp) / "c009_fake_result.json"
            self.assertTrue(path.is_file())
            self.assertEqual(result.artifacts["fake"], True)
            self.assertEqual(result.artifacts["result_path"], str(path))
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["metrics"], result.metrics)


class TestFakeRunner(unittest.TestCase):
    def test_one_to_one_with_input_order(self) -> None:
        candidates = [
            make_candidate("c000"),
            make_candidate("c001", source="mutation", max_num_seqs=96),
            make_candidate("c002", source="diverse", block_size=64),
            make_candidate("c003", source="random", gpu_memory_utilization=0.80),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            results = run_candidates(
                ":memory:", candidates, fake=True,
                runs_dir=str(Path(tmp) / "runs"),
            )
        self.assertEqual(len(results), len(candidates))
        self.assertEqual([r.candidate_id for r in results],
                         [c.id for c in candidates])
        self.assertTrue(all(r.verdict == VERDICT_OK for r in results))
        self.assertEqual(len({r.run_id for r in results}), len(candidates))
        for c, r in zip(candidates, results):
            self.assertEqual(r.metrics, fake_evaluate(c).metrics)


class _StubEvaluator(Evaluator):
    """真实路径的可控替身：所有外部副作用都在这里截断。"""

    def __init__(self, tmpdir: str, **kwargs) -> None:
        defaults = dict(
            db_path=":memory:",
            workload="short_chat",
            fake=False,
            budget_min=90,
            limit=8,
            sanity=False,
            port=18010,
            gpu=1,
            min_run_s=1.0,
            gpu_release_wait_s=0.0,
            config_dir=str(Path(tmpdir) / "configs"),
            runs_dir=str(Path(tmpdir) / "runs"),
            lock_path=str(Path(tmpdir) / "gpu.lock"),
            trace=str(Path(tmpdir) / "trace.jsonl"),
            repo_root=tmpdir,
        )
        defaults.update(kwargs)
        super().__init__(**defaults)
        self.preflight_result = (True, "ok")
        self.verify_result = (True, "ok")
        self.launch_result = (4242, ["python", "-m", "engine.runtime.launch"], 0, "pid=4242")
        self.ready_result = (True, 12.5, "")
        self.sanity_result = (True, "")
        self.baseline_mode = "ok"        # ok | tuple | no_summary | error
        self.baseline_tuple = (0, "", "", False)
        self.preflight_calls = 0
        self.launch_calls = 0
        self.teardown: list = []
        self.baseline_calls: list = []
        self.sanity_calls = 0

    def _preflight(self):
        self.preflight_calls += 1
        return self.preflight_result

    def _verify_config(self, config_path):
        return self.verify_result

    def _start_engine(self, config_path, run_dir):
        self.launch_calls += 1
        return self.launch_result

    def _wait_ready(self, pid, timeout_s):
        return self.ready_result

    def _check_sanity(self, candidate):
        self.sanity_calls += 1
        return self.sanity_result

    def _run_baseline(self, subset, label, run_dir, timeout_s):
        self.baseline_calls.append({
            "subset": str(subset), "label": label,
            "run_dir": str(run_dir), "timeout_s": timeout_s,
        })
        if self.baseline_mode == "tuple":
            return self.baseline_tuple
        if self.baseline_mode == "no_summary":
            return 0, "", "", False
        if self.baseline_mode == "error":
            raise RuntimeError("benchmark 爆了")
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        (Path(run_dir) / f"{label}_summary.json").write_text(
            json.dumps(SUMMARY, ensure_ascii=False), encoding="utf-8")
        return 0, "", "", False

    def _stop_engine(self, pid):
        self.teardown.append(pid)


class TestRealPathClassification(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = self._tmp.name
        trace = Path(self.tmpdir) / "trace.jsonl"
        trace.write_text(
            "\n".join([
                json.dumps({"请求": "short_chat/0000"}),
                json.dumps({"请求": "short_chat/0001"}),
            ]) + "\n",
            encoding="utf-8",
        )
        self._patches = [
            mock.patch("autotune.evaluate.runtime_guard.write_policy_config"),
            mock.patch("autotune.evaluate.runtime_guard.gpu_lock", new=_null_lock),
        ]
        for patch in self._patches:
            patch.start()
        self.addCleanup(self._tmp.cleanup)
        for patch in reversed(self._patches):
            self.addCleanup(patch.stop)

    def stub(self, **kwargs) -> _StubEvaluator:
        return _StubEvaluator(self.tmpdir, **kwargs)

    def test_ok_maps_summary_and_tears_down(self) -> None:
        evaluator = self.stub()
        candidate = make_candidate("c000")
        result = evaluator.evaluate(candidate)

        self.assertEqual(result.verdict, VERDICT_OK, result.error)
        self.assertEqual(result.candidate_id, "c000")
        self.assertEqual(result.metrics["ttft_p50"], 210.0)
        self.assertEqual(result.metrics["ttft_p99"], 810.0)
        self.assertEqual(result.metrics["e2e_p50"], 2200.0)
        self.assertEqual(result.metrics["e2e_p99"], 5000.0)
        self.assertEqual(result.metrics["throughput_rps"], 25.123)
        self.assertEqual(result.metrics["output_tps"], 4321.5)
        self.assertEqual(result.metrics["itl_mean"], 12.5)
        self.assertEqual(result.metrics["vram_peak_gb"], 70.25)
        self.assertEqual(result.metrics["failures"], 2)
        self.assertEqual(result.metrics["boot_s"], 12.5)
        self.assertIsNone(result.metrics["sanity_lossless"])
        for key in REQUIRED_METRICS:
            self.assertIn(key, result.metrics)

        self.assertEqual(evaluator.teardown, [4242])
        self.assertEqual(evaluator.baseline_calls[0]["label"], "mvp_c000")
        self.assertTrue(Path(result.artifacts["trace_subset"]).is_file())
        self.assertTrue(Path(result.artifacts["summary"]).is_file())
        self.assertFalse(result.artifacts["fake"])
        self.assertTrue(result.argv)
        self.assertIn("budget_min", result.budget)
        self.assertEqual(result.budget["budget_min"], 90)

    def test_sanity_lossless_true_passes(self) -> None:
        evaluator = self.stub(sanity=True)
        evaluator.sanity_result = (True, "sanity 一致")
        result = evaluator.evaluate(make_candidate("c001", source=SOURCE_BASELINE))
        self.assertEqual(result.verdict, VERDICT_OK, result.error)
        self.assertEqual(result.metrics["sanity_lossless"], True)
        self.assertEqual(evaluator.sanity_calls, 1)

    def test_sanity_mismatch_is_lossless_fail(self) -> None:
        evaluator = self.stub(sanity=True)
        evaluator.sanity_result = (False, "sanity 输出与参考不一致（prompt 序号 [1]）")
        result = evaluator.evaluate(make_candidate("c002", max_num_seqs=96))
        self.assertEqual(result.verdict, VERDICT_LOSSLESS_FAIL)
        self.assertIn("sanity", result.error)
        self.assertEqual(evaluator.teardown, [4242])
        self.assertEqual(evaluator.baseline_calls, [])

    def test_launch_nonzero_is_boot_fail(self) -> None:
        evaluator = self.stub()
        evaluator.launch_result = (None, ["python"], 2, "Error: model path not found")
        result = evaluator.evaluate(make_candidate("c003"))
        self.assertEqual(result.verdict, VERDICT_BOOT_FAIL)
        self.assertIn("启动失败", result.error)
        self.assertEqual(evaluator.teardown, [])

    def test_ready_oom_is_oom(self) -> None:
        evaluator = self.stub()
        evaluator.ready_result = (False, 30.0, "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate")
        result = evaluator.evaluate(make_candidate("c004"))
        self.assertEqual(result.verdict, VERDICT_OOM)
        self.assertEqual(evaluator.teardown, [4242])

    def test_ready_timeout_is_boot_fail(self) -> None:
        evaluator = self.stub()
        evaluator.ready_result = (False, 240.0, "connection refused")
        result = evaluator.evaluate(make_candidate("c005"))
        self.assertEqual(result.verdict, VERDICT_BOOT_FAIL)
        self.assertIn("未就绪", result.error)

    def test_replay_timeout(self) -> None:
        evaluator = self.stub()
        evaluator.baseline_mode = "tuple"
        evaluator.baseline_tuple = (None, "", "", True)
        result = evaluator.evaluate(make_candidate("c006"))
        self.assertEqual(result.verdict, VERDICT_TIMEOUT)
        self.assertEqual(evaluator.teardown, [4242])

    def test_benchmark_nonzero_is_invalid(self) -> None:
        evaluator = self.stub()
        evaluator.baseline_mode = "tuple"
        evaluator.baseline_tuple = (2, "", "harness exploded", False)
        result = evaluator.evaluate(make_candidate("c007"))
        self.assertEqual(result.verdict, VERDICT_INVALID)
        self.assertIn("run_baseline", result.error)

    def test_missing_summary_is_invalid(self) -> None:
        evaluator = self.stub()
        evaluator.baseline_mode = "no_summary"
        result = evaluator.evaluate(make_candidate("c008"))
        self.assertEqual(result.verdict, VERDICT_INVALID)
        self.assertIn("汇总文件", result.error)

    def test_unexpected_exception_still_tears_down(self) -> None:
        evaluator = self.stub()
        evaluator.baseline_mode = "error"
        result = evaluator.evaluate(make_candidate("c009"))
        self.assertEqual(result.verdict, VERDICT_INVALID)
        self.assertIn("benchmark", result.error)
        self.assertEqual(evaluator.teardown, [4242])

    def test_invalid_policy_short_circuits(self) -> None:
        evaluator = self.stub()
        candidate = make_candidate("c010", block_size=7)
        result = evaluator.evaluate(candidate)
        self.assertEqual(result.verdict, VERDICT_INVALID)
        self.assertIn("配置非法", result.error)
        self.assertEqual(evaluator.preflight_calls, 0)
        self.assertEqual(evaluator.launch_calls, 0)

    def test_invalid_flag_short_circuits(self) -> None:
        evaluator = self.stub()
        candidate = make_candidate("c011")
        candidate.valid = False
        candidate.reason = "违反约束"
        result = evaluator.evaluate(candidate)
        self.assertEqual(result.verdict, VERDICT_INVALID)
        self.assertIn("违反约束", result.error)
        self.assertEqual(evaluator.preflight_calls, 0)

    def test_preflight_failure_is_invalid(self) -> None:
        evaluator = self.stub()
        evaluator.preflight_result = (False, "GPU 1 已用 9000 MiB")
        result = evaluator.evaluate(make_candidate("c012"))
        self.assertEqual(result.verdict, VERDICT_INVALID)
        self.assertIn("preflight", result.error)
        self.assertEqual(evaluator.launch_calls, 0)

    def test_whitelist_failure_is_invalid(self) -> None:
        evaluator = self.stub()
        evaluator.verify_result = (False, "越界路径: bench/x.py")
        result = evaluator.evaluate(make_candidate("c013"))
        self.assertEqual(result.verdict, VERDICT_INVALID)
        self.assertIn("白名单", result.error)
        self.assertEqual(evaluator.launch_calls, 0)

    def test_lock_timeout_is_timeout(self) -> None:
        evaluator = self.stub()
        with mock.patch("autotune.evaluate.runtime_guard.gpu_lock",
                        side_effect=TimeoutError("busy")):
            result = evaluator.evaluate(make_candidate("c014"))
        self.assertEqual(result.verdict, VERDICT_TIMEOUT)
        self.assertIn("GPU 锁", result.error)
        self.assertEqual(evaluator.launch_calls, 0)


class _PartialBudgetEvaluator(_StubEvaluator):
    """第一个候选成功后预算归零，用于验证后续候选 skipped。"""

    def __init__(self, tmpdir: str, **kwargs) -> None:
        super().__init__(tmpdir, budget_min=1, min_run_s=0.0, **kwargs)
        self.remaining = 60.0

    def remaining_budget_s(self) -> float:
        return self.remaining

    def _evaluate_locked(self, candidate):
        result = super()._evaluate_locked(candidate)
        self.remaining = 0.0
        return result


class TestBudgetAndSkipping(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = self._tmp.name
        trace = Path(self.tmpdir) / "trace.jsonl"
        trace.write_text(
            "\n".join([
                json.dumps({"请求": "short_chat/0000"}),
                json.dumps({"请求": "short_chat/0001"}),
                json.dumps({"请求": "short_chat/0002"}),
            ]) + "\n",
            encoding="utf-8",
        )
        self._patches = [
            mock.patch("autotune.evaluate.runtime_guard.write_policy_config"),
            mock.patch("autotune.evaluate.runtime_guard.gpu_lock", new=_null_lock),
        ]
        for patch in self._patches:
            patch.start()
        self.addCleanup(self._tmp.cleanup)
        for patch in reversed(self._patches):
            self.addCleanup(patch.stop)

    def test_zero_budget_skips_without_preflight(self) -> None:
        evaluator = _StubEvaluator(self.tmpdir, budget_min=0)
        candidates = [make_candidate(f"c00{i}") for i in range(3)]
        results = evaluator.run(candidates)

        self.assertEqual(len(results), 3)
        self.assertEqual([r.verdict for r in results], [VERDICT_SKIPPED] * 3)
        self.assertEqual([r.candidate_id for r in results], ["c000", "c001", "c002"])
        self.assertTrue(all(r.run_id.startswith("skip_") for r in results))
        self.assertTrue(all(r.budget["exhausted"] for r in results))
        self.assertEqual(evaluator.preflight_calls, 0)
        self.assertEqual(evaluator.launch_calls, 0)
        self.assertEqual(evaluator.teardown, [])

    def test_budget_exhausted_midway_marks_rest_skipped(self) -> None:
        evaluator = _PartialBudgetEvaluator(self.tmpdir)
        candidates = [make_candidate(f"c10{i}") for i in range(3)]
        results = evaluator.run(candidates)

        self.assertEqual(len(results), 3)
        self.assertEqual([r.verdict for r in results],
                         [VERDICT_OK, VERDICT_SKIPPED, VERDICT_SKIPPED])
        self.assertEqual([r.candidate_id for r in results],
                         [c.id for c in candidates])
        self.assertEqual(evaluator.teardown, [4242])
        self.assertEqual(len(evaluator.baseline_calls), 1)

    def test_module_level_run_candidates_respects_zero_budget(self) -> None:
        candidates = [make_candidate("c200"), make_candidate("c201")]
        results = run_candidates(
            ":memory:", candidates,
            budget_min=0, sanity=False,
            config_dir=str(Path(self.tmpdir) / "configs"),
            runs_dir=str(Path(self.tmpdir) / "runs"),
            lock_path=str(Path(self.tmpdir) / "gpu.lock"),
            trace=str(Path(self.tmpdir) / "trace.jsonl"),
            repo_root=self.tmpdir,
        )
        self.assertEqual(len(results), len(candidates))
        self.assertEqual([r.verdict for r in results],
                         [VERDICT_SKIPPED, VERDICT_SKIPPED])
        self.assertEqual([r.candidate_id for r in results],
                         [c.id for c in candidates])


class TestSanityReference(unittest.TestCase):
    """真实 _check_sanity 逻辑：baseline 落户参考、后续候选逐字比对。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmpdir = self._tmp.name
        self.runs = Path(self.tmpdir) / "runs"
        Path(self.tmpdir, "trace.jsonl").write_text("{}\n", encoding="utf-8")

    def evaluator(self, outputs: str) -> Evaluator:
        evaluator = Evaluator(
            ":memory:", fake=False, sanity=True, limit=1,
            config_dir=str(Path(self.tmpdir) / "configs"),
            runs_dir=str(self.runs),
            lock_path=str(Path(self.tmpdir) / "gpu.lock"),
            trace=str(Path(self.tmpdir) / "trace.jsonl"),
            repo_root=self.tmpdir,
        )
        evaluator._complete = lambda prompt: outputs  # 不联网
        return evaluator

    def test_non_baseline_cannot_seed_reference(self) -> None:
        verdict, reason = self.evaluator("aa")._check_sanity(
            make_candidate("c000", max_num_seqs=96))
        self.assertIsNone(verdict)
        self.assertIn("无 sanity 参考", reason)
        self.assertFalse((self.runs / "sanity_reference.json").exists())

    def test_default_baseline_anchor_seeds_reference(self) -> None:
        verdict, reason = self.evaluator("aa")._check_sanity(
            make_candidate("c001", source=SOURCE_ANCHOR))
        self.assertIsNone(verdict)
        self.assertIn("参考已写入", reason)
        ref = json.loads((self.runs / "sanity_reference.json").read_text(encoding="utf-8"))
        self.assertEqual(ref["candidate_id"], "c001")
        self.assertEqual(len(ref["outputs"]), 4)

    def test_compare_equal_and_mismatch(self) -> None:
        self.evaluator("aa")._check_sanity(make_candidate("c002"))
        same, _ = self.evaluator("aa")._check_sanity(make_candidate("c003", max_num_seqs=96))
        self.assertIs(same, True)
        diff, reason = self.evaluator("bb")._check_sanity(make_candidate("c004", max_num_seqs=96))
        self.assertIs(diff, False)
        self.assertIn("不一致", reason)


if __name__ == "__main__":
    unittest.main()
