"""watcher 的纯函数与状态机测试（不依赖 GPU/网络）。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from autotune import watch
from autotune.watch import (
    GpuStatus,
    build_mvp_argv,
    is_free,
    parse_compute_apps,
    parse_gpu_query,
    select_free,
)


class TestParsing(unittest.TestCase):
    def test_parse_gpu_query(self) -> None:
        text = "0, GPU-aaa, 51779, 100\n1, GPU-bbb, 1024, 0\n"
        rows = parse_gpu_query(text)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0].index, 0)
        self.assertEqual(rows[0].memory_used_mib, 51779)
        self.assertEqual(rows[1].utilization, 0)

    def test_parse_compute_apps(self) -> None:
        text = "GPU-aaa, 123, 1800\nGPU-aaa, 456, 2048\nGPU-bbb, 789, 56672\n"
        totals = parse_compute_apps(text)
        self.assertEqual(totals["GPU-aaa"], 3848)
        self.assertEqual(totals["GPU-bbb"], 56672)

    def test_is_free_and_select(self) -> None:
        busy = GpuStatus(0, "GPU-a", 51779, 100, 51779)
        free = GpuStatus(1, "GPU-b", 1024, 0, 1024)
        self.assertFalse(is_free(busy))
        self.assertTrue(is_free(free))
        chosen = select_free([busy, free])
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen.index, 1)
        self.assertIsNone(select_free([busy]))
        # 显存低但利用率高，不算空闲
        self.assertFalse(is_free(GpuStatus(0, "GPU-c", 1024, 100, 1024)))


class TestBuildCommand(unittest.TestCase):
    def test_build_mvp_argv(self) -> None:
        out = Path("/tmp/run_x")
        cmd = build_mvp_argv("python3", 1, 8011, out, no_sanity=True,
                             model="/m", vllm_bin="/v", root="/r")
        self.assertIn("--no-sanity", cmd)
        self.assertIn("--gpu", cmd)
        self.assertIn("8011", cmd)
        self.assertIn("--db", cmd)
        self.assertIn(str(out / "mvp.db"), cmd)
        self.assertIn("/m", cmd)
        self.assertIn("/v", cmd)
        self.assertIn("/r", cmd)


class TestStateMachine(unittest.TestCase):
    def test_once_busy_returns_1(self) -> None:
        busy = [GpuStatus(0, "GPU-a", 51779, 100, 51779)]
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(watch, "sample_gpus", return_value=busy):
            self.assertEqual(watch.main(["--once", "--runs-root", tmp]), 1)

    def test_once_free_returns_0(self) -> None:
        free = [GpuStatus(1, "GPU-b", 1024, 0, 1024)]
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(watch, "sample_gpus", return_value=free):
            self.assertEqual(watch.main(["--once", "--runs-root", tmp]), 0)

    def test_dry_run_after_stable_free(self) -> None:
        free = [GpuStatus(1, "GPU-b", 1024, 0, 1024)]
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(watch, "sample_gpus", return_value=free), \
                mock.patch.object(watch.runtime_guard, "preflight", return_value=(True, "ok")), \
                mock.patch.object(watch, "_choose_port", return_value=8011):
            code = watch.main([
                "--dry-run", "--stable-checks", "1", "--runs-root", tmp,
                "--interval-s", "1",
            ])
            self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
