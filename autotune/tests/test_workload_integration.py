"""Evaluator 与 workload profile 的集成测试（不启动 GPU）。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from autotune.evaluate import Evaluator


class TestWorkloadIntegration(unittest.TestCase):
    def test_short_chat_profile(self) -> None:
        ev = Evaluator(db_path=":memory:", workload="short_chat", fake=True)
        self.assertEqual(ev.mode, "closed")
        self.assertEqual(ev.concurrency, 64)
        self.assertEqual(ev.limit, 120)
        self.assertTrue(ev.trace.endswith("short_chat_1000.jsonl"))

    def test_agent_tool_profile(self) -> None:
        ev = Evaluator(db_path=":memory:", workload="agent_tool", fake=True)
        self.assertEqual(ev.mode, "session")
        self.assertEqual(ev.concurrency, 20)
        self.assertEqual(ev.limit, 60)
        self.assertTrue(ev.trace.endswith("agent_tool_tau_20x3.jsonl"))
        argv = ev._bench_argv(Path("/tmp/trace.jsonl"), "lbl", Path("/tmp"), 60.0)
        self.assertIn("--mode", argv)
        self.assertEqual(argv[argv.index("--mode") + 1], "session")
        self.assertEqual(argv[argv.index("--concurrency") + 1], "20")

    def test_explicit_overrides(self) -> None:
        ev = Evaluator(db_path=":memory:", workload="agent_tool", fake=True,
                       mode="closed", concurrency=8, limit=10, trace="/x/y.jsonl")
        self.assertEqual(ev.mode, "closed")
        self.assertEqual(ev.concurrency, 8)
        self.assertEqual(ev.limit, 10)
        self.assertEqual(ev.trace, "/x/y.jsonl")


if __name__ == "__main__":
    unittest.main()
