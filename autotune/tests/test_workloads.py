"""workloads.py 测试：只检查画像与路径存在性，不读 trace 大文件、不碰 GPU。"""
from __future__ import annotations

import unittest
from pathlib import Path

from autotune import config
from autotune.contracts import WorkloadProfile
from autotune.workloads import (
    AGENT_TOOL,
    LONG_CONTEXT,
    SHORT_CHAT,
    list_workloads,
    load_workload,
    trace_exists,
    workload_note,
)


class TestListWorkloads(unittest.TestCase):
    def test_contains_required_three(self) -> None:
        names = list_workloads()
        self.assertIn(SHORT_CHAT, names)
        self.assertIn(AGENT_TOOL, names)
        self.assertIn(LONG_CONTEXT, names)

    def test_stable_order(self) -> None:
        self.assertEqual(list_workloads(), list_workloads())

    def test_returns_plain_list(self) -> None:
        names = list_workloads()
        self.assertIsInstance(names, list)
        self.assertTrue(all(isinstance(n, str) for n in names))


class TestLoadWorkload(unittest.TestCase):
    def test_short_chat(self) -> None:
        p = load_workload("short_chat")
        self.assertIsInstance(p, WorkloadProfile)
        self.assertEqual(p.name, "short_chat")
        self.assertEqual(p.max_model_len, 8192)
        self.assertEqual(p.mode, "closed")
        self.assertEqual(p.concurrency, 64)
        self.assertEqual(p.limit, 120)
        self.assertEqual(Path(p.trace).name, "short_chat_1000.jsonl")

    def test_agent_tool(self) -> None:
        p = load_workload("agent_tool")
        self.assertEqual(p.name, "agent_tool")
        self.assertEqual(p.max_model_len, 32768)
        self.assertEqual(p.mode, "session")
        self.assertEqual(p.limit, 60)
        self.assertEqual(Path(p.trace).name, "agent_tool_tau_20x3.jsonl")
        self.assertGreater(p.concurrency, 0)

    def test_long_context(self) -> None:
        p = load_workload("long_context")
        self.assertEqual(p.name, "long_context")
        self.assertEqual(p.max_model_len, 32768)
        self.assertEqual(p.mode, "closed")
        self.assertGreater(p.limit, 0)
        # 主 trace 存在时必须是 SWE 长上下文；否则允许标注过的回退。
        primary = Path(config.ROOT) / "data" / "swe_issue_long_10.jsonl"
        expected = "swe_issue_long_10.jsonl" if primary.is_file() else "short_chat_1000.jsonl"
        self.assertEqual(Path(p.trace).name, expected)

    def test_unknown_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            load_workload("no_such_workload")
        with self.assertRaises(KeyError):
            load_workload("")
        with self.assertRaises(KeyError):
            load_workload(123)  # type: ignore[arg-type]

    def test_trace_path_is_absolute_under_data(self) -> None:
        for name in list_workloads():
            p = load_workload(name)
            path = Path(p.trace)
            self.assertTrue(path.is_absolute(), p.trace)
            self.assertTrue(
                str(path).startswith(str(Path(config.ROOT) / "data")),
                p.trace,
            )

    def test_trace_files_exist(self) -> None:
        # 只判断存在性，不读内容。
        for name in list_workloads():
            p = load_workload(name)
            self.assertTrue(Path(p.trace).is_file(), p.trace)
            self.assertTrue(trace_exists(p), p.trace)

    def test_metrics_populated_and_isolated(self) -> None:
        p1 = load_workload("short_chat")
        self.assertTrue(p1.metrics)
        self.assertIn("e2e_p99", p1.metrics)
        p1.metrics.append("dirty")
        p2 = load_workload("short_chat")
        self.assertNotIn("dirty", p2.metrics)

    def test_roundtrip(self) -> None:
        p = load_workload("agent_tool")
        d = p.to_dict()
        self.assertEqual(d["trace"], p.trace)
        self.assertEqual(WorkloadProfile.from_dict(d).to_dict(), d)

    def test_note_mentions_fallback_for_long_context(self) -> None:
        note = workload_note("long_context")
        self.assertIn("实际 trace", note)
        self.assertIn(Path(load_workload("long_context").trace).name, note)

    def test_note_unknown(self) -> None:
        with self.assertRaises(KeyError):
            workload_note("nope")


if __name__ == "__main__":
    unittest.main()
