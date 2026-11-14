"""strict_lossless 纯函数测试（不启动 GPU）。"""
from __future__ import annotations

import unittest

from autotune import config
from autotune.strict_lossless import PROMPTS, compare_token_ids, load_trace_prompts


class TestCompareTokenIds(unittest.TestCase):
    def test_equal(self) -> None:
        r = compare_token_ids([1, 2, 3], [1, 2, 3])
        self.assertEqual(r["status"], "pass")
        self.assertEqual(r["mismatches"], 0)
        self.assertIsNone(r["first_diff"])

    def test_diff(self) -> None:
        r = compare_token_ids([1, 2, 3], [1, 9, 3])
        self.assertEqual(r["status"], "fail")
        self.assertEqual(r["first_diff"], 1)
        self.assertEqual(r["mismatches"], 1)

    def test_length_mismatch(self) -> None:
        r = compare_token_ids([1, 2], [1, 2, 3])
        self.assertEqual(r["status"], "fail")
        self.assertEqual(r["n"], 3)
        self.assertEqual(r["first_diff"], 2)

    def test_prompts_nonempty(self) -> None:
        self.assertGreaterEqual(len(PROMPTS), 4)
        self.assertEqual(len(set(PROMPTS)), len(PROMPTS))

    def test_load_trace_prompts(self) -> None:
        trace = config.ROOT / "data" / "short_chat_1000.jsonl"
        self.assertTrue(trace.is_file())
        prompts = load_trace_prompts(str(trace), limit=3)
        self.assertEqual(len(prompts), 3)
        self.assertTrue(all(isinstance(p, str) and p for p in prompts))
        selected = load_trace_prompts(str(trace), rows=[0, 2, 4])
        self.assertEqual(len(selected), 3)
        self.assertEqual(selected[0], prompts[0])


if __name__ == "__main__":
    unittest.main()
