"""strict_lossless 纯函数测试（不启动 GPU）。"""
from __future__ import annotations

import unittest

from autotune.strict_lossless import PROMPTS, compare_token_ids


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


if __name__ == "__main__":
    unittest.main()
