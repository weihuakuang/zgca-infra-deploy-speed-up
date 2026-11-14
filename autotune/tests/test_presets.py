"""presets 的契约测试：不许把“非全量 strict”写成“无损”。"""
from __future__ import annotations

import unittest

from autotune import presets, space


class TestPresets(unittest.TestCase):
    def test_all_presets_validate_against_their_workload(self) -> None:
        for name, preset in presets.PRESETS.items():
            with self.subTest(preset=name):
                ok, why = space.validate_with_workload(preset.policy, preset.workload)
                self.assertTrue(ok, f"{name}: {why}")

    def test_strict_status_enum(self) -> None:
        for name, preset in presets.PRESETS.items():
            with self.subTest(preset=name):
                self.assertIn(preset.strict_status, {"pass", "partial", "untested"})
                self.assertTrue(preset.sources, f"{name} 必须有证据路径")
                self.assertTrue(preset.evidence, f"{name} 必须有指标")

    def test_only_pass_is_strict_lossless(self) -> None:
        c004 = presets.get("short_chat_high_gain_c004")
        self.assertFalse(c004.is_strict_lossless())
        self.assertEqual(c004.strict_status, "partial")
        self.assertEqual(c004.evidence["strict_fail_rows"], [6, 27, 33, 54, 99])

        m78 = presets.get("short_chat_strict_safe_m78")
        self.assertTrue(m78.is_strict_lossless())
        self.assertEqual(m78.policy.max_num_batched_tokens, 8192)
        self.assertAlmostEqual(m78.policy.gpu_memory_utilization, 0.78)
        self.assertEqual(m78.policy.max_num_seqs, 128)

    def test_recommended_puts_strict_pass_first(self) -> None:
        items = presets.recommended("short_chat")
        self.assertEqual(items[0].strict_status, "pass")
        self.assertEqual(items[0].name, "short_chat_strict_safe_m78")
        lc = presets.recommended("long_context")
        self.assertEqual([p.name for p in lc], ["long_context_strict_safe_m78"])
        self.assertEqual(presets.recommended("no_such_workload"), [])

    def test_get_unknown_lists_choices(self) -> None:
        with self.assertRaises(KeyError) as ctx:
            presets.get("nope")
        self.assertIn("可选", str(ctx.exception))

    def test_to_dict_is_a_copy(self) -> None:
        p = presets.get("short_chat_strict_safe_m78")
        d = p.to_dict()
        d["policy"]["max_num_seqs"] = 8
        d["evidence"]["throughput_rps"] = -1
        self.assertEqual(p.policy.max_num_seqs, 128)
        self.assertGreater(p.evidence["throughput_rps"], 0)

    def test_describe_mentions_strict(self) -> None:
        for name, preset in presets.PRESETS.items():
            with self.subTest(preset=name):
                text = presets.describe(preset)
                self.assertIn(name, text)
                self.assertIn("strict=", text)


if __name__ == "__main__":
    unittest.main()
