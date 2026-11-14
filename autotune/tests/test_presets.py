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
        self.assertTrue(lc[0].is_strict_lossless())
        self.assertEqual(lc[0].evidence["strict_rows"], "10/10")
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

    def test_as_candidates_marks_source_and_copies_policy(self) -> None:
        cands = presets.as_candidates("short_chat", ["short_chat_strict_safe_m78"])
        self.assertEqual(len(cands), 1)
        c = cands[0]
        self.assertEqual(c.id, "preset_short_chat_strict_safe_m78")
        self.assertEqual(c.source, "preset")
        self.assertTrue(c.reason.startswith("preset:"))
        # 候选里的 policy 必须是副本，改动不能污染 preset
        c.policy.max_num_seqs = 8
        self.assertEqual(presets.get("short_chat_strict_safe_m78").policy.max_num_seqs, 128)

    def test_as_candidates_defaults_to_recommended(self) -> None:
        cands = presets.as_candidates("long_context")
        self.assertEqual([c.id for c in cands], ["preset_long_context_strict_safe_m78"])
        self.assertEqual(presets.as_candidates("no_such_workload"), [])

    def test_agent_tool_default_is_zero_vram_cost(self) -> None:
        items = presets.recommended("agent_tool")
        self.assertEqual(items[0].name, "agent_tool_b16s24m85")
        self.assertAlmostEqual(items[0].policy.gpu_memory_utilization, 0.85)
        self.assertEqual(items[0].policy.max_num_seqs, 24)
        self.assertLess(items[0].evidence["delta_e2e_p99_pct"], -35.0)
        self.assertEqual(items[0].evidence["delta_vram_pct"], 0.0)

    def test_as_candidates_rejects_workload_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            presets.as_candidates("agent_tool", ["short_chat_strict_safe_m78"])

    def test_cli_parses_preset_flag(self) -> None:
        from autotune.__main__ import build_parser

        args = build_parser().parse_args(
            ["run", "--workload", "short_chat", "--preset", "short_chat_strict_safe_m78",
             "--preset", "short_chat_high_gain_c004"]
        )
        self.assertEqual(args.preset, ["short_chat_strict_safe_m78", "short_chat_high_gain_c004"])


if __name__ == "__main__":
    unittest.main()
