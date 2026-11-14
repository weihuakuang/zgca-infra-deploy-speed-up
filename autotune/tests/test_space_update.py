"""space.py v0.5 扩展单测：空间快照、权重更新、冻结、版本链、YAML 往返。

不依赖 GPU / 网络 / 真实评估；lesson 全部是合成数据，不调用 analyze.py。
"""
from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict

from autotune import config
from autotune.contracts import Lesson, Policy, SpaceSnapshot
from autotune.space import (
    HIGH_CONC_MIN_SEQS,
    FIELD_ORDER,
    Space,
    anchors,
    canonical,
    kv_budget,
    mutate,
    validate,
)

ROOT = Path(__file__).resolve().parents[2]
YAML_PATH = ROOT / "autotune" / "search_space.yaml"


def lesson(kind: str, text: str, lesson_id: str = "l001", **kwargs: Any) -> Lesson:
    return Lesson(
        lesson_id=lesson_id,
        round_id=kwargs.get("round_id", "r1"),
        kind=kind,
        condition=kwargs.get("condition", text),
        action=kwargs.get("action", ""),
        expected_effect=kwargs.get("expected_effect", ""),
        confidence=kwargs.get("confidence", 0.8),
        evidence=kwargs.get("evidence", ["run_1"]),
    )


def baseline() -> Policy:
    return Policy(
        block_size=16,
        max_num_seqs=64,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=True,
        kv_offloading_size_gib=0.0,
        max_model_len=8192,
    )


class SearchSpaceYamlTest(unittest.TestCase):
    def test_yaml_values_align_with_config(self) -> None:
        space = Space.from_yaml(YAML_PATH)
        self.assertEqual(space.workload, "short_chat")
        self.assertEqual(space.version, "ss-0000")
        self.assertEqual(space.parent, "")
        for name, values in config.SEARCH_SPACE.items():
            with self.subTest(field=name):
                spec = space.fields[name]
                self.assertTrue(spec["enabled"])
                self.assertEqual(spec["weight"], 1.0)
                self.assertEqual(list(spec["values"]), list(values))
                self.assertEqual(len(spec["weights"]), len(values))
                self.assertTrue(all(w > 0 for w in spec["weights"]))
        self.assertEqual(tuple(config.SEARCH_SPACE.keys()), FIELD_ORDER)

    def test_yaml_constraints_and_baseline(self) -> None:
        space = Space.from_yaml(YAML_PATH)
        self.assertEqual(space.constraints["fixed"]["max_model_len"], 8192)
        self.assertEqual(space.constraints["gpu_memory_utilization"]["min"], 0.75)
        self.assertEqual(space.constraints["gpu_memory_utilization"]["max"], 0.92)
        self.assertTrue(space.constraints["max_num_batched_tokens_ge_max_num_seqs"])
        self.assertEqual(space.baseline.canonical(), baseline().canonical())
        self.assertTrue(space.validate(space.baseline)[0])
        self.assertFalse(space.forced["high_concurrency"])

    def test_default_space_keeps_old_contract_behaviour(self) -> None:
        space = Space()
        self.assertEqual([p.canonical() for p in space.anchors()],
                         [p.canonical() for p in anchors()])
        self.assertTrue(space.validate(baseline())[0])
        self.assertEqual(space.kv_budget(baseline())["kv_bytes_per_token"], 147456)
        self.assertEqual(space.canonical(baseline()), canonical(baseline()))
        for index in range(20):
            child = space.mutate(baseline(), random.Random(index))
            self.assertTrue(validate(child)[0])
        self.assertEqual(space.enabled_fields(), FIELD_ORDER)
        self.assertEqual(space.frozen_fields(), ())

    def test_to_yaml_roundtrip(self) -> None:
        space = Space.from_yaml(YAML_PATH)
        space.update([lesson("winner_family", "max_num_seqs=128 吞吐最高")])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "space.yaml"
            space.to_yaml(path)
            self.assertTrue(path.exists())
            restored = Space.from_yaml(path)
        self.assertEqual(restored.to_dict(), space.to_dict())
        self.assertEqual(restored.value_weights("max_num_seqs"), space.value_weights("max_num_seqs"))
        self.assertTrue(restored.validate(restored.baseline)[0])


class UpdateLowThroughputTest(unittest.TestCase):
    def test_low_throughput_family_forces_high_concurrency(self) -> None:
        space = Space.from_yaml(YAML_PATH)
        snapshot = space.update(
            [lesson("low_throughput_family", "max_num_seqs 低并发族吞吐明显低于 baseline")]
        )
        weights = space.value_weights("max_num_seqs")
        for value in (32, 48, 64):
            self.assertEqual(weights[value], 0.0)
        self.assertGreater(weights[96], 0.0)
        self.assertGreater(weights[128], 0.0)

        self.assertTrue(space.forced["high_concurrency"])
        self.assertGreaterEqual(space.forced["min_high_conc_candidates"], 2)
        self.assertGreaterEqual(space.forced["min_max_num_seqs"], HIGH_CONC_MIN_SEQS)

        self.assertIn("max_num_seqs", snapshot.change_reason)
        self.assertEqual(snapshot.version, "ss-0001")
        self.assertEqual(snapshot.parent, "ss-0000")
        self.assertIn("max_num_seqs", snapshot.change_reason)
        self.assertEqual(snapshot.space["forced"]["min_max_num_seqs"],
                         space.forced["min_max_num_seqs"])

        # baseline / anchors 永远保留且合法
        self.assertEqual(space.baseline.canonical(), baseline().canonical())
        self.assertTrue(space.validate(space.baseline)[0])
        self.assertEqual(space.anchors()[0].canonical(), baseline().canonical())

        # 只改权重，不产生非法取值
        self.assertEqual(sorted(space.fields["max_num_seqs"]["values"]),
                         [8, 16, 24, 32, 48, 64, 96, 128])

    def test_mutations_after_update_stay_high_concurrency(self) -> None:
        space = Space.from_yaml(YAML_PATH)
        space.update([lesson("low_throughput_family", "低并发 max_num_seqs 族拖慢吞吐")])
        high_anchor = space.anchors()[1]
        self.assertEqual(high_anchor.max_num_seqs, 96)
        seen = set()
        for index in range(100):
            child = space.mutate(high_anchor, random.Random(index))
            self.assertTrue(space.validate(child)[0])
            self.assertGreaterEqual(child.max_num_seqs, HIGH_CONC_MIN_SEQS)
            seen.add(child.max_num_seqs)
        self.assertTrue(seen)

        # 从 baseline(64) 出发：没被选中的字段保持 64，被选中只会是 96/128
        for index in range(100):
            child = space.mutate(baseline(), random.Random(index))
            self.assertIn(child.max_num_seqs, (64, 96, 128))

    def test_lesson_number_never_relaxes_below_96(self) -> None:
        space = Space.from_yaml(YAML_PATH)
        snapshot = space.update(
            [lesson("low_throughput_family", "max_num_seqs<=48 的低并发族吞吐最低")]
        )
        self.assertGreaterEqual(space.forced["min_max_num_seqs"], HIGH_CONC_MIN_SEQS)
        self.assertGreaterEqual(snapshot.space["forced"]["min_max_num_seqs"], HIGH_CONC_MIN_SEQS)
        self.assertEqual(space.value_weights("max_num_seqs")[96] > 0, True)

    def test_offload_family_can_be_zeroed(self) -> None:
        space = Space.from_yaml(YAML_PATH)
        space.update([lesson("low_throughput_family", "kv_offloading_size_gib>0 的 offload 族吞吐更差")])
        weights = space.value_weights("kv_offloading_size_gib")
        self.assertEqual(weights[8.0], 0.0)
        self.assertEqual(weights[16.0], 0.0)
        self.assertGreater(weights[0.0], 0.0)
        self.assertFalse(space.forced["high_concurrency"])


class UpdateNoEffectTest(unittest.TestCase):
    def test_no_effect_dimension_freezes_field(self) -> None:
        space = Space.from_yaml(YAML_PATH)
        snapshot = space.update(
            [lesson("no_effect_dimension", "block_size 对 E2E p99 无显著影响 (p=0.71)")]
        )
        spec = space.fields["block_size"]
        self.assertFalse(spec["enabled"])
        self.assertEqual(spec["weight"], 0.0)
        self.assertTrue(all(weight == 0.0 for weight in spec["weights"]))
        self.assertIn("block_size", space.frozen_fields())
        self.assertNotIn("block_size", space.enabled_fields())
        self.assertIn("block_size", snapshot.change_reason)

        for index in range(100):
            child = space.mutate(baseline(), random.Random(index))
            self.assertEqual(child.block_size, 16)
            self.assertTrue(space.validate(child)[0])

    def test_no_effect_unknown_dimension_is_noop(self) -> None:
        space = Space.from_yaml(YAML_PATH)
        before = space.to_dict()
        space.update([lesson("no_effect_dimension", "某个无法识别的维度无影响")])
        self.assertEqual(space.fields, before["fields"])
        self.assertEqual(space.frozen_fields(), ())

    def test_all_dimensions_frozen_keeps_one_searchable(self) -> None:
        space = Space.from_yaml(YAML_PATH)
        for index, name in enumerate(FIELD_ORDER):
            space.update(
                [lesson("no_effect_dimension", f"{name} 对 E2E 无影响", lesson_id=f"f{index}")]
            )
        self.assertGreaterEqual(len(space.enabled_fields()), 1)
        self.assertLessEqual(len(space.frozen_fields()), len(FIELD_ORDER) - 1)
        child = space.mutate(baseline(), random.Random(1))
        self.assertTrue(space.validate(child)[0])

    def test_no_effect_then_winner_does_not_unfreeze(self) -> None:
        space = Space.from_yaml(YAML_PATH)
        space.update([lesson("no_effect_dimension", "block_size 无影响", lesson_id="n1")])
        space.update([lesson("winner_family", "block_size=128 吞吐最高", lesson_id="w1")])
        self.assertFalse(space.fields["block_size"]["enabled"])
        self.assertIn("block_size", space.frozen_fields())
        self.assertIn("不撤销冻结", space.change_reason)


class UpdateWinnerTest(unittest.TestCase):
    def test_winner_family_boosts_weight(self) -> None:
        space = Space.from_yaml(YAML_PATH)
        before = space.value_weights("max_num_seqs")[128]
        space.update([lesson("winner_family", "winner family: max_num_seqs=128 吞吐最高")])
        after = space.value_weights("max_num_seqs")[128]
        self.assertGreater(after, before)
        self.assertEqual(space.value_weights("max_num_seqs")[32], 1.0)
        self.assertTrue(space.fields["max_num_seqs"]["enabled"])

    def test_winner_without_explicit_value_uses_family_default(self) -> None:
        space = Space.from_yaml(YAML_PATH)
        space.update([lesson("winner_family", "enable_prefix_caching 的胜出族是打开 prefix")])
        weights = space.value_weights("enable_prefix_caching")
        self.assertGreater(weights[True], weights[False])

    def test_oom_zeroes_high_utilization(self) -> None:
        space = Space.from_yaml(YAML_PATH)
        space.update([lesson("oom_condition", "gpu_memory_utilization=0.90 时 CUDA out of memory")])
        weights = space.value_weights("gpu_memory_utilization")
        self.assertEqual(weights[0.90], 0.0)
        self.assertGreater(weights[0.88], 0.0)
        self.assertGreater(weights[0.85], 0.0)


class UpdateInvariantTest(unittest.TestCase):
    def test_update_never_adds_illegal_values(self) -> None:
        space = Space.from_yaml(YAML_PATH)
        all_lessons = [
            lesson("low_throughput_family", "max_num_seqs 低并发族差", lesson_id="a"),
            lesson("winner_family", "max_num_seqs=128 最好", lesson_id="b"),
            lesson("no_effect_dimension", "block_size 无影响", lesson_id="c"),
            lesson("oom_condition", "gpu_memory_utilization 0.88 OOM", lesson_id="d"),
            lesson("predictor_bias", "surrogate 低估高并发", lesson_id="e"),
            lesson("budget_burn", "mutation 重试过多", lesson_id="f"),
            lesson("lossless_risk", "offload 可能影响一致性", lesson_id="g"),
            lesson("boot_fail_condition", "prefix off 启动慢", lesson_id="h"),
            lesson("unknown_kind", "未来新增 lesson", lesson_id="i"),
        ]
        space.update(all_lessons)
        for name in FIELD_ORDER:
            spec = space.fields[name]
            self.assertEqual(len(spec["values"]), len(spec["weights"]))
            for value in spec["values"]:
                self.assertIn(value, config.SEARCH_SPACE[name])
            for weight in spec["weights"]:
                self.assertGreaterEqual(weight, 0.0)
            # 任意允许取值 + baseline 其它字段都合法
            for value in spec["values"]:
                policy = Policy.from_dict(space.baseline.to_dict())
                setattr(policy, name, value)
                ok, reason = space.validate(policy)
                self.assertTrue(ok, f"{name}={value!r}: {reason}")
        self.assertTrue(space.validate(space.baseline)[0])

    def test_update_accepts_single_lesson(self) -> None:
        space = Space()
        snapshot = space.update(lesson("winner_family", "max_num_seqs=128 胜出"))
        self.assertEqual(snapshot.version, "ss-0001")
        self.assertGreater(space.value_weights("max_num_seqs")[128], 1.0)

    def test_update_does_not_mutate_lessons(self) -> None:
        space = Space.from_yaml(YAML_PATH)
        item = lesson("low_throughput_family", "max_num_seqs 低并发族差")
        space.update([item])
        self.assertFalse(item.applied)
        self.assertEqual(item.evidence, ["run_1"])

    def test_snapshot_roundtrip_via_load_snapshot(self) -> None:
        space = Space.from_yaml(YAML_PATH)
        snapshot = space.update(
            [lesson("low_throughput_family", "max_num_seqs 低并发族差", lesson_id="l9")]
        )
        self.assertIsInstance(snapshot, SpaceSnapshot)
        self.assertTrue(snapshot.created_at)
        self.assertEqual(snapshot.space["workload"], "short_chat")
        self.assertEqual(snapshot.space["applied_lessons"], ["l9"])

        restored = Space.load_snapshot(snapshot)
        self.assertEqual(restored.to_snapshot_dict(), snapshot.space)
        self.assertEqual(restored.version, snapshot.version)
        self.assertEqual(restored.parent, snapshot.parent)
        self.assertEqual(restored.change_reason, snapshot.change_reason)
        self.assertEqual(restored.value_weights("max_num_seqs"),
                         space.value_weights("max_num_seqs"))
        self.assertTrue(restored.validate(restored.baseline)[0])

    def test_to_snapshot_does_not_bump_version(self) -> None:
        space = Space.from_yaml(YAML_PATH)
        snapshot = space.to_snapshot("round0")
        self.assertEqual(snapshot.version, "ss-0000")
        self.assertEqual(snapshot.parent, "")
        self.assertEqual(space.version, "ss-0000")


class VersionChainTest(unittest.TestCase):
    def test_versions_increment_with_correct_parent(self) -> None:
        space = Space.from_yaml(YAML_PATH)
        first = space.update([lesson("winner_family", "max_num_seqs=96 胜出", lesson_id="v1")])
        self.assertEqual((first.version, first.parent), ("ss-0001", "ss-0000"))
        second = space.update([lesson("winner_family", "max_num_seqs=128 胜出", lesson_id="v2")])
        self.assertEqual((second.version, second.parent), ("ss-0002", "ss-0001"))
        third = space.update([])
        self.assertEqual((third.version, third.parent), ("ss-0003", "ss-0002"))
        self.assertTrue(third.change_reason)

    def test_load_snapshot_preserves_version_for_next_update(self) -> None:
        space = Space.from_yaml(YAML_PATH)
        snapshot = space.update([lesson("winner_family", "max_num_seqs=96 胜出")])
        restored = Space.load_snapshot(snapshot)
        nxt = restored.update([lesson("winner_family", "max_num_seqs=128 胜出")])
        self.assertEqual((nxt.version, nxt.parent), ("ss-0002", "ss-0001"))


if __name__ == "__main__":
    unittest.main()
