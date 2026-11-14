"""space.py 单元测试：约束、KV 账、变异、canonical、锚点。"""
from __future__ import annotations

import random
import unittest

from autotune.contracts import Policy
from autotune.space import (
    KV_BYTES_PER_TOKEN,
    Space,
    anchors,
    canonical,
    kv_budget,
    mutate,
    validate,
)


def baseline() -> Policy:
    """测试用 baseline 策略。"""
    return Policy(
        block_size=16,
        max_num_seqs=64,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=True,
        kv_offloading_size_gib=0.0,
        max_model_len=8192,
    )


class TestAnchors(unittest.TestCase):
    def test_three_anchors(self) -> None:
        items = anchors()
        self.assertEqual(len(items), 3)
        self.assertEqual(
            [(p.block_size, p.max_num_seqs, p.max_num_batched_tokens,
              p.gpu_memory_utilization, p.enable_prefix_caching,
              p.kv_offloading_size_gib) for p in items],
            [
                (16, 64, 8192, 0.85, True, 0.0),
                (16, 96, 8192, 0.88, True, 0.0),
                (32, 48, 4096, 0.80, True, 0.0),
            ],
        )
        for policy in items:
            self.assertEqual(policy.max_model_len, 8192)
            ok, reason = validate(policy)
            self.assertTrue(ok, reason)

    def test_anchors_are_fresh_objects(self) -> None:
        first = anchors()
        first[0].block_size = 128
        self.assertEqual(anchors()[0].block_size, 16)

    def test_space_anchors(self) -> None:
        space = Space("short_chat")
        self.assertEqual([p.canonical() for p in space.anchors()],
                         [p.canonical() for p in anchors()])


class TestValidate(unittest.TestCase):
    def test_baseline_valid(self) -> None:
        ok, reason = validate(baseline())
        self.assertTrue(ok)
        self.assertEqual(reason, "")

    def test_rejects_illegal_values(self) -> None:
        cases = [
            ("block_size", 8),
            ("max_num_seqs", 100),
            ("max_num_batched_tokens", 2048),
            ("gpu_memory_utilization", 0.95),
            ("gpu_memory_utilization", 0.60),
            ("kv_offloading_size_gib", 4.0),
            ("max_model_len", 4096),
            ("scheduling_policy", "priority"),
            ("kv_cache_dtype", "fp8"),
        ]
        for field, value in cases:
            with self.subTest(field=field, value=value):
                policy = baseline()
                setattr(policy, field, value)
                ok, reason = validate(policy)
                self.assertFalse(ok)
                self.assertIn(field, reason)

    def test_rejects_batched_less_than_seqs(self) -> None:
        policy = baseline()
        policy.max_num_seqs = 128
        policy.max_num_batched_tokens = 64
        ok, reason = validate(policy)
        self.assertFalse(ok)
        self.assertIn("max_num_batched_tokens", reason)

    def test_rejects_prefix_caching_non_bool(self) -> None:
        policy = baseline()
        policy.enable_prefix_caching = 1  # type: ignore[assignment]
        ok, reason = validate(policy)
        self.assertFalse(ok)
        self.assertIn("enable_prefix_caching", reason)

    def test_rejects_non_policy_without_raising(self) -> None:
        ok, reason = validate({"block_size": 16})  # type: ignore[arg-type]
        self.assertFalse(ok)
        self.assertIn("policy", reason)

    def test_space_validate_delegates(self) -> None:
        space = Space("short_chat")
        self.assertTrue(space.validate(baseline())[0])
        bad = baseline()
        bad.block_size = 1
        self.assertFalse(space.validate(bad)[0])


class TestKvBudget(unittest.TestCase):
    def test_default_profile_numbers(self) -> None:
        budget = kv_budget(baseline())
        self.assertEqual(budget["kv_bytes_per_token"], 147456)
        self.assertEqual(budget["kv_bytes_per_token"], KV_BYTES_PER_TOKEN)
        self.assertEqual(budget["vram_gb"], 80)
        self.assertEqual(budget["weights_gib"], 16.4)
        self.assertEqual(budget["headroom_gib"], 3.0)

        expected_pool = 80 * 0.85 - 16.4 - 3.0  # 48.6
        expected_conc = expected_pool * (1024 ** 3) / (KV_BYTES_PER_TOKEN * 8192)
        self.assertAlmostEqual(budget["kv_pool_gib"], expected_pool, places=4)
        self.assertAlmostEqual(budget["max_concurrent_8k"], expected_conc, places=3)
        # 手算参考值：48.6 GiB 约等于 43.2 个 8K 并发
        self.assertGreater(budget["max_concurrent_8k"], 43.0)
        self.assertLess(budget["max_concurrent_8k"], 44.0)

    def test_profile_overrides(self) -> None:
        budget = kv_budget(baseline(), {"vram_gb": 40, "weights_gib": 10, "headroom_gib": 2})
        self.assertEqual(budget["vram_gb"], 40)
        self.assertAlmostEqual(budget["kv_pool_gib"], 40 * 0.85 - 10 - 2, places=4)

    def test_higher_utilization_gives_more_kv(self) -> None:
        low = baseline()
        low.gpu_memory_utilization = 0.75
        high = baseline()
        high.gpu_memory_utilization = 0.92
        self.assertLess(kv_budget(low)["kv_pool_gib"], kv_budget(high)["kv_pool_gib"])

    def test_negative_pool_floors_concurrency(self) -> None:
        policy = baseline()
        budget = kv_budget(policy, {"vram_gb": 20})
        self.assertLess(budget["kv_pool_gib"], 0)
        self.assertEqual(budget["max_concurrent_8k"], 0.0)


class TestMutate(unittest.TestCase):
    def test_mutate_always_valid_and_input_untouched(self) -> None:
        original = baseline()
        snapshot = original.canonical()
        rng = random.Random(7)
        mutable = (
            "block_size",
            "max_num_seqs",
            "max_num_batched_tokens",
            "gpu_memory_utilization",
            "enable_prefix_caching",
            "kv_offloading_size_gib",
        )
        changed_somewhere = False
        for _ in range(200):
            before = original.to_dict()
            child = mutate(original, rng)
            self.assertIsInstance(child, Policy)
            ok, reason = validate(child)
            self.assertTrue(ok, reason)
            after = child.to_dict()
            diffs = [f for f in mutable if before[f] != after[f]]
            self.assertLessEqual(len(diffs), 2)
            changed_somewhere = changed_somewhere or bool(diffs)
            # 固定字段绝不能被变异
            self.assertEqual(after["max_model_len"], 8192)
            self.assertEqual(after["scheduling_policy"], "fcfs")
            self.assertEqual(after["kv_cache_dtype"], "auto")
        self.assertTrue(changed_somewhere)
        self.assertEqual(original.canonical(), snapshot)

    def test_mutate_preserves_batched_constraint(self) -> None:
        policy = baseline()
        policy.max_num_seqs = 128
        policy.max_num_batched_tokens = 4096  # 边界合法：4096 ≥ 128
        self.assertTrue(validate(policy)[0])
        rng = random.Random(11)
        for _ in range(50):
            child = mutate(policy, rng)
            self.assertGreaterEqual(child.max_num_batched_tokens, child.max_num_seqs)

    def test_mutate_deterministic_with_same_seed(self) -> None:
        first = [mutate(baseline(), random.Random(i)).canonical() for i in range(10)]
        second = [mutate(baseline(), random.Random(i)).canonical() for i in range(10)]
        self.assertEqual(first, second)

    def test_mutate_never_raises_on_invalid_input(self) -> None:
        policy = baseline()
        policy.block_size = 8
        child = mutate(policy, random.Random(3))
        self.assertIsInstance(child, Policy)

    def test_space_mutate(self) -> None:
        space = Space()
        child = space.mutate(baseline(), random.Random(5))
        self.assertTrue(space.validate(child)[0])


class TestCanonical(unittest.TestCase):
    def test_stable_and_order_independent(self) -> None:
        a = baseline()
        b = Policy.from_dict(dict(reversed(list(a.to_dict().items()))))
        self.assertEqual(canonical(a), canonical(b))
        self.assertEqual(canonical(a), a.canonical())
        self.assertEqual(Space().canonical(a), a.canonical())

    def test_distinguishes_fields(self) -> None:
        a = baseline()
        b = baseline()
        b.max_num_seqs = 96
        self.assertNotEqual(canonical(a), canonical(b))

    def test_matches_policy_canonical(self) -> None:
        policy = Policy(block_size=64, max_num_seqs=96,
                        max_num_batched_tokens=16384,
                        gpu_memory_utilization=0.9,
                        enable_prefix_caching=False,
                        kv_offloading_size_gib=8.0)
        self.assertEqual(canonical(policy), policy.canonical())


if __name__ == "__main__":
    unittest.main()
