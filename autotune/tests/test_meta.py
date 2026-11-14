"""meta.py 单测：UCB 方向选择、预算 exploit、连续无改善换向、lesson 先验。

不依赖 GPU / 网络；全部是纯状态机测试。
"""
from __future__ import annotations

import json
import unittest

from autotune.contracts import Lesson, Plan
from autotune.meta import DIRECTIONS, Meta

WORKLOAD = "short_chat"


def warm(meta: Meta, best: str = "block", best_reward: float = 0.8, n: int = 10) -> None:
    """让所有方向各 n 次、均值 0.5，best 方向均值 0.9。"""
    for direction in DIRECTIONS:
        for _ in range(n):
            meta.update(direction, best_reward if direction == best else 0.0)


def lesson(kind: str, **kwargs) -> Lesson:
    payload = {
        "lesson_id": f"L-{kind}",
        "round_id": "round-1",
        "kind": kind,
        "condition": kwargs.pop("condition", ""),
        "action": kwargs.pop("action", ""),
        "expected_effect": kwargs.pop("expected_effect", ""),
        "confidence": kwargs.pop("confidence", 0.8),
        "evidence": kwargs.pop("evidence", ["run_1"]),
    }
    payload.update(kwargs)
    return Lesson(**payload)


class TestChooseBasics(unittest.TestCase):
    def test_choose_returns_plan(self) -> None:
        plan = Meta().choose({"workload": "agent_tool"})
        self.assertIsInstance(plan, Plan)
        self.assertEqual(plan.workload, "agent_tool")
        self.assertIn(plan.direction, DIRECTIONS)
        self.assertGreaterEqual(plan.explore_ratio, 0.0)
        self.assertLessEqual(plan.explore_ratio, 1.0)
        self.assertIsInstance(plan.forced, list)
        self.assertTrue(plan.reason)

    def test_default_workload(self) -> None:
        self.assertEqual(Meta().choose({}).workload, WORKLOAD)

    def test_cold_start_direction_is_deterministic(self) -> None:
        first = Meta().choose({})
        second = Meta().choose({})
        self.assertEqual(first.direction, "seqs")
        self.assertEqual(first.direction, second.direction)
        self.assertIn("cold start", first.reason)

    def test_choose_does_not_mutate_state(self) -> None:
        meta = Meta()
        warm(meta, best="seqs")
        state = {
            "workload": WORKLOAD,
            "no_improvement_rounds": 1,
            "budget": {"remaining_min": 500, "per_round_min": 90},
            "lessons": [
                lesson("no_effect_dimension", condition="block_size 无影响").to_dict()
            ],
            "history": [{"direction": "seqs", "reward": 0.4, "improved": True}],
        }
        snapshot = json.dumps(state, sort_keys=True, ensure_ascii=False)
        meta.choose(state)
        self.assertEqual(json.dumps(state, sort_keys=True, ensure_ascii=False), snapshot)


class TestBandit(unittest.TestCase):
    def test_ucb_explores_untried_direction(self) -> None:
        meta = Meta()
        meta.update("seqs", 1.0)
        self.assertNotEqual(meta.choose({}).direction, "seqs")
        # 未试过方向按固定顺序展开
        self.assertEqual(meta.choose({}).direction, "batch")

    def test_ucb_exploits_best_after_all_tried(self) -> None:
        meta = Meta()
        warm(meta, best="block")
        plan = meta.choose({})
        self.assertEqual(plan.direction, "block")
        self.assertGreater(meta.mean("block"), meta.mean("seqs"))

    def test_update_accumulates_stats(self) -> None:
        meta = Meta()
        meta.update("seqs", 1.0)
        meta.update("seqs", 0.0)
        stats = meta.stats()
        self.assertEqual(stats["directions"]["seqs"]["n"], 2)
        self.assertAlmostEqual(stats["directions"]["seqs"]["mean"], 0.75, places=6)
        self.assertEqual(stats["trials"], 2)
        self.assertEqual(stats["last_direction"], "seqs")
        # 1.0 改善后 streak 归零；0.0 不改善后变 1
        self.assertEqual(stats["streak"], 1)

    def test_update_rejects_bad_input(self) -> None:
        meta = Meta()
        with self.assertRaises(ValueError):
            meta.update("gpu", 1.0)
        with self.assertRaises(ValueError):
            meta.update("seqs", float("nan"))
        with self.assertRaises(ValueError):
            meta.update("seqs", float("inf"))

    def test_state_roundtrip(self) -> None:
        meta = Meta()
        warm(meta, best="seqs")
        restored = Meta.from_state({"bandit": meta.to_state()})
        self.assertEqual(restored.stats(), meta.stats())
        self.assertEqual(restored.choose({}).direction, meta.choose({}).direction)
        # 直接传 to_state() 的结果也要能恢复
        direct = Meta.from_state(meta.to_state())
        self.assertEqual(direct.stats(), meta.stats())

    def test_history_bootstrap(self) -> None:
        history = []
        for direction in DIRECTIONS:
            history.append({"direction": direction, "reward": 0.0, "improved": False})
            history.append(
                {"direction": direction, "reward": 0.9 if direction == "block" else 0.0}
            )
        meta = Meta()
        plan = meta.choose({"history": history})
        self.assertAlmostEqual(meta.stats()["directions"]["block"]["mean"], 0.725, places=6)
        self.assertEqual(meta.stats()["directions"]["seqs"]["mean"], 0.5)
        self.assertEqual(meta.stats()["directions"]["seqs"]["n"], 2)
        self.assertEqual(meta.stats()["trials"], 2 * len(DIRECTIONS))
        self.assertIn(plan.direction, DIRECTIONS)


class TestBudget(unittest.TestCase):
    def test_low_budget_exploits_best_mean(self) -> None:
        meta = Meta()
        warm(meta, best="block")
        plan = meta.choose({"budget": {"remaining_min": 20, "per_round_min": 90}})
        self.assertEqual(plan.direction, "block")
        self.assertLessEqual(plan.explore_ratio, 0.1)
        self.assertIn("budget low", plan.reason)

    def test_budget_low_flag(self) -> None:
        meta = Meta()
        warm(meta, best="offload")
        self.assertEqual(meta.choose({"budget_low": True}).direction, "offload")

    def test_one_round_left_exploits(self) -> None:
        meta = Meta()
        warm(meta, best="prefix")
        plan = meta.choose({"rounds_left": 1})
        self.assertEqual(plan.direction, "prefix")
        self.assertLessEqual(plan.explore_ratio, 0.1)

    def test_ample_budget_still_explores(self) -> None:
        meta = Meta()
        warm(meta, best="block")
        plan = meta.choose({"budget": {"remaining_min": 5000, "per_round_min": 90}})
        self.assertEqual(plan.direction, "block")  # 探索项无法翻盘时仍然选最优
        self.assertGreater(plan.explore_ratio, 0.1)

    def test_seconds_budget_near_end_exploits(self) -> None:
        meta = Meta()
        warm(meta, best="batch")
        # 5 轮预算 90min，已用 80min → 剩余 10min < 1.5 * 18min
        plan = meta.choose(
            {
                "budget_s": 90 * 60.0,
                "elapsed_s": 80 * 60.0,
                "max_rounds": 5,
                "rounds_done": 4,
            }
        )
        self.assertEqual(plan.direction, "batch")
        self.assertLessEqual(plan.explore_ratio, 0.1)
        self.assertIn("budget low", plan.reason)

    def test_seconds_budget_early_does_not_exploit(self) -> None:
        meta = Meta()
        warm(meta, best="batch")
        plan = meta.choose(
            {"budget_s": 90 * 60.0, "elapsed_s": 5 * 60.0, "max_rounds": 5, "rounds_done": 1}
        )
        self.assertEqual(plan.direction, "batch")
        self.assertGreater(plan.explore_ratio, 0.1)


class TestSwitch(unittest.TestCase):
    def test_no_improvement_switches_away(self) -> None:
        meta = Meta(patience=2)
        warm(meta, best="seqs")
        plan = meta.choose({"no_improvement_rounds": 3, "last_direction": "seqs"})
        self.assertNotEqual(plan.direction, "seqs")
        self.assertIn("no improvement", plan.reason)
        self.assertGreaterEqual(plan.explore_ratio, 0.3)

    def test_loop_state_key_triggers_switch(self) -> None:
        meta = Meta(patience=2)
        warm(meta, best="seqs")
        # loop.py 用的键名是 no_improve_rounds
        plan = meta.choose({"no_improve_rounds": 2, "last_direction": "seqs"})
        self.assertNotEqual(plan.direction, "seqs")

    def test_patience_not_reached_keeps_best(self) -> None:
        meta = Meta(patience=99)
        warm(meta, best="seqs")
        plan = meta.choose({"no_improvement_rounds": 3, "last_direction": "seqs"})
        self.assertEqual(plan.direction, "seqs")


class TestImplicitReward(unittest.TestCase):
    def test_best_e2e_drop_credits_last_direction(self) -> None:
        meta = Meta()
        meta.choose({"best_e2e_p99": 8000.0})  # 冷启动，没有可归因的上一轮
        self.assertEqual(meta.stats()["trials"], 0)

        meta.choose({"best_e2e_p99": 7200.0})  # 上一轮改善 10%
        stats = meta.stats()
        self.assertEqual(stats["directions"]["seqs"]["n"], 1)
        self.assertAlmostEqual(stats["directions"]["seqs"]["mean"], 0.55, places=6)
        self.assertEqual(stats["streak"], 0)

        meta.choose({"best_e2e_p99": 7200.0})  # best 没变 → 不重复计分
        self.assertEqual(meta.stats()["directions"]["seqs"]["n"], 1)

    def test_explicit_update_is_not_double_counted(self) -> None:
        meta = Meta()
        meta.choose({"best_e2e_p99": 8000.0})
        meta.update("seqs", 0.2)
        meta.choose({"best_e2e_p99": 7000.0})
        self.assertEqual(meta.stats()["directions"]["seqs"]["n"], 1)

    def test_rotates_directions_without_explicit_update(self) -> None:
        """loop 只给 state 时也要能逐轮换方向，不能永远停在 seqs。"""
        meta = Meta()
        seen = []
        for index in range(len(DIRECTIONS)):
            plan = meta.choose({"no_improve_rounds": index, "best_e2e_p99": 9000.0})
            seen.append(plan.direction)
        self.assertEqual(sorted(seen), sorted(DIRECTIONS))


class TestLessons(unittest.TestCase):
    def test_no_effect_dimension_is_masked(self) -> None:
        meta = Meta()
        warm(meta, best="block")
        plan = meta.choose(
            {
                "lessons": [
                    lesson(
                        "no_effect_dimension",
                        condition="block_size 在 short_chat 上没有效果",
                        action="冻结 block_size",
                    )
                ]
            }
        )
        self.assertNotEqual(plan.direction, "block")
        self.assertIn("masked=block", plan.reason)
        forced = [item for item in plan.forced if item["kind"] == "freeze_dimension"]
        self.assertEqual(len(forced), 1)
        self.assertEqual(forced[0]["dimension"], "block_size")

    def test_oom_masks_mem(self) -> None:
        meta = Meta()
        warm(meta, best="mem")
        plan = meta.choose(
            {
                "lessons": [
                    lesson(
                        "oom_condition",
                        condition="gpu_memory_utilization=0.90 时 OOM",
                        action="不要继续推高显存",
                    )
                ]
            }
        )
        self.assertNotEqual(plan.direction, "mem")
        self.assertTrue(any(item["kind"] == "avoid_oom" for item in plan.forced))

    def test_low_throughput_forces_high_concurrency(self) -> None:
        meta = Meta()
        warm(meta, best="batch")
        plan = meta.choose(
            {
                "lessons": [
                    lesson(
                        "low_throughput_family",
                        condition="max_num_seqs 偏低导致吞吐不足",
                        action="至少给 2 个高并发候选",
                    )
                ]
            }
        )
        forced = [item for item in plan.forced if item["kind"] == "high_concurrency"]
        self.assertEqual(len(forced), 1)
        self.assertGreaterEqual(forced[0]["min_count"], 2)
        self.assertIn("lesson prior", plan.reason)

    def test_low_throughput_prior_lifts_seqs(self) -> None:
        meta = Meta()
        for direction in DIRECTIONS:
            meta.update(direction, 0.0)
        self.assertGreater(meta.ucb("seqs", bonus=0.35), meta.ucb("seqs"))

    def test_conflicting_lessons_fall_back_to_full_space(self) -> None:
        meta = Meta()
        lessons = [
            lesson("no_effect_dimension", condition=f"{field} 无影响")
            for field in (
                "block_size",
                "max_num_seqs",
                "max_num_batched_tokens",
                "gpu_memory_utilization",
                "enable_prefix_caching",
                "kv_offloading_size_gib",
            )
        ]
        plan = meta.choose({"lessons": lessons})
        self.assertIn(plan.direction, DIRECTIONS)
        self.assertIn("fall back", plan.reason)


if __name__ == "__main__":
    unittest.main()
