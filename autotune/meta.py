"""搜索方向调度器（CONTRACT.md §5.5 C）。

职责：每轮告诉 harness “下一轮往哪个维度走、探索比例多少、有哪些强制约束”。
实现是**方向级 UCB1 bandit**：

- 方向固定为 ``seqs / batch / block / mem / prefix / offload``（对应 Policy 的 6 个
  可搜索字段）；
- 每轮 ``choose(state)`` 用 ``mean + c*sqrt(ln N / n)`` 选方向，未试过的方向优先；
- ``update(direction, reward)`` 由 loop 在评估后调用，reward 约定在 ``[-1, 1]``
  （正=比 baseline 好，0=持平，负=更差），内部映射到 ``[0, 1]`` 给 UCB 用；
- 连续 ``patience`` 轮没有改善 → 下一轮强制换一个方向；
- 预算不足（剩余预算只够 ~1.5 轮，或 ``rounds_left <= 1``）→ 纯 exploit；
- lesson 会修正先验：``no_effect_dimension`` / ``oom_condition`` 直接屏蔽维度，
  ``low_throughput_family`` 提升 seqs 并写进 ``Plan.forced``。

state 兼容两种调用方式：
- 显式：loop 每轮调用 ``update(direction, reward)``；
- 隐式：loop 只回传 ``best_e2e_p99`` / ``no_improve_rounds`` / ``budget_s`` /
  ``elapsed_s`` / ``max_rounds`` / ``rounds_done`` 时，``choose`` 会用
  “历史最优的变化”和“连续无改善计数”折算隐式奖励，保证 bandit 不会卡在第一个方向。
  显式 update 过的轮次不会被隐式奖励重复计分。

本模块不读 GPU、不读网络、不写盘；``choose`` 不修改传入的 state。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from autotune import config
from autotune.contracts import Plan

DIRECTIONS: Tuple[str, ...] = ("seqs", "batch", "block", "mem", "prefix", "offload")
DIRECTIONS_LOOKUP: Dict[str, int] = {
    direction: index for index, direction in enumerate(DIRECTIONS)
}

DIRECTION_FIELDS: Dict[str, str] = {
    "seqs": "max_num_seqs",
    "batch": "max_num_batched_tokens",
    "block": "block_size",
    "mem": "gpu_memory_utilization",
    "prefix": "enable_prefix_caching",
    "offload": "kv_offloading_size_gib",
}

# 文本 → 方向；顺序即优先级（batched_tokens 必须先于 batch 命中）
_FIELD_PATTERNS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("batch", ("batched_tokens", "max_num_batched_tokens", "batched tokens", "batch")),
    ("block", ("block_size", "block size", "block")),
    ("seqs", ("max_num_seqs", "num_seqs", "seqs", "concurrency")),
    ("mem", ("gpu_memory_utilization", "memory_utilization", "gpu_mem", "gpu mem")),
    ("prefix", ("prefix_caching", "prefix caching", "prefix")),
    ("offload", ("offloading", "offload")),
)

DEFAULT_UCB_C = 1.2
DEFAULT_PATIENCE = 2
DEFAULT_EXPLORE_RATIO = 0.2
DEFAULT_IMPROVE_EPS = 0.01

PRIOR_LOW_THROUGHPUT = 0.35
PRIOR_WINNER = 0.20
PRIOR_BOOT_FAIL = -0.25
PRIOR_LOSSLESS = -0.15
PRIOR_BUDGET_BURN = -0.10
PRIOR_PREDICTOR_BIAS = 0.05


# ---------------------------------------------------------------------------
# 解析小工具
# ---------------------------------------------------------------------------
def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _num(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        out = float(value)
        return out if math.isfinite(out) else None
    if isinstance(value, str):
        try:
            out = float(value.strip())
        except ValueError:
            return None
        return out if math.isfinite(out) else None
    return None


def _first_num(values: Sequence[Any]) -> Optional[float]:
    for value in values:
        out = _num(value)
        if out is not None:
            return out
    return None


def _int(value: Any) -> Optional[int]:
    out = _num(value)
    return int(out) if out is not None else None


def _get(item: Any, key: str, default: Any = None) -> Any:
    """同时支持 dataclass / dict。"""
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def _direction_from_text(*texts: Any) -> Optional[str]:
    blob = " ".join(str(text) for text in texts if text).lower()
    if not blob:
        return None
    for direction, patterns in _FIELD_PATTERNS:
        for pattern in patterns:
            if pattern in blob:
                return direction
    return None


# ---------------------------------------------------------------------------
# state 解析
# ---------------------------------------------------------------------------
def _state_history(state: Dict[str, Any]) -> List[Any]:
    for key in ("history", "trials"):
        value = state.get(key)
        if isinstance(value, list):
            return value
    return []


def _history_trial(item: Any) -> Tuple[Optional[str], Optional[float]]:
    """从一条历史里取 (direction, reward)；取不到就返回 (None, None)。"""
    direction = _get(item, "direction")
    if isinstance(direction, str):
        direction = direction.strip().lower()
    if direction not in DIRECTIONS_LOOKUP:
        return None, None
    reward = _first_num(
        [_get(item, key) for key in ("reward", "improvement", "gain", "delta", "score")]
    )
    if reward is None:
        return None, None
    return direction, reward


def _history_streak(state: Dict[str, Any]) -> int:
    """数 history 尾部连续 ``improved == False`` 的轮数。"""
    streak = 0
    for item in reversed(_state_history(state)):
        improved = _get(item, "improved")
        if not isinstance(improved, bool):
            break
        if improved:
            break
        streak += 1
    return streak


def _state_streak(state: Dict[str, Any]) -> int:
    for key in (
        "no_improvement_rounds",
        "no_improve_rounds",
        "consecutive_no_improvement",
        "stalled_rounds",
    ):
        value = _int(state.get(key))
        if value is not None:
            return max(0, value)
    return _history_streak(state)


def _budget_state(state: Dict[str, Any]) -> Tuple[Optional[float], bool]:
    """返回 (remaining_min, low)。字段名对 loop 尽量宽容。

    支持两种口径：
    - 分钟：``budget.remaining_min`` / ``per_round_min`` / ``total_min``；
    - 秒：loop.py 默认的 ``budget_s`` / ``elapsed_s`` / ``max_rounds``。
    """
    budget = state.get("budget")
    dict_budget = budget if isinstance(budget, dict) else {}

    remaining = _first_num(
        [
            dict_budget.get("remaining_min"),
            dict_budget.get("left_min"),
            dict_budget.get("remaining"),
            state.get("remaining_min"),
            state.get("budget_remaining_min"),
            state.get("remaining_budget_min"),
        ]
    )
    per_round = _first_num(
        [
            dict_budget.get("per_round_min"),
            state.get("per_round_min"),
            state.get("round_budget_min"),
        ]
    )
    total = _first_num(
        [
            dict_budget.get("total_min"),
            dict_budget.get("budget_min"),
            state.get("budget_min"),
            state.get("total_budget_min"),
        ]
    )

    rounds_total = _int(state.get("max_rounds"))
    raw_rounds = state.get("rounds")
    if rounds_total is None and isinstance(raw_rounds, int):
        rounds_total = int(raw_rounds)
    rounds_done = _int(state.get("rounds_done"))
    rounds_left = _int(state.get("rounds_left"))
    if rounds_left is None:
        rounds_left = _int(state.get("remaining_rounds"))
    if rounds_left is None and rounds_total is not None and rounds_done is not None:
        rounds_left = max(0, rounds_total - rounds_done)

    low = bool(state.get("budget_low") or state.get("low_budget"))
    if rounds_left is not None and rounds_left <= 1:
        low = True

    if remaining is not None:
        cost = per_round
        if cost is None and total and rounds_total:
            cost = total / float(rounds_total)
        if cost is None:
            cost = float(getattr(config, "DEFAULT_BUDGET_MIN", 90) or 90)
        if remaining <= max(0.0, cost) * 1.5:
            low = True
    else:
        # loop.py 用秒计预算：remaining = budget_s - elapsed_s
        budget_s = _num(state.get("budget_s"))
        if budget_s is not None and budget_s > 0:
            elapsed_s = _num(state.get("elapsed_s")) or 0.0
            remaining_s = max(0.0, budget_s - max(0.0, elapsed_s))
            cost_s = budget_s / float(max(1, rounds_total or 1))
            if remaining_s <= max(1.0, cost_s) * 1.5:
                low = True
            remaining = remaining_s / 60.0
    return remaining, low


def _confidence(lesson: Any) -> float:
    value = _num(_get(lesson, "confidence"))
    return _clamp(float(value) if value is not None else 0.5)


def _lesson_priors(
    lessons: Sequence[Any],
) -> Tuple[Set[str], Dict[str, float], List[Dict[str, Any]]]:
    """把 lesson 变成 (屏蔽方向, UCB 先验, Plan.forced)。"""
    mask: Set[str] = set()
    bonus: Dict[str, float] = {direction: 0.0 for direction in DIRECTIONS}
    forced: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

    for lesson in lessons or []:
        kind = str(_get(lesson, "kind") or "")
        condition = _get(lesson, "condition") or ""
        action = _get(lesson, "action") or ""
        effect = _get(lesson, "expected_effect") or ""
        evidence = _get(lesson, "evidence") or []
        if not isinstance(evidence, list):
            evidence = [str(evidence)]
        confidence = _confidence(lesson)
        dimension = _direction_from_text(condition, action, effect)

        if kind == "no_effect_dimension" and dimension:
            mask.add(dimension)
            forced[("freeze_dimension", dimension)] = {
                "kind": "freeze_dimension",
                "dimension": DIRECTION_FIELDS[dimension],
                "direction": dimension,
                "confidence": confidence,
                "evidence": list(evidence),
            }
        elif kind == "oom_condition":
            # MVP 里 mem 方向意味着“继续推高 gpu_memory_utilization”，OOM 后先冻结
            mask.add("mem")
            forced[("avoid_oom", "mem")] = {
                "kind": "avoid_oom",
                "direction": "mem",
                "confidence": confidence,
                "evidence": list(evidence),
            }
        elif kind == "low_throughput_family":
            bonus["seqs"] += PRIOR_LOW_THROUGHPUT * confidence
            forced[("high_concurrency", None)] = {
                "kind": "high_concurrency",
                "min_count": 2,
                "dimension": DIRECTION_FIELDS["seqs"],
                "confidence": confidence,
                "evidence": list(evidence),
            }
        elif dimension:
            if kind == "winner_family":
                bonus[dimension] += PRIOR_WINNER * confidence
            elif kind == "predictor_bias":
                bonus[dimension] += PRIOR_PREDICTOR_BIAS * confidence
            elif kind == "boot_fail_condition":
                bonus[dimension] += PRIOR_BOOT_FAIL * confidence
            elif kind == "lossless_risk":
                bonus[dimension] += PRIOR_LOSSLESS * confidence
            elif kind == "budget_burn":
                bonus[dimension] += PRIOR_BUDGET_BURN * confidence

    return mask, bonus, list(forced.values())


# ---------------------------------------------------------------------------
# Meta
# ---------------------------------------------------------------------------
class Meta:
    """方向级 UCB bandit；每轮 ``choose`` 一次、评估后 ``update`` 一次。"""

    def __init__(
        self,
        ucb_c: float = DEFAULT_UCB_C,
        patience: int = DEFAULT_PATIENCE,
        explore_ratio: float = DEFAULT_EXPLORE_RATIO,
        improve_eps: float = DEFAULT_IMPROVE_EPS,
    ) -> None:
        self.ucb_c = max(0.0, float(ucb_c))
        self.patience = max(1, int(patience))
        self.explore_ratio = _clamp(float(explore_ratio), 0.0, 1.0)
        self.improve_eps = float(improve_eps)
        self.reset()

    # -- bandit 状态 -------------------------------------------------------
    def reset(self) -> None:
        self._n: Dict[str, int] = {direction: 0 for direction in DIRECTIONS}
        self._sum: Dict[str, float] = {direction: 0.0 for direction in DIRECTIONS}
        self.trials = 0
        self.last_direction: Optional[str] = None
        self.streak = 0
        self._updates_since_choose = 0
        self._last_best_seen: Optional[float] = None
        self._last_no_improve: Optional[int] = None

    def _record_trial(self, direction: str, reward: float) -> None:
        normalized = (_clamp(reward, -1.0, 1.0) + 1.0) / 2.0
        self._n[direction] += 1
        self._sum[direction] += normalized
        self.trials += 1

    def mean(self, direction: str) -> float:
        count = self._n.get(direction, 0)
        return self._sum.get(direction, 0.0) / count if count else 0.0

    def ucb(self, direction: str, total: Optional[int] = None, bonus: float = 0.0) -> float:
        count = self._n.get(direction, 0)
        if count <= 0:
            return float("inf")
        trials = max(1, int(total if total is not None else self.trials))
        return self.mean(direction) + self.ucb_c * math.sqrt(math.log(trials) / count) + bonus

    def update(self, direction: str, reward: float) -> None:
        """loop 在评估完一轮后调用；reward ∈ [-1, 1]，越大越好。"""
        if direction not in DIRECTIONS_LOOKUP:
            raise ValueError(f"未知方向 {direction!r}，可选: {', '.join(DIRECTIONS)}")
        value = _num(reward)
        if value is None:
            raise ValueError(f"reward 必须是有限数字，收到 {reward!r}")
        self._record_trial(direction, value)
        self._updates_since_choose += 1
        self.last_direction = direction
        if value > self.improve_eps:
            self.streak = 0
        else:
            self.streak += 1

    # -- state 往返 --------------------------------------------------------
    def _absorb(self, state: Dict[str, Any]) -> None:
        """state 里的 bandit 快照优先；否则仅在没有内部 trial 时用 history 冷启动。"""
        bandit = state.get("bandit")
        if isinstance(bandit, dict):
            self._load_bandit(bandit)
            # 快照视为权威状态，本轮不再用 best_e2e 变化补记隐式奖励
            self._updates_since_choose = 1
        elif self.trials == 0:
            for item in _state_history(state):
                direction, reward = _history_trial(item)
                if direction is not None and reward is not None:
                    self._record_trial(direction, reward)
        last = state.get("last_direction")
        if isinstance(last, str) and last in DIRECTIONS_LOOKUP:
            self.last_direction = last

    def _implicit_reward(self, state: Dict[str, Any]) -> None:
        """loop 没调用 ``update`` 时，用 state 里的信号折算隐式奖励。

        两种信号：
        - ``best_e2e_p99`` 下降 → 上一轮方向拿到正奖励（相对改善幅度）；
        - ``no_improve_rounds`` 增加 → 上一轮方向记中性奖励，保证 bandit 继续轮换，
          不会卡在“第一个未试方向”上；
        - ``best_e2e_p99`` 首次出现 → 也记中性奖励（说明上一轮产出了可评估结果）。

        显式 ``update`` 过的轮次（``_updates_since_choose > 0``）不会被重复计分。
        """
        current = _num(state.get("best_e2e_p99"))
        no_improve = _int(state.get("no_improve_rounds"))
        previous = self._last_best_seen
        can_credit = self._updates_since_choose == 0 and self.last_direction is not None

        credited = False
        if (
            can_credit
            and current is not None
            and current > 0
            and previous is not None
            and previous > 0
            and abs(current - previous) > 1e-12
        ):
            reward = _clamp((previous - current) / previous, -1.0, 1.0)
            self._record_trial(self.last_direction, reward)
            credited = True
            if reward > self.improve_eps:
                self.streak = 0
            else:
                self.streak += 1
        elif can_credit and current is not None and current > 0 and previous is None:
            # 平台上的第一个可评估结果：归中性奖励，让 bandit 开始轮换
            self._record_trial(self.last_direction, 0.0)
            credited = True

        if (
            not credited
            and can_credit
            and no_improve is not None
            and self._last_no_improve is not None
            and no_improve > self._last_no_improve
        ):
            self._record_trial(self.last_direction, 0.0)
            self.streak += 1

        if current is not None:
            self._last_best_seen = current
        if no_improve is not None:
            self._last_no_improve = no_improve
        self._updates_since_choose = 0

    def _load_bandit(self, payload: Dict[str, Any]) -> None:
        counts = payload.get("n") or payload.get("counts") or {}
        sums = payload.get("sum") or payload.get("sums") or {}
        if not isinstance(counts, dict) or not isinstance(sums, dict):
            return
        self.reset()
        for direction in DIRECTIONS:
            count = _int(counts.get(direction))
            total = _num(sums.get(direction))
            if count is None or count <= 0 or total is None:
                continue
            self._n[direction] = count
            self._sum[direction] = float(total)
            self.trials += count
        last = payload.get("last_direction")
        if isinstance(last, str) and last in DIRECTIONS_LOOKUP:
            self.last_direction = last
        streak = _int(payload.get("streak"))
        if streak is not None:
            self.streak = max(0, streak)
        last_best = _num(payload.get("last_best_e2e"))
        if last_best is not None:
            self._last_best_seen = last_best
        last_no_improve = _int(payload.get("no_improve_rounds"))
        if last_no_improve is not None:
            self._last_no_improve = last_no_improve

    def to_state(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "n": dict(self._n),
            "sum": dict(self._sum),
            "trials": self.trials,
            "last_direction": self.last_direction,
            "streak": self.streak,
            "last_best_e2e": self._last_best_seen,
            "no_improve_rounds": self._last_no_improve,
        }

    @classmethod
    def from_state(cls, state: Dict[str, Any], **kwargs: Any) -> "Meta":
        obj = cls(**kwargs)
        payload = state.get("bandit") if isinstance(state, dict) else None
        if not isinstance(payload, dict) and isinstance(state, dict):
            # 也接受直接用 to_state() 的结果（没有 bandit 包装）
            if "n" in state or "sum" in state:
                payload = state
        if isinstance(payload, dict):
            obj._load_bandit(payload)
        elif isinstance(state, dict):
            obj._absorb(state)
        return obj

    # -- 选择 --------------------------------------------------------------
    def _best_ucb(self, pool: Sequence[str], bonus: Dict[str, float]) -> str:
        total = max(1, self.trials)

        def key(direction: str) -> Tuple[float, int]:
            score = self.ucb(direction, total=total, bonus=bonus.get(direction, 0.0))
            if score == float("inf"):
                score = 1e6 + bonus.get(direction, 0.0)
            return score, -DIRECTIONS_LOOKUP[direction]

        return max(pool, key=key)

    def _best_mean(self, pool: Sequence[str]) -> str:
        def key(direction: str) -> Tuple[float, int]:
            return self.mean(direction), -DIRECTIONS_LOOKUP[direction]

        return max(pool, key=key)

    def _describe(self, direction: str) -> str:
        count = self._n[direction]
        if count <= 0:
            return f"{direction}(n=0)"
        return (
            f"{direction}(mean={self.mean(direction):.3f},n={count},"
            f"ucb={self.ucb(direction):.3f})"
        )

    def choose(self, state: Dict[str, Any]) -> Plan:
        state = dict(state or {})
        self._absorb(state)
        self._implicit_reward(state)

        workload = str(state.get("workload") or getattr(config, "DEFAULT_WORKLOAD", "short_chat"))
        lessons = state.get("lessons") or []
        if isinstance(lessons, dict):
            lessons = [lessons]
        mask, bonus, forced = _lesson_priors(lessons)

        remaining, low_budget = _budget_state(state)
        patience = self.patience
        state_patience = _int(state.get("patience"))
        if state_patience is not None and state_patience > 0:
            patience = state_patience
        streak = max(self.streak, _state_streak(state))
        available = [direction for direction in DIRECTIONS if direction not in mask]
        masked_note = ""
        if not available:
            # lesson 把所有方向都屏蔽了：说明 lesson 互相矛盾，交回全空间
            available = list(DIRECTIONS)
            masked_note = "all directions masked; fall back to full space"
        elif mask:
            masked_note = "masked=" + ",".join(sorted(mask))

        last = self.last_direction
        mode: str
        if low_budget:
            mode = "exploit"
            direction = self._best_mean(available)
        else:
            mode = "explore"
            direction = self._best_ucb(available, bonus)
            if streak >= patience and last in available and len(available) > 1:
                pool = [item for item in available if item != last]
                switched = self._best_ucb(pool, bonus)
                if switched != direction:
                    direction = switched
                    mode = "switch"

        if mode == "exploit":
            explore_ratio = 0.05
        elif mode == "switch":
            explore_ratio = 0.35
        elif self.trials < len(DIRECTIONS):
            explore_ratio = 0.30
        else:
            explore_ratio = self.explore_ratio

        reason_parts: List[str] = []
        if mode == "exploit":
            reason_parts.append(
                "budget low"
                + (f" (remaining={remaining:g}min)" if remaining is not None else "")
                + f": exploit best {self._describe(direction)}"
            )
        elif mode == "switch":
            reason_parts.append(
                f"no improvement in {streak} round(s) on {last}: switch to "
                f"{self._describe(direction)}"
            )
        elif self.trials == 0:
            reason_parts.append(f"cold start: explore untried {self._describe(direction)}")
        else:
            reason_parts.append(f"ucb explore: {self._describe(direction)}")
        if bonus:
            notes = [
                f"{direction}{bonus[direction]:+.2f}"
                for direction in DIRECTIONS
                if abs(bonus.get(direction, 0.0)) > 1e-9
            ]
            if notes:
                reason_parts.append("lesson prior " + ", ".join(notes))
        if masked_note:
            reason_parts.append(masked_note)
        reason_parts.append(f"trials={self.trials}, explore={explore_ratio:.2f}")

        # 记住本轮方向，下一轮若 loop 只给 best_e2e_p99 也能归因
        self.last_direction = direction
        return Plan(
            workload=workload,
            direction=direction,
            explore_ratio=round(_clamp(explore_ratio), 4),
            forced=list(forced),
            reason="; ".join(reason_parts),
        )

    # -- 可观测性 ----------------------------------------------------------
    def stats(self) -> Dict[str, Any]:
        return {
            "trials": self.trials,
            "last_direction": self.last_direction,
            "streak": self.streak,
            "directions": {
                direction: {
                    "n": self._n[direction],
                    "mean": round(self.mean(direction), 6),
                    "ucb": (
                        None
                        if self._n[direction] == 0
                        else round(self.ucb(direction), 6)
                    ),
                }
                for direction in DIRECTIONS
            },
        }


__all__ = [
    "Meta",
    "DIRECTIONS",
    "DIRECTION_FIELDS",
    "DEFAULT_PATIENCE",
    "DEFAULT_EXPLORE_RATIO",
]
