"""从历史 run 记录中抽取可复用经验（lessons）。

纯离线、纯规则：同一批输入永远得到同一批 lesson，不调用 LLM、不读 GPU、
不访问网络。规则见 ``CONTRACT.md §5.5 A``：

- ``low_throughput_family``：某个 ``max_num_seqs`` family 的吞吐显著低于 baseline；
- ``no_effect_dimension``：某个搜索维度跨组差异 <2%（可冻结以省预算）；
- ``oom_condition``：出现 OOM（verdict 或 artifacts/metrics 文本）；
- ``winner_family``：某个 family 的 e2e_p99 优于 baseline 且吞吐不差；
- ``predictor_bias``：记录里同时带 predicted / measured 时的系统性预测偏差。

lesson_id 由 ``round_id + kind + 目标`` 确定性生成，便于幂等写入与审计；
``ts`` 留空，由调用方在落盘时填充。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from autotune.contracts import (
    Lesson,
    RunRecord,
    VERDICT_OOM,
    VERDICT_OK,
)

__all__ = [
    "extract_lessons",
    "LOW_THROUGHPUT_DROP",
    "NO_EFFECT_TOLERANCE",
    "WINNER_E2E_GAIN",
    "WINNER_THROUGHPUT_TOLERANCE",
    "PREDICTOR_BIAS_THRESHOLD",
    "SEQ_FAMILIES",
    "NO_EFFECT_DIMENSIONS",
]

# ---------------------------------------------------------------------------
# 阈值（全部集中在这里，tests 可直接引用，避免魔法数字散落）
# ---------------------------------------------------------------------------
#: family 平均吞吐比 baseline 低多少才算 ``low_throughput_family``（10%）。
LOW_THROUGHPUT_DROP = 0.10
#: 维度跨组相对差异小于该值就算“无影响”（2%）。
NO_EFFECT_TOLERANCE = 0.02
#: winner family 的 e2e_p99 至少要比 baseline 好 3%。
WINNER_E2E_GAIN = 0.03
#: winner family 的吞吐允许比 baseline 低 2%（视为“不差”）。
WINNER_THROUGHPUT_TOLERANCE = 0.02
#: 预测相对偏差绝对值超过 15% 才生成 ``predictor_bias``。
PREDICTOR_BIAS_THRESHOLD = 0.15
#: 一个 family / 分组至少要有 2 条 ok 记录才下结论。
MIN_GROUP_SIZE = 2

#: 参与“无影响维度”判定的字段（max_num_seqs 由 family 规则单独处理）。
NO_EFFECT_DIMENSIONS: Tuple[str, ...] = (
    "block_size",
    "max_num_batched_tokens",
    "gpu_memory_utilization",
    "enable_prefix_caching",
    "kv_offloading_size_gib",
)

#: 预测偏差比较的指标。
_PREDICTED_METRICS: Tuple[str, ...] = (
    "e2e_p99",
    "ttft_p99",
    "throughput_rps",
    "vram_peak_gb",
)

_SLUG_RE = re.compile(r"[^0-9a-zA-Z]+")
_OOM_RE = re.compile(r"\boom\b|out\s+of\s+memory|cuda.*memory", re.IGNORECASE)


@dataclass(frozen=True)
class _Family:
    """连续 ``max_num_seqs`` 区间及其稳定标签。"""

    label: str
    lo: int
    hi: Optional[int]

    def contains(self, seqs: float) -> bool:
        if seqs < self.lo:
            return False
        return self.hi is None or seqs <= self.hi

    def describe(self) -> str:
        if self.hi is None:
            return f"max_num_seqs>={self.lo}"
        return f"{self.lo}<=max_num_seqs<={self.hi}"


#: 三类并发 family（low / mid / high），覆盖 space.MAX_NUM_SEQS。
SEQ_FAMILIES: Tuple[_Family, ...] = (
    _Family("seqs_le_32", 0, 32),
    _Family("seqs_33_96", 33, 96),
    _Family("seqs_ge_97", 97, None),
)


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def _num(value: Any) -> Optional[float]:
    """把 int/float/数字字符串转成 float；bool 和坏值返回 None。"""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
    return None


def _metric(record: RunRecord, key: str) -> Optional[float]:
    """读取数值指标，缺失/非数值返回 None。"""
    metrics = record.metrics if isinstance(record.metrics, dict) else {}
    return _num(metrics.get(key))


def _policy_value(record: RunRecord, field: str) -> Any:
    policy = record.policy if isinstance(record.policy, dict) else {}
    return policy.get(field)


def _is_ok(record: RunRecord) -> bool:
    return str(record.verdict) == VERDICT_OK


def _mean(values: Sequence[float]) -> float:
    return sum(values) / float(len(values)) if values else 0.0


def _clamp(value: float, lo: float = 0.0, hi: float = 0.95) -> float:
    return max(lo, min(hi, value))


def _slug(text: str) -> str:
    """把任意标签压成 lesson_id 可用的稳定片段。"""
    out = _SLUG_RE.sub("_", str(text)).strip("_")
    return out or "na"


def _lesson_id(round_id: str, kind: str, target: str) -> str:
    return f"L-{_slug(round_id)}-{_slug(kind)}-{_slug(target)}"


def _new_lesson(
    round_id: str,
    kind: str,
    target: str,
    condition: str,
    action: str,
    expected_effect: str,
    confidence: float,
    evidence: Iterable[str],
) -> Lesson:
    ids = sorted({str(run_id) for run_id in evidence if run_id})
    return Lesson(
        lesson_id=_lesson_id(round_id, kind, target),
        round_id=str(round_id),
        kind=kind,
        condition=condition,
        action=action,
        expected_effect=expected_effect,
        confidence=round(_clamp(confidence), 3),
        evidence=ids,
    )


def _family_of(record: RunRecord) -> Optional[_Family]:
    seqs = _num(_policy_value(record, "max_num_seqs"))
    if seqs is None:
        return None
    for family in SEQ_FAMILIES:
        if family.contains(seqs):
            return family
    return None


def _drop_baseline(records: List[RunRecord], baseline: Optional[RunRecord]) -> List[RunRecord]:
    """性能类规则不把 baseline 自己算进候选 family。"""
    if baseline is None:
        return list(records)
    return [r for r in records if r.run_id != baseline.run_id]


def _group_by(
    records: Sequence[RunRecord],
    key_fn,
) -> Dict[Any, List[RunRecord]]:
    groups: Dict[Any, List[RunRecord]] = {}
    for record in records:
        key = key_fn(record)
        if key is None:
            continue
        groups.setdefault(key, []).append(record)
    return groups


# ---------------------------------------------------------------------------
# 规则 1：low_throughput_family
# ---------------------------------------------------------------------------
def _low_throughput_lessons(
    records: List[RunRecord],
    baseline: Optional[RunRecord],
    round_id: str,
) -> List[Lesson]:
    if baseline is None:
        return []
    base_tp = _metric(baseline, "throughput_rps")
    if base_tp is None or base_tp <= 0:
        return []

    candidates = [r for r in _drop_baseline(records, baseline)
                  if _is_ok(r) and _metric(r, "throughput_rps") is not None]
    out: List[Lesson] = []
    for family, group in _group_by(candidates, _family_of).items():
        if len(group) < MIN_GROUP_SIZE:
            continue
        mean_tp = _mean([_metric(r, "throughput_rps") for r in group])  # type: ignore[arg-type]
        drop = 1.0 - (mean_tp / base_tp)
        if drop <= LOW_THROUGHPUT_DROP:
            continue
        confidence = 0.55 + min(0.3, drop - LOW_THROUGHPUT_DROP) + min(0.1, 0.05 * (len(group) - 2))
        out.append(_new_lesson(
            round_id=round_id,
            kind="low_throughput_family",
            target=family.label,
            condition=(
                f"{family.describe()}: mean throughput_rps={mean_tp:.2f} vs "
                f"baseline {base_tp:.2f} ({drop:.1%} lower, n={len(group)})"
            ),
            action=(
                f"deprioritize {family.describe()} and force at least 2 "
                "high-concurrency candidates in the next round"
            ),
            expected_effect=(
                f"recover up to {drop:.0%} throughput by leaving the "
                f"low-throughput family {family.label}"
            ),
            confidence=confidence,
            evidence=[r.run_id for r in group],
        ))
    return out


# ---------------------------------------------------------------------------
# 规则 2：no_effect_dimension
# ---------------------------------------------------------------------------
def _dimension_groups(
    records: Sequence[RunRecord],
    field: str,
    metric: str,
) -> Dict[Any, List[RunRecord]]:
    usable = [r for r in records
              if _is_ok(r)
              and _policy_value(r, field) is not None
              and _metric(r, metric) is not None]
    # 用 (类型, repr) 做 key：True / 1 / 1.0 不会被混在一起。
    return _group_by(
        usable,
        lambda r: (type(_policy_value(r, field)).__name__, repr(_policy_value(r, field))),
    )


def _no_effect_lessons(
    records: List[RunRecord],
    round_id: str,
    baseline: Optional[RunRecord],
) -> List[Lesson]:
    candidates = _drop_baseline([r for r in records if _is_ok(r)], baseline)
    out: List[Lesson] = []
    for field in NO_EFFECT_DIMENSIONS:
        lesson = None
        for metric in ("e2e_p99", "throughput_rps"):
            groups = _dimension_groups(candidates, field, metric)
            big = {k: v for k, v in groups.items() if len(v) >= MIN_GROUP_SIZE}
            if len(big) < 2:
                # 该指标数据不足：退到下一个指标
                continue
            means = {k: _mean([_metric(r, metric) for r in group])  # type: ignore[arg-type]
                     for k, group in big.items()}
            global_mean = _mean(list(means.values()))
            if global_mean <= 0:
                continue
            spread = (max(means.values()) - min(means.values())) / abs(global_mean)
            if spread >= NO_EFFECT_TOLERANCE:
                # 当前指标已证明该维度有影响，不再用另一个指标“翻案”。
                break
            # 选表现最好的取值（e2e 取最小、吞吐取最大），并列时按 key 稳定排序。
            best_key = min(
                big,
                key=lambda k: (means[k] if metric == "e2e_p99" else -means[k], k),
            )
            best_value = _policy_value(big[best_key][0], field)
            total = sum(len(group) for group in big.values())
            label = "/".join(sorted(str(_policy_value(big[k][0], field)) for k in big))
            confidence = (
                0.55
                + min(0.25, (NO_EFFECT_TOLERANCE - spread) / NO_EFFECT_TOLERANCE * 0.25)
                + min(0.1, 0.02 * (total - 4))
            )
            lesson = _new_lesson(
                round_id=round_id,
                kind="no_effect_dimension",
                target=field,
                condition=(
                    f"{field} in [{label}] changes {metric} by only "
                    f"{spread:.2%} (<{NO_EFFECT_TOLERANCE:.0%}, n={total})"
                ),
                action=(
                    f"freeze {field}={best_value!r} (weight 0) in the next "
                    "round and spend the budget on responsive dimensions"
                ),
                expected_effect=(
                    f"save search budget without losing measurable {metric} "
                    f"(<{NO_EFFECT_TOLERANCE:.0%} across {field})"
                ),
                confidence=confidence,
                evidence=[r.run_id for group in big.values() for r in group],
            )
            break
        if lesson is not None:
            out.append(lesson)
    return out


# ---------------------------------------------------------------------------
# 规则 3：oom_condition
# ---------------------------------------------------------------------------
def _oom_text(record: RunRecord) -> str:
    parts: List[str] = [str(record.verdict)]
    for container in (record.metrics, record.artifacts, record.budget):
        if isinstance(container, dict):
            for key, value in container.items():
                if isinstance(value, (str, int, float)) and not isinstance(value, bool):
                    parts.append(f"{key}={value}")
            error = container.get("error") or container.get("reason") or container.get("failure_reason")
            if error:
                parts.append(str(error))
    return " ".join(parts)


def _oom_lessons(records: List[RunRecord], round_id: str) -> List[Lesson]:
    oom = [r for r in records if str(r.verdict) == VERDICT_OOM or _OOM_RE.search(_oom_text(r))]
    if not oom:
        return []

    utils: List[float] = []
    seqs: List[float] = []
    for record in oom:
        util = _num(_policy_value(record, "gpu_memory_utilization"))
        if util is not None:
            utils.append(util)
        n_seqs = _num(_policy_value(record, "max_num_seqs"))
        if n_seqs is not None:
            seqs.append(n_seqs)

    details: List[str] = [f"n={len(oom)}"]
    if utils:
        details.append(f"gpu_memory_utilization>={min(utils):.2f}")
    if seqs:
        details.append(f"max_num_seqs>={min(seqs):.0f}")

    if utils:
        cap = round(max(0.75, min(utils) - 0.02), 2)
        action = (
            f"cap gpu_memory_utilization<={cap:.2f} and apply an OOM penalty "
            "to candidates above the observed KV footprint"
        )
    else:
        action = (
            "apply an OOM penalty and keep candidates inside the KV budget "
            "before the next round"
        )

    verdict_ooms = sum(1 for r in oom if str(r.verdict) == VERDICT_OOM)
    confidence = 0.8 + min(0.15, 0.03 * (len(oom) - 1))
    if verdict_ooms == 0:
        confidence = 0.7
    return [_new_lesson(
        round_id=round_id,
        kind="oom_condition",
        target="oom",
        condition="OOM observed (" + ", ".join(details) + ")",
        action=action,
        expected_effect="avoid wasted evaluation time and failed boots caused by OOM",
        confidence=confidence,
        evidence=[r.run_id for r in oom],
    )]


# ---------------------------------------------------------------------------
# 规则 4：winner_family
# ---------------------------------------------------------------------------
def _winner_lessons(
    records: List[RunRecord],
    baseline: Optional[RunRecord],
    round_id: str,
) -> List[Lesson]:
    if baseline is None:
        return []
    base_e2e = _metric(baseline, "e2e_p99")
    base_tp = _metric(baseline, "throughput_rps")
    if base_e2e is None or base_e2e <= 0 or base_tp is None or base_tp <= 0:
        return []

    candidates = [
        r for r in _drop_baseline(records, baseline)
        if _is_ok(r) and _metric(r, "e2e_p99") is not None and _metric(r, "throughput_rps") is not None
    ]
    out: List[Lesson] = []
    for family, group in sorted(_group_by(candidates, _family_of).items(),
                                key=lambda item: item[0].label):
        if len(group) < MIN_GROUP_SIZE:
            continue
        mean_e2e = _mean([_metric(r, "e2e_p99") for r in group])  # type: ignore[arg-type]
        mean_tp = _mean([_metric(r, "throughput_rps") for r in group])  # type: ignore[arg-type]
        gain = 1.0 - (mean_e2e / base_e2e)
        if gain < WINNER_E2E_GAIN:
            continue
        if mean_tp < base_tp * (1.0 - WINNER_THROUGHPUT_TOLERANCE):
            continue
        confidence = 0.55 + min(0.3, gain) + min(0.1, 0.05 * (len(group) - 2))
        out.append(_new_lesson(
            round_id=round_id,
            kind="winner_family",
            target=family.label,
            condition=(
                f"{family.describe()}: mean e2e_p99={mean_e2e:.1f} vs baseline "
                f"{base_e2e:.1f} ({gain:.1%} better), mean throughput_rps="
                f"{mean_tp:.2f} vs {base_tp:.2f} (n={len(group)})"
            ),
            action=(
                f"keep {family.describe()} as an anchor family and allocate "
                "at least one candidate per round"
            ),
            expected_effect=(
                f"retain >= {gain:.0%} e2e_p99 improvement at equal-or-better throughput"
            ),
            confidence=confidence,
            evidence=[r.run_id for r in group],
        ))
    return out


# ---------------------------------------------------------------------------
# 规则 5：predictor_bias
# ---------------------------------------------------------------------------
def _predicted_map(record: RunRecord) -> Dict[str, float]:
    """从 artifacts/metrics 提取 predicted；兼容嵌套与 ``predicted_*`` 平铺。"""
    for container in (record.artifacts, record.metrics):
        if isinstance(container, dict):
            nested = container.get("predicted")
            if isinstance(nested, dict) and nested:
                return {k: v for k, v in ((k, _num(v)) for k, v in nested.items()) if v is not None}
    metrics = record.metrics if isinstance(record.metrics, dict) else {}
    flat: Dict[str, float] = {}
    for metric in _PREDICTED_METRICS:
        value = _num(metrics.get("predicted_" + metric))
        if value is not None:
            flat[metric] = value
    return flat


def _predictor_bias_lessons(records: List[RunRecord], round_id: str) -> List[Lesson]:
    pairs: Dict[str, List[Tuple[str, float, float]]] = {}
    for record in records:
        predicted = _predicted_map(record)
        if not predicted:
            continue
        for metric in _PREDICTED_METRICS:
            if metric not in predicted:
                continue
            measured = _metric(record, metric)
            if measured is None or measured == 0:
                continue
            pairs.setdefault(metric, []).append(
                (str(record.run_id), float(predicted[metric]), float(measured))
            )

    out: List[Lesson] = []
    for metric in _PREDICTED_METRICS:
        rows = pairs.get(metric, [])
        if len(rows) < MIN_GROUP_SIZE:
            continue
        mean_pred = _mean([p for _, p, _ in rows])
        mean_meas = _mean([m for _, _, m in rows])
        if mean_meas == 0:
            continue
        mean_rel = (mean_pred - mean_meas) / abs(mean_meas)
        if abs(mean_rel) < PREDICTOR_BIAS_THRESHOLD:
            continue
        factor = mean_meas / mean_pred if mean_pred != 0 else 1.0
        direction = "over-predicts" if mean_rel > 0 else "under-predicts"
        confidence = (
            0.55
            + min(0.25, abs(mean_rel) - PREDICTOR_BIAS_THRESHOLD)
            + min(0.1, 0.02 * (len(rows) - 2))
        )
        out.append(_new_lesson(
            round_id=round_id,
            kind="predictor_bias",
            target=metric,
            condition=(
                f"surrogate {direction} {metric}: mean predicted={mean_pred:.2f} "
                f"vs measured={mean_meas:.2f} ({mean_rel:+.1%}, n={len(rows)})"
            ),
            action=(
                f"multiply predicted {metric} by {factor:.3f} before ranking "
                "or widen its uncertainty"
            ),
            expected_effect=(
                f"reduce {metric} prediction bias from {mean_rel:+.1%} toward 0"
            ),
            confidence=confidence,
            evidence=[run_id for run_id, _, _ in rows],
        ))
    return out


# ---------------------------------------------------------------------------
# 公开入口
# ---------------------------------------------------------------------------
_KIND_ORDER = {
    "low_throughput_family": 0,
    "no_effect_dimension": 1,
    "oom_condition": 2,
    "winner_family": 3,
    "predictor_bias": 4,
}


def extract_lessons(
    records: List[RunRecord],
    baseline: Optional[RunRecord],
    round_id: str,
) -> List[Lesson]:
    """从一轮 run 记录里抽取 lessons（确定性、无副作用）。

    参数
    ----
    records:
        本轮（或本轮 + 历史热启动）的 RunRecord 列表；函数不修改入参。
    baseline:
        对照 run；只影响吞吐/时延类规则，``None`` 时只跑 OOM / 预测偏差规则。
    round_id:
        写入 Lesson 与 lesson_id 的轮次标识。

    返回
    ----
    按 ``(kind 固定顺序, lesson_id)`` 排序的 ``list[Lesson]``；每条都带
    非空 ``evidence``。没有足够证据时返回 ``[]``。
    """
    if not records:
        return []
    cleaned = [r for r in records if isinstance(r, RunRecord)]
    if not cleaned:
        return []
    round_id = str(round_id or "")

    lessons: List[Lesson] = []
    lessons.extend(_low_throughput_lessons(cleaned, baseline, round_id))
    lessons.extend(_no_effect_lessons(cleaned, round_id, baseline))
    lessons.extend(_oom_lessons(cleaned, round_id))
    lessons.extend(_winner_lessons(cleaned, baseline, round_id))
    lessons.extend(_predictor_bias_lessons(cleaned, round_id))

    # 同一规则可能因为重复 run 产生重复 id：保留第一次（输入顺序稳定）。
    seen = set()
    unique: List[Lesson] = []
    for lesson in lessons:
        if lesson.lesson_id in seen:
            continue
        seen.add(lesson.lesson_id)
        unique.append(lesson)

    unique.sort(key=lambda l: (_KIND_ORDER.get(l.kind, 99), l.lesson_id))
    return unique
