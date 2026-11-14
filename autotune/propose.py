"""候选生成与排序（CONTRACT.md §4.3）。

设计要点：
- 生成完全由 ``(n, seed)`` 决定：随机数只来自 ``random.Random(seed)``，
  去重用插入有序的 dict，避免 set 迭代顺序带来的不确定性。
- 排序只读历史 ``RunRecord``；没有历史时用 baseline 距离启发式，
  有历史时用参数归一化 kNN（workload 匹配加权）。
- ``rank`` 不修改入参 list，也不改写入参 Candidate 的 ``predicted``，
  返回的是带预测值的浅拷贝。
"""
from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from autotune import config
from autotune.contracts import (
    SOURCE_ANCHOR,
    SOURCE_BASELINE,
    SOURCE_DIVERSE,
    SOURCE_MUTATION,
    SOURCE_RANDOM,
    VERDICT_OK,
    Candidate,
    Policy,
    RunRecord,
)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
N_ANCHOR = 3
N_MUTATION = 18
N_DIVERSE = 3
DEFAULT_N = N_ANCHOR + N_MUTATION + N_DIVERSE
KNN_K = 5
MAX_FILL_ATTEMPTS = 400

METRIC_KEYS = ("e2e_p99", "ttft_p99", "vram_peak_gb", "throughput_rps")
LOWER_IS_BETTER = ("e2e_p99", "ttft_p99", "vram_peak_gb")

# 离散取值（优先用 config.SEARCH_SPACE，保持和 Agent A 一致）
_SEARCH_SPACE = dict(getattr(config, "SEARCH_SPACE", {}) or {})
BLOCK_SIZES = list(_SEARCH_SPACE.get("block_size", [16, 32, 64, 128]))
SEQ_COUNTS = list(_SEARCH_SPACE.get("max_num_seqs", [32, 48, 64, 96, 128]))
BATCH_TOKENS = list(_SEARCH_SPACE.get("max_num_batched_tokens", [4096, 8192, 16384]))
GPU_MEMS = list(_SEARCH_SPACE.get("gpu_memory_utilization", [0.78, 0.80, 0.82, 0.85, 0.88, 0.90]))
OFFLOADS = list(_SEARCH_SPACE.get("kv_offloading_size_gib", [0.0, 8.0, 16.0]))

# 参数距离权重：调度/吞吐相关维度权重高，块大小/开关权重低
FEATURE_WEIGHTS = (
    ("max_num_seqs", 1.0),
    ("gpu_memory_utilization", 0.8),
    ("max_num_batched_tokens", 0.7),
    ("block_size", 0.5),
    ("enable_prefix_caching", 0.35),
    ("kv_offloading_size_gib", 0.35),
)

_NUM_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _log2(value: float) -> float:
    return math.log(value, 2.0) if value > 0 else 0.0


def _num(value: Any) -> Optional[float]:
    """把指标值转成 float；无法识别返回 None（绝不抛异常）。"""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        out = float(value)
        return out if math.isfinite(out) else None
    if isinstance(value, str):
        match = _NUM_RE.search(value.replace(",", "").replace("_", ""))
        if not match:
            return None
        try:
            out = float(match.group(0))
        except ValueError:
            return None
        return out if math.isfinite(out) else None
    # numpy 标量（np.float32/int64）等有 __float__ 的对象
    if hasattr(value, "__float__"):
        try:
            out = float(value)
        except (TypeError, ValueError):
            return None
        return out if math.isfinite(out) else None
    return None


def _canonical(space: Any, policy: Policy) -> str:
    """优先用 Space.canonical（Agent A），失败则退回 Policy.canonical。"""
    if space is not None:
        try:
            return str(space.canonical(policy))
        except Exception:  # noqa: BLE001 - 契约要求不因实现差异崩溃
            pass
    return policy.canonical()


def _validate(space: Any, policy: Policy) -> Tuple[bool, str]:
    if space is not None:
        try:
            ok, why = space.validate(policy)
            return bool(ok), str(why or "")
        except Exception as exc:  # noqa: BLE001
            return False, f"validate raised: {exc}"
    try:
        policy.validate()
        return True, ""
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def _policy_label(policy: Policy) -> str:
    """一行短配置，用于 reason / 日志。"""
    return (
        f"bs={policy.block_size},seqs={policy.max_num_seqs},"
        f"batch={policy.max_num_batched_tokens},mem={policy.gpu_memory_utilization:g},"
        f"prefix={'on' if policy.enable_prefix_caching else 'off'},"
        f"offload={policy.kv_offloading_size_gib:g}"
    )


def _features(policy: Policy) -> Dict[str, float]:
    """把 6 个搜索字段归一化到大致 [0, 1]，供距离计算使用。"""
    return {
        "block_size": _clamp(_log2(float(policy.block_size) / 16.0) / 3.0),
        "max_num_seqs": _clamp((float(policy.max_num_seqs) - 32.0) / 96.0),
        "max_num_batched_tokens": _clamp(
            _log2(float(policy.max_num_batched_tokens) / 4096.0) / 2.0
        ),
        "gpu_memory_utilization": _clamp(
            (float(policy.gpu_memory_utilization) - 0.75) / 0.17
        ),
        "enable_prefix_caching": 1.0 if policy.enable_prefix_caching else 0.0,
        "kv_offloading_size_gib": _clamp(float(policy.kv_offloading_size_gib) / 16.0),
    }


def _distance(feat_a: Dict[str, float], feat_b: Dict[str, float]) -> float:
    total = 0.0
    weight_sum = 0.0
    for name, weight in FEATURE_WEIGHTS:
        total += weight * (feat_a.get(name, 0.0) - feat_b.get(name, 0.0)) ** 2
        weight_sum += weight
    return math.sqrt(total / weight_sum) if weight_sum else 0.0


def _copy_candidate(candidate: Candidate) -> Candidate:
    return Candidate.from_dict(candidate.to_dict())


def _policy_from_record(record: RunRecord) -> Optional[Policy]:
    try:
        policy = Policy.from_dict(record.policy or {})
    except Exception:  # noqa: BLE001
        return None
    return policy


def _record_workload_name(record: RunRecord) -> str:
    workload = record.workload if isinstance(record.workload, dict) else {}
    for key in ("name", "workload", "id"):
        value = workload.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _record_metrics(record: RunRecord) -> Dict[str, Optional[float]]:
    metrics = record.metrics if isinstance(record.metrics, dict) else {}
    return {key: _num(metrics.get(key)) for key in METRIC_KEYS}


# ---------------------------------------------------------------------------
# 预测
# ---------------------------------------------------------------------------
def _kv_budget(space: Any, policy: Policy) -> Dict[str, Any]:
    if space is not None:
        try:
            budget = space.kv_budget(policy)
            if isinstance(budget, dict):
                return budget
        except Exception:  # noqa: BLE001
            pass
    vram_gb = float(getattr(config, "MACHINE", {}).get("vram_gb", 80) or 80)
    kv_pool_gib = max(0.1, vram_gb * policy.gpu_memory_utilization - 16.4 - 3.0)
    return {
        "kv_bytes_per_token": 147456,
        "kv_pool_gib": kv_pool_gib,
        "max_concurrent_8k": kv_pool_gib * (1024 ** 3) / (147456.0 * 8192.0),
        "vram_gb": vram_gb,
    }


def _heuristic_predict(
    space: Any, policy: Policy, distance_from_baseline: float = 0.0
) -> Dict[str, float]:
    """没有历史时的解析式粗估（只用于排序，不是性能承诺）。"""
    budget = _kv_budget(space, policy)
    vram_gb = float(_num(budget.get("vram_gb")) or 80.0)
    cap = float(_num(budget.get("max_concurrent_8k")) or 44.7)

    effective = max(1.0, min(float(policy.max_num_seqs), cap))
    seq_ratio = effective / 64.0
    prefix = 1.06 if policy.enable_prefix_caching else 1.0
    offload = 0.92 if policy.kv_offloading_size_gib > 0 else 1.0
    batch_eff = (8192.0 / max(4096.0, float(policy.max_num_batched_tokens))) ** 0.12
    thrash = 0.85 if cap < float(policy.max_num_seqs) else 1.0

    throughput = 22.0 * (0.45 + 0.55 * seq_ratio) * prefix * offload * batch_eff * thrash
    throughput = max(0.5, throughput)

    ttft = (0.38 + 0.011 * effective) * (0.88 if policy.enable_prefix_caching else 1.06)
    ttft += 0.10 * float(policy.kv_offloading_size_gib) / 8.0
    ttft = max(0.05, ttft)

    out_per_stream = max(1.0, throughput * 256.0 / max(1.0, effective))
    e2e = ttft + 1.25 * 256.0 / out_per_stream
    if policy.kv_offloading_size_gib > 0:
        e2e *= 1.04

    vram = vram_gb * float(policy.gpu_memory_utilization) + 0.8 * float(
        policy.kv_offloading_size_gib
    )
    uncertainty = _clamp(0.18 + 0.55 * distance_from_baseline, 0.05, 1.0)
    return {
        "e2e_p99": round(e2e, 4),
        "ttft_p99": round(ttft, 4),
        "throughput_rps": round(throughput, 4),
        "vram_peak_gb": round(vram, 4),
        "uncertainty": round(uncertainty, 4),
    }


def _knn_predict(
    feat: Dict[str, float],
    rows: Sequence[RunRecord],
    workload: str,
    k: int = KNN_K,
) -> Tuple[Dict[str, float], float, int]:
    """参数空间 kNN；返回 (预测指标, 相对不确定度, 邻居数)。"""
    neighbors: List[Tuple[float, Dict[str, Optional[float]]]] = []
    for record in rows:
        if not isinstance(record, RunRecord):
            continue
        policy = _policy_from_record(record)
        if policy is None:
            continue
        metrics = _record_metrics(record)
        if all(value is None for value in metrics.values()):
            continue
        dist = _distance(feat, _features(policy))
        row_workload = _record_workload_name(record)
        if row_workload and workload and row_workload != workload:
            dist *= 1.35
        neighbors.append((dist, metrics))
    if not neighbors:
        return {}, 0.0, 0

    neighbors.sort(key=lambda item: item[0])
    neighbors = neighbors[: max(1, min(int(k), len(neighbors)))]

    predicted: Dict[str, float] = {}
    dispersions: List[float] = []
    for metric in METRIC_KEYS:
        pairs = [(dist, vals[metric]) for dist, vals in neighbors if vals[metric] is not None]
        if not pairs:
            continue
        weights = [1.0 / (0.05 + dist) for dist, _ in pairs]
        weight_sum = sum(weights)
        mean = sum(w * float(v) for w, (_, v) in zip(weights, pairs)) / weight_sum
        mad = sum(w * abs(float(v) - mean) for w, (_, v) in zip(weights, pairs)) / weight_sum
        predicted[metric] = mean
        dispersions.append(mad / max(abs(mean), 1e-6))

    uncertainty = max(dispersions) if dispersions else 0.5
    count = len(neighbors)
    if count < 3:
        uncertainty = max(uncertainty, 0.15) + 0.08
    return predicted, _clamp(uncertainty, 0.01, 1.0), count


def _reference(predicted: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """本轮候选集内的理想点（最小化三个指标、最大化吞吐）。"""
    ref: Dict[str, float] = {"throughput_rps": 0.0}
    for metric in LOWER_IS_BETTER:
        values = [
            float(p[metric])
            for p in predicted
            if _num(p.get(metric)) is not None and float(p[metric]) > 0
        ]
        ref[metric] = min(values) if values else 1.0
    tps = [
        float(p["throughput_rps"])
        for p in predicted
        if _num(p.get("throughput_rps")) is not None and float(p["throughput_rps"]) > 0
    ]
    ref["throughput_rps"] = max(tps) if tps else 1.0
    return ref


def _score(predicted: Dict[str, Any], ref: Dict[str, float]) -> float:
    tp = float(_num(predicted.get("throughput_rps")) or 0.0)
    e2e = float(_num(predicted.get("e2e_p99")) or ref["e2e_p99"])
    ttft = float(_num(predicted.get("ttft_p99")) or ref["ttft_p99"])
    vram = float(_num(predicted.get("vram_peak_gb")) or ref["vram_peak_gb"])
    uncertainty = _clamp(float(_num(predicted.get("uncertainty")) or 0.5))

    score = (
        1.00 * (tp / max(ref["throughput_rps"], 1e-9))
        - 0.55 * (e2e / max(ref["e2e_p99"], 1e-9))
        - 0.25 * (ttft / max(ref["ttft_p99"], 1e-9))
        - 0.25 * (vram / max(ref["vram_peak_gb"], 1e-9))
        - 0.20 * uncertainty
    )
    if not math.isfinite(score):
        return -1e9
    return score


# ---------------------------------------------------------------------------
# v0.5 自迭代：lesson → 强制族 / 冻结维度
# ---------------------------------------------------------------------------
MIN_HIGH_CONC_CANDIDATES = 2
HIGH_CONC_MIN_SEQS = 96

_FIELD_KEYWORDS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("max_num_seqs", ("max_num_seqs", "num_seqs", "seqs", "concurrency", "并发", "序列")),
    (
        "max_num_batched_tokens",
        ("max_num_batched_tokens", "batched_tokens", "batch_tokens", "batched", "batch"),
    ),
    (
        "gpu_memory_utilization",
        ("gpu_memory_utilization", "gpu_memory", "memory_util", "gpu_mem", "utilization", "显存"),
    ),
    ("enable_prefix_caching", ("enable_prefix_caching", "prefix_caching", "prefix", "前缀")),
    (
        "kv_offloading_size_gib",
        ("kv_offloading_size_gib", "kv_offloading", "offloading", "offload", "卸载"),
    ),
    ("block_size", ("block_size", "blocksize", "block", "块大小", "块")),
)

_NUM_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _detect_field(text: str) -> Optional[str]:
    low = str(text or "").lower()
    if not low.strip():
        return None
    for name, keywords in _FIELD_KEYWORDS:
        if any(keyword in low for keyword in keywords):
            return name
    return None


def _numbers(text: str) -> List[float]:
    out: List[float] = []
    for match in _NUM_RE.finditer(str(text or "").replace(",", "")):
        try:
            out.append(float(match.group(0)))
        except ValueError:
            continue
    return out


def _lesson_value(lesson: Any, key: str, default: Any = None) -> Any:
    if isinstance(lesson, dict):
        return lesson.get(key, default)
    return getattr(lesson, key, default)


def _lesson_text(lesson: Any) -> str:
    parts = [
        str(_lesson_value(lesson, key) or "")
        for key in ("condition", "action", "expected_effect")
    ]
    return " ".join(part for part in parts if part)


def _ceil_choice(values: Sequence[int], target: int) -> int:
    usable = sorted(int(v) for v in values if int(v) >= int(target))
    return usable[0] if usable else max(int(v) for v in values)


def _forced_entries(lesson: Any) -> List[Any]:
    raw = _lesson_value(lesson, "forced", None)
    if isinstance(raw, (dict, str)):
        return [raw]
    if isinstance(raw, (list, tuple)):
        return [item for item in raw if isinstance(item, (dict, str))]
    return []


def _force_requirements(space: Any, lessons: Sequence[Any]) -> Dict[str, Any]:
    """汇总“强制高并发”要求：space.forced 优先，其次 lesson.forced / 低吞吐族。"""
    min_count = MIN_HIGH_CONC_CANDIDATES
    threshold = HIGH_CONC_MIN_SEQS
    active = False

    forced = getattr(space, "forced", None) if space is not None else None
    if isinstance(forced, dict) and forced.get("high_concurrency"):
        active = True
        min_count = max(1, int(forced.get("min_high_conc_candidates") or min_count))
        threshold = _ceil_choice(
            SEQ_COUNTS, max(int(forced.get("min_max_num_seqs") or threshold), HIGH_CONC_MIN_SEQS)
        )

    for lesson in lessons or []:
        kind = str(_lesson_value(lesson, "kind", "") or "")
        text = _lesson_text(lesson)
        field = _detect_field(text)
        if kind == "low_throughput_family" and field in (None, "max_num_seqs"):
            active = True
            for number in _numbers(text):
                if number >= MIN_HIGH_CONC_CANDIDATES * 16:
                    threshold = _ceil_choice(SEQ_COUNTS, max(int(number), HIGH_CONC_MIN_SEQS))
                    break
        for entry in _forced_entries(lesson):
            if isinstance(entry, dict):
                if entry.get("high_concurrency"):
                    active = True
                field_name = str(entry.get("field") or entry.get("name") or "")
                value = entry.get("value", entry.get("min"))
                if value is None:
                    value = entry.get("min_max_num_seqs")
                if field_name in ("max_num_seqs", "high_concurrency", "") and _num(value) is not None:
                    active = True
                    threshold = _ceil_choice(SEQ_COUNTS, max(int(float(value)), HIGH_CONC_MIN_SEQS))
                if _num(entry.get("min_candidates")) is not None:
                    min_count = max(1, int(float(entry["min_candidates"])))
            else:
                low = str(entry)
                if "max_num_seqs" in low or "high_conc" in low or "并发" in low:
                    active = True
                    numbers = [n for n in _numbers(low) if n >= 32]
                    if numbers:
                        threshold = _ceil_choice(SEQ_COUNTS, max(int(max(numbers)), HIGH_CONC_MIN_SEQS))

    return {"active": active, "min_count": min_count, "min_max_num_seqs": threshold}


def _frozen_fields(space: Any, lessons: Sequence[Any]) -> set:
    """冻结维度：Space 的开关状态 + no_effect_dimension lesson。"""
    frozen = set()
    if space is not None:
        getter = getattr(space, "frozen_fields", None)
        if callable(getter):
            try:
                frozen |= {str(name) for name in getter()}
            except Exception:  # noqa: BLE001
                pass
        fields = getattr(space, "fields", None)
        if isinstance(fields, dict):
            for name, spec in fields.items():
                if not isinstance(spec, dict):
                    continue
                weights = spec.get("weights")
                if spec.get("enabled") is False or spec.get("frozen") is True:
                    frozen.add(str(name))
                elif isinstance(weights, (list, tuple)) and weights and all(
                    _num(w) is not None and float(w) <= 0 for w in weights
                ):
                    frozen.add(str(name))
    for lesson in lessons or []:
        if str(_lesson_value(lesson, "kind", "") or "") == "no_effect_dimension":
            field = _detect_field(_lesson_text(lesson))
            if field:
                frozen.add(field)
    return frozen


def _apply_frozen(policy: Policy, anchor: Policy, frozen: Sequence[str]) -> Policy:
    """把冻结维度重置成 anchor 的值；不冻结的字段原样保留。"""
    if not frozen:
        return policy
    data = policy.to_dict()
    base = anchor.to_dict()
    for name in frozen:
        if name in data and name in base:
            data[name] = base[name]
    return Policy.from_dict(data)


def _raise_concurrency(policy: Policy, threshold: int) -> Policy:
    """lesson 判低并发族无效时，把新候选抬到强制阈值（含 batch 约束）。"""
    if int(policy.max_num_seqs) >= int(threshold):
        return policy
    data = policy.to_dict()
    data["max_num_seqs"] = int(threshold)
    data["max_num_batched_tokens"] = max(
        int(policy.max_num_batched_tokens), int(threshold)
    )
    return Policy.from_dict(data)


def _forced_high_conc_policies(
    baseline: Policy, threshold: int
) -> List[Tuple[Policy, str]]:
    """确定性的高并发候选池（供 build 补足 min_count）。"""
    seqs = _ceil_choice(SEQ_COUNTS, threshold)
    batches = [b for b in BATCH_TOKENS if b >= seqs]
    batch_hi = max(batches) if batches else max(BATCH_TOKENS)
    batch_lo = min(max(seqs, 8192), batch_hi)
    base = baseline.to_dict()

    def make(**overrides: Any) -> Policy:
        data = dict(base)
        data.update(overrides)
        return Policy.from_dict(data)

    raw = [
        (
            make(
                max_num_seqs=seqs,
                max_num_batched_tokens=batch_lo,
                gpu_memory_utilization=max(baseline.gpu_memory_utilization, 0.88),
                enable_prefix_caching=True,
                kv_offloading_size_gib=0.0,
            ),
            f"forced high_conc: seqs={seqs}, batch={batch_lo}（lesson 低吞吐族）",
        ),
        (
            make(
                block_size=16,
                max_num_seqs=seqs,
                max_num_batched_tokens=batch_hi,
                gpu_memory_utilization=max(baseline.gpu_memory_utilization, 0.90),
                enable_prefix_caching=True,
                kv_offloading_size_gib=0.0,
            ),
            f"forced high_conc: seqs={seqs}, batch={batch_hi}（吞吐端）",
        ),
        (
            make(
                max_num_seqs=seqs,
                max_num_batched_tokens=batch_lo,
                gpu_memory_utilization=max(baseline.gpu_memory_utilization, 0.85),
            ),
            f"forced high_conc: seqs={seqs}, 保持 baseline 其它字段",
        ),
        (
            make(
                block_size=32,
                max_num_seqs=seqs,
                max_num_batched_tokens=batch_hi,
                gpu_memory_utilization=max(baseline.gpu_memory_utilization, 0.88),
            ),
            f"forced high_conc: seqs={seqs}, block=32",
        ),
    ]
    return raw


def _resolve_build_args(
    proposer: Any, args: Sequence[Any], kwargs: Dict[str, Any]
) -> Tuple[int, int, List[Any], Any, Any]:
    """兼容两种调用：

    - 旧式：``build(n=24, seed=42)`` / ``build(24, 42)``
    - 契约式：``build(space, memory, lessons, n, seed)`` 或全关键字
    """
    extra = dict(kwargs)
    n = extra.pop("n", DEFAULT_N)
    seed = extra.pop("seed", 42)
    lessons = extra.pop("lessons", None)
    space = extra.pop("space", None)
    memory = extra.pop("memory", None)
    if extra:
        raise TypeError(f"build() 收到未知参数: {sorted(extra)}")

    ints: List[int] = []
    for value in args:
        if value is None:
            continue
        if isinstance(value, bool):
            raise TypeError("build() 位置参数不能是 bool")
        if isinstance(value, int):
            ints.append(value)
            continue
        if isinstance(value, (list, tuple)):
            lessons = list(value)
            continue
        if callable(getattr(value, "query", None)):
            memory = value
            continue
        if callable(getattr(value, "anchors", None)) or isinstance(
            getattr(value, "fields", None), dict
        ):
            space = value
            continue
        if hasattr(value, "kind") and hasattr(value, "lesson_id"):
            lessons = list(lessons or []) + [value]
            continue
        raise TypeError(f"build() 无法识别的位置参数: {type(value).__name__}")

    if len(ints) > 2:
        raise TypeError("build() 最多接受 n / seed 两个整数位置参数")
    if ints:
        n = ints[0]
    if len(ints) > 1:
        seed = ints[1]
    if lessons is None:
        lessons = []
    elif not isinstance(lessons, (list, tuple)):
        lessons = [lessons]
    return int(n), int(seed), list(lessons), space, memory


# ---------------------------------------------------------------------------
# Proposer
# ---------------------------------------------------------------------------
class Proposer:
    """候选生成器：anchor + mutation + diverse，外加 kNN / 启发式排序。"""

    def __init__(self, space: Any, memory: Any, workload: str = "short_chat") -> None:
        self.space = space
        self.memory = memory
        self.workload = workload or "short_chat"
        self._history_cache: Optional[List[RunRecord]] = None

    # -- 历史 ---------------------------------------------------------------
    def _history(self, k: int = 64, refresh: bool = False) -> List[RunRecord]:
        if self._history_cache is not None and not refresh:
            return list(self._history_cache)
        rows: List[RunRecord] = []
        if self.memory is not None:
            try:
                rows = list(self.memory.query(self.workload, k=k))
            except Exception:  # noqa: BLE001 - 无 DB / schema 未就绪时按空历史处理
                rows = []
        self._history_cache = rows
        return list(rows)

    def _mutation_bases(self, limit: int = 6) -> List[Policy]:
        rows = self._history()
        usable: List[Tuple[float, Policy]] = []
        for record in rows:
            policy = _policy_from_record(record)
            if policy is None:
                continue
            ok, _ = _validate(self.space, policy)
            if not ok:
                continue
            metrics = _record_metrics(record)
            e2e = metrics.get("e2e_p99")
            if record.verdict == VERDICT_OK and e2e is not None and e2e > 0:
                usable.append((float(e2e), policy))
        usable.sort(key=lambda item: item[0])
        if usable:
            return [policy for _, policy in usable[:limit]]
        return [policy for _, policy in usable[:limit]] or self._anchors()

    def _anchors(self) -> List[Policy]:
        policies: List[Policy] = []
        if self.space is not None:
            try:
                policies = [p for p in self.space.anchors() if isinstance(p, Policy)]
            except Exception:  # noqa: BLE001
                policies = []
        return policies or [Policy()]

    def _baseline_policy(self) -> Policy:
        # 契约里 anchors()[0] 固定是 baseline
        return self._anchors()[0]

    # -- build --------------------------------------------------------------
    def build(self, *args: Any, **kwargs: Any) -> List[Candidate]:
        """生成候选；支持旧式 ``build(n, seed)`` 与契约式
        ``build(space, memory, lessons, n, seed)``。

        - baseline 永远在列表里（source=anchor，排第一）；
        - lessons 的 ``low_throughput_family`` / ``space.forced`` 会强制
          至少 ``min_count`` 个 ``max_num_seqs >= min_max_num_seqs`` 的候选；
        - 冻结维度（no_effect_dimension / enabled=false）不参与变异；
        - 同 ``(n, seed)``（同一 space/memory/lessons）逐字段可复现。
        """
        n, seed, lessons, space, memory = _resolve_build_args(self, args, kwargs)
        if space is not None and space is not self.space:
            self.space = space
            self._history_cache = None
        if memory is not None and memory is not self.memory:
            self.memory = memory
            self._history_cache = None

        target = max(1, int(n))
        rng = random.Random(int(seed))
        force = _force_requirements(self.space, lessons)
        frozen = _frozen_fields(self.space, lessons)
        if force["active"]:
            # 显式强制优先于推断出的冻结（否则无法满足“至少 2 个高并发候选”）
            frozen.discard("max_num_seqs")

        anchors = self._anchors()
        baseline = anchors[0]
        seq_values: Optional[List[int]] = None
        if self.space is not None:
            try:
                seq_values = list(self.space.field_spec("max_num_seqs")["values"])
            except Exception:  # noqa: BLE001 - 旧 Space 无 field_spec
                seq_values = None

        frozen_fields = tuple(sorted(frozen))

        def place(policy: Policy) -> Policy:
            """统一施加冻结 + 强制高并发（anchors 不走这条路径）。"""
            policy = _apply_frozen(policy, baseline, frozen_fields)
            if force["active"]:
                policy = _raise_concurrency(policy, int(force["min_max_num_seqs"]))
            return policy

        n_anchor = min(N_ANCHOR, len(anchors), target)

        built: List[Candidate] = []
        seen: Dict[str, int] = {}

        def push(policy: Policy, source: str, reason: str) -> bool:
            key = _canonical(self.space, policy)
            if key in seen:
                return False
            ok, why = _validate(self.space, policy)
            if not ok:
                return False
            seen[key] = len(built)
            built.append(
                Candidate(
                    id="",
                    policy=policy,
                    source=source,
                    reason=reason or why,
                    valid=True,
                )
            )
            return True

        # 1) anchors：baseline 永远排第一，保证 top_k 能锁定它
        for index in range(n_anchor):
            policy = anchors[index]
            label = "baseline" if index == 0 else f"anchor#{index}"
            push(policy, SOURCE_ANCHOR, f"{label}: {_policy_label(policy)}")

        # 2) 强制高并发族：lesson 驱动的低吞吐族 → 至少 min_count 个高并发候选
        if force["active"] and len(built) < target:
            have = sum(
                1
                for candidate in built
                if int(candidate.policy.max_num_seqs) >= int(force["min_max_num_seqs"])
            )
            need = max(0, int(force["min_count"]) - have)
            for policy, reason in _forced_high_conc_policies(
                baseline, int(force["min_max_num_seqs"])
            ):
                if need <= 0 or len(built) >= target:
                    break
                policy = place(policy)
                if push(policy, SOURCE_DIVERSE, reason):
                    need -= 1

        remaining = max(0, target - len(built))
        n_diverse = min(N_DIVERSE, remaining)
        n_mutation = max(0, remaining - n_diverse)

        # 3) mutation：从历史 top-6 出发，没有历史时从 anchors 出发
        bases = self._mutation_bases(limit=6) if n_mutation else []
        if not bases:
            bases = anchors
        created = 0
        attempts = 0
        while created < n_mutation and attempts < n_mutation * 8:
            base = bases[attempts % len(bases)]
            attempts += 1
            try:
                policy = self.space.mutate(base, rng) if self.space is not None else _random_policy(rng, baseline.max_model_len, seq_values=seq_values)
            except Exception:  # noqa: BLE001 - Space 实现异常时退回随机采样
                policy = _random_policy(rng, baseline.max_model_len, seq_values=seq_values)
            if not isinstance(policy, Policy):
                continue
            policy = place(policy)
            if push(policy, SOURCE_MUTATION, f"mutate from {_policy_label(base)}"):
                created += 1

        # 4) diverse：保证 block_size / seqs / batch / gpu_mem 都覆盖到新值
        for policy, reason in _diverse_policies(baseline)[:n_diverse]:
            policy = place(policy)
            if not push(policy, SOURCE_DIVERSE, reason):
                # 与已有候选撞车时，从 baseline 再变异一次补位
                for _ in range(20):
                    try:
                        fallback = self.space.mutate(baseline, rng) if self.space is not None else _random_policy(rng, baseline.max_model_len, seq_values=seq_values)
                    except Exception:  # noqa: BLE001
                        fallback = _random_policy(rng, baseline.max_model_len, seq_values=seq_values)
                    fallback = place(fallback)
                    if push(fallback, SOURCE_DIVERSE, f"diverse fallback: {_policy_label(fallback)}"):
                        break

        # 5) random 补齐：diverse 撞车 / mutation 重试耗尽时兜底
        attempts = 0
        while len(built) < target and attempts < MAX_FILL_ATTEMPTS:
            attempts += 1
            policy = place(_random_policy(rng, baseline.max_model_len, seq_values=seq_values))
            push(policy, SOURCE_RANDOM, f"random fill: {_policy_label(policy)}")

        # 固定 id：c000..c023（或按实际数量补零）
        width = max(3, len(str(max(1, len(built) - 1))))
        for index, candidate in enumerate(built):
            candidate.id = f"c{index:0{width}d}"
        return built

    # -- rank ---------------------------------------------------------------
    def rank(
        self,
        candidates: List[Candidate],
        surrogate: Any = None,
        top_k: int = 5,
    ) -> List[Candidate]:
        """排序；``surrogate`` 只需有 ``predict(candidates) -> list[dict]``。

        兼容旧式 ``rank(candidates, top_k=5)`` / ``rank(candidates, 5)``。
        surrogate 不可用或抛异常时自动回退到现有 kNN / 启发式。
        """
        if isinstance(surrogate, int) and not isinstance(surrogate, bool):
            if int(top_k) == 5:  # 旧式 rank(candidates, top_k)
                top_k = surrogate
            surrogate = None
        if surrogate is not None and not callable(getattr(surrogate, "predict", None)):
            surrogate = None
        # 每次排序都重新读历史，避免同进程内新写入的 run 被缓存掩盖
        rows = self._history(refresh=True)
        return _rank_impl(
            candidates,
            rows,
            workload=self.workload,
            top_k=top_k,
            space=self.space,
            surrogate=surrogate,
        )


# ---------------------------------------------------------------------------
# 多样性 / 随机采样
# ---------------------------------------------------------------------------
def _diverse_policies(baseline: Policy) -> List[Tuple[Policy, str]]:
    """三条互相正交的 diverse 候选（覆盖 4 个核心维度）。"""
    block_candidates = [value for value in (128, 64, 32) if value != baseline.block_size]
    block_high = block_candidates[0] if block_candidates else baseline.block_size
    if baseline.max_num_seqs <= 24:
        # agent_tool / 32K 上下文：高并发端是 24–32，不是 128。
        seq_high = 32
        seq_low = 8
    else:
        seq_high = 128 if baseline.max_num_seqs != 128 else 96
        seq_low = 48 if baseline.max_num_seqs != 48 else 32

    raw: List[Tuple[Policy, str]] = [
        (
            Policy(
                block_size=block_high,
                max_num_seqs=baseline.max_num_seqs,
                max_num_batched_tokens=max(baseline.max_num_batched_tokens, 8192),
                gpu_memory_utilization=baseline.gpu_memory_utilization,
                enable_prefix_caching=True,
                kv_offloading_size_gib=0.0,
                max_model_len=baseline.max_model_len,
                scheduling_policy=baseline.scheduling_policy,
                kv_cache_dtype=baseline.kv_cache_dtype,
            ),
            f"diverse: block_size={block_high}（大块降低元数据开销）",
        ),
        (
            Policy(
                block_size=baseline.block_size,
                max_num_seqs=seq_high,
                max_num_batched_tokens=16384,
                gpu_memory_utilization=0.88,
                enable_prefix_caching=True,
                kv_offloading_size_gib=0.0,
                max_model_len=baseline.max_model_len,
                scheduling_policy=baseline.scheduling_policy,
                kv_cache_dtype=baseline.kv_cache_dtype,
            ),
            f"diverse: max_num_seqs={seq_high}, batch=16384（高并发端）",
        ),
        (
            Policy(
                block_size=max(baseline.block_size, 32),
                max_num_seqs=seq_low,
                max_num_batched_tokens=4096,
                gpu_memory_utilization=0.78,
                enable_prefix_caching=False,
                kv_offloading_size_gib=8.0,
                max_model_len=baseline.max_model_len,
                scheduling_policy=baseline.scheduling_policy,
                kv_cache_dtype=baseline.kv_cache_dtype,
            ),
            "diverse: 低显存 + offload + 小 batch（内存侧边界）",
        ),
    ]
    return raw


def _random_policy(rng: random.Random, max_model_len: int = 8192,
                   seq_values: Optional[Sequence[int]] = None) -> Policy:
    block = rng.choice(BLOCK_SIZES)
    seqs = rng.choice(list(seq_values) if seq_values else SEQ_COUNTS)
    batch = max(rng.choice(BATCH_TOKENS), seqs)
    return Policy(
        block_size=block,
        max_num_seqs=seqs,
        max_num_batched_tokens=batch,
        gpu_memory_utilization=rng.choice(GPU_MEMS),
        enable_prefix_caching=rng.choice([True, False]),
        kv_offloading_size_gib=rng.choice(OFFLOADS),
        max_model_len=int(max_model_len),
    )


# ---------------------------------------------------------------------------
# 排序实现（模块函数与 Proposer 共用）
# ---------------------------------------------------------------------------
def _is_baseline(candidate: Candidate, baseline: Policy) -> bool:
    if candidate.source in (SOURCE_BASELINE, "baseline"):
        return True
    try:
        return candidate.policy.canonical() == baseline.canonical()
    except Exception:  # noqa: BLE001
        return False


def _rank_impl(
    candidates: List[Candidate],
    rows: Sequence[RunRecord],
    workload: str,
    top_k: int,
    space: Any,
    surrogate: Any = None,
) -> List[Candidate]:
    if not candidates or int(top_k) <= 0:
        return []

    baseline = Policy()
    if space is not None:
        try:
            anchors = [p for p in space.anchors() if isinstance(p, Policy)]
            if anchors:
                baseline = anchors[0]
        except Exception:  # noqa: BLE001
            baseline = Policy()

    baseline_feat = _features(baseline)
    copies: List[Candidate] = []
    predicted: List[Dict[str, Any]] = []
    surrogate_preds: Optional[List[Optional[Dict[str, Any]]]] = None

    for candidate in candidates:
        copy = _copy_candidate(candidate)
        feat = _features(copy.policy)
        dist = _distance(feat, baseline_feat)
        heuristic = _heuristic_predict(space, copy.policy, dist)

        knn_values, knn_uncertainty, neighbors = _knn_predict(feat, rows, workload)
        if knn_values:
            merged: Dict[str, Any] = dict(heuristic)
            merged.update({key: round(value, 4) for key, value in knn_values.items()})
            merged["uncertainty"] = round(knn_uncertainty, 4)
            merged["method"] = f"knn:{neighbors}"
        else:
            merged = dict(heuristic)
            merged["method"] = "heuristic"
        merged["distance_to_baseline"] = round(dist, 4)
        copies.append(copy)
        predicted.append(merged)

    # surrogate.predict 一次性批量调用；不可用/异常/形状不符则整体回退
    surrogate_preds = _call_surrogate(surrogate, copies)
    if surrogate_preds is not None:
        for pred, raw in zip(predicted, surrogate_preds):
            if not isinstance(raw, dict):
                continue
            for key in METRIC_KEYS:
                value = _num(raw.get(key))
                if value is not None:
                    pred[key] = round(value, 4)
            uncertainty = _num(raw.get("uncertainty"))
            if uncertainty is not None:
                pred["uncertainty"] = round(_clamp(uncertainty, 0.01, 1.0), 4)
            method = raw.get("method")
            pred["method"] = (
                f"surrogate:{method}" if method else "surrogate"
            )
            pred["_surrogate_score"] = _num(raw.get("score"))

    ref = _reference(predicted)
    for copy, pred in zip(copies, predicted):
        surrogate_score = pred.pop("_surrogate_score", None)
        if surrogate_preds is not None and surrogate_score is not None:
            pred["score"] = round(float(surrogate_score), 6)
            pred["score_source"] = "surrogate"
        else:
            pred["score"] = round(_score(pred, ref), 6)
            pred["score_source"] = "heuristic"
        if not copy.valid:
            pred["score"] = round(float(pred["score"]) - 10.0, 6)
        copy.predicted = pred

    ordered = sorted(
        copies,
        key=lambda item: (-float(item.predicted.get("score", -1e9)), item.id, item.policy.canonical()),
    )

    k = min(max(1, int(top_k)), len(ordered))
    selected = list(ordered[:k])

    # 至少 1 个 baseline
    baseline_candidates = [c for c in ordered if _is_baseline(c, baseline)]
    if not baseline_candidates and ordered:
        # 没有严格 baseline 时取离 baseline 最近的 anchor，再不行取最近候选
        anchor_only = [c for c in ordered if c.source == SOURCE_ANCHOR]
        pool = anchor_only or ordered
        baseline_candidates = [
            min(pool, key=lambda c: float(c.predicted.get("distance_to_baseline", 9e9)))
        ]
    if baseline_candidates and not any(_is_baseline(c, baseline) for c in selected):
        selected = _replace(selected, baseline_candidates[0], protect=None)

    # 至少 1 个 diverse（top_k=1 时不可能同时满足，优先保 baseline）
    diverse_candidates = [c for c in ordered if c.source == SOURCE_DIVERSE]
    if (
        diverse_candidates
        and not any(c.source == SOURCE_DIVERSE for c in selected)
        and not (len(selected) == 1 and _is_baseline(selected[0], baseline))
    ):
        keep = None
        if len(selected) >= 2:
            keep = next((c for c in selected if _is_baseline(c, baseline)), None)
        selected = _replace(selected, diverse_candidates[0], protect=keep)

    selected.sort(
        key=lambda item: (-float(item.predicted.get("score", -1e9)), item.id)
    )
    return selected


def _call_surrogate(
    surrogate: Any, candidates: Sequence[Candidate]
) -> Optional[List[Optional[Dict[str, Any]]]]:
    """调用 surrogate.predict；返回与 candidates 等长的预测列表或 None。"""
    if surrogate is None or not candidates:
        return None
    predict = getattr(surrogate, "predict", None)
    if not callable(predict):
        return None
    try:
        raw = predict(list(candidates))
    except Exception:  # noqa: BLE001 - surrogate 崩了必须回退
        return None

    if isinstance(raw, dict):
        if not any(isinstance(value, dict) for value in raw.values()):
            return None
        out = [raw.get(candidate.id) for candidate in candidates]
        if all(item is None for item in out):
            return None
        return out
    if hasattr(raw, "tolist") and not isinstance(raw, (str, bytes)):
        try:
            raw = raw.tolist()
        except Exception:  # noqa: BLE001
            return None
    if isinstance(raw, (list, tuple)):
        items = list(raw)
        if len(items) != len(candidates):
            return None
        if not all(isinstance(item, dict) for item in items):
            return None
        return items
    return None


def _replace(
    selected: List[Candidate], candidate: Candidate, protect: Optional[Candidate]
) -> List[Candidate]:
    """用 candidate 替换掉分数最低的槽位；protect 指定的候选不动。"""
    if any(c.id == candidate.id and c.policy.canonical() == candidate.policy.canonical() for c in selected):
        return selected
    out = list(selected)
    victims = [
        c
        for c in out
        if not (protect is not None and c.id == protect.id and c.policy.canonical() == protect.policy.canonical())
    ]
    if not victims:
        return out
    victim = victims[-1]
    for index, item in enumerate(out):
        if item is victim:
            out[index] = candidate
            break
    return out


# ---------------------------------------------------------------------------
# 模块级 API
# ---------------------------------------------------------------------------
def build_candidates(
    db_path: Any,
    workload: str = "short_chat",
    n: int = DEFAULT_N,
    seed: int = 42,
) -> List[Candidate]:
    """从 DB（可空）读取历史并生成候选。Space/Memory 延迟导入，避免循环依赖。"""
    from autotune.memory import Memory
    from autotune.space import Space

    memory = Memory(db_path)
    proposer = Proposer(Space(workload), memory, workload)
    return proposer.build(n=n, seed=seed)


def rank_candidates(
    candidates: List[Candidate],
    memory_rows: List[RunRecord],
    top_k: int = 5,
    surrogate: Any = None,
) -> List[Candidate]:
    """无 Space 依赖的排序入口（CLI 用）；surrogate 可选。"""
    return _rank_impl(
        candidates,
        list(memory_rows or []),
        workload=getattr(config, "DEFAULT_WORKLOAD", "short_chat"),
        top_k=top_k,
        space=None,
        surrogate=surrogate,
    )


def save_candidates(candidates: List[Candidate], path: Any) -> None:
    path = Path(path)
    if path.parent and str(path.parent) not in ("", "."):
        path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "count": len(candidates),
        "candidates": [candidate.to_dict() for candidate in candidates],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_candidates(path: Any) -> List[Candidate]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = raw.get("candidates") or []
    elif isinstance(raw, list):
        items = raw
    else:
        items = []
    out: List[Candidate] = []
    for item in items:
        if isinstance(item, dict):
            out.append(Candidate.from_dict(item))
    return out
