"""MVP 搜索空间：约束、锚点、KV 显存账与变异。

本模块只做纯计算，不读 GPU、不联网、不碰磁盘。所有坐标以
`autotune.contracts.Policy` 为准；6 个搜索字段：

    block_size / max_num_seqs / max_num_batched_tokens /
    gpu_memory_utilization / enable_prefix_caching / kv_offloading_size_gib

固定字段 `max_model_len=8192`（short_chat）、`scheduling_policy=fcfs`、
`kv_cache_dtype=auto` 不由搜索器改动。
"""
from __future__ import annotations

import copy
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from autotune.contracts import Policy, SpaceSnapshot

# ---------------------------------------------------------------------------
# 搜索空间常量（与 autotune/config.py 的 SEARCH_SPACE 保持一致）
# ---------------------------------------------------------------------------
BLOCK_SIZES: Tuple[int, ...] = (16, 32, 64, 128)
MAX_NUM_SEQS: Tuple[int, ...] = (8, 16, 24, 32, 48, 64, 96, 128)
# 32K 上下文下，agent_tool 的高并发是 32（不是 128）。
AGENT_TOOL_SEQS: Tuple[int, ...] = (8, 16, 24, 32)
MAX_NUM_BATCHED_TOKENS: Tuple[int, ...] = (4096, 8192, 16384)
GPU_MEMORY_UTILIZATION_CHOICES: Tuple[float, ...] = (0.78, 0.80, 0.82, 0.85, 0.88, 0.90)
KV_OFFLOADING_SIZE_GIB: Tuple[float, ...] = (0.0, 8.0, 16.0)

GPU_MEMORY_UTILIZATION_MIN = 0.75
GPU_MEMORY_UTILIZATION_MAX = 0.92

# Qwen3-8B：36 层，8 个 KV head，head_dim=128，bf16（2 字节），K+V 两份。
KV_BYTES_PER_TOKEN = 2 * 36 * 8 * 128 * 2  # 147456 == 144 KiB
DEFAULT_VRAM_GB = 80.0
DEFAULT_WEIGHTS_GIB = 16.4  # 权重 + 激活/计算图经验值
DEFAULT_HEADROOM_GIB = 3.0

SHORT_CHAT_MAX_MODEL_LEN = 8192

# 可搜索字段名（顺序固定，便于随机抽样可复现）。
MUTABLE_FIELDS: Tuple[str, ...] = (
    "block_size",
    "max_num_seqs",
    "max_num_batched_tokens",
    "gpu_memory_utilization",
    "enable_prefix_caching",
    "kv_offloading_size_gib",
)

_FIELD_CHOICES: Dict[str, Tuple[Any, ...]] = {
    "block_size": BLOCK_SIZES,
    "max_num_seqs": MAX_NUM_SEQS,
    "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
    "gpu_memory_utilization": GPU_MEMORY_UTILIZATION_CHOICES,
    "enable_prefix_caching": (True, False),
    "kv_offloading_size_gib": KV_OFFLOADING_SIZE_GIB,
}

MAX_MUTATE_ATTEMPTS = 20

# ---------------------------------------------------------------------------
# v0.5 自迭代：权重 / 开关 / 版本
# ---------------------------------------------------------------------------
FIELD_ORDER: Tuple[str, ...] = MUTABLE_FIELDS

DEFAULT_FIELD_VALUES: Dict[str, Tuple[Any, ...]] = {
    "block_size": BLOCK_SIZES,
    "max_num_seqs": MAX_NUM_SEQS,
    "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
    "gpu_memory_utilization": GPU_MEMORY_UTILIZATION_CHOICES,
    "enable_prefix_caching": (True, False),
    "kv_offloading_size_gib": KV_OFFLOADING_SIZE_GIB,
}

DEFAULT_VERSION = "ss-0000"
HIGH_CONC_MIN_SEQS = 96
MIN_HIGH_CONC_CANDIDATES = 2
MAX_VALUE_WEIGHT = 5.0
WINNER_BOOST = 2.0
LOW_FAMILY_BOOST = 1.5

# family 关键词 → 搜索字段（顺序敏感：先匹配更具体的名字）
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
_VERSION_RE = re.compile(r"^(?P<prefix>.*?)(?P<num>\d+)$")



# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------
def _is_int(value: Any) -> bool:
    """严格判断 int（排除 bool，因为 bool 是 int 的子类）。"""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    """判断 int/float（排除 bool）。"""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _expected_max_model_len(workload: str) -> Optional[int]:
    """short_chat 固定 8192；其它负载返回 None 表示只要求正数。"""
    if workload == "short_chat":
        return SHORT_CHAT_MAX_MODEL_LEN
    return None


def _workload_max_model_len(workload: str) -> int:
    """从 workload profile 取 max_model_len（agent_tool=32768）。"""
    if workload == "short_chat":
        return SHORT_CHAT_MAX_MODEL_LEN
    try:
        from autotune.workloads import load_workload

        return int(load_workload(workload).max_model_len)
    except Exception:  # noqa: BLE001 - 未注册负载回退 8K
        return SHORT_CHAT_MAX_MODEL_LEN


def _validate_with_workload(policy: Policy, workload: str) -> Tuple[bool, str]:
    """按给定 workload 校验策略；返回 (ok, reason)，绝不抛异常。"""
    if not isinstance(policy, Policy):
        return False, f"policy 类型非法: {type(policy).__name__}"

    if not _is_int(policy.block_size) or policy.block_size not in BLOCK_SIZES:
        return False, f"block_size 非法: {policy.block_size!r}，可选 {list(BLOCK_SIZES)}"

    allowed_seqs = AGENT_TOOL_SEQS if workload == "agent_tool" else MAX_NUM_SEQS
    if not _is_int(policy.max_num_seqs) or policy.max_num_seqs not in allowed_seqs:
        return False, f"max_num_seqs 非法: {policy.max_num_seqs!r}，可选 {list(allowed_seqs)}"

    if (
        not _is_int(policy.max_num_batched_tokens)
        or policy.max_num_batched_tokens not in MAX_NUM_BATCHED_TOKENS
    ):
        return False, (
            "max_num_batched_tokens 非法: "
            f"{policy.max_num_batched_tokens!r}，可选 {list(MAX_NUM_BATCHED_TOKENS)}"
        )

    if policy.max_num_batched_tokens < policy.max_num_seqs:
        return False, (
            "max_num_batched_tokens 必须 ≥ max_num_seqs: "
            f"{policy.max_num_batched_tokens} < {policy.max_num_seqs}"
        )

    if not _is_number(policy.gpu_memory_utilization):
        return False, f"gpu_memory_utilization 非法: {policy.gpu_memory_utilization!r}"
    gmu = float(policy.gpu_memory_utilization)
    if not (GPU_MEMORY_UTILIZATION_MIN - 1e-9 <= gmu <= GPU_MEMORY_UTILIZATION_MAX + 1e-9):
        return False, (
            "gpu_memory_utilization 超出范围 "
            f"[{GPU_MEMORY_UTILIZATION_MIN}, {GPU_MEMORY_UTILIZATION_MAX}]: {gmu}"
        )

    if not isinstance(policy.enable_prefix_caching, bool):
        return False, f"enable_prefix_caching 必须是 bool: {policy.enable_prefix_caching!r}"

    if not _is_number(policy.kv_offloading_size_gib):
        return False, f"kv_offloading_size_gib 非法: {policy.kv_offloading_size_gib!r}"
    if not any(abs(float(policy.kv_offloading_size_gib) - v) < 1e-9 for v in KV_OFFLOADING_SIZE_GIB):
        return False, (
            "kv_offloading_size_gib 非法: "
            f"{policy.kv_offloading_size_gib!r}，可选 {list(KV_OFFLOADING_SIZE_GIB)}"
        )

    expected_mml = _expected_max_model_len(workload)
    if expected_mml is not None:
        if not _is_int(policy.max_model_len) or policy.max_model_len != expected_mml:
            return False, (
                f"max_model_len 必须固定为 {expected_mml}（workload={workload}）: "
                f"{policy.max_model_len!r}"
            )
    elif not _is_int(policy.max_model_len) or policy.max_model_len <= 0:
        return False, f"max_model_len 必须为正整数: {policy.max_model_len!r}"

    if policy.scheduling_policy != "fcfs":
        return False, f"scheduling_policy 必须为 fcfs: {policy.scheduling_policy!r}"

    if policy.kv_cache_dtype != "auto":
        return False, f"kv_cache_dtype 必须为 auto: {policy.kv_cache_dtype!r}"

    return True, ""


def _profile_value(profile: Optional[Dict[str, Any]], key: str, default: float) -> float:
    """从 profile 覆盖默认值；非法值回退默认值，避免账目崩掉。"""
    if not profile:
        return default
    value = profile.get(key, default)
    if not _is_number(value) or float(value) <= 0:
        return default
    return float(value)


def _repair(policy: Policy) -> Tuple[Policy, bool]:
    """修复相互依赖的约束（batched_tokens ≥ max_num_seqs）。

    返回 (修复后的 policy, 是否仍有无法修复的冲突)。
    """
    if policy.max_num_batched_tokens >= policy.max_num_seqs:
        return policy, False
    feasible = [v for v in MAX_NUM_BATCHED_TOKENS if v >= policy.max_num_seqs]
    if not feasible:
        return policy, True
    from dataclasses import replace

    return replace(policy, max_num_batched_tokens=min(feasible)), False


# ---------------------------------------------------------------------------
# 空间字段 / 约束 / 版本 工具
# ---------------------------------------------------------------------------
def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _value_key(value: Any) -> Tuple[str, Any]:
    """权重比较用的稳定键（bool 与 int 区分，浮点留 6 位）。"""
    if isinstance(value, bool):
        return ("bool", bool(value))
    if _is_number(value):
        return ("num", round(float(value), 6))
    return ("str", str(value))


def _default_fields() -> Dict[str, Dict[str, Any]]:
    return {
        name: {
            "enabled": True,
            "weight": 1.0,
            "values": list(DEFAULT_FIELD_VALUES[name]),
            "weights": [1.0] * len(DEFAULT_FIELD_VALUES[name]),
            "freeze_reason": "",
        }
        for name in FIELD_ORDER
    }


def _default_constraints(workload: str) -> Dict[str, Any]:
    return {
        "gpu_memory_utilization": {
            "min": GPU_MEMORY_UTILIZATION_MIN,
            "max": GPU_MEMORY_UTILIZATION_MAX,
        },
        "max_num_batched_tokens_ge_max_num_seqs": True,
        "fixed": {
            "max_model_len": _expected_max_model_len(workload) or SHORT_CHAT_MAX_MODEL_LEN,
            "scheduling_policy": "fcfs",
            "kv_cache_dtype": "auto",
        },
    }


def _normalize_weight(value: Any) -> float:
    if not _is_number(value):
        return 1.0
    return max(0.0, min(MAX_VALUE_WEIGHT, float(value)))


def _normalize_fields(fields: Any) -> Dict[str, Dict[str, Any]]:
    """只保留契约允许的字段与取值；非法输入回退默认，绝不新增取值。"""
    out = _default_fields()
    if not isinstance(fields, dict):
        return out
    for name in FIELD_ORDER:
        spec = fields.get(name)
        if not isinstance(spec, dict):
            continue
        allowed = list(DEFAULT_FIELD_VALUES[name])
        raw_values = spec.get("values")
        raw_weights = spec.get("weights")
        values: List[Any] = []
        if isinstance(raw_values, (list, tuple)):
            for value in raw_values:
                if any(_value_key(value) == _value_key(a) for a in allowed) and not any(
                    _value_key(value) == _value_key(v) for v in values
                ):
                    values.append(value)
        if not values:
            values = allowed

        weights: Optional[List[float]] = None
        if isinstance(raw_weights, (list, tuple)):
            if isinstance(raw_values, (list, tuple)) and raw_values:
                by_key = {_value_key(v): w for v, w in zip(raw_values, raw_weights)}
                weights = [_normalize_weight(by_key.get(_value_key(v), 1.0)) for v in values]
            elif len(raw_weights) == len(values):
                weights = [_normalize_weight(w) for w in raw_weights]
        if weights is None:
            # 兼容只写字段级 weight 的旧格式 / 手改 yaml
            field_weight = spec.get("weight")
            if _is_number(field_weight):
                weights = [_normalize_weight(field_weight)] * len(values)
            else:
                weights = [1.0] * len(values)
        out[name] = {
            "enabled": bool(spec.get("enabled", True)),
            "weight": max(weights) if weights else 0.0,
            "values": values,
            "weights": weights,
            "freeze_reason": str(spec.get("freeze_reason") or ""),
        }
    return out


def _normalize_forced(forced: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "high_concurrency": False,
        "min_high_conc_candidates": 0,
        "min_max_num_seqs": 0,
    }
    if isinstance(forced, dict):
        out["high_concurrency"] = bool(forced.get("high_concurrency", False))
        for key in ("min_high_conc_candidates", "min_max_num_seqs"):
            value = forced.get(key)
            if _is_number(value) and int(value) >= 0:
                out[key] = int(value)
        for key, value in forced.items():
            if key not in out:
                out[key] = value
    return out


def _next_version(version: str) -> str:
    """'ss-0000' → 'ss-0001'；保留前缀与位数，异常输入退回默认版本。"""
    text = str(version or "").strip()
    if not text:
        return DEFAULT_VERSION
    match = _VERSION_RE.match(text)
    if not match:
        return DEFAULT_VERSION
    prefix, num = match.group("prefix"), match.group("num")
    return f"{prefix}{int(num) + 1:0{len(num)}d}"


def detect_field(text: str) -> Optional[str]:
    """从 lesson 文本里推断被讨论的搜索字段；无法判断返回 None。"""
    low = str(text or "").lower()
    if not low.strip():
        return None
    for name, keywords in _FIELD_KEYWORDS:
        if any(keyword in low for keyword in keywords):
            return name
    return None


def _extract_numbers(text: str) -> List[float]:
    out: List[float] = []
    for match in _NUM_RE.finditer(str(text or "").replace(",", "")):
        try:
            value = float(match.group(0))
        except ValueError:
            continue
        if value == value and value not in out:  # 去重且排除 NaN
            out.append(value)
    return out


def _values_mentioned(values: Sequence[Any], text: str) -> List[Any]:
    """文本里被显式提到的取值（数字 / bool 关键字）。"""
    numbers = _extract_numbers(text)
    low = str(text or "").lower()
    out: List[Any] = []
    for value in values:
        if isinstance(value, bool):
            if value and re.search(r"(?:=|:)\s*true|开启|启用|\bon\b", low):
                out.append(value)
            elif not value and re.search(r"(?:=|:)\s*false|关闭|禁用|\boff\b", low):
                out.append(value)
            continue
        if not _is_number(value):
            continue
        for number in numbers:
            if abs(float(value) - float(number)) < 1e-9:
                out.append(value)
                break
    return out


def _cell_choice(values: Sequence[int], target: int) -> int:
    """取 ≥ target 的最小合法取值；全部不足则取最大值。"""
    usable = sorted(int(v) for v in values if int(v) >= int(target))
    return usable[0] if usable else max(int(v) for v in values)


def _set_weight(fields: Dict[str, Dict[str, Any]], name: str, value: Any, weight: float) -> bool:
    spec = fields.get(name)
    if not isinstance(spec, dict):
        return False
    for index, item in enumerate(spec["values"]):
        if _value_key(item) == _value_key(value):
            spec["weights"][index] = max(0.0, min(MAX_VALUE_WEIGHT, float(weight)))
            spec["weight"] = max(spec["weights"]) if spec["weights"] else 0.0
            return True
    return False


def _weight_for(fields: Dict[str, Dict[str, Any]], name: str, value: Any) -> float:
    spec = fields.get(name) or {}
    for item, weight in zip(spec.get("values") or [], spec.get("weights") or []):
        if _value_key(item) == _value_key(value):
            return float(weight)
    return 0.0


def _enabled_names(fields: Dict[str, Dict[str, Any]]) -> List[str]:
    return [
        name
        for name in FIELD_ORDER
        if fields[name].get("enabled", True) and any(w > 0 for w in fields[name]["weights"])
    ]


def _apply_low_throughput(
    fields: Dict[str, Dict[str, Any]],
    forced: Dict[str, Any],
    field: Optional[str],
    text: str,
    baseline: Policy,
) -> str:
    name = field or "max_num_seqs"
    spec = fields[name]
    values = list(spec["values"])
    mentioned = _values_mentioned(values, text)

    if name == "max_num_seqs":
        threshold = _cell_choice(
            values,
            max(int(forced.get("min_max_num_seqs") or 0), HIGH_CONC_MIN_SEQS),
        )
        low = {v for v in mentioned if int(v) < threshold} or {
            v for v in values if int(v) < threshold
        }
        for value in values:
            if value in low:
                _set_weight(fields, name, value, 0.0)
            elif int(value) >= threshold:
                _set_weight(
                    fields,
                    name,
                    value,
                    max(1.0, _weight_for(fields, name, value)) * LOW_FAMILY_BOOST,
                )
        if not any(_weight_for(fields, name, v) > 0 for v in values):
            _set_weight(fields, name, max(values, key=int), 1.0)
        count = max(int(forced.get("min_high_conc_candidates") or 0), MIN_HIGH_CONC_CANDIDATES)
        forced["high_concurrency"] = True
        forced["min_high_conc_candidates"] = count
        forced["min_max_num_seqs"] = max(int(forced.get("min_max_num_seqs") or 0), threshold)
        return (
            f"{name} 低并发族 {sorted(low)} 权重归零，"
            f"强制 max_num_seqs>={threshold} 至少 {count} 个候选"
        )

    if name == "kv_offloading_size_gib":
        low = {v for v in values if float(v) > 0}
    elif name == "enable_prefix_caching":
        low = {False} if ("prefix" in text.lower() or "前缀" in text) else set()
    elif name == "max_num_batched_tokens":
        low = set(mentioned) or ({min(values)} if "batch" in text.lower() else set())
    else:
        low = set(mentioned)

    if not low:
        return f"{name} 未给出明确的低吞吐族，仅记录"
    for value in values:
        if value in low:
            _set_weight(fields, name, value, 0.0)
    if not any(_weight_for(fields, name, v) > 0 for v in values):
        keep = max(values, key=lambda v: (float(v) if _is_number(v) else 0.0))
        _set_weight(fields, name, keep, 1.0)
    return f"{name} 低吞吐族 {sorted(low, key=str)} 权重归零（baseline 不受影响）"


def _apply_no_effect(
    fields: Dict[str, Dict[str, Any]], field: Optional[str]
) -> str:
    if not field:
        return "未识别维度，仅记录"
    spec = fields[field]
    others = [n for n in _enabled_names(fields) if n != field]
    if not others:
        return f"{field} 是最后一个可搜索维度，拒绝冻结"
    if not spec.get("enabled", True):
        return f"{field} 已是冻结状态"
    spec["enabled"] = False
    spec["weights"] = [0.0] * len(spec["weights"])
    spec["weight"] = 0.0
    spec["freeze_reason"] = "no_effect_dimension"
    return f"{field} 冻结（enabled=false, weight=0），该维不再变异"


def _apply_winner(
    fields: Dict[str, Dict[str, Any]],
    field: Optional[str],
    text: str,
    baseline: Policy,
) -> str:
    if not field:
        return "未识别维度，仅记录"
    spec = fields[field]
    if spec.get("freeze_reason") == "no_effect_dimension":
        return f"{field} 已被 no_effect_dimension 冻结，winner_family 不撤销冻结"
    values = list(spec["values"])
    winners = _values_mentioned(values, text)
    if not winners:
        name = field
        if name == "max_num_seqs":
            winners = [max(values, key=int)]
        elif name == "enable_prefix_caching":
            winners = [True]
        elif name == "kv_offloading_size_gib":
            winners = [0.0 if 0.0 in values else min(values, key=float)]
        else:
            base_value = getattr(baseline, name, None)
            winners = [base_value] if base_value is not None else []
    if not winners:
        return f"{field} 没有可识别的 winner，仅记录"
    spec["enabled"] = True
    for value in winners:
        _set_weight(fields, field, value, max(0.5, _weight_for(fields, field, value)) * WINNER_BOOST)
    return f"{field} winner 族 {winners} 权重 ×{WINNER_BOOST:g}"


def _apply_oom(fields: Dict[str, Dict[str, Any]], text: str) -> str:
    name = "gpu_memory_utilization"
    values = list(fields[name]["values"])
    numbers = [v for v in _extract_numbers(text) if 0.5 <= v <= 1.0]
    threshold = max(numbers) if numbers else 0.90
    low = [v for v in values if float(v) >= threshold - 1e-9]
    if not low:
        return f"OOM 阈值 {threshold:g} 未命中任何 gpu_memory_utilization 取值，仅记录"
    for value in low:
        _set_weight(fields, name, value, 0.0)
    if not any(_weight_for(fields, name, v) > 0 for v in values):
        keep = max((v for v in values if float(v) < threshold), key=float)
        _set_weight(fields, name, keep, 1.0)
    return f"OOM 族 gpu_memory_utilization>={threshold:g} 权重归零"


def _mutate_weighted(
    policy: Policy,
    rng: random.Random,
    specs: Dict[str, Tuple[List[Any], List[float]]],
    frozen: Dict[str, Any],
    workload: str = "short_chat",
) -> Policy:
    """按权重采样；frozen 字段保持入参值，修复约束时也不越界。"""
    from dataclasses import replace

    names = [
        name
        for name in FIELD_ORDER
        if name in specs and any(weight > 0 for weight in specs[name][1])
    ]
    if not names:
        return replace(policy)

    for _ in range(MAX_MUTATE_ATTEMPTS):
        n_fields = min(rng.randint(1, 2), len(names))
        chosen = rng.sample(names, n_fields)
        candidate = replace(policy)
        for name in chosen:
            values, weights = specs[name]
            value = _weighted_choice(rng, values, weights)
            if value is None:
                continue
            setattr(candidate, name, value)
        candidate, impossible = _repair(candidate)
        if impossible:
            continue
        if any(getattr(candidate, name, None) != value for name, value in frozen.items()):
            continue
        ok, _reason = _validate_with_workload(candidate, workload)
        if ok:
            return candidate
    return replace(policy)


def _weighted_choice(
    rng: random.Random, values: Sequence[Any], weights: Sequence[float]
) -> Optional[Any]:
    pairs = [(v, float(w)) for v, w in zip(values, weights) if float(w) > 0]
    if not pairs:
        return None
    total = sum(weight for _, weight in pairs)
    pick = rng.random() * total
    upto = 0.0
    for value, weight in pairs:
        upto += weight
        if pick <= upto:
            return value
    return pairs[-1][0]


# ---------------------------------------------------------------------------
# YAML（优先用 PyYAML；没有则用本文件内的小解析器，保证零硬依赖）
# ---------------------------------------------------------------------------
def _yaml_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    text = str(value)
    if re.fullmatch(r"[A-Za-z0-9_.\-]+", text):
        return text
    return json.dumps(text, ensure_ascii=False)


def _yaml_lines(data: Any, indent: int = 0) -> List[str]:
    pad = " " * indent
    lines: List[str] = []
    if isinstance(data, dict):
        for key, value in data.items():
            if isinstance(value, dict):
                lines.append(f"{pad}{key}:")
                lines.extend(_yaml_lines(value, indent + 2))
            elif isinstance(value, (list, tuple)):
                lines.append(f"{pad}{key}: [{', '.join(_yaml_scalar(v) for v in value)}]")
            else:
                lines.append(f"{pad}{key}: {_yaml_scalar(value)}")
    else:
        lines.append(pad + _yaml_scalar(data))
    return lines


def _mini_split_flow(text: str) -> List[str]:
    parts: List[str] = []
    buf = ""
    quote = ""
    for char in text:
        if quote:
            buf += char
            if char == quote:
                quote = ""
            continue
        if char in "\"'":
            quote = char
            buf += char
        elif char == ",":
            parts.append(buf)
            buf = ""
        else:
            buf += char
    if buf.strip():
        parts.append(buf)
    return parts


def _mini_yaml_scalar(text: str) -> Any:
    text = text.strip()
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_mini_yaml_scalar(part) for part in _mini_split_flow(inner)]
    low = text.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if low in ("null", "~", ""):
        return None
    if text.startswith('"') and text.endswith('"') and len(text) >= 2:
        try:
            return json.loads(text)
        except ValueError:
            return text[1:-1]
    if text.startswith("'") and text.endswith("'") and len(text) >= 2:
        return text[1:-1]
    if re.fullmatch(r"[-+]?\d+", text):
        return int(text)
    if re.fullmatch(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", text):
        return float(text)
    return text


def _mini_yaml_load(text: str) -> Dict[str, Any]:
    """只支持本模块 to_yaml 产出的子集：嵌套 mapping + 行内 list。"""
    root: Dict[str, Any] = {}
    stack: List[Tuple[int, Dict[str, Any]]] = [(-1, root)]
    for raw in text.splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        line = raw.strip()
        if line.startswith("- "):
            raise ValueError("mini yaml 不支持块列表，请安装 PyYAML")
        if ":" not in line:
            raise ValueError(f"无法解析的 yaml 行: {raw!r}")
        key, _, rest = line.partition(":")
        key = key.strip().strip("\"'")
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        rest = rest.strip()
        if rest == "":
            child: Dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _mini_yaml_scalar(rest)
    return root


def _yaml_load(text: str) -> Any:
    try:
        import yaml  # type: ignore
    except Exception:  # noqa: BLE001 - 无 PyYAML 时用内置子集解析
        yaml = None
    if yaml is not None:
        try:
            return yaml.safe_load(text)
        except Exception:  # noqa: BLE001
            pass
    return _mini_yaml_load(text)


# ---------------------------------------------------------------------------
# Space
# ---------------------------------------------------------------------------
class Space:
    """一个 workload 的搜索空间对象（约束 / 锚点 / KV 账 / 权重 / 版本）。"""

    def __init__(
        self,
        workload: str = "short_chat",
        fields: Optional[Dict[str, Any]] = None,
        constraints: Optional[Dict[str, Any]] = None,
        forced: Optional[Dict[str, Any]] = None,
        version: Optional[str] = None,
        parent: str = "",
        baseline: Optional[Any] = None,
        change_reason: str = "",
        applied_lessons: Optional[Sequence[str]] = None,
    ) -> None:
        """绑定 workload（决定 max_model_len 的固定值）并可选地从快照还原。"""
        if not isinstance(workload, str) or not workload:
            raise ValueError(f"workload 必须是非空字符串: {workload!r}")
        self.workload = workload
        self.fields = _normalize_fields(fields)
        if workload == "agent_tool" and fields is None:
            # 32K 上下文：限制在 8/16/24/32，避免 64+ 直接压爆 KV 池。
            spec = self.fields["max_num_seqs"]
            spec["values"] = list(AGENT_TOOL_SEQS)
            spec["weights"] = [1.0, 1.0, 1.0, 0.5]
        self.constraints = _merge_constraints(_default_constraints(workload), constraints)
        self.forced = _normalize_forced(forced)
        self.version = str(version or DEFAULT_VERSION)
        self.parent = str(parent or "")
        self.change_reason = str(change_reason or "")
        self.applied_lessons = [str(item) for item in (applied_lessons or [])]
        self.baseline = _coerce_policy(baseline, workload)

    # -- 基础契约 -----------------------------------------------------------
    def anchors(self) -> List[Policy]:
        """返回 3 个手工锚点：baseline / high_conc / mem_saver。"""
        return anchors(self.workload)

    def validate(self, policy: Policy) -> Tuple[bool, str]:
        """校验策略是否落在本 workload 的合法空间内；不抛异常。"""
        return _validate_with_workload(policy, self.workload)

    def kv_budget(self, policy: Policy, profile: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """估算 KV pool 与 8K 上下文下的最大并发（GiB / token 级）。"""
        return kv_budget(policy, profile)

    def mutate(self, policy: Policy, rng: random.Random) -> Policy:
        """随机改 1–2 个字段并修复约束。

        冻结字段永不参与变异；默认空间（全启用、等权重）与旧行为一致。
        """
        specs = self._weighted_specs()
        if specs is None:
            return mutate(policy, rng, self.workload)
        frozen = {name: getattr(policy, name, None) for name in self.frozen_fields()}
        return _mutate_weighted(policy, rng, specs, frozen, self.workload)

    def canonical(self, policy: Policy) -> str:
        """稳定去重字符串（委托 Policy.canonical）。"""
        return canonical(policy)

    # -- v0.5 权重 / 开关 ---------------------------------------------------
    def _weighted_specs(self) -> Optional[Dict[str, Tuple[List[Any], List[float]]]]:
        """返回 name→(values, weights)；全默认时返回 None（走旧 mutate）。"""
        changed = False
        specs: Dict[str, Tuple[List[Any], List[float]]] = {}
        for name in FIELD_ORDER:
            spec = self.fields[name]
            defaults = DEFAULT_FIELD_VALUES[name]
            same_values = len(spec["values"]) == len(defaults) and all(
                _value_key(a) == _value_key(b) for a, b in zip(spec["values"], defaults)
            )
            uniform = all(abs(float(w) - 1.0) <= 1e-9 for w in spec["weights"])
            if not spec.get("enabled", True) or not same_values or not uniform:
                changed = True
            if spec.get("enabled", True) and any(w > 0 for w in spec["weights"]):
                specs[name] = (list(spec["values"]), list(spec["weights"]))
        return specs if changed or len(specs) != len(FIELD_ORDER) else None

    def enabled_fields(self) -> Tuple[str, ...]:
        """当前可变异（enabled 且有正权重）的字段。"""
        return tuple(_enabled_names(self.fields))

    def frozen_fields(self) -> Tuple[str, ...]:
        """冻结字段（enabled=false 或所有取值权重为 0）。"""
        enabled = set(self.enabled_fields())
        return tuple(name for name in FIELD_ORDER if name not in enabled)

    def is_frozen(self, name: str) -> bool:
        return name in self.frozen_fields()

    def field_spec(self, name: str) -> Dict[str, Any]:
        if name not in self.fields:
            raise KeyError(name)
        return copy.deepcopy(self.fields[name])

    def value_weights(self, name: str) -> Dict[Any, float]:
        """取值 → 采样权重（直接给 Proposer/测试看）。"""
        spec = self.fields[name]
        return {value: float(weight) for value, weight in zip(spec["values"], spec["weights"])}

    # -- v0.5 update --------------------------------------------------------
    def update(self, lessons: Sequence[Any]) -> SpaceSnapshot:
        """按 lesson 调整权重/开关，返回新版本快照（就地更新 self）。

        只改 weights / enabled / forced 标记：values 永远来自契约允许集合，
        baseline 与 anchors 只读不动。
        """
        if lessons is None:
            raw_items: Sequence[Any] = []
        elif isinstance(lessons, (list, tuple, set)):
            raw_items = list(lessons)
        else:
            raw_items = [lessons]
        items = [item for item in raw_items if item is not None]
        fields = copy.deepcopy(self.fields)
        forced = dict(self.forced)
        reasons: List[str] = []
        applied: List[str] = []

        for lesson in items:
            kind = _lesson_get(lesson, "kind", "")
            text = _lesson_text(lesson)
            field = detect_field(text)
            note = ""
            if kind == "low_throughput_family":
                note = _apply_low_throughput(fields, forced, field, text, self.baseline)
            elif kind == "no_effect_dimension":
                note = _apply_no_effect(fields, field)
            elif kind == "winner_family":
                note = _apply_winner(fields, field, text, self.baseline)
            elif kind in ("oom_condition", "boot_fail_condition"):
                note = _apply_oom(fields, text)
            elif kind in ("predictor_bias", "budget_burn", "lossless_risk"):
                note = f"{kind} 仅记录，不改权重"
            else:
                note = f"未知 lesson kind={kind!r}，忽略"
            lesson_id = str(_lesson_get(lesson, "lesson_id", "") or "")
            if lesson_id:
                applied.append(lesson_id)
            reasons.append(f"{kind or 'unknown'}: {note}")

        # 兜底：至少留一个可搜索维度
        if not _enabled_names(fields):
            name = FIELD_ORDER[0]
            fields[name]["enabled"] = True
            fields[name]["weights"] = [1.0] * len(fields[name]["weights"])
            fields[name]["weight"] = 1.0
            fields[name]["freeze_reason"] = ""
            reasons.append(f"guard: 恢复 {name}，保证空间非空")

        parent = self.version
        version = _next_version(parent)
        reason_text = "; ".join(reasons) if reasons else "no applicable lesson"

        self.fields = fields
        self.forced = _normalize_forced(forced)
        self.version = version
        self.parent = parent
        self.change_reason = reason_text
        self.applied_lessons = applied

        return SpaceSnapshot(
            version=version,
            parent=parent,
            space=self.to_snapshot_dict(),
            change_reason=reason_text,
            created_at=_now_iso(),
        )

    # -- 序列化 -------------------------------------------------------------
    def to_snapshot_dict(self) -> Dict[str, Any]:
        return {
            "workload": self.workload,
            "fields": copy.deepcopy(self.fields),
            "constraints": copy.deepcopy(self.constraints),
            "forced": copy.deepcopy(self.forced),
            "baseline": self.baseline.to_dict(),
            "applied_lessons": list(self.applied_lessons),
        }

    def to_dict(self) -> Dict[str, Any]:
        data = {
            "version": self.version,
            "parent": self.parent,
            "workload": self.workload,
            "change_reason": self.change_reason,
        }
        data.update(self.to_snapshot_dict())
        return data

    @classmethod
    def load_snapshot(cls, snapshot: SpaceSnapshot) -> "Space":
        """从 SpaceSnapshot 还原 Space（版本与 parent 原样保留）。"""
        if not isinstance(snapshot, SpaceSnapshot):
            raise TypeError(f"snapshot 必须是 SpaceSnapshot: {type(snapshot).__name__}")
        data = snapshot.space if isinstance(snapshot.space, dict) else {}
        return cls(
            workload=data.get("workload") or "short_chat",
            fields=data.get("fields"),
            constraints=data.get("constraints"),
            forced=data.get("forced"),
            version=snapshot.version,
            parent=snapshot.parent,
            baseline=data.get("baseline"),
            change_reason=snapshot.change_reason,
            applied_lessons=data.get("applied_lessons"),
        )

    def to_snapshot(self, change_reason: str = "") -> SpaceSnapshot:
        """当前空间快照（不递增版本），用于 round 0 / 审计。"""
        return SpaceSnapshot(
            version=self.version,
            parent=self.parent,
            space=self.to_snapshot_dict(),
            change_reason=change_reason or self.change_reason,
            created_at=_now_iso(),
        )

    def to_yaml(self, path: Any) -> None:
        path = Path(path)
        if str(path.parent) not in ("", "."):
            path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# autotune v0.5 search space（机器可读；手改 weights/enabled 即可调参）",
            "# values 只允许 config.SEARCH_SPACE 中的取值；weights 是采样权重，0 表示不采样。",
        ]
        lines.extend(_yaml_lines(self.to_dict()))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    @classmethod
    def from_yaml(cls, path: Any) -> "Space":
        data = _yaml_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"yaml 顶层必须是 mapping: {path}")
        return cls(
            workload=data.get("workload") or "short_chat",
            fields=data.get("fields"),
            constraints=data.get("constraints"),
            forced=data.get("forced"),
            version=data.get("version") or DEFAULT_VERSION,
            parent=data.get("parent") or "",
            baseline=data.get("baseline"),
            change_reason=data.get("change_reason") or "",
            applied_lessons=data.get("applied_lessons"),
        )



# ---------------------------------------------------------------------------
# 模块级 API
# ---------------------------------------------------------------------------
def _merge_constraints(defaults: Dict[str, Any], override: Any) -> Dict[str, Any]:
    """浅合并 constraints；嵌套 dict 逐键合并，不引入未知键。"""
    out = copy.deepcopy(defaults)
    if not isinstance(override, dict):
        return out
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            merged = dict(out[key])
            merged.update(value)
            out[key] = merged
        else:
            out[key] = copy.deepcopy(value)
    return out


def _coerce_policy(value: Any, workload: str) -> Policy:
    """把 snapshot 里的 baseline（dict/Policy/None）还原成 Policy。"""
    policy: Optional[Policy] = None
    if isinstance(value, Policy):
        policy = Policy.from_dict(value.to_dict())
    elif isinstance(value, dict) and value:
        try:
            policy = Policy.from_dict(value)
        except Exception:  # noqa: BLE001
            policy = None
    if policy is None:
        return anchors(workload)[0]
    ok, _reason = _validate_with_workload(policy, workload)
    if not ok:
        return anchors(workload)[0]
    return policy


def _lesson_get(lesson: Any, key: str, default: Any = None) -> Any:
    if isinstance(lesson, dict):
        return lesson.get(key, default)
    return getattr(lesson, key, default)


def _lesson_text(lesson: Any) -> str:
    parts: List[str] = []
    for key in ("condition", "action", "expected_effect"):
        value = _lesson_get(lesson, key)
        if value:
            parts.append(str(value))
    return " ".join(parts)


def anchors(workload: str = "short_chat") -> List[Policy]:
    """返回 3 个锚点策略（每次调用返回全新对象，可安全修改）。

    - baseline：16 / 64 / 8192 / 0.85 / prefix on / offload 0
    - high_conc：16 / 96 / 8192 / 0.88 / prefix on / offload 0
    - mem_saver：32 / 48 / 4096 / 0.80 / prefix on / offload 0
    """
    max_model_len = _workload_max_model_len(workload)
    if workload == "agent_tool":
        # 32K 上下文下 KV/token 很大：seqs 必须低，否则 80G 放不下。
        return [
            Policy(
                block_size=64, max_num_seqs=16, max_num_batched_tokens=8192,
                gpu_memory_utilization=0.85, enable_prefix_caching=True,
                kv_offloading_size_gib=0.0, max_model_len=max_model_len,
            ),
            Policy(
                block_size=16, max_num_seqs=24, max_num_batched_tokens=8192,
                gpu_memory_utilization=0.88, enable_prefix_caching=True,
                kv_offloading_size_gib=0.0, max_model_len=max_model_len,
            ),
            Policy(
                block_size=64, max_num_seqs=8, max_num_batched_tokens=4096,
                gpu_memory_utilization=0.80, enable_prefix_caching=True,
                kv_offloading_size_gib=0.0, max_model_len=max_model_len,
            ),
        ]
    return [
        Policy(
            block_size=16,
            max_num_seqs=64,
            max_num_batched_tokens=8192,
            gpu_memory_utilization=0.85,
            enable_prefix_caching=True,
            kv_offloading_size_gib=0.0,
            max_model_len=max_model_len,
        ),
        Policy(
            block_size=16,
            max_num_seqs=96,
            max_num_batched_tokens=8192,
            gpu_memory_utilization=0.88,
            enable_prefix_caching=True,
            kv_offloading_size_gib=0.0,
            max_model_len=max_model_len,
        ),
        Policy(
            block_size=32,
            max_num_seqs=48,
            max_num_batched_tokens=4096,
            gpu_memory_utilization=0.80,
            enable_prefix_caching=True,
            kv_offloading_size_gib=0.0,
            max_model_len=max_model_len,
        ),
    ]


def validate(policy: Policy) -> Tuple[bool, str]:
    """按 short_chat 口径校验策略；返回 (ok, reason)，不抛异常。"""
    return _validate_with_workload(policy, "short_chat")


def validate_with_workload(policy: Policy, workload: str) -> Tuple[bool, str]:
    """按指定 workload 口径校验策略；返回 (ok, reason)，不抛异常。

    ``agent_tool`` 的 seqs 上限是 32（32K 上下文），必须用对应口径校验，
    否则 24 seqs 之类的合法配置会被 short_chat 口径误判。
    """
    return _validate_with_workload(policy, workload)


def kv_budget(
    policy: Policy,
    profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """计算 KV 缓存预算。

    公式（Qwen3-8B / bf16）：
        kv_pool_gib  = vram_gb * gpu_memory_utilization - weights_gib - headroom_gib
        max_concurrent_8k = kv_pool_gib * 1024**3 / (kv_bytes_per_token * 8192)

    profile 可覆盖 ``vram_gb`` / ``weights_gib`` / ``headroom_gib`` /
    ``kv_bytes_per_token``，默认 80 GB / 16.4 GiB / 3.0 GiB / 147456。
    """
    vram_gb = _profile_value(profile, "vram_gb", DEFAULT_VRAM_GB)
    weights_gib = _profile_value(profile, "weights_gib", DEFAULT_WEIGHTS_GIB)
    headroom_gib = _profile_value(profile, "headroom_gib", DEFAULT_HEADROOM_GIB)
    kv_bytes_per_token = _profile_value(profile, "kv_bytes_per_token", float(KV_BYTES_PER_TOKEN))

    gmu = float(getattr(policy, "gpu_memory_utilization", 0.0) or 0.0)
    kv_pool_gib = vram_gb * gmu - weights_gib - headroom_gib
    if kv_pool_gib < 0:
        max_concurrent = 0.0
    else:
        max_concurrent = kv_pool_gib * (1024 ** 3) / (kv_bytes_per_token * 8192)

    return {
        "kv_bytes_per_token": int(kv_bytes_per_token),
        "kv_pool_gib": round(kv_pool_gib, 4),
        "max_concurrent_8k": round(max_concurrent, 4),
        "vram_gb": int(vram_gb) if float(vram_gb).is_integer() else vram_gb,
        "weights_gib": weights_gib,
        "headroom_gib": headroom_gib,
    }


def mutate(policy: Policy, rng: random.Random, workload: str = "short_chat") -> Policy:
    """随机变异 1–2 个搜索字段。

    变异后先做约束修复（batched_tokens ≥ max_num_seqs），再调用
    :func:`validate`。非法则重试，最多 20 次；仍非法返回原 policy。
    输入 policy 不会被修改。
    """
    from dataclasses import replace

    if not isinstance(policy, Policy):
        raise TypeError(f"policy 必须是 Policy: {type(policy).__name__}")
    if rng is None:
        raise TypeError("rng 不能为空")

    for _ in range(MAX_MUTATE_ATTEMPTS):
        n_fields = rng.randint(1, 2)
        fields = rng.sample(MUTABLE_FIELDS, n_fields)
        candidate = replace(policy)
        for name in fields:
            setattr(candidate, name, rng.choice(_FIELD_CHOICES[name]))
        candidate, impossible = _repair(candidate)
        if impossible:
            continue
        ok, _reason = _validate_with_workload(candidate, workload)
        if ok:
            return candidate

    return replace(policy)


def canonical(policy: Policy) -> str:
    """返回去重用的稳定字符串（委托 ``Policy.canonical()``）。"""
    if not isinstance(policy, Policy):
        raise TypeError(f"policy 必须是 Policy: {type(policy).__name__}")
    return policy.canonical()
