"""MVP 搜索空间：约束、锚点、KV 显存账与变异。

本模块只做纯计算，不读 GPU、不联网、不碰磁盘。所有坐标以
`autotune.contracts.Policy` 为准；6 个搜索字段：

    block_size / max_num_seqs / max_num_batched_tokens /
    gpu_memory_utilization / enable_prefix_caching / kv_offloading_size_gib

固定字段 `max_model_len=8192`（short_chat）、`scheduling_policy=fcfs`、
`kv_cache_dtype=auto` 不由搜索器改动。
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

from autotune.contracts import Policy

# ---------------------------------------------------------------------------
# 搜索空间常量（与 autotune/config.py 的 SEARCH_SPACE 保持一致）
# ---------------------------------------------------------------------------
BLOCK_SIZES: Tuple[int, ...] = (16, 32, 64, 128)
MAX_NUM_SEQS: Tuple[int, ...] = (32, 48, 64, 96, 128)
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


def _validate_with_workload(policy: Policy, workload: str) -> Tuple[bool, str]:
    """按给定 workload 校验策略；返回 (ok, reason)，绝不抛异常。"""
    if not isinstance(policy, Policy):
        return False, f"policy 类型非法: {type(policy).__name__}"

    if not _is_int(policy.block_size) or policy.block_size not in BLOCK_SIZES:
        return False, f"block_size 非法: {policy.block_size!r}，可选 {list(BLOCK_SIZES)}"

    if not _is_int(policy.max_num_seqs) or policy.max_num_seqs not in MAX_NUM_SEQS:
        return False, f"max_num_seqs 非法: {policy.max_num_seqs!r}，可选 {list(MAX_NUM_SEQS)}"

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
# Space
# ---------------------------------------------------------------------------
class Space:
    """一个 workload 的搜索空间对象（约束 / 锚点 / KV 账 / 变异）。"""

    def __init__(self, workload: str = "short_chat") -> None:
        """绑定 workload（决定 max_model_len 的固定值）。"""
        if not isinstance(workload, str) or not workload:
            raise ValueError(f"workload 必须是非空字符串: {workload!r}")
        self.workload = workload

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
        """随机改 1–2 个字段并修复约束；最多重试 20 次，失败返回原值。"""
        return mutate(policy, rng)

    def canonical(self, policy: Policy) -> str:
        """稳定去重字符串（委托 Policy.canonical）。"""
        return canonical(policy)


# ---------------------------------------------------------------------------
# 模块级 API
# ---------------------------------------------------------------------------
def anchors(workload: str = "short_chat") -> List[Policy]:
    """返回 3 个锚点策略（每次调用返回全新对象，可安全修改）。

    - baseline：16 / 64 / 8192 / 0.85 / prefix on / offload 0
    - high_conc：16 / 96 / 8192 / 0.88 / prefix on / offload 0
    - mem_saver：32 / 48 / 4096 / 0.80 / prefix on / offload 0
    """
    max_model_len = _expected_max_model_len(workload) or SHORT_CHAT_MAX_MODEL_LEN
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


def mutate(policy: Policy, rng: random.Random) -> Policy:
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
        ok, _reason = validate(candidate)
        if ok:
            return candidate

    return replace(policy)


def canonical(policy: Policy) -> str:
    """返回去重用的稳定字符串（委托 ``Policy.canonical()``）。"""
    if not isinstance(policy, Policy):
        raise TypeError(f"policy 必须是 Policy: {type(policy).__name__}")
    return policy.canonical()
