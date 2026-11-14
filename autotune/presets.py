"""经过真机验证的推荐配置（presets）。

每个 preset 都绑定一份可复核的证据：指标、strict 结论、证据文件路径。
这里的条目**只读**，不会被搜索器修改；它们用于：

- 新批次实验时作为 anchor / 对照，避免每次都从 baseline 重新探索；
- 报告与对外口径统一（尤其是“是否全量 strict 无损”）；
- ``autotune.presets.recommended(workload)`` 给出该负载的默认候选。

约定：
- ``strict_status`` 只能是 ``"pass"`` / ``"partial"`` / ``"untested"``；
- 只有 ``"pass"`` 的配置可以标注“严格无损”；``"partial"`` 必须写明失败行数。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

from autotune.contracts import SOURCE_PRESET, Candidate, Policy

__all__ = [
    "Preset",
    "PRESETS",
    "SHORT_CHAT_STRICT_SAFE_M78",
    "SHORT_CHAT_HIGH_GAIN_C004",
    "AGENT_TOOL_B16S24M85",
    "AGENT_TOOL_C005",
    "LONG_CONTEXT_STRICT_SAFE_M78",
    "recommended",
    "get",
    "describe",
    "as_candidates",
]


@dataclass(frozen=True)
class Preset:
    """一个带证据的推荐配置。"""

    name: str
    workload: str
    policy: Policy
    strict_status: str  # pass / partial / untested
    evidence: Dict[str, Any] = field(default_factory=dict)
    sources: Tuple[str, ...] = ()
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "workload": self.workload,
            "policy": self.policy.to_dict(),
            "strict_status": self.strict_status,
            "evidence": dict(self.evidence),
            "sources": list(self.sources),
            "note": self.note,
        }

    def is_strict_lossless(self) -> bool:
        return self.strict_status == "pass"


# short_chat：严格无损 + 低显存（120/120 strict，同批显存 -8.0%）
SHORT_CHAT_STRICT_SAFE_M78 = Preset(
    name="short_chat_strict_safe_m78",
    workload="short_chat",
    policy=Policy(
        block_size=16,
        max_num_seqs=128,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.78,
        enable_prefix_caching=True,
        kv_offloading_size_gib=0.0,
        max_model_len=8192,
    ),
    strict_status="pass",
    evidence={
        "throughput_rps": 13.02,
        "e2e_p99_ms": 5924.9,
        "vram_peak_gb": 63.42,
        "baseline_throughput_rps": 12.83,
        "baseline_e2e_p99_ms": 6126.8,
        "baseline_vram_peak_gb": 68.95,
        "delta_throughput_pct": 1.5,
        "delta_e2e_p99_pct": -3.3,
        "e2e_p99_delta_range_pct": [-3.3, -0.6, 0.1],
        "delta_vram_pct": -8.0,
        "vram_delta_range_pct": [-8.0, -8.0, -8.0],
        "strict_rows": "120/120",
        "repeats": 3,
        "long_context_delta_e2e_p99_pct": -0.1,
        "long_context_delta_vram_pct": -7.7,
    },
    sources=(
        "reports/ai4ai_harness_v0.5_strict_lossless_safe120_m78_20261114.json",
        "reports/ai4ai_harness_v0.5_strict_mem_repeat_20261114.md",
        "reports/ai4ai_harness_v0.5_strict_diagnosis_20261114.md",
        "reports/ai4ai_harness_v0.5_long_context_20261114.json",
        "reports/ai4ai_harness_v0.5_crossbatch_20261114.md",
    ),
    note=(
        "strict-safe 主候选：batch=8192 是 strict 阈值上限，>8192 会复现 5/120 失败。"
        "显存三批稳定 -8.0%；E2E 三批 -3.3%/-0.6%/+0.1% 均在噪声内，口径是“不退化”。"
    ),
)

# short_chat：大收益但非全量 strict（strict 115/120）
SHORT_CHAT_HIGH_GAIN_C004 = Preset(
    name="short_chat_high_gain_c004",
    workload="short_chat",
    policy=Policy(
        block_size=64,
        max_num_seqs=128,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=True,
        kv_offloading_size_gib=0.0,
        max_model_len=8192,
    ),
    strict_status="partial",
    evidence={
        "e2e_p99_ms": 4974.5,
        "delta_e2e_p99_pct": -17.0,
        "strict_rows": "115/120",
        "strict_token_mismatch": "17/960",
        "strict_fail_rows": [6, 27, 33, 54, 99],
        "strict_mem085_same": True,
    },
    sources=(
        "reports/ai4ai_harness_v0.5_strict_lossless_120c_20261114.json",
        "reports/ai4ai_harness_v0.5_strict_c004_m85_20261114.json",
        "reports/ai4ai_harness_v0.5_strict_diagnosis_20261114.md",
    ),
    note=(
        "只能标注“非全量 strict”：-17% E2E 与 5/120 strict 失败同源于 batch=16384；"
        "mem=0.85 下复跑 120 条仍是 115/120、17 token。"
    ),
)

# agent_tool：零显存代价的 -38%（block16 + seqs24 + mem0.85，2 次重复）
AGENT_TOOL_B16S24M85 = Preset(
    name="agent_tool_b16s24m85",
    workload="agent_tool",
    policy=Policy(
        block_size=16,
        max_num_seqs=24,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=True,
        kv_offloading_size_gib=0,
        max_model_len=32768,
    ),
    strict_status="pass",
    evidence={
        "throughput_rps": 4.55,
        "ttft_p99_ms": 374.0,
        "e2e_p99_ms": 2099.6,
        "vram_peak_gb": 68.09,
        "baseline_throughput_rps": 4.16,
        "baseline_ttft_p99_ms": 1976.1,
        "baseline_e2e_p99_ms": 3404.9,
        "baseline_vram_peak_gb": 68.09,
        "delta_throughput_pct": 9.4,
        "delta_ttft_p99_pct": -81.1,
        "delta_e2e_p99_pct": -38.3,
        "delta_vram_pct": 0.0,
        "repeats": 2,
        "strict_rows": "60/60",
        "strict_scope": "per-request（greedy，独立请求顺序执行，不含工具等待时序）",
    },
    sources=(
        "reports/ai4ai_harness_v0.5_agent_b16m85_20261114.md",
        "reports/ai4ai_harness_v0.5_agent_plateau_20261114.md",
        "reports/ai4ai_harness_v0.5_strict_agent_b16s24m85_20261114.json",
    ),
    note=(
        "agent_tool 默认：E2E -38.3%、TTFT -81.1%，显存与 baseline 相同（0.0%，c005 是 +3.6%）；"
        "60/60 请求 token 完全相同（per-request strict）。"
    ),
)

# agent_tool：旧默认（mem0.88），保留作为对照
AGENT_TOOL_C005 = Preset(
    name="agent_tool_c005",
    workload="agent_tool",
    policy=Policy(
        block_size=64,
        max_num_seqs=24,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=True,
        kv_offloading_size_gib=0.0,
        max_model_len=32768,
    ),
    strict_status="untested",
    evidence={
        "throughput_rps": 4.54,
        "ttft_p99_ms": 397.4,
        "e2e_p99_ms": 2113.4,
        "vram_peak_gb": 70.49,
        "baseline_throughput_rps": 4.13,
        "baseline_ttft_p99_ms": 1987.5,
        "baseline_e2e_p99_ms": 3406.3,
        "delta_throughput_pct": 9.9,
        "delta_ttft_p99_pct": -80.0,
        "delta_e2e_p99_pct": -38.0,
        "repeats": 3,
        "plateau_e2e_p99_range_ms": [2094.3, 2114.5],
        "plateau_variants": [
            "block32/seqs24", "block32/seqs32", "seqs32/mem0.88", "seqs24/mem0.90", "batch16384"
        ],
    },
    sources=(
        "reports/ai4ai_harness_v0.5_agent_tool_repeat_20261114.md",
        "reports/ai4ai_harness_v0.5_agent_plateau_20261114.md",
        "reports/ai4ai_harness_v0.5_results_20261114.md",
    ),
    note=(
        "agent_tool 默认候选；strict 尚未跑（session 模式 token 比对口径未定义）。"
        "seqs≥24 + mem≥0.88 + prefix on 之后进入平台期，多个邻近配置 E2E 差异 <1%。"
    ),
)

# long_context：同一 strict-safe 形状；长上下文下只赚显存，不宣称加速
LONG_CONTEXT_STRICT_SAFE_M78 = Preset(
    name="long_context_strict_safe_m78",
    workload="long_context",
    policy=Policy(
        block_size=16,
        max_num_seqs=128,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.78,
        enable_prefix_caching=True,
        kv_offloading_size_gib=0.0,
        max_model_len=32768,
    ),
    strict_status="pass",
    evidence={
        "throughput_rps": 2.38,
        "ttft_p99_ms": 2255.5,
        "e2e_p99_ms": 4187.9,
        "vram_peak_gb": 63.19,
        "baseline_throughput_rps": 2.38,
        "baseline_ttft_p99_ms": 2249.7,
        "baseline_e2e_p99_ms": 4190.7,
        "baseline_vram_peak_gb": 68.43,
        "delta_throughput_pct": 0.2,
        "delta_e2e_p99_pct": -0.1,
        "delta_vram_pct": -7.7,
        "repeats": 2,
        "strict_rows": "10/10",
        "strict_scope": "per-request（greedy，10 条 SWE issue）",
    },
    sources=(
        "reports/ai4ai_harness_v0.5_long_context_20261114.json",
        "reports/ai4ai_harness_v0.5_long_context_coverage_20261114.md",
        "reports/ai4ai_harness_v0.5_strict_long_context_m78_20261114.json",
    ),
    note=(
        "10 条请求的小样本，只能宣称“不退化 + 显存 -7.7%”，不能宣称加速；"
        "per-request strict 10/10 通过。"
    ),
)

PRESETS: Dict[str, Preset] = {
    p.name: p
    for p in (
        SHORT_CHAT_STRICT_SAFE_M78,
        SHORT_CHAT_HIGH_GAIN_C004,
        AGENT_TOOL_B16S24M85,
        AGENT_TOOL_C005,
        LONG_CONTEXT_STRICT_SAFE_M78,
    )
}

_BY_WORKLOAD: Dict[str, List[str]] = {}
for _preset in PRESETS.values():
    _BY_WORKLOAD.setdefault(_preset.workload, []).append(_preset.name)


def recommended(workload: str) -> List[Preset]:
    """返回该负载的推荐配置（按 strict_status 优先：pass > partial > untested）。

    未知负载返回空列表；不抛异常，便于调用方遍历。
    """
    order = {"pass": 0, "partial": 1, "untested": 2}
    names = _BY_WORKLOAD.get(str(workload), [])
    return sorted((PRESETS[n] for n in names), key=lambda p: (order.get(p.strict_status, 9), p.name))


def get(name: str) -> Preset:
    """按名字取 preset；未知名字抛 ``KeyError`` 并带上可选列表。"""
    if name not in PRESETS:
        raise KeyError(f"未知 preset: {name!r}；可选 {sorted(PRESETS)}")
    return PRESETS[name]


def describe(preset: Preset) -> str:
    """单行摘要，便于写进报告或 console 输出。"""
    ev = preset.evidence
    bits = [f"{preset.name} [{preset.workload}] strict={preset.strict_status}"]
    if "delta_e2e_p99_pct" in ev:
        bits.append(f"ΔE2E={ev['delta_e2e_p99_pct']}%")
    if "delta_vram_pct" in ev:
        bits.append(f"ΔVRAM={ev['delta_vram_pct']}%")
    if "delta_throughput_pct" in ev:
        bits.append(f"Δrps={ev['delta_throughput_pct']}%")
    return " ".join(bits)


def as_candidates(
    workload: str,
    names: Sequence[str] | None = None,
) -> List[Candidate]:
    """把 preset 转成候选列表（用于 ``autotune run --preset``）。

    - ``names=None`` 时取该 workload 的全部推荐配置；
    - 名字未知抛 ``KeyError``（由调用方转成友好提示）；
    - 候选 id 固定为 ``preset_<name>``，方便在 SQLite 里追溯来源。
    """
    chosen = (
        [get(n) for n in names]
        if names is not None
        else recommended(workload)
    )
    out: List[Candidate] = []
    for preset in chosen:
        if preset.workload != workload:
            raise ValueError(
                f"preset {preset.name!r} 属于 {preset.workload!r}，不能用于 {workload!r}"
            )
        out.append(
            Candidate(
                id=f"preset_{preset.name}",
                policy=Policy.from_dict(preset.policy.to_dict()),
                source=SOURCE_PRESET,
                predicted={},
                reason=f"preset: {preset.note or preset.name}",
                valid=True,
            )
        )
    return out
