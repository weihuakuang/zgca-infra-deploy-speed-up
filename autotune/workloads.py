"""Workload 注册表：把负载名映射成可复现的回放画像。

设计原则：
- 只声明画像（trace / 模式 / 并发 / 上限），不读 trace、不写文件、不跑 GPU；
- trace 一律用 ``config.ROOT`` 拼绝对路径，避免依赖当前工作目录；
- 未注册的负载直接 ``KeyError``，让调用方尽早暴露拼写错误；
- ``long_context`` 优先用 SWE 长上下文 trace，缺失时才回退到 short_chat
  并可通过 :func:`workload_note` 查到“已回退”的标注。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

from autotune import config
from autotune.contracts import WorkloadProfile

__all__ = [
    "SHORT_CHAT",
    "AGENT_TOOL",
    "LONG_CONTEXT",
    "WORKLOAD_NOTES",
    "load_workload",
    "list_workloads",
    "workload_note",
    "trace_exists",
]

SHORT_CHAT = "short_chat"
AGENT_TOOL = "agent_tool"
LONG_CONTEXT = "long_context"

_DATA_DIR = config.ROOT / "data"

# long_context 的主 trace 与兜底 trace（兜底只用于闭环，不代表长上下文结论）
LONG_CONTEXT_TRACE = "swe_issue_long_10.jsonl"
LONG_CONTEXT_FALLBACK_TRACE = "short_chat_1000.jsonl"

# 所有负载共用的指标键（与 evaluate.EvalResult.metrics 对齐）
_STANDARD_METRICS = [
    "ttft_p50",
    "ttft_p99",
    "e2e_p50",
    "e2e_p99",
    "throughput_rps",
    "output_tps",
    "itl_mean",
    "vram_peak_gb",
    "failures",
]

# 静态画像；trace 只写文件名，加载时再拼 config.ROOT。
_SPECS: Dict[str, Dict[str, Any]] = {
    SHORT_CHAT: {
        "max_model_len": 8192,
        "trace": "short_chat_1000.jsonl",
        "mode": "closed",
        "concurrency": 64,
        "limit": 120,
    },
    AGENT_TOOL: {
        # agent_tool 单轮上下文到 12k，必须留出 32k，避免长轮被截断。
        "max_model_len": 32768,
        "trace": "agent_tool_tau_20x3.jsonl",
        "mode": "session",
        # 20 条会话链；session 模式下并发上限即会话数。
        "concurrency": 20,
        "limit": 60,
    },
    LONG_CONTEXT: {
        "max_model_len": 32768,
        "trace": LONG_CONTEXT_TRACE,
        "mode": "closed",
        "concurrency": 10,
        "limit": 10,
    },
}

WORKLOAD_NOTES: Dict[str, str] = {
    SHORT_CHAT: "ShareGPT 短对话，无共享前缀，closed-loop，limit=120 是 MVP 默认子集。",
    AGENT_TOOL: "tau-bench 合成会话链（20 会话 × 3 轮），session 模式，轮间有工具等待。",
    LONG_CONTEXT: (
        "SWE-bench Verified 长 issue（swe_issue_long_10.jsonl）；"
        f"若该文件缺失则回退 {LONG_CONTEXT_FALLBACK_TRACE}（仅闭环兜底，不能作为长上下文结论）。"
    ),
}


def _trace_path(filename: str) -> str:
    """返回仓库内 data/ 下 trace 的绝对路径字符串。"""
    return str(Path(config.ROOT) / "data" / filename)


def _resolve_long_context_trace() -> Tuple[str, str]:
    """返回 (trace 绝对路径, 来源标签)；主 trace 缺失时回退。"""
    primary = Path(_trace_path(LONG_CONTEXT_TRACE))
    if primary.is_file():
        return str(primary), "primary"
    return _trace_path(LONG_CONTEXT_FALLBACK_TRACE), "fallback"


def list_workloads() -> List[str]:
    """列出已注册的负载名（稳定顺序）。"""
    return list(_SPECS.keys())


def load_workload(name: str) -> WorkloadProfile:
    """按名字加载负载画像。

    未知负载抛 ``KeyError``；不会读 trace 内容，也不会创建任何文件。
    """
    key = name.strip() if isinstance(name, str) else name
    if key not in _SPECS:
        raise KeyError(f"未知 workload: {name!r}；可选 {list(_SPECS)}")

    spec = _SPECS[key]
    if key == LONG_CONTEXT:
        trace, _source = _resolve_long_context_trace()
    else:
        trace = _trace_path(spec["trace"])

    # metrics 每次新建，防止调用方修改后污染全局画像。
    return WorkloadProfile(
        name=key,
        max_model_len=int(spec["max_model_len"]),
        trace=trace,
        mode=str(spec["mode"]),
        concurrency=int(spec["concurrency"]),
        limit=int(spec["limit"]),
        metrics=list(_STANDARD_METRICS),
    )


def workload_note(name: str) -> str:
    """返回负载的说明；long_context 会额外标注实际使用的 trace 来源。"""
    key = name.strip() if isinstance(name, str) else name
    if key not in _SPECS:
        raise KeyError(f"未知 workload: {name!r}；可选 {list(_SPECS)}")
    note = WORKLOAD_NOTES[key]
    if key == LONG_CONTEXT:
        trace, source = _resolve_long_context_trace()
        label = "主 trace" if source == "primary" else "已回退 short_chat_1000"
        return f"{note}（实际 trace: {Path(trace).name}，{label}）"
    return note


def trace_exists(profile: WorkloadProfile) -> bool:
    """画像里的 trace 是否真实存在（只 stat，不读内容）。"""
    if not profile.trace:
        return False
    return Path(profile.trace).is_file()
