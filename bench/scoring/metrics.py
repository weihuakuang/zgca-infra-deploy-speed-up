"""评分/汇总：分位数、吞吐、失败归因。只读统一结果，不碰适配器。"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

import numpy as np


def _pct(values: List[float], q: float) -> Optional[float]:
    if not values:
        return None
    return float(np.percentile(values, q))


def pooled_itl(itl_ms: Iterable[float]):
    vals = [v for v in itl_ms if v is not None]
    if not vals:
        return None, None
    return round(_pct(vals, 50), 2), round(_pct(vals, 99), 2)


def summarize_run(results: List[Dict[str, Any]], wall_ms: float, extra: Dict[str, Any]) -> Dict[str, Any]:
    """results 是统一点结果的 JSON dict 列表。"""
    ok = [r for r in results if r["状态"] == "完成"]
    ttft = [r["时间_毫秒"]["首token"] for r in ok if r["时间_毫秒"]["首token"] is not None]
    e2e = [r["时间_毫秒"]["完成"] for r in results if r["时间_毫秒"]["完成"] is not None]
    tool_wait = [r["时间_毫秒"]["工具等待"] for r in results]
    itl = [r["扩展"].get("ITL_P99") for r in ok if r["扩展"].get("ITL_P99") is not None]
    itl_mean = [r["扩展"].get("ITL均值") for r in ok if r["扩展"].get("ITL均值") is not None]
    mem_peak = [r["内存_GB"]["显存峰值"] for r in ok if r["内存_GB"]["显存峰值"] is not None]
    cpu_peak = [r["内存_GB"]["CPU峰值"] for r in ok if r["内存_GB"]["CPU峰值"] is not None]
    hits = [r["缓存"]["精确命中token"] for r in results]

    wall_s = wall_ms / 1000.0
    failures: Dict[str, int] = {}
    for r in results:
        if r["状态"] == "失败":
            reason = r.get("失败原因") or "UNKNOWN"
            failures[reason] = failures.get(reason, 0) + 1

    return {
        "引擎": extra.get("engine"),
        "负载": extra.get("load_type"),
        "模式": extra.get("mode"),
        "并发": extra.get("concurrency"),
        "重复": extra.get("repeat"),
        "请求数": len(results),
        "完成数": len(ok),
        "失败数": len(results) - len(ok),
        "失败归因": failures,
        "墙钟_秒": round(wall_s, 3),
        "请求吞吐_rps": round(len(results) / wall_s, 3) if wall_s > 0 else None,
        "完成吞吐_rps": round(len(ok) / wall_s, 3) if wall_s > 0 else None,
        "输出token吞吐_tps": round(sum(r["扩展"].get("输出token", 0) or 0 for r in ok) / wall_s, 1)
        if wall_s > 0
        else None,
        "首token_ms": {
            "p50": round(_pct(ttft, 50), 1) if ttft else None,
            "p95": round(_pct(ttft, 95), 1) if ttft else None,
            "p99": round(_pct(ttft, 99), 1) if ttft else None,
            "均值": round(float(np.mean(ttft)), 1) if ttft else None,
        },
        "完成_ms": {
            "p50": round(_pct(e2e, 50), 1) if e2e else None,
            "p95": round(_pct(e2e, 95), 1) if e2e else None,
            "p99": round(_pct(e2e, 99), 1) if e2e else None,
        },
        "ITL均值_中位": round(float(np.median(itl_mean)), 2) if itl_mean else None,
        "ITL_P99_中位": round(float(np.median(itl)), 2) if itl else None,
        "工具等待_ms_均值": round(float(np.mean(tool_wait)), 1) if tool_wait else 0.0,
        "显存峰值_GB": round(float(max(mem_peak)), 2) if mem_peak else None,
        "显存均值_GB": round(float(np.mean(mem_peak)), 2) if mem_peak else None,
        "引擎RSS峰值_GB": round(float(max(cpu_peak)), 2) if cpu_peak else None,
        "前缀命中token_合计": int(sum(hits)) if hits else 0,
        **extra.get("run_stats", {}),
    }


def median_across(repeats: List[Dict[str, Any]]) -> Dict[str, Any]:
    """对多次重复的 run 级指标取中位数与范围。"""
    if not repeats:
        return {}
    scalar_keys = ["请求吞吐_rps", "完成吞吐_rps", "输出token吞吐_tps",
                   "ITL均值_中位", "ITL_P99_中位", "工具等待_ms_均值", "显存峰值_GB", "显存均值_GB", "引擎RSS峰值_GB",
                   "handoff_p99_ms", "首token_ms", "完成_ms"]
    out: Dict[str, Any] = {"重复次数": len(repeats)}
    for key in scalar_keys:
        vals = [r.get(key) for r in repeats]
        if key in {"首token_ms", "完成_ms"}:
            inner: Dict[str, Any] = {}
            for stat in ("p50", "p95", "p99"):
                s = [v[stat] for v in vals if isinstance(v, dict) and v.get(stat) is not None]
                if s:
                    inner[stat] = round(float(np.median(s)), 1)
                    inner[f"{stat}_范围"] = [round(min(s), 1), round(max(s), 1)]
            out[key] = inner
        else:
            s = [v for v in vals if v is not None]
            if s:
                out[key] = round(float(np.median(s)), 2)
                out[f"{key}_范围"] = [round(min(s), 2), round(max(s), 2)]
    out["失败归因"] = _merge_failures(repeats)
    return out


def _merge_failures(repeats: List[Dict[str, Any]]) -> Dict[str, int]:
    merged: Dict[str, int] = {}
    for r in repeats:
        for k, v in (r.get("失败归因") or {}).items():
            merged[k] = merged.get(k, 0) + int(v)
    return merged