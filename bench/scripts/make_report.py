#!/usr/bin/env python3
"""把 results/ 下的汇总 JSON 生成基线报告（Markdown）。

用法：
  python3 bench/scripts/make_report.py --results results/server_54153 --out docs/baseline_v1.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def load(p: Path) -> Dict[str, Any]:
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def fmt(v: Any, nd: int = 1) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def table(header: List[str], rows: List[List[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def itl_mean_from_raw(dir_path: Path, label: str) -> Any:
    """从逐请求 jsonl 反算 ITL 均值中位数（旧结果没有 扩展.ITL均值 时的兜底）。"""
    import statistics

    per_run = []
    for f in sorted(dir_path.glob(f"{label}_r*.jsonl")):
        means = []
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            ttft = r["时间_毫秒"].get("首token")
            e2e = r["时间_毫秒"].get("完成")
            n = r["扩展"].get("输出token")
            if ttft is None or not n or n <= 1:
                continue
            means.append((e2e - ttft) / (n - 1))
        if means:
            per_run.append(statistics.median(means))
    if not per_run:
        return None
    return round(statistics.median(per_run), 2)


def tool_wait_from_raw(dir_path: Path, label: str) -> Any:
    import statistics
    vals = []
    for f in sorted(dir_path.glob(f"{label}_r*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                vals.append(json.loads(line)["时间_毫秒"].get("工具等待") or 0.0)
    return round(statistics.mean(vals), 0) if vals else None


def hit_rate(summ: Dict[str, Any], dir_path: Path | None = None) -> str:
    eng = summ.get("引擎前缀缓存增量") or {}
    hits, q = eng.get("prefix_cache_hits_delta"), eng.get("prefix_cache_queries_delta")
    if (not hits or not q) and dir_path is not None:
        label = summ.get("label") or summ.get("_file", "").replace("_summary.json", "")
        for f in sorted(dir_path.glob(f"{label}_r*_summary.json")):
            e = load(f).get("引擎前缀缓存增量") or {}
            if e.get("prefix_cache_queries_delta"):
                hits, q = e.get("prefix_cache_hits_delta"), e.get("prefix_cache_queries_delta")
                break
    if not hits or not q:
        return "—"
    return f"{100.0 * hits / q:.1f}%"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default="")
    ap.add_argument("--notes", default="", help="追加的解读/结论 Markdown 文件")
    ap.add_argument("--date", default="", help="报告日期（默认今天）")
    args = ap.parse_args()
    res = Path(args.results)

    import re

    agg_only = lambda p: not re.search(r"_r\d+_summary\.json$", p.name)
    short: List[Dict[str, Any]] = []
    for p in sorted(res.glob("short_chat/short_chat_c*_summary.json")):
        if not agg_only(p):
            continue
        d = load(p)
        d["_file"] = p.name
        short.append(d)
    agent: List[Dict[str, Any]] = []
    for p in sorted(res.glob("agent_tool/*_summary.json")):
        if not agg_only(p):
            continue
        d = load(p)
        d["_file"] = p.name
        agent.append(d)

    lines: List[str] = []
    import datetime

    date = args.date or datetime.date.today().isoformat()
    lines.append("# Qwen3-8B 部署中间层基准：首周基线报告（v1.1）\n")
    lines.append(f"> 生成时间：{date} · 引擎 vLLM 0.30.0+cu129 · 权重 Qwen3-8B（ModelScope）· 硬件 1×A100-SXM4-80GB/服务")
    lines.append("> 方法：统一请求 JSONL → 固定并发/会话链回放 → vLLM HTTP 流式 → 只读插桩 → 统一结果 JSON；每档 3 次取中位数。")
    lines.append("> 口径：贪心解码、temperature=0、ignore_eos=True（固定 128 输出 token）；`完成_ms` 含 decode；`首token_ms` 为 TTFT。\n")

    lines.append("## 1. short_chat（高并发短对话，ShareGPT 1000 条，ISL p50=739）\n")
    if short:
        rows = []
        for d in short:
            label = d.get("label") or d["_file"].replace("_summary.json", "")
            itl_mean = d.get("ITL均值_中位")
            if itl_mean is None:
                itl_mean = itl_mean_from_raw(res / "short_chat", label)
            ttft = d.get("首token_ms", {})
            e2e = d.get("完成_ms", {})
            rows.append([
                f"c{d.get('并发')}", f"{d.get('并发')}",
                fmt(d.get("请求吞吐_rps"), 2), fmt(d.get("输出token吞吐_tps"), 0),
                f"{fmt(ttft.get('p50'))} / {fmt(ttft.get('p95'))} / {fmt(ttft.get('p99'))}",
                f"{fmt(e2e.get('p50'))} / {fmt(e2e.get('p99'))}",
                f"{fmt(itl_mean, 1)} / {fmt(d.get('ITL_P99_中位'), 1)}",
                fmt(d.get("显存峰值_GB"), 1),
                fmt(d.get("引擎RSS峰值_GB"), 1),
                hit_rate(d, res / "short_chat"),
            ])
        lines.append(table(
            ["配置", "并发", "请求/s", "输出 tok/s", "TTFT p50/p95/p99 (ms)", "E2E p50/p99 (ms)",
             "ITL 均值/客户端 p99 (ms)", "显存峰值 (GB)", "引擎 RSS (GB)", "前缀命中率"],
            rows,
        ))
    else:
        lines.append("_无数据_")

    lines.append("\n## 2. agent_tool（智能体工具调用，20 会话 × 3 轮，4K/8K/12K 上下文）\n")
    if agent:
        rows = []
        for d in agent:
            label = d.get("label") or d["_file"].replace("_summary.json", "")
            itl_mean = d.get("ITL均值_中位")
            if itl_mean is None:
                itl_mean = itl_mean_from_raw(res / "agent_tool", label)
            ttft = d.get("首token_ms", {})
            e2e = d.get("完成_ms", {})
            rows.append([
                d.get("label", d["_file"]),
                f"{d.get('并发')}",
                fmt(d.get("请求吞吐_rps"), 2),
                fmt(d.get("输出token吞吐_tps"), 1),
                f"{fmt(ttft.get('p50'))} / {fmt(ttft.get('p95'))} / {fmt(ttft.get('p99'))}",
                f"{fmt(e2e.get('p50'))} / {fmt(e2e.get('p99'))}",
                f"{fmt(itl_mean, 1)} / {fmt(d.get('ITL_P99_中位'), 1)}",
                fmt(d.get("工具等待_ms_均值") if d.get("工具等待_ms_均值") is not None
                    else tool_wait_from_raw(res / "agent_tool", label), 0),
                fmt(d.get("显存峰值_GB"), 1),
                hit_rate(d, res / "agent_tool"),
            ])
        lines.append(table(
            ["配置", "并发", "请求/s", "输出 tok/s", "TTFT p50/p95/p99 (ms)", "E2E p50/p99 (ms)",
             "ITL 均值/客户端 p99 (ms)", "工具等待均值 (ms)", "显存峰值 (GB)", "前缀命中率"],
            rows,
        ))
        lines.append("\n注：agent_tool 的墙钟吞吐包含工具等待，不能与 short_chat 直接比较；"
                     "关键指标是单请求 TTFT / E2E / ITL 与恢复后的前缀命中率。")
    else:
        lines.append("_无数据_")

    if args.manifest:
        mp = Path(args.manifest)
        if mp.exists():
            m = load(mp)
            lines.append("\n## 3. 冻结 manifest 摘要\n")
            lines.append(table(
                ["项", "值"],
                [
                    ["仓库提交", fmt(m.get("仓库提交"))],
                    ["vLLM", fmt((m.get("引擎") or {}).get("vllm"))],
                    ["torch", fmt((m.get("引擎") or {}).get("torch"))],
                    ["GPU", fmt((m.get("硬件") or {}).get("gpu", "")).replace("\n", " / ")],
                    ["模型 config sha256", fmt((m.get("模型") or {}).get("config_sha256"))],
                    ["数据文件数", fmt(len(m.get("数据") or {}))],
                    ["代码文件数", fmt(len(m.get("代码") or {}))],
                    ["服务进程数", fmt(len(m.get("服务进程") or {}))],
                ],
            ))

    if args.notes and Path(args.notes).exists():
        lines.append("\n" + Path(args.notes).read_text(encoding="utf-8"))
    if args.notes and Path(args.notes).exists():
        lines.append("")
        lines.append(Path(args.notes).read_text(encoding="utf-8"))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[done] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())