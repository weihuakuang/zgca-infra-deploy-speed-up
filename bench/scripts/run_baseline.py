#!/usr/bin/env python3
"""跑一轮基线：加载 trace → 采样 → 回放 → 统一结果 → 汇总。

示例（54153 上，仓库 code/ 已同步）：
  $ZGCA_VLLM_PY -m bench.scripts.run_baseline \
    --trace data/short_chat_1000.jsonl --mode closed --concurrency 64 \
    --repeat 3 --label short_chat_c64 --out-dir results/short_chat

输出：
  results/<...>/<label>_r{i}.jsonl        逐请求统一结果
  results/<...>/<label>_r{i}_summary.json 单次运行汇总
  results/<...>/<label>_summary.json      多次重复中位数
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from bench.adapters.http_stream import HttpStreamAdapter, make_client  # noqa: E402
from bench.entry.replay import ReplayConfig, ReplayScheduler  # noqa: E402
from bench.instrument.collector import GpuSampler, ResultBuilder, scrape_metrics  # noqa: E402
from bench.records.schema import load_jsonl  # noqa: E402
from bench.scoring.metrics import median_across, summarize_run  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--trace", required=True)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="qwen3-8b")
    p.add_argument("--mode", default="closed", choices=["closed", "open", "session"])
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--timeout", type=float, default=180.0)
    p.add_argument("--repeat", type=int, default=1, help="总运行次数（含第 1 次）")
    p.add_argument("--label", required=True)
    p.add_argument("--out-dir", default="results")
    p.add_argument("--engine", default="vLLM 0.30.0+cu129")
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--warmup-trace", action=argparse.BooleanOptionalAction, default=True,
                   help="正式计时前把整条 trace 先跑一遍（预热 prefix cache / 图）；--no-warmup-trace 关闭")
    p.add_argument("--arrival-scale", type=float, default=1.0)
    p.add_argument("--device", type=int, default=0, help="采样哪张卡（-1 表示全部）")
    return p.parse_args()


async def warmup(url: str, model: str, n: int) -> None:
    if n <= 0:
        return
    from bench.records.schema import InputSegment, Arrival, RequestRecord

    req = RequestRecord(
        request_id="warmup",
        source={"数据集": "warmup", "版本": "v1", "原始ID": "warmup", "划分": "dev", "负载类型": "short_chat"},
        inputs=[InputSegment("text", "prompt", "Hello, who are you?", 8)],
        arrival=Arrival(ms=0, session="warmup", turn=1),
        output_limit={"最大新token": 16, "停止串": [], "温度": 0, "贪心": True, "截止毫秒": 60000},
    )
    adapter = HttpStreamAdapter(url, model)
    client = make_client(60.0, 8)
    try:
        for _ in range(n):
            await adapter.generate(client, req)
    finally:
        await client.aclose()


async def main() -> int:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    requests = load_jsonl(args.trace)
    if not requests:
        print("[fail] trace 为空", file=sys.stderr)
        return 2
    for r in requests:
        r.validate()
    loads = {r.load_type for r in requests}
    print(f"[info] trace={args.trace} n={len(requests)} load={loads} mode={args.mode} C={args.concurrency}")

    await warmup(args.url, args.model, args.warmup)

    if args.warmup_trace:
        from bench.instrument.collector import ResultBuilder as _RB
        pre = ReplayScheduler(
            HttpStreamAdapter(args.url, args.model, timeout_s=args.timeout),
            _RB(run_id=f"{args.label}-warmup"),
            ReplayConfig(mode=args.mode, concurrency=args.concurrency,
                         timeout_s=args.timeout, arrival_scale=args.arrival_scale, repeat=-1),
        )
        _, pre_stats = await pre.run(requests)
        print(f"[warmup-trace] wall={pre_stats['wall_ms']/1000:.1f}s "
              f"handoff_p99={pre_stats.get('handoff_p99_ms')}ms")

    run_summaries: List[Dict[str, Any]] = []
    for i in range(args.repeat):
        builder = ResultBuilder(run_id=f"{args.label}-r{i}-{int(time.time())}")
        adapter = HttpStreamAdapter(args.url, args.model, timeout_s=args.timeout)
        cfg = ReplayConfig(
            mode=args.mode,
            concurrency=args.concurrency,
            timeout_s=args.timeout,
            arrival_scale=args.arrival_scale,
            repeat=i,
        )
        sched = ReplayScheduler(adapter, builder, cfg)
        metrics_before = scrape_metrics(args.url)
        dev = [args.device] if args.device >= 0 else None
        sampler = GpuSampler(interval_s=0.05, device_index=dev)
        sampler.start()
        outcomes, run_stats = await sched.run(requests)
        mem = sampler.stop()
        metrics_after = scrape_metrics(args.url)
        engine_metrics = {
            "prefix_cache_hits_delta": round(metrics_after.get("hits", 0) - metrics_before.get("hits", 0), 1),
            "prefix_cache_queries_delta": round(metrics_after.get("queries", 0) - metrics_before.get("queries", 0), 1),
        }

        results = sched.build_results(requests, mem, args.engine, output_tokens=0)
        result_dicts = [r.to_json() for r in results]
        path = os.path.join(args.out_dir, f"{args.label}_r{i}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for d in result_dicts:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        summary = summarize_run(result_dicts, wall_ms=run_stats["wall_ms"], extra={
            "engine": args.engine,
            "load_type": "/".join(sorted(loads)),
            "mode": args.mode,
            "concurrency": args.concurrency,
            "repeat": i,
            "run_stats": run_stats,
        })
        summary["引擎前缀缓存增量"] = engine_metrics
        with open(os.path.join(args.out_dir, f"{args.label}_r{i}_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        run_summaries.append(summary)
        print(f"[run {i}] rps={summary['请求吞吐_rps']} tok/s={summary['输出token吞吐_tps']} "
              f"ttft_p50={summary['首token_ms']['p50']}ms e2e_p99={summary['完成_ms']['p99']}ms "
              f"mem_peak={summary['显存峰值_GB']}GB fail={summary['失败数']}")

    agg = median_across(run_summaries)
    agg["引擎"] = args.engine
    agg["并发"] = args.concurrency
    agg["模式"] = args.mode
    agg["label"] = args.label
    agg_path = os.path.join(args.out_dir, f"{args.label}_summary.json")
    with open(agg_path, "w", encoding="utf-8") as f:
        json.dump(agg, f, ensure_ascii=False, indent=2)
    print(f"[done] {agg_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))