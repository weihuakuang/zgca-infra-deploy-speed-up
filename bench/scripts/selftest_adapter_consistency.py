#!/usr/bin/env python3
"""接口自测 #3：跨适配器一致性（传输层两实现）。

同一 trace、同一服务、同一并发，分别用 httpx 与 stdlib urllib 适配器各跑 3 次：
- 输出一致性：同一请求在 6 次运行里的 output sha256 必须完全一致（贪心、同引擎同 prompt）；
- 时延稳定性：每个适配器 3 次运行的 TTFT p50 / E2E p50 计算 CV，要求 ≤3%。

用法（服务器上，服务需已就绪）：
  $ZGCA_VLLM_PY -m bench.scripts.selftest_adapter_consistency \
    --trace data/short_chat_200.jsonl --url http://127.0.0.1:8000 \
    --concurrency 16 --repeat 3 --out-dir results/exp_20261108_adapters
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


def run_adapter(adapter: str, args, label: str) -> None:
    cmd = [sys.executable, "-m", "bench.scripts.run_baseline",
           "--trace", args.trace, "--mode", "closed",
           "--concurrency", str(args.concurrency), "--repeat", str(args.repeat),
           "--label", label, "--out-dir", args.out_dir, "--url", args.url,
           "--warmup", "4", "--warmup-trace", "--adapter", adapter]
    print(f"[run] {label}: {' '.join(cmd[-6:])}", flush=True)
    subprocess.run(cmd, check=True)


def load_hashes(out_dir: Path, label: str) -> List[Dict[str, str]]:
    runs = []
    for f in sorted(out_dir.glob(f"{label}_r*.jsonl")):
        m = {}
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            m[r["请求"]] = (r.get("扩展") or {}).get("输出sha256")
        runs.append(m)
    return runs


def load_summaries(out_dir: Path, label: str) -> List[Dict]:
    return [json.loads(f.read_text(encoding="utf-8"))
            for f in sorted(out_dir.glob(f"{label}_r*_summary.json"))]


def cv(vals: List[float]) -> float:
    return statistics.pstdev(vals) / statistics.mean(vals) * 100 if len(vals) > 1 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    run_adapter("httpx", args, "adapter_httpx")
    run_adapter("urllib", args, "adapter_urllib")

    runs = load_hashes(out, "adapter_httpx") + load_hashes(out, "adapter_urllib")
    if not runs:
        print("[FAIL] 没有结果文件")
        return 1
    ids = set(runs[0])
    mismatches = []
    for rid in sorted(ids):
        vals = {m.get(rid) for m in runs}
        if len(vals) != 1 or None in vals:
            mismatches.append((rid, sorted(str(v) for v in vals)))
    print(f"== 输出一致性：{len(ids)} 条 × {len(runs)} 次运行，"
          f"不一致 {len(mismatches)} 条 ==")
    for x in mismatches[:5]:
        print("  不一致样例:", x)

    print("== 时延稳定性 ==")
    failed = False
    for label in ("adapter_httpx", "adapter_urllib"):
        ss = load_summaries(out, label)
        ttft = [s["首token_ms"]["p50"] for s in ss]
        e2e = [s["完成_ms"]["p50"] for s in ss]
        rps = [s["请求吞吐_rps"] for s in ss]
        print(f"  {label}: TTFT p50={ttft} CV={cv(ttft):.2f}% | "
              f"E2E p50={e2e} CV={cv(e2e):.2f}% | rps={rps}")
        if cv(ttft) > 3 or cv(e2e) > 3:
            failed = True
    if mismatches:
        failed = True
    print("== " + ("全部通过" if not failed else "有失败项") + " ==")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())