#!/usr/bin/env python3
"""把 SWE-bench Verified 的真实 issue 文本转成 long_context 负载。

数据：princeton-nlp/SWE-bench_Verified（500 条，12 个仓库）
  https://hf-mirror.com/datasets/princeton-nlp/SWE-bench_Verified/resolve/main/data/test-00000-of-00001.parquet

说明：只借 issue 文本做**负载压力**（prefill/长上下文），不跑 SWE-bench 修复评测
（那需要 repo checkout + 打补丁，不在本基准范围内）。

产出两个 trace：
  swe_issue_50.jsonl      50 条跨仓库真实 issue（自然长度）
  swe_issue_long_10.jsonl 10 条最长 issue（接近 8K 上下文上限）

用法：
  python3 bench/data/build_swebench_traces.py --parquet /tmp/swe.parquet \
      --out-dir data --n-short 50 --n-long 10 --seed 20261109
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bench.records.schema import Arrival, InputSegment, RequestRecord, dump_jsonl  # noqa: E402

HEADER = """You are a software engineering agent. Fix the following issue in repository {repo} at base commit {commit}.
Working rules:
- Read the relevant files before editing; keep the change minimal and idiomatic.
- Do not modify the test files; run the failing tests to verify your change.
- Reply with a unified diff for the fix.

ISSUE:
"""

FOOTER = "\n\nProposed patch:\n"


def est_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def make_records(rows, tag: str, seed: int):
    recs = []
    for i, row in enumerate(rows):
        prompt = HEADER.format(repo=row["repo"], commit=row["base_commit"][:12]) \
            + row["problem_statement"].strip() + FOOTER
        r = RequestRecord(
            request_id=f"swe/{tag}{i:03d}",
            source={"数据集": "SWE-bench_Verified", "版本": "princeton-nlp/SWE-bench_Verified@2026-11",
                    "原始ID": row["instance_id"], "划分": "dev", "负载类型": "long_context"},
            inputs=[InputSegment("text", "prompt", prompt, est_tokens(prompt))],
            arrival=Arrival(ms=0, session=f"swe{i}", turn=1),
            output_limit={"最大新token": 128, "停止串": [], "温度": 0, "贪心": True, "截止毫秒": 180000},
            cache_hint={"前缀token数": 0, "复用": "none"},
        )
        r.validate()
        recs.append(r)
    return recs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-short", type=int, default=50)
    ap.add_argument("--n-long", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261109)
    args = ap.parse_args()

    import pyarrow.parquet as pq

    rows = pq.read_table(args.parquet).to_pylist()
    rows = [r for r in rows if r.get("problem_statement")]
    print(f"SWE-bench Verified rows={len(rows)} repos={len({r['repo'] for r in rows})}")

    rng = random.Random(args.seed)
    short = rng.sample(rows, min(args.n_short, len(rows)))
    long_rows = sorted(rows, key=lambda r: len(r["problem_statement"]), reverse=True)[: args.n_long]

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, subset in (("swe_issue_50.jsonl", short), ("swe_issue_long_10.jsonl", long_rows)):
        recs = make_records(subset, name.split("_")[1], args.seed)
        path = out / name
        dump_jsonl(str(path), recs)
        toks = sorted(r.prompt_tokens for r in recs)
        print(f"{path}: {len(recs)} 条, est token p50={toks[len(toks)//2]} max={toks[-1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())