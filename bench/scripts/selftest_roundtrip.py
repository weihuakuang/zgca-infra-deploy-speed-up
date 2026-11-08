#!/usr/bin/env python3
"""接口自测 #1：内容保真（round-trip 100%）。

对 data/ 下所有 JSONL 做：解析 → 内存 → JSON → 解析，逐字段比对 + 字节哈希重算。
用法：
  python3 bench/scripts/selftest_roundtrip.py --data data [--data /tmp/xxx.jsonl ...]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from bench.records.schema import RequestRecord  # noqa: E402


def sha256_text(t: str) -> str:
    return "sha256:" + hashlib.sha256(t.encode("utf-8")).hexdigest()


def compare(a: RequestRecord, b: RequestRecord) -> list:
    diffs = []
    if a.request_id != b.request_id:
        diffs.append("请求")
    if a.source != b.source:
        diffs.append("来源")
    if a.arrival.to_json() != b.arrival.to_json():
        diffs.append("到达")
    if a.dependency != b.dependency:
        diffs.append("依赖")
    if a.output_limit != b.output_limit:
        diffs.append("输出限制")
    if a.cache_hint != b.cache_hint:
        diffs.append("缓存提示")
    if len(a.inputs) != len(b.inputs):
        diffs.append("输入段数")
    else:
        for i, (sa, sb) in enumerate(zip(a.inputs, b.inputs)):
            if sa.content != sb.content:
                diffs.append(f"输入[{i}].内容")
            if sa.token_count != sb.token_count:
                diffs.append(f"输入[{i}].token数")
            if sa.byte_hash != sb.byte_hash:
                diffs.append(f"输入[{i}].字节哈希")
    if a.prompt != b.prompt:
        diffs.append("prompt 拼接")
    return diffs


def check_file(path: Path) -> dict:
    total = 0
    bad = []
    hash_bad = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        total += 1
        d = json.loads(line)
        r1 = RequestRecord.from_json(d)
        r1.validate()
        # JSON 往返
        d2 = json.loads(json.dumps(r1.to_json(), ensure_ascii=False))
        r2 = RequestRecord.from_json(d2)
        diffs = compare(r1, r2)
        if diffs:
            bad.append((line_no, diffs))
        # 字节哈希重算
        for seg in r1.inputs:
            if seg.byte_hash != sha256_text(seg.content):
                hash_bad.append((line_no, seg.byte_hash))
    return {"file": str(path), "records": total, "field_diffs": bad, "hash_mismatch": hash_bad}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", action="append", default=[], help="目录或 jsonl 文件，可多次")
    args = ap.parse_args()
    paths = []
    if args.data:
        for d in args.data:
            p = Path(d)
            if p.is_dir():
                paths.extend(sorted(p.glob("*.jsonl")))
            elif p.exists():
                paths.append(p)
    else:
        paths = sorted(Path("data").glob("*.jsonl"))

    print(f"== 内容保真 round-trip：{len(paths)} 个文件 ==")
    failed = False
    total_records = 0
    for p in paths:
        r = check_file(p)
        total_records += r["records"]
        status = "OK" if not r["field_diffs"] and not r["hash_mismatch"] else "FAIL"
        print(f"  {status} {p.name}: {r['records']} 条"
              f"{' 字段差异=' + str(len(r['field_diffs'])) if r['field_diffs'] else ''}"
              f"{' 哈希不符=' + str(len(r['hash_mismatch'])) if r['hash_mismatch'] else ''}")
        if r["field_diffs"] or r["hash_mismatch"]:
            failed = True
            print("    例:", (r["field_diffs"] or r["hash_mismatch"])[:3])
    print(f"== 合计 {total_records} 条，{'通过' if not failed else '未通过'} ==")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())