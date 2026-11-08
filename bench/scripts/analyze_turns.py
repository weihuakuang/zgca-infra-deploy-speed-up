#!/usr/bin/env python3
"""按轮次（会话 turn）拆分统一结果，用于冷/热缓存、prefix on/off 对照。

用法：
  python3 bench/scripts/analyze_turns.py --results results/exp --labels cold,warm --out -
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List


def load_runs(dir_path: Path, label: str) -> List[List[Dict[str, Any]]]:
    runs = []
    for f in sorted(dir_path.glob(f"{label}_r*.jsonl")):
        rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        runs.append(rows)
    return runs


def turn_of(request_id: str) -> str:
    # agent_tool/s00/t2 -> t2
    parts = request_id.split("/")
    return parts[-1] if parts else "?"


def pct(vals: List[float], q: float) -> float:
    if not vals:
        return float("nan")
    vals = sorted(vals)
    return vals[min(len(vals) - 1, int(q * len(vals)))]


def analyze(dir_path: Path, label: str) -> Dict[str, Any]:
    runs = load_runs(dir_path, label)
    per_turn: Dict[str, List[float]] = {}
    per_turn_e2e: Dict[str, List[float]] = {}
    for rows in runs:
        for r in rows:
            t = turn_of(r["请求"])
            ttft = r["时间_毫秒"].get("首token")
            e2e = r["时间_毫秒"].get("完成")
            if ttft is not None:
                per_turn.setdefault(t, []).append(ttft)
            if e2e is not None:
                per_turn_e2e.setdefault(t, []).append(e2e)
    out = {"label": label, "runs": len(runs), "records": sum(len(r) for r in runs)}
    for t in sorted(per_turn):
        out[t] = {
            "n": len(per_turn[t]),
            "ttft_p50": round(pct(per_turn[t], 0.5), 1),
            "ttft_p95": round(pct(per_turn[t], 0.95), 1),
            "e2e_p50": round(pct(per_turn_e2e.get(t, []), 0.5), 1),
            "e2e_p95": round(pct(per_turn_e2e.get(t, []), 0.95), 1),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--labels", required=True, help="逗号分隔的 label 列表")
    ap.add_argument("--out", default="-")
    args = ap.parse_args()
    res = Path(args.results)
    report = [analyze(res, lab.strip()) for lab in args.labels.split(",") if lab.strip()]
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out == "-":
        print(text)
    else:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"[done] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())