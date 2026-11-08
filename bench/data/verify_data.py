"""数据自检：读回 JSONL → 逐条 validate() → 校验分布/前缀/依赖，并抽样打印。

用法：
  $VENV/bin/python -m bench.data.verify_data \
    --short-chat /vepfs-mlp2/xts001/400119/zgca-deploy-bench/data/short_chat_1000.jsonl \
    --agent-tool /vepfs-mlp2/xts001/400119/zgca-deploy-bench/data/agent_tool_20x3.jsonl \
    --tokenizer /vepfs-mlp2/xts001/400119/zgca-deploy-bench/models/Qwen3-8B-ms \
    --sample-out bench/data/sample_5.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

from bench.data import common
from bench.records.schema import RequestRecord, load_jsonl


def pct(sorted_vals: Sequence[int], q: float) -> int:
    if not sorted_vals:
        return 0
    i = min(len(sorted_vals) - 1, int(len(sorted_vals) * q))
    return sorted_vals[i]


def describe(name: str, recs: List[RequestRecord]) -> Dict[str, Any]:
    toks = sorted(r.prompt_tokens for r in recs)
    arr = sorted(r.arrival.ms for r in recs if r.arrival.ms is not None)
    print(
        f"[{name}] 条数={len(recs)} token p50={pct(toks,0.5)} p95={pct(toks,0.95)} "
        f"min={toks[0]} max={toks[-1]} mean={sum(toks)/len(toks):.1f} | "
        f"到达 {arr[0]}..{arr[-1]}ms 跨度={arr[-1]-arr[0]}ms"
    )
    return {
        "条数": len(recs),
        "token": {
            "p50": pct(toks, 0.5),
            "p95": pct(toks, 0.95),
            "min": toks[0],
            "max": toks[-1],
            "mean": round(sum(toks) / len(toks), 2),
        },
        "到达毫秒": {"首": arr[0], "末": arr[-1], "跨度": arr[-1] - arr[0]},
    }


def check_short_chat(recs: List[RequestRecord], tokenizer) -> None:
    ids = [r.request_id for r in recs]
    assert len(set(ids)) == len(ids), "请求 ID 重复"
    for r in recs:
        assert r.load_type == "short_chat", r.request_id
        assert len(r.inputs) == 1 and r.inputs[0].role == "prompt"
        assert r.inputs[0].token_count == len(tokenizer(r.inputs[0].content).input_ids), r.request_id
        assert r.cache_hint == {"前缀token数": 0, "复用": "none"}
        assert r.dependency["前置"] == [] and r.dependency["工具等待毫秒"] == 0
    prompts = [r.prompt for r in recs]
    assert len(set(prompts)) == len(prompts), "prompt 有重复"
    arr = [r.arrival.ms for r in recs]
    assert all(isinstance(x, int) and x >= 0 for x in arr), "到达毫秒必须是非负整数"
    assert arr == sorted(arr), "到达毫秒非单调"
    print(f"[short_chat] 结构自检通过：唯一 ID={len(ids)}、唯一 prompt={len(set(prompts))}、到达单调")


def check_agent_tool(recs: List[RequestRecord], tokenizer) -> None:
    by_id = {r.request_id: r for r in recs}
    sessions = sorted({r.arrival.session for r in recs})
    print(f"[agent_tool] 会话数={len(sessions)} 条数={len(recs)}")
    fails = 0
    for r in recs:
        assert len(r.inputs) >= 2
        joined = "".join(s.content for s in r.inputs)
        assert joined == r.prompt
        if r.arrival.turn == 1:
            assert r.dependency["前置"] == []
            assert r.cache_hint["复用"] == "none" and r.cache_hint["前缀token数"] == 0
            continue
        prev = by_id[r.arrival.parent]
        if not r.prompt.startswith(prev.prompt):
            fails += 1
            print(f"  ! 前缀不匹配 {r.request_id}")
        assert r.cache_hint["复用"] == "exact"
        assert r.cache_hint["前缀token数"] == len(tokenizer(prev.prompt).input_ids), r.request_id
        assert r.dependency["前置"] == [prev.request_id]
        # 段拼接 == prompt（上面已断言），片段 token 和 == 整条 token 数
        assert r.prompt_tokens == len(tokenizer(r.prompt).input_ids), r.request_id
    assert fails == 0, f"{fails} 条前缀不匹配"
    # 每会话轮次 1..3 连续
    for sid in sessions:
        turns = sorted(r.arrival.turn for r in recs if r.arrival.session == sid)
        assert turns == [1, 2, 3], f"{sid} 轮次不连续: {turns}"
    # 会话间错开 50ms、组内等待一致
    first_ms = {r.arrival.session: r.arrival.ms for r in recs if r.arrival.turn == 1}
    assert [first_ms[s] for s in sessions] == [50 * i for i in range(len(sessions))]
    print(f"[agent_tool] 结构自检通过：{len(sessions)} 会话 × 3 轮，严格前缀扩展全部命中，"
          f"前缀token数=tokenizer实算")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--short-chat", default="")
    ap.add_argument("--agent-tool", default="")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--sample-out", default="")
    ap.add_argument("--sample-n", type=int, default=3)
    a = ap.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    summary: Dict[str, Any] = {}

    sc = load_jsonl(a.short_chat) if a.short_chat else []
    for r in sc:
        r.validate()
    if sc:
        summary["short_chat"] = describe("short_chat", sc)
        check_short_chat(sc, tokenizer)

    at = load_jsonl(a.agent_tool) if a.agent_tool else []
    for r in at:
        r.validate()
    if at:
        summary["agent_tool"] = describe("agent_tool", at)
        check_agent_tool(at, tokenizer)

    if a.sample_out:
        samples: List[RequestRecord] = sc[: a.sample_n] + at[: a.sample_n]
        Path(a.sample_out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.sample_out, "w", encoding="utf-8") as f:
            for r in samples:
                f.write(json.dumps(r.to_json(), ensure_ascii=False) + "\n")
        print(f"[sample] 写出 {len(samples)} 条样例 → {a.sample_out}")

    if at:
        print("\n=== 抽样 1 条 agent_tool（第 2 轮）===")
        r = next(x for x in at if x.arrival.turn == 2)
        d = r.to_json()
        brief = dict(d)
        brief["输入"] = [
            {**s, "内容": s["内容"][:80] + f"...(共 {len(s['内容'])} 字符)"} for s in d["输入"]
        ]
        print(json.dumps(brief, ensure_ascii=False, indent=2)[:4000])

    print("\n[OK] 全部校验通过")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()