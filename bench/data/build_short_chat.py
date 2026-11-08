"""构建 short_chat 负载：ShareGPT V3 cleaned split → 统一请求 JSONL。

用法（在服务器上，仓库根目录为 /vepfs-mlp2/xts001/400119/zgca-deploy-bench/code）：
  $VENV/bin/python -m bench.data.build_short_chat \
    --sharegpt /vepfs-mlp2/xts001/400119/zgca-deploy-bench/data/raw_download/ShareGPT_V3_unfiltered_cleaned_split.json \
    --burstgpt /vepfs-mlp2/xts001/400119/zgca-deploy-bench/data/raw_download/BurstGPT_1.csv \
    --tokenizer /vepfs-mlp2/xts001/400119/zgca-deploy-bench/models/Qwen3-8B-ms \
    --out /vepfs-mlp2/xts001/400119/zgca-deploy-bench/data/short_chat_1000.jsonl \
    --meta /vepfs-mlp2/xts001/400119/zgca-deploy-bench/data/DATA_META.json
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from bench.data import common
from bench.records.schema import Arrival, InputSegment, RequestRecord, dump_jsonl, load_jsonl

ROLE_MAP = {"human": "user", "gpt": "assistant", "system": "system", "tool": "tool"}


def load_conversations(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "conversations" in data:
        data = data["conversations"]
    return data


def to_messages(conv: Dict[str, Any]) -> List[Dict[str, str]]:
    msgs: List[Dict[str, str]] = []
    for turn in conv.get("conversations", []):
        role = ROLE_MAP.get(turn.get("from", ""), None)
        if role is None:
            continue
        content = (turn.get("value") or "").strip()
        if not content:
            continue
        msgs.append({"role": role, "content": content})
    return msgs


def collect_candidates(
    convs: List[Dict[str, Any]], tokenizer, lo: int, hi: int, max_shrink: int = 4
) -> Tuple[List[Tuple[int, str, int]], Dict[str, int]]:
    """对每条会话取“最后一个 human 轮之前”的上下文作为输入，token 数落在 [lo,hi]。

    太长时向前回退到更早的 human 轮（最多 max_shrink 次），太短直接丢弃。
    """
    out: List[Tuple[int, str, int]] = []
    stats = {"总条数": len(convs), "太短": 0, "无可选轮": 0, "超长": 0, "重复": 0, "通过": 0}
    seen = set()
    for ci, conv in enumerate(convs):
        msgs = to_messages(conv)
        human_idx = [i for i, m in enumerate(msgs) if m["role"] == "user"]
        if not human_idx:
            stats["无可选轮"] += 1
            continue
        chosen = None
        too_short = False
        for cut in reversed(human_idx[-max_shrink:]):
            # 截到该 human 轮（含）为止，再附生成提示 —— 这一轮就是要回答的输入
            prompt = common.render_chat(tokenizer, msgs[: cut + 1])
            n = common.tok_len(tokenizer, prompt)
            if lo <= n <= hi:
                chosen = (prompt, n)
                break
            if n < lo:  # 再往前只会更短
                too_short = True
                break
        if chosen is None:
            stats["太短" if too_short else "超长"] += 1
            continue
        prompt, n = chosen
        h = common.sha256_text(prompt)
        if h in seen:
            stats["重复"] += 1
            continue
        seen.add(h)
        out.append((ci, prompt, n))
        stats["通过"] += 1
    return out, stats


def build(
    sharegpt: str,
    burstgpt: str,
    tokenizer_path: str,
    out_path: str,
    n: int = 1000,
    lo: int = 64,
    hi: int = 1024,
    seed: int = 20261101,
    qps: float = 20.0,
    split: str = "dev",
) -> Dict[str, Any]:
    from transformers import AutoTokenizer

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    convs = load_conversations(sharegpt)
    print(f"[short_chat] ShareGPT 会话 {len(convs)} 条，加载耗时 {time.time()-t0:.1f}s", flush=True)

    cands, stats = collect_candidates(convs, tokenizer, lo, hi)
    print(f"[short_chat] 候选 {len(cands)} 条; 过滤统计 {stats}", flush=True)
    if len(cands) < n:
        raise RuntimeError(f"候选不足: {len(cands)} < {n}")

    rng = random.Random(seed)
    picked = rng.sample(cands, n)
    picked.sort(key=lambda x: x[0])  # 保持原始顺序，便于复查

    if burstgpt and Path(burstgpt).exists():
        arrivals, arrival_meta = common.burstgpt_arrivals(burstgpt, n, qps, seed)
    else:
        arrivals, arrival_meta = common.lognormal_arrivals(n, qps, 1.0, seed)

    records: List[RequestRecord] = []
    for i, (ci, prompt, ntok) in enumerate(picked):
        rec = RequestRecord(
            request_id=f"short_chat/{i:04d}",
            source={
                "数据集": "ShareGPT_V3_unfiltered_cleaned_split",
                "版本": "anon8231489123/ShareGPT_Vicuna_unfiltered@2026-11",
                "原始ID": f"sharegpt-{ci}",
                "划分": split,
                "负载类型": "short_chat",
            },
            inputs=[
                InputSegment(
                    modality="text",
                    role="prompt",
                    content=prompt,
                    token_count=ntok,
                )
            ],
            arrival=Arrival(ms=arrivals[i], control_step=None, session="", turn=1, parent=None),
            output_limit=dict(common.OUTPUT_LIMIT),
            dependency={"前置": [], "工具等待毫秒": 0},
            quality_ref=None,
            cache_hint={"前缀token数": 0, "复用": "none"},
        )
        rec.validate()
        records.append(rec)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    dump_jsonl(out_path, records)
    # 自检：写盘后再读回来校验一遍
    back = load_jsonl(out_path)
    assert len(back) == n
    for r in back:
        r.validate()

    toks = sorted(r.prompt_tokens for r in records)
    p50 = toks[len(toks) // 2]
    p95 = toks[int(len(toks) * 0.95)]
    meta = {
        "生成时间": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "输出文件": Path(out_path).name,
        "条数": n,
        "数据源": {
            "数据集": "ShareGPT_V3_unfiltered_cleaned_split",
            "URL": "https://hf-mirror.com/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json",
            "本地路径": sharegpt,
            "SHA256": common.sha256_file(sharegpt) if Path(sharegpt).exists() else "unavailable",
            "字节数": Path(sharegpt).stat().st_size if Path(sharegpt).exists() else -1,
        },
        "到达模型": arrival_meta,
        "过滤规则": {
            "输入token区间": [lo, hi],
            "截断策略": "取最后一个 human 轮之前的上下文 + 该轮问题；超长则向前回退最多 4 个 human 轮",
            "去重": "按渲染后 prompt 的 sha256 去重",
            "随机种子": seed,
            "抽样": "候选全体用 random.Random(seed).sample 抽 1000 条，再按原始顺序排列",
            "过滤统计": stats,
        },
        "tokenizer": {
            "路径": tokenizer_path,
            "类": type(tokenizer).__name__,
            "chat_template": "apply_chat_template(tokenize=False, add_generation_prompt=True, enable_thinking=False)",
        },
        "token分布": {
            "p50": p50,
            "p95": p95,
            "min": toks[0],
            "max": toks[-1],
            "mean": round(sum(toks) / len(toks), 2),
        },
        "到达毫秒范围": [arrivals[0], arrivals[-1]],
        "输出限制": dict(common.OUTPUT_LIMIT),
        "缓存提示": "前缀token数=0, 复用=none（short_chat 无共享前缀）",
        "构建耗时秒": round(time.time() - t0, 1),
        "构建脚本": "bench/data/build_short_chat.py",
    }
    return {"records": records, "meta": meta, "out_path": out_path}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sharegpt", required=True)
    ap.add_argument("--burstgpt", default="")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta", default="")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--lo", type=int, default=64)
    ap.add_argument("--hi", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=20261101)
    ap.add_argument("--qps", type=float, default=20.0)
    ap.add_argument("--split", default="dev")
    a = ap.parse_args()

    res = build(
        sharegpt=a.sharegpt,
        burstgpt=a.burstgpt,
        tokenizer_path=a.tokenizer,
        out_path=a.out,
        n=a.n,
        lo=a.lo,
        hi=a.hi,
        seed=a.seed,
        qps=a.qps,
        split=a.split,
    )
    meta_path = a.meta or str(Path(a.out).parent / "DATA_META.json")
    common.merge_meta(meta_path, "short_chat", res["meta"])
    print(json.dumps(res["meta"], ensure_ascii=False, indent=2))
    print(f"[short_chat] 写盘 {res['out_path']}，{len(res['records'])} 条")


if __name__ == "__main__":
    main()