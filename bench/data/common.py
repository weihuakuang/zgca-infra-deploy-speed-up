"""构建请求数据用的公共工具。

设计要点：
- 所有随机性走显式 seed，同一份输入 + 同一个 seed 必须得到逐字节相同的数据；
- 到达时刻统一是“相对 run 起点的毫秒整数”；
- token 数一律用 $ZGCA_MODEL 的 tokenizer 实算（不估），片段 token 数使用
  “累计切分”口径：sum(counts[:k]) == len(tokenizer("".join(segs[:k])).input_ids)，
  这样 sum(片段 token 数) 与整条 prompt 的 token 数严格相等。
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# 统一的输出限制（两类负载共用；基线固定：贪心 + 固定输出长度）
OUTPUT_LIMIT: Dict[str, Any] = {
    "最大新token": 128,
    "停止串": [],
    "温度": 0.0,
    "贪心": True,
    "截止毫秒": 60000,
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def tok_len(tokenizer, text: str) -> int:
    """token 数 = tokenizer(prompt).input_ids 长度（口径与 task 规格一致）。"""
    return len(tokenizer(text).input_ids)


def render_chat(tokenizer, messages: Sequence[Dict[str, str]]) -> str:
    """用 Qwen3 chat template 渲染成最终 prompt 字符串（不 tokenize）。"""
    kwargs = dict(
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    try:
        return tokenizer.apply_chat_template(list(messages), **kwargs)
    except TypeError:  # 某些 tokenizer 版本没有 enable_thinking 关键字
        kwargs.pop("enable_thinking")
        return tokenizer.apply_chat_template(list(messages), **kwargs)


def segment_token_counts(tokenizer, segments: Sequence[str]) -> List[int]:
    """按累计切分给出每个片段的 token 数（和 == 整条 prompt 的 token 数）。"""
    counts: List[int] = []
    acc = ""
    prev = 0
    for seg in segments:
        acc += seg
        n = tok_len(tokenizer, acc)
        counts.append(n - prev)
        prev = n
    return counts


# --------------------------------------------------------------------------
# 到达模型
# --------------------------------------------------------------------------
def arrival_stats(ms: List[int]) -> Dict[str, Any]:
    """到达序列的统计口径（供 DATA_META 使用；不要用 sum/len 冒充平均间隔）。"""
    gaps = sorted(ms[i + 1] - ms[i] for i in range(len(ms) - 1))
    n = len(gaps)
    span = ms[-1] - ms[0]
    mean_gap = sum(gaps) / n if n else 0.0
    var = sum((g - mean_gap) ** 2 for g in gaps) / n if n else 0.0
    cv = (var ** 0.5 / mean_gap) if mean_gap else 0.0
    per_sec: Dict[int, int] = {}
    for v in ms:
        per_sec[v // 1000] = per_sec.get(v // 1000, 0) + 1
    counts = sorted(per_sec.values())
    return {
        "条数": len(ms),
        "到达跨度毫秒": span,
        "平均间隔毫秒": round(mean_gap, 3),
        "间隔最小毫秒": gaps[0] if n else 0,
        "间隔p50毫秒": gaps[n // 2] if n else 0,
        "间隔p95毫秒": gaps[int(n * 0.95)] if n else 0,
        "间隔最大毫秒": gaps[-1] if n else 0,
        "间隔变异系数CV": round(cv, 3),
        "回放每秒请求数": {
            "均值": round(len(ms) / (span / 1000.0), 2) if span else 0,
            "最大": counts[-1] if counts else 0,
            "p95": counts[int(len(counts) * 0.95)] if counts else 0,
            "有请求的秒数": len(counts),
        },
    }


def burstgpt_arrivals(
    csv_path: str,
    n: int,
    qps: float,
    seed: int,
    log_type: str = "API log",
    min_span_s: float = 30.0,
    max_span_s: float = 900.0,
    attempts: int = 40,
) -> Tuple[List[int], Dict[str, Any]]:
    """用 BurstGPT 真实时间戳生成 bursty 到达序列（毫秒，相对 run 起点）。

    做法：
    1. 取 BurstGPT_1.csv 中 Log Type == log_type 的行，按 Timestamp（秒）排序；
    2. 用 seed 抽一个长度为 n 的连续窗口（窗口原始时长需落在 [min_span_s, max_span_s]，
       否则换一个窗口，最多 attempts 次）；
    3. 时间轴线性缩放到 n/qps 秒（目标 QPS）；秒级的“每秒请求数”形状原样保留，
       秒内用 seed 均匀抖动展开（避免把秒级轨迹压成同一毫秒的硬并发）。
    """
    rows: List[int] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        idx_ts = header.index("Timestamp")
        idx_type = header.index("Log Type")
        for line in f:
            parts = line.rstrip("\n").split(",")
            if len(parts) <= max(idx_ts, idx_type):
                continue
            if parts[idx_type] != log_type:
                continue
            try:
                rows.append(int(parts[idx_ts]))
            except ValueError:
                continue
    if len(rows) < n:
        raise RuntimeError(f"BurstGPT 行数不足: {len(rows)} < {n}")
    rows.sort()

    rng = random.Random(seed)
    chosen = None
    for _ in range(attempts):
        start = rng.randrange(0, len(rows) - n)
        window = rows[start:start + n]
        span = window[-1] - window[0]
        if min_span_s <= span <= max_span_s:
            chosen = (start, window, span)
            break
    if chosen is None:
        # 兜底：取最接近目标窗口跨度的一个
        start = rng.randrange(0, len(rows) - n)
        window = rows[start:start + n]
        span = max(window[-1] - window[0], 1)
        chosen = (start, window, span)
    start, window, span = chosen

    replay_ms = n / qps * 1000.0
    scale_ms_per_s = replay_ms / span  # 原始 1 秒 → 回放多少毫秒

    base = window[0]
    buckets: Dict[int, int] = {}
    for ts in window:
        buckets[ts - base] = buckets.get(ts - base, 0) + 1

    arrivals: List[float] = []
    for off in sorted(buckets):
        k = buckets[off]
        sec_start = off * scale_ms_per_s
        jitter = sorted(rng.random() for _ in range(k))
        for u in jitter:
            arrivals.append(sec_start + u * scale_ms_per_s)

    ms: List[int] = []
    last = -1
    for a in arrivals:
        v = int(round(a))
        if v <= last:
            v = last + 1
        ms.append(v)
        last = v
    # 对齐到 0 起点
    first = ms[0]
    ms = [v - first for v in ms]

    meta = {
        "模型": "BurstGPT 真实时间戳 + 秒级线性缩放 + 秒内均匀抖动",
        "来源CSV": Path(csv_path).name,
        "日志类型": log_type,
        "窗口起始行": start,
        "窗口原始时长秒": span,
        "回放时长毫秒": round(replay_ms, 3),
        "目标QPS": qps,
        "首请求到达毫秒": ms[0],
        "末请求到达毫秒": ms[-1],
        "抖动种子": seed,
        "到达序列SHA256": sha256_text(",".join(str(v) for v in ms)),
        "兜底方案": "lognormal(μ=ln(1/QPS), σ=1.0) 若 CSV 不可用",
        "统计": arrival_stats(ms),
    }
    return ms, meta


def lognormal_arrivals(n: int, qps: float, sigma: float, seed: int) -> Tuple[List[int], Dict[str, Any]]:
    """兜底：对数正态突发到达（均间隔 = 1/QPS，σ 控制突发度）。"""
    rng = random.Random(seed)
    mean_gap_ms = 1000.0 / qps
    import math

    # 使 E[gap] ≈ mean_gap_ms：log_mu = ln(mean) - σ²/2
    log_mu = math.log(mean_gap_ms) - 0.5 * sigma ** 2
    ms: List[int] = [0]
    for _ in range(n - 1):
        ms.append(ms[-1] + max(1, int(round(rng.lognormvariate(log_mu, sigma)))))
    meta = {
        "模型": "lognormal",
        "目标QPS": qps,
        "对数正态sigma": sigma,
        "种子": seed,
        "到达序列SHA256": sha256_text(",".join(str(v) for v in ms)),
    }
    return ms, meta


# --------------------------------------------------------------------------
# DATA_META 合并
# --------------------------------------------------------------------------
def merge_meta(path: str, key: str, value: Dict[str, Any]) -> Dict[str, Any]:
    p = Path(path)
    meta: Dict[str, Any] = {}
    if p.exists():
        meta = json.loads(p.read_text(encoding="utf-8"))
    meta[key] = value
    meta.setdefault("生成时间", value.get("生成时间", ""))
    p.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


def dumps_line(obj: Dict[str, Any]) -> str:
    return json.dumps(obj, ensure_ascii=False)