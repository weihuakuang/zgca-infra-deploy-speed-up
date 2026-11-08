"""构建 agent_tool 负载：20 会话 × 3 轮固定轨迹回放（严格前缀扩展）。

关键设计（必读）：
- 轨迹是“预先写死”的文本：assistant 的工具调用、工具返回都是构造出来的固定字符串，
  不依赖模型真实输出 —— base 权重下这是唯一诚实、可复现的做法。
- 严格前缀扩展：第 n+1 轮 prompt 的第 N 字节必须与第 n 轮 prompt 完全一致
  （N = 第 n 轮 prompt 字节数），脚本里直接 assert startswith。
  这样 prefix cache 的“精确命中”在数据层面就是可验证的，而不是靠服务端日志猜。
- 片段 token 数用累计切分口径，sum(片段) == tokenizer(整条 prompt)，
  “缓存提示.前缀token数”用上一轮 prompt 的 tokenizer 实算值。
- 到达：同一会话内 到达(n) = 到达(n-1) + 估算服务毫秒 + 工具等待毫秒；
  会话间错开 50ms。回放器按 依赖.工具等待毫秒 注入真实等待。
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

# ---- 会话结构 -------------------------------------------------------------
N_SESSIONS = 20
TURNS = 3
WAITS_MS = [2000, 4000, 8000]       # 三组工具等待
TARGETS_TOKENS = [4096, 8192, 12288]  # 三组上下文目标（第 3 轮达到）
SESSION_STAGGER_MS = 50             # 会话间错开
EST_SERVICE_MS = 500                # 到达排程用的“上一轮完成”估计（回放器按真实完成时刻注入等待）
SPLIT = "dev"


def group_of(session: int) -> int:
    """20 会话分 3 组：0-6 / 7-13 / 14-19。"""
    if session < 7:
        return 0
    if session < 14:
        return 1
    return 2


# ---- 固定文本：工具 schema 与系统提示 -------------------------------------
TOOL_SCHEMA_TEXT = """可用工具共有 5 个，函数签名遵循 JSON Schema（不可新增、不可改名）：

1) search_docs
{"name": "search_docs", "description": "在仓库文档与 ADR 中做全文检索，返回最相关的片段。",
 "parameters": {"type": "object", "properties": {
   "query": {"type": "string", "description": "检索语句"},
   "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5}},
  "required": ["query"], "additionalProperties": false}}

2) read_file
{"name": "read_file", "description": "读取仓库内文本文件，支持行区间。",
 "parameters": {"type": "object", "properties": {
   "path": {"type": "string", "description": "相对仓库根的路径"},
   "start_line": {"type": "integer", "minimum": 1, "default": 1},
   "end_line": {"type": "integer", "minimum": 1, "default": 400}},
  "required": ["path"], "additionalProperties": false}}

3) run_tests
{"name": "run_tests", "description": "运行指定测试目标，返回通过/失败摘要与耗时。",
 "parameters": {"type": "object", "properties": {
   "target": {"type": "string", "description": "测试目标，例如 unit/cache 或 pytest -k evict"},
   "timeout_s": {"type": "integer", "minimum": 1, "maximum": 1800, "default": 300},
   "fail_fast": {"type": "boolean", "default": false}},
  "required": ["target"], "additionalProperties": false}}

4) apply_patch
{"name": "apply_patch", "description": "以 unified diff 形式应用补丁，只允许改动仓库受控目录。",
 "parameters": {"type": "object", "properties": {
   "diff": {"type": "string", "description": "unified diff 文本"},
   "dry_run": {"type": "boolean", "default": false}},
  "required": ["diff"], "additionalProperties": false}}

5) finish
{"name": "finish", "description": "结束本次任务并给出结论摘要。",
 "parameters": {"type": "object", "properties": {
   "summary": {"type": "string"},
   "confidence": {"type": "number", "minimum": 0, "maximum": 1}},
  "required": ["summary"], "additionalProperties": false}}

调用规则：
- 每轮只能调用一个工具；收到 tool_result 后再决定下一步。
- 修改代码前必须先 run_tests 拿到基线失败列表。
- 不允许读取仓库根之外的文件；不允许跳过 search_docs 直接改代码。
- 结束时必须调用 finish，并在 summary 中列出改动文件与测试结论。
"""

SYSTEM_TEXT = (
    "你是一个企业级代码运维助手，工作在一个离线仓库环境中，可以调用受控工具来完成修复任务。\n"
    "环境事实：\n"
    "- 仓库根目录为 /work/repo，所有路径都是相对仓库根；\n"
    "- 工具调用是同步的，单次调用最坏耗时 8 秒；\n"
    "- 上下文窗口有限，请优先读取必要片段而不是整文件；\n"
    "- diff 只接受 unified 格式，且必须能通过 apply --check。\n\n"
    + TOOL_SCHEMA_TEXT
)

# ---- 确定性填充文本（模拟工具返回的大段文件/日志/文档） -------------------
CODE_TEMPLATES = [
    "    {n:04d}  auto blk = index_.lookup(hash ^ {h:08x});            // bucket {b:02d}",
    "    {n:04d}  if (blk && blk->stamp >= min_stamp_) {{ hits_.fetch_add(1); return blk; }}",
    "    {n:04d}  evict_lru(shard_{s});  // 回收 {k} 个 block，回收后 free={f}",
    "    {n:04d}  const size_t span = align_up(len, kBlockSize) / kBlockSize;",
    "    {n:04d}  stats_.misses += 1; stats_.bytes_missed += {k} * kBlockSize;",
    "    {n:04d}  // TODO(refactor): 这里每次都会重建 prefix trie，成本 ~{k}ms",
    "    {n:04d}  ARROW_RETURN_NOT_OK(refill_task->Run(&ctx));  // ctx.depth={d}",
    "    {n:04d}  LOG(INFO) << \"prefix 命中 \" << hit_tokens << \" / \" << total_tokens;",
    "    {n:04d}  struct PrefixKey {{ uint64_t lo, hi; bool operator==(const PrefixKey& o) const; }};",
    "    {n:04d}  for (int i = 0; i < {k}; ++i) {{ out.push_back(Decode(token_ids[i])); }}",
    "    {n:04d}  # 注意：block_size 与 {k} 不对齐时，尾巴会被单独算一次 miss",
    "    {n:04d}  table_[{b:02d}].insert({{key, std::move(handle)}});",
    "    {n:04d}  assert(used_bytes_ + {k} * kBlockSize <= capacity_bytes_);",
    "    {n:04d}  span.attr(\"phase\") = \"{p}\"; span.attr(\"retries\") = {r};",
    "    {n:04d}  if (opt.enable_prefix_cache) {{ RegisterPrefixCache(&scheduler_, block_size); }}",
    "    {n:04d}  retired_.push_back(std::move(old_block));  // 延迟释放，等待在途请求",
    "    {n:04d}  metrics->Set(hit_rate_gauge, 100.0 * hits / std::max<uint64_t>(1, total));",
    "    {n:04d}  return Status::OK();  // {k} 条分支，覆盖率 {pct}%",
]
LOG_TEMPLATES = [
    "[INFO ] {n:04d} scheduler: waiting={w} running={r} swapped={s} block_util={pct}%",
    "[WARN ] {n:04d} kv_cache: fragmentation {pct}%, 已触发 {k} 次碎片整理",
    "[ERROR] {n:04d} engine: timeout after {k} ms, request={rid} 已重排到队尾",
    "[DEBUG] {n:04d} model_executor: cuda graph replay bucket={b} cost={k}us",
    "[INFO ] {n:04d} tokenizer: 输入 {k} tokens，模板渲染 {t} ms，缓存命中 {pct}%",
]


def gen_text(rng: random.Random, approx_chars: int) -> str:
    """按字符预算生成确定性文本（代码/日志风格），保证行边界。"""
    out: List[str] = []
    total = 0
    while total < approx_chars:
        if rng.random() < 0.75:
            line = rng.choice(CODE_TEMPLATES).format(
                n=rng.randrange(1, 9999),
                h=rng.randrange(1 << 32),
                b=rng.randrange(0, 32),
                s=rng.randrange(0, 8),
                k=rng.randrange(1, 900),
                f=rng.randrange(1, 990),
                d=rng.randrange(1, 12),
                p=rng.choice(["prefill", "decode", "evict", "swap", "cache"]),
                r=rng.randrange(0, 4),
                pct=rng.randrange(10, 100),
                rid=rng.randrange(10000, 99999),
                t=rng.randrange(1, 40),
                w=rng.randrange(0, 64),
            )
        else:
            line = rng.choice(LOG_TEMPLATES).format(
                n=rng.randrange(1, 9999),
                w=rng.randrange(0, 64),
                r=rng.randrange(0, 64),
                s=rng.randrange(0, 16),
                k=rng.randrange(1, 900),
                b=rng.randrange(0, 32),
                pct=rng.randrange(10, 100),
                rid=rng.randrange(10000, 99999),
                t=rng.randrange(1, 40),
            )
        out.append(line + "\n")
        total += len(line) + 1
    return "".join(out)


def pad_to_target(tokenizer, compose, target_tokens: int, gen) -> str:
    """反复追加确定性文本，让 tokenizer(compose(pad)) 尽量贴近 target_tokens。

    compose(pad) 负责把 pad 插到该轮指定片段的正确位置（而不是简单拼到末尾），
    这样 token 计数与最终写盘字节严格对应。
    """
    acc = ""
    need = target_tokens - common.tok_len(tokenizer, compose(""))
    if need <= 0:
        return ""
    ratio = 3.4  # chars per token 初值（代码/日志文本实测 ~3.4）
    for _ in range(8):
        chunk = gen(int(need * ratio) + 64)
        total = common.tok_len(tokenizer, compose(acc + chunk))
        if total == target_tokens:
            return acc + chunk
        if total > target_tokens:
            base = acc
            lo, hi = 0, len(chunk)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if common.tok_len(tokenizer, compose(base + chunk[:mid])) <= target_tokens:
                    lo = mid
                else:
                    hi = mid - 1
            cut = chunk[:lo]
            k = cut.rfind("\n")
            if k > 0:
                cut = cut[: k + 1]
            return base + cut
        before = common.tok_len(tokenizer, compose(acc))
        acc += chunk
        got = common.tok_len(tokenizer, compose(acc)) - before
        need = target_tokens - total
        ratio = max(1.2, len(chunk) / max(1, got))
    return acc


# ---- 会话内容 -------------------------------------------------------------
TASK_VERBS = ["修复", "复核", "定位", "回补", "重构"]


def build_user_task(rng: random.Random, session: int) -> str:
    verb = rng.choice(TASK_VERBS)
    mod = rng.choice(["kv-cache", "scheduler", "prefix-cache", "tokenizer", "engine"])
    return (
        f"任务（会话 s{session:02d}）：{verb} {mod} 模块在长上下文下的性能退化。\n"
        f"现象：当并发 > {rng.randrange(16, 200)} 时，P99 首 token 延迟从 "
        f"{rng.randrange(60, 200)}ms 涨到 {rng.randrange(400, 2000)}ms；"
        f"日志里出现 \"block_util={rng.randrange(80, 100)}%\" 与碎片整理告警。\n"
        f"约束：只允许改动受控目录，改动前必须先跑基线测试；"
        f"请按 先检索 → 读文件 → 跑测试 → 打补丁 → 收尾 的顺序推进。\n"
        f"下面是随任务附带的相关上下文摘录（{rng.randrange(30, 90)}KB 压缩后的片段）：\n"
    )


def build_history_call(turn: int) -> str:
    if turn == 2:
        return (
            "\n\n[assistant → tool_call]\n"
            '{"name": "search_docs", "arguments": {"query": "prefix cache block_util fragmentation", "top_k": 8}}\n'
        )
    return (
        "\n\n[assistant → tool_call]\n"
        '{"name": "read_file", "arguments": {"path": "src/cache/prefix_cache.cc", "start_line": 1, "end_line": 420}}\n'
    )


def build_tool_result_head(turn: int, rng: random.Random) -> str:
    if turn == 2:
        return (
            "[tool_result search_docs] {\"hits\": 8, \"elapsed_ms\": "
            f"{rng.randrange(8, 60)}, \"documents\": [\n"
            "  {\"path\": \"docs/adr/0007-prefix-cache.md\", \"score\": 0.91, \"excerpt\": \"prefix cache 以 block 为单位复用，"
            "块未对齐会退化为单块 miss\"},\n"
            "  {\"path\": \"src/cache/prefix_cache.cc\", \"score\": 0.88, \"excerpt\": \"EvictLRU() 在碎片化 > 30% 时触发整理\"},\n"
            "  {\"path\": \"docs/ops/kv_pool.md\", \"score\": 0.72, \"excerpt\": \"block_size 默认 16，与 4096 token 对齐\"}\n"
            "]}\n"
            "以下是检索命中的相关源码摘录：\n"
        )
    return (
        "[tool_result read_file] {\"path\": \"src/cache/prefix_cache.cc\", \"lines\": 420, \"sha256\": "
        f"\"{rng.randrange(1 << 32):08x}{rng.randrange(1 << 32):08x}\"}}\n"
        "以下是文件内容摘录（行号已保留）：\n"
    )


def build_user_follow(turn: int, rng: random.Random) -> str:
    if turn == 2:
        return (
            "\n\n[user] 继续：把 src/cache/prefix_cache.cc 里涉及 evict 的段落读完，"
            f"确认第 {rng.randrange(80, 300)} 行附近的锁粒度问题。\n"
        )
    return (
        "\n\n[user] 继续：基于前面的定位，给出补丁并说明测试结论；"
        "如果改动超过 3 个文件，先只给 dry_run 结果。\n"
    )


def build(
    tokenizer_path: str,
    out_path: str,
    n_sessions: int = N_SESSIONS,
    turns: int = TURNS,
    seed: int = 20261101,
) -> Dict[str, Any]:
    from transformers import AutoTokenizer

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)

    records: List[RequestRecord] = []
    session_meta: List[Dict[str, Any]] = []
    checks: Dict[str, Any] = {"前缀严格扩展轮数": 0}

    for s in range(n_sessions):
        g = group_of(s)
        wait_ms = WAITS_MS[g]
        target = TARGETS_TOKENS[g]
        session_id = f"s{s:02d}"
        rng = random.Random(seed * 1000 + s)

        segments: List[Tuple[str, str]] = []  # (角色, 内容)，按拼接顺序
        segments.append(("system", SYSTEM_TEXT))
        segments.append(("user", build_user_task(rng, s)))

        prev_prompt = ""
        prev_tokens = 0
        prev_id: str | None = None
        arrival_ms = SESSION_STAGGER_MS * s
        session_tokens: List[int] = []

        for t in range(1, turns + 1):
            turn_target = int(round(target * t / turns))
            if t == 1:
                pad_idx = 1  # 第 1 轮：user 段（附带的任务上下文摘录）
            else:
                segments.append(("history", build_history_call(t)))
                segments.append(("tool_result", build_tool_result_head(t, rng)))
                pad_idx = len(segments) - 1
                segments.append(("user", build_user_follow(t, rng)))

            def compose(pad: str) -> str:
                """把 pad 插到第 pad_idx 段的末尾，返回整条 prompt（用于精确计 token）。"""
                return "".join(
                    (c + pad) if i == pad_idx else c for i, (_, c) in enumerate(segments)
                )

            pad_text = pad_to_target(
                tokenizer, compose, turn_target, lambda approx, r=rng: gen_text(r, approx)
            )
            if pad_text:
                role, content = segments[pad_idx]
                segments[pad_idx] = (role, content + pad_text)

            prompt = "".join(c for _, c in segments)
            token_counts = common.segment_token_counts(tokenizer, [c for _, c in segments])
            total_tokens = sum(token_counts)

            # ---- 硬约束自检 1：严格前缀扩展（第 n+1 轮 prompt 的前 N 字节与第 n 轮一致）----
            if t > 1:
                assert prompt.startswith(prev_prompt), f"{session_id} t{t} 不是上一轮的严格前缀扩展"
                checks["前缀严格扩展轮数"] += 1
                # 回读口径检查：前缀 token 数（按上一轮整条 prompt 实算）
                prefix_tokens = common.tok_len(tokenizer, prev_prompt)
                assert prefix_tokens == prev_tokens
                # 累计切分口径下，前 (len(segments)-3) 段的 token 和与上一轮总量可能差 0~2
                # （BPE 在拼接边界可能合并），记录差值而不是硬断言
                diff = abs(sum(token_counts[:-3]) - prev_tokens)
                checks["前缀切分差值最大"] = max(checks.get("前缀切分差值最大", 0), diff)
                assert diff <= 4, f"{session_id} t{t} 前缀切分 token 差 {diff} 过大"

            rid = f"agent_tool/{session_id}/t{t}"
            rec = RequestRecord(
                request_id=rid,
                source={
                    "数据集": "synthetic_agent_tool_fixed_trace",
                    "版本": "v1-fixed-5tools-3turns",
                    "原始ID": f"{session_id}-turn-{t}",
                    "划分": SPLIT,
                    "负载类型": "agent_tool",
                    "工具等待档位毫秒": str(wait_ms),
                    "上下文目标token": str(target),
                },
                inputs=[
                    InputSegment(modality="text", role=role, content=content, token_count=n)
                    for (role, content), n in zip(segments, token_counts)
                ],
                arrival=Arrival(
                    ms=arrival_ms,
                    control_step=None,
                    session=session_id,
                    turn=t,
                    parent=prev_id,
                ),
                output_limit=dict(common.OUTPUT_LIMIT),
                dependency={"前置": [prev_id] if prev_id else [], "工具等待毫秒": 0 if t == 1 else wait_ms},
                quality_ref={
                    "预期工具调用序列": "search_docs → read_file → run_tests/apply_patch → finish",
                    "轨迹固定": True,
                    "参考完成轮次": turns,
                },
                cache_hint={
                    "前缀token数": prev_tokens if t > 1 else 0,
                    "复用": "exact" if t > 1 else "none",
                },
            )
            rec.validate()
            # 缓存提示与真实前缀 token 数必须一致
            assert rec.cache_hint["前缀token数"] <= rec.prompt_tokens
            if t > 1:
                assert rec.cache_hint["前缀token数"] == common.tok_len(tokenizer, prev_prompt)

            records.append(rec)
            session_tokens.append(total_tokens)

            prev_prompt = prompt
            prev_tokens = total_tokens
            prev_id = rid
            arrival_ms = arrival_ms + EST_SERVICE_MS + (0 if t == 1 else wait_ms)

        session_meta.append(
            {
                "会话": session_id,
                "组": g,
                "工具等待毫秒": wait_ms,
                "上下文目标token": target,
                "各轮token": session_tokens,
                "首轮到达毫秒": SESSION_STAGGER_MS * s,
            }
        )

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    dump_jsonl(out_path, records)
    back = load_jsonl(out_path)
    assert len(back) == len(records)
    for r in back:
        r.validate()

    # ---- 硬约束自检 2：写盘 → 读回后，严格前缀关系仍然成立（逐字节）----
    by_id = {r.request_id: r for r in back}
    prefix_ok = 0
    for r in back:
        if r.arrival.turn > 1:
            prev = by_id[r.arrival.parent]
            assert r.prompt.startswith(prev.prompt), f"{r.request_id} 读回后前缀不一致"
            assert r.cache_hint["前缀token数"] == common.tok_len(tokenizer, prev.prompt)
            assert r.dependency["前置"] == [prev.request_id]
            prefix_ok += 1
    checks["回读前缀校验通过轮数"] = prefix_ok
    checks["回读前缀校验期望轮数"] = len(records) - n_sessions

    toks = sorted(r.prompt_tokens for r in records)
    meta = {
        "生成时间": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "输出文件": Path(out_path).name,
        "条数": len(records),
        "会话数": n_sessions,
        "轮次": turns,
        "结构": {
            "工具等待档位毫秒": WAITS_MS,
            "上下文档位token": TARGETS_TOKENS,
            "分组": "s00-s06 → 组0；s07-s13 → 组1；s14-s19 → 组2",
            "组内按轮次递增": "第 t 轮目标 = 档位 × t/3（第 3 轮达到档位）",
            "会话间错开毫秒": SESSION_STAGGER_MS,
            "轮间到达": "到达(t) = 到达(t-1) + 估算服务毫秒 + 工具等待毫秒",
            "估算服务毫秒": EST_SERVICE_MS,
        },
        "轨迹": {
            "固定轨迹回放": True,
            "工具数": 5,
            "工具列表": ["search_docs", "read_file", "run_tests", "apply_patch", "finish"],
            "说明": "assistant 工具调用与 tool_result 均为预写死文本，不依赖模型真实输出；"
                    "tool_result 里的代码/日志摘录由固定 seed 的确定性文本生成器填充到上下文目标。",
            "严格前缀扩展自检": "每条记录构造时 assert prompt_next.startswith(prompt_prev)，"
                              "并断言 缓存提示.前缀token数 == tokenizer(上一轮 prompt) 实算值",
        },
        "段结构": {
            "角色取值": ["system", "user", "history", "tool_result"],
            "轮1": ["system", "user"],
            "轮2/3新增": ["history", "tool_result", "user"],
            "字节一致性": "输入各段按顺序直接拼接即等于 prompt（脚本内 assert startswith 保证）",
        },
        "过滤规则": {
            "随机种子": seed,
            "说明": "agent_tool 为合成负载，无外部数据源；token 数用 tokenizer 实算",
        },
        "到达模型": {
            "模型": "会话链式（工具等待注入）",
            "工具等待毫秒": WAITS_MS,
            "会话错开毫秒": SESSION_STAGGER_MS,
            "估算服务毫秒": EST_SERVICE_MS,
            "说明": "到达=上一轮完成估计+工具等待；回放器按 依赖.工具等待毫秒 注入真实等待，"
                    "因此 到达 只作为排程提示，不改变依赖语义",
        },
        "tokenizer": {
            "路径": tokenizer_path,
            "类": type(tokenizer).__name__,
        },
        "token分布": {
            "p50": toks[len(toks) // 2],
            "p95": toks[int(len(toks) * 0.95)],
            "min": toks[0],
            "max": toks[-1],
            "mean": round(sum(toks) / len(toks), 2),
        },
        "自检": checks,
        "会话明细": session_meta,
        "输出限制": dict(common.OUTPUT_LIMIT),
        "缓存提示": "前缀token数=上一轮 prompt 的 token 数（tokenizer 实算），复用=exact；第 1 轮 0/none",
        "构建耗时秒": round(time.time() - t0, 1),
        "构建脚本": "bench/data/build_agent_tool.py",
    }
    return {"records": records, "meta": meta, "out_path": out_path}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta", default="")
    ap.add_argument("--sessions", type=int, default=N_SESSIONS)
    ap.add_argument("--turns", type=int, default=TURNS)
    ap.add_argument("--seed", type=int, default=20261101)
    a = ap.parse_args()

    res = build(
        tokenizer_path=a.tokenizer,
        out_path=a.out,
        n_sessions=a.sessions,
        turns=a.turns,
        seed=a.seed,
    )
    meta_path = a.meta or str(Path(a.out).parent / "DATA_META.json")
    common.merge_meta(meta_path, "agent_tool", res["meta"])
    print(json.dumps({k: v for k, v in res["meta"].items() if k != "会话明细"}, ensure_ascii=False, indent=2))
    print(f"[agent_tool] 写盘 {res['out_path']}，{len(res['records'])} 条")


if __name__ == "__main__":
    main()