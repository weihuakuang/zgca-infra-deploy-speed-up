"""Strict lossless runner: 用 VLLM_BATCH_INVARIANT=1 逐 token 比对 baseline 与候选。

流程：
1. 起 reference 服务（VLLM_BATCH_INVARIANT=1 + baseline policy）；
2. 顺序发送固定 prompt 集合，收集 `return_token_ids` 的生成 token ids；
3. 停服务；起 candidate 服务（同一 env + candidate policy）；
4. 发送同一 prompt 集合，收集 token ids；
5. 逐 token 比较，写 JSON 报告。

注意：这是“batch-invariant 参考 + 单请求顺序采集”，不是生产时延测量；
服务启动/停止成本高，只用于无损门禁，不用于性能结论。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from autotune import config
from autotune.runtime_guard import no_bytecode_env

PROMPTS: Tuple[str, ...] = (
    "Hello, who are you?",
    "The capital of France is",
    "def add(a, b):\n    return",
    "Q: 1+1=? A:",
    "Write a haiku about the sea.",
    "Explain KV cache in one sentence.",
    'Return JSON: {"ok": true}',
    "2 + 2 =",
)

DEFAULT_REF_PORT = 8012
DEFAULT_CAND_PORT = 8013
DEFAULT_MAX_TOKENS = 8
DEFAULT_READY_TIMEOUT = 300.0
DEFAULT_TEARDOWN_GRACE = 10.0


# ---------------------------------------------------------------------------
# 纯比较
# ---------------------------------------------------------------------------
def load_trace_prompts(trace: str, limit: int = 120,
                       rows: Optional[Sequence[int]] = None) -> List[str]:
    """从统一 trace 读取 prompt；rows 给定时只取这些 0-based 下标。"""
    from bench.records.schema import load_jsonl

    records = load_jsonl(trace)
    if not records:
        raise ValueError(f"trace 为空: {trace}")
    if rows is not None:
        indices = [int(i) for i in rows]
        if not indices:
            raise ValueError("rows 不能为空")
        for i in indices:
            if i < 0 or i >= len(records):
                raise IndexError(f"row 越界: {i} (trace 共 {len(records)} 条)")
        prompts = [records[i].prompt for i in indices]
    else:
        n = max(1, int(limit))
        prompts = [r.prompt for r in records[:n]]
    if not prompts:
        raise ValueError(f"trace 没有可用 prompt: {trace}")
    return prompts


def compare_token_ids(reference: Sequence[int], candidate: Sequence[int]) -> Dict[str, Any]:
    """逐 token 比较；返回 status/diffs/first_diff 等。"""
    ref = [int(x) for x in reference]
    cand = [int(x) for x in candidate]
    n = max(len(ref), len(cand))
    diffs = [
        i for i in range(n)
        if i >= len(ref) or i >= len(cand) or ref[i] != cand[i]
    ]
    return {
        "status": "pass" if not diffs else "fail",
        "n": n,
        "mismatches": len(diffs),
        "diffs": diffs,
        "first_diff": diffs[0] if diffs else None,
        "reference_len": len(ref),
        "candidate_len": len(cand),
    }


# ---------------------------------------------------------------------------
# 服务生命周期
# ---------------------------------------------------------------------------
def _wait_ready(port: int, timeout_s: float) -> Tuple[bool, str]:
    deadline = time.monotonic() + max(1.0, timeout_s)
    url = f"http://127.0.0.1:{port}/v1/models"
    last = ""
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    body = resp.read().decode("utf-8")
                    if config.MODEL_NAME in body:
                        return True, body[:300]
                    last = body[:300]
        except (urllib.error.URLError, OSError, ValueError) as exc:
            last = str(exc)
        time.sleep(2.0)
    return False, last or "ready timeout"


def _start_server(
    policy_path: str,
    port: int,
    gpu: int,
    model: str,
    vllm_bin: str,
    root: str,
    log_path: Path,
) -> int:
    """通过 engine.runtime.launch 起服务；VLLM_BATCH_INVARIANT=1 由 env 注入。"""
    env = no_bytecode_env()
    env["VLLM_BATCH_INVARIANT"] = "1"
    cmd = [
        sys.executable, "-m", "engine.runtime.launch",
        "--config", str(policy_path),
        "--port", str(port),
        "--gpu", str(gpu),
        "--model", model,
        "--vllm-bin", vllm_bin,
        "--root", root,
    ]
    proc = subprocess.run(
        cmd, cwd=str(config.ROOT), capture_output=True, text=True,
        timeout=120, env=env,
    )
    output = (proc.stdout or "") + (proc.stderr or "")
    log_path.write_text(output + "\n", encoding="utf-8")
    match = re.search(r"pid=(\d+)", output)
    if proc.returncode != 0 or not match:
        raise RuntimeError(f"launch failed rc={proc.returncode}: {output[-800:]}")
    return int(match.group(1))


def _wait_gpu_release(gpu: int, timeout_s: float = 90.0) -> None:
    """等 GPU 显存回落到可启动下一服务的水平，避免 reference/candidate 重叠 OOM。"""
    from autotune.runtime_guard import gpu_memory_used_mib

    deadline = time.monotonic() + max(1.0, timeout_s)
    while time.monotonic() < deadline:
        used = gpu_memory_used_mib(gpu)
        if used is None or used <= 5 * 1024:
            return
        time.sleep(2.0)


def _stop_server(pid: int, grace_s: float = DEFAULT_TEARDOWN_GRACE) -> None:
    for sig, wait_s in ((signal.SIGTERM, grace_s), (signal.SIGKILL, 5.0)):
        try:
            os.killpg(pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError, OSError):
                return
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            except PermissionError:
                break
            time.sleep(0.2)


# ---------------------------------------------------------------------------
# 输出采集
# ---------------------------------------------------------------------------
def _chat_once(port: int, prompt: str, max_tokens: int, timeout_s: float) -> Dict[str, Any]:
    payload = {
        "model": config.MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 1,
        "ignore_eos": True,
        "return_token_ids": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    choices = body.get("choices") or []
    if not choices:
        return {"text": "", "token_ids": [], "response": body}
    choice = choices[0]
    message = choice.get("message") or {}
    text = str(message.get("content") or "")
    token_ids = choice.get("token_ids")
    if token_ids is None:
        token_ids = message.get("token_ids")
    if token_ids is None:
        # 兼容 output_token_ids 之类的实现
        token_ids = choice.get("output_token_ids") or []
    return {"text": text, "token_ids": [int(x) for x in token_ids], "response": body}


def collect(port: int, prompts: Sequence[str], max_tokens: int, timeout_s: float) -> List[Dict[str, Any]]:
    return [_chat_once(port, prompt, max_tokens, timeout_s) for prompt in prompts]


def run_side(
    policy_path: str,
    port: int,
    gpu: int,
    model: str,
    vllm_bin: str,
    root: str,
    out_dir: Path,
    prompts: Sequence[str],
    max_tokens: int,
    ready_timeout: float,
    request_timeout: float,
) -> List[Dict[str, Any]]:
    log_path = out_dir / f"launch_{port}.log"
    pid = _start_server(policy_path, port, gpu, model, vllm_bin, root, log_path)
    try:
        ok, detail = _wait_ready(port, ready_timeout)
        if not ok:
            raise RuntimeError(f"server {port} not ready: {detail}")
        return collect(port, prompts, max_tokens, request_timeout)
    finally:
        _stop_server(pid)
        _wait_gpu_release(gpu)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="autotune.strict_lossless")
    p.add_argument("--reference-policy", required=True)
    p.add_argument("--candidate-policy", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--gpu", type=int, default=config.DEFAULT_GPU)
    p.add_argument("--ref-port", type=int, default=DEFAULT_REF_PORT)
    p.add_argument("--cand-port", type=int, default=DEFAULT_CAND_PORT)
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--trace", default="", help="空 = 使用 8 条固定 prompt；非空 = 从 trace 读 prompt")
    p.add_argument("--limit", type=int, default=120)
    p.add_argument("--rows", default="", help="逗号分隔的 0-based trace 行号；空 = 用前 limit 条")
    p.add_argument("--ready-timeout", type=float, default=DEFAULT_READY_TIMEOUT)
    p.add_argument("--request-timeout", type=float, default=120.0)
    p.add_argument("--model", default=os.environ.get("ZGCA_MODEL", ""))
    p.add_argument("--vllm-bin", default=os.environ.get("ZGCA_VLLM_BIN", ""))
    p.add_argument("--root", default=os.environ.get("ZGCA_ROOT", ""))
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    work = out.parent / (out.stem + "_artifacts")
    work.mkdir(parents=True, exist_ok=True)

    model = args.model or config.MODEL_NAME
    vllm_bin = args.vllm_bin or "vllm"
    root = args.root or str(config.ROOT)

    started = time.monotonic()
    selected_rows = [int(x) for x in str(args.rows).split(",") if x.strip()] if args.rows else None
    prompts = (
        load_trace_prompts(args.trace, args.limit, rows=selected_rows)
        if args.trace else list(PROMPTS)
    )
    reference = run_side(
        args.reference_policy, args.ref_port, args.gpu, model, vllm_bin, root,
        work, prompts, args.max_tokens, args.ready_timeout, args.request_timeout,
    )
    candidate = run_side(
        args.candidate_policy, args.cand_port, args.gpu, model, vllm_bin, root,
        work, prompts, args.max_tokens, args.ready_timeout, args.request_timeout,
    )

    rows = []
    all_pass = True
    for prompt, ref, cand in zip(prompts, reference, candidate):
        if not ref["token_ids"] or not cand["token_ids"]:
            cmp = {
                "status": "fail",
                "n": 0,
                "mismatches": 0,
                "diffs": [],
                "first_diff": None,
                "reference_len": len(ref["token_ids"]),
                "candidate_len": len(cand["token_ids"]),
                "detail": "token_ids missing from response; strict gate cannot pass",
            }
        else:
            cmp = compare_token_ids(ref["token_ids"], cand["token_ids"])
        text_equal = ref["text"] == cand["text"]
        row = {
            "prompt": prompt,
            "reference_text": ref["text"],
            "candidate_text": cand["text"],
            "text_equal": text_equal,
            "token_ids": cmp,
        }
        rows.append(row)
        all_pass = all_pass and cmp["status"] == "pass" and text_equal

    payload = {
        "status": "pass" if all_pass else "fail",
        "mode": "strict_batch_invariant",
        "workload": "strict_prompts",
        "max_tokens": args.max_tokens,
        "trace": args.trace or "fixed_prompts",
        "limit": args.limit if args.trace else len(PROMPTS),
        "rows": selected_rows,
        "prompts": prompts,
        "reference_policy": str(args.reference_policy),
        "candidate_policy": str(args.candidate_policy),
        "rows": rows,
        "elapsed_s": round(time.monotonic() - started, 1),
        "note": "VLLM_BATCH_INVARIANT=1, single-request sequential collection; "
                "token ids compare exactly, text must match too.",
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[{'PASS' if all_pass else 'FAIL'}] strict lossless -> {out}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
