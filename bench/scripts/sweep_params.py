#!/usr/bin/env python3
"""参数扫参驱动：重启服务 → 等就绪 → 跑基线 → 关服务，逐配置收集。

示例（54153 上，GPU0/8000 扫 block-size）：
  $ZGCA_VLLM_PY -m bench.scripts.sweep_params \
    --model $ZGCA_MODEL --vllm-bin $ZGCA_VLLM_BIN/vllm --port 8000 --gpu 0 \
    --trace $ZGCA_ROOT/data/short_chat_1000.jsonl \
    --grid "block_size=16,32,64,128" \
    --base-args "--dtype bfloat16 --tensor-parallel-size 1 --max-model-len 8192 \
                  --max-num-seqs 64 --max-num-batched-tokens 8192 --block-size 16 \
                  --enable-prefix-caching --enable-chunked-prefill \
                  --gpu-memory-utilization 0.85" \
    --concurrency 64 --repeat 3 --label-prefix block \
    --out-dir $ZGCA_ROOT/results/sweep_20261108/block \
    --url http://127.0.0.1:8000

注意：会先停掉目标端口上现有的 vLLM；结束后不自动恢复默认服务。
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List

import psutil

FLAG = {
    "block_size": "--block-size",
    "max_num_seqs": "--max-num-seqs",
    "max_num_batched_tokens": "--max-num-batched-tokens",
    "gpu_memory_utilization": "--gpu-memory-utilization",
    "max_model_len": "--max-model-len",
}


def log(msg: str) -> None:
    print(f"[sweep] {msg}", flush=True)


def pids_on_port(port: int) -> List[int]:
    out = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmd = " ".join(p.info["cmdline"] or [])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        # 只匹配真正的 vllm serve 进程；排除本脚本自身（命令行里也含 vllm/--port）
        if p.info["pid"] == os.getpid():
            continue
        if "vllm" in cmd and " serve" in cmd and f"--port {port}" in cmd:
            out.append(p.info["pid"])
    return out


def stop_port(port: int, timeout: float = 60.0) -> None:
    pids = pids_on_port(port)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not pids_on_port(port):
            return
        time.sleep(1)
    for pid in pids_on_port(port):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    time.sleep(2)


def ready(url: str, timeout: float = 360.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/v1/models", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(3)
    return False


def replace_flag(args: List[str], flag: str, value: str) -> List[str]:
    out, i = [], 0
    while i < len(args):
        if args[i] == flag:
            i += 2
            continue
        out.append(args[i])
        i += 1
    return out + [flag, value]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--vllm-bin", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--grid", required=True, help="如 block_size=16,32,64,128")
    ap.add_argument("--base-args", required=True)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--label-prefix", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ready-timeout", type=float, default=360.0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    key, values = args.grid.split("=", 1)
    key = key.strip()
    flag = FLAG.get(key)
    if not flag:
        log(f"未知参数 {key}")
        return 2
    values = [v.strip() for v in values.split(",") if v.strip()]
    base = shlex.split(args.base_args)

    log(f"先停掉 {args.port} 上现有 vLLM")
    stop_port(args.port)

    summaries = []
    for v in values:
        label = f"{args.label_prefix}_{key}{v}"
        serve_log = log_dir / f"serve_{label}.log"
        cmd = [args.vllm_bin, "serve", args.model,
               "--served-model-name", "qwen3-8b",
               "--host", "127.0.0.1", "--port", str(args.port)]
        cmd += replace_flag(base, flag, v)
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        log(f"启动 {label}: {' '.join(cmd[-4:])}")
        with open(serve_log, "w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                    start_new_session=True, env=env)
        t0 = time.time()
        if not ready(args.url, args.ready_timeout):
            log(f"{label} 启动失败，见 {serve_log}")
            stop_port(args.port)
            continue
        log(f"{label} 就绪，耗时 {time.time()-t0:.0f}s")

        run_dir = out_dir / label
        run_dir.mkdir(parents=True, exist_ok=True)
        run_cmd = [sys.executable, "-m", "bench.scripts.run_baseline",
                   "--trace", args.trace, "--mode", "closed",
                   "--concurrency", str(args.concurrency),
                   "--repeat", str(args.repeat), "--no-warmup-trace",
                   "--warmup", "8",
                   "--label", label, "--out-dir", str(run_dir),
                   "--url", args.url]
        log(f"跑 {label}")
        subprocess.run(run_cmd, check=False)
        summary_path = run_dir / f"{label}_summary.json"
        if summary_path.exists():
            s = json.loads(summary_path.read_text(encoding="utf-8"))
            s["_config"] = {key: v}
            summaries.append(s)
        stop_port(args.port)
        time.sleep(3)

    # 汇总
    rows = []
    for s in summaries:
        rows.append({
            "配置": s.get("_config"),
            "请求/s": s.get("请求吞吐_rps"),
            "输出tok/s": s.get("输出token吞吐_tps"),
            "TTFT_p50": s.get("首token_ms", {}).get("p50"),
            "TTFT_p99": s.get("首token_ms", {}).get("p99"),
            "E2E_p50": s.get("完成_ms", {}).get("p50"),
            "E2E_p99": s.get("完成_ms", {}).get("p99"),
            "ITL均值": s.get("ITL均值_中位"),
            "显存峰值": s.get("显存峰值_GB"),
        })
    summary = {"grid": args.grid, "concurrency": args.concurrency,
               "repeat": args.repeat, "rows": rows}
    (out_dir / "sweep_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    log(f"完成，汇总在 {out_dir/'sweep_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())