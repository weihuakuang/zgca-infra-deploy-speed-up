#!/usr/bin/env python3
"""只读启动器：把 MiddlewarePolicy（JSON）翻译成 vLLM serve argv 并启动。

- 本文件属只读区，三类方法不得修改；
- 可改的只有 configs/engine/*.json 与 engine/middleware/**（policy.py 除外）。

用法：
  python3 -m engine.runtime.launch --config configs/engine/baseline_short_chat.json \
      --port 8000 --gpu 0 [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from engine.middleware.policy import MiddlewarePolicy  # noqa: E402


def build_argv(policy: MiddlewarePolicy, model: str, port: int, vllm_bin: str) -> list:
    return [vllm_bin, "serve", model,
            "--served-model-name", "qwen3-8b",
            "--host", "127.0.0.1", "--port", str(port),
            "--dtype", "bfloat16", "--tensor-parallel-size", "1",
            "--enable-chunked-prefill"] + policy.to_cli_args()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="configs/engine/*.json")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--model", default=os.environ.get("ZGCA_MODEL", ""))
    ap.add_argument("--vllm-bin", default=os.environ.get("ZGCA_VLLM_BIN", "vllm"))
    ap.add_argument("--root", default=os.environ.get("ZGCA_ROOT", ""))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    policy = MiddlewarePolicy.from_json(json.loads(Path(args.config).read_text(encoding="utf-8")))
    policy.validate()
    if not args.model:
        print("[fail] 需要 --model 或 ZGCA_MODEL", file=sys.stderr)
        return 2
    vllm_bin = str(Path(args.vllm_bin) / "vllm") if os.path.isdir(args.vllm_bin) else args.vllm_bin
    argv = build_argv(policy, args.model, args.port, vllm_bin)
    print("[argv] " + " ".join(argv))
    if args.dry_run:
        return 0

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    root = Path(args.root) if args.root else None
    log_path = Path("/tmp") / f"engine_{args.port}.log"
    if root:
        for key, sub in (("VLLM_CACHE_ROOT", "cache/vllm"), ("TRITON_CACHE_DIR", "cache/triton"),
                         ("TORCHINDUCTOR_CACHE_DIR", "cache/inductor"), ("TMPDIR", "tmp")):
            env.setdefault(key, str(root / sub))
        (root / "results").mkdir(parents=True, exist_ok=True)
        log_path = root / "results" / f"engine_{args.port}.log"
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(argv, stdout=lf, stderr=subprocess.STDOUT,
                                env=env, start_new_session=True)
    print(f"[started] pid={proc.pid} log={log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())