#!/usr/bin/env python3
"""冻结 manifest：把一次基线运行的「环境 + 输入 + 引擎」全部钉死。

用法（54153 上）：
  $ZGCA_VLLM_PY -m bench.scripts.freeze_manifest \
    --root /vepfs-mlp2/xts001/400119/zgca-deploy-bench \
    --out /vepfs-mlp2/xts001/400119/zgca-deploy-bench/results/manifest_$(date +%Y%m%d).json \
    --repo-commit <git sha>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path


def sha256_file(path: str, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def cmd(argv) -> str:
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"<error: {e}>"


def running_servers() -> list:
    out = []
    proc = Path("/proc")
    for p in proc.iterdir():
        if not p.name.isdigit():
            continue
        try:
            raw = (p / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "ignore").strip()
        except OSError:
            continue
        if "vllm serve" in raw:
            out.append({"pid": int(p.name), "cmdline": raw})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo-commit", default="unknown")
    args = ap.parse_args()
    root = Path(args.root)

    manifest = {
        "生成时间": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "仓库提交": args.repo_commit,
        "引擎": {
            "vllm": cmd([os.environ.get("ZGCA_VLLM_BIN", "") + "/vllm", "--version"]).splitlines()[-1]
            if os.environ.get("ZGCA_VLLM_BIN")
            else "unknown",
            "python": cmd([os.environ.get("ZGCA_VLLM_PY", "python3"), "-V"]),
            "torch": cmd([
                os.environ.get("ZGCA_VLLM_PY", "python3"), "-c",
                "import torch;print(torch.__version__)",
            ]),
        },
        "硬件": {
            "hostname": os.uname().nodename,
            "gpu": cmd(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]),
        },
        "服务进程": running_servers(),
        "模型": {},
        "数据": {},
        "代码": {},
    }

    model = root / "models" / "Qwen3-8B-ms"
    if model.exists():
        files = {}
        for p in sorted(model.iterdir()):
            if p.is_file():
                files[p.name] = {"bytes": p.stat().st_size, "sha256": sha256_file(str(p))}
        manifest["模型"] = {
            "路径": str(model),
            "文件": files,
            "config_sha256": sha256_file(str(model / "config.json")),
            "index_sha256": sha256_file(str(model / "model.safetensors.index.json")),
        }

    for d in (root / "data").glob("*.jsonl"):
        manifest["数据"][d.name] = {"bytes": d.stat().st_size, "sha256": sha256_file(str(d))}
    for name in ("DATA_META.json",):
        p = root / "data" / name
        if p.exists():
            manifest["数据"][name] = {"bytes": p.stat().st_size, "sha256": sha256_file(str(p))}

    code_root = root / "code"
    for p in sorted(code_root.rglob("*.py")):
        rel = str(p.relative_to(code_root))
        manifest["代码"][rel] = sha256_file(str(p))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"[done] {args.out}")
    print(json.dumps({
        "模型文件数": len(manifest["模型"].get("文件", {})),
        "数据文件数": len(manifest["数据"]),
        "代码文件数": len(manifest["代码"]),
        "服务进程数": len(manifest["服务进程"]),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())