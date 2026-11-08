#!/usr/bin/env python3
"""冻结/白名单守卫 CLI。

  python3 bench/scripts/guard_check.py build  --out configs/freeze_manifest.json
  python3 bench/scripts/guard_check.py verify --manifest configs/freeze_manifest.json
  python3 bench/scripts/guard_check.py diff   --ref origin/main
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from bench.guards import freeze, whitelist  # noqa: E402


def cmd_build(args) -> int:
    root = Path(args.root)
    manifest = freeze.write_manifest(root, Path(args.out))
    print(f"[ok] 冻结清单写入 {args.out}，共 {len(manifest['files'])} 个文件")
    return 0


def cmd_verify(args) -> int:
    root = Path(args.root)
    manifest = freeze.load_manifest(Path(args.manifest))
    res = freeze.verify(root, manifest)
    bad = any(res.values())
    for key, items in res.items():
        label = {"changed": "被改动", "missing": "缺失", "extra": "新增"}[key]
        if items:
            print(f"[{ 'FAIL' }] {label} {len(items)} 个：")
            for p in items[:10]:
                print("   ", p)
    if bad:
        print("[FAIL] 冻结校验未通过：只读区被修改，本次运行结果作废")
        return 1
    print(f"[OK] 冻结校验通过（{len(manifest['files'])} 个文件）")
    return 0


def _changed_paths(ref: str) -> list:
    out = []
    try:
        diff = subprocess.run(["git", "diff", "--name-only", ref],
                              capture_output=True, text=True, check=True).stdout
        out += [l.strip() for l in diff.splitlines() if l.strip()]
        status = subprocess.run(["git", "status", "--porcelain"],
                                capture_output=True, text=True, check=True).stdout
        for line in status.splitlines():
            if line.startswith("?? "):
                out.append(line[3:].strip())
    except subprocess.CalledProcessError as e:
        print(f"[fail] git 命令失败: {e}", file=sys.stderr)
        return []
    return out


def cmd_diff(args) -> int:
    paths = _changed_paths(args.ref)
    if not paths:
        print(f"[OK] 相对 {args.ref} 没有改动")
        return 0
    violations = whitelist.check_paths(paths)
    print(f"[info] 改动 {len(paths)} 个文件，越界 {len(violations)} 个")
    for v in violations:
        print("   [越界]", v)
    if violations:
        print("[FAIL] 提交触碰只读区：只允许 engine/middleware/**（policy.py 除外）与 configs/engine/**")
        return 1
    print("[OK] 所有改动都在白名单内")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["build", "verify", "diff"])
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="configs/freeze_manifest.json")
    ap.add_argument("--manifest", default="configs/freeze_manifest.json")
    ap.add_argument("--ref", default="HEAD")
    args = ap.parse_args()
    if args.action == "build":
        return cmd_build(args)
    if args.action == "verify":
        return cmd_verify(args)
    return cmd_diff(args)


if __name__ == "__main__":
    raise SystemExit(main())