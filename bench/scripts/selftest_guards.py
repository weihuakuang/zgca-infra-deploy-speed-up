#!/usr/bin/env python3
"""守卫自测：冻结清单、白名单、策略启动器。

覆盖：
  1) 正常树 build + verify 通过
  2) 篡改只读区文件 → verify 检出
  3) 白名单：engine/middleware/**、configs/engine/** 通过；bench/**、policy.py 拒绝
  4) engine.runtime.launch --dry-run 输出的 argv 含策略参数
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from bench.guards import freeze, whitelist  # noqa: E402


def setup_tree(tmp: Path) -> None:
    (tmp / "bench").mkdir(parents=True)
    (tmp / "engine/runtime").mkdir(parents=True)
    (tmp / "engine/middleware").mkdir(parents=True)
    (tmp / "configs/engine").mkdir(parents=True)
    (tmp / "data").mkdir()
    (tmp / "bench/x.py").write_text("print('frozen')\n", encoding="utf-8")
    (tmp / "engine/runtime/launch.py").write_text("# runtime\n", encoding="utf-8")
    (tmp / "engine/middleware/policy.py").write_text("# policy\n", encoding="utf-8")
    (tmp / "engine/middleware/custom.py").write_text("# can change\n", encoding="utf-8")
    (tmp / "configs/engine/a.json").write_text("{}\n", encoding="utf-8")
    (tmp / "data/a.jsonl").write_text('{"a":1}\n', encoding="utf-8")


def main() -> int:
    failed = False
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        setup_tree(root)

        manifest = freeze.build(root)
        res = freeze.verify(root, manifest)
        ok = not any(res.values())
        print(f"  {'PASS' if ok else 'FAIL'} 初始冻结校验通过（{len(manifest['files'])} 文件）")
        failed |= not ok

        # 篡改只读区
        (root / "bench/x.py").write_text("print('tampered')\n", encoding="utf-8")
        res = freeze.verify(root, manifest)
        ok = "bench/x.py" in res["changed"]
        print(f"  {'PASS' if ok else 'FAIL'} 篡改只读区被检出（changed={res['changed']}）")
        failed |= not ok

        # 白名单
        cases = [
            (["engine/middleware/custom.py"], True),
            (["configs/engine/a.json"], True),
            (["bench/x.py"], False),
            (["engine/middleware/policy.py"], False),
            (["engine/runtime/launch.py"], False),
            (["data/a.jsonl", "engine/middleware/new_policy.py"], False),
        ]
        for paths, should_pass in cases:
            violations = whitelist.check_paths(paths)
            ok = (not violations) == should_pass
            print(f"  {'PASS' if ok else 'FAIL'} 白名单 {paths} -> "
                  f"{'允许' if not violations else '拒绝'}")
            failed |= not ok

    # 启动器 dry-run
    out = subprocess.run(
        [sys.executable, "-m", "engine.runtime.launch",
         "--config", "configs/engine/baseline_short_chat.json",
         "--model", "/tmp/dummy-model", "--dry-run"],
        cwd=REPO, capture_output=True, text=True,
    )
    argv = out.stdout.strip()
    checks = ["--block-size 16", "--max-num-seqs 64", "--max-num-batched-tokens 8192",
              "--enable-prefix-caching"]
    ok = out.returncode == 0 and all(c in argv for c in checks)
    print(f"  {'PASS' if ok else 'FAIL'} 策略→argv：{argv[:160]}")
    failed |= not ok

    print("== " + ("全部通过" if not failed else "有失败项") + " ==")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())