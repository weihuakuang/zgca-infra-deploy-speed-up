"""冻结校验：只读区的逐文件 sha256 清单。

用法（由 bench/scripts/guard_check.py 调用）：
  build(root, patterns) -> manifest
  verify(root, manifest) -> mismatches
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List

# 只读区：评测入口、数据、任务规格、引擎 runtime、策略接口
FROZEN_PATTERNS: List[str] = [
    "bench/**/*.py",
    "bench/**/*.sh",
    "bench/configs/**/*",
    "configs/taskspec/**/*",
    "engine/runtime/**/*",
    "engine/middleware/policy.py",
    "engine/middleware/__init__.py",
    "data/*.jsonl",
    "data/*.json",
    "engine/README.md",
]

MANIFEST_VERSION = "freeze/1.0"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _iter_files(root: Path) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    for pattern in FROZEN_PATTERNS:
        for p in root.glob(pattern):
            if p.is_file():
                out[str(p.relative_to(root))] = p
    return out


def build(root: Path) -> Dict:
    files = {rel: {"sha256": sha256_file(p), "bytes": p.stat().st_size}
             for rel, p in sorted(_iter_files(root).items())}
    return {"version": MANIFEST_VERSION, "files": files}


def verify(root: Path, manifest: Dict) -> Dict[str, list]:
    """返回 {"changed": [...], "missing": [...], "extra": [...]}。"""
    expected = manifest.get("files", {})
    actual = {rel: p for rel, p in _iter_files(root).items()}
    changed, missing, extra = [], [], []
    for rel, meta in expected.items():
        p = actual.get(rel)
        if p is None:
            missing.append(rel)
        elif sha256_file(p) != meta["sha256"]:
            changed.append(rel)
    for rel in actual:
        if rel not in expected:
            extra.append(rel)
    return {"changed": changed, "missing": missing, "extra": extra}


def write_manifest(root: Path, out: Path) -> Dict:
    manifest = build(root)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_manifest(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))