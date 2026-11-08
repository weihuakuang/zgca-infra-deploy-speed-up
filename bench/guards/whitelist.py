"""白名单校验：三类方法的提交只允许触碰中间层可改区。

可改区：
  engine/middleware/**   （但 policy.py 是接口，只读）
  configs/engine/**
其余路径（bench/**、data/**、configs/taskspec/**、engine/runtime/** …）一律拒绝。
"""
from __future__ import annotations

from typing import Iterable, List

ALLOWED_PREFIXES = ("engine/middleware/", "configs/engine/")
ALWAYS_READONLY = ("engine/middleware/policy.py",)


def is_allowed(path: str) -> bool:
    path = path.replace("\\", "/").lstrip("./")
    if path in ALWAYS_READONLY:
        return False
    return any(path.startswith(p) for p in ALLOWED_PREFIXES)


def check_paths(paths: Iterable[str]) -> List[str]:
    """返回越界路径列表（空 = 合规）。"""
    return [p for p in paths if p and not is_allowed(p)]