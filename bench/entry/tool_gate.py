"""工具结果校验与依赖顺序校验（接口层）。

- verify_tool_result：比对 依赖.工具结果哈希 与工具实际返回文本的 sha256；
- missing_predecessors：检查会话链前置是否已完成。

供 ReplayScheduler 的 session 模式调用；也是"乱序工具结果/依赖违例"自测的判据。
"""
from __future__ import annotations

import hashlib
from typing import Iterable, List

from bench.records.schema import RequestRecord


def sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_tool_result(expected_hash: str, actual_text: str) -> bool:
    return sha256_text(actual_text) == expected_hash


def missing_predecessors(req: RequestRecord, completed: Iterable[str]) -> List[str]:
    done = set(completed)
    return [p for p in (req.dependency.get("前置") or []) if p not in done]