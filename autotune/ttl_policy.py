"""TTL pinning 的纯策略部分（不依赖 vLLM，可本地单测）。

设计目标：对“刚结束、预计很快回来”的会话，延迟归还 KV blocks；TTL 到期或
显存压力大时释放。调度器子类见 ``ttl_scheduler.py``。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence


@dataclass
class PinEntry:
    session: str
    blocks: int
    expire_at: float
    created_at: float


def compute_ttl_ms(
    tool_wait_ms: float,
    recompute_ms: float = 0.0,
    queue_pressure: float = 0.0,
    base_ms: float = 4000.0,
    max_ms: float = 30000.0,
) -> int:
    """TTL = max(base, 1.2*tool_wait + 0.5*recompute)，压力大时缩短。"""
    ttl = max(float(base_ms), 1.2 * float(tool_wait_ms) + 0.5 * float(recompute_ms))
    pressure = max(0.0, min(1.0, float(queue_pressure)))
    ttl *= max(0.2, 1.0 - 0.5 * pressure)
    return int(max(0.0, min(float(max_ms), ttl)))


def select_evictions(
    pins: Sequence[PinEntry],
    now: float,
    max_blocks: int,
    queue_pressure: float = 0.0,
) -> List[PinEntry]:
    """返回应释放的 pin：过期优先；超上限/高压时按最老优先。"""
    expired = [p for p in pins if p.expire_at <= now]
    remaining = [p for p in pins if p.expire_at > now]
    evict = list(expired)
    total = sum(p.blocks for p in remaining)
    target = max(0, int(max_blocks))
    pressure = max(0.0, min(1.0, float(queue_pressure)))
    # 高压时主动收缩到 50%，避免等 OOM 再释放。
    if pressure > 0.8:
        target = min(target, max(0, int(target * 0.5)))
    for pin in sorted(remaining, key=lambda p: (p.created_at, p.session)):
        if total <= target:
            break
        evict.append(pin)
        total -= pin.blocks
    return evict


def total_blocks(pins: Iterable[PinEntry]) -> int:
    return sum(int(p.blocks) for p in pins)
