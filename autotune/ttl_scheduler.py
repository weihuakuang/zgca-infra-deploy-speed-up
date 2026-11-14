"""vLLM 0.30 TTL pinning 调度器原型。

用法（实验性，先小流量）：
  export AUTOTUNE_TTL_MS=8000
  export AUTOTUNE_TTL_MAX_BLOCKS=512
  vllm serve ... --scheduler-cls autotune.ttl_scheduler.TTLScheduler

语义：
- 请求结束后，若 `AUTOTUNE_TTL_MS > 0`，把它的 KV blocks 从 block pool 的
  归还路径上“扣住”，保留 prefix-cache 索引，TTL 到期或压力大时再归还；
- 抢占/未完成请求仍走原生 `_free_request_blocks`，不 pin；
- `reset_prefix_cache` 前先释放全部 pin，避免 `num_used_blocks == 1` 断言失败。

注意：这是 S2 代码级原型，不是稳定生产实现；需要真机小流量验证。
"""
from __future__ import annotations

import os
import time
from typing import Any, List, Tuple

from autotune.ttl_policy import PinEntry, select_evictions

try:  # 本地无 vLLM 时允许 import 失败，便于纯策略测试
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import RequestStatus

    _VLLM_AVAILABLE = True
except Exception:  # noqa: BLE001
    Scheduler = object  # type: ignore[assignment,misc]
    RequestStatus = None  # type: ignore[assignment]
    _VLLM_AVAILABLE = False


class TTLScheduler(Scheduler):  # type: ignore[misc]
    """在原生 Scheduler 上增加“结束请求 KV 延迟归还”的 TTL pin。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._ttl_ms = max(0, int(os.environ.get("AUTOTUNE_TTL_MS", "0") or 0))
        self._ttl_max_blocks = max(0, int(os.environ.get("AUTOTUNE_TTL_MAX_BLOCKS", "512") or 512))
        self._ttl_pins: List[Tuple[PinEntry, List[Any]]] = []
        self._ttl_pinned_total = 0
        self._ttl_released_total = 0

    # -- 工具 ---------------------------------------------------------------
    def _session_key(self, request: Any) -> str:
        session = getattr(request, "session_id", None)
        if isinstance(session, str) and session:
            return session
        request_id = str(getattr(request, "request_id", "unknown"))
        return request_id.split("/")[0] if "/" in request_id else request_id

    def _queue_pressure(self) -> float:
        waiting = len(getattr(self, "waiting", []) or [])
        running = len(getattr(self, "running", []) or [])
        total = waiting + running
        if total <= 0:
            return 0.0
        return max(0.0, min(1.0, waiting / float(total)))

    def _release_pins(self, now: float | None = None, pressure: float = 0.0) -> int:
        if not self._ttl_pins:
            return 0
        now = time.monotonic() if now is None else now
        entries = [entry for entry, _ in self._ttl_pins]
        evict = select_evictions(entries, now, self._ttl_max_blocks, pressure)
        if not evict:
            return 0
        evict_ids = {id(entry) for entry in evict}
        keep: List[Tuple[PinEntry, List[Any]]] = []
        released = 0
        for entry, blocks in self._ttl_pins:
            if id(entry) in evict_ids:
                try:
                    self.kv_cache_manager.block_pool.free_blocks(reversed(blocks))
                except Exception:  # noqa: BLE001 - 释放失败不能拖垮调度
                    pass
                released += len(blocks)
            else:
                keep.append((entry, blocks))
        self._ttl_pins = keep
        self._ttl_pinned_total = sum(len(blocks) for _, blocks in keep)
        self._ttl_released_total += released
        return released

    # -- Scheduler hooks ----------------------------------------------------
    def _free_request_blocks(self, request: Any) -> None:
        """结束请求：pop 出 blocks 并 pin；其余情况走原生 free。"""
        if (
            not _VLLM_AVAILABLE
            or self._ttl_ms <= 0
            or RequestStatus is None
            or not RequestStatus.is_finished(request.status)
        ):
            return super()._free_request_blocks(request)
        if not self._request_blocks_can_be_freed(request):
            return super()._free_request_blocks(request)
        try:
            blocks = [
                block
                for block in self.kv_cache_manager.pop_blocks_for_free(request)
                if block is not None
            ]
        except Exception:  # noqa: BLE001 - 失败则走原生路径
            return super()._free_request_blocks(request)
        if not blocks:
            return
        now = time.monotonic()
        entry = PinEntry(
            session=self._session_key(request),
            blocks=len(blocks),
            expire_at=now + self._ttl_ms / 1000.0,
            created_at=now,
        )
        self._ttl_pins.append((entry, blocks))
        self._ttl_pinned_total += len(blocks)
        self._release_pins(now, pressure=self._queue_pressure())

    def schedule(self, *args: Any, **kwargs: Any) -> Any:
        self._release_pins(pressure=self._queue_pressure())
        return super().schedule(*args, **kwargs)

    def reset_prefix_cache(self) -> bool:
        # pin 的 blocks 会让 num_used_blocks != 1；先全部释放。
        self._release_pins(now=float("inf"), pressure=1.0)
        return super().reset_prefix_cache()

    def ttl_stats(self) -> dict:
        return {
            "ttl_ms": self._ttl_ms,
            "max_blocks": self._ttl_max_blocks,
            "pinned_entries": len(self._ttl_pins),
            "pinned_blocks": self._ttl_pinned_total,
            "released_blocks": self._ttl_released_total,
        }
