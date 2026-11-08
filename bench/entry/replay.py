"""评测入口：按到达时间回放 / 固定并发 / 会话链三种模式。

- open：按 trace 的 `到达.毫秒` 绝对时刻派发，记录 Handoff 偏差（目标 P99 ≤ 1ms）。
- closed：固定并发压满（跨配置比较主用）。
- session：agent_tool 用，同一会话严格串行，轮间注入 `依赖.工具等待毫秒`。
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from bench.adapters.http_stream import HttpStreamAdapter, RawOutcome
from bench.entry.tool_gate import missing_predecessors, sha256_text, verify_tool_result
from bench.instrument.collector import ResultBuilder
from bench.records.schema import RequestRecord

FAILURE_MAP = {
    "timeout": "TIMEOUT",
    "oom": "OOM",
    "http": "UNKNOWN",
    "crash": "CRASH",
    "dep_violation": "DEPENDENCY_VIOLATION",
    "resume_mismatch": "RESUME_CHECKSUM_MISMATCH",
}


@dataclass
class ReplayConfig:
    mode: str = "closed"  # closed | open | session
    concurrency: int = 64
    timeout_s: float = 180.0
    arrival_scale: float = 1.0  # open 模式下对 trace 到达时刻的整体缩放
    repeat: int = 0
    tool_results: Dict[str, str] | None = None  # 测试/注入用：request_id -> 工具实际返回文本


def _now_ns() -> int:
    return time.monotonic_ns()


async def _sleep_until_ns(target_ns: int) -> None:
    while True:
        remain = target_ns - _now_ns()
        if remain <= 0:
            return
        if remain > 1_500_000:  # >1.5ms 用 sleep，尾部自旋
            await asyncio.sleep((remain - 1_500_000) / 1e9)
        else:
            await asyncio.sleep(0)


class ReplayScheduler:
    def __init__(self, adapter: HttpStreamAdapter, builder: ResultBuilder, cfg: ReplayConfig):
        self.adapter = adapter
        self.builder = builder
        self.cfg = cfg
        self.handoff_offsets_ms: List[float] = []
        self.tool_wait_ms: Dict[str, float] = {}
        self.outcomes: List[RawOutcome] = []

    @staticmethod
    def _failed_outcome(req: RequestRecord, kind: str, message: str) -> RawOutcome:
        now = _now_ns()
        return RawOutcome(req.request_id, False, now, None, now, [], 0, message, kind)

    # ---------- open ----------
    async def _run_open(self, client, requests: Sequence[RequestRecord]) -> None:
        t0 = _now_ns()
        sem = asyncio.Semaphore(self.cfg.concurrency)
        tasks: List[asyncio.Task] = []

        async def one(req: RequestRecord, target_ns: int) -> None:
            await _sleep_until_ns(target_ns)
            planned = target_ns
            await sem.acquire()
            actual = _now_ns()
            self.handoff_offsets_ms.append((actual - planned) / 1e6)
            self.tool_wait_ms[req.request_id] = float(req.dependency.get("工具等待毫秒", 0) or 0)
            try:
                self.outcomes.append(await self.adapter.generate(client, req))
            finally:
                sem.release()

        for req in requests:
            target_ns = t0 + int((req.arrival.ms or 0) * self.cfg.arrival_scale * 1e6)
            tasks.append(asyncio.create_task(one(req, target_ns)))
        await asyncio.gather(*tasks)

    # ---------- closed ----------
    async def _run_closed(self, client, requests: Sequence[RequestRecord]) -> None:
        sem = asyncio.Semaphore(self.cfg.concurrency)

        async def one(req: RequestRecord) -> None:
            async with sem:
                self.tool_wait_ms[req.request_id] = float(req.dependency.get("工具等待毫秒", 0) or 0)
                self.outcomes.append(await self.adapter.generate(client, req))

        await asyncio.gather(*[one(r) for r in requests])

    # ---------- session ----------
    async def _run_session(self, client, requests: Sequence[RequestRecord]) -> None:
        sessions: Dict[str, List[RequestRecord]] = {}
        for r in requests:
            sessions.setdefault(r.arrival.session or r.request_id, []).append(r)
        for turns in sessions.values():
            turns.sort(key=lambda r: (r.arrival.turn, r.request_id))
        sem = asyncio.Semaphore(self.cfg.concurrency)

        async def run_session(turns: List[RequestRecord]) -> None:
            async with sem:
                completed: set = set()
                for req in turns:
                    # 依赖顺序：前置必须已完成，否则显式记失败（不静默排队）
                    missing = missing_predecessors(req, completed)
                    if missing:
                        self.outcomes.append(self._failed_outcome(
                            req, "dep_violation", f"前置未完成: {missing}"))
                        continue
                    # 工具结果校验：只在实际提供了工具返回文本时启用
                    expected = req.dependency.get("工具结果哈希")
                    if expected and self.cfg.tool_results is not None \
                            and req.request_id in self.cfg.tool_results:
                        actual = self.cfg.tool_results[req.request_id]
                        if not verify_tool_result(expected, actual):
                            self.outcomes.append(self._failed_outcome(
                                req, "resume_mismatch",
                                f"工具结果哈希不符: 期望 {expected} 实得 {sha256_text(actual)}"))
                            continue
                    wait_ms = float(req.dependency.get("工具等待毫秒", 0) or 0)
                    if wait_ms > 0:
                        await asyncio.sleep(wait_ms / 1000.0)
                    self.tool_wait_ms[req.request_id] = wait_ms
                    self.outcomes.append(await self.adapter.generate(client, req))
                    if self.outcomes[-1].ok:
                        completed.add(req.request_id)

        await asyncio.gather(*[run_session(t) for t in sessions.values()])

    async def run(self, requests: Sequence[RequestRecord]) -> Tuple[List[RawOutcome], Dict[str, float]]:
        """返回 (原始结果, 单次运行级别统计)。互斥依赖在此做一次静态校验。"""
        by_id = {r.request_id: r for r in requests}
        for r in requests:
            for pre in r.dependency.get("前置", []) or []:
                if pre not in by_id:
                    raise ValueError(f"{r.request_id} 的前置 {pre} 不在本 trace 中")

        from bench.adapters.http_stream import make_client

        client = make_client(self.cfg.timeout_s, max_connections=max(64, self.cfg.concurrency * 2))
        started = _now_ns()
        try:
            if self.cfg.mode == "open":
                await self._run_open(client, requests)
            elif self.cfg.mode == "closed":
                await self._run_closed(client, requests)
            elif self.cfg.mode == "session":
                await self._run_session(client, requests)
            else:
                raise ValueError(f"未知 mode: {self.cfg.mode}")
        finally:
            await client.aclose()
        wall_ms = (_now_ns() - started) / 1e6

        offsets = sorted(self.handoff_offsets_ms)
        run_stats = {
            "wall_ms": wall_ms,
            "requests": len(self.outcomes),
            "handoff_p99_ms": round(_pct(offsets, 0.99), 3) if offsets else None,
            "handoff_max_ms": round(offsets[-1], 3) if offsets else None,
        }
        return self.outcomes, run_stats

    # ---------- 结果构造 ----------
    def build_results(self, requests: Sequence[RequestRecord], mem: Dict[str, Optional[float]],
                      engine: str, output_tokens: int) -> List:
        from bench.scoring.metrics import pooled_itl

        by_id = {r.request_id: r for r in requests}
        itl_per_req = {o.request_id: pooled_itl(o.itl_ms()) for o in self.outcomes}

        results = []
        for o in self.outcomes:
            req = by_id[o.request_id]
            if o.ok:
                status, reason = "完成", None
            else:
                status, reason = "失败", FAILURE_MAP.get(o.error_kind, "UNKNOWN")
            prefix = int(req.cache_hint.get("前缀token数", 0))
            results.append(
                self.builder.build(
                    request_id=o.request_id,
                    status=status,
                    failure_reason=reason,
                    ttft_ms=o.ttft_ms,
                    tool_wait_ms=self.tool_wait_ms.get(o.request_id, 0.0),
                    resume_ms=0.0,
                    e2e_ms=o.e2e_ms,
                    mem=mem,
                    prefix_tokens=prefix,
                    extra={
                        "repeat": self.cfg.repeat,
                        "load_type": req.load_type,
                        "concurrency": self.cfg.concurrency,
                        "output_tokens": o.n_tokens,
                        "itl_p50": itl_per_req[o.request_id][0],
                        "itl_p99": itl_per_req[o.request_id][1],
                        "itl_mean": (round((o.e2e_ms - (o.ttft_ms or 0.0)) / (o.n_tokens - 1), 2)
                                     if o.n_tokens > 1 else None),
                        "output_sha256": o.output_sha256 if o.ok else None,
                        "engine": engine,
                        "note": o.error[:200] if o.error else "",
                    },
                )
            )
        return results


def _pct(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(q * len(sorted_vals)))
    return sorted_vals[idx]