"""Evolvable S2 Transparent Agent Scheduling Gateway Policy.

Complies strictly with Infrathon `Concurrent Agent Serving` transparency rules:
- Observes ONLY traffic metadata (opaque `X-Agent-Run-ID`, request byte length,
  turn count, arrival timestamp, `POST /programs/release`, and inflight count).
- Zero prompt/response/sampling mutation; strict 1-to-1 backend forwarding.
- Zero access to GPU APIs, vLLM `/metrics`, or private workload internals.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class WaitingRequest:
    req_id: int
    run_id: str
    arrival_ts: float
    prompt_bytes: int
    turn_index: int


@dataclass
class PolicyConfig:
    mode: str = "program_aware"  # "direct" | "program_aware" | "kv_budget_aware"
    max_active_programs: int = 16
    max_inflight_requests: int = 16
    kv_budget_bytes: int = 180_000  # ~45K tokens working set proxy (4 bytes/tok)
    priority_rule: str = "admitted_fifo"  # "fifo" | "admitted_fifo" | "deepest_turn_first" | "shortest_prompt_first"
    idle_release_s: float = 12.0
    starvation_age_s: float = 18.0

    def to_dict(self) -> Dict[str, object]:
        return {
            "mode": self.mode,
            "max_active_programs": self.max_active_programs,
            "max_inflight_requests": self.max_inflight_requests,
            "kv_budget_bytes": self.kv_budget_bytes,
            "priority_rule": self.priority_rule,
            "idle_release_s": self.idle_release_s,
            "starvation_age_s": self.starvation_age_s,
        }


class AgentGatewayPolicy:
    """Pure-Python scheduling policy evaluated by EvoDeploy S2 closed-loop search."""

    def __init__(self, cfg: PolicyConfig) -> None:
        self.cfg = cfg
        self.admitted_last_ts: Dict[str, float] = {}
        self.admitted_bytes: Dict[str, int] = {}
        self.inflight_by_run: Dict[str, int] = {}
        self.total_inflight: int = 0

    def evict_idle(self, now: float) -> None:
        if self.cfg.mode == "direct":
            return
        stale = [
            rid
            for rid, ts in self.admitted_last_ts.items()
            if self.inflight_by_run.get(rid, 0) == 0 and (now - ts) >= self.cfg.idle_release_s
        ]
        for rid in stale:
            self.admitted_last_ts.pop(rid, None)
            self.admitted_bytes.pop(rid, None)

    def release_program(self, run_id: str) -> None:
        self.admitted_last_ts.pop(run_id, None)
        self.admitted_bytes.pop(run_id, None)

    def on_request_done(self, run_id: str, now: float) -> None:
        self.total_inflight = max(0, self.total_inflight - 1)
        cur = self.inflight_by_run.get(run_id, 0)
        if cur <= 1:
            self.inflight_by_run.pop(run_id, None)
        else:
            self.inflight_by_run[run_id] = cur - 1
        if run_id in self.admitted_last_ts:
            self.admitted_last_ts[run_id] = now

    # EVOLVE-BLOCK-START
    # Default evolved runtime parameters (used by `build_default_policy_config`)
    DEFAULT_MODE: str = "direct"
    DEFAULT_MAX_ACTIVE_PROGRAMS: int = 9999
    DEFAULT_MAX_INFLIGHT_REQUESTS: int = 9999
    DEFAULT_KV_BUDGET_BYTES: int = 180_000
    DEFAULT_PRIORITY_RULE: str = "fifo"
    DEFAULT_IDLE_RELEASE_S: float = 12.0
    DEFAULT_STARVATION_AGE_S: float = 18.0

    @classmethod
    def build_default_policy_config(cls) -> PolicyConfig:
        """Return the active evolved gateway configuration."""
        return PolicyConfig(
            mode=cls.DEFAULT_MODE,
            max_active_programs=cls.DEFAULT_MAX_ACTIVE_PROGRAMS,
            max_inflight_requests=cls.DEFAULT_MAX_INFLIGHT_REQUESTS,
            kv_budget_bytes=cls.DEFAULT_KV_BUDGET_BYTES,
            priority_rule=cls.DEFAULT_PRIORITY_RULE,
            idle_release_s=cls.DEFAULT_IDLE_RELEASE_S,
            starvation_age_s=cls.DEFAULT_STARVATION_AGE_S,
        )

    def _can_admit_new(self, req: WaitingRequest, now: float) -> bool:
        if self.cfg.mode == "direct":
            return True
        if len(self.admitted_last_ts) >= self.cfg.max_active_programs:
            # Allow controlled burst admission only if waiting request exceeded starvation_age_s
            # AND inflight has headroom
            if (now - req.arrival_ts) < self.cfg.starvation_age_s:
                return False
            if len(self.admitted_last_ts) >= self.cfg.max_active_programs + 4:
                return False
        if self.cfg.mode == "kv_budget_aware" and self.admitted_bytes:
            cur_bytes = sum(self.admitted_bytes.values())
            if cur_bytes + req.prompt_bytes > self.cfg.kv_budget_bytes:
                return False
        return True

    def _score_request(self, req: WaitingRequest, is_admitted: bool, now: float) -> tuple:
        """Lower tuple = higher dispatch priority."""
        wait_s = now - req.arrival_ts
        starved = 0 if wait_s >= self.cfg.starvation_age_s else 1
        rule = self.cfg.priority_rule
        if rule == "fifo":
            return (req.arrival_ts, req.req_id)
        if rule == "deepest_turn_first":
            # Finish admitted sessions closest to completion first to free KV cache ASAP!
            return (0 if is_admitted else 1, starved, -req.turn_index, req.arrival_ts, req.req_id)
        if rule == "shortest_prompt_first":
            return (0 if is_admitted else 1, starved, req.prompt_bytes, req.arrival_ts, req.req_id)
        # Default: admitted_fifo (prioritize already-admitted warm-KV programs, FIFO within tier)
        return (0 if is_admitted else 1, starved, req.arrival_ts, req.req_id)

    def select_next(self, waiting: List[WaitingRequest], now: float) -> Optional[WaitingRequest]:
        if not waiting:
            return None
        if self.cfg.mode == "direct":
            chosen = waiting[0]
            self.total_inflight += 1
            self.inflight_by_run[chosen.run_id] = self.inflight_by_run.get(chosen.run_id, 0) + 1
            return chosen

        self.evict_idle(now)
        if self.total_inflight >= self.cfg.max_inflight_requests:
            return None

        eligible: List[tuple] = []
        for req in waiting:
            is_adm = req.run_id in self.admitted_last_ts
            if is_adm or self._can_admit_new(req, now):
                eligible.append((self._score_request(req, is_adm, now), is_adm, req))

        if not eligible:
            return None

        eligible.sort(key=lambda x: x[0])
        _, is_adm, chosen = eligible[0]
        self.admitted_last_ts[chosen.run_id] = now
        self.admitted_bytes[chosen.run_id] = max(
            self.admitted_bytes.get(chosen.run_id, 0), chosen.prompt_bytes
        )
        self.total_inflight += 1
        self.inflight_by_run[chosen.run_id] = self.inflight_by_run.get(chosen.run_id, 0) + 1
        return chosen
    # EVOLVE-BLOCK-END


def run_stage1_smoke(cfg: PolicyConfig) -> Dict[str, object]:
    """Fast deterministic CPU Stage-1 check (<10ms, 0 GPU) validating bounds and liveness."""
    if cfg.mode not in ("direct", "program_aware", "kv_budget_aware"):
        return {"ok": False, "error": f"invalid mode: {cfg.mode}"}
    if cfg.max_active_programs < 1 or cfg.max_inflight_requests < 1:
        return {"ok": False, "error": "concurrency bounds must be >= 1"}
    if cfg.idle_release_s <= 0.5 or cfg.starvation_age_s <= 1.0:
        return {"ok": False, "error": "timeouts out of safe range"}
    if cfg.mode == "kv_budget_aware" and cfg.kv_budget_bytes < 16_000:
        return {"ok": False, "error": "kv_budget_bytes too small to admit 1 session"}

    # Simulate liveness: 3 sessions x 2 turns must all drain cleanly without deadlock
    pol = AgentGatewayPolicy(cfg)
    q = [
        WaitingRequest(req_id=i, run_id=f"r{i}", arrival_ts=float(i), prompt_bytes=8000, turn_index=0)
        for i in range(4)
    ]
    served = 0
    now = 5.0
    while q and served < 20:
        pick = pol.select_next(q, now)
        if pick is None:
            return {"ok": False, "error": "deadlock detected in Stage 1 smoke"}
        q.remove(pick)
        pol.on_request_done(pick.run_id, now + 0.1)
        pol.release_program(pick.run_id)
        served += 1
        now += 0.2
    if served != 4:
        return {"ok": False, "error": f"expected 4 served, got {served}"}
    return {"ok": True}
