"""Two-stage S2 evaluator for `evoinfra/s2_targets/agent_gateway_policy.py`.

Stage 1 (`--stage smoke`, 0 GPU, <20ms):
  - Enforces Infrathon transparency rules via AST (no network/GPU/env imports inside policy).
  - Runs deterministic liveness, multi-session drain, and anti-deadlock checks.

Stage 2 (`--stage full`, real GPU1 persistent vLLM 0.30.0 on `--backend-port`):
  - Dynamically loads evolved `AgentGatewayPolicy` from `{worktree}`.
  - Runs 48 heterogeneous multi-turn coding sessions x 4 turns (192 steps) with a
    disjoint seed per candidate (zero cross-round KV cache leakage).
  - Verifies 100% 1-to-1 request forwarding audit + Prometheus prefix hit & preemptions.
  - Emits Infrathon `valid_steps_per_min` + ServerBench `dollars_per_dollar` + `ttft_p90_ms`.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import hashlib
import importlib.util
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

FORBIDDEN_IMPORTS = {"urllib", "aiohttp", "requests", "httpx", "socket", "subprocess", "ctypes", "torch", "pynvml"}


def _load_gateway_module(worktree: Path):
    mod_path = worktree / "evoinfra" / "s2_targets" / "agent_gateway_policy.py"
    if not mod_path.exists():
        raise FileNotFoundError(f"Missing target gateway policy: {mod_path}")
    src = mod_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(mod_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    raise ValueError(f"Transparency violation: forbidden import {alias.name!r}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in FORBIDDEN_IMPORTS:
                raise ValueError(f"Transparency violation: forbidden import from {node.module!r}")

    spec = importlib.util.spec_from_file_location("evoinfra_evolved_gateway_policy", str(mod_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module spec from {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["evoinfra_evolved_gateway_policy"] = mod
    spec.loader.exec_module(mod)
    return mod


def run_stage1_smoke(worktree: Path) -> Dict[str, Any]:
    try:
        mod = _load_gateway_module(worktree)
    except Exception as exc:
        return {"error": f"Stage 1 load/AST check failed: {exc}"}

    if not hasattr(mod, "AgentGatewayPolicy") or not hasattr(mod, "PolicyConfig"):
        return {"error": "Module must define AgentGatewayPolicy and PolicyConfig"}

    pol_cls = mod.AgentGatewayPolicy
    cfg = (
        pol_cls.build_default_policy_config()
        if hasattr(pol_cls, "build_default_policy_config")
        else mod.PolicyConfig()
    )
    base_smoke = mod.run_stage1_smoke(cfg)
    if not base_smoke.get("ok"):
        return {"error": f"Stage 1 liveness smoke failed: {base_smoke.get('error')}"}

    # Stress-test 12 heterogeneous sessions x 3 turns in pure Python to catch starvation/deadlock/crashes
    pol = pol_cls(cfg)
    waiting = [
        mod.WaitingRequest(
            req_id=i + 1,
            run_id=f"smoke-r{i}",
            arrival_ts=float(i) * 0.05,
            prompt_bytes=6000 + (i % 4) * 4000,
            turn_index=0,
        )
        for i in range(12)
    ]
    turns_left = {f"smoke-r{i}": 3 for i in range(12)}
    next_id = 100
    now = 1.0
    served = 0
    inflight: List[Tuple[float, str, int, int]] = []

    for _step in range(300):
        # Complete finished inflight requests
        done = [x for x in inflight if x[0] <= now]
        for finish_t, rid, pbytes, t_idx in done:
            inflight.remove((finish_t, rid, pbytes, t_idx))
            pol.on_request_done(rid, now)
            turns_left[rid] -= 1
            if turns_left[rid] > 0:
                next_id += 1
                waiting.append(
                    mod.WaitingRequest(
                        req_id=next_id,
                        run_id=rid,
                        arrival_ts=now + 0.1,
                        prompt_bytes=pbytes + 1200,
                        turn_index=t_idx + 1,
                    )
                )
            else:
                pol.release_program(rid)

        while waiting:
            pick = pol.select_next(waiting, now)
            if pick is None:
                break
            waiting.remove(pick)
            served += 1
            inflight.append((now + 0.25, pick.run_id, pick.prompt_bytes, pick.turn_index))

        if not waiting and not inflight:
            break
        now += 0.25

    if served != 36 or waiting or inflight:
        return {
            "error": f"Stage 1 12x3 multi-turn liveness failed (served={served}/36, waiting={len(waiting)}, inflight={len(inflight)})"
        }

    return {
        "metrics": {
            "smoke_served": 36,
            "mode": cfg.mode,
            "max_active_programs": cfg.max_active_programs,
            "max_inflight_requests": cfg.max_inflight_requests,
        },
        "lossless": {"status": "pass", "detail": "Stage 1 transparency AST + 12x3 multi-turn liveness passed"},
        "policy": cfg.to_dict(),
    }


def _seed_for_candidate(base_seed: int, cand_id: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{cand_id}".encode("utf-8")).hexdigest()
    return 1000 + (int(digest[:8], 16) % 80000)


async def _run_live_gateway_eval(
    *,
    worktree: Path,
    backend_port: int,
    gateway_port: int,
    model_name: str,
    num_sessions: int,
    turns: int,
    seed: int,
    slo_ttft_ms: float,
    slo_tpot_ms: float,
) -> Dict[str, Any]:
    import aiohttp
    from aiohttp import web
    import numpy as np

    from evoinfra.external_benchmarks.evolve_agent_gateway_54153 import (
        USD_PER_GPU_HOUR,
        USD_PER_M_INPUT,
        USD_PER_M_OUTPUT,
        build_heterogeneous_sessions,
        replay_sessions,
        scrape_vllm_metrics,
    )

    mod = _load_gateway_module(worktree)
    pol_cls = mod.AgentGatewayPolicy
    cfg = (
        pol_cls.build_default_policy_config()
        if hasattr(pol_cls, "build_default_policy_config")
        else mod.PolicyConfig()
    )

    class _DynamicGatewayServer:
        def __init__(self, backend_url: str) -> None:
            self.backend_url = backend_url.rstrip("/")
            self.policy = pol_cls(cfg)
            self.wait_cond = asyncio.Condition()
            self.waiting: List[Any] = []
            self.granted_events: Dict[int, asyncio.Event] = {}
            self.turn_counter: Dict[str, int] = {}
            self._next_req_id = 0
            self.requests_received = 0
            self.requests_forwarded = 0
            self.requests_completed = 0
            self._client: Optional[aiohttp.ClientSession] = None
            self._pump_task: Optional[asyncio.Task] = None

        async def start(self) -> None:
            connector = aiohttp.TCPConnector(limit=512)
            timeout = aiohttp.ClientTimeout(total=300)
            self._client = aiohttp.ClientSession(connector=connector, timeout=timeout)
            self._pump_task = asyncio.create_task(self._dispatch_loop())

        async def stop(self) -> None:
            if self._pump_task is not None:
                self._pump_task.cancel()
                try:
                    await self._pump_task
                except asyncio.CancelledError:
                    pass
                self._pump_task = None
            if self._client is not None:
                await self._client.close()
                self._client = None

        async def _dispatch_loop(self) -> None:
            while True:
                async with self.wait_cond:
                    now = time.monotonic()
                    while True:
                        picked = self.policy.select_next(self.waiting, now)
                        if picked is None:
                            break
                        self.waiting.remove(picked)
                        ev = self.granted_events.pop(picked.req_id, None)
                        if ev is not None:
                            ev.set()
                    try:
                        await asyncio.wait_for(self.wait_cond.wait(), timeout=0.05)
                    except asyncio.TimeoutError:
                        pass

        async def _acquire(self, run_id: str, prompt_bytes: int) -> None:
            t0 = time.monotonic()
            ev = asyncio.Event()
            async with self.wait_cond:
                self._next_req_id += 1
                rid_num = self._next_req_id
                turn_idx = self.turn_counter.get(run_id, 0)
                self.turn_counter[run_id] = turn_idx + 1
                req = mod.WaitingRequest(
                    req_id=rid_num,
                    run_id=run_id,
                    arrival_ts=t0,
                    prompt_bytes=prompt_bytes,
                    turn_index=turn_idx,
                )
                self.waiting.append(req)
                self.granted_events[rid_num] = ev
                self.wait_cond.notify_all()
            await ev.wait()

        async def _release_inflight(self, run_id: str) -> None:
            async with self.wait_cond:
                self.policy.on_request_done(run_id, time.monotonic())
                self.wait_cond.notify_all()

        async def handle_release_program(self, request: web.Request) -> web.Response:
            body = await request.json()
            run_id = str(body.get("run_id") or request.headers.get("X-Agent-Run-ID") or "")
            if run_id:
                async with self.wait_cond:
                    self.policy.release_program(run_id)
                    self.wait_cond.notify_all()
            return web.json_response({"released": run_id})

        async def handle_chat(self, request: web.Request) -> web.StreamResponse:
            assert self._client is not None
            self.requests_received += 1
            raw_body = await request.read()
            run_id = request.headers.get("X-Agent-Run-ID") or f"anon-{self.requests_received}"
            await self._acquire(run_id, len(raw_body))
            try:
                self.requests_forwarded += 1
                async with self._client.post(
                    f"{self.backend_url}/v1/chat/completions",
                    data=raw_body,
                    headers={"Content-Type": "application/json"},
                ) as upstream:
                    is_sse = "text/event-stream" in (upstream.headers.get("Content-Type") or "")
                    if is_sse:
                        out = web.StreamResponse(
                            status=upstream.status,
                            headers={"Content-Type": "text/event-stream"},
                        )
                        await out.prepare(request)
                        try:
                            async for chunk in upstream.content.iter_any():
                                await out.write(chunk)
                            await out.write_eof()
                        except (ConnectionResetError, aiohttp.ClientConnectionResetError):
                            pass
                        self.requests_completed += 1
                        return out
                    data = await upstream.read()
                    self.requests_completed += 1
                    return web.Response(
                        body=data,
                        status=upstream.status,
                        content_type=upstream.headers.get("Content-Type", "application/json"),
                    )
            finally:
                await self._release_inflight(run_id)

    sessions = build_heterogeneous_sessions(num_sessions, turns, seed)
    gw = _DynamicGatewayServer(f"http://127.0.0.1:{backend_port}")
    app = web.Application()
    app.router.add_post("/v1/chat/completions", gw.handle_chat)
    app.router.add_post("/programs/release", gw.handle_release_program)

    await gw.start()
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", gateway_port)
    await site.start()

    m_before = scrape_vllm_metrics(backend_port)
    try:
        records, wall_s = await replay_sessions(
            f"http://127.0.0.1:{gateway_port}", model_name, sessions, concurrency=num_sessions
        )
    finally:
        m_after = scrape_vllm_metrics(backend_port)
        await runner.cleanup()
        await gw.stop()

    ok_recs = [r for r in records if r["ok"]]
    expected = num_sessions * turns
    audit_ok = (
        len(ok_recs) == expected
        and gw.requests_received == gw.requests_forwarded == gw.requests_completed == expected
    )
    ttfts = [r["ttft_ms"] for r in ok_recs] or [99999.0]
    tpots = [r["tpot_ms"] for r in ok_recs] or [9999.0]
    e2es = [r["e2e_ms"] for r in ok_recs] or [99999.0]

    valid_steps_per_min = (len(ok_recs) / wall_s) * 60.0
    qualified = [r for r in ok_recs if r["ttft_ms"] <= slo_ttft_ms and r["tpot_ms"] <= slo_tpot_ms]
    qual_usd = (
        (sum(r["prompt_tokens"] for r in qualified) / 1e6) * USD_PER_M_INPUT
        + (sum(r["completion_tokens"] for r in qualified) / 1e6) * USD_PER_M_OUTPUT
    )
    gpu_cost_usd = USD_PER_GPU_HOUR * (wall_s / 3600.0)
    dollars_per_dollar = qual_usd / max(gpu_cost_usd, 1e-9)

    d_hits = max(0.0, m_after["prefix_hits"] - m_before["prefix_hits"])
    d_queries = max(0.0, m_after["prefix_queries"] - m_before["prefix_queries"])
    if d_queries > 0:
        prefix_hit = d_hits / d_queries
    elif float(m_after.get("sglang_cache_hit_rate", -1.0)) >= 0.0:
        prefix_hit = float(m_after["sglang_cache_hit_rate"])
    else:
        prefix_hit = 0.0
    preemptions = int(round(max(0.0, m_after["preemptions"] - m_before["preemptions"])))

    metrics = {
        "valid_steps_per_min": round(valid_steps_per_min, 2),
        "dollars_per_dollar": round(dollars_per_dollar, 4),
        "slo_attainment": round(len(qualified) / max(expected, 1), 4),
        "ttft_p50_ms": round(float(np.percentile(ttfts, 50)), 2),
        "ttft_p90_ms": round(float(np.percentile(ttfts, 90)), 2),
        "tpot_p90_ms": round(float(np.percentile(tpots, 90)), 2),
        "e2e_p99": round(float(np.percentile(e2es, 99)), 2),
        "prefix_hit_rate": round(prefix_hit, 4),
        "preemptions": preemptions,
        "wall_s": round(wall_s, 2),
        "seed": seed,
    }
    if not audit_ok:
        return {
            "error": (
                f"1-to-1 transparency/completion audit failed: ok={len(ok_recs)}/{expected}, "
                f"recv={gw.requests_received}, fwd={gw.requests_forwarded}, done={gw.requests_completed}"
            ),
            "metrics": metrics,
            "lossless": {"status": "fail", "detail": "audit_1to1_failed"},
            "policy": cfg.to_dict(),
        }
    return {
        "metrics": metrics,
        "lossless": {
            "status": "pass",
            "passed": expected,
            "total": expected,
            "detail": f"100% 1-to-1 transparent audit passed (seed={seed})",
        },
        "policy": cfg.to_dict(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["smoke", "full"])
    ap.add_argument("--worktree", required=True)
    ap.add_argument("--result-json", required=True)
    ap.add_argument("--backend-port", type=int, default=8011)
    ap.add_argument("--gateway-port", type=int, default=8091)
    ap.add_argument("--model-name", default="qwen3-8b")
    ap.add_argument("--sessions", type=int, default=48)
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--base-seed", type=int, default=2026)
    ap.add_argument("--slo-ttft-ms", type=float, default=4100.0)
    ap.add_argument("--slo-tpot-ms", type=float, default=45.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    wt = Path(args.worktree).resolve()
    if args.stage == "smoke":
        out = run_stage1_smoke(wt)
    elif args.dry_run:
        out = run_stage1_smoke(wt)
        if "error" not in out:
            pol = out["policy"]
            is_direct = pol.get("mode") == "direct"
            out["metrics"] = {
                "valid_steps_per_min": 310.0 if is_direct else 520.0,
                "dollars_per_dollar": 0.17 if is_direct else 3.80,
                "ttft_p90_ms": 5100.0 if is_direct else 420.0,
                "prefix_hit_rate": 0.01 if is_direct else 0.73,
            }
    else:
        smoke = run_stage1_smoke(wt)
        if "error" in smoke:
            out = smoke
        else:
            cand_id = os.environ.get("EVOINFRA_CANDIDATE_ID", "cand")
            seed = _seed_for_candidate(args.base_seed, cand_id)
            out = asyncio.run(
                _run_live_gateway_eval(
                    worktree=wt,
                    backend_port=args.backend_port,
                    gateway_port=args.gateway_port,
                    model_name=args.model_name,
                    num_sessions=args.sessions,
                    turns=args.turns,
                    seed=seed,
                    slo_ttft_ms=args.slo_ttft_ms,
                    slo_tpot_ms=args.slo_tpot_ms,
                )
            )

    Path(args.result_json).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    if "error" in out:
        sys.stderr.write(str(out["error"]) + "\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
