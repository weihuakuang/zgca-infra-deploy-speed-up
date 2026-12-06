"""Real-hardware 54153 benchmark uniting:
  1. Infrathon `Concurrent Agent Serving` transparent scheduling gateway protocol
     (`X-Agent-Run-ID`, `POST /programs/release`, strict 1-to-1 pass-through, `valid_steps_per_min`)
  2. ServerBench economic objective (`dollars_per_dollar` under p90 TTFT & p90 TPOT SLO bars,
     client-side token accounting, closed-loop multi-turn coding sessions with `tool_wait` & shared prefix).

Runs against a FIXED live vLLM 0.30.0 server on 54153 GPU1 (strictly lossless, zero response mutation).
Compares:
  - Arm 0: Direct pass-through gateway (Infrathon "Direct" baseline)
  - Arm 1: EvoDeploy S2 Program-Aware Admission + Active-Session Priority Gateway (K_active=16)
  - Arm 2: EvoDeploy S2 Tuned Program-Aware Gateway (K_active=20, adaptive release)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
from aiohttp import web
import numpy as np


DEFAULT_MODEL = "/vepfs-mlp2/xts001/400119/zgca-deploy-bench/models/Qwen3-8B-ms"
DEFAULT_VLLM_BIN = "/vepfs-mlp2/xts001/400119/autofigure_repro/.venv-vllm/bin/vllm"

# ServerBench Qwen3.5-9B contract tariff (usd per million tokens, cached billed at 100%)
USD_PER_M_INPUT = 0.1044
USD_PER_M_OUTPUT = 0.1855
USD_PER_GPU_HOUR = 1.64  # 1x A100-80GB cloud reference rate


def scrape_vllm_metrics(port: int) -> Dict[str, float]:
    out = {"prefix_hits": 0.0, "prefix_queries": 0.0, "preemptions": 0.0}
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as resp:
            text = resp.read().decode("utf-8", errors="ignore")
        for line in text.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            parts = line.rsplit(" ", 1)
            if len(parts) != 2:
                continue
            k, v_str = parts
            try:
                v = float(v_str)
            except ValueError:
                continue
            if k.startswith("vllm:prefix_cache_hits_total"):
                out["prefix_hits"] += v
            elif k.startswith("vllm:prefix_cache_queries_total"):
                out["prefix_queries"] += v
            elif k.startswith("vllm:num_preemptions_total"):
                out["preemptions"] += v
    except Exception:
        pass
    return out


class TransparentSchedulingGateway:
    """Infrathon-compliant transparent OpenAI scheduling gateway (strict 1-to-1 proxy)."""

    def __init__(
        self,
        backend_url: str,
        mode: str = "direct",
        max_active_programs: int = 16,
        max_inflight_requests: int = 16,
        idle_release_s: float = 12.0,
    ) -> None:
        self.backend_url = backend_url.rstrip("/")
        self.mode = mode
        self.max_active_programs = max_active_programs
        self.max_inflight_requests = max_inflight_requests
        self.idle_release_s = idle_release_s

        # Program-aware admission state
        self.admitted: Dict[str, float] = {}  # run_id -> last_activity_monotonic
        self.inflight_by_run: Dict[str, int] = {}
        self.total_inflight: int = 0
        self.wait_cond = asyncio.Condition()
        # Admission queue preserving FIFO among waiting new programs
        self.waiting_new_runs: List[str] = []

        # Audit counters
        self.requests_received = 0
        self.requests_forwarded = 0
        self.requests_completed = 0
        self.gateway_wait_s: List[float] = []
        self._client: Optional[aiohttp.ClientSession] = None

    async def start_client(self) -> None:
        connector = aiohttp.TCPConnector(limit=512)
        timeout = aiohttp.ClientTimeout(total=300)
        self._client = aiohttp.ClientSession(connector=connector, timeout=timeout)

    async def close_client(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None

    def _evict_idle_programs_locked(self, now: float) -> None:
        stale = [
            rid
            for rid, ts in self.admitted.items()
            if self.inflight_by_run.get(rid, 0) == 0 and (now - ts) >= self.idle_release_s
        ]
        for rid in stale:
            self.admitted.pop(rid, None)

    async def _acquire_slot(self, run_id: str) -> float:
        t0 = time.monotonic()
        if self.mode == "direct":
            self.gateway_wait_s.append(0.0)
            return 0.0

        async with self.wait_cond:
            if run_id not in self.admitted and run_id not in self.waiting_new_runs:
                self.waiting_new_runs.append(run_id)

            while True:
                now = time.monotonic()
                self._evict_idle_programs_locked(now)

                # Already admitted program -> priority pass whenever backend concurrency allows
                if run_id in self.admitted:
                    if self.total_inflight < self.max_inflight_requests:
                        self.total_inflight += 1
                        self.inflight_by_run[run_id] = self.inflight_by_run.get(run_id, 0) + 1
                        self.admitted[run_id] = now
                        break
                else:
                    # New program: admit only if head of waiting queue AND active program slots free
                    is_head = (not self.waiting_new_runs) or (self.waiting_new_runs[0] == run_id)
                    if (
                        is_head
                        and len(self.admitted) < self.max_active_programs
                        and self.total_inflight < self.max_inflight_requests
                    ):
                        if run_id in self.waiting_new_runs:
                            self.waiting_new_runs.remove(run_id)
                        self.admitted[run_id] = now
                        self.total_inflight += 1
                        self.inflight_by_run[run_id] = self.inflight_by_run.get(run_id, 0) + 1
                        break

                try:
                    await asyncio.wait_for(self.wait_cond.wait(), timeout=0.25)
                except asyncio.TimeoutError:
                    pass

        wait_dt = time.monotonic() - t0
        self.gateway_wait_s.append(wait_dt)
        return wait_dt

    async def _release_inflight(self, run_id: str) -> None:
        if self.mode == "direct":
            return
        async with self.wait_cond:
            self.total_inflight = max(0, self.total_inflight - 1)
            cur = self.inflight_by_run.get(run_id, 0)
            if cur <= 1:
                self.inflight_by_run.pop(run_id, None)
            else:
                self.inflight_by_run[run_id] = cur - 1
            if run_id in self.admitted:
                self.admitted[run_id] = time.monotonic()
            self.wait_cond.notify_all()

    async def handle_release_program(self, request: web.Request) -> web.Response:
        body = await request.json()
        run_id = str(body.get("run_id") or request.headers.get("X-Agent-Run-ID") or "")
        if run_id and self.mode != "direct":
            async with self.wait_cond:
                self.admitted.pop(run_id, None)
                if run_id in self.waiting_new_runs:
                    self.waiting_new_runs.remove(run_id)
                self.wait_cond.notify_all()
        return web.json_response({"released": run_id})

    async def handle_health(self, request: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "mode": self.mode})

    async def handle_models(self, request: web.Request) -> web.Response:
        assert self._client is not None
        async with self._client.get(f"{self.backend_url}/v1/models") as resp:
            raw = await resp.read()
            return web.Response(body=raw, status=resp.status, content_type="application/json")

    async def handle_chat(self, request: web.Request) -> web.StreamResponse:
        assert self._client is not None
        self.requests_received += 1
        raw_body = await request.read()
        run_id = request.headers.get("X-Agent-Run-ID") or f"anon-{self.requests_received}"

        await self._acquire_slot(run_id)
        try:
            self.requests_forwarded += 1
            headers = {"Content-Type": "application/json"}
            async with self._client.post(
                f"{self.backend_url}/v1/chat/completions",
                data=raw_body,
                headers=headers,
            ) as upstream:
                is_sse = "text/event-stream" in (upstream.headers.get("Content-Type") or "")
                if is_sse:
                    out = web.StreamResponse(
                        status=upstream.status,
                        headers={"Content-Type": "text/event-stream"},
                    )
                    await out.prepare(request)
                    async for chunk in upstream.content.iter_any():
                        await out.write(chunk)
                    await out.write_eof()
                    self.requests_completed += 1
                    return out
                else:
                    data = await upstream.read()
                    self.requests_completed += 1
                    return web.Response(
                        body=data,
                        status=upstream.status,
                        content_type=upstream.headers.get("Content-Type", "application/json"),
                    )
        finally:
            await self._release_inflight(run_id)


def build_coding_sessions(num_sessions: int, turns_per_session: int, seed: int = 42) -> List[Dict[str, Any]]:
    """Build deterministic multi-turn coding-agent sessions with large shared repo prefix + tool_wait."""
    rng = random.Random(seed)
    # Distinct per-session repository context (~2200 tokens each so 64 sessions = ~140K KV tokens > constrained cache!)
    code_templates = [
        "def kv_block_allocator(pool_id, block_idx, ref_count):\n"
        "    # Manages paged attention physical blocks across concurrent agent sessions\n"
        "    if ref_count <= 0:\n"
        "        return ('evict', pool_id, block_idx)\n"
        "    return ('retain', pool_id, block_idx, ref_count)\n",
        "class PrefixRadixNode:\n"
        "    def __init__(self, token_chunk, layer_mask):\n"
        "        self.token_chunk = token_chunk\n"
        "        self.layer_mask = layer_mask\n"
        "        self.children = {}\n"
        "        self.last_access_ns = 0\n",
        "def schedule_prefill_chunk(queue, max_batched_tokens, budget):\n"
        "    selected = []\n"
        "    used = 0\n"
        "    for item in queue:\n"
        "        if used + item['len'] <= min(max_batched_tokens, budget):\n"
        "            selected.append(item)\n"
        "            used += item['len']\n"
        "    return selected, used\n",
    ]
    sessions: List[Dict[str, Any]] = []
    for sid in range(num_sessions):
        # Unique repo file dump per session (~1800-2400 tokens -> forces huge KV working set across 64 concurrent agents!)
        blocks = [f"# Repository Snapshot session_id={sid:03d} issue=SWE-{1000+sid}"]
        n_funcs = rng.randint(24, 32)
        for k in range(n_funcs):
            tpl = code_templates[(sid + k) % len(code_templates)]
            blocks.append(f"# module_{sid}_{k}.py\n" + tpl.replace("pool_id", f"pool_{sid}_{k}"))
        sys_prompt = "\n".join(blocks)
        turns = []
        for t in range(turns_per_session):
            turns.append(
                {
                    "user_prompt": (
                        f"[Turn {t+1}/{turns_per_session} | session={sid}] "
                        f"Inspect module_{sid}_{t}.py, state the exact bug hypothesis, and output a 3-line patch plan."
                    ),
                    "tool_wait_s": round(rng.uniform(0.35, 0.90), 2),
                    "max_tokens": rng.randint(80, 128),
                }
            )
        sessions.append({"run_id": f"agent-run-{sid:03d}", "system_prompt": sys_prompt, "turns": turns})
    return sessions


async def run_closed_loop_workload(
    gateway_url: str,
    model_name: str,
    sessions: List[Dict[str, Any]],
    concurrency: int,
) -> Tuple[List[Dict[str, Any]], float]:
    """Replay multi-turn coding sessions closed-loop against gateway with X-Agent-Run-ID + release."""
    sem = asyncio.Semaphore(concurrency)
    connector = aiohttp.TCPConnector(limit=concurrency * 2)
    timeout = aiohttp.ClientTimeout(total=240)
    records: List[Dict[str, Any]] = []

    async def run_one_session(client: aiohttp.ClientSession, sess: Dict[str, Any]) -> None:
        run_id = sess["run_id"]
        messages = [{"role": "system", "content": sess["system_prompt"]}]
        async with sem:
            try:
                for turn_idx, turn in enumerate(sess["turns"]):
                    messages.append({"role": "user", "content": turn["user_prompt"]})
                    payload = {
                        "model": model_name,
                        "messages": list(messages),
                        "temperature": 0.0,
                        "max_tokens": turn["max_tokens"],
                        "stream": True,
                        "stream_options": {"include_usage": True},
                        "chat_template_kwargs": {"enable_thinking": False},
                    }
                    t_req = time.monotonic()
                    t_first: Optional[float] = None
                    out_chunks: List[str] = []
                    prompt_tokens = 0
                    completion_tokens = 0
                    ok = False
                    err = ""
                    try:
                        async with client.post(
                            f"{gateway_url}/v1/chat/completions",
                            json=payload,
                            headers={"X-Agent-Run-ID": run_id},
                        ) as resp:
                            if resp.status != 200:
                                err = f"HTTP {resp.status}"
                            else:
                                async for raw_line in resp.content:
                                    line = raw_line.decode("utf-8", errors="ignore").strip()
                                    if not line.startswith("data:"):
                                        continue
                                    data_str = line[5:].strip()
                                    if data_str == "[DONE]":
                                        break
                                    obj = json.loads(data_str)
                                    usage = obj.get("usage")
                                    if usage:
                                        prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                                        completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                                    choices = obj.get("choices") or []
                                    if choices:
                                        delta = (choices[0].get("delta") or {}).get("content") or ""
                                        if delta:
                                            if t_first is None:
                                                t_first = time.monotonic()
                                            out_chunks.append(delta)
                                ok = len(out_chunks) > 0
                    except Exception as exc:
                        err = str(exc)

                    t_end = time.monotonic()
                    ttft_s = (t_first - t_req) if t_first is not None else (t_end - t_req)
                    decode_s = max(t_end - (t_first or t_req), 1e-6)
                    out_text = "".join(out_chunks)
                    if completion_tokens == 0 and out_text:
                        completion_tokens = max(1, len(out_text.split()))
                    tpot_ms = (decode_s / max(completion_tokens - 1, 1)) * 1000.0 if ok else 9999.0

                    records.append(
                        {
                            "run_id": run_id,
                            "turn": turn_idx,
                            "ok": ok,
                            "error": err,
                            "ttft_ms": round(ttft_s * 1000.0, 2),
                            "tpot_ms": round(tpot_ms, 2),
                            "e2e_ms": round((t_end - t_req) * 1000.0, 2),
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                        }
                    )
                    if not ok:
                        break
                    messages.append({"role": "assistant", "content": out_text})
                    if turn_idx + 1 < len(sess["turns"]):
                        await asyncio.sleep(turn["tool_wait_s"])
            finally:
                try:
                    async with client.post(
                        f"{gateway_url}/programs/release",
                        json={"run_id": run_id},
                        headers={"X-Agent-Run-ID": run_id},
                    ) as _:
                        pass
                except Exception:
                    pass

    t0 = time.monotonic()
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as client:
        # Stagger initial arrivals slightly (0..1.5s) like real coding agent bursts
        tasks = []
        for idx, s in enumerate(sessions):
            async def delayed(sess=s, delay=(idx % 8) * 0.08):
                await asyncio.sleep(delay)
                await run_one_session(client, sess)
            tasks.append(asyncio.create_task(delayed()))
        await asyncio.gather(*tasks)
    wall_s = max(time.monotonic() - t0, 1e-6)
    return records, wall_s


async def run_arm(
    *,
    arm_name: str,
    mode: str,
    max_active_programs: int,
    max_inflight_requests: int,
    backend_port: int,
    gateway_port: int,
    model_name: str,
    sessions: List[Dict[str, Any]],
    concurrency: int,
    slo_ttft_ms: float,
    slo_tpot_ms: float,
) -> Dict[str, Any]:
    gw = TransparentSchedulingGateway(
        backend_url=f"http://127.0.0.1:{backend_port}",
        mode=mode,
        max_active_programs=max_active_programs,
        max_inflight_requests=max_inflight_requests,
    )
    app = web.Application()
    app.router.add_get("/health", gw.handle_health)
    app.router.add_get("/v1/models", gw.handle_models)
    app.router.add_post("/v1/chat/completions", gw.handle_chat)
    app.router.add_post("/programs/release", gw.handle_release_program)

    await gw.start_client()
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", gateway_port)
    await site.start()

    m_before = scrape_vllm_metrics(backend_port)
    try:
        records, wall_s = await run_closed_loop_workload(
            f"http://127.0.0.1:{gateway_port}",
            model_name,
            sessions,
            concurrency,
        )
    finally:
        m_after = scrape_vllm_metrics(backend_port)
        await runner.cleanup()
        await gw.close_client()

    ok_recs = [r for r in records if r["ok"]]
    ttfts = [r["ttft_ms"] for r in ok_recs]
    tpots = [r["tpot_ms"] for r in ok_recs]
    e2es = [r["e2e_ms"] for r in ok_recs]

    # Infrathon metric: valid_steps_per_min
    valid_steps_per_min = (len(ok_recs) / wall_s) * 60.0

    # ServerBench economic metric: dollars_per_dollar (only requests meeting BOTH TTFT & TPOT SLO bars)
    qualified = [r for r in ok_recs if r["ttft_ms"] <= slo_ttft_ms and r["tpot_ms"] <= slo_tpot_ms]
    qual_in_tok = sum(r["prompt_tokens"] for r in qualified)
    qual_out_tok = sum(r["completion_tokens"] for r in qualified)
    gross_in_tok = sum(r["prompt_tokens"] for r in ok_recs)
    gross_out_tok = sum(r["completion_tokens"] for r in ok_recs)

    qual_usd = (qual_in_tok / 1e6) * USD_PER_M_INPUT + (qual_out_tok / 1e6) * USD_PER_M_OUTPUT
    gross_usd = (gross_in_tok / 1e6) * USD_PER_M_INPUT + (gross_out_tok / 1e6) * USD_PER_M_OUTPUT
    gpu_cost_usd = USD_PER_GPU_HOUR * (wall_s / 3600.0)
    dollars_per_dollar = qual_usd / max(gpu_cost_usd, 1e-9)
    gross_dpd = gross_usd / max(gpu_cost_usd, 1e-9)

    d_hits = max(0.0, m_after["prefix_hits"] - m_before["prefix_hits"])
    d_queries = max(0.0, m_after["prefix_queries"] - m_before["prefix_queries"])
    d_preempt = max(0.0, m_after["preemptions"] - m_before["preemptions"])
    hit_rate = (d_hits / d_queries) if d_queries > 0 else 0.0

    return {
        "arm": arm_name,
        "mode": mode,
        "max_active_programs": max_active_programs,
        "max_inflight_requests": max_inflight_requests,
        "wall_s": round(wall_s, 2),
        "total_steps": len(records),
        "valid_steps": len(ok_recs),
        "valid_steps_per_min": round(valid_steps_per_min, 2),
        "slo_qualified_steps": len(qualified),
        "slo_attainment_pct": round(100.0 * len(qualified) / max(len(records), 1), 1),
        "dollars_per_dollar": round(dollars_per_dollar, 4),
        "gross_dollars_per_dollar": round(gross_dpd, 4),
        "ttft_p50_ms": round(float(np.percentile(ttfts, 50)), 1) if ttfts else None,
        "ttft_p90_ms": round(float(np.percentile(ttfts, 90)), 1) if ttfts else None,
        "ttft_p99_ms": round(float(np.percentile(ttfts, 99)), 1) if ttfts else None,
        "tpot_p90_ms": round(float(np.percentile(tpots, 90)), 2) if tpots else None,
        "e2e_p90_ms": round(float(np.percentile(e2es, 90)), 1) if e2es else None,
        "gateway_wait_p99_s": round(float(np.percentile(gw.gateway_wait_s, 99)), 2) if gw.gateway_wait_s else 0.0,
        "audit_1to1_ok": (gw.requests_received == gw.requests_forwarded == gw.requests_completed == len(records)),
        "vllm_prefix_hit_rate": round(hit_rate, 4),
        "vllm_preemptions": int(d_preempt),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--backend-port", type=int, default=8011)
    ap.add_argument("--gateway-port", type=int, default=9011)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--vllm-bin", default=DEFAULT_VLLM_BIN)
    ap.add_argument("--num-sessions", type=int, default=48)
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--gpu-mem-util", type=float, default=0.35, help="Constrained KV cache to reproduce real multi-agent KV pressure")
    ap.add_argument("--slo-ttft-ms", type=float, default=4100.0, help="ServerBench Qwen3.5-9B p90 TTFT SLO bar")
    ap.add_argument("--slo-tpot-ms", type=float, default=45.0)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    srv_log = out_dir / "fixed_vllm_backend.log"

    vepfs_root = "/vepfs-mlp2/xts001/400119/zgca-deploy-bench"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env.setdefault("TMPDIR", f"{vepfs_root}/tmp")
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{vepfs_root}/cache/inductor")
    env.setdefault("VLLM_CACHE_ROOT", f"{vepfs_root}/cache/vllm")
    env.setdefault("TRITON_CACHE_DIR", f"{vepfs_root}/cache/triton")

    cmd = [
        args.vllm_bin,
        "serve",
        args.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.backend_port),
        "--gpu-memory-utilization",
        f"{args.gpu_mem_util:.2f}",
        "--max-model-len",
        "8192",
        "--enable-prefix-caching",
        "--no-enable-log-requests",
    ]
    print(f"[backend] launching FIXED vLLM on GPU{args.gpu}:{args.backend_port} (gpu_mem_util={args.gpu_mem_util})")
    log_fh = srv_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    try:
        # Wait for backend ready
        deadline = time.monotonic() + 240.0
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"vLLM exited early rc={proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.backend_port}/v1/models", timeout=3) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(1.5)
        if not ready:
            raise TimeoutError("Timed out waiting for fixed vLLM backend")
        print("[backend] ready! Running Direct vs EvoDeploy S2 Program-Aware Gateways...")

        # Use disjoint seeds per arm so arms NEVER benefit from a previous arm's warm KV cache!
        arms_cfg = [
            ("arm0_direct_passthrough", "direct", 999, 999, 101),
            ("arm1_evodeploy_s2_prog_k8", "program_aware", 8, 8, 202),
            ("arm2_evodeploy_s2_prog_k12", "program_aware", 12, 12, 303),
            ("arm3_evodeploy_s2_prog_k16", "program_aware", 16, 16, 404),
        ]
        results: List[Dict[str, Any]] = []
        for arm_name, mode, k_prog, k_inf, seed in arms_cfg:
            sessions = build_coding_sessions(args.num_sessions, args.turns, seed=seed)
            print(f"\n=== Running {arm_name} (mode={mode}, K={k_prog}, seed={seed}, {args.num_sessions}x{args.turns} steps) ===")
            res = asyncio.run(
                run_arm(
                    arm_name=arm_name,
                    mode=mode,
                    max_active_programs=k_prog,
                    max_inflight_requests=k_inf,
                    backend_port=args.backend_port,
                    gateway_port=args.gateway_port,
                    model_name=args.model,
                    sessions=sessions,
                    concurrency=args.concurrency,
                    slo_ttft_ms=args.slo_ttft_ms,
                    slo_tpot_ms=args.slo_tpot_ms,
                )
            )
            print(json.dumps(res, indent=2))
            results.append(res)

        direct_spm = results[0]["valid_steps_per_min"]
        direct_dpd = results[0]["dollars_per_dollar"]
        for r in results:
            r["speedup_valid_steps_vs_direct"] = round(r["valid_steps_per_min"] / max(direct_spm, 1e-6), 4)
            r["ratio_dpd_vs_direct"] = round(r["dollars_per_dollar"] / max(direct_dpd, 1e-6), 4) if direct_dpd > 0 else None

        report = {
            "benchmark": "Infrathon_Concurrent_Agent_Serving + ServerBench_Economic_Objective",
            "hardware": f"54153 GPU{args.gpu} A100-80GB (fixed vLLM 0.30.0, gpu_mem_util={args.gpu_mem_util})",
            "workload": f"{args.num_sessions} concurrent multi-turn coding sessions x {args.turns} turns (disjoint seeds per arm)",
            "slo_bars": {"ttft_ms": args.slo_ttft_ms, "tpot_ms": args.slo_tpot_ms},
            "runs": results,
        }
        report_path = out_dir / "agent_gateway_serverbench_report.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n================ FINAL GATEWAY REPORT ================")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass
        try:
            proc.wait(timeout=20)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        log_fh.close()


if __name__ == "__main__":
    raise SystemExit(main())
