"""EvoDeploy S2 Closed-Loop Evolution on Concurrent Agent Serving + ServerBench Economic Objective.

Runs live GPU0 Qwen3.5-4B (guided_json Steer + Critique) evolving `AgentGatewayPolicy`
against a FIXED isolated vLLM 0.30.0 backend on 54153 GPU1.
Evaluates every candidate through:
  - Stage 1 (0 GPU, <10ms): deterministic liveness & transparency bounds smoke
  - Stage 2 (Real GPU1 vLLM): closed-loop 48-session x 4-turn heterogeneous coding workload
    with disjoint random seeds per round, measuring:
      * Infrathon `valid_steps_per_min` & 1-to-1 request audit
      * ServerBench `dollars_per_dollar` (p90 TTFT & TPOT SLO-qualified)
      * Real Prometheus `vllm:prefix_cache_hits_total` & `vllm:num_preemptions_total`
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import signal
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
from aiohttp import web
import numpy as np

from evoinfra.s2_targets.agent_gateway_policy import (
    AgentGatewayPolicy,
    PolicyConfig,
    WaitingRequest,
    run_stage1_smoke,
)


DEFAULT_MODEL = "/vepfs-mlp2/xts001/400119/zgca-deploy-bench/models/Qwen3-8B-ms"
DEFAULT_VLLM_BIN = "/vepfs-mlp2/xts001/400119/autofigure_repro/.venv-vllm/bin/vllm"
DEFAULT_SLM_URL = "http://127.0.0.1:8020/v1"
DEFAULT_SLM_MODEL = "qwen3.5-4b"

USD_PER_M_INPUT = 0.1044
USD_PER_M_OUTPUT = 0.1855
USD_PER_GPU_HOUR = 1.64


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


class EvolvableGatewayServer:
    """Transparent 1-to-1 HTTP gateway powered by an evolvable `AgentGatewayPolicy`."""

    def __init__(self, backend_url: str, policy_cfg: PolicyConfig) -> None:
        self.backend_url = backend_url.rstrip("/")
        self.policy = AgentGatewayPolicy(policy_cfg)
        self.wait_cond = asyncio.Condition()
        self.waiting: List[WaitingRequest] = []
        self.granted_events: Dict[int, asyncio.Event] = {}
        self.turn_counter: Dict[str, int] = {}
        self._next_req_id = 0

        # Audit & telemetry
        self.requests_received = 0
        self.requests_forwarded = 0
        self.requests_completed = 0
        self.gateway_wait_s: List[float] = []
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

    async def _acquire(self, run_id: str, prompt_bytes: int) -> float:
        t0 = time.monotonic()
        ev = asyncio.Event()
        async with self.wait_cond:
            self._next_req_id += 1
            rid_num = self._next_req_id
            turn_idx = self.turn_counter.get(run_id, 0)
            self.turn_counter[run_id] = turn_idx + 1
            req = WaitingRequest(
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
        dt = time.monotonic() - t0
        self.gateway_wait_s.append(dt)
        return dt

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

    async def handle_health(self, request: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "policy": self.policy.cfg.to_dict()})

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

        await self._acquire(run_id, len(raw_body))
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
                    try:
                        async for chunk in upstream.content.iter_any():
                            await out.write(chunk)
                        await out.write_eof()
                    except (ConnectionResetError, aiohttp.ClientConnectionResetError):
                        pass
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


def build_heterogeneous_sessions(num_sessions: int, turns: int, seed: int) -> List[Dict[str, Any]]:
    """Heterogeneous multi-turn coding sessions (varying repo prefix 1.4K–3.0K tokens + tool_wait)."""
    rng = random.Random(seed)
    templates = [
        "def allocate_kv_page(pool_id, seq_id, block_idx):\n"
        "    # Allocates paged KV cache block for multi-turn coding agent\n"
        "    if block_idx < 0:\n        raise ValueError('bad block')\n"
        "    return {'pool': pool_id, 'seq': seq_id, 'blk': block_idx}\n",
        "class SessionPrefixTracker:\n"
        "    def __init__(self, run_id, max_blocks):\n"
        "        self.run_id = run_id\n        self.max_blocks = max_blocks\n"
        "        self.hot_hashes = []\n",
        "def merge_chunked_prefill(batch, token_budget):\n"
        "    out, acc = [], 0\n"
        "    for req in batch:\n        if acc + req['n'] <= token_budget:\n"
        "            out.append(req); acc += req['n']\n    return out\n",
    ]
    sessions: List[Dict[str, Any]] = []
    for sid in range(num_sessions):
        # Mix medium and heavy coding sessions (heterogeneous context lengths!)
        n_funcs = rng.choice([18, 24, 30, 38])
        blocks = [f"# Coding Repo Snapshot seed={seed} session={sid:03d}"]
        for k in range(n_funcs):
            tpl = templates[(sid + k) % len(templates)]
            blocks.append(f"# file_{seed}_{sid}_{k}.py\n" + tpl.replace("pool_id", f"p_{seed}_{sid}_{k}"))
        sys_prompt = "\n".join(blocks)
        t_list = []
        for t in range(turns):
            t_list.append(
                {
                    "user_prompt": (
                        f"[Turn {t+1}/{turns} | sess={sid}] Analyze file_{seed}_{sid}_{t}.py and give a concise 3-line patch."
                    ),
                    "tool_wait_s": round(rng.uniform(0.35, 0.95), 2),
                    "max_tokens": rng.randint(80, 128),
                }
            )
        sessions.append({"run_id": f"s{seed}-agent-{sid:03d}", "system_prompt": sys_prompt, "turns": t_list})
    return sessions


async def replay_sessions(
    gateway_url: str, model_name: str, sessions: List[Dict[str, Any]], concurrency: int
) -> Tuple[List[Dict[str, Any]], float]:
    sem = asyncio.Semaphore(concurrency)
    connector = aiohttp.TCPConnector(limit=concurrency * 2)
    timeout = aiohttp.ClientTimeout(total=240)
    records: List[Dict[str, Any]] = []

    async def one_sess(client: aiohttp.ClientSession, sess: Dict[str, Any]) -> None:
        run_id = sess["run_id"]
        msgs = [{"role": "system", "content": sess["system_prompt"]}]
        async with sem:
            try:
                for t_idx, turn in enumerate(sess["turns"]):
                    msgs.append({"role": "user", "content": turn["user_prompt"]})
                    payload = {
                        "model": model_name,
                        "messages": list(msgs),
                        "temperature": 0.0,
                        "max_tokens": turn["max_tokens"],
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    }
                    if "qwen" in model_name.lower():
                        payload["chat_template_kwargs"] = {"enable_thinking": False}
                    t_req = time.monotonic()
                    t_first: Optional[float] = None
                    chunks: List[str] = []
                    p_tok = 0
                    c_tok = 0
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
                                    u = obj.get("usage")
                                    if u:
                                        p_tok = int(u.get("prompt_tokens") or p_tok)
                                        c_tok = int(u.get("completion_tokens") or c_tok)
                                    ch = obj.get("choices") or []
                                    if ch:
                                        delta = (ch[0].get("delta") or {}).get("content") or ""
                                        if delta:
                                            if t_first is None:
                                                t_first = time.monotonic()
                                            chunks.append(delta)
                                ok = len(chunks) > 0
                    except Exception as exc:
                        err = str(exc)

                    t_end = time.monotonic()
                    ttft_ms = ((t_first - t_req) if t_first is not None else (t_end - t_req)) * 1000.0
                    dec_s = max(t_end - (t_first or t_req), 1e-6)
                    out_txt = "".join(chunks)
                    if c_tok == 0 and out_txt:
                        c_tok = max(1, len(out_txt.split()))
                    tpot_ms = (dec_s / max(c_tok - 1, 1)) * 1000.0 if ok else 9999.0
                    records.append(
                        {
                            "run_id": run_id,
                            "turn": t_idx,
                            "ok": ok,
                            "error": err,
                            "ttft_ms": round(ttft_ms, 2),
                            "tpot_ms": round(tpot_ms, 2),
                            "e2e_ms": round((t_end - t_req) * 1000.0, 2),
                            "prompt_tokens": p_tok,
                            "completion_tokens": c_tok,
                        }
                    )
                    if not ok:
                        break
                    msgs.append({"role": "assistant", "content": out_txt})
                    if t_idx + 1 < len(sess["turns"]):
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
        tasks = []
        for idx, s in enumerate(sessions):
            async def delayed(sess=s, delay=(idx % 8) * 0.08):
                await asyncio.sleep(delay)
                await one_sess(client, sess)
            tasks.append(asyncio.create_task(delayed()))
        await asyncio.gather(*tasks)
    return records, max(time.monotonic() - t0, 1e-6)


async def evaluate_policy_live(
    *,
    tag: str,
    cfg: PolicyConfig,
    backend_port: int,
    gateway_port: int,
    model_name: str,
    sessions: List[Dict[str, Any]],
    concurrency: int,
    slo_ttft_ms: float,
    slo_tpot_ms: float,
) -> Dict[str, Any]:
    smoke = run_stage1_smoke(cfg)
    if not smoke["ok"]:
        return {"tag": tag, "policy": cfg.to_dict(), "ok": False, "stage": "stage1_smoke", "error": smoke["error"]}

    gw = EvolvableGatewayServer(f"http://127.0.0.1:{backend_port}", cfg)
    app = web.Application()
    app.router.add_get("/health", gw.handle_health)
    app.router.add_get("/v1/models", gw.handle_models)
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
            f"http://127.0.0.1:{gateway_port}", model_name, sessions, concurrency
        )
    finally:
        m_after = scrape_vllm_metrics(backend_port)
        await runner.cleanup()
        await gw.stop()

    ok_recs = [r for r in records if r["ok"]]
    ttfts = [r["ttft_ms"] for r in ok_recs]
    tpots = [r["tpot_ms"] for r in ok_recs]

    valid_steps_per_min = (len(ok_recs) / wall_s) * 60.0
    qualified = [r for r in ok_recs if r["ttft_ms"] <= slo_ttft_ms and r["tpot_ms"] <= slo_tpot_ms]
    qual_usd = (
        (sum(r["prompt_tokens"] for r in qualified) / 1e6) * USD_PER_M_INPUT
        + (sum(r["completion_tokens"] for r in qualified) / 1e6) * USD_PER_M_OUTPUT
    )
    gpu_cost_usd = USD_PER_GPU_HOUR * (wall_s / 3600.0)
    dpd = qual_usd / max(gpu_cost_usd, 1e-9)

    d_hits = max(0.0, m_after["prefix_hits"] - m_before["prefix_hits"])
    d_queries = max(0.0, m_after["prefix_queries"] - m_before["prefix_queries"])
    d_preempt = max(0.0, m_after["preemptions"] - m_before["preemptions"])
    hit_rate = (d_hits / d_queries) if d_queries > 0 else 0.0

    # Composite objective rewarding BOTH Infrathon throughput AND ServerBench economic SLO value!
    gw_wait_p99 = float(np.percentile(gw.gateway_wait_s, 99)) if gw.gateway_wait_s else 0.0
    audit_ok = (gw.requests_received == gw.requests_forwarded == gw.requests_completed == len(records))
    composite_score = round((valid_steps_per_min / 300.0) * 0.5 + (dpd / 3.0) * 0.5, 4) if audit_ok else 0.0

    return {
        "tag": tag,
        "ok": audit_ok and len(ok_recs) == len(records),
        "policy": cfg.to_dict(),
        "wall_s": round(wall_s, 2),
        "valid_steps": len(ok_recs),
        "total_steps": len(records),
        "valid_steps_per_min": round(valid_steps_per_min, 2),
        "slo_attainment_pct": round(100.0 * len(qualified) / max(len(records), 1), 1),
        "dollars_per_dollar": round(dpd, 4),
        "composite_score": composite_score,
        "ttft_p50_ms": round(float(np.percentile(ttfts, 50)), 1) if ttfts else None,
        "ttft_p90_ms": round(float(np.percentile(ttfts, 90)), 1) if ttfts else None,
        "tpot_p90_ms": round(float(np.percentile(tpots, 90)), 2) if tpots else None,
        "gateway_wait_p99_s": round(gw_wait_p99, 2),
        "audit_1to1_ok": audit_ok,
        "vllm_prefix_hit_rate": round(hit_rate, 4),
        "vllm_preemptions": int(d_preempt),
    }


def slm_evolve_gateway_policy(
    *,
    slm_url: str,
    slm_model: str,
    history: List[Dict[str, Any]],
    round_idx: int,
) -> Tuple[PolicyConfig, str]:
    """GPU0 Qwen3.5-4B guided_json Steer+Critique proposing the next S2 gateway policy."""
    schema = {
        "type": "object",
        "properties": {
            "critique_of_previous": {"type": "string"},
            "hypothesis": {"type": "string"},
            "mode": {"type": "string", "enum": ["program_aware", "kv_budget_aware"]},
            "max_active_programs": {"type": "integer", "enum": [12, 16, 20, 24, 28, 32]},
            "max_inflight_requests": {"type": "integer", "enum": [12, 16, 20, 24, 28]},
            "kv_budget_bytes": {"type": "integer", "enum": [140000, 180000, 220000, 260000, 320000]},
            "priority_rule": {
                "type": "string",
                "enum": ["admitted_fifo", "deepest_turn_first", "shortest_prompt_first"],
            },
            "idle_release_s": {"type": "number", "enum": [6.0, 10.0, 15.0]},
            "starvation_age_s": {"type": "number", "enum": [10.0, 16.0, 24.0]},
        },
        "required": [
            "critique_of_previous",
            "hypothesis",
            "mode",
            "max_active_programs",
            "max_inflight_requests",
            "kv_budget_bytes",
            "priority_rule",
            "idle_release_s",
            "starvation_age_s",
        ],
        "additionalProperties": False,
    }
    hist_txt = "\n".join(
        f"- {h['tag']}: policy={json.dumps(h['policy'])} | "
        f"valid_steps/min={h.get('valid_steps_per_min')} | dollars/$={h.get('dollars_per_dollar')} | "
        f"SLO%={h.get('slo_attainment_pct')} | ttft_p50={h.get('ttft_p50_ms')}ms | ttft_p90={h.get('ttft_p90_ms')}ms | "
        f"tpot_p90={h.get('tpot_p90_ms')}ms | gw_wait_p99={h.get('gateway_wait_p99_s')}s | "
        f"prefix_hit={h.get('vllm_prefix_hit_rate')} | preempts={h.get('vllm_preemptions')}"
        for h in history
    )
    prompt = (
        f"You are EvoDeploy's S2 Middleware Evolution Strategist (Round {round_idx}).\n"
        "System: 48 concurrent multi-turn coding agents (4 turns, heterogeneous 1.4K-3.0K context, 0.35-0.95s tool_wait) "
        "hitting a FIXED vLLM 0.30.0 backend on 1xA100-80GB with constrained KV cache (~60K token capacity).\n"
        "Goal: JOINTLY MAXIMIZE Infrathon `valid_steps_per_min` AND ServerBench `dollars_per_dollar` "
        "(requires TTFT <= 4100 ms AND TPOT <= 45 ms per request).\n"
        "Key systems trade-offs:\n"
        "- If max_active_programs is too large (>KV capacity), prefix_hit collapses and preemptions spike.\n"
        "- If max_active_programs is too small, gateway_wait_p99 increases and GPU idles during tool_wait.\n"
        "- Decoupling max_active_programs > max_inflight_requests (e.g., 20-28 admitted programs, 16-20 inflight) "
        "lets tool_wait gaps be filled by other warm admitted sessions while keeping TPOT < 45ms!\n"
        "- priority_rule='deepest_turn_first' finishes turn 3/4 sessions first so their KV blocks release faster, cutting gateway wait!\n"
        "- Do NOT repeat an already-tried policy.\n"
        f"Real 54153 GPU1 history:\n{hist_txt}\n"
        "Output JSON matching the schema with the highest-gain next S2 policy."
    )
    payload = {
        "model": slm_model,
        "messages": [
            {"role": "system", "content": "Output only valid JSON matching the schema. No markdown."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.3,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "s2_gateway_steer", "schema": schema, "strict": True},
        },
    }
    req = urllib.request.Request(
        f"{slm_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60.0) as resp:
        raw = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"]
    d = json.loads(raw)
    note = f"Critique: {d.pop('critique_of_previous', '')} | Hypothesis: {d.pop('hypothesis', '')}"
    cfg = PolicyConfig(
        mode=str(d["mode"]),
        max_active_programs=int(d["max_active_programs"]),
        max_inflight_requests=int(d["max_inflight_requests"]),
        kv_budget_bytes=int(d["kv_budget_bytes"]),
        priority_rule=str(d["priority_rule"]),
        idle_release_s=float(d["idle_release_s"]),
        starvation_age_s=float(d["starvation_age_s"]),
    )
    return cfg, note


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--backend-port", type=int, default=8011)
    ap.add_argument("--gateway-port", type=int, default=9011)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--vllm-bin", default=DEFAULT_VLLM_BIN)
    ap.add_argument("--slm-url", default=DEFAULT_SLM_URL)
    ap.add_argument("--slm-model", default=DEFAULT_SLM_MODEL)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--num-sessions", type=int, default=48)
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--gpu-mem-util", type=float, default=0.32)
    ap.add_argument("--slo-ttft-ms", type=float, default=4100.0)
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
    print(f"[backend] launching FIXED vLLM on GPU{args.gpu}:{args.backend_port}")
    log_fh = srv_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    try:
        deadline = time.monotonic() + 240.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"vLLM exited early rc={proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.backend_port}/v1/models", timeout=3) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(1.5)
        else:
            raise TimeoutError("Timed out waiting for fixed vLLM")
        print("[backend] ready! Starting EvoDeploy S2 Gateway Evolution...")

        history: List[Dict[str, Any]] = []
        seen_sigs = set()

        # Round 0: Direct pass-through baseline
        base_cfg = PolicyConfig(mode="direct", max_active_programs=9999, max_inflight_requests=9999)
        r0 = asyncio.run(
            evaluate_policy_live(
                tag="r0_direct_baseline",
                cfg=base_cfg,
                backend_port=args.backend_port,
                gateway_port=args.gateway_port,
                model_name=args.model,
                sessions=build_heterogeneous_sessions(args.num_sessions, args.turns, seed=501),
                concurrency=args.concurrency,
                slo_ttft_ms=args.slo_ttft_ms,
                slo_tpot_ms=args.slo_tpot_ms,
            )
        )
        print(f"\n[R0 Direct] {json.dumps(r0)}")
        history.append(r0)
        seen_sigs.add(json.dumps(base_cfg.to_dict(), sort_keys=True))

        # Rounds 1..N: Live GPU0 Qwen3.5-4B guided_json S2 evolution
        for r in range(1, args.rounds + 1):
            cfg, note = slm_evolve_gateway_policy(
                slm_url=args.slm_url,
                slm_model=args.slm_model,
                history=history,
                round_idx=r,
            )
            sig = json.dumps(cfg.to_dict(), sort_keys=True)
            if sig in seen_sigs:
                # Mutate priority_rule / active_programs to avoid duplicate GPU run
                cfg.priority_rule = (
                    "deepest_turn_first" if cfg.priority_rule != "deepest_turn_first" else "shortest_prompt_first"
                )
                cfg.max_active_programs = min(32, cfg.max_active_programs + 4)
                note += " [dedup-mutated]"
            seen_sigs.add(json.dumps(cfg.to_dict(), sort_keys=True))
            print(f"\n[EvoDeploy S2 R{r}] {note}")
            print(f"[EvoDeploy S2 R{r}] Policy: {json.dumps(cfg.to_dict())}")
            res = asyncio.run(
                evaluate_policy_live(
                    tag=f"r{r}_evodeploy_s2",
                    cfg=cfg,
                    backend_port=args.backend_port,
                    gateway_port=args.gateway_port,
                    model_name=args.model,
                    sessions=build_heterogeneous_sessions(args.num_sessions, args.turns, seed=501 + r * 100),
                    concurrency=args.concurrency,
                    slo_ttft_ms=args.slo_ttft_ms,
                    slo_tpot_ms=args.slo_tpot_ms,
                )
            )
            res["slm_note"] = note
            print(f"[EvoDeploy S2 R{r}] RESULT: {json.dumps(res)}")
            history.append(res)

        direct_spm = history[0]["valid_steps_per_min"]
        direct_dpd = history[0]["dollars_per_dollar"]
        for h in history:
            h["speedup_valid_steps_vs_direct"] = round(h["valid_steps_per_min"] / max(direct_spm, 1e-6), 4)
            h["ratio_dpd_vs_direct"] = (
                round(h["dollars_per_dollar"] / max(direct_dpd, 1e-6), 4) if direct_dpd > 0 else None
            )

        best = max(history[1:], key=lambda x: x.get("composite_score", 0.0))
        report = {
            "benchmark": "EvoDeploy_S2_Agent_Gateway_Evolution (Infrathon + ServerBench)",
            "hardware": f"54153 GPU0=Qwen3.5-4B(SLM) + GPU1=A100-80GB(fixed vLLM 0.30.0, mem={args.gpu_mem_util})",
            "workload": f"{args.num_sessions} heterogeneous coding sessions x {args.turns} turns (disjoint seeds per round)",
            "best_round": best["tag"],
            "best_policy": best["policy"],
            "best_speedup_valid_steps": best["speedup_valid_steps_vs_direct"],
            "best_ratio_dpd": best["ratio_dpd_vs_direct"],
            "runs": history,
        }
        (out_dir / "s2_gateway_evolution_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("\n================ FINAL S2 EVOLUTION REPORT ================")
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
