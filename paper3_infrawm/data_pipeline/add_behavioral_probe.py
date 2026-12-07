#!/usr/bin/env python3
"""0-GPU 10ms Behavioral Execution-Trace Probe for S2 Gateway Policies.

Runs a fast, deterministic pure-Python discrete-event dry-run of each candidate
`AgentGatewayPolicy` on a lightweight 48x4 synthetic arrival queue (<10ms CPU, 0 GPU,
zero backend/engine knowledge) to capture its dynamic scheduling behavior:
  - active program occupancy (mean/p90/max)
  - inflight request occupancy (mean/p90/max)
  - estimated working-set KV bytes (mean/p90/max)
  - admission block rate & idle eviction count
  - warm-continuation priority ratio & deepest-turn dispatch ratio
  - simulated queue wait p50/p90 & total simulated drain steps

Augments every JSONL record in `paper3_infrawm/data/pools_v1/` with `exec_probe`.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def run_behavioral_probe(full_code: str) -> Dict[str, float]:
    """Deterministic <10ms CPU dry-run probing dynamic scheduling physics of an S2 policy."""
    fail_probe = {
        "probe_ok": 0.0,
        "probe_mean_active": 0.0,
        "probe_max_active": 0.0,
        "probe_mean_inflight": 0.0,
        "probe_max_inflight": 0.0,
        "probe_mean_kv_kb": 0.0,
        "probe_max_kv_kb": 0.0,
        "probe_admit_block_rate": 1.0,
        "probe_warm_priority_ratio": 0.0,
        "probe_deep_turn_ratio": 0.0,
        "probe_sim_wait_p50": 99.0,
        "probe_sim_wait_p90": 99.0,
        "probe_sim_drain_t": 999.0,
        "probe_utilization_proxy": 0.0,
        "probe_thrash_risk_proxy": 0.0,
    }
    try:
        with tempfile.TemporaryDirectory(prefix="p3_probe_") as td:
            mp = Path(td) / "cand_pol.py"
            mp.write_text(full_code, encoding="utf-8")
            spec = importlib.util.spec_from_file_location("p3_cand_pol", str(mp))
            if spec is None or spec.loader is None:
                return fail_probe
            mod = importlib.util.module_from_spec(spec)
            sys.modules["p3_cand_pol"] = mod
            spec.loader.exec_module(mod)
            pol_cls = mod.AgentGatewayPolicy
            cfg = pol_cls.build_default_policy_config()
            pol = pol_cls(cfg)
    except Exception:
        return fail_probe

    # Lightweight deterministic 48 sessions x 4 turns burst-with-tool-wait dry-run
    # Mirrors real prompt sizes (1.4K-3.2K tokens -> ~6K-13K bytes growing +2K/turn) & ~0.8s tool pauses
    n_sess, n_turns = 48, 4
    arrivals: List[Tuple[float, str, int, int]] = []
    for i in range(n_sess):
        # Burst arrival over first 3.5s
        t0 = (i % 16) * 0.08 + (i // 16) * 1.1
        p0 = 6000 + (i % 5) * 1600
        arrivals.append((t0, f"s{i}", p0, 0))
    arrivals.sort(key=lambda x: x[0])

    waiting: List[Any] = []
    inflight: List[Tuple[float, str, int, int]] = []
    turns_left = {f"s{i}": n_turns for i in range(n_sess)}
    next_req_id = 1
    arr_idx = 0
    now = 0.0
    dt = 0.15

    active_trace: List[int] = []
    inflight_trace: List[int] = []
    kv_kb_trace: List[float] = []
    waits: List[float] = []
    warm_choices = 0
    warm_opps = 0
    deep_choices = 0
    deep_opps = 0
    block_checks = 0
    blocked = 0
    served = 0

    for _tick in range(1800):
        # Inject arrived requests
        while arr_idx < len(arrivals) and arrivals[arr_idx][0] <= now:
            at, rid, pb, ti = arrivals[arr_idx]
            waiting.append(mod.WaitingRequest(req_id=next_req_id, run_id=rid, arrival_ts=at, prompt_bytes=pb, turn_index=ti))
            next_req_id += 1
            arr_idx += 1

        # Complete finished inflight requests (service time increases modestly with KV contention)
        done = [x for x in inflight if x[0] <= now]
        for fin_t, rid, pb, ti in done:
            inflight.remove((fin_t, rid, pb, ti))
            pol.on_request_done(rid, now)
            turns_left[rid] -= 1
            if turns_left[rid] > 0:
                # 0.75s simulated tool wait before next turn
                arrivals.append((now + 0.75, rid, pb + 2200, ti + 1))
                arrivals.sort(key=lambda x: x[0])
            else:
                pol.release_program(rid)

        # Dispatch loop
        for _d in range(32):
            if not waiting:
                break
            has_warm = any(r.run_id in pol.admitted_last_ts for r in waiting)
            has_cold = any(r.run_id not in pol.admitted_last_ts for r in waiting)
            max_turn_avail = max(r.turn_index for r in waiting)
            min_turn_avail = min(r.turn_index for r in waiting)
            block_checks += 1
            pick = pol.select_next(waiting, now)
            if pick is None:
                blocked += 1
                break
            if has_warm and has_cold:
                warm_opps += 1
                if pick.turn_index > 0:
                    warm_choices += 1
            if max_turn_avail > min_turn_avail:
                deep_opps += 1
                if pick.turn_index == max_turn_avail:
                    deep_choices += 1
            waiting.remove(pick)
            waits.append(max(0.0, now - pick.arrival_ts))
            served += 1
            # Service time proxy: base 0.35s + contention factor when active KV > 200KB
            cur_kv = sum(pol.admitted_bytes.values()) / 1024.0
            svc_t = 0.35 + (0.008 * len(inflight)) + (0.45 if cur_kv > 210.0 else 0.0)
            inflight.append((now + svc_t, pick.run_id, pick.prompt_bytes, pick.turn_index))

        if waiting or inflight or arr_idx < len(arrivals):
            n_act = len(pol.admitted_last_ts) if pol.cfg.mode != "direct" else len({x[1] for x in inflight})
            kv_kb = (sum(pol.admitted_bytes.values()) if pol.cfg.mode != "direct" else sum(x[2] for x in inflight)) / 1024.0
            active_trace.append(n_act)
            inflight_trace.append(len(inflight))
            kv_kb_trace.append(kv_kb)
        else:
            break
        now += dt

    if served < n_sess * n_turns:
        return fail_probe

    mean_act = float(np.mean(active_trace)) if active_trace else 0.0
    max_act = float(np.max(active_trace)) if active_trace else 0.0
    mean_inf = float(np.mean(inflight_trace)) if inflight_trace else 0.0
    max_inf = float(np.max(inflight_trace)) if inflight_trace else 0.0
    mean_kv = float(np.mean(kv_kb_trace)) if kv_kb_trace else 0.0
    max_kv = float(np.max(kv_kb_trace)) if kv_kb_trace else 0.0

    # Physical proxy: GPU utilization saturates around ~16-24 inflight, KV thrashing rises above ~220KB / >28 active
    util_proxy = min(1.0, mean_inf / 16.0)
    thrash_proxy = max(0.0, (max_kv - 210.0) / 200.0) + max(0.0, (max_act - 28.0) / 20.0)

    return {
        "probe_ok": 1.0,
        "probe_mean_active": round(mean_act, 3),
        "probe_max_active": round(max_act, 3),
        "probe_mean_inflight": round(mean_inf, 3),
        "probe_max_inflight": round(max_inf, 3),
        "probe_mean_kv_kb": round(mean_kv, 2),
        "probe_max_kv_kb": round(max_kv, 2),
        "probe_admit_block_rate": round(blocked / max(1, block_checks), 4),
        "probe_warm_priority_ratio": round(warm_choices / max(1, warm_opps), 4),
        "probe_deep_turn_ratio": round(deep_choices / max(1, deep_opps), 4),
        "probe_sim_wait_p50": round(float(np.percentile(waits, 50)), 3) if waits else 0.0,
        "probe_sim_wait_p90": round(float(np.percentile(waits, 90)), 3) if waits else 0.0,
        "probe_sim_drain_t": round(now, 2),
        "probe_utilization_proxy": round(util_proxy, 4),
        "probe_thrash_risk_proxy": round(thrash_proxy, 4),
    }


def main() -> None:
    pools_dir = Path(__file__).resolve().parents[1] / "data" / "pools_v1"
    t0 = time.perf_counter()
    total = 0
    for p in sorted(pools_dir.glob("*.jsonl")):
        rows = [json.loads(l) for l in p.open("r", encoding="utf-8") if l.strip()]
        out_rows = []
        for r in rows:
            r["exec_probe"] = run_behavioral_probe(r["candidate_code"])
            out_rows.append(r)
            total += 1
        with p.open("w", encoding="utf-8") as f:
            for r in out_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Probed {total} real-hardware candidates in {dt_ms:.1f} ms ({dt_ms/max(1,total):.2f} ms/candidate)!")


if __name__ == "__main__":
    main()
