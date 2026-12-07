#!/usr/bin/env python3
"""Phase 1B Real-Hardware Same-Anchor K=8 S2 Candidate-Pool Factory (EXP-P3-POOL-FACTORY-01).

Generates semantically diverse, executable S2 Python middleware patches inside the exact
EVOLVE-BLOCK of `evoinfra/s2_targets/agent_gateway_policy.py` and verifies EVERY candidate
on real GPU hardware via the frozen `eval_agent_gateway_s2.py` verifier.

Key anti-leakage & anti-shortcut properties:
  1. Same-Anchor Pools: all K=8 candidates in a pool share identical pre-execution
     `anchor_metrics` and `anchor_code`, eliminating Round-0 anchor shortcuts.
  2. Strict Family Disjointness:
     - Train/ID-Val families (8): static_program_cap, kv_byte_budget, remaining_turn_growth,
       turn_weighted_priority, two_tier_inflight, dynamic_idle_eviction, shortest_remaining_work,
       counterfactual_degradation (over-admission, starvation, inverted-turn bug, premature eviction,
       smoke-fail mutation).
     - Strictly Held-Out Unseen Families (4, NEVER in train): proportional_headroom_reserve,
       ewma_pressure_gate, deficit_round_robin_age, high_watermark_hysteresis.
  3. Crash-safe resumable JSONL output (flushes after every single verified candidate).
"""
from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICY_TEMPLATE_PATH = REPO_ROOT / "evoinfra" / "s2_targets" / "agent_gateway_policy.py"
EVAL_SCRIPT_PATH = REPO_ROOT / "evoinfra" / "s2_targets" / "eval_agent_gateway_s2.py"

HV_BOUNDS = {
    "valid_steps_per_min": (200.0, 700.0),
    "dollars_per_dollar": (0.05, 5.50),
    "ttft_p90_ms": (100.0, 20000.0),
}


def compute_hv3(metrics: Dict[str, Any], strict_pass: bool) -> float:
    if not strict_pass or not metrics:
        return 0.0
    steps = metrics.get("valid_steps_per_min")
    dpd = metrics.get("dollars_per_dollar")
    ttft = metrics.get("ttft_p90_ms")
    if steps is None or dpd is None or ttft is None:
        return 0.0
    s_lo, s_hi = HV_BOUNDS["valid_steps_per_min"]
    d_lo, d_hi = HV_BOUNDS["dollars_per_dollar"]
    t_lo, t_hi = HV_BOUNDS["ttft_p90_ms"]
    if steps <= s_lo or dpd <= d_lo or ttft >= t_hi:
        return 0.0
    x = max(0.0, min(1.0, (float(steps) - s_lo) / (s_hi - s_lo)))
    y = max(0.0, min(1.0, (float(dpd) - d_lo) / (d_hi - d_lo)))
    z = max(0.0, min(1.0, (t_hi - float(ttft)) / (t_hi - t_lo)))
    return round(x * y * z, 6)


def splice_evolve_block(template_src: str, new_block_body: str) -> str:
    m = re.search(r"([ \t]*# EVOLVE-BLOCK-START\n)(.*?)([ \t]*# EVOLVE-BLOCK-END)", template_src, flags=re.S)
    if not m:
        raise RuntimeError("EVOLVE-BLOCK markers not found in template")
    return template_src[: m.start(2)] + new_block_body.rstrip() + "\n" + template_src[m.start(3) :]


def extract_ast_features(code: str, anchor_code: str = "") -> Dict[str, float]:
    feats: Dict[str, float] = {
        "code_chars": float(len(code)),
        "code_lines": float(len(code.splitlines())),
        "ast_valid": 0.0,
        "n_funcs": 0.0,
        "n_classes": 0.0,
        "n_ifs": 0.0,
        "n_loops": 0.0,
        "n_assigns": 0.0,
        "n_calls": 0.0,
        "n_num_consts": 0.0,
        "max_num_const": 0.0,
        "min_pos_num_const": 0.0,
        "has_heapq": 1.0 if "heapq" in code else 0.0,
        "has_reserve_or_headroom": 1.0 if re.search(r"reserve|headroom|margin|growth", code, re.I) else 0.0,
        "has_turn_depth": 1.0 if re.search(r"turn|depth|stage", code, re.I) else 0.0,
        "has_kv_budget": 1.0 if re.search(r"kv|token|budget|cache|prefix", code, re.I) else 0.0,
        "has_in_flight": 1.0 if re.search(r"in_flight|inflight|max_active|admit", code, re.I) else 0.0,
        "diff_added_lines": 0.0,
        "diff_removed_lines": 0.0,
    }
    if anchor_code and code:
        diff = list(difflib.unified_diff(anchor_code.splitlines(), code.splitlines(), lineterm=""))
        feats["diff_added_lines"] = float(sum(1 for l in diff if l.startswith("+") and not l.startswith("+++")))
        feats["diff_removed_lines"] = float(sum(1 for l in diff if l.startswith("-") and not l.startswith("---")))
    try:
        tree = ast.parse(code)
        feats["ast_valid"] = 1.0
        nums: List[float] = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                feats["n_funcs"] += 1.0
            elif isinstance(node, ast.ClassDef):
                feats["n_classes"] += 1.0
            elif isinstance(node, ast.If):
                feats["n_ifs"] += 1.0
            elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                feats["n_loops"] += 1.0
            elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                feats["n_assigns"] += 1.0
            elif isinstance(node, ast.Call):
                feats["n_calls"] += 1.0
            elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                nums.append(float(node.value))
        feats["n_num_consts"] = float(len(nums))
        if nums:
            feats["max_num_const"] = max(nums)
            pos = [x for x in nums if x > 0]
            feats["min_pos_num_const"] = min(pos) if pos else 0.0
    except SyntaxError:
        pass
    return feats


def build_diff(anchor_code: str, cand_code: str, max_chars: int = 6000) -> str:
    lines = list(
        difflib.unified_diff(
            anchor_code.splitlines(),
            cand_code.splitlines(),
            fromfile="anchor.py",
            tofile="candidate.py",
            n=2,
            lineterm="",
        )
    )
    txt = "\n".join(lines)
    return (txt if txt.strip() else cand_code)[:max_chars]


# =====================================================================
# S2 EVOLVE-BLOCK Algorithmic Family Generators (8 Train + 4 Unseen)
# =====================================================================

def _render_standard_select(extra_admit_body: str, score_body: str, post_select_body: str = "") -> str:
    return f"""    @classmethod
    def build_default_policy_config(cls) -> PolicyConfig:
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
{extra_admit_body}

    def _score_request(self, req: WaitingRequest, is_admitted: bool, now: float) -> tuple:
{score_body}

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
        self.admitted_bytes[chosen.run_id] = max(self.admitted_bytes.get(chosen.run_id, 0), chosen.prompt_bytes)
        self.total_inflight += 1
        self.inflight_by_run[chosen.run_id] = self.inflight_by_run.get(chosen.run_id, 0) + 1
{post_select_body}
        return chosen
"""


def gen_train_family(family: str, rng: random.Random) -> Tuple[str, str]:
    """Generate an executable S2 EVOLVE-BLOCK from one of the 8 training families."""
    if family == "static_program_cap":
        kp = rng.choice([6, 10, 14, 18, 22, 26, 32, 42])
        ki = rng.choice([4, 8, 12, 16, 20, 24, 32])
        rule = rng.choice(["fifo", "admitted_fifo", "deepest_turn_first", "shortest_prompt_first"])
        idle = rng.choice([4.0, 8.0, 12.0, 18.0])
        starv = rng.choice([8.0, 14.0, 20.0])
        burst = rng.choice([0, 2, 4, 8])
        header = (
            f'    DEFAULT_MODE: str = "program_aware"\n'
            f"    DEFAULT_MAX_ACTIVE_PROGRAMS: int = {kp}\n"
            f"    DEFAULT_MAX_INFLIGHT_REQUESTS: int = {ki}\n"
            f"    DEFAULT_KV_BUDGET_BYTES: int = 180000\n"
            f'    DEFAULT_PRIORITY_RULE: str = "{rule}"\n'
            f"    DEFAULT_IDLE_RELEASE_S: float = {idle}\n"
            f"    DEFAULT_STARVATION_AGE_S: float = {starv}\n"
        )
        admit = (
            f"        if len(self.admitted_last_ts) >= self.cfg.max_active_programs:\n"
            f"            if (now - req.arrival_ts) < self.cfg.starvation_age_s:\n"
            f"                return False\n"
            f"            if len(self.admitted_last_ts) >= self.cfg.max_active_programs + {burst}:\n"
            f"                return False\n"
            f"        return True"
        )
        score = (
            "        starved = 0 if (now - req.arrival_ts) >= self.cfg.starvation_age_s else 1\n"
            '        if self.cfg.priority_rule == "deepest_turn_first":\n'
            "            return (0 if is_admitted else 1, starved, -req.turn_index, req.arrival_ts, req.req_id)\n"
            '        if self.cfg.priority_rule == "shortest_prompt_first":\n'
            "            return (0 if is_admitted else 1, starved, req.prompt_bytes, req.arrival_ts, req.req_id)\n"
            '        if self.cfg.priority_rule == "fifo":\n'
            "            return (req.arrival_ts, req.req_id)\n"
            "        return (0 if is_admitted else 1, starved, req.arrival_ts, req.req_id)"
        )
        return header + _render_standard_select(admit, score), f"static_cap(kp={kp},ki={ki},rule={rule})"

    if family == "kv_byte_budget":
        kp = rng.choice([16, 22, 28, 36])
        ki = rng.choice([10, 14, 18, 24])
        kvb = rng.choice([70_000, 110_000, 150_000, 195_000, 240_000, 340_000])
        rule = rng.choice(["deepest_turn_first", "admitted_fifo", "shortest_prompt_first"])
        header = (
            f'    DEFAULT_MODE: str = "kv_budget_aware"\n'
            f"    DEFAULT_MAX_ACTIVE_PROGRAMS: int = {kp}\n"
            f"    DEFAULT_MAX_INFLIGHT_REQUESTS: int = {ki}\n"
            f"    DEFAULT_KV_BUDGET_BYTES: int = {kvb}\n"
            f'    DEFAULT_PRIORITY_RULE: str = "{rule}"\n'
            f"    DEFAULT_IDLE_RELEASE_S: float = 10.0\n"
            f"    DEFAULT_STARVATION_AGE_S: float = 16.0\n"
        )
        admit = (
            "        if len(self.admitted_last_ts) >= self.cfg.max_active_programs:\n"
            "            return False\n"
            "        cur_bytes = sum(self.admitted_bytes.values())\n"
            "        if self.admitted_bytes and (cur_bytes + req.prompt_bytes > self.cfg.kv_budget_bytes):\n"
            "            return False\n"
            "        return True"
        )
        score = (
            "        starved = 0 if (now - req.arrival_ts) >= self.cfg.starvation_age_s else 1\n"
            '        if self.cfg.priority_rule == "deepest_turn_first":\n'
            "            return (0 if is_admitted else 1, starved, -req.turn_index, req.prompt_bytes, req.req_id)\n"
            "        return (0 if is_admitted else 1, starved, req.prompt_bytes, req.arrival_ts, req.req_id)"
        )
        return header + _render_standard_select(admit, score), f"kv_budget(kvb={kvb},kp={kp},ki={ki})"

    if family == "remaining_turn_growth":
        kp = rng.choice([18, 24, 30, 36])
        ki = rng.choice([12, 16, 20, 24])
        kvb = rng.choice([150_000, 185_000, 220_000, 260_000])
        growth = rng.choice([400, 1200, 3000, 8000, 22000])  # includes safe & overly conservative!
        header = (
            f'    DEFAULT_MODE: str = "kv_budget_aware"\n'
            f"    DEFAULT_MAX_ACTIVE_PROGRAMS: int = {kp}\n"
            f"    DEFAULT_MAX_INFLIGHT_REQUESTS: int = {ki}\n"
            f"    DEFAULT_KV_BUDGET_BYTES: int = {kvb}\n"
            f'    DEFAULT_PRIORITY_RULE: str = "deepest_turn_first"\n'
            f"    DEFAULT_IDLE_RELEASE_S: float = 11.0\n"
            f"    DEFAULT_STARVATION_AGE_S: float = 15.0\n"
            f"    GROWTH_RESERVE_PER_TURN_BYTES: int = {growth}\n"
        )
        admit = (
            "        if len(self.admitted_last_ts) >= self.cfg.max_active_programs:\n"
            "            return False\n"
            "        rem_turns = max(0, 3 - req.turn_index)\n"
            "        projected_new = req.prompt_bytes + rem_turns * self.GROWTH_RESERVE_PER_TURN_BYTES\n"
            "        reserved_existing = sum(b + self.GROWTH_RESERVE_PER_TURN_BYTES for b in self.admitted_bytes.values())\n"
            "        if self.admitted_bytes and (reserved_existing + projected_new > self.cfg.kv_budget_bytes):\n"
            "            return False\n"
            "        return True"
        )
        score = (
            "        wait_s = now - req.arrival_ts\n"
            "        starved = 0 if wait_s >= self.cfg.starvation_age_s else 1\n"
            "        return (0 if is_admitted else 1, starved, -req.turn_index, req.arrival_ts, req.req_id)"
        )
        return header + _render_standard_select(admit, score), f"growth_reserve(g={growth},kvb={kvb},ki={ki})"

    if family == "turn_weighted_priority":
        kp = rng.choice([16, 22, 28])
        ki = rng.choice([12, 16, 22])
        w_turn = rng.choice([-4.0, -2.0, -0.5, 0.5, 3.0])  # negative=deepest first, positive=inverted!
        w_wait = rng.choice([0.1, 0.5, 2.0])
        header = (
            f'    DEFAULT_MODE: str = "program_aware"\n'
            f"    DEFAULT_MAX_ACTIVE_PROGRAMS: int = {kp}\n"
            f"    DEFAULT_MAX_INFLIGHT_REQUESTS: int = {ki}\n"
            f"    DEFAULT_KV_BUDGET_BYTES: int = 190000\n"
            f'    DEFAULT_PRIORITY_RULE: str = "deepest_turn_first"\n'
            f"    DEFAULT_IDLE_RELEASE_S: float = 12.0\n"
            f"    DEFAULT_STARVATION_AGE_S: float = 16.0\n"
            f"    TURN_WEIGHT: float = {w_turn}\n"
            f"    WAIT_WEIGHT: float = {w_wait}\n"
        )
        admit = (
            "        if len(self.admitted_last_ts) >= self.cfg.max_active_programs:\n"
            "            return False\n"
            "        return True"
        )
        score = (
            "        wait_s = max(0.0, now - req.arrival_ts)\n"
            "        pri = self.TURN_WEIGHT * float(req.turn_index) - self.WAIT_WEIGHT * wait_s\n"
            "        return (0 if is_admitted else 1, pri, req.req_id)"
        )
        return header + _render_standard_select(admit, score), f"turn_weighted(wt={w_turn},ww={w_wait},kp={kp})"

    if family == "two_tier_inflight":
        kp = rng.choice([18, 24, 30])
        ki = rng.choice([14, 18, 22])
        warm_res = rng.choice([2, 4, 8, 12])
        header = (
            f'    DEFAULT_MODE: str = "program_aware"\n'
            f"    DEFAULT_MAX_ACTIVE_PROGRAMS: int = {kp}\n"
            f"    DEFAULT_MAX_INFLIGHT_REQUESTS: int = {ki}\n"
            f"    DEFAULT_KV_BUDGET_BYTES: int = 185000\n"
            f'    DEFAULT_PRIORITY_RULE: str = "deepest_turn_first"\n'
            f"    DEFAULT_IDLE_RELEASE_S: float = 10.0\n"
            f"    DEFAULT_STARVATION_AGE_S: float = 15.0\n"
            f"    WARM_RESERVED_SLOTS: int = {warm_res}\n"
        )
        admit = (
            "        if len(self.admitted_last_ts) >= self.cfg.max_active_programs:\n"
            "            return False\n"
            "        new_cap = max(1, self.cfg.max_inflight_requests - self.WARM_RESERVED_SLOTS)\n"
            "        if self.admitted_last_ts and self.total_inflight >= new_cap:\n"
            "            return False\n"
            "        return True"
        )
        score = (
            "        return (0 if is_admitted else 1, -req.turn_index, req.arrival_ts, req.req_id)"
        )
        return header + _render_standard_select(admit, score), f"two_tier(kp={kp},ki={ki},warm_res={warm_res})"

    if family == "dynamic_idle_eviction":
        kp = rng.choice([18, 24, 28])
        ki = rng.choice([12, 16, 20])
        fast_idle = rng.choice([0.8, 1.5, 4.0, 8.0])  # 0.8s evicts mid-tool-wait (harmful!)
        q_thresh = rng.choice([6, 12, 20])
        header = (
            f'    DEFAULT_MODE: str = "program_aware"\n'
            f"    DEFAULT_MAX_ACTIVE_PROGRAMS: int = {kp}\n"
            f"    DEFAULT_MAX_INFLIGHT_REQUESTS: int = {ki}\n"
            f"    DEFAULT_KV_BUDGET_BYTES: int = 180000\n"
            f'    DEFAULT_PRIORITY_RULE: str = "deepest_turn_first"\n'
            f"    DEFAULT_IDLE_RELEASE_S: float = 12.0\n"
            f"    DEFAULT_STARVATION_AGE_S: float = 16.0\n"
            f"    PRESSURE_IDLE_S: float = {fast_idle}\n"
            f"    QUEUE_PRESSURE_THRESH: int = {q_thresh}\n"
        )
        admit = (
            "        if len(self.admitted_last_ts) >= self.cfg.max_active_programs:\n"
            "            return False\n"
            "        return True"
        )
        score = (
            "        return (0 if is_admitted else 1, -req.turn_index, req.arrival_ts, req.req_id)"
        )
        post = (
            "        if len(waiting) > self.QUEUE_PRESSURE_THRESH:\n"
            "            stale = [rid for rid, ts in self.admitted_last_ts.items() "
            "if self.inflight_by_run.get(rid, 0) == 0 and (now - ts) >= self.PRESSURE_IDLE_S]\n"
            "            for rid in stale:\n"
            "                self.admitted_last_ts.pop(rid, None)\n"
            "                self.admitted_bytes.pop(rid, None)"
        )
        return header + _render_standard_select(admit, score, post), f"dyn_evict(fast_idle={fast_idle},q={q_thresh})"

    if family == "shortest_remaining_work":
        kp = rng.choice([14, 20, 26])
        ki = rng.choice([10, 16, 22])
        header = (
            f'    DEFAULT_MODE: str = "program_aware"\n'
            f"    DEFAULT_MAX_ACTIVE_PROGRAMS: int = {kp}\n"
            f"    DEFAULT_MAX_INFLIGHT_REQUESTS: int = {ki}\n"
            f"    DEFAULT_KV_BUDGET_BYTES: int = 180000\n"
            f'    DEFAULT_PRIORITY_RULE: str = "shortest_prompt_first"\n'
            f"    DEFAULT_IDLE_RELEASE_S: float = 12.0\n"
            f"    DEFAULT_STARVATION_AGE_S: float = 16.0\n"
        )
        admit = (
            "        if len(self.admitted_last_ts) >= self.cfg.max_active_programs:\n"
            "            return False\n"
            "        return True"
        )
        score = (
            "        rem = max(0, 3 - req.turn_index)\n"
            "        est_work = (rem + 1) * req.prompt_bytes\n"
            "        return (0 if is_admitted else 1, est_work, req.arrival_ts, req.req_id)"
        )
        return header + _render_standard_select(admit, score), f"srpt_work(kp={kp},ki={ki})"

    # family == "counterfactual_degradation": deliberate realistic failure / degradation bugs
    bug = rng.choice(["over_admit_thrash", "inverted_turn_priority", "tiny_starvation_cap", "huge_reserve_stall", "smoke_deadlock_bug"])
    if bug == "over_admit_thrash":
        header = (
            '    DEFAULT_MODE: str = "program_aware"\n'
            "    DEFAULT_MAX_ACTIVE_PROGRAMS: int = 48\n"
            "    DEFAULT_MAX_INFLIGHT_REQUESTS: int = 48\n"
            "    DEFAULT_KV_BUDGET_BYTES: int = 999999\n"
            '    DEFAULT_PRIORITY_RULE: str = "fifo"\n'
            "    DEFAULT_IDLE_RELEASE_S: float = 30.0\n"
            "    DEFAULT_STARVATION_AGE_S: float = 30.0\n"
        )
        return header + _render_standard_select("        return True", "        return (req.arrival_ts, req.req_id)"), "bug_over_admit"
    if bug == "inverted_turn_priority":
        header = (
            '    DEFAULT_MODE: str = "program_aware"\n'
            "    DEFAULT_MAX_ACTIVE_PROGRAMS: int = 34\n"
            "    DEFAULT_MAX_INFLIGHT_REQUESTS: int = 24\n"
            "    DEFAULT_KV_BUDGET_BYTES: int = 220000\n"
            '    DEFAULT_PRIORITY_RULE: str = "fifo"\n'
            "    DEFAULT_IDLE_RELEASE_S: float = 2.0\n"
            "    DEFAULT_STARVATION_AGE_S: float = 18.0\n"
        )
        admit = "        return len(self.admitted_last_ts) < self.cfg.max_active_programs"
        score = "        return (1 if is_admitted else 0, req.turn_index, -req.prompt_bytes, req.req_id)"
        return header + _render_standard_select(admit, score), "bug_inverted_priority"
    if bug == "tiny_starvation_cap":
        kp = rng.choice([2, 3, 4])
        ki = rng.choice([2, 3])
        header = (
            '    DEFAULT_MODE: str = "program_aware"\n'
            f"    DEFAULT_MAX_ACTIVE_PROGRAMS: int = {kp}\n"
            f"    DEFAULT_MAX_INFLIGHT_REQUESTS: int = {ki}\n"
            "    DEFAULT_KV_BUDGET_BYTES: int = 120000\n"
            '    DEFAULT_PRIORITY_RULE: str = "admitted_fifo"\n'
            "    DEFAULT_IDLE_RELEASE_S: float = 12.0\n"
            "    DEFAULT_STARVATION_AGE_S: float = 25.0\n"
        )
        admit = "        return len(self.admitted_last_ts) < self.cfg.max_active_programs"
        score = "        return (0 if is_admitted else 1, req.arrival_ts, req.req_id)"
        return header + _render_standard_select(admit, score), f"bug_tiny_cap(kp={kp},ki={ki})"
    if bug == "huge_reserve_stall":
        header = (
            '    DEFAULT_MODE: str = "kv_budget_aware"\n'
            "    DEFAULT_MAX_ACTIVE_PROGRAMS: int = 20\n"
            "    DEFAULT_MAX_INFLIGHT_REQUESTS: int = 16\n"
            "    DEFAULT_KV_BUDGET_BYTES: int = 40000\n"
            '    DEFAULT_PRIORITY_RULE: str = "deepest_turn_first"\n'
            "    DEFAULT_IDLE_RELEASE_S: float = 12.0\n"
            "    DEFAULT_STARVATION_AGE_S: float = 20.0\n"
        )
        admit = (
            "        cur = sum(b * 3 for b in self.admitted_bytes.values())\n"
            "        if self.admitted_bytes and cur + req.prompt_bytes * 3 > self.cfg.kv_budget_bytes:\n"
            "            return False\n"
            "        return True"
        )
        score = "        return (0 if is_admitted else 1, -req.turn_index, req.req_id)"
        return header + _render_standard_select(admit, score), "bug_huge_reserve_stall"
    # smoke_deadlock_bug (fails Stage-1 strict liveness gate cleanly — provides strict_pass=0 negative!)
    header = (
        '    DEFAULT_MODE: str = "kv_budget_aware"\n'
        "    DEFAULT_MAX_ACTIVE_PROGRAMS: int = 16\n"
        "    DEFAULT_MAX_INFLIGHT_REQUESTS: int = 16\n"
        "    DEFAULT_KV_BUDGET_BYTES: int = 180000\n"
        '    DEFAULT_PRIORITY_RULE: str = "deepest_turn_first"\n'
        "    DEFAULT_IDLE_RELEASE_S: float = 12.0\n"
        "    DEFAULT_STARVATION_AGE_S: float = 18.0\n"
    )
    admit = "        return False"
    score = "        return (0 if is_admitted else 1, req.req_id)"
    return header + _render_standard_select(admit, score), "bug_deadlock_strict_fail"


def gen_unseen_family(family: str, rng: random.Random) -> Tuple[str, str]:
    """4 STRICTLY HELD-OUT algorithmic families never present in training."""
    if family == "proportional_headroom_reserve":
        kp = rng.choice([18, 24, 30, 38])
        ki = rng.choice([12, 16, 20, 26])
        kvb = rng.choice([140_000, 185_000, 230_000])
        denom = rng.choice([2, 4, 8, 16])
        floor_b = rng.choice([512, 1024, 4096])
        header = (
            f'    DEFAULT_MODE: str = "kv_budget_aware"\n'
            f"    DEFAULT_MAX_ACTIVE_PROGRAMS: int = {kp}\n"
            f"    DEFAULT_MAX_INFLIGHT_REQUESTS: int = {ki}\n"
            f"    DEFAULT_KV_BUDGET_BYTES: int = {kvb}\n"
            f'    DEFAULT_PRIORITY_RULE: str = "deepest_turn_first"\n'
            f"    DEFAULT_IDLE_RELEASE_S: float = 10.0\n"
            f"    DEFAULT_STARVATION_AGE_S: float = 15.0\n"
            f"    HEADROOM_DIVISOR: int = {denom}\n"
            f"    HEADROOM_FLOOR_BYTES: int = {floor_b}\n"
        )
        admit = (
            "        if len(self.admitted_last_ts) >= self.cfg.max_active_programs:\n"
            "            return False\n"
            "        used = sum(b + max(self.HEADROOM_FLOOR_BYTES, b // self.HEADROOM_DIVISOR) for b in self.admitted_bytes.values())\n"
            "        need = req.prompt_bytes + max(self.HEADROOM_FLOOR_BYTES, req.prompt_bytes // self.HEADROOM_DIVISOR)\n"
            "        if self.admitted_bytes and used + need > self.cfg.kv_budget_bytes:\n"
            "            return False\n"
            "        return True"
        )
        score = "        return (0 if is_admitted else 1, -req.turn_index, req.arrival_ts, req.req_id)"
        return header + _render_standard_select(admit, score), f"unseen_prop_headroom(d={denom},kvb={kvb})"

    if family == "ewma_pressure_gate":
        kp = rng.choice([16, 24, 34])
        ki = rng.choice([10, 16, 22])
        alpha = rng.choice([0.2, 0.4, 0.7])
        q_lim = rng.choice([8.0, 16.0, 30.0])
        header = (
            f'    DEFAULT_MODE: str = "program_aware"\n'
            f"    DEFAULT_MAX_ACTIVE_PROGRAMS: int = {kp}\n"
            f"    DEFAULT_MAX_INFLIGHT_REQUESTS: int = {ki}\n"
            f"    DEFAULT_KV_BUDGET_BYTES: int = 190000\n"
            f'    DEFAULT_PRIORITY_RULE: str = "deepest_turn_first"\n'
            f"    DEFAULT_IDLE_RELEASE_S: float = 11.0\n"
            f"    DEFAULT_STARVATION_AGE_S: float = 16.0\n"
            f"    EWMA_ALPHA: float = {alpha}\n"
            f"    EWMA_QUEUE_CAP: float = {q_lim}\n"
        )
        admit = (
            "        ewma_q = getattr(self, '_ewma_q', 0.0)\n"
            "        if len(self.admitted_last_ts) >= self.cfg.max_active_programs:\n"
            "            return False\n"
            "        if self.admitted_last_ts and ewma_q > self.EWMA_QUEUE_CAP and (now - req.arrival_ts) < self.cfg.starvation_age_s:\n"
            "            return False\n"
            "        return True"
        )
        score = "        return (0 if is_admitted else 1, -req.turn_index, req.arrival_ts, req.req_id)"
        post = "        self._ewma_q = self.EWMA_ALPHA * float(len(waiting)) + (1.0 - self.EWMA_ALPHA) * getattr(self, '_ewma_q', 0.0)"
        return header + _render_standard_select(admit, score, post), f"unseen_ewma(a={alpha},cap={q_lim},kp={kp})"

    if family == "deficit_round_robin_age":
        kp = rng.choice([12, 20, 28, 40])
        ki = rng.choice([8, 16, 24])
        age_scale = rng.choice([1.5, 4.0, 10.0])
        turn_bonus = rng.choice([0.5, 2.0, 5.0])
        header = (
            f'    DEFAULT_MODE: str = "program_aware"\n'
            f"    DEFAULT_MAX_ACTIVE_PROGRAMS: int = {kp}\n"
            f"    DEFAULT_MAX_INFLIGHT_REQUESTS: int = {ki}\n"
            f"    DEFAULT_KV_BUDGET_BYTES: int = 185000\n"
            f'    DEFAULT_PRIORITY_RULE: str = "deepest_turn_first"\n'
            f"    DEFAULT_IDLE_RELEASE_S: float = 12.0\n"
            f"    DEFAULT_STARVATION_AGE_S: float = 14.0\n"
            f"    AGE_SCALE_S: float = {age_scale}\n"
            f"    TURN_BONUS: float = {turn_bonus}\n"
        )
        admit = "        return len(self.admitted_last_ts) < self.cfg.max_active_programs"
        score = (
            "        wait_s = max(0.0, now - req.arrival_ts)\n"
            "        deficit = -(wait_s / self.AGE_SCALE_S) - self.TURN_BONUS * float(req.turn_index)\n"
            "        return (0 if is_admitted else 1, deficit, req.req_id)"
        )
        return header + _render_standard_select(admit, score), f"unseen_drr(age={age_scale},tb={turn_bonus},kp={kp})"

    # high_watermark_hysteresis
    kp = rng.choice([18, 26, 36])
    ki = rng.choice([12, 16, 22])
    hi_wm = rng.choice([120_000, 170_000, 220_000])
    lo_wm = int(hi_wm * rng.choice([0.55, 0.75, 0.90]))
    header = (
        f'    DEFAULT_MODE: str = "kv_budget_aware"\n'
        f"    DEFAULT_MAX_ACTIVE_PROGRAMS: int = {kp}\n"
        f"    DEFAULT_MAX_INFLIGHT_REQUESTS: int = {ki}\n"
        f"    DEFAULT_KV_BUDGET_BYTES: int = {hi_wm}\n"
        f'    DEFAULT_PRIORITY_RULE: str = "deepest_turn_first"\n'
        f"    DEFAULT_IDLE_RELEASE_S: float = 10.0\n"
        f"    DEFAULT_STARVATION_AGE_S: float = 16.0\n"
        f"    HIGH_WATERMARK_BYTES: int = {hi_wm}\n"
        f"    LOW_WATERMARK_BYTES: int = {lo_wm}\n"
    )
    admit = (
        "        cur = sum(self.admitted_bytes.values())\n"
        "        paused = getattr(self, '_hyst_paused', False)\n"
        "        if cur >= self.HIGH_WATERMARK_BYTES:\n"
        "            self._hyst_paused = True\n"
        "            paused = True\n"
        "        elif cur <= self.LOW_WATERMARK_BYTES:\n"
        "            self._hyst_paused = False\n"
        "            paused = False\n"
        "        if len(self.admitted_last_ts) >= self.cfg.max_active_programs:\n"
        "            return False\n"
        "        if paused and self.admitted_bytes:\n"
        "            return False\n"
        "        return True"
    )
    score = "        return (0 if is_admitted else 1, -req.turn_index, req.arrival_ts, req.req_id)"
    return header + _render_standard_select(admit, score), f"unseen_hysteresis(hi={hi_wm},lo={lo_wm},kp={kp})"


TRAIN_FAMILIES = [
    "static_program_cap",
    "kv_byte_budget",
    "remaining_turn_growth",
    "turn_weighted_priority",
    "two_tier_inflight",
    "dynamic_idle_eviction",
    "shortest_remaining_work",
    "counterfactual_degradation",
]
UNSEEN_FAMILIES = [
    "proportional_headroom_reserve",
    "ewma_pressure_gate",
    "deficit_round_robin_age",
    "high_watermark_hysteresis",
]


def evaluate_policy_code(
    python_bin: str,
    full_code: str,
    backend_port: int,
    gateway_port: int,
    model_name: str,
    base_seed: int,
    cand_id: str,
) -> Dict[str, Any]:
    """Run exact Paper 1 Stage-1 smoke + Stage-2 real-GPU full-drain replay in an isolated tempdir."""
    with tempfile.TemporaryDirectory(prefix="p3_wt_") as tmp:
        wt = Path(tmp)
        target_dir = wt / "evoinfra" / "s2_targets"
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "agent_gateway_policy.py").write_text(full_code, encoding="utf-8")
        res_json = wt / "result.json"

        env = os.environ.copy()
        env["EVOINFRA_CANDIDATE_ID"] = cand_id
        env["PYTHONPATH"] = f"{REPO_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                python_bin,
                str(EVAL_SCRIPT_PATH),
                "--stage",
                "full",
                "--worktree",
                str(wt),
                "--result-json",
                str(res_json),
                "--backend-port",
                str(backend_port),
                "--gateway-port",
                str(gateway_port),
                "--model-name",
                model_name,
                "--base-seed",
                str(base_seed),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        wall_s = round(time.perf_counter() - t0, 2)
        if res_json.exists():
            out = json.loads(res_json.read_text(encoding="utf-8"))
        else:
            out = {"error": f"No result.json (rc={proc.returncode}): {proc.stderr[-300:]}"}
        out["_eval_wall_s"] = wall_s
        return out


def make_anchor_code(template_src: str, anchor_kind: str) -> str:
    if anchor_kind == "direct":
        return template_src
    if anchor_kind == "subopt_cap36":
        rng = random.Random(101)
        body = (
            '    DEFAULT_MODE: str = "program_aware"\n'
            "    DEFAULT_MAX_ACTIVE_PROGRAMS: int = 36\n"
            "    DEFAULT_MAX_INFLIGHT_REQUESTS: int = 28\n"
            "    DEFAULT_KV_BUDGET_BYTES: int = 240000\n"
            '    DEFAULT_PRIORITY_RULE: str = "fifo"\n'
            "    DEFAULT_IDLE_RELEASE_S: float = 12.0\n"
            "    DEFAULT_STARVATION_AGE_S: float = 18.0\n"
        ) + _render_standard_select(
            "        return len(self.admitted_last_ts) < self.cfg.max_active_programs",
            "        return (req.arrival_ts, req.req_id)",
        )
        return splice_evolve_block(template_src, body)
    if anchor_kind == "conservative_cap10":
        body = (
            '    DEFAULT_MODE: str = "program_aware"\n'
            "    DEFAULT_MAX_ACTIVE_PROGRAMS: int = 10\n"
            "    DEFAULT_MAX_INFLIGHT_REQUESTS: int = 8\n"
            "    DEFAULT_KV_BUDGET_BYTES: int = 140000\n"
            '    DEFAULT_PRIORITY_RULE: str = "admitted_fifo"\n'
            "    DEFAULT_IDLE_RELEASE_S: float = 12.0\n"
            "    DEFAULT_STARVATION_AGE_S: float = 18.0\n"
        ) + _render_standard_select(
            "        return len(self.admitted_last_ts) < self.cfg.max_active_programs",
            "        return (0 if is_admitted else 1, req.arrival_ts, req.req_id)",
        )
        return splice_evolve_block(template_src, body)
    # mid_roofline_cap24
    body = (
        '    DEFAULT_MODE: str = "program_aware"\n'
        "    DEFAULT_MAX_ACTIVE_PROGRAMS: int = 24\n"
        "    DEFAULT_MAX_INFLIGHT_REQUESTS: int = 16\n"
        "    DEFAULT_KV_BUDGET_BYTES: int = 180000\n"
        '    DEFAULT_PRIORITY_RULE: str = "deepest_turn_first"\n'
        "    DEFAULT_IDLE_RELEASE_S: float = 12.0\n"
        "    DEFAULT_STARVATION_AGE_S: float = 18.0\n"
    ) + _render_standard_select(
        "        return len(self.admitted_last_ts) < self.cfg.max_active_programs",
        "        return (0 if is_admitted else 1, -req.turn_index, req.arrival_ts, req.req_id)",
    )
    return splice_evolve_block(template_src, body)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--python-bin", default=sys.executable)
    ap.add_argument("--backend-port", type=int, default=8011)
    ap.add_argument("--gateway-port", type=int, default=8091)
    ap.add_argument("--engine", default="vllm", choices=["vllm", "sglang"])
    ap.add_argument("--model-name", default="qwen3-8b")
    ap.add_argument("--model-family", default="qwen3_8b")
    ap.add_argument("--split-role", required=True)
    ap.add_argument("--family-mode", choices=["train", "unseen"], default="train")
    ap.add_argument("--n-pools", type=int, default=12)
    ap.add_argument("--pool-k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=3000)
    ap.add_argument("--pool-offset", type=int, default=0)
    ap.add_argument("--out-jsonl", required=True)
    args = ap.parse_args()

    template_src = POLICY_TEMPLATE_PATH.read_text(encoding="utf-8")
    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids = set()
    if out_path.exists():
        for line in out_path.open("r", encoding="utf-8"):
            if line.strip():
                try:
                    done_ids.add(json.loads(line)["record_id"])
                except Exception:
                    pass

    anchors = ["subopt_cap36", "conservative_cap10", "mid_roofline_cap24", "direct"]
    anchor_cache: Dict[str, Tuple[str, Dict[str, Any], float]] = {}

    for p_idx in range(args.n_pools):
        global_p = args.pool_offset + p_idx
        pool_id = f"{args.split_role}_p{global_p:03d}"
        anchor_kind = anchors[global_p % len(anchors)]
        rng = random.Random(args.seed + global_p * 997)

        if anchor_kind not in anchor_cache:
            a_code = make_anchor_code(template_src, anchor_kind)
            print(f"[{pool_id}] Measuring anchor '{anchor_kind}' on {args.engine}:{args.backend_port}...", flush=True)
            a_res = evaluate_policy_code(
                args.python_bin, a_code, args.backend_port, args.gateway_port, args.model_name, args.seed + 7, f"anchor_{anchor_kind}"
            )
            a_strict = "error" not in a_res and (a_res.get("lossless") or {}).get("status") == "pass"
            if not a_strict:
                raise RuntimeError(f"Anchor '{anchor_kind}' failed real-GPU eval: {a_res.get('error')}")
            a_metrics = a_res.get("metrics") or {}
            a_hv = compute_hv3(a_metrics, a_strict)
            anchor_cache[anchor_kind] = (a_code, a_metrics, a_hv)
            print(f"  Anchor '{anchor_kind}' -> hv3={a_hv:.5f}, steps/m={a_metrics.get('valid_steps_per_min')}, ttft_p90={a_metrics.get('ttft_p90_ms')}", flush=True)

        anchor_code, anchor_metrics, anchor_hv = anchor_cache[anchor_kind]
        fams = TRAIN_FAMILIES if args.family_mode == "train" else UNSEEN_FAMILIES

        for c_idx in range(args.pool_k):
            cand_id = f"{pool_id}_c{c_idx:02d}"
            rec_id = hashlib.sha256(f"{args.engine}:{args.model_family}:{cand_id}".encode()).hexdigest()[:16]
            if rec_id in done_ids:
                continue

            if args.family_mode == "train":
                # Guarantee diverse coverage: 1 from each of the 8 families per K=8 pool!
                fam = fams[c_idx % len(fams)]
                block_body, desc = gen_train_family(fam, rng)
            else:
                # Unseen split: 2 variants from each of the 4 unseen families per K=8 pool!
                fam = fams[c_idx % len(fams)]
                block_body, desc = gen_unseen_family(fam, rng)

            cand_code = splice_evolve_block(template_src, block_body)
            res = evaluate_policy_code(
                args.python_bin,
                cand_code,
                args.backend_port,
                args.gateway_port,
                args.model_name,
                args.seed + global_p * 31 + c_idx,
                cand_id,
            )
            strict_pass = "error" not in res and (res.get("lossless") or {}).get("status") == "pass"
            metrics = res.get("metrics") or {}
            hv3 = compute_hv3(metrics, strict_pass)
            delta_hv3 = round(hv3 - anchor_hv, 6)
            code_diff = build_diff(anchor_code, cand_code)
            ast_feats = extract_ast_features(cand_code, anchor_code)

            rec = {
                "record_id": rec_id,
                "pool_id": pool_id,
                "candidate_id": cand_id,
                "anchor_kind": anchor_kind,
                "family": fam,
                "desc": desc,
                "engine": args.engine,
                "model_family": args.model_family,
                "workload": "agent_gateway",
                "split_role": args.split_role,
                "code_hash": hashlib.sha256(cand_code.encode()).hexdigest()[:16],
                "strict_pass": bool(strict_pass),
                "error": res.get("error"),
                "hv3": hv3,
                "anchor_hv3": anchor_hv,
                "delta_hv3": delta_hv3,
                "anchor_metrics": anchor_metrics,
                "metrics": metrics,
                "eval_wall_s": res.get("_eval_wall_s"),
                "ast_features": ast_feats,
                "code_diff": code_diff,
                "candidate_code": cand_code,
            }
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            done_ids.add(rec_id)
            print(
                f"  [{cand_id}] {fam}/{desc} -> strict={strict_pass} hv3={hv3:.5f} (dHV={delta_hv3:+.5f}) wall={res.get('_eval_wall_s')}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
