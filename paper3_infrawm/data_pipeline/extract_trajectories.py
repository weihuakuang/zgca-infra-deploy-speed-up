#!/usr/bin/env python3
"""Harvest verified real-hardware EvoDeploy trajectories into leakage-free Paper 3 datasets.

Extracts:
  - Pre-execution telemetry state features (anchor metrics, hardware context)
  - S2 Python source patch text + static AST structural features + unified diff vs anchor
  - Ground-truth hardware serving metrics & exact frozen Paper 1 3D Pareto hypervolume
  - Zero-shot critic predictions (win_prob, verdict, risk_flags)
  - Four-way leakage-free split tags (dev_id_vllm, holdout_3seed_vllm, ood_vllm_agy,
    ood_vllm_35b_moe, ood_sglang_qwen3_8b, ood_sglang_35b_moe_agy)
"""
from __future__ import annotations

import ast
import difflib
import hashlib
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = REPO_ROOT / "evoinfra" / "runs"
OUT_DIR = REPO_ROOT / "paper3_infrawm" / "data" / "seed_v0"

# Frozen Paper 1 3D Pareto normalization bounds for agent_gateway
HV_BOUNDS = {
    "valid_steps_per_min": (200.0, 700.0),   # maximize
    "dollars_per_dollar": (0.05, 5.50),      # maximize
    "ttft_p90_ms": (100.0, 20000.0),         # minimize
}


def compute_single_point_hv3(metrics: Dict[str, Any], strict_pass: bool) -> float:
    """Exact frozen single-point 3D hypervolume matching Paper 1 Appendix A."""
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


def infer_stack_and_split(rel_path: str) -> Dict[str, str]:
    """Deterministically assign engine, model_family, executor, arm, and leakage-free split."""
    low = rel_path.lower()
    engine = "sglang" if "sglang" in low else "vllm"
    if "35b" in low or "moe" in low:
        model_family = "qwen36_35b_moe"
    elif "llama" in low:
        model_family = "llama31_8b"
    else:
        model_family = "qwen3_8b"

    if "agy" in low:
        executor = "agy"
    elif "heuristic" in low:
        executor = "heuristic"
    elif "evodeploy-full" in low or "4b" in low or "qwen35" in low:
        executor = "codex+slm4b"
    else:
        executor = "codex"

    if "transfer_sglang_qwen36_35b" in low:
        split_role = "ood_sglang_35b_moe_agy"
    elif "transfer_sglang_qwen3_8b" in low:
        split_role = "ood_sglang_qwen3_8b"
    elif "transfer_codex_qwen36_35b" in low:
        split_role = "ood_vllm_35b_moe"
    elif "transfer_agy_qwen3_8b" in low:
        split_role = "ood_vllm_agy"
    elif "holdout_3seed" in low:
        split_role = "holdout_3seed_vllm"
    else:
        split_role = "dev_id_vllm"

    parts = Path(rel_path).parts
    arm = parts[-2] if len(parts) >= 2 else parts[0]
    run_group = parts[0]
    return {
        "engine": engine,
        "model_family": model_family,
        "executor": executor,
        "arm": arm,
        "run_group": run_group,
        "split_role": split_role,
    }


def extract_code_text(payload: Any) -> str:
    """Extract Python S2 source code or canonical JSON knob string from candidate.payload."""
    if isinstance(payload, str):
        return payload
    if isinstance(payload, dict):
        # S2 patch payloads often store {"code": ..., "files": {...}, "patch": ...}
        for k in ("code", "content", "source", "patch_diff", "diff", "patched_code"):
            if isinstance(payload.get(k), str) and payload[k].strip():
                return payload[k]
        if isinstance(payload.get("files"), dict):
            chunks = []
            for fn, txt in sorted(payload["files"].items()):
                chunks.append(f"# FILE: {fn}\n{txt}")
            return "\n\n".join(chunks)
        return json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return str(payload or "")


def extract_ast_features(code: str, anchor_code: str = "") -> Dict[str, float]:
    """Extract lightweight static AST & structural code features for tabular baselines."""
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


def build_unified_diff(anchor_code: str, cand_code: str, max_chars: int = 8000) -> str:
    if not anchor_code or not cand_code:
        return cand_code[:max_chars]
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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dbs = sorted(RUNS_DIR.rglob("memory.db"))

    all_rows: List[Dict[str, Any]] = []
    gw_rows: List[Dict[str, Any]] = []
    seen_ids = set()

    for db in dbs:
        rel = str(db.relative_to(RUNS_DIR))
        if "mock" in rel.lower() or "minimal_demo" in rel.lower():
            continue
        meta = infer_stack_and_split(rel)
        con = sqlite3.connect(str(db))
        rows = con.execute(
            "SELECT trajectory_id, round_id, generation, workload, artifact_kind, canonical_key, verdict, reward, payload_json, ts FROM trajectories"
        ).fetchall()
        con.close()

        for tid, round_id, gen, wl, kind, ckey, verdict, reward, pj, ts in rows:
            uid = f"{rel}::{tid}"
            if uid in seen_ids:
                continue
            seen_ids.add(uid)
            d = json.loads(pj)

            sp = d.get("state_packet") or {}
            cand = d.get("candidate") or {}
            ap = d.get("adapter_packet") or {}
            vr = d.get("verify_result") or {}
            cr = d.get("critique") or {}
            gate = d.get("gate_result") or {}

            anchor_metrics = sp.get("anchor_metrics") or {}
            metrics = vr.get("metrics") or {}
            lossless = vr.get("lossless") or {}
            strict_pass = (verdict == "ok") and (
                lossless.get("status") == "pass"
                or (isinstance(lossless, dict) and lossless.get("passed", 0) > 0 and lossless.get("passed") == lossless.get("total"))
            )

            anchor_code = extract_code_text(sp.get("anchor_payload"))
            cand_code = extract_code_text(cand.get("payload"))
            code_diff = build_unified_diff(anchor_code, cand_code)
            ast_feats = extract_ast_features(cand_code, anchor_code)

            hv3 = compute_single_point_hv3(metrics, strict_pass) if wl == "agent_gateway" else None
            anchor_hv3 = compute_single_point_hv3(anchor_metrics, True) if wl == "agent_gateway" and anchor_metrics else None
            delta_hv3 = round(hv3 - anchor_hv3, 6) if (hv3 is not None and anchor_hv3 is not None) else None

            code_hash = hashlib.sha256(cand_code.encode("utf-8", errors="ignore")).hexdigest()[:16]
            rec = {
                "record_id": hashlib.sha256(uid.encode()).hexdigest()[:16],
                "source_db": rel,
                "trajectory_id": tid,
                "round_id": round_id,
                "generation": gen,
                "workload": wl,
                "artifact_kind": kind,
                "code_hash": code_hash,
                **meta,
                "verdict": verdict,
                "strict_pass": bool(strict_pass),
                "reward": float(reward) if reward is not None else 0.0,
                "hv3": hv3,
                "anchor_hv3": anchor_hv3,
                "delta_hv3": delta_hv3,
                "anchor_metrics": anchor_metrics,
                "metrics": metrics,
                "delta_vs_baseline": vr.get("delta_vs_baseline") or {},
                "critique_verdict": cr.get("verdict"),
                "critique_win_prob": cr.get("win_prob"),
                "critique_risk_flags": cr.get("risk_flags") or [],
                "static_gate_passed": gate.get("passed"),
                "adapter_name": ap.get("adapter_name"),
                "adapter_model": ap.get("adapter_model"),
                "bottleneck_diagnosis": ap.get("bottleneck_diagnosis", ""),
                "proposed_delta": ap.get("proposed_delta") or {},
                "ast_features": ast_feats,
                "code_diff": code_diff,
                "candidate_code": cand_code[:12000],
                "ts": ts,
            }
            all_rows.append(rec)
            if wl == "agent_gateway" and kind == "patch_s2":
                gw_rows.append(rec)

    all_path = OUT_DIR / "all_real_trajectories.jsonl"
    gw_path = OUT_DIR / "gateway_s2_seed.jsonl"
    with all_path.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with gw_path.open("w", encoding="utf-8") as f:
        for r in gw_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "total_real_records": len(all_rows),
        "gateway_s2_records": len(gw_rows),
        "unique_gateway_code_hashes": len({r["code_hash"] for r in gw_rows}),
        "by_workload": dict(Counter(r["workload"] for r in all_rows)),
        "by_verdict": dict(Counter(r["verdict"] for r in all_rows)),
        "gateway_by_split": dict(Counter(r["split_role"] for r in gw_rows)),
        "gateway_by_engine": dict(Counter(r["engine"] for r in gw_rows)),
        "gateway_by_model": dict(Counter(r["model_family"] for r in gw_rows)),
        "gateway_with_critique_prob": sum(1 for r in gw_rows if r["critique_win_prob"] is not None),
        "gateway_hv3_stats": {
            "min": min((r["hv3"] for r in gw_rows if r["hv3"] is not None), default=None),
            "max": max((r["hv3"] for r in gw_rows if r["hv3"] is not None), default=None),
            "n_positive_delta_hv": sum(1 for r in gw_rows if r["delta_hv3"] is not None and r["delta_hv3"] > 0),
            "n_nonpositive_delta_hv": sum(1 for r in gw_rows if r["delta_hv3"] is not None and r["delta_hv3"] <= 0),
        },
    }
    (OUT_DIR / "harvest_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
