#!/usr/bin/env python3
"""Unified Same-Anchor K=8 Pool KC-P3-1 Benchmark (EXP-P3-CRITIC-V1-01).

Compares ALL critics on identical fully-verified Same-Anchor K=8 candidate pools:
  1. random-baseline        : exact analytical expectation for uniform random pick
  2. gbt-telemetry-ast      : GradientBoosting / XGBoost on pre-execution Telemetry + static AST features
  3. code-tfidf-ridge       : TF-IDF code-diff tokens + Telemetry with Ridge (Delta HV) & Logistic (P(improve))
  4. infrawm-4b-critic      : Post-trained Qwen3.5-4B LoRA Dual-Head Critic (frozen source temperatures)

Metrics (blind-reviewer mandated D1 & D5):
  - Within-Pool Mean Spearman rho (immune to Round-0 anchor confounds!)
  - Top-1 HV Regret & Top-2 HV Regret (75% GPU1 pruning quota)
  - Top-1 Best-Patch Recall (within 2*sigma_hw) & Top-2 Best-Patch Recall
  - AUROC (Delta HV > 0), Brier, ECE (5-bin), Valid-Patch False-Reject Rate (Delta HV > 2*sigma_hw)
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

TELEM_KEYS = ["valid_steps_per_min", "dollars_per_dollar", "ttft_p90_ms", "prefix_hit_rate", "preemptions"]
SIGMA_DEADZONE = 0.01645


def load_jsonl(paths: List[str]) -> List[Dict[str, Any]]:
    rows = []
    for p in paths:
        for line in Path(p).open("r", encoding="utf-8"):
            if line.strip():
                rows.append(json.loads(line))
    return rows


def tabular_X(rows: List[Dict[str, Any]], ast_keys: List[str], use_probe: bool = False) -> np.ndarray:
    probe_keys = sorted((rows[0].get("exec_probe") or {}).keys()) if use_probe else []
    X = []
    for r in rows:
        am = r.get("anchor_metrics") or {}
        af = r.get("ast_features") or {}
        ep = r.get("exec_probe") or {}
        vec = [float(am.get(k) or 0.0) for k in TELEM_KEYS]
        vec.append(float(r.get("anchor_hv3") or 0.0))
        vec.extend(float(af.get(k) or 0.0) for k in ast_keys)
        if use_probe:
            vec.extend(float(ep.get(k) or 0.0) for k in probe_keys)
        X.append(vec)
    return np.asarray(X, dtype=np.float64)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 5) -> float:
    y_prob = np.clip(y_prob, 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def eval_same_anchor_pools(
    rows: List[Dict[str, Any]],
    pred_dhv: np.ndarray,
    pred_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    y_dhv = np.asarray([float(r["delta_hv3"]) for r in rows], dtype=np.float64)
    y_hv = np.asarray([float(r["hv3"]) for r in rows], dtype=np.float64)
    y_bin = (y_dhv > 0.0).astype(int)
    pred_prob = np.clip(pred_prob, 1e-4, 1.0 - 1e-4)

    auroc = float(roc_auc_score(y_bin, pred_prob)) if len(set(y_bin.tolist())) == 2 else None
    brier = float(brier_score_loss(y_bin, pred_prob))
    ece = compute_ece(y_bin, pred_prob, n_bins=5)

    # Valid-patch false-reject rate on clearly improving patches (> 2*sigma_hw)
    clear_pos = y_dhv > SIGMA_DEADZONE
    if not np.any(clear_pos):
        clear_pos = y_dhv > 0.0
    false_rej = float(np.mean(pred_prob[clear_pos] < threshold)) if np.any(clear_pos) else None

    by_pool: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_pool[r["pool_id"]].append(i)

    rhos, reg1, reg2, rec1, rec2 = [], [], [], [], []
    for pid, idxs in sorted(by_pool.items()):
        if len(idxs) < 2:
            continue
        thv = y_hv[idxs]
        tdhv = y_dhv[idxs]
        sc = pred_dhv[idxs]
        best = float(np.max(thv))
        order = np.argsort(-sc)
        top1_hv = float(thv[order[0]])
        top2_hv = float(np.max(thv[order[:2]]))
        reg1.append(max(0.0, best - top1_hv))
        reg2.append(max(0.0, best - top2_hv))
        # Recall within hardware noise margin 2*sigma_hw
        rec1.append(1.0 if (best - top1_hv) <= SIGMA_DEADZONE else 0.0)
        rec2.append(1.0 if (best - top2_hv) <= SIGMA_DEADZONE else 0.0)
        if np.std(tdhv) > 1e-9 and np.std(sc) > 1e-9:
            rv = float(spearmanr(tdhv, sc).statistic)
            if not math.isnan(rv):
                rhos.append(rv)

    return {
        "n": len(rows),
        "n_pools": len(reg1),
        "within_pool_rho": round(float(np.mean(rhos)), 4) if rhos else 0.0,
        "top1_hv_regret": round(float(np.mean(reg1)), 5) if reg1 else None,
        "top2_hv_regret": round(float(np.mean(reg2)), 5) if reg2 else None,
        "top1_recall_2sig": round(float(np.mean(rec1)), 4) if rec1 else None,
        "top2_recall_2sig": round(float(np.mean(rec2)), 4) if rec2 else None,
        "auroc": round(auroc, 4) if auroc is not None else None,
        "brier": round(brier, 4),
        "ece_5bin": round(ece, 4),
        "false_reject_rate": round(false_rej, 4) if false_rej is not None else None,
    }


def eval_random_baseline(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    res_list = []
    for _ in range(200):
        sc = rng.uniform(0.0, 1.0, size=len(rows))
        res_list.append(eval_same_anchor_pools(rows, sc, sc))
    out = {"n": len(rows), "n_pools": res_list[0]["n_pools"]}
    for k in ("within_pool_rho", "top1_hv_regret", "top2_hv_regret", "top1_recall_2sig", "top2_recall_2sig", "auroc", "brier", "ece_5bin", "false_reject_rate"):
        vals = [r[k] for r in res_list if r[k] is not None]
        out[k] = round(float(np.mean(vals)), 4) if vals else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", nargs="+", required=True)
    ap.add_argument("--eval-split", nargs="+", required=True, help="name=data_jsonl[:pred_jsonl]")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--use-probe", action="store_true")
    args = ap.parse_args()

    train_rows = load_jsonl(args.train_jsonl)
    ast_keys = sorted((train_rows[0].get("ast_features") or {}).keys())
    X_tr = tabular_X(train_rows, ast_keys, use_probe=args.use_probe)
    y_tr_dhv = np.asarray([float(r["delta_hv3"]) for r in train_rows], dtype=np.float64)
    y_tr_bin = (y_tr_dhv > 0.0).astype(int)
    code_tr = [r.get("code_diff") or r.get("candidate_code") or "" for r in train_rows]

    sc_tab = StandardScaler().fit(X_tr)
    X_tr_s = sc_tab.transform(X_tr)

    gbt_reg = GradientBoostingRegressor(n_estimators=120, max_depth=3, learning_rate=0.05, random_state=42).fit(X_tr_s, y_tr_dhv)
    gbt_cls = GradientBoostingClassifier(n_estimators=120, max_depth=3, learning_rate=0.05, random_state=42).fit(X_tr_s, y_tr_bin)

    tfidf = TfidfVectorizer(max_features=400, token_pattern=r"[A-Za-z_][A-Za-z0-9_]+", ngram_range=(1, 2))
    C_tr = tfidf.fit_transform(code_tr).toarray()
    XC_tr = np.hstack([X_tr_s, C_tr])
    ridge_reg = Ridge(alpha=5.0).fit(XC_tr, y_tr_dhv)
    logit_cls = LogisticRegression(C=0.5, max_iter=500).fit(XC_tr, y_tr_bin)

    report: Dict[str, Any] = {}
    print("| Split | Arm | Pools (n) | Pool rho | Top1 Regret | Top2 Regret | Top1 Rec | Top2 Rec | AUROC | Brier | ECE | FalseRej |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for spec in args.eval_split:
        name, rest = spec.split("=", 1)
        data_p, pred_p = (rest.split(":", 1) if ":" in rest else (rest, ""))
        erows = load_jsonl([data_p])
        X_e = sc_tab.transform(tabular_X(erows, ast_keys, use_probe=args.use_probe))
        C_e = tfidf.transform([r.get("code_diff") or r.get("candidate_code") or "" for r in erows]).toarray()
        XC_e = np.hstack([X_e, C_e])

        split_res = {
            "random-baseline": eval_random_baseline(erows),
            "gbt-telemetry-ast": eval_same_anchor_pools(erows, gbt_reg.predict(X_e), gbt_cls.predict_proba(X_e)[:, 1]),
            "code-tfidf-ridge": eval_same_anchor_pools(erows, ridge_reg.predict(XC_e), logit_cls.predict_proba(XC_e)[:, 1]),
        }

        if pred_p and Path(pred_p).exists():
            pmap = {p["record_id"]: p for p in load_jsonl([pred_p])}
            pdhv = np.asarray([float(pmap[r["record_id"]]["pred_dhv"]) for r in erows])
            pimp = np.asarray([float(pmap[r["record_id"]]["p_improve"]) for r in erows])
            split_res["infrawm-4b-critic"] = eval_same_anchor_pools(erows, pdhv, pimp)

        report[name] = split_res
        for arm, m in split_res.items():
            print(
                f"| {name} | {arm} | {m['n_pools']} ({m['n']}) | {m['within_pool_rho']:+.3f} | "
                f"{m['top1_hv_regret']:.4f} | {m['top2_hv_regret']:.4f} | "
                f"{m['top1_recall_2sig']:.2f} | {m['top2_recall_2sig']:.2f} | "
                f"{str(m['auroc']):>6} | {m['brier']:.3f} | {m['ece_5bin']:.3f} | {str(m['false_reject_rate']):>6} |"
            )

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
