#!/usr/bin/env python3
"""Stage-0 Critic Baseline Anchors (EXP-P3-CRITIC-SEED-01).

Evaluates non-neural and zero-shot Critic baselines on harvested real-hardware S2 gateway patches:
  1. zeroshot-4b-raw         : raw zero-shot critique_win_prob logged on live runs
  2. zeroshot-4b-platt       : Platt-calibrated (logistic scaling fit strictly on dev_id_vllm)
  3. gbt-telemetry-ast       : GradientBoosting / XGBoost on pre-execution telemetry + static AST features
  4. code-tfidf-ridge        : TF-IDF code-diff tokens + telemetry with Ridge (Delta HV) & Logistic (P(improve))

Strictly enforces:
  - Fit ONLY on dev_id_vllm (group-aware CV by code_hash for ID eval; frozen source thresholds for all OOD splits)
  - Reports Spearman rho, MAE(Delta HV), AUROC, Brier, ECE, False-Reject Rate (@0.5),
    and per-run Top-1 HV Regret / Best-Patch Recall (D1, D5).
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "paper3_infrawm" / "data" / "seed_v0" / "gateway_s2_seed.jsonl"
OUT_PATH = REPO_ROOT / "paper3_infrawm" / "data" / "seed_v0" / "stage0_critic_baselines.json"

TELEM_KEYS = [
    "valid_steps_per_min",
    "dollars_per_dollar",
    "ttft_p90_ms",
    "prefix_hit_rate",
    "preemptions",
]


def load_rows() -> List[Dict[str, Any]]:
    rows = []
    with DATA_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get("delta_hv3") is not None:
                    rows.append(r)
    return rows


def build_tabular_matrix(rows: List[Dict[str, Any]], ast_keys: List[str]) -> np.ndarray:
    X = []
    for r in rows:
        am = r.get("anchor_metrics") or {}
        af = r.get("ast_features") or {}
        vec = [float(am.get(k) or 0.0) for k in TELEM_KEYS]
        vec.append(float(r.get("anchor_hv3") or 0.0))
        vec.extend(float(af.get(k) or 0.0) for k in ast_keys)
        X.append(vec)
    return np.asarray(X, dtype=np.float64)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    y_prob = np.clip(y_prob, 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def evaluate_predictions(
    rows: List[Dict[str, Any]],
    pred_dhv: np.ndarray,
    pred_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    y_dhv = np.asarray([float(r["delta_hv3"]) for r in rows], dtype=np.float64)
    y_bin = (y_dhv > 0.0).astype(int)
    pred_prob = np.clip(pred_prob, 1e-4, 1.0 - 1e-4)

    rho = float(spearmanr(y_dhv, pred_dhv).statistic) if len(rows) >= 3 and np.std(pred_dhv) > 1e-12 else 0.0
    if math.isnan(rho):
        rho = 0.0
    mae = float(np.mean(np.abs(y_dhv - pred_dhv)))
    auroc = float(roc_auc_score(y_bin, pred_prob)) if len(set(y_bin.tolist())) == 2 else None
    brier = float(brier_score_loss(y_bin, pred_prob))
    ece = compute_ece(y_bin, pred_prob, n_bins=5)

    pos_mask = y_bin == 1
    false_reject = float(np.mean(pred_prob[pos_mask] < threshold)) if np.any(pos_mask) else None

    # Per-run pool Top-1 HV Regret and Best-Patch Recall
    by_run: Dict[str, List[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        by_run[r["source_db"]].append(idx)
    regrets = []
    recalls = []
    for run_id, idxs in by_run.items():
        if len(idxs) < 2:
            continue
        true_hvs = np.asarray([float(rows[i]["hv3"] or 0.0) for i in idxs])
        scores = np.asarray([float(pred_dhv[i]) for i in idxs])
        best_true = float(np.max(true_hvs))
        chosen = int(np.argmax(scores))
        regrets.append(max(0.0, best_true - float(true_hvs[chosen])))
        recalls.append(1.0 if abs(float(true_hvs[chosen]) - best_true) <= 1e-6 else 0.0)

    return {
        "n": len(rows),
        "n_pos": int(np.sum(y_bin)),
        "spearman_rho": round(rho, 4),
        "mae_dhv": round(mae, 5),
        "auroc": round(auroc, 4) if auroc is not None else None,
        "brier": round(brier, 4),
        "ece_5bin": round(ece, 4),
        "false_reject_rate": round(false_reject, 4) if false_reject is not None else None,
        "pool_top1_hv_regret": round(float(np.mean(regrets)), 5) if regrets else None,
        "pool_top1_best_recall": round(float(np.mean(recalls)), 4) if recalls else None,
        "n_pools": len(regrets),
    }


def main() -> None:
    rows = load_rows()
    ast_keys = sorted((rows[0].get("ast_features") or {}).keys())

    splits: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        splits[r["split_role"]].append(r)

    train_rows = splits["dev_id_vllm"]
    X_train = build_tabular_matrix(train_rows, ast_keys)
    y_train_dhv = np.asarray([float(r["delta_hv3"]) for r in train_rows], dtype=np.float64)
    y_train_bin = (y_train_dhv > 0.0).astype(int)
    p_zs_train = np.asarray([float(r.get("critique_win_prob") or 0.5) for r in train_rows], dtype=np.float64)
    code_train = [r.get("code_diff") or r.get("candidate_code") or "" for r in train_rows]
    groups_train = np.asarray([r["code_hash"] for r in train_rows])

    # 1. Fit Platt calibration on zero-shot 4B strictly on dev_id_vllm
    platt = LogisticRegression(C=1.0)
    platt.fit(p_zs_train.reshape(-1, 1), y_train_bin)

    # 2. Fit GBT (Telemetry + AST) strictly on dev_id_vllm
    scaler_tab = StandardScaler().fit(X_train)
    X_train_s = scaler_tab.transform(X_train)
    gbt_reg = GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, random_state=42)
    gbt_cls = GradientBoostingClassifier(n_estimators=80, max_depth=3, learning_rate=0.05, random_state=42)
    gbt_reg.fit(X_train_s, y_train_dhv)
    gbt_cls.fit(X_train_s, y_train_bin)

    # 3. Fit Code-TFIDF + Telemetry Ridge/Logistic strictly on dev_id_vllm
    tfidf = TfidfVectorizer(max_features=300, token_pattern=r"[A-Za-z_][A-Za-z0-9_]+", ngram_range=(1, 2))
    C_train = tfidf.fit_transform(code_train).toarray()
    XC_train = np.hstack([X_train_s, C_train])
    ridge_reg = Ridge(alpha=5.0).fit(XC_train, y_train_dhv)
    logit_cls = LogisticRegression(C=0.5, max_iter=500).fit(XC_train, y_train_bin)

    # GroupKFold OOF predictions on dev_id_vllm (leakage-free by code_hash)
    n_groups = len(set(groups_train.tolist()))
    gkf = GroupKFold(n_splits=min(5, n_groups))
    oof = {
        "zeroshot-4b-raw": (p_zs_train.copy(), p_zs_train.copy()),
        "zeroshot-4b-platt": (np.zeros_like(y_train_dhv), np.zeros_like(y_train_dhv)),
        "gbt-telemetry-ast": (np.zeros_like(y_train_dhv), np.zeros_like(y_train_dhv)),
        "code-tfidf-ridge": (np.zeros_like(y_train_dhv), np.zeros_like(y_train_dhv)),
    }
    for tr_i, va_i in gkf.split(X_train, y_train_bin, groups_train):
        # Platt
        p_m = LogisticRegression(C=1.0).fit(p_zs_train[tr_i].reshape(-1, 1), y_train_bin[tr_i])
        pp = p_m.predict_proba(p_zs_train[va_i].reshape(-1, 1))[:, 1]
        oof["zeroshot-4b-platt"][0][va_i] = pp
        oof["zeroshot-4b-platt"][1][va_i] = pp
        # GBT
        sc = StandardScaler().fit(X_train[tr_i])
        gr = GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, random_state=42).fit(sc.transform(X_train[tr_i]), y_train_dhv[tr_i])
        gc = GradientBoostingClassifier(n_estimators=80, max_depth=3, learning_rate=0.05, random_state=42).fit(sc.transform(X_train[tr_i]), y_train_bin[tr_i])
        oof["gbt-telemetry-ast"][0][va_i] = gr.predict(sc.transform(X_train[va_i]))
        oof["gbt-telemetry-ast"][1][va_i] = gc.predict_proba(sc.transform(X_train[va_i]))[:, 1]
        # TFIDF + Telemetry
        tv = TfidfVectorizer(max_features=300, token_pattern=r"[A-Za-z_][A-Za-z0-9_]+", ngram_range=(1, 2))
        c_tr = tv.fit_transform([code_train[i] for i in tr_i]).toarray()
        c_va = tv.transform([code_train[i] for i in va_i]).toarray()
        xc_tr = np.hstack([sc.transform(X_train[tr_i]), c_tr])
        xc_va = np.hstack([sc.transform(X_train[va_i]), c_va])
        rr = Ridge(alpha=5.0).fit(xc_tr, y_train_dhv[tr_i])
        lc = LogisticRegression(C=0.5, max_iter=500).fit(xc_tr, y_train_bin[tr_i])
        oof["code-tfidf-ridge"][0][va_i] = rr.predict(xc_va)
        oof["code-tfidf-ridge"][1][va_i] = lc.predict_proba(xc_va)[:, 1]

    results: Dict[str, Dict[str, Any]] = {"dev_id_vllm_groupcv": {}}
    for arm, (pdhv, pprob) in oof.items():
        results["dev_id_vllm_groupcv"][arm] = evaluate_predictions(train_rows, pdhv, pprob)

    # Evaluate frozen source models across all held-out / OOD splits (zero target-domain retuning)
    eval_split_order = [
        "holdout_3seed_vllm",
        "ood_vllm_agy",
        "ood_vllm_35b_moe",
        "ood_sglang_qwen3_8b",
        "ood_sglang_35b_moe_agy",
    ]
    # Also combined OOD pool
    combined_ood = []
    for s in ["ood_vllm_agy", "ood_vllm_35b_moe", "ood_sglang_qwen3_8b", "ood_sglang_35b_moe_agy"]:
        combined_ood.extend(splits.get(s, []))
    eval_splits = [(s, splits[s]) for s in eval_split_order if splits.get(s)]
    eval_splits.append(("ood_all_combined", combined_ood))

    for split_name, srows in eval_splits:
        X_s = scaler_tab.transform(build_tabular_matrix(srows, ast_keys))
        p_zs = np.asarray([float(r.get("critique_win_prob") or 0.5) for r in srows], dtype=np.float64)
        C_s = tfidf.transform([r.get("code_diff") or r.get("candidate_code") or "" for r in srows]).toarray()
        XC_s = np.hstack([X_s, C_s])

        p_platt = platt.predict_proba(p_zs.reshape(-1, 1))[:, 1]
        results[split_name] = {
            "zeroshot-4b-raw": evaluate_predictions(srows, p_zs, p_zs),
            "zeroshot-4b-platt": evaluate_predictions(srows, p_platt, p_platt),
            "gbt-telemetry-ast": evaluate_predictions(srows, gbt_reg.predict(X_s), gbt_cls.predict_proba(X_s)[:, 1]),
            "code-tfidf-ridge": evaluate_predictions(srows, ridge_reg.predict(XC_s), logit_cls.predict_proba(XC_s)[:, 1]),
        }

    OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    # Print compact Markdown summary table
    print("| Split | Arm | n (pos) | Spearman rho | AUROC | Brier | ECE | FalseRej | Top1 Regret | Top1 Recall |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sp, arms in results.items():
        for arm, m in arms.items():
            print(
                f"| {sp} | {arm} | {m['n']} ({m['n_pos']}) | {m['spearman_rho']:+.3f} | "
                f"{str(m['auroc']):>6} | {m['brier']:.3f} | {m['ece_5bin']:.3f} | "
                f"{str(m['false_reject_rate']):>6} | {str(m['pool_top1_hv_regret']):>8} | {str(m['pool_top1_best_recall']):>6} |"
            )


if __name__ == "__main__":
    main()
