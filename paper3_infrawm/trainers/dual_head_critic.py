#!/usr/bin/env python3
"""InfraWM-4B Calibrated Dual-Head Critic (M1) built on Qwen3.5-4B + PEFT LoRA.

Architecture:
  - Backbone: Qwen3.5-4B (Qwen3_5ForConditionalGeneration, bf16) with LoRA on attention/MLP projections
  - Pooling: Last non-padding token hidden state (dim=2560)
  - Dual Heads (float32 for numerical calibration stability):
      1. delta_hv_head : scalar continuous Delta-HV prediction (Huber + Within-Pool 2*sigma_hw Bradley-Terry Ranking)
      2. risk_head     : 2 logits [logit_improve, logit_strict_pass] (BCE + Brier calibration loss)

Modes:
  - --smoke-test : 3-step bf16 forward/backward + K=16 batch inference p50/p99 latency benchmark on GPU0
  - --train      : pool-grouped training on train_id JSONL, val_id temperature calibration (frozen for OOD),
                   checkpoint export, and evaluation predictions on all supplied eval JSONLs.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL_PATH = "/vepfs-mlp2/xts001/400119/zgca-deploy-bench/models/Qwen3.5-4B"


def format_critic_prompt(rec: Dict[str, Any], max_diff_chars: int = 3200) -> str:
    """Format (hardware_context, pre-execution telemetry, 15ms 0-GPU behavioral probe, S2 code diff)."""
    am = rec.get("anchor_metrics") or {}
    ep = rec.get("exec_probe") or {}
    diff = (rec.get("code_diff") or rec.get("candidate_code") or "")[:max_diff_chars]
    probe_str = ""
    if ep:
        probe_str = (
            f"0-GPU 15ms Behavioral Probe: ok={int(ep.get('probe_ok', 0))}, "
            f"mean_active={ep.get('probe_mean_active', 0):.1f}, max_active={ep.get('probe_max_active', 0):.0f}, "
            f"mean_inflight={ep.get('probe_mean_inflight', 0):.1f}, max_inflight={ep.get('probe_max_inflight', 0):.0f}, "
            f"mean_kv_kb={ep.get('probe_mean_kv_kb', 0):.0f}, max_kv_kb={ep.get('probe_max_kv_kb', 0):.0f}, "
            f"block_rate={ep.get('probe_admit_block_rate', 0):.3f}, warm_prio={ep.get('probe_warm_priority_ratio', 0):.2f}, "
            f"deep_turn={ep.get('probe_deep_turn_ratio', 0):.2f}, sim_wait_p90={ep.get('probe_sim_wait_p90', 0):.2f}s, "
            f"sim_drain={ep.get('probe_sim_drain_t', 0):.1f}s, util_proxy={ep.get('probe_utilization_proxy', 0):.2f}, "
            f"thrash_proxy={ep.get('probe_thrash_risk_proxy', 0):.2f}\n"
        )
    return (
        f"[INFRA_CRITIC]\n"
        f"Engine: {rec.get('engine', 'vllm')} | Model: {rec.get('model_family', 'qwen3_8b')} | "
        f"Workload: {rec.get('workload', 'agent_gateway')}\n"
        f"Anchor Telemetry: steps_min={float(am.get('valid_steps_per_min') or 0):.1f}, "
        f"dpd=${float(am.get('dollars_per_dollar') or 0):.3f}, "
        f"ttft_p90_ms={float(am.get('ttft_p90_ms') or 0):.1f}, "
        f"prefix_hit={float(am.get('prefix_hit_rate') or 0):.4f}, "
        f"preemptions={int(am.get('preemptions') or 0)}, "
        f"anchor_hv3={float(rec.get('anchor_hv3') or 0):.5f}\n"
        f"{probe_str}"
        f"Candidate S2 Patch Diff:\n```python\n{diff}\n```\n"
        f"Predict [delta_hv3, P(improve), P(strict_pass)]:"
    )


class DualHeadInfraCritic(nn.Module):
    """LoRA-adapted Qwen3.5-4B backbone with float32 value & calibrated risk heads."""

    def __init__(self, backbone: nn.Module, hidden_size: int, dropout: float = 0.1):
        super().__init__()
        self.backbone = backbone
        self.head_norm = nn.LayerNorm(hidden_size, dtype=torch.float32)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 256, dtype=torch.float32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 3, dtype=torch.float32),
        )

    def _get_last_hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        model = self.backbone
        if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
            inner = model.base_model.model
        else:
            inner = model
        base_lm = getattr(inner, "language_model", None) or getattr(inner, "model", None) or inner
        out = base_lm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=False,
            use_cache=False,
            return_dict=True,
        )
        hidden = out.last_hidden_state
        last_idx = (attention_mask.long().sum(dim=1) - 1).clamp(min=0)
        batch_idx = torch.arange(hidden.size(0), device=hidden.device)
        return hidden[batch_idx, last_idx, :].float()

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        pooled = self._get_last_hidden(input_ids, attention_mask)
        h = self.dropout(self.head_norm(pooled))
        logits = self.head(h)
        return {
            "pred_dhv": logits[:, 0],
            "logit_improve": logits[:, 1],
            "logit_strict": logits[:, 2],
        }


def compute_dual_head_loss(
    out: Dict[str, torch.Tensor],
    y_dhv: torch.Tensor,
    y_improve: torch.Tensor,
    y_strict: torch.Tensor,
    sigma_deadzone: float = 0.01645,
    w_reg: float = 4.0,
    w_rank: float = 1.5,
    w_bce: float = 1.0,
    w_brier: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Joint Huber regression + 2*sigma_hw Bradley-Terry ranking + BCE + Brier calibration loss."""
    pred_dhv = out["pred_dhv"]
    p_imp = torch.sigmoid(out["logit_improve"])
    p_str = torch.sigmoid(out["logit_strict"])

    loss_reg = F.huber_loss(pred_dhv, y_dhv, delta=0.05)
    loss_bce = F.binary_cross_entropy_with_logits(out["logit_improve"], y_improve) + 0.5 * F.binary_cross_entropy_with_logits(
        out["logit_strict"], y_strict
    )
    loss_brier = F.mse_loss(p_imp, y_improve) + 0.5 * F.mse_loss(p_str, y_strict)

    diff_true = y_dhv.unsqueeze(1) - y_dhv.unsqueeze(0)
    diff_pred = pred_dhv.unsqueeze(1) - pred_dhv.unsqueeze(0)
    valid_pairs = diff_true > sigma_deadzone
    if valid_pairs.any():
        loss_rank = F.softplus(-12.0 * diff_pred[valid_pairs]).mean()
    else:
        loss_rank = pred_dhv.new_tensor(0.0)

    total = w_reg * loss_reg + w_rank * loss_rank + w_bce * loss_bce + w_brier * loss_brier
    return {
        "total": total,
        "reg": loss_reg.detach(),
        "rank": loss_rank.detach(),
        "bce": loss_bce.detach(),
        "brier": loss_brier.detach(),
    }


def build_model_and_tokenizer(model_path: str, lora_r: int = 16, device: str = "cuda:0") -> Tuple[DualHeadInfraCritic, Any]:
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    hidden_size = getattr(cfg, "hidden_size", None) or getattr(getattr(cfg, "text_config", None), "hidden_size", 2560)
    try:
        base = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map={"": device},
        )
    except Exception:
        base = AutoModel.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map={"": device},
        )
    if hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()

    linear_names = set()
    for name, mod in base.named_modules():
        if isinstance(mod, nn.Linear):
            leaf = name.split(".")[-1]
            if leaf in {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "out_proj"}:
                linear_names.add(leaf)
    target_modules = sorted(linear_names) if linear_names else ["q_proj", "v_proj", "o_proj"]
    print(f"[InfraWM] Qwen3.5-4B hidden_size={hidden_size}, LoRA targets={target_modules}", flush=True)

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        target_modules=target_modules,
        bias="none",
    )
    peft_backbone = get_peft_model(base, lora_cfg)
    peft_backbone.print_trainable_parameters()
    critic = DualHeadInfraCritic(peft_backbone, hidden_size=hidden_size).to(device)
    return critic, tok


def load_jsonl_list(paths: List[str]) -> List[Dict[str, Any]]:
    rows = []
    for p in paths:
        for line in Path(p).open("r", encoding="utf-8"):
            if line.strip():
                rows.append(json.loads(line))
    return rows


@torch.no_grad()
def predict_records(
    critic: DualHeadInfraCritic,
    tok: Any,
    recs: List[Dict[str, Any]],
    max_len: int,
    device: str,
    batch_size: int = 8,
    temp_improve: float = 1.0,
    temp_strict: float = 1.0,
) -> List[Dict[str, Any]]:
    critic.eval()
    preds: List[Dict[str, Any]] = []
    for i in range(0, len(recs), batch_size):
        chunk = recs[i : i + batch_size]
        prompts = [format_critic_prompt(r) for r in chunk]
        enc = tok(prompts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        out = critic(enc["input_ids"], enc["attention_mask"])
        pdhv = out["pred_dhv"].cpu().numpy()
        limp = out["logit_improve"].cpu().numpy()
        lstr = out["logit_strict"].cpu().numpy()
        pimp = 1.0 / (1.0 + np.exp(-np.clip(limp / max(temp_improve, 0.05), -20, 20)))
        pstr = 1.0 / (1.0 + np.exp(-np.clip(lstr / max(temp_strict, 0.05), -20, 20)))
        for r, d, li, ls, pi, ps in zip(chunk, pdhv, limp, lstr, pimp, pstr):
            preds.append(
                {
                    "record_id": r["record_id"],
                    "pool_id": r.get("pool_id", ""),
                    "split_role": r.get("split_role", ""),
                    "pred_dhv": round(float(d), 6),
                    "logit_improve": round(float(li), 5),
                    "logit_strict": round(float(ls), 5),
                    "p_improve": round(float(pi), 5),
                    "p_strict": round(float(ps), 5),
                }
            )
    return preds


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    """Grid-search scalar temperature T in [0.25, 5.0] minimizing Brier + 0.5*NLL on val_id."""
    if len(logits) < 4 or len(set(targets.tolist())) < 2:
        return 1.0
    best_t, best_loss = 1.0, 1e9
    for t in np.linspace(0.25, 5.0, 96):
        p = 1.0 / (1.0 + np.exp(-np.clip(logits / t, -20, 20)))
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        brier = float(np.mean((p - targets) ** 2))
        nll = float(-np.mean(targets * np.log(p) + (1.0 - targets) * np.log(1.0 - p)))
        score = brier + 0.3 * nll
        if score < best_loss:
            best_loss = score
            best_t = float(t)
    return round(best_t, 4)


def run_train(args: argparse.Namespace) -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    train_recs = load_jsonl_list(args.train_jsonl)
    val_recs = load_jsonl_list(args.val_jsonl)
    print(f"[train] Loaded {len(train_recs)} train records, {len(val_recs)} val_id records.", flush=True)

    # Group train records into Same-Anchor pools so pairwise ranking loss compares within-pool!
    pools_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in train_recs:
        pools_map[r.get("pool_id", r["record_id"])].append(r)
    train_pools = list(pools_map.values())
    print(f"[train] Grouped into {len(train_pools)} Same-Anchor training pools.", flush=True)

    critic, tok = build_model_and_tokenizer(args.model_path, lora_r=args.lora_r, device=device)

    # Separate learning rates: higher lr for freshly initialized float32 head, conservative lr for LoRA
    lora_params = [p for n, p in critic.named_parameters() if p.requires_grad and "backbone" in n]
    head_params = [p for n, p in critic.named_parameters() if p.requires_grad and "backbone" not in n]
    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": head_params, "lr": args.head_lr, "weight_decay": 0.01},
        ]
    )
    total_steps = args.epochs * len(train_pools)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=args.lr * 0.1)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val_score = -1e9
    best_ckpt_state = None
    train_log = []
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        critic.train()
        random.shuffle(train_pools)
        ep_losses = []

        for pool in train_pools:
            # Evaluate pool in micro-batches of 4 while accumulating full pool hidden/predictions?
            # Even cleaner: forward 2 micro-batches of 4 with grad_checkpointing, concat outputs (size 8),
            # compute exact within-pool pairwise ranking + Huber + BCE + Brier loss, single backward!
            opt.zero_grad(set_to_none=True)
            prompts = [format_critic_prompt(r) for r in pool]
            y_dhv = torch.tensor([float(r.get("delta_hv3") or 0.0) for r in pool], dtype=torch.float32, device=device)
            y_imp = (y_dhv > 0.0).float()
            y_str = torch.tensor([1.0 if r.get("strict_pass", True) else 0.0 for r in pool], dtype=torch.float32, device=device)

            enc = tok(prompts, padding=True, truncation=True, max_length=args.max_len, return_tensors="pt").to(device)
            # Forward full pool (K=8, max_len<=1024) in 2 chunks to stay well under 20 GiB VRAM
            if len(pool) <= 4:
                out = critic(enc["input_ids"], enc["attention_mask"])
            else:
                mid = len(pool) // 2
                o1 = critic(enc["input_ids"][:mid], enc["attention_mask"][:mid])
                o2 = critic(enc["input_ids"][mid:], enc["attention_mask"][mid:])
                out = {k: torch.cat([o1[k], o2[k]], dim=0) for k in o1}

            ld = compute_dual_head_loss(out, y_dhv, y_imp, y_str, sigma_deadzone=args.sigma_deadzone)
            ld["total"].backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_losses.append(float(ld["total"].item()))

        # Evaluate on val_id (within-pool mean Spearman rho - Brier)
        val_preds = predict_records(critic, tok, val_recs, max_len=args.max_len, device=device)
        val_by_pool = defaultdict(list)
        for r, p in zip(val_recs, val_preds):
            val_by_pool[r.get("pool_id", "p0")].append((float(r.get("delta_hv3") or 0.0), p["pred_dhv"], p["p_improve"]))
        rhos = []
        for items in val_by_pool.values():
            yt = np.asarray([x[0] for x in items])
            yp = np.asarray([x[1] for x in items])
            if np.std(yt) > 1e-9 and np.std(yp) > 1e-9:
                from scipy.stats import spearmanr
                rv = float(spearmanr(yt, yp).statistic)
                if not math.isnan(rv):
                    rhos.append(rv)
        mean_rho = float(np.mean(rhos)) if rhos else 0.0
        y_val_bin = np.asarray([1.0 if float(r.get("delta_hv3") or 0.0) > 0.0 else 0.0 for r in val_recs])
        p_val_imp = np.asarray([p["p_improve"] for p in val_preds])
        val_brier = float(np.mean((p_val_imp - y_val_bin) ** 2))
        sel_score = mean_rho - val_brier
        row_log = {
            "epoch": epoch,
            "train_loss": round(float(np.mean(ep_losses)), 5),
            "val_id_within_pool_rho": round(mean_rho, 4),
            "val_id_brier": round(val_brier, 4),
            "sel_score": round(sel_score, 4),
            "elapsed_s": round(time.perf_counter() - t_start, 1),
        }
        train_log.append(row_log)
        print(f"[epoch {epoch}/{args.epochs}] {json.dumps(row_log)}", flush=True)

        if sel_score > best_val_score:
            best_val_score = sel_score
            # Keep CPU copy of trainable weights only (~110 MB)
            best_ckpt_state = {k: v.detach().cpu().clone() for k, v in critic.state_dict().items() if "lora_" in k or k.startswith("head")}

    # Restore best val_id checkpoint
    if best_ckpt_state is not None:
        missing, unexpected = critic.load_state_dict(best_ckpt_state, strict=False)
        print(f"[train] Restored best val_id checkpoint (sel_score={best_val_score:.4f}).", flush=True)

    # Fit frozen source-domain scalar temperatures strictly on val_id
    val_raw = predict_records(critic, tok, val_recs, max_len=args.max_len, device=device)
    t_imp = fit_temperature(
        np.asarray([p["logit_improve"] for p in val_raw]),
        np.asarray([1.0 if float(r.get("delta_hv3") or 0.0) > 0.0 else 0.0 for r in val_recs]),
    )
    t_str = fit_temperature(
        np.asarray([p["logit_strict"] for p in val_raw]),
        np.asarray([1.0 if r.get("strict_pass", True) else 0.0 for r in val_recs]),
    )
    print(f"[calib] Frozen val_id temperatures: T_improve={t_imp}, T_strict={t_str}", flush=True)

    # Save LoRA adapter + float32 critic head + training summary
    critic.backbone.save_pretrained(str(out_dir / "lora_adapter"))
    torch.save(
        {"head_norm": critic.head_norm.state_dict(), "head": critic.head.state_dict(), "T_improve": t_imp, "T_strict": t_str},
        out_dir / "critic_head.pt",
    )

    # Emit calibrated predictions for every eval split using FROZEN source temperatures
    for eval_spec in args.eval_jsonl:
        name, path = eval_spec.split("=", 1) if "=" in eval_spec else (Path(eval_spec).stem, eval_spec)
        erecs = load_jsonl_list([path])
        epreds = predict_records(critic, tok, erecs, max_len=args.max_len, device=device, temp_improve=t_imp, temp_strict=t_str)
        pred_file = out_dir / f"preds_{name}.jsonl"
        with pred_file.open("w", encoding="utf-8") as f:
            for pr in epreds:
                f.write(json.dumps(pr) + "\n")
        print(f"[eval] Wrote {len(epreds)} predictions -> {pred_file}", flush=True)

    summary = {
        "model_path": args.model_path,
        "train_records": len(train_recs),
        "train_pools": len(train_pools),
        "val_records": len(val_recs),
        "epochs": args.epochs,
        "lora_r": args.lora_r,
        "sigma_deadzone": args.sigma_deadzone,
        "T_improve": t_imp,
        "T_strict": t_str,
        "best_val_sel_score": round(best_val_score, 4),
        "train_wall_s": round(time.perf_counter() - t_start, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024**3), 2) if device.startswith("cuda") else 0.0,
        "epoch_log": train_log,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def run_smoke_test(model_path: str, data_path: Optional[str], max_len: int = 1024) -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    critic, tok = build_model_and_tokenizer(model_path, lora_r=16, device=device)
    load_s = time.perf_counter() - t0

    if data_path and Path(data_path).exists():
        recs = [json.loads(l) for l in Path(data_path).open() if l.strip()][:8]
        prompts = [format_critic_prompt(r) for r in recs]
        y_dhv = torch.tensor([float(r.get("delta_hv3") or 0.0) for r in recs], dtype=torch.float32, device=device)
        y_imp = (y_dhv > 0.0).float()
        y_str = torch.tensor([1.0 if r.get("strict_pass", True) else 0.0 for r in recs], dtype=torch.float32, device=device)
    else:
        prompts = [f"[INFRA_CRITIC]\nEngine: vllm | Anchor HV=0.20\nCandidate patch {i}: max_active={16+i}" for i in range(8)]
        y_dhv = torch.linspace(-0.04, 0.08, 8, device=device)
        y_imp = (y_dhv > 0.0).float()
        y_str = torch.ones(8, device=device)

    enc = tok(prompts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
    opt = torch.optim.AdamW([p for p in critic.parameters() if p.requires_grad], lr=2e-4)

    critic.train()
    losses = []
    for _step in range(3):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for s_i in range(0, 8, 4):
            out = critic(enc["input_ids"][s_i : s_i + 4], enc["attention_mask"][s_i : s_i + 4])
            loss_dict = compute_dual_head_loss(out, y_dhv[s_i : s_i + 4], y_imp[s_i : s_i + 4], y_str[s_i : s_i + 4])
            (loss_dict["total"] * 0.5).backward()
            step_loss += float(loss_dict["total"].item()) * 0.5
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        opt.step()
        losses.append(round(step_loss, 5))

    critic.eval()
    prompts_16 = (prompts * 2)[:16]
    enc16 = tok(prompts_16, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
    lat_ms = []
    with torch.no_grad():
        for i in range(12):
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            ts = time.perf_counter()
            _ = critic(enc16["input_ids"], enc16["attention_mask"])
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            dt = (time.perf_counter() - ts) * 1000.0
            if i >= 2:
                lat_ms.append(dt)

    peak_mem_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.startswith("cuda") else 0.0
    print(
        json.dumps(
            {
                "status": "PASS",
                "model_path": model_path,
                "load_s": round(load_s, 2),
                "train_3step_losses": losses,
                "peak_vram_gb": round(peak_mem_gb, 2),
                "batch16_seq_len": int(enc16["input_ids"].shape[1]),
                "batch16_latency_p50_ms": round(float(np.percentile(lat_ms, 50)), 2),
                "batch16_latency_p99_ms": round(float(np.percentile(lat_ms, 99)), 2),
                "per_candidate_p50_ms": round(float(np.percentile(lat_ms, 50)) / 16.0, 2),
            },
            indent=2,
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    ap.add_argument("--data-path", default="")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--train-jsonl", nargs="+", default=[])
    ap.add_argument("--val-jsonl", nargs="+", default=[])
    ap.add_argument("--eval-jsonl", nargs="*", default=[])
    ap.add_argument("--out-dir", default="paper3_infrawm/checkpoints/critic_v1")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--sigma-deadzone", type=float, default=0.01645)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.smoke_test:
        run_smoke_test(args.model_path, args.data_path or None, max_len=args.max_len)
    elif args.train:
        run_train(args)


if __name__ == "__main__":
    main()
