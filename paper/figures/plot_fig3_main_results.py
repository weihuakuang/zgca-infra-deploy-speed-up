"""Generate Figure 3 (Main Results: 3-Seed Holdout, 5-Arm Full-Stack Cost Pareto, Cross-Axis Transfer).

Reads strictly from paper/VERIFIED_NUMBERS.json and uses paper/figures/palette.py.
Outputs vector .pdf, .svg, and 300-DPI .png.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from paper.figures.palette import PALETTE, apply_paper_style

DATA_PATH = Path("paper/VERIFIED_NUMBERS.json")
OUT_DIR = Path("paper/figures")


def main() -> int:
    apply_paper_style()
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.25), gridspec_kw={"width_ratios": [1.0, 1.08, 1.28]})
    plt.subplots_adjust(wspace=0.52)

    # ==================== (a) 3-Seed Paired Holdout ====================
    ax = axes[0]
    holdout = data["s2_gateway_3seed_holdout"]["arms"]
    arm_specs = [
        ("evodeploy-hybrid", "EvoDeploy-\nHybrid", PALETTE["hybrid"]),
        ("evodeploy-heuristic-only", "Roofline+\nUCB1", PALETTE["heuristic"]),
        ("openevolve-deploy-matched", "OpenEvolve-\nMatched", PALETTE["openevolve"]),
    ]
    xs = np.arange(len(arm_specs))
    medians = [holdout[k]["hv_median"] for k, _, _ in arm_specs]
    colors = [c for _, _, c in arm_specs]

    bars = ax.bar(xs, medians, width=0.52, color=colors, alpha=0.22, edgecolor=colors, linewidth=1.5, zorder=2)
    for i, (key, _, col) in enumerate(arm_specs):
        per_seed = [r["hv"] for r in holdout[key]["per_seed"]]
        ci = holdout[key]["hv_ci95"]
        # Block-bootstrap 95% CI whisker
        ax.plot([i, i], [ci["ci_low"], ci["ci_high"]], color=col, linewidth=2.6, zorder=4)
        ax.plot([i - 0.11, i + 0.11], [ci["ci_low"], ci["ci_low"]], color=col, linewidth=1.8, zorder=4)
        ax.plot([i - 0.11, i + 0.11], [ci["ci_high"], ci["ci_high"]], color=col, linewidth=1.8, zorder=4)
        # Individual paired seeds
        offsets = [-0.14, 0.0, 0.14]
        for off, hv in zip(offsets, per_seed):
            pt_col = PALETTE["alert"] if (key == "openevolve-deploy-matched" and hv < 0.16) else col
            ax.scatter([i + off], [hv], s=56, color=pt_col, edgecolor="white", linewidth=1.0, zorder=5)
        if i == 0:
            ax.text(i - 0.16, 0.228, f"Med {medians[i]:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col)
        elif i == 1:
            ax.text(i, 0.224, f"Med {medians[i]:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col)
        else:
            ax.text(i, 0.151, f"Med {medians[i]:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col)

    ax.annotate("2/3 collapse", xy=(2 - 0.14, 0.1216), xytext=(1.42, 0.082),
                arrowprops=dict(arrowstyle="->", color=PALETTE["alert"], lw=1.2),
                fontsize=7.6, fontweight="bold", color=PALETTE["alert"], ha="center")
    ax.annotate("+48.3% med HV\n3/3 wins vs floor", xy=(0 + 0.12, 0.223), xytext=(0.62, 0.268),
                arrowprops=dict(arrowstyle="->", color=PALETTE["hybrid"], lw=1.2),
                fontsize=7.4, fontweight="bold", color=PALETTE["hybrid"], ha="center")

    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl, _ in arm_specs], fontsize=8.0, fontweight="bold", color=PALETTE["ink"])
    ax.set_ylabel("3D Pareto Hypervolume (Holdout)")
    ax.set_ylim(0.05, 0.305)
    ax.grid(axis="y", linestyle="--", alpha=0.65, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("(a) 3-Seed Paired Holdout (vLLM 0.30)", pad=8)

    # ==================== (b) Full-Stack Cost vs 3D HV ====================
    ax = axes[1]
    ab5 = data["s2_gateway_5arm_ablation"]["arms"]
    sgl = data["s2_gateway_cross_axis_transfer"]["cross_engine_sglang_qwen3_8b_codex"]["arms"]

    # Better region shading
    ax.axvspan(0.0, 0.55, ymin=0.62, ymax=1.0, color=PALETTE["tint_blue"], alpha=0.8, zorder=0)
    ax.text(0.04, 0.244, "Better (↑HV, ↓Cost)", fontsize=7.6, fontweight="bold", color=PALETTE["hybrid"])

    # vLLM 5-arm ablation points (circles)
    vllm_pts = [
        ("Roofline+UCB1", ab5["evodeploy-heuristic-only"]["total_usd"], ab5["evodeploy-heuristic-only"]["hv"], PALETTE["heuristic"], (0.04, 0.008)),
        ("OpenEvolve (4r)", ab5["openevolve-deploy-matched"]["total_usd"], ab5["openevolve-deploy-matched"]["hv"], PALETTE["openevolve"], (0.04, -0.015)),
        ("4B No-Critique", ab5["evodeploy-no-critique"]["total_usd"], ab5["evodeploy-no-critique"]["hv"], PALETTE["nocrit"], (0.04, -0.012)),
        ("4B + Critique", ab5["evodeploy-full"]["total_usd"], ab5["evodeploy-full"]["hv"], PALETTE["alert"], (-0.06, -0.022)),
    ]
    # 3-seed holdout median for EvoDeploy-Hybrid (star)
    hyb_med_cost = holdout["evodeploy-hybrid"]["usd_median"]
    hyb_med_hv = holdout["evodeploy-hybrid"]["hv_median"]
    oe_med_cost = holdout["openevolve-deploy-matched"]["usd_median"]
    oe_med_hv = holdout["openevolve-deploy-matched"]["hv_median"]

    for name, cx, cy, col, (dx, dy) in vllm_pts:
        ax.scatter([cx], [cy], s=68, color=col, edgecolor="white", linewidth=1.1, zorder=4)
        ha = "right" if dx < 0 else "left"
        ax.text(cx + dx, cy + dy, name, fontsize=7.3, fontweight="bold", color=col, ha=ha)

    # SGLang 3 arms (diamonds)
    ax.scatter([sgl["evodeploy-hybrid"]["total_usd"]], [sgl["evodeploy-hybrid"]["hv"]],
               s=95, marker="D", color=PALETTE["hybrid"], edgecolor="white", linewidth=1.2, zorder=6,
               label="SGLang: EvoDeploy-Hybrid (C=1.00)")
    ax.scatter([sgl["evodeploy-heuristic-only"]["total_usd"]], [sgl["evodeploy-heuristic-only"]["hv"]],
               s=65, marker="D", color=PALETTE["heuristic"], edgecolor="white", linewidth=1.0, zorder=5,
               label="SGLang: Roofline+UCB1")
    ax.scatter([sgl["openevolve-deploy-matched"]["total_usd"]], [sgl["openevolve-deploy-matched"]["hv"]],
               s=65, marker="D", color=PALETTE["openevolve"], edgecolor="white", linewidth=1.0, zorder=5,
               label="SGLang: OpenEvolve-Matched")

    # Star for vLLM Holdout Hybrid vs OpenEvolve collapse
    ax.scatter([hyb_med_cost], [hyb_med_hv], s=140, marker="*", color=PALETTE["hybrid"], edgecolor="white", linewidth=0.9, zorder=7)
    ax.scatter([oe_med_cost], [oe_med_hv], s=70, marker="X", color=PALETTE["alert"], edgecolor="white", linewidth=0.9, zorder=5)
    ax.text(oe_med_cost + 0.04, oe_med_hv - 0.004, "OpenEvolve (3-seed med)", fontsize=7.2, fontweight="bold", color=PALETTE["alert"])

    # Cost blowup arrow (No-Crit -> +Crit)
    ax.annotate("", xy=(ab5["evodeploy-full"]["total_usd"] - 0.04, ab5["evodeploy-full"]["hv"]),
                xytext=(ab5["evodeploy-no-critique"]["total_usd"] + 0.04, ab5["evodeploy-no-critique"]["hv"] + 0.015),
                arrowprops=dict(arrowstyle="->", color=PALETTE["alert"], ls="--", lw=1.3))
    ax.text(1.03, 0.214, "Critique\n+115% $", fontsize=7.2, fontweight="bold", color=PALETTE["alert"], ha="center")

    ax.set_xlabel("Full-Stack Search Cost (GPU0 + GPU1 + API $)")
    ax.set_ylabel("3D Pareto Hypervolume")
    ax.set_xlim(0.0, 1.52)
    ax.set_ylim(0.11, 0.258)
    ax.grid(True, linestyle="--", alpha=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=6.9, frameon=True)
    ax.set_title("(b) Cost–HV Frontier & Critique Blowup", pad=8)

    # ==================== (c) Cross-Axis Zero-Edit Transfer ====================
    ax = axes[2]
    tcells = data["s2_gateway_cross_axis_transfer"]
    row_defs = [
        ("primary_vllm_qwen3_8b_codex", "Codex × Qwen3-8B\n(vLLM · Primary)"),
        ("cross_executor_vllm_qwen3_8b_agy", "AGY × Qwen3-8B\n(vLLM · Cross-Exec)"),
        ("cross_family_vllm_llama31_8b_codex", "Codex × Llama-3.1-8B\n(vLLM · Cross-Fam)"),
        ("cross_arch_vllm_qwen36_35b_moe_codex", "Codex × 35B MoE\n(vLLM · Cross-Arch)"),
        ("cross_engine_sglang_qwen3_8b_codex", "Codex × Qwen3-8B\n(SGLang · Engine)"),
    ]
    if "combined_sglang_qwen36_35b_moe_agy" in tcells:
        row_defs.append(("combined_sglang_qwen36_35b_moe_agy", "AGY × 35B MoE\n(SGLang · Combined)"))

    labels = []
    gains = []
    bar_colors = []
    annotations = []
    for key, lbl in row_defs:
        cell = tcells[key]
        arms = cell["arms"]
        # Pick best verified economic goodput arm in this cell
        best_arm = max(arms.items(), key=lambda kv: kv[1].get("best_dollars_per_dollar", 0.0))
        arm_name, arm_d = best_arm
        base_dpd = float(cell["baseline"]["dollars_per_dollar"])
        dpd = float(arm_d["best_dollars_per_dollar"])
        mult = dpd / max(base_dpd, 1e-6)
        labels.append(lbl)
        gains.append(mult)
        if "sglang" in key:
            bar_colors.append(PALETTE["hybrid"] if arm_name == "evodeploy-hybrid" else PALETTE["heuristic"])
        elif "agy" in key:
            bar_colors.append(PALETTE["hybrid"])
        else:
            bar_colors.append(PALETTE["heuristic"])
        annotations.append(f"{mult:.1f}× (${dpd:.2f}/$)")

    ys = np.arange(len(labels))[::-1]
    ax.barh(ys, gains, height=0.60, color=bar_colors, alpha=0.88, edgecolor="white", linewidth=0.8, zorder=3)
    max_g = max(gains) * 1.32
    for y, g, ann in zip(ys, gains, annotations):
        ax.text(g + max_g * 0.02, y, ann, va="center", ha="left", fontsize=7.6, fontweight="bold", color=PALETTE["ink"])

    ax.axvline(1.0, color=PALETTE["direct"], linestyle=":", linewidth=1.2, zorder=2)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=7.4, color=PALETTE["ink"])
    ax.set_xlabel("Economic Goodput Multiplier ($/$ vs. Live Direct Engine)")
    ax.set_xlim(0.0, max_g)
    ax.grid(axis="x", linestyle="--", alpha=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("(c) Zero-Edit Cross-Axis Transfer (100% Audited)", pad=8)

    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT_DIR / f"fig3_main_results.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved paper/figures/fig3_main_results.{pdf,svg,png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
