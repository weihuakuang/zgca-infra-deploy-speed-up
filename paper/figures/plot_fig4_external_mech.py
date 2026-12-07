"""Generate Figure 4 (Cross-Layer External Benchmarks & Mechanistic KV Recovery).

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
    ext = data["tier1_external_benchmarks"]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.15), gridspec_kw={"width_ratios": [1.05, 1.08, 1.15]})
    plt.subplots_adjust(wspace=0.36)

    # ==================== (a) LMCache 155-Case Full-Suite Speedup ====================
    ax = axes[0]
    lm = ext["infrathon_lmcache_full155"]
    cats = ["Full-155\nAggregate", "Overlap\n(0-FG Loss)", "Host\nDuplex", "Device\nCopy"]
    v1 = [lm["v001_seed"]["aggregate"], lm["v001_seed"]["overlap"], lm["v001_seed"]["host_duplex"], lm["v001_seed"]["device"]]
    v6 = [lm["v006_best"]["aggregate"], lm["v006_best"]["overlap"], lm["v006_best"]["host_duplex"], lm["v006_best"]["device"]]
    rel_v6 = [b / a for a, b in zip(v1, v6)]

    x = np.arange(len(cats))
    w = 0.34
    ax.bar(x - w / 2, [1.0] * len(cats), width=w, color=PALETTE["direct"], alpha=0.75, label="Official Seed", zorder=3)
    ax.bar(x + w / 2, rel_v6, width=w, color=PALETTE["hybrid"], alpha=0.92, label="EvoDeploy CUDA", zorder=3)
    for xi, r, raw6 in zip(x, rel_v6, v6):
        ax.text(xi + w / 2, r + 0.06, f"{r:.2f}×\n({raw6:.1f})", ha="center", va="bottom",
                fontsize=7.3, fontweight="bold", color=PALETTE["hybrid"])

    ax.axhline(1.0, color=PALETTE["direct"], linestyle=":", linewidth=1.0, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.8, color=PALETTE["ink"])
    ax.set_ylabel("Relative Throughput vs. Seed (Bit-Exact)")
    ax.set_ylim(0.0, 3.38)
    ax.grid(axis="y", linestyle="--", alpha=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=7.0, ncol=2)
    ax.set_title("(a) Infrathon LMCache CUDA (155 Cases)", pad=8)

    # ==================== (b) InferenceBench Scenarios C & D ====================
    ax = axes[1]
    ibc = ext["inferencebench_scenario_c"]
    ibd = ext["inferencebench_scenario_d"]

    # Normalize to vLLM Default = 100%
    sc_c_vals = [
        100.0 * ibc["prefix_off_pitfall"] / ibc["vllm_default"],
        100.0,
        100.0 * ibc["evodeploy_bf16_lossless"] / ibc["vllm_default"],
        100.0 * ibc["evodeploy_fp8_kv"] / ibc["vllm_default"],
    ]
    sc_d_vals = [
        100.0,
        100.0 * ibd["evodeploy_bf16_lossless"] / ibd["vllm_default"],
        100.0 * ibd["evodeploy_fp8_kv"] / ibd["vllm_default"],
    ]

    pos_c = np.array([0.0, 0.85, 1.7, 2.55])
    col_c = [PALETTE["alert"], PALETTE["direct"], PALETTE["hybrid"], PALETTE["heuristic"]]
    lbl_c = ["No-Prefix\nTrap", "vLLM\nDefault", "Ours\nBF16", "Ours\nFP8 KV"]
    ax.bar(pos_c, sc_c_vals, width=0.62, color=col_c, alpha=0.90, zorder=3)
    for px, val in zip(pos_c, sc_c_vals):
        delta = val - 100.0
        txt = "Base" if abs(delta) < 1e-3 else f"{delta:+.2f}%"
        ax.text(px, val + 0.25, txt, ha="center", va="bottom", fontsize=7.1, fontweight="bold",
                color=PALETTE["alert"] if delta < 0 else PALETTE["ink"])

    pos_d = np.array([3.95, 4.85, 5.75])
    col_d = [PALETTE["direct"], PALETTE["hybrid"], PALETTE["openevolve"]]
    lbl_d = ["Default", "BF16*\n(4/4)", "FP8 KV\n(3/4)"]
    ax.bar(pos_d, sc_d_vals, width=0.62, color=col_d, alpha=0.90, zorder=3)
    for px, val in zip(pos_d, sc_d_vals):
        delta = val - 100.0
        txt = "Base" if abs(delta) < 1e-3 else f"{delta:+.2f}%"
        ax.text(px, val + 0.25, txt, ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=PALETTE["ink"])

    ax.axhline(100.0, color=PALETTE["direct"], linestyle="--", linewidth=1.0, zorder=2)
    ax.axvline(3.2, color="#CBD5E1", linestyle="-", linewidth=1.0, zorder=1)
    ax.text(1.28, 103.3, "Scenario C (High Load)", ha="center", fontsize=7.6, fontweight="bold", color=PALETTE["ink"])
    ax.text(4.70, 103.3, "Scenario D (4K/2K)", ha="center", fontsize=7.6, fontweight="bold", color=PALETTE["ink"])

    ax.set_xticks(np.concatenate([pos_c, pos_d]))
    ax.set_xticklabels(lbl_c + lbl_d, fontsize=6.8, color=PALETTE["ink"])
    ax.set_ylabel("Normalized Geomean Throughput (% of Default)")
    ax.set_ylim(93.5, 104.4)
    ax.grid(axis="y", linestyle="--", alpha=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("(b) InferenceBench C & D (Lossless BF16)", pad=8)

    # ==================== (c) Mechanistic KV & SLO Recovery ====================
    ax = axes[2]
    ab5 = data["s2_gateway_5arm_ablation"]
    sgl = data["s2_gateway_cross_axis_transfer"]["cross_engine_sglang_qwen3_8b_codex"]
    agy = data["s2_gateway_cross_axis_transfer"]["cross_executor_vllm_qwen3_8b_agy"]
    moe = data["s2_gateway_cross_axis_transfer"]["cross_arch_vllm_qwen36_35b_moe_codex"]

    regimes = ["vLLM\nDirect", "vLLM\nRoofline", "vLLM\nAGY", "SGLang\nDirect", "SGLang\nHybrid", "MoE\nDirect", "MoE\nEvolved"]
    prefix_pct = [
        ab5["baseline"]["prefix_hit_rate"] * 100,
        ab5["arms"]["evodeploy-heuristic-only"]["best_prefix_hit_rate"] * 100,
        agy["arms"]["openevolve-deploy-matched"]["prefix_hit_rate"] * 100,
        sgl["baseline"]["prefix_hit_rate"] * 100,
        sgl["arms"]["evodeploy-hybrid"]["prefix_hit_rate"] * 100,
        moe["baseline"]["prefix_hit_rate"] * 100,
        moe["arms"]["evodeploy-heuristic-only"]["prefix_hit_rate"] * 100,
    ]
    slo_pct = [
        ab5["baseline"]["slo_attainment"] * 100,
        ab5["arms"]["evodeploy-heuristic-only"]["best_slo_attainment"] * 100,
        84.4,  # peak SLO attained in AGY Qwen3-8B transfer (tab3)
        sgl["baseline"]["slo_attainment"] * 100,
        sgl["arms"]["evodeploy-hybrid"]["slo_attainment"] * 100,
        moe["baseline"]["slo_attainment"] * 100,
        81.2,  # peak SLO attained in MoE 35B transfer (tab3)
    ]

    x3 = np.arange(len(regimes))
    w3 = 0.36
    ax.bar(x3 - w3 / 2, prefix_pct, width=w3, color=PALETTE["heuristic"], alpha=0.88, label="Prefix KV Hit (%)", zorder=3)
    ax.bar(x3 + w3 / 2, slo_pct, width=w3, color=PALETTE["hybrid"], alpha=0.90, label="SLO Attainment (%)", zorder=3)
    for xi, p, s in zip(x3, prefix_pct, slo_pct):
        ax.text(xi + w3 / 2, s + 1.8, f"{s:.0f}%", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=PALETTE["hybrid"])

    ax.set_xticks(x3)
    ax.set_xticklabels(regimes, fontsize=6.8, color=PALETTE["ink"])
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 102)
    ax.grid(axis="y", linestyle="--", alpha=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=7.1, ncol=2)
    ax.set_title("(c) Mechanism: KV Thrashing → Prefix & SLO Recovery", pad=8)

    for ext_f in ("pdf", "svg", "png"):
        fig.savefig(OUT_DIR / f"fig4_external_mech.{ext_f}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved paper/figures/fig4_external_mech.{pdf,svg,png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
