"""Shared publication visual palette & Matplotlib RC setup for EvoDeploy Paper 1."""
from __future__ import annotations

import matplotlib as mpl

PALETTE = {
    "hybrid": "#1D4ED8",       # Deep Royal Blue — EvoDeploy-Hybrid (Ours)
    "heuristic": "#0F766E",    # Deep Teal — Roofline+UCB1 (Stage-0 / Control)
    "openevolve": "#D97706",   # Warm Amber — OpenEvolve-Matched (Parity Baseline)
    "direct": "#64748B",       # Slate Gray — Direct Engine Baseline
    "alert": "#DC2626",        # Crimson — Failure / Zero-Shot Critique Blowup
    "nocrit": "#7C3AED",       # Muted Violet — Zero-Shot 4B Steer (No Critique)
    "uniform": "#14B8A6",      # Bright Teal — Roofline+UCB1 (Uniform Sub-Edit)
    "ink": "#0F172A",          # Primary text
    "muted": "#475569",        # Secondary text
    "grid": "#E2E8F0",         # Subtle gridlines
    "tint_blue": "#EFF6FF",
    "tint_teal": "#F0FDFA",
    "tint_amber": "#FFFBEB",
    "tint_red": "#FEF2F2",
    "tint_slate": "#F8FAFC",
}


def apply_paper_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "text.parse_math": False,
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "axes.labelcolor": PALETTE["ink"],
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "xtick.color": PALETTE["muted"],
        "ytick.color": PALETTE["muted"],
        "legend.fontsize": 7.6,
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CBD5E1",
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })
