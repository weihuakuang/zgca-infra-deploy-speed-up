"""Build Round-3 publication-grade editable vector SVG + PDF + high-res PNG for Fig 1 & Fig 2.

Addresses every P0/P1 directive from paper/figures/audit/judge_r2.json:
- Low slide-ification risk: minimal nested boxes, crisp 2-4 word role labels, large readable glyphs.
- Explicit Stage I (Round-0 Roofline+UCB1 Warm-Start) & Stage II (Recurring S1xS2 Co-Evolution) brackets.
- Explicit 2xA100-80GB Two-GPU Rail (GPU0 billed SLM, GPU1 exclusive c=1) + Arrival-to-Drain Timeline.
- Paired seed markers (circle/square/triangle) connected by thin pair links in Fig 1 + compact coverage matrix.
- Unambiguous single candidate flow (x_S1, x_S2) -> StaticGate -> Critique -> 25s Smoke -> GPU1 Replay -> Strict Gate.
- Non-crossing feedback ports & true sub-edit HERO crossover glyph (carrying colors into offspring).
"""
from __future__ import annotations

from pathlib import Path
from playwright.sync_api import sync_playwright

OUT_DIR = Path("paper/figures")

C_S2 = "#1D4ED8"
C_S1 = "#0F766E"
C_OPEN = "#D97706"
C_DIRECT = "#64748B"
C_ALERT = "#DC2626"
C_SLM = "#7C3AED"
C_INK = "#0F172A"
C_MUTED = "#475569"


def build_fig1_svg() -> str:
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 740" width="1600" height="740" font-family="DejaVu Sans, Arial, Helvetica, sans-serif">
  <defs>
    <marker id="f1-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C_INK}"/>
    </marker>
    <marker id="f1-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C_S2}"/>
    </marker>
    <marker id="f1-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C_S1}"/>
    </marker>
    <marker id="f1-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C_ALERT}"/>
    </marker>
    <marker id="f1-slm" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C_SLM}"/>
    </marker>
  </defs>

  <rect width="1600" height="740" fill="#FFFFFF"/>

  <!-- ==================== ROW 1: COMPACT TASK & 2xA100 HARDWARE STRIP ==================== -->
  <rect x="20" y="16" width="1560" height="122" rx="12" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5"/>
  <text x="38" y="39" font-size="13.5" font-weight="700" fill="{C_INK}">(a) Lossless Deployment Problem on Fixed 2×A100-80GB</text>

  <!-- Frozen Model + 2-GPU Rail -->
  <rect x="38" y="50" width="270" height="76" rx="8" fill="#FFFFFF" stroke="#CBD5E1"/>
  <text x="173" y="70" text-anchor="middle" font-size="12" font-weight="700" fill="{C_INK}">Frozen Model · Upstream Engine</text>
  <rect x="50" y="80" width="118" height="34" rx="5" fill="#FAF5FF" stroke="{C_SLM}"/>
  <text x="109" y="101" text-anchor="middle" font-size="10.2" font-weight="700" fill="{C_SLM}">GPU0: Billed SLM</text>
  <rect x="176" y="80" width="120" height="34" rx="5" fill="#F0FDFA" stroke="{C_S1}"/>
  <text x="236" y="101" text-anchor="middle" font-size="10.2" font-weight="700" fill="{C_S1}">GPU1: Excl. (c=1)</text>

  <path d="M 312 88 L 344 88" stroke="{C_INK}" stroke-width="2.2" marker-end="url(#f1-ink)"/>

  <!-- Arrival-to-Drain Timeline (distinct scoring vs admission) -->
  <rect x="350" y="50" width="590" height="76" rx="8" fill="#FFFFFF" stroke="#CBD5E1"/>
  <line x1="372" y1="84" x2="916" y2="84" stroke="#64748B" stroke-width="2"/>
  <circle cx="372" cy="84" r="4.5" fill="{C_INK}"/>
  <circle cx="916" cy="84" r="4.5" fill="{C_S1}"/>
  <text x="372" y="72" font-size="10" font-weight="700" fill="{C_INK}">t_arrive</text>
  <text x="916" y="72" text-anchor="end" font-size="10" font-weight="700" fill="{C_S1}">Full Drain</text>
  <!-- Shaded steady-state bracket -->
  <rect x="466" y="60" width="286" height="24" fill="{C_S2}" opacity="0.16" stroke="{C_S2}" stroke-dasharray="4 3"/>
  <text x="609" y="76" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_S2}">[t_warm, t_arr_end] · SLA Goodput (TTFT/TPOT)</text>
  <!-- Bottom drain arrow -->
  <line x1="378" y1="104" x2="910" y2="104" stroke="{C_S1}" stroke-width="1.8" marker-end="url(#f1-teal)"/>
  <text x="644" y="118" text-anchor="middle" font-size="10.2" font-weight="700" fill="{C_S1}">Full-Drain Strict Gate G_strict(x; W, E)=1 (T=0 Envelope E · KV Checksum · 0% Drop)</text>

  <path d="M 944 88 L 976 88" stroke="{C_S2}" stroke-width="2.2" marker-end="url(#f1-blue)"/>

  <!-- 3 Pareto Targets + Dual Caps -->
  <rect x="982" y="50" width="580" height="76" rx="8" fill="#EFF6FF" stroke="#93C5FD" stroke-width="1.5"/>
  <rect x="996" y="60" width="168" height="30" rx="6" fill="#FFFFFF" stroke="{C_S2}"/>
  <text x="1080" y="79" text-anchor="middle" font-size="10.8" font-weight="700" fill="{C_S2}">↑ SLA Goodput (tok/s)</text>
  <rect x="1174" y="60" width="176" height="30" rx="6" fill="#FFFFFF" stroke="{C_S1}"/>
  <text x="1262" y="79" text-anchor="middle" font-size="10.8" font-weight="700" fill="{C_S1}">↓ E2E p99 (t_arrive)</text>
  <rect x="1360" y="60" width="188" height="30" rx="6" fill="#FFFFFF" stroke="{C_SLM}"/>
  <text x="1454" y="79" text-anchor="middle" font-size="10.8" font-weight="700" fill="{C_SLM}">↓ Peak VRAM (NVML)</text>
  <text x="1272" y="114" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1E3A8A">Joint x ∈ S1 × S2 · Shared Parity Caps (T_max, B_max)</text>

  <!-- ==================== ROW 2: THREE VISUAL FAILURE → REMEDY PAIRS ==================== -->
  <rect x="20" y="152" width="1560" height="214" rx="12" fill="#FFFBFB" stroke="#FECACA" stroke-width="1.5"/>
  <text x="38" y="176" font-size="13.5" font-weight="700" fill="#991B1B">(b) Diagnosed Failure Regimes → EvoDeploy Remedies</text>

  <!-- Pair 1: S1 Plateau -->
  <g transform="translate(38, 190)">
    <text x="0" y="14" font-size="12" font-weight="700" fill="{C_INK}">1. S1 Plateau → Joint S1×S2</text>
    <rect x="0" y="24" width="222" height="132" rx="8" fill="#FEF2F2" stroke="#FCA5A5"/>
    <line x1="34" y1="126" x2="206" y2="126" stroke="#94A3B8" stroke-width="1.2"/>
    <line x1="34" y1="42" x2="34" y2="126" stroke="#94A3B8" stroke-width="1.2"/>
    <text x="16" y="84" text-anchor="middle" font-size="9.5" fill="{C_MUTED}" transform="rotate(-90 16 84)">E2E p99</text>
    <rect x="42" y="60" width="156" height="16" fill="#FCA5A5" opacity="0.5"/>
    <polyline points="50,69 78,67 106,68 134,69 162,66 190,68" fill="none" stroke="{C_ALERT}" stroke-width="2.4"/>
    <circle cx="50" cy="69" r="3" fill="{C_ALERT}"/>
    <circle cx="78" cy="67" r="3" fill="{C_ALERT}"/>
    <circle cx="106" cy="68" r="3" fill="{C_ALERT}"/>
    <circle cx="134" cy="69" r="3" fill="{C_ALERT}"/>
    <circle cx="162" cy="66" r="3" fill="{C_ALERT}"/>
    <circle cx="190" cy="68" r="3" fill="{C_ALERT}"/>
    <text x="120" y="54" text-anchor="middle" font-size="10.2" font-weight="700" fill="{C_ALERT}">0.8% Spread (6 S1)</text>
    <text x="120" y="114" text-anchor="middle" font-size="9.5" fill="#991B1B">batch&gt;8192 breaks T=0</text>
    <text x="120" y="146" text-anchor="middle" font-size="9.8" fill="{C_MUTED}">S1 Config Sweep</text>

    <path d="M 226 90 L 254 90" stroke="{C_S2}" stroke-width="2.4" marker-end="url(#f1-blue)"/>

    <rect x="260" y="24" width="218" height="132" rx="8" fill="#EFF6FF" stroke="#93C5FD"/>
    <rect x="278" y="42" width="182" height="32" rx="6" fill="#F0FDFA" stroke="{C_S1}" stroke-width="1.4"/>
    <text x="369" y="62" text-anchor="middle" font-size="11" font-weight="700" fill="{C_S1}">S1: Safe Knobs</text>
    <rect x="278" y="84" width="182" height="32" rx="6" fill="#DBEAFE" stroke="{C_S2}" stroke-width="1.4"/>
    <text x="369" y="104" text-anchor="middle" font-size="11" font-weight="700" fill="{C_S2}">S2: # EVOLVE-BLOCK</text>
    <text x="369" y="140" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1E3A8A">KV Hit: 0.7% → 73.2%</text>
  </g>

  <!-- Pair 2: Free-Chat Illegal Action -->
  <g transform="translate(556, 190)">
    <text x="0" y="14" font-size="12" font-weight="700" fill="{C_INK}">2. Chat Hallucination → Typed DSL</text>
    <rect x="0" y="24" width="222" height="132" rx="8" fill="#FEF2F2" stroke="#FCA5A5"/>
    <rect x="16" y="42" width="190" height="28" rx="6" fill="#FFFFFF" stroke="#FCA5A5"/>
    <text x="111" y="60" text-anchor="middle" font-size="10.5" fill="#991B1B" text-decoration="line-through">bad_knob: 99999  ✗</text>
    <rect x="16" y="80" width="190" height="28" rx="6" fill="#FFFFFF" stroke="#FCA5A5"/>
    <text x="111" y="98" text-anchor="middle" font-size="10.5" fill="#991B1B" text-decoration="line-through">seqs = 8 (Regress) ✗</text>
    <text x="111" y="138" text-anchor="middle" font-size="10.2" font-weight="700" fill="{C_ALERT}">Free Chat 4B (+0.013)</text>

    <path d="M 226 90 L 254 90" stroke="{C_SLM}" stroke-width="2.4" marker-end="url(#f1-slm)"/>

    <rect x="260" y="24" width="218" height="132" rx="8" fill="#FAF5FF" stroke="#C4B5FD"/>
    <rect x="276" y="42" width="186" height="32" rx="6" fill="#FFFFFF" stroke="{C_SLM}" stroke-width="1.4"/>
    <text x="369" y="62" text-anchor="middle" font-size="10.8" font-weight="700" fill="{C_SLM}">guided_json Allowlist ✓</text>
    <rect x="276" y="84" width="186" height="32" rx="6" fill="#F0FDFA" stroke="{C_S1}" stroke-width="1.4"/>
    <text x="369" y="104" text-anchor="middle" font-size="10.8" font-weight="700" fill="{C_S1}">Round-0 Roofline Floor ✓</text>
    <text x="369" y="140" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_SLM}">Recovers +0.358</text>
  </g>

  <!-- Pair 3: Restart Waste & Broken Multi-Edit -->
  <g transform="translate(1074, 190)">
    <text x="0" y="14" font-size="12" font-weight="700" fill="{C_INK}">3. Restart Waste → Funnel + HERO</text>
    <rect x="0" y="24" width="222" height="132" rx="8" fill="#FEF2F2" stroke="#FCA5A5"/>
    <!-- Restart loop -->
    <rect x="14" y="40" width="84" height="28" rx="5" fill="#FFFFFF" stroke="#FCA5A5"/>
    <text x="56" y="58" text-anchor="middle" font-size="10" font-weight="700" fill="{C_ALERT}">GPU Reboot</text>
    <path d="M 100 54 L 122 54" stroke="{C_ALERT}" stroke-width="1.8" marker-end="url(#f1-red)"/>
    <rect x="126" y="40" width="82" height="28" rx="5" fill="#FEE2E2" stroke="{C_ALERT}"/>
    <text x="167" y="58" text-anchor="middle" font-size="10" font-weight="700" fill="#991B1B">OOM / Fail</text>
    <!-- Broken multi-edit glyph -->
    <rect x="14" y="82" width="60" height="26" rx="5" fill="#DBEAFE" stroke="{C_S2}"/>
    <text x="44" y="99" text-anchor="middle" font-size="9.5" font-weight="700" fill="{C_S2}">Edit A ✓</text>
    <rect x="78" y="82" width="60" height="26" rx="5" fill="#FEE2E2" stroke="{C_ALERT}"/>
    <text x="108" y="99" text-anchor="middle" font-size="9.5" font-weight="700" fill="{C_ALERT}">Edit B ✗</text>
    <text x="174" y="99" text-anchor="middle" font-size="10" font-weight="700" fill="{C_ALERT}">→ Drop</text>
    <text x="111" y="138" text-anchor="middle" font-size="10.2" font-weight="700" fill="{C_ALERT}">Weakest-Link Collapse</text>

    <path d="M 226 90 L 254 90" stroke="{C_S1}" stroke-width="2.4" marker-end="url(#f1-teal)"/>

    <rect x="260" y="24" width="228" height="132" rx="8" fill="#F0FDFA" stroke="#99F6E4"/>
    <rect x="274" y="40" width="200" height="28" rx="6" fill="#FFFFFF" stroke="{C_S1}" stroke-width="1.4"/>
    <text x="374" y="58" text-anchor="middle" font-size="10.2" font-weight="700" fill="{C_S1}">StaticGate → Critique → Smoke</text>
    <!-- HERO merge -->
    <rect x="274" y="82" width="58" height="26" rx="5" fill="#DBEAFE" stroke="{C_S2}"/>
    <text x="303" y="99" text-anchor="middle" font-size="9.5" font-weight="700" fill="{C_S2}">Edit A ✓</text>
    <text x="341" y="99" text-anchor="middle" font-size="11" font-weight="700" fill="{C_INK}">+</text>
    <rect x="350" y="82" width="58" height="26" rx="5" fill="#CCFBF1" stroke="{C_S1}"/>
    <text x="379" y="99" text-anchor="middle" font-size="9.5" font-weight="700" fill="{C_S1}">Edit C ✓</text>
    <path d="M 410 95 L 424 95" stroke="{C_INK}" stroke-width="1.5" marker-end="url(#f1-ink)"/>
    <rect x="427" y="82" width="47" height="26" rx="5" fill="{C_S2}"/>
    <text x="450" y="99" text-anchor="middle" font-size="9.5" font-weight="700" fill="#FFFFFF">HERO</text>
    <text x="374" y="138" text-anchor="middle" font-size="10.2" font-weight="700" fill="#115E59">Protects Best · Early Prune</text>
  </g>

  <!-- ==================== ROW 3: DOMINANT PAIRED HOLDOUT + COMPACT COVERAGE MATRIX ==================== -->
  <rect x="20" y="382" width="1560" height="342" rx="12" fill="#EFF6FF" stroke="#BFDBFE" stroke-width="1.5"/>
  <text x="38" y="406" font-size="13.5" font-weight="700" fill="#1E3A8A">(c) Matched-Budget Holdout Pareto Frontier &amp; Evaluated Multi-Axis Coverage</text>

  <!-- DOMINANT LEFT PANEL: Paired 3-Seed Holdout with thin pair-link lines & offset median markers -->
  <rect x="38" y="420" width="974" height="288" rx="10" fill="#FFFFFF" stroke="#93C5FD" stroke-width="1.5"/>
  <text x="58" y="446" font-size="13.5" font-weight="700" fill="{C_INK}">Paired 3-Seed Holdout (vLLM 0.30 · Matched Budget Caps)</text>

  <!-- Seed Marker Legend (top-right inside dominant plot) -->
  <g transform="translate(650, 434)">
    <circle cx="0" cy="6" r="5" fill="{C_INK}"/>
    <text x="10" y="10" font-size="10.2" fill="{C_MUTED}">Seed 6026</text>
    <rect x="86" y="1" width="10" height="10" fill="{C_INK}"/>
    <text x="102" y="10" font-size="10.2" fill="{C_MUTED}">Seed 7026</text>
    <polygon points="182,1 188,11 176,11" fill="{C_INK}"/>
    <text x="194" y="10" font-size="10.2" fill="{C_MUTED}">Seed 8026</text>
    <line x1="274" y1="0" x2="274" y2="12" stroke="{C_S2}" stroke-width="3"/>
    <text x="282" y="10" font-size="10.2" font-weight="700" fill="{C_S2}">Median</text>
  </g>

  <g transform="translate(58, 466)">
    <!-- X scale: HV 0.10 (x=230) to 0.28 (x=900) -> 3722.2 px/HV -->
    <!-- Gridlines -->
    <line x1="230" y1="186" x2="900" y2="186" stroke="#64748B" stroke-width="1.4"/>
    <line x1="230" y1="16" x2="230" y2="186" stroke="#E2E8F0" stroke-dasharray="3 3"/>
    <line x1="416" y1="16" x2="416" y2="186" stroke="#E2E8F0" stroke-dasharray="3 3"/>
    <line x1="602" y1="16" x2="602" y2="186" stroke="#E2E8F0" stroke-dasharray="3 3"/>
    <line x1="788" y1="16" x2="788" y2="186" stroke="#E2E8F0" stroke-dasharray="3 3"/>
    <text x="230" y="204" text-anchor="middle" font-size="10.5" fill="{C_MUTED}">0.10</text>
    <text x="416" y="204" text-anchor="middle" font-size="10.5" fill="{C_MUTED}">0.15</text>
    <text x="602" y="204" text-anchor="middle" font-size="10.5" fill="{C_MUTED}">0.20</text>
    <text x="788" y="204" text-anchor="middle" font-size="10.5" fill="{C_MUTED}">0.25</text>
    <text x="900" y="204" text-anchor="middle" font-size="10.5" fill="{C_MUTED}">0.28</text>
    <text x="565" y="224" text-anchor="middle" font-size="11.5" font-weight="700" fill="{C_INK}">Normalized 3D Pareto Hypervolume (Holdout)</text>

    <!-- Exact X coordinates:
      Seed 6026 (●): Hybrid 0.2209 (x=680), Roofline 0.2163 (x=663), OpenEvolve 0.1416 (x=385)
      Seed 7026 (■): Hybrid 0.2001 (x=603), Roofline 0.1999 (x=602), OpenEvolve 0.2700 (x=863)
      Seed 8026 (▲): Hybrid 0.2100 (x=639), Roofline 0.2045 (x=619), OpenEvolve 0.1216 (x=310)
      Row Ys: Hybrid y=44, Roofline y=104, OpenEvolve y=162
    -->

    <!-- Thin Pair-Link Lines connecting matched seeds across the 3 arms -->
    <polyline points="680,44 663,104 385,162" fill="none" stroke="#94A3B8" stroke-width="1.3" stroke-dasharray="4 3"/>
    <polyline points="603,44 602,104 863,162" fill="none" stroke="#94A3B8" stroke-width="1.3" stroke-dasharray="4 3"/>
    <polyline points="639,44 619,104 310,162" fill="none" stroke="#94A3B8" stroke-width="1.3" stroke-dasharray="4 3"/>

    <!-- Row 1: EvoDeploy-Hybrid -->
    <text x="0" y="42" font-size="12.5" font-weight="700" fill="{C_S2}">EvoDeploy-Hybrid (Ours)</text>
    <text x="0" y="58" font-size="10.2" fill="{C_MUTED}">$0.384 med · 3/3 wins vs floor</text>
    <line x1="603" y1="44" x2="680" y2="44" stroke="{C_S2}" stroke-width="6" opacity="0.3"/>
    <!-- Offset median bar above row -->
    <line x1="639" y1="22" x2="639" y2="34" stroke="{C_S2}" stroke-width="3.2"/>
    <text x="639" y="16" text-anchor="middle" font-size="10.8" font-weight="700" fill="{C_S2}">Med 0.210 (+48.3%)</text>
    <circle cx="680" cy="44" r="6.5" fill="{C_S2}" stroke="#FFFFFF" stroke-width="1.4"/>
    <rect x="597" y="38" width="12" height="12" fill="{C_S2}" stroke="#FFFFFF" stroke-width="1.4"/>
    <polygon points="639,37 646,50 632,50" fill="{C_S2}" stroke="#FFFFFF" stroke-width="1.4"/>

    <!-- Row 2: Roofline+UCB1 Baseline -->
    <text x="0" y="102" font-size="12.5" font-weight="700" fill="{C_S1}">Roofline+UCB1 (Baseline)</text>
    <text x="0" y="118" font-size="10.2" fill="{C_MUTED}">$0.314 med · 0 SLM floor</text>
    <line x1="602" y1="104" x2="663" y2="104" stroke="{C_S1}" stroke-width="6" opacity="0.3"/>
    <line x1="619" y1="82" x2="619" y2="94" stroke="{C_S1}" stroke-width="3.2"/>
    <text x="619" y="76" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_S1}">Med 0.205</text>
    <circle cx="663" cy="104" r="6.5" fill="{C_S1}" stroke="#FFFFFF" stroke-width="1.4"/>
    <rect x="596" y="98" width="12" height="12" fill="{C_S1}" stroke="#FFFFFF" stroke-width="1.4"/>
    <polygon points="619,97 626,110 612,110" fill="{C_S1}" stroke="#FFFFFF" stroke-width="1.4"/>

    <!-- Row 3: OpenEvolve-Matched -->
    <text x="0" y="160" font-size="12.5" font-weight="700" fill="{C_OPEN}">OpenEvolve-Matched</text>
    <text x="0" y="176" font-size="10.2" fill="{C_MUTED}">$0.428 med · 2/3 collapse</text>
    <line x1="310" y1="162" x2="863" y2="162" stroke="{C_OPEN}" stroke-width="4" opacity="0.28"/>
    <line x1="385" y1="140" x2="385" y2="152" stroke="{C_ALERT}" stroke-width="3.2"/>
    <text x="385" y="134" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_ALERT}">Med 0.142 (Collapse)</text>
    <circle cx="385" cy="162" r="6.5" fill="{C_ALERT}" stroke="#FFFFFF" stroke-width="1.4"/>
    <rect x="857" y="156" width="12" height="12" fill="{C_OPEN}" stroke="#FFFFFF" stroke-width="1.4"/>
    <polygon points="310,155 317,168 303,168" fill="{C_ALERT}" stroke="#FFFFFF" stroke-width="1.4"/>
    <text x="863" y="148" text-anchor="middle" font-size="10" font-weight="700" fill="{C_OPEN}">0.270</text>
  </g>

  <!-- RIGHT COMPACT PANEL: Evaluated Multi-Axis Coverage Matrix -->
  <rect x="1032" y="420" width="530" height="288" rx="10" fill="#FFFFFF" stroke="#BFDBFE"/>
  <text x="1052" y="446" font-size="13" font-weight="700" fill="{C_INK}">Evaluated Multi-Axis Generalization Matrix</text>
  <text x="1052" y="464" font-size="10.2" fill="{C_MUTED}">Zero-edit transfer (100% audited G_strict=1) · Matched cost</text>

  <!-- Clean Compact Matrix Table -->
  <g transform="translate(1052, 480)">
    <rect x="0" y="0" width="490" height="28" rx="5" fill="#F1F5F9"/>
    <text x="10" y="19" font-size="10.5" font-weight="700" fill="{C_INK}">Axis / Benchmark</text>
    <text x="242" y="19" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_INK}">Stack</text>
    <text x="415" y="19" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_S2}">Verified Outcome</text>

    <!-- Row 1 -->
    <text x="10" y="52" font-size="10.8" font-weight="700" fill="{C_INK}">Cross-Executor</text>
    <text x="242" y="52" text-anchor="middle" font-size="10.2" fill="{C_MUTED}">AGY · vLLM · 8B</text>
    <rect x="342" y="37" width="144" height="22" rx="11" fill="#DBEAFE"/>
    <text x="414" y="52" text-anchor="middle" font-size="10.2" font-weight="700" fill="{C_S2}">HV 0.369 · 24.6× $/$</text>
    <line x1="0" y1="66" x2="490" y2="66" stroke="#E2E8F0"/>

    <!-- Row 2 -->
    <text x="10" y="90" font-size="10.8" font-weight="700" fill="{C_INK}">Cross-Engine</text>
    <text x="242" y="90" text-anchor="middle" font-size="10.2" fill="{C_MUTED}">SGLang 0.5.9 · 8B</text>
    <rect x="342" y="75" width="144" height="22" rx="11" fill="#CCFBF1"/>
    <text x="414" y="90" text-anchor="middle" font-size="10.2" font-weight="700" fill="{C_S1}">C=1.000 · 22.2× $/$</text>
    <line x1="0" y1="104" x2="490" y2="104" stroke="#E2E8F0"/>

    <!-- Row 3 -->
    <text x="10" y="128" font-size="10.8" font-weight="700" fill="{C_INK}">Cross-Family</text>
    <text x="242" y="128" text-anchor="middle" font-size="10.2" fill="{C_MUTED}">Llama-3.1-8B · vLLM</text>
    <rect x="342" y="113" width="144" height="22" rx="11" fill="#EFF6FF"/>
    <text x="414" y="128" text-anchor="middle" font-size="10.2" font-weight="700" fill="{C_S2}">85.4% SLO · 11.1× $/$</text>
    <line x1="0" y1="142" x2="490" y2="142" stroke="#E2E8F0"/>

    <!-- Row 4 -->
    <text x="10" y="166" font-size="10.8" font-weight="700" fill="{C_INK}">Cross-Arch (MoE)</text>
    <text x="242" y="166" text-anchor="middle" font-size="10.2" fill="{C_MUTED}">Qwen3.6-35B-A3B</text>
    <rect x="342" y="151" width="144" height="22" rx="11" fill="#F0FDFA"/>
    <text x="414" y="166" text-anchor="middle" font-size="10.2" font-weight="700" fill="{C_S1}">81.2% SLO · 10.5× $/$</text>
    <line x1="0" y1="180" x2="490" y2="180" stroke="#E2E8F0"/>

    <!-- Row 5 -->
    <text x="10" y="204" font-size="10.8" font-weight="700" fill="{C_INK}">CUDA &amp; S1 Suites</text>
    <text x="242" y="204" text-anchor="middle" font-size="10.2" fill="{C_MUTED}">LMCache · InfBench</text>
    <rect x="342" y="189" width="144" height="22" rx="11" fill="#FAF5FF"/>
    <text x="414" y="204" text-anchor="middle" font-size="10.2" font-weight="700" fill="{C_SLM}">+42.7% · BF16 Wins</text>
  </g>
</svg>
'''


def build_fig2_svg() -> str:
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 800" width="1600" height="800" font-family="DejaVu Sans, Arial, Helvetica, sans-serif">
  <defs>
    <marker id="m3-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C_INK}"/>
    </marker>
    <marker id="m3-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C_S2}"/>
    </marker>
    <marker id="m3-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C_S1}"/>
    </marker>
    <marker id="m3-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C_ALERT}"/>
    </marker>
    <marker id="m3-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C_OPEN}"/>
    </marker>
    <marker id="m3-slm" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C_SLM}"/>
    </marker>
  </defs>

  <rect width="1600" height="800" fill="#FFFFFF"/>

  <!-- ==================== TOP RAIL: ARRIVAL-TO-DRAIN TIMELINE & TWO-GPU PARITY RAIL ==================== -->
  <rect x="20" y="16" width="1560" height="84" rx="12" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5"/>

  <!-- Left: Arrival-to-Drain Timeline -->
  <text x="40" y="37" font-size="11.8" font-weight="700" fill="{C_INK}">Evaluation Timeline (Trace W)</text>
  <line x1="40" y1="64" x2="736" y2="64" stroke="#64748B" stroke-width="2"/>
  <circle cx="40" cy="64" r="4.5" fill="{C_INK}"/>
  <circle cx="736" cy="64" r="4.5" fill="{C_S1}"/>
  <text x="40" y="54" font-size="9.8" font-weight="700" fill="{C_INK}">t_arrive</text>
  <text x="736" y="54" text-anchor="end" font-size="9.8" font-weight="700" fill="{C_S1}">Full Drain</text>
  <rect x="180" y="45" width="330" height="20" fill="{C_S2}" opacity="0.16" stroke="{C_S2}" stroke-dasharray="4 3"/>
  <text x="345" y="59" text-anchor="middle" font-size="10" font-weight="700" fill="{C_S2}">[t_warm, t_arr_end]: Steady-State SLA Goodput</text>
  <line x1="46" y1="84" x2="730" y2="84" stroke="{C_S1}" stroke-width="1.8" marker-end="url(#m3-teal)"/>
  <text x="388" y="94" text-anchor="middle" font-size="9.8" font-weight="700" fill="{C_S1}">Queueing-Inclusive E2E p99 &amp; Strict Replay Envelope E</text>

  <line x1="766" y1="26" x2="766" y2="88" stroke="#CBD5E1" stroke-width="1.2"/>

  <!-- Right: Two-GPU Resource Parity Rail -->
  <text x="790" y="37" font-size="11.8" font-weight="700" fill="{C_INK}">2×A100-80GB Resource Parity Rail</text>
  <rect x="790" y="48" width="234" height="38" rx="7" fill="#FAF5FF" stroke="{C_SLM}" stroke-width="1.4"/>
  <text x="907" y="71" text-anchor="middle" font-size="10.8" font-weight="700" fill="{C_SLM}">GPU0: Billed 4B/9B SLM</text>
  <rect x="1038" y="48" width="242" height="38" rx="7" fill="#F0FDFA" stroke="{C_S1}" stroke-width="1.4"/>
  <text x="1159" y="71" text-anchor="middle" font-size="10.8" font-weight="700" fill="{C_S1}">GPU1: Excl. Verifier (c=1)</text>
  <rect x="1294" y="48" width="268" height="38" rx="7" fill="#EFF6FF" stroke="{C_S2}" stroke-width="1.4"/>
  <text x="1428" y="71" text-anchor="middle" font-size="10.8" font-weight="700" fill="{C_S2}">Shared Caps: T_max · B_max ($)</text>

  <!-- ==================== TOP-LEVEL STAGE BRACKETS (RESOLVING TITLE'S TWO STAGES) ==================== -->
  <!-- Stage I Bracket -->
  <rect x="20" y="114" width="246" height="32" rx="8" fill="{C_S1}"/>
  <text x="143" y="135" text-anchor="middle" font-size="12.5" font-weight="700" fill="#FFFFFF">STAGE I · Round-0 Warm-Start</text>
  <!-- Stage II Bracket -->
  <rect x="282" y="114" width="1298" height="32" rx="8" fill="{C_S2}"/>
  <text x="931" y="135" text-anchor="middle" font-size="12.5" font-weight="700" fill="#FFFFFF">STAGE II · Recurring Joint S1 × S2 Co-Evolution &amp; Staged Lossless Verification (Rounds 1..R)</text>

  <!-- ==================== STAGE I COLUMN (LEFT): ROUND-0 PHYSICAL WARM-START ==================== -->
  <rect x="20" y="156" width="246" height="626" rx="14" fill="#F0FDFA" stroke="#99F6E4" stroke-width="1.6"/>

  <rect x="36" y="176" width="214" height="118" rx="10" fill="#FFFFFF" stroke="{C_S1}" stroke-width="1.6"/>
  <text x="143" y="202" text-anchor="middle" font-size="12.5" font-weight="700" fill="{C_INK}">Frozen Stack &amp; Trace</text>
  <rect x="50" y="216" width="186" height="28" rx="6" fill="#F8FAFC" stroke="#CBD5E1"/>
  <text x="143" y="234" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_MUTED}">Dense 8B / 67GB MoE</text>
  <rect x="50" y="252" width="186" height="28" rx="6" fill="#F0FDFA" stroke="{C_S1}"/>
  <text x="143" y="270" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_S1}">vLLM 0.30 / SGLang 0.5.9</text>

  <path d="M 143 294 L 143 334" stroke="{C_S1}" stroke-width="2.4" marker-end="url(#m3-teal)"/>

  <rect x="36" y="340" width="214" height="176" rx="10" fill="#FFFFFF" stroke="{C_S1}" stroke-width="2"/>
  <rect x="52" y="354" width="182" height="24" rx="12" fill="{C_S1}"/>
  <text x="143" y="370" text-anchor="middle" font-size="10.8" font-weight="700" fill="#FFFFFF">Round 0: Roofline+UCB1</text>
  <text x="143" y="404" text-anchor="middle" font-size="11.5" font-weight="700" fill="{C_INK}">Deterministic Bottleneck</text>
  <text x="143" y="424" text-anchor="middle" font-size="11.5" font-weight="700" fill="{C_INK}">Typed Action Anchor</text>
  <rect x="52" y="442" width="182" height="26" rx="6" fill="#F0FDFA" stroke="#99F6E4"/>
  <text x="143" y="459" text-anchor="middle" font-size="10.2" font-weight="700" fill="{C_S1}">$0 SLM · Safe HV Floor</text>
  <text x="143" y="496" text-anchor="middle" font-size="10.2" fill="{C_MUTED}">Prevents Seed Collapse</text>

  <!-- Arrow from Stage I Round-0 Anchor into Stage II Steering (drawn on top below) -->

  <!-- Unified Space Legend Card at bottom of Stage I -->
  <rect x="36" y="556" width="214" height="206" rx="10" fill="#FFFFFF" stroke="#CBD5E1"/>
  <text x="143" y="582" text-anchor="middle" font-size="12" font-weight="700" fill="{C_INK}">Joint Manifold S1 × S2</text>
  <rect x="50" y="598" width="186" height="44" rx="7" fill="#F0FDFA" stroke="{C_S1}" stroke-width="1.5"/>
  <text x="143" y="618" text-anchor="middle" font-size="11" font-weight="700" fill="{C_S1}">S1 Lane: Engine Knobs</text>
  <text x="143" y="634" text-anchor="middle" font-size="9.5" fill="{C_MUTED}">allowed_knobs</text>
  <rect x="50" y="654" width="186" height="44" rx="7" fill="#EFF6FF" stroke="{C_S2}" stroke-width="1.5"/>
  <text x="143" y="674" text-anchor="middle" font-size="11" font-weight="700" fill="{C_S2}">S2 Lane: Code Blocks</text>
  <text x="143" y="690" text-anchor="middle" font-size="9.5" fill="{C_MUTED}"># EVOLVE-BLOCK</text>
  <text x="143" y="734" text-anchor="middle" font-size="10" font-weight="700" fill="{C_MUTED}">0 Engine Fork · 0 Weights</text>

  <!-- ==================== STAGE II AREA: PROPOSAL + VERIFICATION + OUTPUT ==================== -->
  <rect x="282" y="156" width="1298" height="626" rx="14" fill="#EFF6FF" stroke="#93C5FD" stroke-width="1.6"/>

  <!-- ---------- SUB-COL A: STEERING, EXECUTOR, MEMORY & HERO ---------- -->
  <!-- Typed Steering Box -->
  <rect x="330" y="176" width="386" height="122" rx="10" fill="#FFFFFF" stroke="{C_SLM}" stroke-width="1.8"/>
  <rect x="344" y="188" width="186" height="22" rx="11" fill="{C_SLM}"/>
  <text x="437" y="203" text-anchor="middle" font-size="10.2" font-weight="700" fill="#FFFFFF">TYPED ACTION STEERING</text>
  <text x="614" y="203" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_SLM}">guided_json 4B/9B SLM</text>
  <rect x="344" y="220" width="174" height="62" rx="7" fill="#F0FDFA" stroke="{C_S1}"/>
  <text x="431" y="247" text-anchor="middle" font-size="11" font-weight="700" fill="{C_S1}">S1 Knob Action</text>
  <text x="431" y="267" text-anchor="middle" font-size="9.8" fill="{C_MUTED}">Allowlist-bound</text>
  <rect x="528" y="220" width="174" height="62" rx="7" fill="#EFF6FF" stroke="{C_S2}"/>
  <text x="615" y="247" text-anchor="middle" font-size="11" font-weight="700" fill="{C_S2}">S2 Patch Directive</text>
  <text x="615" y="267" text-anchor="middle" font-size="9.8" fill="{C_MUTED}">Open # EVOLVE-BLOCK</text>

  <!-- Dual arrows Steering -> Executor -->
  <path d="M 431 298 L 431 334" stroke="{C_S1}" stroke-width="2.4" marker-end="url(#m3-teal)"/>
  <path d="M 615 298 L 615 334" stroke="{C_S2}" stroke-width="2.4" marker-end="url(#m3-blue)"/>

  <!-- Coding Executor Box -->
  <rect x="330" y="340" width="386" height="104" rx="10" fill="#FFFFFF" stroke="{C_S2}" stroke-width="1.8"/>
  <rect x="344" y="352" width="186" height="22" rx="11" fill="{C_S2}"/>
  <text x="437" y="367" text-anchor="middle" font-size="10.2" font-weight="700" fill="#FFFFFF">CODING EXECUTOR</text>
  <text x="614" y="367" text-anchor="middle" font-size="10.8" font-weight="700" fill="{C_MUTED}">Codex / AGY / Claude</text>
  <!-- Merged Paired Candidate Glyph -->
  <rect x="394" y="386" width="258" height="44" rx="8" fill="#F8FAFC" stroke="{C_INK}" stroke-width="1.5"/>
  <rect x="404" y="394" width="108" height="28" rx="5" fill="#CCFBF1" stroke="{C_S1}"/>
  <text x="458" y="412" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_S1}">x_S1 Knobs</text>
  <text x="523" y="412" text-anchor="middle" font-size="12" font-weight="700" fill="{C_INK}">+</text>
  <rect x="534" y="394" width="108" height="28" rx="5" fill="#DBEAFE" stroke="{C_S2}"/>
  <text x="588" y="412" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_S2}">x_S2 Patch</text>

  <!-- ONE UNAMBIGUOUS SOLID CANDIDATE PATH directly into StaticGate -->
  <path d="M 716 408 L 758 408 L 758 216 L 784 216" fill="none" stroke="{C_S2}" stroke-width="2.8" marker-end="url(#m3-blue)"/>
  <text x="752" y="316" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_S2}" transform="rotate(-90 752 316)">Candidate (x_S1, x_S2)</text>

  <!-- Memory & HERO Box (Bottom-Left of Stage II) -->
  <rect x="330" y="492" width="386" height="270" rx="10" fill="#FFFFFF" stroke="{C_OPEN}" stroke-width="1.8"/>
  <rect x="344" y="504" width="224" height="24" rx="6" fill="#FEF3C7"/>
  <text x="356" y="520" font-size="11.5" font-weight="700" fill="#92400E">Hardware Memory &amp; HERO</text>
  <rect x="580" y="504" width="122" height="24" rx="12" fill="#1E3A8A"/>
  <text x="641" y="520" text-anchor="middle" font-size="9.8" font-weight="700" fill="#FFFFFF">★ Protected Best</text>

  <!-- Dedicated Input Ports on Right Edge of Memory Box -->
  <rect x="614" y="544" width="90" height="24" rx="5" fill="#FEE2E2" stroke="{C_ALERT}"/>
  <text x="659" y="560" text-anchor="middle" font-size="9.5" font-weight="700" fill="{C_ALERT}">Reject Port</text>
  <rect x="614" y="704" width="90" height="24" rx="5" fill="#FEF3C7" stroke="{C_OPEN}"/>
  <text x="659" y="720" text-anchor="middle" font-size="9.5" font-weight="700" fill="#92400E">Metric Port</text>

  <!-- Contrastive Lessons Pill -->
  <rect x="344" y="542" width="256" height="32" rx="6" fill="#FFFBEB" stroke="#F59E0B"/>
  <text x="472" y="562" text-anchor="middle" font-size="10.5" font-weight="700" fill="#92400E">Contrastive Lessons &amp; Pareto Gaps</text>

  <!-- TRUE SUB-EDIT HERO CROSSOVER GLYPH (Transferring Colored Sub-Edits from 2 Parent Patches) -->
  <rect x="344" y="586" width="256" height="162" rx="8" fill="#F8FAFC" stroke="#93C5FD"/>
  <text x="472" y="604" text-anchor="middle" font-size="10.8" font-weight="700" fill="#1E3A8A">HERO Sub-Edit Recombination</text>
  <!-- Parent Patch A (Island 1) -->
  <rect x="356" y="614" width="108" height="44" rx="6" fill="#FFFFFF" stroke="#CBD5E1"/>
  <text x="410" y="627" text-anchor="middle" font-size="9" font-weight="700" fill="{C_MUTED}">Island 1 Patch</text>
  <rect x="362" y="632" width="44" height="20" rx="3" fill="{C_S1}"/>
  <text x="384" y="646" text-anchor="middle" font-size="8.8" font-weight="700" fill="#FFFFFF">admit✓</text>
  <rect x="412" y="632" width="44" height="20" rx="3" fill="#FCA5A5"/>
  <text x="434" y="646" text-anchor="middle" font-size="8.8" font-weight="700" fill="#991B1B">rank✗</text>
  <!-- Parent Patch B (Island 2) -->
  <rect x="480" y="614" width="108" height="44" rx="6" fill="#FFFFFF" stroke="#CBD5E1"/>
  <text x="534" y="627" text-anchor="middle" font-size="9" font-weight="700" fill="{C_MUTED}">Island 2 Patch</text>
  <rect x="486" y="632" width="44" height="20" rx="3" fill="#FCA5A5"/>
  <text x="508" y="646" text-anchor="middle" font-size="8.8" font-weight="700" fill="#991B1B">admit✗</text>
  <rect x="536" y="632" width="44" height="20" rx="3" fill="{C_S2}"/>
  <text x="558" y="646" text-anchor="middle" font-size="8.8" font-weight="700" fill="#FFFFFF">rank✓</text>
  <!-- Colored Transfer Arrows carrying sub-edit colors into offspring -->
  <path d="M 384 654 L 444 692" stroke="{C_S1}" stroke-width="2.2" marker-end="url(#m3-teal)"/>
  <path d="M 558 654 L 500 692" stroke="{C_S2}" stroke-width="2.2" marker-end="url(#m3-blue)"/>
  <!-- Recombined Offspring Patch -->
  <rect x="406" y="698" width="132" height="38" rx="6" fill="#FFFFFF" stroke="{C_INK}" stroke-width="1.4"/>
  <rect x="414" y="706" width="54" height="22" rx="4" fill="{C_S1}"/>
  <text x="441" y="721" text-anchor="middle" font-size="9" font-weight="700" fill="#FFFFFF">admit✓</text>
  <rect x="476" y="706" width="54" height="22" rx="4" fill="{C_S2}"/>
  <text x="503" y="721" text-anchor="middle" font-size="9" font-weight="700" fill="#FFFFFF">rank✓</text>

  <!-- ONE SHORT CLEAN MEMORY-TO-STEERING RETURN ARROW (left edge of Stage II, zero crossings!) -->
  <path d="M 330 620 L 298 620 L 298 220 L 324 220" fill="none" stroke="{C_OPEN}" stroke-width="2.4" stroke-dasharray="6 3" marker-end="url(#m3-amber)"/>
  <text x="292" y="420" text-anchor="middle" font-size="10" font-weight="700" fill="#B45309" transform="rotate(-90 292 420)">Memory &amp; HERO Seed</text>

  <!-- ---------- SUB-COL B: PREFLIGHT STATICGATE + 3-STAGE FUNNEL ---------- -->
  <rect x="788" y="176" width="446" height="586" rx="12" fill="#FFFFFF" stroke="#99F6E4" stroke-width="1.6"/>
  <text x="1011" y="200" text-anchor="middle" font-size="13" font-weight="700" fill="#115E59">Preflight &amp; 3-Stage Lossless Funnel</text>

  <!-- Preflight: StaticGate -->
  <rect x="808" y="214" width="372" height="66" rx="8" fill="#F8FAFC" stroke="{C_S1}" stroke-width="1.7"/>
  <rect x="820" y="224" width="96" height="20" rx="10" fill="{C_S1}"/>
  <text x="868" y="238" text-anchor="middle" font-size="9.5" font-weight="700" fill="#FFFFFF">PREFLIGHT</text>
  <text x="928" y="239" font-size="12" font-weight="700" fill="{C_INK}">StaticGate (0 GPU)</text>
  <text x="994" y="266" text-anchor="middle" font-size="10.2" fill="{C_MUTED}">AST · # EVOLVE-BLOCK · Roofline VRAM</text>

  <path d="M 994 280 L 994 308" stroke="{C_S2}" stroke-width="2.4" marker-end="url(#m3-blue)"/>

  <!-- Stage 1: Critique -->
  <rect x="822" y="314" width="344" height="66" rx="8" fill="#FAF5FF" stroke="{C_SLM}" stroke-width="1.6"/>
  <rect x="834" y="324" width="84" height="20" rx="10" fill="{C_SLM}"/>
  <text x="876" y="338" text-anchor="middle" font-size="9.5" font-weight="700" fill="#FFFFFF">STAGE 1</text>
  <text x="930" y="339" font-size="12" font-weight="700" fill="{C_INK}">Memory-Grounded Critique</text>
  <text x="994" y="366" text-anchor="middle" font-size="10.2" fill="{C_MUTED}">0-GPU pre-screen · Shadow-audited</text>

  <path d="M 994 380 L 994 408" stroke="{C_S2}" stroke-width="2.4" marker-end="url(#m3-blue)"/>

  <!-- Stage 2: 25s Smoke -->
  <rect x="836" y="414" width="316" height="66" rx="8" fill="#F0FDFA" stroke="{C_S1}" stroke-width="1.6"/>
  <rect x="848" y="424" width="84" height="20" rx="10" fill="{C_S1}"/>
  <text x="890" y="438" text-anchor="middle" font-size="9.5" font-weight="700" fill="#FFFFFF">STAGE 2</text>
  <text x="944" y="439" font-size="12" font-weight="700" fill="{C_INK}">25s Worktree Smoke</text>
  <text x="994" y="466" text-anchor="middle" font-size="10.2" fill="{C_MUTED}">Isolated liveness · 0 GPU launch</text>

  <!-- Clean Non-Crossing Early-Rejection Bus on right edge -> down to y=556 -> left to Reject Port -->
  <path d="M 1180 247 L 1216 247 L 1216 516 L 742 516 L 742 556 L 710 556" fill="none" stroke="{C_ALERT}" stroke-width="1.8" stroke-dasharray="5 3" marker-end="url(#m3-red)"/>
  <path d="M 1166 347 L 1216 347" stroke="{C_ALERT}" stroke-width="1.8" stroke-dasharray="5 3"/>
  <path d="M 1152 447 L 1216 447" stroke="{C_ALERT}" stroke-width="1.8" stroke-dasharray="5 3"/>
  <text x="1198" y="240" text-anchor="middle" font-size="9" font-weight="700" fill="{C_ALERT}">✗</text>
  <text x="1192" y="340" text-anchor="middle" font-size="9" font-weight="700" fill="{C_ALERT}">✗</text>
  <text x="1186" y="440" text-anchor="middle" font-size="9" font-weight="700" fill="{C_ALERT}">✗</text>
  <text x="1104" y="510" text-anchor="middle" font-size="9.5" font-weight="700" fill="{C_ALERT}">Early Reject Log</text>

  <path d="M 994 480 L 994 536" stroke="{C_S2}" stroke-width="2.6" marker-end="url(#m3-blue)"/>

  <!-- Stage 3: Exclusive GPU1 Full-Drain Replay -->
  <rect x="808" y="542" width="406" height="92" rx="9" fill="#EFF6FF" stroke="{C_S2}" stroke-width="1.8"/>
  <rect x="822" y="554" width="84" height="20" rx="10" fill="{C_S2}"/>
  <text x="864" y="568" text-anchor="middle" font-size="9.5" font-weight="700" fill="#FFFFFF">STAGE 3</text>
  <text x="918" y="569" font-size="12.2" font-weight="700" fill="#1E3A8A">Isolated GPU1 Full-Drain Replay</text>
  <text x="1011" y="596" text-anchor="middle" font-size="10.4" fill="{C_INK}">Disjoint Seeds · Steady-State Scoring + Full Drain</text>
  <text x="1011" y="618" text-anchor="middle" font-size="10.2" font-weight="700" fill="{C_S2}">Billed GPU0 + GPU1 + API $ Ledger</text>

  <path d="M 1011 634 L 1011 660" stroke="{C_S2}" stroke-width="2.4" marker-end="url(#m3-blue)"/>

  <!-- STRICT ADMISSION GATE SYMBOL (Token Match · KV Checksum · 0% Drop) -->
  <rect x="808" y="666" width="406" height="82" rx="9" fill="#FFFFFF" stroke="{C_INK}" stroke-width="1.8"/>
  <text x="1011" y="688" text-anchor="middle" font-size="11.5" font-weight="700" fill="{C_INK}">Strict Archive Gate: G_strict(x; W, E) = 1</text>
  <rect x="820" y="698" width="120" height="36" rx="6" fill="#EFF6FF" stroke="{C_S2}"/>
  <text x="880" y="720" text-anchor="middle" font-size="10" font-weight="700" fill="{C_S2}">✓ Token Parity</text>
  <rect x="950" y="698" width="122" height="36" rx="6" fill="#F0FDFA" stroke="{C_S1}"/>
  <text x="1011" y="720" text-anchor="middle" font-size="10" font-weight="700" fill="{C_S1}">✓ KV Checksum</text>
  <rect x="1082" y="698" width="120" height="36" rx="6" fill="#FAF5FF" stroke="{C_SLM}"/>
  <text x="1142" y="720" text-anchor="middle" font-size="10" font-weight="700" fill="{C_SLM}">✓ Full Drain</text>

  <!-- Verified Telemetry Return directly to Metric Port (y=716, zero crossings!) -->
  <path d="M 808 716 L 710 716" stroke="{C_OPEN}" stroke-width="2.4" stroke-dasharray="6 3" marker-end="url(#m3-amber)"/>
  <text x="759" y="706" text-anchor="middle" font-size="9.5" font-weight="700" fill="#B45309">Telemetry</text>

  <!-- Gate Admission Arrow -> Right Output Frontier -->
  <path d="M 1214 708 L 1264 708" stroke="{C_S2}" stroke-width="2.8" marker-end="url(#m3-blue)"/>

  <!-- ---------- SUB-COL C: VERIFIED 3D PARETO ARCHIVE & OUTPUT ---------- -->
  <rect x="1270" y="176" width="292" height="586" rx="12" fill="#FFFFFF" stroke="{C_S2}" stroke-width="1.8"/>
  <rect x="1286" y="192" width="260" height="28" rx="6" fill="#DBEAFE"/>
  <text x="1416" y="211" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1E3A8A">Verified 3D Pareto Archive</text>

  <!-- 3 Explicit Target Objectives -->
  <rect x="1288" y="236" width="256" height="58" rx="8" fill="#EFF6FF" stroke="{C_S2}"/>
  <text x="1416" y="260" text-anchor="middle" font-size="12" font-weight="700" fill="{C_S2}">↑ SLA Goodput (tok/s)</text>
  <text x="1416" y="280" text-anchor="middle" font-size="9.8" fill="{C_MUTED}">Steady-state [t_warm, t_arr_end]</text>

  <rect x="1288" y="308" width="256" height="58" rx="8" fill="#F0FDFA" stroke="{C_S1}"/>
  <text x="1416" y="332" text-anchor="middle" font-size="12" font-weight="700" fill="{C_S1}">↓ E2E p99 (ms)</text>
  <text x="1416" y="352" text-anchor="middle" font-size="9.8" fill="{C_MUTED}">Queueing-inclusive from t_arrive</text>

  <rect x="1288" y="380" width="256" height="58" rx="8" fill="#FAF5FF" stroke="{C_SLM}"/>
  <text x="1416" y="404" text-anchor="middle" font-size="12" font-weight="700" fill="{C_SLM}">↓ Peak VRAM (GiB)</text>
  <text x="1416" y="424" text-anchor="middle" font-size="9.8" fill="{C_MUTED}">Synchronized NVML peak</text>

  <!-- Protected Best Entry -->
  <rect x="1288" y="460" width="256" height="72" rx="9" fill="#FEF3C7" stroke="#F59E0B" stroke-width="1.6"/>
  <text x="1416" y="488" text-anchor="middle" font-size="12" font-weight="700" fill="#92400E">★ Protected Best Entry</text>
  <text x="1416" y="512" text-anchor="middle" font-size="10" fill="#B45309">Only Stage-3 G_strict=1 Admitted</text>

  <!-- Zero-Invasion Drop-in Output -->
  <rect x="1288" y="556" width="256" height="186" rx="10" fill="#1E3A8A"/>
  <text x="1416" y="588" text-anchor="middle" font-size="13" font-weight="700" fill="#FFFFFF">Drop-In Deployment</text>
  <rect x="1306" y="606" width="220" height="32" rx="6" fill="#FFFFFF" opacity="0.16"/>
  <text x="1416" y="626" text-anchor="middle" font-size="10.8" font-weight="700" fill="#FFFFFF">vLLM 0.30 · SGLang 0.5.9</text>
  <rect x="1306" y="648" width="220" height="32" rx="6" fill="#FFFFFF" opacity="0.16"/>
  <text x="1416" y="668" text-anchor="middle" font-size="10.8" font-weight="700" fill="#FFFFFF">Dense 8B · 67GB Sparse MoE</text>
  <rect x="1306" y="690" width="220" height="32" rx="6" fill="#FFFFFF" opacity="0.16"/>
  <text x="1416" y="710" text-anchor="middle" font-size="10.8" font-weight="700" fill="#FFFFFF">Codex · AGY · Zero Retrain</text>

  <!-- Stage I -> Stage II Anchor Connector (top z-order so never clipped) -->
  <path d="M 250 428 L 274 428 L 274 254 L 324 254" fill="none" stroke="{C_S1}" stroke-width="2.6" marker-end="url(#m3-teal)"/>
  <rect x="247" y="328" width="54" height="19" rx="4" fill="#FFFFFF" stroke="{C_S1}" stroke-width="1.2"/>
  <text x="274" y="341" text-anchor="middle" font-size="9.5" font-weight="700" fill="{C_S1}">Anchor</text>
</svg>
'''


def render_svg_to_png_and_pdf(svg_path: Path, png_path: Path, pdf_path: Path, width: int, height: int) -> None:
    svg_text = svg_path.read_text(encoding="utf-8")
    html = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<style>html,body{margin:0;padding:0;background:#fff;overflow:hidden;}"
        "svg{display:block;width:100vw;height:100vh;}</style></head>"
        f"<body>{svg_text}</body></html>"
    )
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
        page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=2)
        page.set_content(html, wait_until="load")
        page.screenshot(path=str(png_path), full_page=False)
        page.pdf(
            path=str(pdf_path),
            width=f"{width}px",
            height=f"{height}px",
            print_background=True,
            margin={"top": "0px", "right": "0px", "bottom": "0px", "left": "0px"},
        )
        browser.close()


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig1_svg = OUT_DIR / "fig1_teaser.svg"
    fig1_svg.write_text(build_fig1_svg(), encoding="utf-8")
    render_svg_to_png_and_pdf(fig1_svg, OUT_DIR / "fig1_teaser.png", OUT_DIR / "fig1_teaser.pdf", 1600, 740)

    fig2_svg = OUT_DIR / "fig2_overview.svg"
    fig2_svg.write_text(build_fig2_svg(), encoding="utf-8")
    render_svg_to_png_and_pdf(fig2_svg, OUT_DIR / "fig2_overview.png", OUT_DIR / "fig2_overview.pdf", 1600, 800)
    print("Rendered Round-3 fig1_teaser.{svg,png,pdf} and fig2_overview.{svg,png,pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
