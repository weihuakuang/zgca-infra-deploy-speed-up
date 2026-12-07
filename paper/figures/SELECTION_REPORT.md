# EvoDeploy Paper 1 — Figure Selection & Blind-Reader Audit Report

## 1. Visual Design Contract
- **Design System**: [DESIGN_SYSTEM.md](DESIGN_SYSTEM.md) & [palette.py](palette.py)
- **Typography**: `DejaVu Sans` / TrueType Type-42 (`pdf.fonttype=42`, `svg.fonttype='none'`), locked semantic palette across all four figures (`EvoDeploy-Hybrid`: `#1D4ED8`, `Roofline+UCB1`: `#0F766E`, `OpenEvolve-Matched`: `#D97706`, `Direct Baseline`: `#64748B`, `Alert/Critique Failure`: `#DC2626`, `Zero-Shot 4B Steer`: `#7C3AED`).
- **Terminology Discipline**: Zero internal dev IDs (`54153`, `KC1`, `M2-A`, `v12`) in visible artwork.

## 2. Deliverable Inventory & Provenance
| Figure | Role | Source Generator | Editable Formats | Grounded Data Source |
|---|---|---|---|---|
| **Fig. 1 (Teaser)** | Problem Formulation, 3 Diagnosed Failures → Remedies, Reconciled Paired 3-Seed Holdout & Coverage Matrix | [build_fig1_fig2_svg.py](build_fig1_fig2_svg.py) | `fig1_teaser.{svg,pdf,png}` | [story_only_contract.json](audit/story_only_contract.json) + [VERIFIED_NUMBERS.json](../VERIFIED_NUMBERS.json) |
| **Fig. 2 (Overview)** | Two-Stage Co-Evolution Architecture (Stage I Round-0 Warm-Start → Stage II Recurring S1×S2 Loop, StaticGate + 3-Stage Funnel, Memory/HERO, 3D Pareto Output) | [build_fig1_fig2_svg.py](build_fig1_fig2_svg.py) | `fig2_overview.{svg,pdf,png}` | [story_only_contract.json](audit/story_only_contract.json) |
| **Fig. 3 (Main Results)** | 3-Seed Paired Holdout, Full-Stack Cost–HV Frontier & Critique Blowup, Cross-Axis Zero-Edit Transfer | [plot_fig3_main_results.py](plot_fig3_main_results.py) | `fig3_main_results.{pdf,svg,png}` | [VERIFIED_NUMBERS.json](../VERIFIED_NUMBERS.json) |
| **Fig. 4 (External & Mechanism)** | LMCache 155-Case CUDA Speedup, InferenceBench C & D Lossless BF16, KV Prefix & SLO Recovery | [plot_fig4_external_mech.py](plot_fig4_external_mech.py) | `fig4_external_mech.{pdf,svg,png}` | [VERIFIED_NUMBERS.json](../VERIFIED_NUMBERS.json) |

## 3. Zero-Context Codex Blind-Reader Polish Loop (`rh figure-audit`)
Executed 3 isolated rounds (`--reader codex --judge codex`) in ephemeral empty workspaces seeing ONLY Title + `fig1.png` + `fig2.png`:
- **Round 1** ([judge_r1.json](audit/judge_r1.json)): Caught conflicting Roofline cost/HV badges (4-round vs. 3-seed), Goodput/E2E axis mismatch in the S1 plateau sketch, and missing steady-state vs. full-drain ruler. Upgraded `problem_formulation` and `method_overview` from `MISREAD`.
- **Round 2** ([judge_r2.json](audit/judge_r2.json)): `motivation` reached **`PASS`**; remaining gaps narrowed to linking paired seeds across arms, bracketing the title's two stages, and separating memory reject vs. telemetry ports.
- **Round 3** ([judge_r3.json](audit/judge_r3.json)): `motivation` retained **`PASS`**; reader accurately reconstructed the frozen model, joint S1+S2 search, dual caps, single-slot GPU1, Stage I warm-start, Stage II typed proposals + executor + StaticGate + Critique + 25s smoke + full replay + HERO sub-edit recombination, and 3-seed holdout gains. Remaining residual notes (full per-request reference rail and invariant-envelope text) are intentionally placed in captions and Section 2/4 prose to keep artwork readable at print width.
