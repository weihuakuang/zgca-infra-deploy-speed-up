# EvoDeploy Paper 1 — Visual Design System & Terminology Dictionary

## 1. Typography & Print Specification
- **Target Width**: Two-column MLSys / OSDI / NeurIPS full-width (`6.75 in`, `171.4 mm`) or single-column (`3.25 in`).
- **Font Family**: Clean sans-serif (`Helvetica` / `Arial` / `DejaVu Sans`), embedded as TrueType (`pdf.fonttype = 42`, `svg.fonttype = 'none'`).
- **Font Sizes at Print Width**:
  - Panel titles / section headers: `9.5 pt` Bold (`#0F172A`)
  - Axis labels & module headings: `8.5 pt` Medium/SemiBold (`#1E293B`)
  - Tick labels, annotations, legends: `7.5–8.0 pt` Regular (`#334155`)
  - Never below `7.0 pt` at final print size.
- **Line & Stroke Weights**:
  - Primary data lines / arrows: `1.6–2.0 pt`
  - Secondary / reference lines: `1.0–1.2 pt` dashed
  - Card borders: `1.0 pt` solid (dashed reserved strictly for semantic boundaries: loop feedback, external engine boundary, or static-gate rejection path).

## 2. Locked Semantic Color Palette (Consistent Across All Figures)
| Semantic Role | Hex | Usage |
|---|---|---|
| **EvoDeploy-Hybrid (Ours, Flagship)** | `#1D4ED8` | Primary winner bars, Pareto frontier, hybrid warm-start-to-open path |
| **Roofline+UCB1 (Deterministic Floor)** | `#0F766E` | Stage-0 warm-start controller, heuristic-only control arm |
| **OpenEvolve-Matched (Parity Baseline)** | `#D97706` | Unsteered evolutionary baseline, open-evolution variance band |
| **Direct Engine Baseline** | `#64748B` | Unmodified vLLM / SGLang direct passthrough |
| **Alert / Failure Regime (Zero-Shot Critique / Trap)** | `#DC2626` | KV thrashing failure, uncalibrated 4B Critique over-revision, seed collapse |
| **Zero-Shot 4B Steer (No Critique)** | `#7C3AED` | Ablation arm isolating zero-shot SLM steering without hard critique |
| **Neutral Ink / Grid** | `#0F172A` / `#E2E8F0` | Primary text, light horizontal gridlines |

## 3. Clean Academic Terminology Dictionary (Zero Internal Jargon)
| Internal Dev / Arm ID | Clean Paper Label |
|---|---|
| `evodeploy-hybrid` | **EvoDeploy-Hybrid** |
| `evodeploy-heuristic-only` | **Roofline+UCB1** |
| `evodeploy-heuristic-uniform` | **Roofline+UCB1 (Uniform)** |
| `openevolve-deploy-matched` | **OpenEvolve-Matched** |
| `evodeploy-no-critique` | **Zero-Shot 4B (No Critique)** |
| `evodeploy-full` | **Zero-Shot 4B (+Critique)** |
| `54153` | **2×A100-80GB Testbed** |
| `M1 / M2 / M3 / M4` | **S1×S2 StaticGate / Two-Stage Steering / Hardware Memory / Lossless Funnel** |
| `KC1 / KC2` | **Pre-Registered Kill Criteria (Steering / Critique)** |
| `dollars_per_dollar` | **Economic Goodput (`$/$`)** |
| `valid_steps_per_min` | **Valid Steps / min** |
