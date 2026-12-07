# paper3_infrawm — Consistency & Pivot Audit Log

> 每次运行 `rh report --predictions harness.json` 后在此追加一笔人工研判结论。

| 日期 / Arm | `PRED_ID` | 系统判定 (`verdict`) | 实测 vs 预期摘要 | 偏差诊断与下一步动作 |
| :--- | :--- | :--- | :--- | :--- |
| `<date> / <arm>` | `PRED-M1` | `CONSISTENT / PARTIAL / FALSIFIED` | `bad_delta=..., canary=...` | `<记录归因或 Pivot 决策>` |

## 2026-12-07 — Stage 0 Blind-Reviewer Debate (`rh debate`) & Positioning Convergence
- **Panel**: 3 independent zero-context `codex` blind reviewers (`R1 normal`, `R2 normal`, `R3 mean`) × 2 rounds + `agy` Author Round 1 defense (`paper3_infrawm/debate/rounds/`). Note: Author Round 2 timed out at 300s after all 6 blind reviews completed cleanly.
- **Scores**: Round 1 (`4, 4, 3`) → Round 2 (`5 [Borderline], 4, 3`), with all 3 reviewers confirming the experimental question, full-stack parity contract, and four-way OOD transfer scope are testable and well-motivated, while surfacing **6 concrete Stage-0 methodological upgrades** before spending GPU hours:
  1. Add **Platt/temperature-scaled zero-shot 4B Critic** (`zeroshot-4b-platt-calibrated`) and **single-component end-to-end critic swap** (`D1`).
  2. Evaluate ALL critics on **fully verified candidate pools** ($K=8\text{--}16$) using **`Top-k` Best-Patch Recall + `Top-k` HV Regret + Spearman $\rho$ + AUROC + Brier + ECE** (not false-reject rate alone) (`D5`).
  3. Measure repeat-run hardware jitter $\sigma_{\mathrm{hw}}$ on `54153` first and enforce a **`2\sigma_{\mathrm{hw}}` noise-margin deadzone** on counterfactual ranking/binary labels (`D3`).
  4. Formally lock **PT-OPD** conditioning boundaries (student sees only pre-execution $s_t$; teacher sees $s_t + \tau_{\mathrm{post}}$ and supervises Action-DSL tokens only) and add matched-compute **`Best-of-N Outcome-Filtered SFT`** + **`Unprivileged OPD`** controls (`D4`).
  5. Add **`Rule-Based Threshold Router + InfraWM-Critic`** ablation arm (`D6`) — if a 2-line heuristic router ties the learned RL router, prune the learned router claim cleanly.
  6. Report online cost under **both** dedicated full-wallclock GPU0 (`$1.64/hr`, Paper 1 exact parity) and active-duty GPU0 billing, plus p50/p99 pre-screen latency and offline training break-even deployments (`D2`).
- **Status**: Unlocked pending researcher confirmation before `rh lock --project-dir paper3_infrawm` and Phase 1 execution.

## 2026-12-07 — Phase 1A Execution Complete (`EXP-P3-HARVEST-01`, `EXP-P3-CRITIC-SEED-01`, `EXP-P3-NOISE-LORA-01`)
- **Story Lock**: Locked `paper3_infrawm/harness.story.lock.json` (`digest: 67b383107814...`), completely isolated from Paper 1 root lock (`already_locked`).
- **Trajectory Harvest (`EXP-P3-HARVEST-01`)**: Extracted `150` verified non-mock real-hardware trajectories (`85` `agent_gateway` S2 Python patches, `51` unique code hashes, `49` positive vs `36` non-positive `delta_hv3`, `85/85` with `critique_win_prob`, cleanly split across 6 ID/OOD stacks).
- **Stage-0 Critic Baseline Anchors (`EXP-P3-CRITIC-SEED-01`)**:
  - `zeroshot-4b-raw` ranks near-randomly (`Spearman rho = +0.071` on 3-seed holdout, `0.000` on SGLang, `0.0%` Top-1 Best-Patch Recall); Platt scaling (`zeroshot-4b-platt`) cannot rescue random ranking (`AUROC = 0.4167`, `FalseRej = 100%`), empirically refuting Blind Reviewer `R3-ATK-2` on real data.
  - `gbt-telemetry-ast` achieves apparent global `rho = +0.739` purely via the Round-0 anchor jump, yet collapses to **`0.0%` Top-1 Best-Patch Recall** inside runs (`holdout_3seed` & `SGLang`, OOD `ECE = 0.347–0.696`).
  - `code-tfidf-ridge` improves OOD regret by 41% over pure tabular GBT, yet still gets only `11.1%` Top-1 Recall on `holdout_3seed` and `0.0%` on `SGLang` (`ECE = 0.497`).
  - **Direct Design Takeaway**: Phase 1B data factory MUST collect **Same-Anchor $K=8$ Multi-Candidate Pools** where `anchor_metrics` is constant within each pool, forcing every Critic to reason about S2 code diffs rather than exploiting Round-0 anchor jumps.
- **Hardware Noise Calibration & GPU0 LoRA Smoke (`EXP-P3-NOISE-LORA-01`)**:
  - Pooled repeat-run hardware noise across 6 identical-code-hash groups (`df = 22`): `sigma_hw = 0.00822`, locking `2*sigma_hw = 0.01645` noise-margin deadzone (`noise_calibration.json`).
  - `Qwen3.5-4B` LoRA (`r=16`, `27.9M` trainable params = `0.66%`) + float32 Dual-Head Critic passed GPU0 smoke test (`load=5.49s`, `peak_vram=11.93 GiB`, 3-step loss `3.0366 -> 1.5638 -> 1.3739`, `K=16` batch pre-screen `p50=1064.0 ms`, `p99=1065.2 ms`, `66.5 ms/cand`). Both GPU keepalives restored.

## 2026-12-07 — Phase 1B Execution & Honest KC-P3-1 Verdict (`EXP-P3-POOL-FACTORY-01`, `EXP-P3-CRITIC-V1-01`)
- **Real-Hardware Same-Anchor $K=8$ Pool Harvest (`EXP-P3-POOL-FACTORY-01`)**:
  - Collected **272 verified real-A100 trajectories across 34 complete Same-Anchor $K=8$ pools** (`160` `vllm_train` across 8 families, `32` `vllm_val_id`, `32` `vllm_val_unseen` across 4 strictly held-out families, and `48` zero-shot `sglang_ood_unseen` on `SGLang 0.5.9` + 4 unseen families; `100%` strict pass on all 112 val/OOD records; `1h19m` dual-A100 wall-clock).
- **Finding 1 — Static Code-Only Critics Universally Collapse OOD (Spurious `diff_len` Shortcut)**:
  - Without behavioral execution traces, ALL static critics collapsed to negative correlation on `val_unseen` (`GBT -0.287`, `TF-IDF -0.063`, `InfraWM-4B-Critic v1 -0.131`) and `ood_sglang` (`GBT -0.313`, `TF-IDF -0.225`, `InfraWM-4B-Critic v1 -0.425`). Root cause: short `diff_len` correlated with synthetic failure patches in train, causing all models to invert concise high-performing unseen algorithms (`deficit_round_robin`, `hv3=0.265`) vs verbose starved algorithms (`ewma_pressure_gate`, `hv3=0.014`).
- **Finding 2 — 15ms 0-GPU Behavioral Execution-Trace Probe (`ExecTrace`) Unlocks `+1.10` OOD Jump & `0.0000` Top-2 Regret**:
  - Extracting a `15.3 ms/candidate` pure-Python 0-GPU dry-run behavioral trace (`add_behavioral_probe.py`) flipped OOD correlation from `-0.31` to **`+0.821`** (`val_unseen`) and **`+0.706`** (`ood_sglang`):
    - `gbt + ExecTrace` (`15ms CPU`, `$0.00 GPU0`): `val_id` `Pool rho=+0.847, AUROC=1.000, ECE=0.031, Top-2 Rec=1.00`; `val_unseen` **`Pool rho=+0.821, Top-1 Rec=1.00, Top-2 Regret=0.0000`**; `ood_sglang` **`Pool rho=+0.626, Top-1 Rec=0.83, Top-2 Rec=1.00 (6/6), Top-2 Regret=0.0000, FalseRej=0.0%`**.
    - `code-tfidf + ExecTrace`: `ood_sglang` **`Pool rho=+0.706, AUROC=0.924, ECE=0.059, FalseRej=0.0%`**.
- **Finding 3 — Pre-Registered `KC-P3-1` TRIGGERED (`InfraWM-4B-Critic` trails `GBT/TF-IDF + ExecTrace`)**:
  - Given the exact same `ExecTrace + S2 code diff`, `InfraWM-4B-Critic v2` (LoRA `r=16`, 8 epochs, `12.49 GiB`, `16 min`) scored `val_id Pool rho=+0.627 (AUROC=0.942)`, `val_unseen Pool rho=-0.083 (Top-1 Rec=0.00)`, `ood_sglang Pool rho=-0.194 (Top-2 Rec=0.17)` — decisively losing to `GBT/TF-IDF + ExecTrace` while costing GPU0 rent (`$1.64/hr`) and `1064ms` latency.
  - **Honest Scientific Verdict (`KC-P3-1` Kill / Pivot)**: On structured S2 risk/value screening, a **4B text LLM Critic is strictly dominated by a 15ms 0-GPU `ExecTrace` Calibrated Surrogate** (numeric tokenization + surface-token overfitting on 160 pools).
  - **High-Leverage Pivot Proposed to Researcher**:
    1. Keep the genuine breakthrough (**15ms 0-GPU `ExecTrace` Calibrated Critic**: `0.0000` Top-2 Regret on zero-shot `SGLang 0.5.9`, `$0.00` GPU0 rent) as BOTH our **online batch pre-screener** AND our **dense 0-GPU Reward Model**;
    2. Focus **`Qwen3.5-4B` Post-Training (`SFT → PT-OPD → ExecTrace-Shaped GRPO`)** strictly on **Generative S2 Middleware Code & Action-DSL Synthesis** (something tabular `GBT` CANNOT do!), aiming to **replace frontier Codex/AGY API (`$0.00` API!)** and beat Paper 1's `EvoDeploy-Hybrid` end-to-end on real A100 GPUs!
