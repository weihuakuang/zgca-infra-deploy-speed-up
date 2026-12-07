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
