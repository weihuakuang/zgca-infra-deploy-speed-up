# AI for AI Infra Harness v0.5 —— strict 无损诊断 + strict-safe 性能批次

> 日期：2026-11-14（诊断批次）  
> 机器：54153 · A100-SXM4-80GB ×2（只用 GPU1）· Qwen3-8B · vLLM 0.30.0+cu129  
> 负载：`short_chat` 前 120 条 · greedy / `enable_thinking=false` · `max_tokens=8`  
> 无损口径：`VLLM_BATCH_INVARIANT=1`，单请求顺序采集，token id 精确比对 + text 完全一致  
> 本文只做汇总与推断，不引入新测量；所有数字均来自下列报告文件

证据：

```text
reports/ai4ai_harness_v0.5_strict_lossless_120c_20261114.json        # c004 (block64) 全量 120
reports/ai4ai_harness_v0.5_strict_lossless_120_b16_20261114.json     # c004 (block16) 全量 120
reports/ai4ai_harness_v0.5_strict_diag_control_20261114.json         # baseline vs baseline
reports/ai4ai_harness_v0.5_strict_diag_c004b16_20261114.json         # 5 行回归集，block16
reports/ai4ai_harness_v0.5_strict_diag_seqs128_20261114.json         # 5 行回归集，batch=8192
reports/ai4ai_harness_v0.5_strict_diag_batch_20261114.json           # 5 行回归集，batch=16384 / seqs64
reports/ai4ai_harness_v0.5_strict_diag_b12288_20261114.json          # 5 行回归集，batch=12288 / seqs128
reports/ai4ai_harness_v0.5_strict_diag_b9216_20261114.json           # 5 行回归集，batch=9216 / seqs128
reports/ai4ai_harness_v0.5_strict_c004_m85_20261114.json            # 120 全量，c004 @ mem=0.85（同样 115/120）
reports/ai4ai_harness_v0.5_strict_safe_20261114.md                   # 性能批次（非 strict 门禁）
reports/ai4ai_harness_v0.5_strict_lossless_safe120_20261114.json      # seqs128+b8192 全量 120 strict PASS
reports/ai4ai_harness_v0.5_results_20261114.md
```

---

## 0. 结论先行

1. **120 条 strict 仍未通过**：115/120 行通过，失败行固定为 **6, 27, 33, 54, 99**，共 **17 个 token** 不一致（943/960 token = 98.2% 精确）。
2. **失败不是 harness 噪声**：baseline vs baseline 的 5 行控制实验 **5/5 PASS、0 mismatch**。
3. **根因锁定在 `max_num_batched_tokens`**：`seqs=128, batch=8192` → **5/5 PASS**；`seqs=64, batch=16384` → **5/5 FAIL（17 token）**；block 16/64 在 batch=16384 下失败行完全相同 → **排除 block_size 与 max_num_seqs**。
4. **"大收益" 与 "全量 strict" 目前互斥**：唯一能拿到 -17% E2E 的配置恰好是 batch=16384；batch=8192 下最好的 s128 只有 **-0.42%**，且小于噪声底（1σ ≈ 49.7 ms）。
5. 因此对外只能二选一表述：**"严格无损但收益≈0"** 或 **"有 -17% 收益但仅 115/120 strict"**，不能同时宣称。前者已补 120 全量 strict：**PASS 120/120、0 mismatch**。

---

## 1. 120 条 strict 现状

### 1.1 全量结果

| 批次 | block | seqs | batch | mem | rows | pass | fail | mismatch tokens | elapsed |
|---|---|---|---|---|---|---|---|---|---|
| strict_lossless_120c | 64 | 128 | 16384 | 0.70 | 120 | 115 | 5 | 17 | 387.4 s |
| strict_lossless_120_b16 | 16 | 128 | 16384 | 0.70 | 120 | 115 | 5 | 17 | 327.1 s |

两个变体的**失败行、首个差异位置、差异 token 数完全一致**，说明失败的触发不依赖 `block_size`（block 的交叉只在 batch=16384 下完成，见 §3.2）。

> mem 列由 policy 文件名（`strict_*_070.json`）推定，policy 文件本体在远端，本地未收录。

### 1.2 失败行明细

| trace 行（0-based） | first_diff | mismatches / 8 | reference 前缀 | candidate 前缀 |
|---|---|---|---|---|
| 6 | 1 | 6 | ``The `cat test.txt` command is`` | ``The command `cat test.txt` is`` |
| 27 | 3 | 1 | `To modify your code so that the final` | `To modify your script so that the final` |
| 33 | 1 | 1 | `That's a fantastic and rich concept!` | `That’s a fantastic and rich concept!` |
| 54 | 0 | 8 | `You're getting the error:` + 换行 + 代码围栏 | `Okay, let's take a closer look` |
| 99 | 6 | 1 | `Sure! Here are the reformulated messages` | `Sure! Here are the reformatted messages` |

形态观察：

- 4/5 是**近并列 token 的翻转**（`code→script`、直/弯引号、`reformulated→reformatted`），差异 1–6 个 token；
- 行 54 在第 0 个 token 就分叉，8/8 全不同 —— 首 token 改变后整句走向不同，是同一数值漂移的放大结果；
- 失败是**确定性的、可复现的**（block64 与 block16 两次独立起服务结果一致），不是随机抖动。

### 1.3 可以/不可以怎么表述

- 可以：`120 条 trace 上 115/120 行、943/960 token 与 batch-invariant reference 完全一致`。
- 不可以：`c004 全量 strict 无损`、`无损 -17%`。

---

## 2. 控制实验：baseline vs baseline

| reference policy | candidate policy | rows | pass | mismatch | status | elapsed |
|---|---|---|---|---|---|---|
| strict_baseline_070 | strict_baseline_070 | 5 | 5 | 0 | **PASS** | 236.1 s |

同一 policy 起两次服务、跑同一 5 行（即 6/27/33/54/99），逐 token 全等。

**意义**：runner、trace 读取、prompt 模板、比对逻辑、两次独立起服务这条链路本身不产生差异。因此第 1 节的 17 个 token 差异只能来自**候选配置的数值路径**。

---

## 3. 维度隔离：batch=16384 是根因

### 3.1 设计

先用第 1 节确认的 5 条失败行做**廉价回归集**（每轮约 120 s，只起 2 次服务），单变量改动：

| 实验 | block | seqs | batch | mem | 与 baseline 的差异 |
|---|---|---|---|---|---|
| control | 16 | 64 | 8192 | 0.70 | 无（同配置） |
| seqs128_b8192 | 16 | **128** | **8192** | 0.70 | 只改 seqs |
| seqs64_b16384 | 16 | 64 | **16384** | 0.70 | 只改 batch |
| c004_b16 | 16 | 128 | 16384 | 0.70 | seqs + batch（对齐 c004，block 降到 16） |

> 说明：`block/seqs/batch/mem` 由 policy 文件名（`strict_*_070.json`）与两份 120 条报告正文推定；这些 policy 文件在远端 `/vepfs-mlp2/.../configs/engine/` 下，本地仓库未包含，无法逐字段复核。

### 3.2 结果

| 实验 | rows | pass | fail | mismatch tokens | status | elapsed |
|---|---|---|---|---|---|---|
| control | 5 | 5 | 0 | 0 | **PASS** | 236.1 s |
| seqs128_b8192 | 5 | 5 | 0 | 0 | **PASS** | 118.6 s |
| seqs64_b16384 | 5 | 0 | 5 | 17 | **FAIL** | 131.8 s |
| c004_b16 | 5 | 0 | 5 | 17 | **FAIL** | 122.2 s |

关键点：

- `seqs=128` 单独改 **不破坏**严格性（batch 仍 8192）；
- `batch=16384` 在 `seqs=64` 下**已经复现全部 5 行 / 17 token**，与 `seqs=128` 时的失败签名逐 token 相同；
- block 16 与 64 在 batch=16384 下失败集合一致（第 1 节 + c004_b16）。

**seqs × batch 已构成完整 2×2 交叉**：

| | batch=8192 | batch=16384 |
|---|---|---|
| seqs=64 | PASS（control / baseline） | **FAIL**（seqs64_b16384） |
| seqs=128 | **PASS**（seqs128_b8192） | **FAIL**（c004 / c004_b16） |

**block 只在 batch=16384 上做了交叉**：block 16 与 64 失败集合、首个差异位置、差异数完全相同 ⇒ block 不决定失败；但 `block=64 + batch=8192` 没有单独跑过 strict（仅性能批次），这一格属于推断而非实测。

### 3.3 batch 边界扫描

| batch | seqs | block | rows | status | 失败行（原 120 行编号） | 差异 token |
|---|---|---|---|---|---|---|
| 8192 | 128 | 16 | 5 / 120 | **PASS**（5/5，120/120） | — | 0 |
| 9216 | 128 | 16 | 5 | **FAIL** | 6, 33, 54（3/5） | 8 |
| 12288 | 128 | 16 | 5 | **FAIL** | 33, 54（2/5） | 2 |
| 16384 | 128 | 16/64 | 5/120 | **FAIL** | 6, 27, 33, 54, 99（5/5，115/120） | 17 |

结论：**`max_num_batched_tokens > 8192` 就不再 token 完全一致**，但失败集合与差异数是 **batch 大小特异**的：
9216 失败 3 行、12288 只失败 2 行、16384 失败 5 行 —— 不是“越大越差”的单调关系，而是每个 batch 形状对应一组不同的数值路径。
因此报告应写“>8192 非全量 strict”，不能写“9216/12288 复现了同样的 5 行失败”。

### 3.3 推论

```text
batch(max_num_batched_tokens) = 16384   →  strict FAIL（seqs 64/128、block 16/64 均复现）
batch(max_num_batched_tokens) =  8192   →  strict PASS（seqs 64/128 均 PASS）
```

- **根因维度：`max_num_batched_tokens=16384`**；
- **排除：`block_size`（16/64 等价）、`max_num_seqs`（64/128 等价）**；
- 失败签名与 batch 强绑定、与 block/seqs 无关，说明 `VLLM_BATCH_INVARIANT=1` 在该 batch 规模下没有覆盖到实际执行的 kernel/批形状路径；剩余可疑维度是 prefix caching 与 cudagraph 捕获形状，需下一轮单独验证。

> 边界：诊断只在 5 行回归集上跑，不是 120 全量。它足以定位"哪个字段导致失败"，但**不能**替代 `s128/b8192` 的 120 全量确认。

---

## 4. strict-safe 性能批次（batch=8192，block=16，mem=0.85）

来源：`reports/ai4ai_harness_v0.5_strict_safe_20261114.md`（short_chat · closed · C=64 · limit=120 · seed 42 · 每候选 1 次）

| id | block/seqs/batch/mem/prefix | TTFT p99 (ms) | E2E p99 (ms) | 吞吐 (rps) | VRAM (GB) | ΔE2E vs base |
|---|---|---|---|---|---|---|
| mvp_safe_base | 16/64/8192/0.85/on | 2911.1 | **5833.1** | 13.0 | 69.1 | baseline |
| mvp_safe_s96 | 16/96/8192/0.85/on | 2887.3 | 5915.9 | 13.0 | 69.0 | **+1.42%** |
| **mvp_safe_s128** | 16/128/8192/0.85/on | 2889.9 | **5808.7** | 13.0 | 69.3 | **-0.42%** |
| mvp_safe_s128_b64 | 64/128/8192/0.85/on | 2900.4 | 5982.5 | 13.0 | 68.4 | +2.56% |

### 4.1 s128 相对 base 的精确 Δ

| 指标 | base | s128 | Δ | Δ% |
|---|---|---|---|---|
| TTFT p99 | 2911.1 ms | 2889.9 ms | -21.2 ms | -0.73% |
| E2E p99 | 5833.1 ms | 5808.7 ms | **-24.4 ms** | **-0.42%** |
| 吞吐 | 13.0 rps | 13.0 rps | 0（分辨率 0.1 rps） | ~0 |
| VRAM | 69.1 GB | 69.3 GB | +0.2 GB | +0.29% |

### 4.2 这个 -0.42% 不能当成收益

- baseline ×3 的 E2E 噪声底：**5989.5 ± 49.9 ms，CV 0.83%**（`results_20261114.md` §3）；
- 本次 Δ 仅 24.4 ms ≈ **0.5σ**，落在单次测量噪声内；
- 同批 `s96`（+1.42%）、`s128_b64`（+2.56%）方向相反且幅度更大，说明这批 8192 配置之间的 E2E 差异主要是噪声 + 批组成微扰，不是可复现收益；
- 吞吐全部是 13.0 rps，**本批次无法分辨任何吞吐差异**。

**结论：batch=8192 下 strict-safe 的 E2E 改善极小（≈0.4%，且在噪声内），实质是"不退化"，不是加速。**

---

## 5. 收益与严格性同源：不能同时宣称

把两条线对齐看：

| 路线 | 代表配置 | batch | strict 120 | E2E p99 | 收益 |
|---|---|---|---|---|---|
| 严格无损路线 | 16/128/8192/0.85 | 8192 | 待全量确认（5 行回归 PASS） | 5808.7 ms | **-0.4%（噪声内）** |
| 大收益路线 | c004 64/128/16384/0.85 | 16384 | **FAIL 115/120** | 4974.5 ± 9.1 ms（×3 均值） | **-17.0%** |

- 从 batch 8192 → 16384，E2E 从 5808.7 → 4974.5 ms，**-14.4%**；
- 而 strict 的失败也正是从 batch 8192 → 16384 才出现（§3）；
- 即 **"-17% 的来源" 与 "5/120 失败的来源" 是同一个字段**。

因此论文/汇报里的写法必须二选一：

```text
A) 严格无损：batch=8192 + seqs=128，E2E 与 baseline 持平（-0.4%，噪声内）；
   120 全量 strict 已跑：PASS 120/120、0 mismatch（此前 5 行回归也是 5/5 PASS）。
B) 高收益：batch=16384，E2E -17%，但 strict 为 115/120 行、943/960 token；标注"非全量 strict"。
```

**禁止**出现"全量无损 + -17%"的组合表述。

---

## 6. 建议

### 6.1 短期（可直接执行）

1. **严格无损路线**：`seqs=128 / batch=8192 / block=16` 已跑 120 全量 strict：**PASS 120/120、0 mismatch**；性能相对 baseline -0.4%（噪声内，≈不退化）。这是当前唯一"全量通过 + 不退化"的候选。
2. **大收益路线**：继续用 c004，但在所有材料里统一标注 `strict 115/120、17/960 token`，并给出失败行 6/27/33/54/99 作为可复核证据。
3. **性能对照纪律**：strict_safe 批次必须用**同批 baseline** 做 Δ，不要跨批次比较（见 §7-b）。

### 6.2 下一步实验（找 strict 边界）

| 优先级 | 实验 | 目的 | 成本 |
|---|---|---|---|
| P0 | batch=**12288**，seqs=128，block=16 | 二分定位 8192→16384 的失效阈值 | 5 行回归 ~2 min |
| P0 | batch=10240 / 14336 | 细化阈值，确认是否 2 的幂相关 | 各 ~2 min |
| P1 | batch=16384 + **prefix caching off** | 验证 prefix caching 是否参与失败 | 1 次 5 行 + 1 次 120 |
| P1 | batch=12288 或 14336 的 120 全量 + 性能批次 | 若 strict 通过且 E2E 接近 -10%，则是真正的"双赢"点 | 120 行 ~6 min + 性能 ~60 min |
| P2 | `enforce_eager=true` / 固定 cudagraph 形状 | 确认是否 cudagraph 批形状导致 | 需改 runner |

> 若 batch=12288 能同时做到 strict PASS 与 E2E 显著低于 5809 ms，则"全量 strict + 大收益"成立；在此之前按 §5 的二选一表述。

---

## 7. 数据一致性与缺口（必须一起读）

**(a) 命名与实质不一致 —— 最高优先级**

`ai4ai_harness_v0.5_strict_safe_20261114.md` 文件名含 "strict_safe"，但其自身"诚实声明"写明：Pareto 只按 `verdict=ok` 且 `metrics.sanity_lossless != false` 过滤，**"sanity 无损……不是正式的无损门禁"**。该批次没有跑 `VLLM_BATCH_INVARIANT=1` token 比对。

→ 本文因此把该表标注为 **"性能批次（sanity 过滤）"**，不能作为 strict 证据引用。建议后续改名为 `sanity_safe` 以免误读。

**(b) 跨批次 baseline 偏移 ~2.6%**

| 批次 | base E2E p99 |
|---|---|
| results_20261114 首轮 baseline ×3 均值 | 5989.5 ms |
| results_20261114 Round 2 base | 5995.9 ms |
| strict_safe 批次 base | **5833.1 ms** |

同配置 base 相差 156 ms（-2.6%），远超单批 CV 0.83%。**跨批次绝对数不可直接比较**，所有 Δ 必须用同批 base。

**(c) results.md 里 c004 有三个不同数字**

| 来源 | E2E p99 | 声称 Δ |
|---|---|---|
| §4 Round 2 s128 | 5001.4 ms | -16.5% |
| §4.5 c004 ×3 均值 | 4974.5 ms | -17.0% |
| §5.3 loop r001 c004 | 4950.4 ms | -17.3% |

三者是不同 run/批次，本身不算错，但 TL;DR 用 -17.3%、随后的重复验证用 -17.0%，容易被读成同一数字。建议一张表只保留一个 c004 值（推荐 ×3 均值 4974.5 / -17.0%）。

**(d) strict 测试配置 ≠ 生产性能配置（mem 维度）：已补齐，结论不变**

c004 的 strict 120 验证原跑在 `mem=0.70`，而性能数据是 `mem=0.85`。为消除“用 0.70 的失败否定 0.85 配置”的质疑，
已在 **`mem=0.85`** 下补跑 120 条全量 strict（reference 也用 0.85）：

```text
status: fail
rows: 120
fail rows: 6, 27, 33, 54, 99（0-based）
mismatch tokens: 17
```

与 mem=0.70 的结果**逐行逐 token 完全相同** ⇒ `gpu_memory_utilization` 不改变失败签名，
c004 在 0.85 下同样只有 **115/120**。证据：`reports/ai4ai_harness_v0.5_strict_c004_m85_20261114.json`。

**(e) 完整 120 条 strict-safe s128 结果：已补齐**

- `reports/ai4ai_harness_v0.5_strict_lossless_safe120_20261114.json`：`seqs=128 / batch=8192 / block=16` 的 120 条 strict **PASS 120/120、0 mismatch**。
- 5 行回归 `strict_diag_seqs128_20261114.json` 也是 PASS 5/5。
- strict_safe 性能批次的 run 级 JSON 在远端 `autotune/runs/mvp_safe_*`；本文只引用其汇总表，不把性能批次当成 strict 门禁。

**(f) 失败率的两种口径**

`5/120 行 = 95.8% 行通过`；`943/960 token = 98.2% token 精确`。两个数都对，但含义不同，汇报时需同时给出口径，避免只挑大的那个。

---

## 8. 一页纸摘要（组会用）

```text
strict 120: 115/120 行, 17/960 token 不一致; 失败行 6,27,33,54,99
控制:      baseline vs baseline 5/5 PASS, 0 mismatch  → 非 harness 噪声
隔离:      seqs128+b8192 PASS(5/5) | seqs64+b16384 FAIL(5/5) | block16/64 同签名
根因:      max_num_batched_tokens=16384（block/seqs 已排除）
性能:      b8192 s128 E2E 5808.7 vs base 5833.1 → -0.42%（噪声内，≈不退化）
strict-safe: b8192 s128 全量 120 → PASS 120/120, 0 mismatch
           b16384 c004 E2E 4974.5 → -17.0%（但 strict 115/120）
取舍:      收益与失败同源于 batch，不能同时宣称"大收益 + 全量 strict"
已补:      batch 9216/12288 扫描（失败集合随 batch 变：3/5、2/5）；mem=0.85 全量 120（同样 115/120）
待补:      14336 / 10240 细扫（优先级低，任何 >8192 都已非全量 strict）
```
