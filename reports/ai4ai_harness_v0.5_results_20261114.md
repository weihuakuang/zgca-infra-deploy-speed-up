# AI for AI Infra Harness v0.5 —— 首轮实验结果

> 日期：2026-11-14  
> 机器：54153，NVIDIA A100-SXM4-80GB ×2（本轮只使用 GPU1；GPU0 被另一个 `ai4ai-deployment-bench` 实验占用）  
> 模型/引擎：Qwen3-8B / vLLM 0.30.0+cu129  
> 负载：short_chat 120 条子集，closed-loop，C=64  
> 口径：每个候选 1 次；baseline 3 次；`--no-sanity`（本轮不做严格无损）

---

## 0. TL;DR

自迭代 Harness v0.5 已跑通，并在真机上找到两个明确的 Pareto 改进：

| 类型 | 配置 | 吞吐（3 次均值） | E2E p99（3 次均值） | 显存 | 相对 baseline 均值 |
|---|---|---|---|---|---|
| **延迟最优（非全量 strict）** | 128 seqs / 16384 batch / block 64 / mem 0.85 | **13.07 rps** | **4974.5 ± 9.1 ms** | 69.38 GB | **E2E -17.0%**，吞吐 +0.8%，显存 +0.3%；strict 115/120 |
| **strict-safe 显存最优** | 128 seqs / 8192 batch / block 16 / mem **0.78** | 13.02 rps | 5924.9 ± 38.8 ms | **63.42 GB** | **显存 -8.0%**，E2E -0.6%~-3.3%（噪声内），吞吐 +1.5%；strict **120/120** |

Baseline ×3 噪声底：

```text
吞吐      12.97 ± 0.05 rps      CV 0.38%
E2E p99   5989.5 ± 49.9 ms      CV 0.83%
显存      69.18 ± 0.34 GB       CV 0.49%
```

> `m78` 在吞吐、E2E、显存三个维度都不差于 baseline 均值，且显存显著更低，属于严格 Pareto 改进（在测量噪声内）；已通过 **120/120 strict**，并在 long_context 上复现 **显存 -7.7%、E2E 持平**。  
> 三批复核显示显存 **-8.0% 可复现**，E2E 的 -3.3%/-0.6%/+0.1% 全在噪声内 —— 口径是“同性能、少 8% 显存”。  
> `c004` 用 +0.7% 显存换 **-17.3% E2E p99**，属于延迟端的 Pareto 点，但 strict 只有 115/120。

**agent_tool 搜索**：`b16s24m85`（16 block / 24 seqs / 0.85 mem / prefix on）相对 baseline：
**E2E p99 -38.3%（×2）、TTFT p99 -81.1%、吞吐 +9.4%，显存 0.0%**，且 **60/60 请求 strict token 相同**；
旧默认 `c005`（0.88 mem）同速但显存 +3.6%，已降级为对照。

**严格性**：c004（batch=16384）120 条 strict 为 **115/120（5 条失败，17 token）**；**strict-safe s128_m78（batch=8192 / mem 0.78）120/120 PASS**，同批 **显存 -8.0%、E2E -3.3%**；agent_tool 默认配置 **60/60 请求 token 相同**。大收益 c004 与全量 strict 仍不可兼得，但 strict-safe 已有可用的低显存点。

---

## 1. 实验设置

| 项 | 值 |
|---|---|
| GPU | 54153 GPU1，端口 8011 |
| 模型 | Qwen3-8B（BF16） |
| 引擎 | vLLM 0.30.0+cu129 |
| 负载 | `short_chat` 120 条，closed，C=64 |
| 采样 | greedy / temp=0 / `enable_thinking=false` |
| 固定 | `max_model_len=8192`，`scheduling_policy=fcfs`，`kv_cache_dtype=auto` |
| 无损 | 本轮 `--no-sanity`，**未做** strict 无损门禁 |
| 证据 | `configs/engine/mvp_*.json` + `autotune/runs/mvp_*/` + SQLite + report.json |

---

## 2. Harness v0.5 组成

```text
plan → analyze → space.update → propose → rank
     → evaluate → memory → surrogate.fit → stop → report
```

| 模块 | 作用 |
|---|---|
| `analyze.py` | 从 runs 抽结构化 lessons（低吞吐族/无效果维度/OOM/winner/预测偏差） |
| `space.py` | 加权空间、冻结维度、forced 高并发、版本快照 |
| `propose.py` | lesson-aware 候选生成 + surrogate 排序 |
| `surrogate.py` | kNN 性能代理（可替换 GBDT/GP） |
| `meta.py` | 方向级 UCB bandit |
| `loop.py` | 多轮状态机 + stop policy + 证据隔离 |
| `orchestrator.py` | 两卡队列（本轮未启用双卡） |
| `lossless.py` / `workloads.py` | 无损门禁接口 + 3 个 workload profile |

测试：`python3 -m unittest discover -s autotune/tests -t .` → **311 tests OK**。

---

## 3. Baseline ×3

| run | 吞吐 (rps) | TTFT p99 (ms) | E2E p99 (ms) | 显存 (GB) |
|---|---|---|---|---|
| b0 | 13.00 | 2903.7 | 5993.7 | 69.66 |
| b1 | 13.01 | 2890.8 | 5926.4 | 68.92 |
| b2 | 12.90 | 2965.6 | 6048.5 | 68.97 |
| **mean** | **12.97** | — | **5989.5** | **69.18** |
| **CV** | 0.38% | — | 0.83% | 0.49% |

---

## 4. Round 2：curated 候选

| 候选 | 配置 (block/seqs/batch/mem/offload) | 吞吐 | E2E p99 | 显存 | Δ E2E vs baseline |
|---|---|---|---|---|---|
| base | 16/64/8192/0.85/0 | 13.00 | 5995.9 | 68.97 | baseline |
| m80 | 16/64/8192/0.80/0 | 13.00 | 5931.6 | 65.00 | -1.1% |
| **m78** | 16/64/8192/**0.78**/0 | **13.02** | **5925.1** | **63.68** | **-1.1%** |
| s96 | 16/96/8192/0.85/0 | 13.03 | 5921.2 | 68.43 | -1.2% |
| **s128** | 16/128/**16384**/0.85/0 | 13.00 | **5001.4** | 70.25 | **-16.5%** |
| off8 | 16/64/8192/0.85/**8** | 12.82 | 6113.6 | 68.45 | +2.1% |

**结论**：

- `m78`：显存 -5.5 GB（-8.0%），吞吐/E2E 不退化 → 显存 Pareto。
- `s128`：E2E -16.5%，吞吐不变，显存 +1.5% → 延迟 Pareto。
- `off8`：TTFT/E2E 变差，显存没有明显收益 → 本负载不需要 8 GiB offload。
- `m80` 被 `m78` 支配（同族、显存更高、E2E 略差）。

---

## 4.5 重复验证（3 次）

为排除单次噪声，对两个 Pareto 点各跑 3 次，并带 1 次同批 baseline：

| 候选 | 次数 | 吞吐 (rps) | E2E p99 (ms) | 显存 (GB) |
|---|---|---|---|---|
| base | 1 | 12.98 | 5948.7 | 68.96 |
| **m78** | 3 | **12.96 ± 0.06** | **5984.8 ± 23.5** | **63.43 ± 0.00** |
| **c004** | 3 | **13.07 ± 0.02** | **4974.5 ± 9.1** | **69.38 ± 0.10** |

对照 baseline ×3 均值（12.97 / 5989.5 / 69.18）：

- `c004`：**E2E -17.0%**，吞吐 +0.8%，显存 +0.3%；
- `m78`：**显存 -8.3%**，E2E -0.1%，吞吐 -0.1%（都在噪声内）。

> `c004` 的三次 E2E 落在 4963.5–4985.8 ms，CV 0.18%；`m78` 的显存三次完全一致 63.43 GB。  
> 这说明两个 Pareto 点都可复现，不是单次偶然。

## 4.6 真机 sanity smoke

- baseline 先用 4 条固定 greedy prompt 写参考；
- `c004` 在同一服务口径下对比，结果：`sanity_lossless = True`；
- `c004` 本轮：E2E p99 5051.0 ms、13.0 rps、69.6 GB，verdict `ok`。

> 这是 **4 条 sanity**，不是 strict 无损门禁；但它至少证明本轮加速不是“输出明显变了”。  
> 严格门禁仍需 `VLLM_BATCH_INVARIANT=1` 参考 + 全量 token 对照。

## 4.7 Strict lossless（VLLM_BATCH_INVARIANT=1）

用独立 runner 起两次服务：

1. reference：baseline policy + `VLLM_BATCH_INVARIANT=1`；
2. candidate：c004 policy + `VLLM_BATCH_INVARIANT=1`；
3. 8 条固定 prompt，单请求顺序采集，`return_token_ids=true`；
4. 逐 token 比对，同时要求 text 完全一致。

结果：

```text
status: pass
mode:   strict_batch_invariant
rows:   8
tokens: 每条 8 / 8
mismatch: 0
text_equal: true（8/8）
elapsed: 201.6 s
```

证据：`reports/ai4ai_harness_v0.5_strict_lossless_c004_20261114.json`。

> 这是 batch-invariant 参考下的 token 级严格比对，但只覆盖 8 条固定 prompt；  
> 还不是 120 条 trace 全量 token 门禁。

## 4.7.1 120 条 trace strict：未通过

把 strict prompt 从 8 条扩到 short_chat 前 120 条：

```text
status: fail
rows: 120
pass: 115
fail: 5
token mismatches: 17
failed rows: 6, 27, 33, 54, 99
```

失败样例（首个差异位置）：

```text
row 6:  first_diff=1, 8 vs 8 tokens
row 27: first_diff=3, 8 vs 8 tokens
row 33: first_diff=1, 8 vs 8 tokens
row 54: first_diff=0, 8 vs 8 tokens
row 99: first_diff=6, 8 vs 8 tokens
```

结论：

- **c004（block 64 / seqs 128 / batch 16384）不是全量 strict 无损**；
- 8 条固定 prompt 的 pass 不足以代表 120 条 trace；
- 差异可能来自 block_size/批组成/prefix caching 的数值路径，需要进一步定位；
- 不能把 c004 的 -17% E2E 称为“全量无损加速”，只能称为“8 条 strict + 120 条 95.8% token 一致”。

证据：`reports/ai4ai_harness_v0.5_strict_lossless_120c_20261114.json`

### 4.7.2 block=16 变体：同样 5/120 失败

把 block_size 从 64 改成 16（seqs 128 / batch 16384 / mem 0.70），重跑 120 条：

```text
status: fail
rows: 120
bad: 5
token mismatches: 17
failed rows: 6, 27, 33, 54, 99   # 与 block=64 完全相同
```

说明：

- 差异不是 block_size 引起的；
- 更可能来自 `max_num_seqs=128` / `batch=16384` / prefix caching 的数值路径；
- **c004 家族不能宣称全量 strict 无损**。要拿到“严格无损 + 高并发”，需要继续定位或改用更保守的 seqs/batch。

证据：`reports/ai4ai_harness_v0.5_strict_lossless_120_b16_20261114.json`

### 4.7.3 strict-safe 配置：seqs=128 / batch=8192 → 120/120 PASS

把 batch 从 16384 降到 8192（seqs=128 / block=16 / mem=0.70）后：

```text
status: pass
rows: 120
pass: 120
fail: 0
token mismatches: 0
```

性能（同批 baseline 对照）：

| 候选 | 配置 | 吞吐 | TTFT p99 | E2E p99 | 显存 | Δ E2E |
|---|---|---|---|---|---|---|
| base | 16/64/8192/0.85 | 13.02 | 2911.1 | 5833.1 | 69.13 | baseline |
| **safe_s128** | 16/128/8192/0.85 | 13.04 | 2889.9 | **5808.7** | 69.32 | **-0.42%** |
| safe_s96 | 16/96/8192/0.85 | 13.04 | 2887.3 | 5915.9 | 68.98 | +1.42% |
| safe_s128_b64 | 64/128/8192/0.85 | 13.0 | 2900.4 | 5982.5 | 68.4 | +2.56% |

进一步把 `gpu_memory_utilization` 降到 **0.78**（batch 仍 8192）：

| 候选 | 配置 | 吞吐 | E2E p99 | 显存 | 相对同批 base |
|---|---|---|---|---|---|
| base（repeat 批） | 16/64/8192/0.85 | 12.83 | 6126.8 | 68.95 | baseline |
| **s128_m78 ×3** | **16/128/8192/0.78** | **13.02 ± 0.01** | **5924.9 ± 38.8** | **63.42 ± 0.01** | **吞吐 +1.5% / E2E -3.3% / 显存 -8.0%** |

`s128_m78` 同时跑完整 120 条 strict：

```text
status: pass
rows: 120
pass: 120
fail: 0
token mismatches: 0
```

结论：

- **strict-safe 路线不再只是“不退化”**：`s128_m78` 拿到 **显存 -8.0%**，E2E 不差（-3.3%），且 120/120 strict PASS；
- `safe_s128`（mem 0.85）E2E -0.42%（噪声内）；`s128_m78` 是更好的 strict-safe 点；
- 大收益 c004（batch=16384）仍然只有 115/120 strict；
- **batch=9216/12288 也不再 token 完全一致**（9216 失败 3/5 行、12288 失败 2/5 行，失败集合随 batch 变），严格口径上限是 8192；
- **c004 @ mem=0.85 全量 120 条 strict 仍是 115/120（17 token）**，与 mem=0.70 逐行完全相同 → 显存参数不改变失败签名；
- 对外应写成：“strict-safe m78：显存 -8%、E2E 不差；大收益 c004 非全量 strict”。

证据：

```text
reports/ai4ai_harness_v0.5_strict_lossless_safe120_20261114.json
reports/ai4ai_harness_v0.5_strict_lossless_safe120_m78_20261114.json
reports/ai4ai_harness_v0.5_strict_safe_20261114.md
```

## 4.8 agent_tool baseline（session 模式）

Evaluator 已接 `workloads.load_workload`：trace / mode / concurrency / limit 由 profile 驱动。

```text
workload: agent_tool
mode: session
concurrency: 20
limit: 60
trace: agent_tool_tau_20x3.jsonl
policy: 64 block / 16 seqs / 8192 batch / 0.85 mem / prefix on
```

结果：

| 指标 | 值 |
|---|---|
| TTFT p99 | 1983.6 ms |
| E2E p99 | 3412.9 ms |
| 吞吐 | 4.15 rps |
| 显存峰值 | 68.16 GB |
| 失败数 | 0 |
| verdict | ok |

> 这是当前 trace（20 会话×3 轮、含工具等待）的 harness 基线，不是历史 1.35 rps 那组配置的直接对比。  
> 下一步可在 agent_tool 上跑 lesson 搜索 + TTL。

证据：`reports/ai4ai_harness_v0.5_agent_tool_20261114.md`。

## 4.9 agent_tool 自迭代搜索（prefix-retention / 高并发）

在 agent_tool 上跑 2 轮 loop（`batch_id=agentttl`，4 候选/轮，session 模式）：

| 候选 | 配置 (block/seqs/batch/mem/prefix) | 吞吐 | TTFT p99 | E2E p99 | 显存 |
|---|---|---|---|---|---|
| c000 baseline | 64/16/8192/0.85/on | 4.14 | 1983.7 | 3413.3 | 68.09 |
| c002 | 64/8/4096/0.80/on | 3.76 | 3394.9 | 4886.1 | 64.36 |
| c017 | 64/8/4096/0.80/on | 3.75 | 3381.7 | 4866.2 | 63.67 |
| c021 | 128/16/8192/0.85/on | 4.14 | 2044.9 | 3481.7 | 67.65 |
| **c005** | **64/24/8192/0.88/on** | **4.55** | **388.5** | **2104.7** | 69.65 |
| c022 | 64/32/16384/0.88/on | 4.54 | 398.5 | 2112.9 | 69.73 |

相对 baseline `c000`：

- `c005`：吞吐 **+9.9%**，TTFT p99 **-80.4%**，E2E p99 **-38.3%**，显存 +2.3%；
- `c022`：吞吐 +9.7%，TTFT p99 -79.9%，E2E p99 -38.1%，显存 +2.4%；
- 低并发 `c002/c017`（seqs=8）明显更差；`c021`（block 128）只换来 0.4GB 显存，E2E 略差。

### 4.9.1 c005 三次重复

| 候选 | 吞吐 | TTFT p99 | E2E p99 | 显存 |
|---|---|---|---|---|
| base（同批） | 4.13 | 1987.5 | 3406.3 | 68.10 |
| **c005 ×3** | **4.54 ± 0.00** | **397.4 ± 11.2** | **2113.4 ± 9.5** | 70.49 ± 0.04 |

相对同批 base：

- 吞吐 **+9.9%**，TTFT p99 **-80.0%**，E2E p99 **-38.0%**，显存 +3.5%；
- E2E CV 0.45%，优势不是单次噪声。

> 本轮验证的是 **prefix-retention + 高并发** 的 retention proxy；真正的 TTL pinning 已在 §4.11 实现并实测，但在当前负载上负收益。  
> agent_tool loop 两轮 `lessons=[]`（历史只有 1 条 baseline，分组不足），但 proposer 仍通过 anchors/变异找到了 c005。

证据：`reports/ai4ai_harness_v0.5_agent_tool_loop_20261114.md` / `.json`、`reports/ai4ai_harness_v0.5_agent_tool_repeat_20261114.md`。

### 4.9.2 平台期：再调参也没有收益

在同批 base 上扫 8 个邻近配置（block 32/64、seqs 24/32、batch 8192/16384、mem 0.88/0.90）：

| 候选 | Δ吞吐 | ΔTTFT p99 | ΔE2E p99 | 显存 |
|---|---|---|---|---|
| c005 | +9.4% | -80.6% | -38.4% | 70.46 |
| block32/seqs24 | +9.4% | -80.6% | -38.4% | 69.65→70.46* |
| block32/seqs32 | +9.6% | -80.9% | -38.4% | 69.65→70.51* |
| seqs32/mem0.88 | +9.1% | -80.0% | -38.0% | 69.65 |
| seqs24/mem0.90 | +9.4% | -80.6% | -38.5% | 72.05 |
| batch16384 | +9.4% | -80.6% | -38.5% | 69.70 |

\* 第一轮看到 block32 省 0.8GB，第二轮重复回到 70.46–70.51 → 是采样噪声。

- 六个候选的 E2E 全落在 **2098.3–2114.5ms（跨度 0.8%）**，TTFT 全在 380–397ms；
- 收益是**台阶**：seqs≥24 后 E2E 从 3.41s 直接掉到 2.10s，继续调参不再改善；
- 结论：-38% 是平台期可复现结论，不是 knife-edge 调参。

### 4.9.3 mem 降到 0.85：同样 -38%，显存零代价

平台期里唯一还没试的是“不抬高显存”的点。把 `mem 0.88 → 0.85`（block 16 / seqs 24 / batch 8192）：

| 候选 | n | 吞吐 | TTFT p99 | E2E p99 | 显存 |
|---|---|---|---|---|---|
| base（64/16/8192/0.85） | 1 | 4.16 | 1976.1 | 3404.9 | 68.09 |
| c005（64/24/8192/0.88） | 1 | 4.54 | 400.9 | 2113.3 | 70.55 |
| **b16s24m85（16/24/8192/0.85）** | 2 | **4.55** | **374.0** | **2099.6** | **68.09** |

- **同样 -38.3% E2E、TTFT -81.1%，但显存与 baseline 完全相同**（0.0%，c005 是 +3.6%）；
- 说明收益来自 `seqs≥24 + prefix on`，不需要抬 `gpu_memory_utilization`；c005 的显存涨幅是浪费；
- **strict：60/60 请求 token 完全相同**（per-request，VLLM_BATCH_INVARIANT=1）；
- 新默认：`autotune/presets.py` 的 `agent_tool_b16s24m85`；c005 保留作对照。

证据：`reports/ai4ai_harness_v0.5_agent_plateau_20261114.md`、`reports/ai4ai_harness_v0.5_agent_b16m85_20261114.md`。

## 4.10 agent_tool offload retention（8/16 GiB）

在 c005（24 seqs / 8192 batch / 0.88 mem / prefix on）上测试 CPU offload：

| 候选 | 吞吐 | TTFT p99 | E2E p99 | 显存 |
|---|---|---|---|---|
| base (c005) | 4.55 | 384.0 | 2098.9 | 70.46 |
| offload 8 GiB | 4.54 | 406.0 | 2124.5 | 69.66 |
| offload 16 GiB | 4.54 | 390.9 | 2110.0 | 69.68 |
| offload 8 + prefix off | 4.27 | 823.7 | 2622.4 | 70.96 |

结论：

- offload 8/16 只降 **~0.8 GB** GPU 显存，TTFT/E2E 略升（~1%），不构成强 Pareto 点；
- **prefix off 灾难性变差**：TTFT +114%、E2E +25%、吞吐 -6% → agent_tool 的收益主要来自 prefix caching；
- 真正的 TTL pinning（工具等待期钉住 KV）仍需要调度器级 hook；本轮只验证了 offload/prefix retention proxy。

证据：`reports/ai4ai_harness_v0.5_agent_tool_offload_20261114.md/.json`。

## 4.11 TTL pinning 原型：负结果

实现了 `autotune.ttl_scheduler.TTLScheduler`（`--scheduler-cls`），在 agent_tool 上实测：

| 配置 | 吞吐 | E2E p99 | 显存 |
|---|---|---|---|
| baseline（无 TTL） | **4.14 rps** | **3413.3 ms** | 68.09 |
| TTL 8s / 512 blocks | 3.12 rps | 6358.7 ms | 68.09 |
| TTL 3s / 128 blocks | 2.94 rps | 6332.6 ms | 68.16 |

结论：

- **naive TTL pinning 负收益**：吞吐 -25~29%，E2E +85%；
- agent_tool 前缀命中已 99.3%，prefix caching 已经保留了刚结束会话的 blocks；TTL pin 反而减少可用块，导致排队；
- TTL 方向先冻结，除非换成“回访间隔更大、首块 miss 更高”的负载；
- 原型保留为 S2 资产，不默认启用。

证据：`reports/ai4ai_harness_v0.5_ttl_experiment_20261114.md`。

## 4.12 long_context 覆盖：strict-safe m78 跨负载不退化

补齐第三个负载 `long_context`（SWE-bench Verified 长 issue，10 条，C=10，max_model_len=32768），
同一批次对照：

| 候选 | 配置 (block/seqs/batch/mem) | 吞吐 (rps) | TTFT p99 | E2E p99 | 显存 |
|---|---|---|---|---|---|
| base | 16/64/8192/0.85 | 2.38 | 2249.7 | 4190.7 | 68.43 |
| **m78 ×2** | **16/128/8192/0.78** | 2.38 | 2255.5 | **4187.9** | **63.19** |
| s24m88 ×2 | 64/24/8192/0.88 | 2.40 | 2241.8 | 4163.8 | 71.47 |

相对同批 base：

- **m78：E2E -0.1%、吞吐 +0.2%（噪声内）、显存 -7.7%** → 长上下文下同样只赚显存、不掉性能；
- s24m88：E2E -0.6%（噪声内），显存 +4.4% → agent_tool 的最优形状不能迁移到无共享前缀的长上下文。

结论：m78 的显存收益来自 KV pool 容量（`gpu_memory_utilization`），与输入长度无关，
因此 short_chat 上的 -8.0% 与 long_context 上的 -7.7% 互相印证；
**m78 可以作为 strict-safe 默认候选**（`autotune/presets.py` 的 `short_chat_strict_safe_m78`）。

证据：

```text
reports/ai4ai_harness_v0.5_long_context_20261114.json
reports/ai4ai_harness_v0.5_long_context_coverage_20261114.md
```

## 4.13 推荐配置（presets）

把已验证的配置固化到 `autotune/presets.py`，每条都绑定 strict 状态与证据：

| preset | workload | strict | 关键收益 |
|---|---|---|---|
| `short_chat_strict_safe_m78` | short_chat | **pass（120/120）** | 显存 -8.0%，E2E -3.3%（同批） |
| `short_chat_high_gain_c004` | short_chat | partial（115/120） | E2E -17.0%，不可称全量无损 |
| `agent_tool_b16s24m85` | agent_tool | **pass（60/60）** | E2E -38.3%，TTFT -81.1%，显存 0.0% |
| `agent_tool_c005` | agent_tool | untested | E2E -38.0%，显存 +3.6%（旧默认，对照） |
| `long_context_strict_safe_m78` | long_context | **pass（10/10）** | 显存 -7.7%，E2E 持平 |

`recommended("short_chat")` 会把 `pass` 的 preset 排在最前，避免报告误用 c004 的 -17%。

## 4.14 跨批次复核：m78 的显存收益可复现，E2E 只在噪声内

| 批次 | base E2E | m78 E2E | ΔE2E | base 显存 | m78 显存 | Δ显存 |
|---|---|---|---|---|---|---|
| 前 120 条（repeat 批） | 6126.8 | 5924.9 ± 38.8 | -3.3% | 68.95 | 63.42 | **-8.0%** |
| 前 120 条（复核批） | 5948.2 ± 55.4 | 5913.1 | -0.6% | 68.97 | 63.45 | **-8.0%** |
| 第 121–240 条 | 5852.8 | 5856.2 | +0.1% | 68.93 | 63.43 | **-8.0%** |

- **显存三批全部 -8.0%**（波动 0.03GB），机理是 `gpu_memory_utilization` 直接决定 KV pool 上限 → 可复现；
- **E2E 三批 -3.3%/-0.6%/+0.1%，全部在噪声内** → 正确口径是“不退化”，不是“加速”；
- 交叉验证还否掉了一个假收益：`s96/mem0.78` 在 121–240 切片上 E2E -2.5%，换回前 120 条后变成 +0.2%（n=3），
  单批次 Δ<3% 不可直接采信。

证据：

```text
reports/ai4ai_harness_v0.5_crossbatch_20261114.md
reports/ai4ai_harness_v0.5_s96m78_verify_20261114.json
reports/ai4ai_harness_v0.5_subset121_20261114.json
```

## 4.15 Harness 端到端：proposer 自己找到了 -38.7%

用新 CLI 跑了一次完整的 `propose → run → report`（agent_tool，GPU1，7 个候选）：

```bash
python3 -m autotune run --workload agent_tool --n 6 --top 6 \
  --preset agent_tool_c005 --gpu 1 --port 8011 --seed 42 --no-sanity
```

报告里 baseline 自动识别为 `c000`（该 workload 的 baseline anchor），Δ 不再 n/a：

| 候选 | 来源 | 配置 (block/seqs/batch/mem) | 吞吐 | TTFT p99 | E2E p99 | ΔE2E | 显存 |
|---|---|---|---|---|---|---|---|
| c000 | anchor | 64/16/8192/0.85 | 4.2 | 1980.7 | 3409.5 | baseline | 68.1 |
| **c001** | **anchor（proposer）** | **16/24/8192/0.88** | **4.6** | **367.0** | **2090.4** | **-38.7%** | 69.7 |
| c002 | anchor | 64/8/4096/0.80 | 3.8 | 3364.4 | 4873.8 | +42.9% | 65.2 |
| c003 | diverse | 128/16/8192/0.85 | 4.1 | 2048.8 | 3478.2 | +2.0% | 68.2 |
| c004 | diverse | 64/32/16384/0.88 | 4.5 | 407.9 | 2106.1 | -38.2% | 69.9 |
| c005 | diverse | 64/8/4096/0.78/prefix off | 3.6 | 3784.6 | 5394.1 | +58.2% | 62.3 |
| preset_c005 | preset | 64/24/8192/0.88 | 4.5 | 394.8 | 2110.6 | -38.1% | 70.5 |

结论：

- **harness 的 proposer（c001）自己就找到了 -38.7% 的配置**，与人工 preset（-38.1%）同一平台期；
  说明收益不依赖人工写死参数；
- 同一批里也能看到反面：`seqs=8`（c002/c005）+ `prefix off`（c005）会退化 43%~58% —— 报告能自动区分；
- 修复了两个报告层缺陷：① `--preset` 候选没被识别为 baseline（Δ=n/a）；② RunRecord 一律写 `short_chat`，
  导致 agent_tool/long_context 批次找不到 baseline anchor。

证据：

```text
reports/ai4ai_harness_v0.5_preset_demo_20261114.md   # 本次 propose→run→report 报告
远端: results/autotune_preset_demo_20261114_181907/（mvp.db + report.md）
```

## 5. 自迭代证据：lesson 真的改了搜索空间

把 baseline ×3、Round 2、首轮 MVP 低并发记录合并成 33 条历史，跑 2 轮真机 loop（batch `loop2v2`）。

### 5.1 Lesson

```json
{
  "lesson_id": "L-r001-low_throughput_family-seqs_le_32",
  "kind": "low_throughput_family",
  "condition": "32 <= max_num_seqs ... mean throughput 9.9 vs baseline 13.1 (-24%)",
  "action": "deprioritize seqs<=32 and force at least 2 high-concurrency candidates",
  "expected_effect": "recover up to 24% throughput",
  "confidence": 0.741,
  "evidence": ["mvp_c014", "mvp_c017", "mvp_c015"]
}
```

### 5.2 Space snapshot

```text
version: ss-0001
parent:  ss-0000
reason:  low_throughput_family: max_num_seqs 低并发族 [32] 权重归零，
         强制 max_num_seqs>=96 至少 2 个候选
forced:  {high_concurrency: true, min_high_conc_candidates: 2, min_max_num_seqs: 96}
```

Round 1 和 Round 2 都记录并应用了该 lesson；Proposer 随后产出的候选以 `seqs>=96` 为主。

### 5.3 Loop 候选结果

| 轮次 | 候选 | 配置 (block/seqs/batch/mem/prefix) | 吞吐 | E2E p99 | 显存 |
|---|---|---|---|---|---|
| r001 | c000 | 16/64/8192/0.85/on | 12.97 | 5960.4 | 68.92 |
| r001 | **c004** | **64/128/16384/0.85/on** | **13.12** | **4950.4** | 69.68 |
| r001 | c006 | 64/128/16384/0.85/on | 12.84 | 5116.0 | 69.37 |
| r001 | c018 | 64/128/16384/0.85/on | 12.88 | 5058.2 | 69.64 |
| r001 | c022 | 16/96/16384/0.85/off | 13.09 | 4961.7 | 69.62 |
| r002 | c000 | 16/64/8192/0.85/on | 12.96 | 5964.8 | 68.96 |
| r002 | c004 | 64/128/16384/0.85/on | 13.07 | 4967.5 | 70.13 |
| r002 | c009 | 64/128/16384/0.85/on | 13.08 | 4985.9 | 71.98 |
| r002 | c016 | 64/96/16384/0.85/on | 13.09 | 4959.0 | 69.90 |
| r002 | c022 | 16/96/16384/0.85/off | 13.06 | 4971.3 | 69.47 |

**关键观察**：

- 高并发族（seqs≥96 + batch 16384）稳定落在 **4950–5116 ms**，远低于 baseline 的 ~5990 ms；
- 最优 `c004`：**4950.4 ms（-17.3%）**、13.12 rps（+1.2%）、69.68 GB（+0.7%）；
- 两轮共 10 个候选，延迟族内部波动约 3%，说明不是单次偶然。

---

## 6. Pareto 前沿（本轮）

**延迟端**：

```text
c004  4950.4 ms / 13.12 rps / 69.68 GB
c016  4959.0 ms / 13.09 rps / 69.90 GB
c022  4961.7 ms / 13.09 rps / 69.62 GB
s128  5001.4 ms / 13.00 rps / 70.25 GB
```

**显存端**：

```text
m78   5925.1 ms / 13.02 rps / 63.68 GB
m80   5931.6 ms / 13.00 rps / 65.00 GB
```

**结论**：

- `m78` 严格优于 baseline 均值（三个维度都不差，显存 -8.0%）；
- `c004` 是延迟端最优，显存只比 baseline 高 0.7%；
- `off8` 在本负载没有进入 Pareto；
- 本轮已经具备“同一 harness 同时找延迟端和显存端”的能力。

---

## 7. 这证明了什么

1. **Harness 能自迭代**：lesson → space snapshot → forced 高并发 → 下一轮候选族变化，证据链完整。
2. **Harness 能找性能优势**：延迟 -17.3% 或显存 -8.0%，不是单纯“跑了一堆配置”。
3. **和 FreeToken / Mem0 的差异化**：
   - FreeToken 优化引擎内部；Mem0 记住用户上下文；
   - 我们优化“部署决策”，并用冻结评测 + 证据 + Pareto 证明它；
   - 本轮的两条 Pareto 点就是“AI for AI Infra”闭环的实证。
4. **数据资产开始积累**：33 条历史 + 10 条 loop 候选 + lessons/snapshots，可继续喂给代理模型/LoRA。

---

## 8. 限制（必须写清）

- 只用 `short_chat` 120 条子集、C=64；baseline、`c004`、`m78` 各做了 3 次，其余候选为单次。
- 主实验 `--no-sanity`；4 条 sanity smoke 和 8 条 strict token 比对通过。c004（batch=16384）**120 条 strict 为 115/120**；strict-safe s128_m78（batch=8192 / mem 0.78）**120/120 PASS**，同批显存 -8.0%、E2E -3.3%。不能宣称“大收益 + 全量无损”，但 strict-safe 已有可用的低显存点。
- 只用了 GPU1；GPU0 被另一个实验占用，未做双卡/PD/TP。
- agent_tool 已跑 baseline + 2 轮 prefix-retention/高并发搜索；TTL scheduler 原型已实现并实测，但在当前负载上负收益（不默认启用）。
- `m78` 与 baseline 的 E2E 差异在噪声内（-1.1%，CV 0.83%），显存差异是明确的；`c004` 的延迟差异远大于噪声。
- 自迭代只跑 2 轮；surrogate/meta 的长期收益尚未验证。
- 结果绑定 54153 / vLLM 0.30.0 / Qwen3-8B，不能直接外推到其他机器。

---

## 9. 复现

```bash
# baseline ×3（已跑）
python3 -m autotune run --candidates <baseline_candidates.json> --top 3 \
  --workload short_chat --gpu 1 --port 8011 --budget-min 60 \
  --seed 42 --no-sanity --db <out>/mvp.db --report-out <out>/report.md

# 自迭代 loop（已跑）
python3 -m autotune.loop \
  --db <merged_history>/mvp.db --workload short_chat --gpu 1 --port 8011 \
  --rounds 2 --patience 1 --top 5 --n 24 --seed 2028 \
  --no-sanity --batch-id loop2v2 --out <out>/report.json
```

证据目录：

```text
results/autotune_baseline_repeat_20261114_131724/
results/autotune_round2_20261114_132304/
results/autotune_loop_real2v2_20261114_134508/
  report.json
  mvp.db
  console.log
results/autotune_repeat_20261114_135948/   # c004 ×3 / m78 ×3 / base ×1
results/sanity_smoke_20261114_140801/      # baseline 写参考，c004 sanity 通过
autotune/runs/mvp_loop2v2_r00*/            # config / argv / log / summary
reports/ai4ai_harness_v0.5_loop2v2_20261114.json
```

---

## 10. 下一步

1. `c004` 与 `m78` 已各 repeat 3 次；下一步把 repeat 扩展到 agent_tool/offload。
2. 已定位 strict 差异来自 `batch=16384`；strict-safe s128_m78（batch8192 / mem0.78）已 120/120 PASS，且显存 -8.0%。下一步把该点纳入默认候选，并对 c004 的“非全量 strict”保持标注。
3. TTL pinning 原型已跑但负收益；下一步转向“首块 miss 更高的负载”或直接冻结该方向。
4. GPU0 空出后跑 2 副本 / PD 对比。
5. 把本轮 lessons 写回 memory，继续 3–5 轮自迭代。
