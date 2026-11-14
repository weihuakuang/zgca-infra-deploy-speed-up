# 单卡实验 · long_context 覆盖（strict-safe m78 跨负载验证）

> 日期：2026-11-14  
> 机器：54153 · GPU1 · Qwen3-8B · vLLM 0.30.0+cu129  
> 负载：`long_context`（SWE-bench Verified 长 issue `swe_issue_long_10.jsonl`，10 条，closed-loop，C=10，max_tokens=128，max_model_len=32768）  
> 批次：`autotune_longctx_20261114_172705`，全部候选同一批次跑，对照同批 base

---

## 1. 动机

`short_chat` 上已确认 `block16/seqs128/batch8192/mem0.78`（下称 **m78**）是 strict-safe 点（120/120 + 显存 -8%）。
但 short_chat 的 prompt 很短，不能代表长输入。必须验证 m78 在长上下文下**不退化**，才能把它放进默认候选。

同时测一个 agent_tool 形状（`block64/seqs24/mem0.88`，下称 **s24m88**）作为“高并发”对照。

---

## 2. 结果（同批对照）

| 候选 | 配置 (block/seqs/batch/mem) | 吞吐 (rps) | TTFT p99 (ms) | E2E p99 (ms) | 显存 (GB) |
|---|---|---|---|---|---|
| base | 16/64/8192/0.85 | 2.38 | 2249.7 | 4190.7 | 68.43 |
| **m78 ×2** | **16/128/8192/0.78** | **2.38 ± 0.01** | **2255.5 ± 7.2** | **4187.9 ± 7.3** | **63.19 ± 0.27** |
| s24m88 ×2 | 64/24/8192/0.88 | 2.40 ± 0.00 | 2241.8 ± 7.2 | 4163.8 ± 7.1 | 71.47 ± 0.09 |

相对同批 base：

| 候选 | Δ吞吐 | ΔTTFT p99 | ΔE2E p99 | Δ显存 |
|---|---|---|---|---|
| **m78** | +0.2% | +0.3% | **-0.1%** | **-7.7%** |
| s24m88 | +0.8% | -0.3% | -0.6% | +4.4% |

---

## 3. 结论

1. **m78 在 long_context 上不退化**：E2E -0.1%、吞吐 +0.2%（都在噪声内），显存 **-7.7%**。
   这与 short_chat 上 -8.0% 的显存收益一致 —— 收益来自 KV pool 容量上限（`gpu_memory_utilization`），
   与输入长度无关，因此跨负载可迁移。
2. **s24m88 在长上下文上没有优势**：E2E -0.6% 属噪声，显存反而 +4.4%。
   它的收益来自 agent_tool 的**前缀复用 + 高并发**，长上下文无共享前缀，收益消失。
   → 不要把 agent_tool 的最优配置直接套到 long_context。
3. **long_context 的 baseline 噪声底比 short_chat 大**（10 条请求，单条 -100ms 就能造成 2% 抖动），
   因此本批只用于“不退化”判定，不用于宣称加速。
4. **默认候选更新**：`short_chat_strict_safe_m78` 现在有 short_chat（120/120 strict、-8.0% 显存）
   与 long_context（-7.7% 显存、E2E 持平）双负载证据，可作为 strict-safe 默认。
   见 `autotune/presets.py`。

---

## 4. 证据

```text
reports/ai4ai_harness_v0.5_long_context_20261114.json   # 5 个候选的汇总指标
reports/ai4ai_harness_v0.5_long_context_20261114.md     # autotune run 原始报告
远端批次: results/autotune_longctx_20261114_172705/
远端 runs: autotune/runs/mvp_lc_{base,s128m78_0,s128m78_1,s24m88_0,s24m88_1}
```

---

## 5. 局限

- 只有 10 条请求，无法给 p99 置信区间；本批结论只用于“不退化”筛选。
- 未做 strict token 比对（long_context 的 greedy 配置是 `max_tokens=128`，跑 strict 成本 ~2×，
  且 strict runner 目前只支持 short_chat 子集口径）。
- m78 的显存收益是“峰值占用更低”，不是“同样并发下更快”。
