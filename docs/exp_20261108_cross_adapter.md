# 实验 6：跨适配器一致性（接口自测 #3，传输层部分）

> 目标（计划阈值）：3 个适配器各跑 3 次，输出一致、时延变异系数 ≤3%。
> 现实约束：全机群没有 SGLang；LMCache 只在 29139（无 Qwen3-8B 权重、无外网、机器间不可直连）。
> 因此本轮先验证**适配器抽象与传输层一致性**：同一 vLLM 服务上，用两个独立实现
> （httpx 流式 vs stdlib urllib 流式）各跑 3 次，检查输出哈希与时延稳定性。

## 1. 设置

| 项 | 值 |
|---|---|
| 机器/引擎 | 29886 · 1×A100-80G · vLLM 0.16.0 |
| 服务 | `:8000`，Qwen3-8B，`max-model-len 8192`、`max-num-seqs 64`、0.85 显存比、prefix caching + chunked prefill |
| 适配器 | `httpx`（`bench/adapters/http_stream.py`）、`urllib`（`bench/adapters/http_urllib.py`） |
| 运行方式 | `bench/scripts/selftest_adapter_consistency.py`，每种适配器 ×3 次，先跑一遍完整 trace 预热 |
| 一致性判据 | 同一 `请求` 在全部 6 次运行中的输出文本 sha256 必须完全一致 |

## 2. 结果

### 2.1 串行（C=1，batch=1）：完全一致 ✅

| 指标 | httpx ×3 | urllib ×3 |
|---|---|---|
| 输出一致性 | **20/20 条 × 6 次运行，0 不一致** | 同左 |
| TTFT p50 | 25.0 / 23.8 / 23.8 ms（CV **2.34%**） | 22.3 / 22.6 / 22.6 ms（CV **0.63%**） |
| E2E p50 | 1580.7 / 1580.1 / 1580.7 ms（CV **0.02%**） | 1579.1 / 1579.5 / 1579.5 ms（CV **0.01%**） |

结论：两种传输实现语义等价，串行下逐字节一致；时延 CV 远低于 3% 阈值（TTFT 最差 2.34%）。

### 2.2 并发（C=16）：时延稳定，但输出跨运行漂移 ⚠️

| 指标 | httpx ×3 | urllib ×3 |
|---|---|---|
| 输出一致性 | **200 条 × 6 次运行：140 条不一致** | 同左 |
| TTFT p50 | 56.8 / 57.8 / 55.9 ms（CV 1.37%） | 53.3 / 53.6 / 51.9 ms（CV 1.40%） |
| E2E p50 | 1745.6 / 1750.7 / 1745.1 ms（CV 0.14%） | 1741.8 / 1735.3 / 1739.5 ms（CV 0.15%） |
| 吞吐 | 8.82 req/s | 8.85 req/s |

补充：即使服务以 `VLLM_BATCH_INVARIANT=1 --attention-backend FLASH_ATTN` 启动（vLLM 0.16 支持该模式），
**16 并发下同一请求跨运行仍会漂移**（140/200 不同）；而**同一 prompt 串行重复 5 次输出完全一致**。
说明：
- 漂移来自**批组成变化**（连续批处理下 matmul/attention 的数值路径随 batch 改变），不是适配器差异；
- vLLM 0.16 的 batch-invariant 覆盖不完整（0.30 上才有逐位一致的完整保证，见 prior_art §2.4）；
- 因此**"输出一致"这一接口阈值不能按裸文本哈希判**，必须在固定批组成（参考运行）或 batch-invariant 完整的引擎上判，否则要用容差。

## 3. 判定

| 子项 | 结果 |
|---|---|
| 适配器抽象可承载不同传输实现 | ✅（httpx / urllib 两个真实实现，同一接口） |
| 串行输出一致性 | ✅ 20/20 × 6 次 |
| 串行时延 CV ≤3% | ✅ TTFT 2.34% / 0.63%，E2E 0.02% |
| 并发输出一致性 | ⚠️ 不成立（引擎级批组成漂移，非适配器问题） |
| 3 个引擎级适配器（vLLM/LMCache/SGLang） | ☐ 阻塞：无 SGLang；LMCache 仅在 29139 且无权重/无网络 |

## 4. 对接口自测口径的修正建议（重要）

把计划里的"三个适配器各跑 3 次输出一致"细化为：

1. **输出一致性**：在**固定批组成**的参考运行下比对 token ids（或使用支持 batch-invariant 的引擎并显式开启）；否则只报"首 N token 一致率 + token 级编辑距离"，不叫"一致"。
2. **时延 CV**：同一适配器 3 次重复（本实验 0.01–2.34%），跨适配器不要求数值相同，只要求各自稳定。
3. **跨适配器比较**：比的是"同一工作负载下各适配器的吞吐/延迟量级与失败率"，不是逐字节输出。

## 5. 复现

```bash
# 服务端（29886，确定性参考模式）
VLLM_BATCH_INVARIANT=1 vllm serve $MODEL --attention-backend FLASH_ATTN ... 

# 一致性（C=1 串行；C=16 并发）
$ZGCA_VLLM_PY -m bench.scripts.selftest_adapter_consistency \
  --trace data/short_chat_20.jsonl --url http://127.0.0.1:8000 --concurrency 1 --repeat 3 \
  --out-dir results/exp_20261108_adapters_c1
```