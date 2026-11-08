# Qwen3-8B 部署中间层基准：首周基线报告（v1）

> 生成时间：2026-11-07 · 引擎 vLLM 0.30.0+cu129 · 权重 Qwen3-8B（ModelScope）· 硬件 1×A100-SXM4-80GB/服务
> 方法：统一请求 JSONL → 固定并发/会话链回放 → vLLM HTTP 流式 → 只读插桩 → 统一结果 JSON；每档 3 次取中位数。
> 口径：贪心解码、temperature=0、ignore_eos=True（固定 128 输出 token）；`完成_ms` 含 decode；`首token_ms` 为 TTFT。

## 1. short_chat（高并发短对话，ShareGPT 1000 条，ISL p50=739）

| 配置 | 并发 | 请求/s | 输出 tok/s | TTFT p50/p95/p99 (ms) | E2E p50/p99 (ms) | ITL 均值/客户端 p99 (ms) | 显存峰值 (GB) | 引擎 RSS (GB) | 前缀命中率 |
|---|---|---|---|---|---|---|---|---|---|
| c128 | 128 | 13.46 | 1723 | 5596.9 / 6197.9 / 7408.1 | 9387.6 / 11235.1 | 30.1 / 468.2 | 69.0 | 6.3 | 0.0% |
| c256 | 256 | 13.45 | 1722 | 14828.1 / 15608.4 / 16991.6 | 18660.2 / 20807.2 | 30.0 / 466.4 | 69.0 | 6.3 | 0.0% |
| c64 | 64 | 13.45 | 1721 | 938.9 / 1978.1 / 2685.5 | 4746.2 / 5470.0 | 29.7 / 440.2 | 69.0 | 6.3 | 0.0% |

## 2. agent_tool（智能体工具调用，20 会话 × 3 轮，4K/8K/12K 上下文）

| 配置 | 并发 | 请求/s | 输出 tok/s | TTFT p50/p95/p99 (ms) | E2E p50/p99 (ms) | ITL 均值/客户端 p99 (ms) | 工具等待均值 (ms) | 显存峰值 (GB) | 前缀命中率 |
|---|---|---|---|---|---|---|---|---|---|
| agent_tool_c8 | 8 | 0.79 | 100.7 | 119.3 / 152.6 / 164.6 | 5338.0 / 6196.5 | 41.0 / 43.7 | 3000 | 68.3 | 99.3% |

注：agent_tool 的墙钟吞吐包含工具等待，不能与 short_chat 直接比较；关键指标是单请求 TTFT / E2E / ITL 与恢复后的前缀命中率。

## 3. 冻结 manifest 摘要

| 项 | 值 |
|---|---|
| 仓库提交 | 7837904 |
| vLLM | 0.30.0+cu129 |
| torch | 2.13.0+cu129 |
| GPU | NVIDIA A100-SXM4-80GB, 81920 MiB / NVIDIA A100-SXM4-80GB, 81920 MiB |
| 模型 config sha256 | f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30 |
| 数据文件数 | 5 |
| 代码文件数 | 14 |
| 服务进程数 | 2 |

## 4. 结论与解读（首周基线）

### 4.1 三条主要发现

1. **单卡 A100-80G 在 Qwen3-8B 上已经饱和在 ~1,720 输出 tok/s / 13.4 请求/s**：把并发从 64 提到 256，吞吐几乎不变（1721→1722 tok/s），代价全压在排队上——TTFT p50 从 0.94s → 5.6s → 14.8s，E2E p50 从 4.7s → 9.4s → 18.7s。也就是说：**"高并发短对话"的瓶颈是引擎计算本身，不是入口调度**；中间层优化（KV 缓存、调度、批组成）要盯的是同等吞吐下的 TTFT/尾延迟，而不是继续堆并发。
2. **长上下文把 decode 成本放大约 4 倍**：740 token 短 prompt 单请求 ITL ≈ 11ms（≈90 tok/s），12K 上下文单请求 ITL ≈ 41–46ms（≈22–24 tok/s）。agent_tool 的 E2E p50 5.3s 几乎全由 decode 决定（TTFT 只占 0.12s）。这正是"KV 下沉/多级缓存"值得做的位置：长上下文请求的 decode 受 attention 与 KV 读取支配。
3. **精确前缀复用在多轮工具调用里命中 99.3%**：agent_tool 三轮共享前缀，引擎侧 `prefix_cache_hits/queries ≈ 99.3%`；TTFT 从冷缓存首轮的 ~918ms 降到 ~119ms（≈7.7×）。短对话没有共享前缀，命中率 0%，符合预期——两类负载对中间层的压力点确实不同。

### 4.2 关键数字（单卡 A100-80G，vLLM 0.30.0，BF16，贪心，固定 128 输出 token）

| 场景 | 吞吐 | TTFT p50 | E2E p99 | 显存峰值 | KV 池 | 前缀命中 |
|---|---|---|---|---|---|---|
| short_chat C=64 | 13.45 req/s · 1,721 tok/s | 0.94 s | 5.47 s | 69.0 GB | 50.38 GiB (366,832 token, 8K 下并发 44.8×) | 0% |
| short_chat C=128 | 13.45 req/s · 1,722 tok/s | 5.60 s | 11.24 s | 69.0 GB | 同上 | 0% |
| short_chat C=256 | 13.45 req/s · 1,722 tok/s | 14.83 s | 20.81 s | 69.0 GB | 同上 | 0% |
| agent_tool C=8 | 0.79 req/s · 100.7 tok/s（含工具等待） | 0.12 s | 6.20 s | 68.3 GB | 50.51 GiB (367,808 token, 32K 下并发 11.2×) | 99.3% |

> agent_tool 的墙钟吞吐包含 2/4/8s 的工具等待，不可与 short_chat 直接比；它的价值在 TTFT/E2E/前缀命中与"等待后恢复"的语义。

### 4.3 需要复核/不能过度解读的地方

- **ITL 客户端 p99（~440ms）明显大于均值（~30ms）**：这是 chunked prefill 抢占 + SSE 客户端合并 chunk 的共同结果，不能当成单请求逐 token 延迟的真相。下一步要么在引擎侧（`--enable-per-request-metrics`）取 token 级时间戳，要么把 ITL 的 p99 改到"每 token 间隔"直方图上统计。**本周只报均值，p99 标注为客户端观测值。**
- **首轮与后续轮的差异**：agent_tool 冷缓存首轮 TTFT p50 918ms、后续 119ms；short_chat 每个并发档的第 1 次运行 TTFT 也偏高（如 C=64 run0 1.32s vs run1/2 0.93s）。已加"整条 trace 预热一遍"再计时的机制，但**首跑仍建议丢弃**。
- **吞吐 1,720 tok/s 不能与 29886 上的历史数字直接比**：那台是 vLLM 0.16.0 + 740 token prompt + 32 并发的一次性快速测试（1,923 tok/s），版本、prompt 长度、并发都不同。
- **base 权重**：模型是 Qwen3-8B 标准版，默认会吐 `think`；本文基线在请求侧固定 `enable_thinking=false`，但语义质量未评估（时延/显存结论不受影响）。

### 4.4 限制

1. 每档只有 3 次重复，且三次运行共享同一服务进程（前缀缓存与编译缓存已热）。
2. 未做"关 prefix caching""换 block-size""KV offload/LMCache"对照——这是下周的中间层优化实验，不是基线本身。
3. 未压到 KV 驱逐/抢占：8K 上下文 × 256 并发仍在 366,832 token 池内，没有触发 preemption；要观察驱逐代价需要长上下文压力测试（用 8001 的 32K 服务）。
4. agent_tool 是**固定轨迹合成负载**（工具调用与返回预写死），不是真 τ-bench 轨迹；下周接真实轨迹前，不能对外称"智能体负载基线"。

### 4.5 下一步（下周）

1. **细扫 C 与批参数**：32/48/64 找吞吐拐点；`max-num-batched-tokens` 4096/8192/16384 对 TTFT/ITL 的影响。
2. **开/关 prefix caching 对照**：显式 `--no-enable-prefix-caching`，量化多轮场景收益（预期命中率差值 × TTFT）。
3. **KV 压力**：用 32K 服务灌长上下文，观察驱逐/抢占与恢复代价。
4. **接中间层**：vLLM 原生 KV offload / LMCache（29139 或 54153 上），先建"下沉/取回"无损基线。
5. **接真实轨迹**：τ-bench / SWE-bench 采样替换合成 agent_tool，并补 lossless 校验（`VLLM_BATCH_INVARIANT=1` 参考输出）。

### 4.6 复现

```bash
# 数据（仓库 data/ 下有同份拷贝；服务器上是权威副本）
# 基线（54153）
source bench/scripts/env_54153.sh
cd $ZGCA_ROOT/code
$ZGCA_VLLM_PY -m bench.scripts.run_baseline --trace $ZGCA_ROOT/data/short_chat_1000.jsonl \
  --mode closed --concurrency 64 --repeat 3 --label short_chat_c64 \
  --out-dir $ZGCA_ROOT/results/short_chat --url http://127.0.0.1:8000
$ZGCA_VLLM_PY -m bench.scripts.run_baseline --trace $ZGCA_ROOT/data/agent_tool_20x3.jsonl \
  --mode session --concurrency 8 --repeat 3 --label agent_tool_c8 \
  --out-dir $ZGCA_ROOT/results/agent_tool --url http://127.0.0.1:8001
# 冻结
env ZGCA_VLLM_BIN=$ZGCA_VLLM_BIN ZGCA_VLLM_PY=$ZGCA_VLLM_PY \
  $ZGCA_VLLM_PY -m bench.scripts.freeze_manifest --root $ZGCA_ROOT \
  --out $ZGCA_ROOT/results/manifest_20261107.json --repo-commit <sha>
```

## 4. 结论与解读（首周基线）

### 4.1 三条主要发现

1. **单卡 A100-80G 在 Qwen3-8B 上已经饱和在 ~1,720 输出 tok/s / 13.4 请求/s**：把并发从 64 提到 256，吞吐几乎不变（1721→1722 tok/s），代价全压在排队上——TTFT p50 从 0.94s → 5.6s → 14.8s，E2E p50 从 4.7s → 9.4s → 18.7s。也就是说：**"高并发短对话"的瓶颈是引擎计算本身，不是入口调度**；中间层优化（KV 缓存、调度、批组成）要盯的是同等吞吐下的 TTFT/尾延迟，而不是继续堆并发。
2. **长上下文把 decode 成本放大约 4 倍**：740 token 短 prompt 单请求 ITL ≈ 11ms（≈90 tok/s），12K 上下文单请求 ITL ≈ 41–46ms（≈22–24 tok/s）。agent_tool 的 E2E p50 5.3s 几乎全由 decode 决定（TTFT 只占 0.12s）。这正是"KV 下沉/多级缓存"值得做的位置：长上下文请求的 decode 受 attention 与 KV 读取支配。
3. **精确前缀复用在多轮工具调用里命中 99.3%**：agent_tool 三轮共享前缀，引擎侧 `prefix_cache_hits/queries ≈ 99.3%`；TTFT 从冷缓存首轮的 ~918ms 降到 ~119ms（≈7.7×）。短对话没有共享前缀，命中率 0%，符合预期——两类负载对中间层的压力点确实不同。

### 4.2 关键数字（单卡 A100-80G，vLLM 0.30.0，BF16，贪心，固定 128 输出 token）

| 场景 | 吞吐 | TTFT p50 | E2E p99 | 显存峰值 | KV 池 | 前缀命中 |
|---|---|---|---|---|---|---|
| short_chat C=64 | 13.45 req/s · 1,721 tok/s | 0.94 s | 5.47 s | 69.0 GB | 50.38 GiB (366,832 token, 8K 下并发 44.8×) | 0% |
| short_chat C=128 | 13.45 req/s · 1,722 tok/s | 5.60 s | 11.24 s | 69.0 GB | 同上 | 0% |
| short_chat C=256 | 13.45 req/s · 1,722 tok/s | 14.83 s | 20.81 s | 69.0 GB | 同上 | 0% |
| agent_tool C=8 | 0.79 req/s · 100.7 tok/s（含工具等待） | 0.12 s | 6.20 s | 68.3 GB | 50.51 GiB (367,808 token, 32K 下并发 11.2×) | 99.3% |

> agent_tool 的墙钟吞吐包含 2/4/8s 的工具等待，不可与 short_chat 直接比；它的价值在 TTFT/E2E/前缀命中与"等待后恢复"的语义。

### 4.3 需要复核/不能过度解读的地方

- **ITL 客户端 p99（~440ms）明显大于均值（~30ms）**：这是 chunked prefill 抢占 + SSE 客户端合并 chunk 的共同结果，不能当成单请求逐 token 延迟的真相。下一步要么在引擎侧（`--enable-per-request-metrics`）取 token 级时间戳，要么把 ITL 的 p99 改到"每 token 间隔"直方图上统计。**本周只报均值，p99 标注为客户端观测值。**
- **首轮与后续轮的差异**：agent_tool 冷缓存首轮 TTFT p50 918ms、后续 119ms；short_chat 每个并发档的第 1 次运行 TTFT 也偏高（如 C=64 run0 1.32s vs run1/2 0.93s）。已加"整条 trace 预热一遍"再计时的机制，但**首跑仍建议丢弃**。
- **吞吐 1,720 tok/s 不能与 29886 上的历史数字直接比**：那台是 vLLM 0.16.0 + 740 token prompt + 32 并发的一次性快速测试（1,923 tok/s），版本、prompt 长度、并发都不同。
- **base 权重**：模型是 Qwen3-8B 标准版，默认会吐 `think`；本文基线在请求侧固定 `enable_thinking=false`，但语义质量未评估（时延/显存结论不受影响）。

### 4.4 限制

1. 每档只有 3 次重复，且三次运行共享同一服务进程（前缀缓存与编译缓存已热）。
2. 未做"关 prefix caching""换 block-size""KV offload/LMCache"对照——这是下周的中间层优化实验，不是基线本身。
3. 未压到 KV 驱逐/抢占：8K 上下文 × 256 并发仍在 366,832 token 池内，没有触发 preemption；要观察驱逐代价需要长上下文压力测试（用 8001 的 32K 服务）。
4. agent_tool 是**固定轨迹合成负载**（工具调用与返回预写死），不是真 τ-bench 轨迹；下周接真实轨迹前，不能对外称"智能体负载基线"。

### 4.5 下一步（下周）

1. **细扫 C 与批参数**：32/48/64 找吞吐拐点；`max-num-batched-tokens` 4096/8192/16384 对 TTFT/ITL 的影响。
2. **开/关 prefix caching 对照**：显式 `--no-enable-prefix-caching`，量化多轮场景收益（预期命中率差值 × TTFT）。
3. **KV 压力**：用 32K 服务灌长上下文，观察驱逐/抢占与恢复代价。
4. **接中间层**：vLLM 原生 KV offload / LMCache（29139 或 54153 上），先建"下沉/取回"无损基线。
5. **接真实轨迹**：τ-bench / SWE-bench 采样替换合成 agent_tool，并补 lossless 校验（`VLLM_BATCH_INVARIANT=1` 参考输出）。

### 4.6 复现

```bash
# 数据（仓库 data/ 下有同份拷贝；服务器上是权威副本）
# 基线（54153）
source bench/scripts/env_54153.sh
cd $ZGCA_ROOT/code
$ZGCA_VLLM_PY -m bench.scripts.run_baseline --trace $ZGCA_ROOT/data/short_chat_1000.jsonl \
  --mode closed --concurrency 64 --repeat 3 --label short_chat_c64 \
  --out-dir $ZGCA_ROOT/results/short_chat --url http://127.0.0.1:8000
$ZGCA_VLLM_PY -m bench.scripts.run_baseline --trace $ZGCA_ROOT/data/agent_tool_20x3.jsonl \
  --mode session --concurrency 8 --repeat 3 --label agent_tool_c8 \
  --out-dir $ZGCA_ROOT/results/agent_tool --url http://127.0.0.1:8001
# 冻结
env ZGCA_VLLM_BIN=$ZGCA_VLLM_BIN ZGCA_VLLM_PY=$ZGCA_VLLM_PY \
  $ZGCA_VLLM_PY -m bench.scripts.freeze_manifest --root $ZGCA_ROOT \
  --out $ZGCA_ROOT/results/manifest_20261107.json --repo-commit <sha>
```
