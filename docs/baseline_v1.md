# Qwen3-8B 部署中间层基准：首周基线报告（v1.1）

> 生成时间：2026-11-08 · 引擎 vLLM 0.30.0+cu129 · 权重 Qwen3-8B（ModelScope）· 硬件 1×A100-SXM4-80GB/服务
> 方法：统一请求 JSONL → 固定并发/会话链回放 → vLLM HTTP 流式 → 只读插桩 → 统一结果 JSON；每档 3 次取中位数。
> 口径：贪心解码、temperature=0、ignore_eos=True（固定 128 输出 token）；`完成_ms` 含 decode；`首token_ms` 为 TTFT。

## 1. short_chat（高并发短对话，ShareGPT 1000 条，ISL p50=739）

| 配置 | 并发 | 请求/s | 输出 tok/s | TTFT p50/p95/p99 (ms) | E2E p50/p99 (ms) | ITL 均值/客户端 p99 (ms) | 显存峰值 (GB) | 引擎 RSS (GB) | 前缀命中率 |
|---|---|---|---|---|---|---|---|---|---|
| c128 | 128 | 13.48 | 1725 | 5586.2 / 6290.6 / 7348.0 | 9374.3 / 11193.6 | 30.0 / 459.4 | 69.3 | 6.0 | 0.0% |
| c256 | 256 | 13.42 | 1718 | 14881.5 / 15692.7 / 17013.6 | 18687.5 / 20896.7 | 30.1 / 463.1 | 69.3 | 6.0 | 0.0% |
| c64 | 64 | 13.42 | 1717 | 939.8 / 1980.1 / 2629.3 | 4758.1 / 5478.7 | 29.6 / 443.6 | 69.3 | 6.0 | 0.0% |

## 2. agent_tool（智能体工具调用，20 会话 × 3 轮，4K/8K/12K 上下文）

| 配置 | 并发 | 请求/s | 输出 tok/s | TTFT p50/p95/p99 (ms) | E2E p50/p99 (ms) | ITL 均值/客户端 p99 (ms) | 工具等待均值 (ms) | 显存峰值 (GB) | 前缀命中率 |
|---|---|---|---|---|---|---|---|---|---|
| agent_tool_c8 | 8 | 1.35 | 172.8 | 58.5 / 84.7 / 97.2 | 1746.9 / 2105.1 | 13.3 / 15.3 | 3000 | 69.3 | 99.3% |

注：agent_tool 的墙钟吞吐包含工具等待，不能与 short_chat 直接比较；关键指标是单请求 TTFT / E2E / ITL 与恢复后的前缀命中率。

## 3. 冻结 manifest 摘要

| 项 | 值 |
|---|---|
| 仓库提交 | 1bcfcd2 |
| vLLM | 0.30.0+cu129 |
| torch | 2.13.0+cu129 |
| GPU | NVIDIA A100-SXM4-80GB, 81920 MiB / NVIDIA A100-SXM4-80GB, 81920 MiB |
| 模型 config sha256 | f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30 |
| 数据文件数 | 5 |
| 代码文件数 | 13 |
| 服务进程数 | 2 |

## 4. 结论与解读（首周基线，v1.1 更正版）

> **v1.1（2026-11-08）更正说明**：v1 报告的 agent_tool 数字（0.79 req/s、TTFT 119ms、E2E p99 6.2s、ITL 41ms）是**被 `VLLM_BATCH_INVARIANT=1` 污染**的结果——当时 8001 服务由 `serve_agent_tool.sh` 启动，而该脚本 source 的 `env_54153.sh` 误带了这个"确定性参考模式"变量。11-08 复现时定位并修复，agent_tool 的真实性能约为此前的 **2 倍**。short_chat 的 8000 服务当时是手工启动（无该变量），因此 v1 的 short_chat 数字有效，复现误差 <1%。详见 §4.7。

### 4.1 三条主要发现

1. **单卡 A100-80G 在 Qwen3-8B 上已经饱和在 ~1,720 输出 tok/s / 13.4 请求/s**：把并发从 64 提到 256，吞吐几乎不变（1717→1718 tok/s），代价全压在排队上——TTFT p50 从 0.94s → 5.59s → 14.88s，E2E p50 从 4.76s → 9.37s → 18.69s。也就是说：**"高并发短对话"的瓶颈是引擎计算本身，不是入口调度**；中间层优化（KV 缓存、调度、批组成）要盯的是同等吞吐下的 TTFT/尾延迟，而不是继续堆并发。
2. **长上下文对 decode 的影响比最初以为的小**：740 token 短 prompt 单请求 ITL ≈ 11ms，4K–12K 上下文的 agent_tool 平均 ITL ≈ 13.3ms（**只慢约 20%**，不是 v1 误报的 4 倍）。agent_tool 的 E2E p50 1.75s 主要由"长 prefill + 128 token decode + 排队"共同决定，而非逐 token 显著变慢——这意味着**KV 下沉/多级缓存的收益点更偏向 prefill 复用与显存容量，而不是 decode 带宽**。
3. **精确前缀复用在多轮工具调用里命中 99.3%**（`prefix_cache_hits / queries = 316,352 / 318,648`），热缓存下 TTFT p50 仅 **58.5ms**；短对话没有共享前缀，命中率 0%，符合预期。两类负载对中间层的压力点确实不同。

### 4.2 关键数字（单卡 A100-80G，vLLM 0.30.0，BF16，贪心，固定 128 输出 token）

| 场景 | 吞吐 | TTFT p50 | E2E p99 | 显存峰值 | KV 池 | 前缀命中 |
|---|---|---|---|---|---|---|
| short_chat C=64 | 13.42 req/s · 1,717 tok/s | 0.94 s | 5.48 s | 69.3 GB | 50.4 GiB（8K 下并发 45.2×） | 0% |
| short_chat C=128 | 13.48 req/s · 1,725 tok/s | 5.59 s | 11.19 s | 69.3 GB | 同上 | 0% |
| short_chat C=256 | 13.42 req/s · 1,718 tok/s | 14.88 s | 20.90 s | 69.3 GB | 同上 | 0% |
| agent_tool C=8 | 1.35 req/s · 172.8 tok/s（含工具等待） | **0.059 s** | **2.11 s** | 69.3 GB | 50.5 GiB（32K 下并发 11.2×） | **99.3%** |

> agent_tool 的墙钟吞吐包含 2/4/8s 的工具等待，不可与 short_chat 直接比；它的价值在 TTFT/E2E/前缀命中与"等待后恢复"的语义。单请求 ITL 均值 13.3ms、客户端 p99 15.3ms。

### 4.3 需要复核/不能过度解读的地方

- **ITL 客户端 p99（short_chat ~450ms）明显大于均值（~30ms）**：这是 chunked prefill 抢占 + SSE 客户端合并 chunk 的共同结果。本周只报均值，p99 标注为客户端观测值；下周用引擎侧 token 级时间戳复核。
- **冷/暖缓存差异**：agent_tool 的 58.5ms TTFT 是**热缓存**（正式计时前跑过一遍整条 trace）。冷首轮 TTFT 在 v1 中被污染数据误导（918ms），需要单独测一次干净的冷启动 TTFT。
- **v1 的 agent_tool 与"12K 上下文"结论已作废**，以本版为准（原因见 §4.7）。
- **base 权重**：模型是 Qwen3-8B 标准版，默认会吐 `think`；基线在请求侧固定 `enable_thinking=false`，但语义质量未评估（时延/显存结论不受影响）。

### 4.4 限制

1. 每档 3 次重复，且三次运行共享同一服务进程（前缀缓存与编译缓存已热）。
2. 未做"关 prefix caching""换 block-size""KV offload/LMCache"对照——这是下周的中间层优化实验，不是基线本身。
3. 未压到 KV 驱逐/抢占：8K 上下文 × 256 并发仍在 366K–370K token 池内，没有触发 preemption；要观察驱逐代价需要长上下文压力测试（用 8001 的 32K 服务）。
4. agent_tool 是**固定轨迹合成负载**（工具调用与返回预写死），不是真 τ-bench 轨迹；接真实轨迹前不能对外称"智能体负载基线"。

### 4.5 下一步（下周）

1. **细扫 C 与批参数**：32/48/64 找吞吐拐点；`max-num-batched-tokens` 4096/8192/16384 对 TTFT/ITL 的影响。
2. **开/关 prefix caching 对照**：显式 `--no-enable-prefix-caching`，量化多轮场景收益。
3. **冷启动 TTFT**：清空前缀缓存后测首轮，补上 v1 被污染的那一项。
4. **KV 压力**：用 32K 服务灌长上下文，观察驱逐/抢占与恢复代价。
5. **接中间层**：vLLM 原生 KV offload / LMCache，先建"下沉/取回"无损基线。
6. **接真实轨迹**：τ-bench / SWE-bench 采样替换合成 agent_tool，并补 lossless 校验（`VLLM_BATCH_INVARIANT=1` 只用于参考输出，不用于计时）。

### 4.6 复现

```bash
# 数据（仓库 data/ 下有同份拷贝；服务器上是权威副本）
# 基线（54153，服务脚本已修掉 VLLM_BATCH_INVARIANT）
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
  --out $ZGCA_ROOT/results/manifest_20261108.json --repo-commit <sha>
```

### 4.7 2026-11-08 复现记录与更正

| 项 | v1（11-07） | 复测（11-08，修复后） | 判断 |
|---|---|---|---|
| short_chat C=64 | 13.45 req/s · 1,721 tok/s · TTFT 0.94s | 13.42 req/s · 1,717 tok/s · TTFT 0.94s | ✅ 一致（<0.5%） |
| short_chat C=128 | 13.45 · 1,722 · 5.60s | 13.48 · 1,725 · 5.59s | ✅ 一致 |
| short_chat C=256 | 13.45 · 1,722 · 14.83s | 13.42 · 1,718 · 14.88s | ✅ 一致 |
| agent_tool C=8 | 0.79 · 100.7 · TTFT 119ms · E2E p99 6.20s | **1.35 · 172.8 · 58.5ms · 2.11s** | ⚠️ v1 偏慢约 2×，已更正 |
| 12K 上下文单请求 ITL | 41–46ms（v1 报"慢 4×"） | **13.3ms（只慢约 20%）** | ⚠️ v1 结论作废 |

**根因**：`VLLM_BATCH_INVARIANT=1` 会让 vLLM 走 `batch_invariant.py` 的 persistent matmul（确定性 kernel，禁止 split-K 等优化），实测单请求 ITL 从 11ms 变成 34ms。11-07 的 8001 服务由 `serve_agent_tool.sh` 启动，而该脚本 source 的 `env_54153.sh` 误 export 了这个变量；8000 服务是手工启动的，所以 short_chat 未受影响。

**已修**：`bench/scripts/env_54153.sh` 删除该 export，改为注释说明"仅用于生成参考输出"；同时删掉了服务器上重复的旧脚本目录 `code/scripts/`（此前只同步 `code/bench/scripts/` 导致改动不生效）。

**污染实验**：为验证影响，11-08 曾用带该变量的服务测到 8.4 req/s（应为 13.4）、单请求 ITL 34ms（应为 11ms）；另外同机其他项目的 keep-alive 占位程序（`llm_benchmark/idle_gpu.py`，无限 matmul）会让 20 请求 C=8 从 1.5 rps 掉到 0.82 rps——测量前必须检查这两项。


## 4. 结论与解读（首周基线，v1.1 更正版）

> **v1.1（2026-11-08）更正说明**：v1 报告的 agent_tool 数字（0.79 req/s、TTFT 119ms、E2E p99 6.2s、ITL 41ms）是**被 `VLLM_BATCH_INVARIANT=1` 污染**的结果——当时 8001 服务由 `serve_agent_tool.sh` 启动，而该脚本 source 的 `env_54153.sh` 误带了这个"确定性参考模式"变量。11-08 复现时定位并修复，agent_tool 的真实性能约为此前的 **2 倍**。short_chat 的 8000 服务当时是手工启动（无该变量），因此 v1 的 short_chat 数字有效，复现误差 <1%。详见 §4.7。

### 4.1 三条主要发现

1. **单卡 A100-80G 在 Qwen3-8B 上已经饱和在 ~1,720 输出 tok/s / 13.4 请求/s**：把并发从 64 提到 256，吞吐几乎不变（1717→1718 tok/s），代价全压在排队上——TTFT p50 从 0.94s → 5.59s → 14.88s，E2E p50 从 4.76s → 9.37s → 18.69s。也就是说：**"高并发短对话"的瓶颈是引擎计算本身，不是入口调度**；中间层优化（KV 缓存、调度、批组成）要盯的是同等吞吐下的 TTFT/尾延迟，而不是继续堆并发。
2. **长上下文对 decode 的影响比最初以为的小**：740 token 短 prompt 单请求 ITL ≈ 11ms，4K–12K 上下文的 agent_tool 平均 ITL ≈ 13.3ms（**只慢约 20%**，不是 v1 误报的 4 倍）。agent_tool 的 E2E p50 1.75s 主要由"长 prefill + 128 token decode + 排队"共同决定，而非逐 token 显著变慢——这意味着**KV 下沉/多级缓存的收益点更偏向 prefill 复用与显存容量，而不是 decode 带宽**。
3. **精确前缀复用在多轮工具调用里命中 99.3%**（`prefix_cache_hits / queries = 316,352 / 318,648`），热缓存下 TTFT p50 仅 **58.5ms**；短对话没有共享前缀，命中率 0%，符合预期。两类负载对中间层的压力点确实不同。

### 4.2 关键数字（单卡 A100-80G，vLLM 0.30.0，BF16，贪心，固定 128 输出 token）

| 场景 | 吞吐 | TTFT p50 | E2E p99 | 显存峰值 | KV 池 | 前缀命中 |
|---|---|---|---|---|---|---|
| short_chat C=64 | 13.42 req/s · 1,717 tok/s | 0.94 s | 5.48 s | 69.3 GB | 50.4 GiB（8K 下并发 45.2×） | 0% |
| short_chat C=128 | 13.48 req/s · 1,725 tok/s | 5.59 s | 11.19 s | 69.3 GB | 同上 | 0% |
| short_chat C=256 | 13.42 req/s · 1,718 tok/s | 14.88 s | 20.90 s | 69.3 GB | 同上 | 0% |
| agent_tool C=8 | 1.35 req/s · 172.8 tok/s（含工具等待） | **0.059 s** | **2.11 s** | 69.3 GB | 50.5 GiB（32K 下并发 11.2×） | **99.3%** |

> agent_tool 的墙钟吞吐包含 2/4/8s 的工具等待，不可与 short_chat 直接比；它的价值在 TTFT/E2E/前缀命中与"等待后恢复"的语义。单请求 ITL 均值 13.3ms、客户端 p99 15.3ms。

### 4.3 需要复核/不能过度解读的地方

- **ITL 客户端 p99（short_chat ~450ms）明显大于均值（~30ms）**：这是 chunked prefill 抢占 + SSE 客户端合并 chunk 的共同结果。本周只报均值，p99 标注为客户端观测值；下周用引擎侧 token 级时间戳复核。
- **冷/暖缓存差异**：agent_tool 的 58.5ms TTFT 是**热缓存**（正式计时前跑过一遍整条 trace）。冷首轮 TTFT 在 v1 中被污染数据误导（918ms），需要单独测一次干净的冷启动 TTFT。
- **v1 的 agent_tool 与"12K 上下文"结论已作废**，以本版为准（原因见 §4.7）。
- **base 权重**：模型是 Qwen3-8B 标准版，默认会吐 `think`；基线在请求侧固定 `enable_thinking=false`，但语义质量未评估（时延/显存结论不受影响）。

### 4.4 限制

1. 每档 3 次重复，且三次运行共享同一服务进程（前缀缓存与编译缓存已热）。
2. 未做"关 prefix caching""换 block-size""KV offload/LMCache"对照——这是下周的中间层优化实验，不是基线本身。
3. 未压到 KV 驱逐/抢占：8K 上下文 × 256 并发仍在 366K–370K token 池内，没有触发 preemption；要观察驱逐代价需要长上下文压力测试（用 8001 的 32K 服务）。
4. agent_tool 是**固定轨迹合成负载**（工具调用与返回预写死），不是真 τ-bench 轨迹；接真实轨迹前不能对外称"智能体负载基线"。

### 4.5 下一步（下周）

1. **细扫 C 与批参数**：32/48/64 找吞吐拐点；`max-num-batched-tokens` 4096/8192/16384 对 TTFT/ITL 的影响。
2. **开/关 prefix caching 对照**：显式 `--no-enable-prefix-caching`，量化多轮场景收益。
3. **冷启动 TTFT**：清空前缀缓存后测首轮，补上 v1 被污染的那一项。
4. **KV 压力**：用 32K 服务灌长上下文，观察驱逐/抢占与恢复代价。
5. **接中间层**：vLLM 原生 KV offload / LMCache，先建"下沉/取回"无损基线。
6. **接真实轨迹**：τ-bench / SWE-bench 采样替换合成 agent_tool，并补 lossless 校验（`VLLM_BATCH_INVARIANT=1` 只用于参考输出，不用于计时）。

### 4.6 复现

```bash
# 数据（仓库 data/ 下有同份拷贝；服务器上是权威副本）
# 基线（54153，服务脚本已修掉 VLLM_BATCH_INVARIANT）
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
  --out $ZGCA_ROOT/results/manifest_20261108.json --repo-commit <sha>
```

### 4.7 2026-11-08 复现记录与更正

| 项 | v1（11-07） | 复测（11-08，修复后） | 判断 |
|---|---|---|---|
| short_chat C=64 | 13.45 req/s · 1,721 tok/s · TTFT 0.94s | 13.42 req/s · 1,717 tok/s · TTFT 0.94s | ✅ 一致（<0.5%） |
| short_chat C=128 | 13.45 · 1,722 · 5.60s | 13.48 · 1,725 · 5.59s | ✅ 一致 |
| short_chat C=256 | 13.45 · 1,722 · 14.83s | 13.42 · 1,718 · 14.88s | ✅ 一致 |
| agent_tool C=8 | 0.79 · 100.7 · TTFT 119ms · E2E p99 6.20s | **1.35 · 172.8 · 58.5ms · 2.11s** | ⚠️ v1 偏慢约 2×，已更正 |
| 12K 上下文单请求 ITL | 41–46ms（v1 报"慢 4×"） | **13.3ms（只慢约 20%）** | ⚠️ v1 结论作废 |

**根因**：`VLLM_BATCH_INVARIANT=1` 会让 vLLM 走 `batch_invariant.py` 的 persistent matmul（确定性 kernel，禁止 split-K 等优化），实测单请求 ITL 从 11ms 变成 34ms。11-07 的 8001 服务由 `serve_agent_tool.sh` 启动，而该脚本 source 的 `env_54153.sh` 误 export 了这个变量；8000 服务是手工启动的，所以 short_chat 未受影响。

**已修**：`bench/scripts/env_54153.sh` 删除该 export，改为注释说明"仅用于生成参考输出"；同时删掉了服务器上重复的旧脚本目录 `code/scripts/`（此前只同步 `code/bench/scripts/` 导致改动不生效）。

**污染实验**：为验证影响，11-08 曾用带该变量的服务测到 8.4 req/s（应为 13.4）、单请求 ITL 34ms（应为 11ms）；另外同机其他项目的 keep-alive 占位程序（`llm_benchmark/idle_gpu.py`，无限 matmul）会让 20 请求 C=8 从 1.5 rps 掉到 0.82 rps——测量前必须检查这两项。

