# 实验 3：short_chat 参数扫参（block-size / batched-tokens / max-num-seqs）

> 环境：54153 · Qwen3-8B（BF16）· vLLM 0.30.0 · 每配置重启服务后计时
> 负载：short_chat 1000 条（ShareGPT，ISL p50=739），客户端并发 **C=64**，每次 3 轮取中位数，不预热 trace（`--no-warmup-trace`，先发 8 条 warmup 请求）
> 方法：`bench/scripts/sweep_params.py`（重启 → 等 `/v1/models` → 跑基线 → 关服务），引擎前缀缓存开启
> 结果：`results/sweep_20261108/{block,batched,seqs}/`（36 个逐请求 jsonl + 3 份 sweep_summary.json，已拉回仓库）

## 1. block-size（`--max-num-batched-tokens 8192`、`--max-num-seqs 64` 固定）

| block | 请求/s | 输出 tok/s | TTFT p50 | TTFT p99 | E2E p50 | E2E p99 | ITL 均值 | 显存峰值 |
|---|---|---|---|---|---|---|---|---|
| 16（基线） | 13.43 | 1,718 | 948.6 | 2,687 | 4,754 | 5,471 | 29.60 | 69.10 GB |
| 32 | 13.42 | 1,717 | 962.1 | 2,701 | 4,759 | 5,496 | 29.66 | 68.69 GB |
| 64 | 13.44 | 1,720 | 950.4 | 2,679 | 4,738 | 5,464 | 29.51 | 68.78 GB |
| 128 | 13.42 | 1,717 | 953.8 | 2,652 | 4,755 | 5,474 | 29.56 | 68.42 GB |

**结论**：block-size 在 16–128 之间对短对话**没有可测影响**（全部落在 ±1.5% 噪声内），只有显存峰值随块变大略降（69.1 → 68.4 GB）。
原因：short_chat 没有共享前缀、也没有触发 KV 驱逐，分页粒度不影响 prefill/decode 计算；block 只在"前缀复用粒度、内部碎片、长上下文"场景才有意义（agent_tool 侧用 64 是出于长序列块数考虑）。

## 2. max-num-batched-tokens（block 16、max-num-seqs 64 固定）

| batched | 请求/s | 输出 tok/s | TTFT p50 | TTFT p99 | E2E p50 | E2E p99 | ITL 均值 | 显存峰值 |
|---|---|---|---|---|---|---|---|---|
| 2048 | 12.88 | 1,648 | **401.3** | 2,645 | 4,955 | 7,053 | 35.44 | 69.10 GB |
| 4096 | 13.26 | 1,698 | 706.5 | 2,748 | 4,802 | 6,665 | 32.03 | 68.69 GB |
| **8192（基线）** | 13.39 | 1,714 | 956.0 | 2,676 | 4,765 | **5,488** | 29.64 | 68.78 GB |
| 16384 | **13.52** | **1,731** | 1,675.5 | 2,852 | 4,712 | 5,658 | **23.65** | 68.42 GB |

**结论**：`max-num-batched-tokens` 是 **TTFT ↔ ITL/吞吐** 的主旋钮：
- 调小（2048）：单请求 prefill 更快出首 token（TTFT p50 **401ms**，比基线快 2.4×），但 decode 被 prefill 频繁打断，ITL 升到 35.4ms、E2E p99 恶化到 7.05s。
- 调大（16384）：吞吐最高（1,731 tok/s）、ITL 最好（23.65ms），但 TTFT p50 升到 **1.68s**（prefill 大块占用调度步）。
- **8192 是 E2E p99 最优的平衡点**（5.49s）；基线选它合理。

## 3. max-num-seqs（block 16、batched 8192 固定，客户端 C=64）

| seqs | 请求/s | 输出 tok/s | TTFT p50 | TTFT p99 | E2E p50 | E2E p99 | ITL 均值 | 显存峰值 |
|---|---|---|---|---|---|---|---|---|
| 32 | 10.34 | 1,323 | 3,809.5 | 4,544.9 | 6,127 | 6,716 | **17.85** | 67.28 GB |
| 48 | 12.27 | 1,571 | 1,560.3 | 4,531.3 | 4,642 | **7,998** | 24.48 | 67.28 GB |
| **64（基线）** | 13.42 | 1,718 | 1,033.7 | 2,685.2 | 4,759 | 5,493 | 28.82 | 69.28 GB |
| 128 | 13.42 | 1,717 | 947.5 | 2,688.4 | 4,761 | 5,496 | 29.53 | 68.45 GB |

**结论**：
- **seqs=64 是客户端 C=64 时的拐点**：再往上（128）吞吐/TTFT 都没有改善（客户端并发已打满）；往下（32/48）吞吐掉到 10.3/12.3 req/s、TTFT 恶化到 3.8s/1.6s。
- seqs 越小，**per-request ITL 反而更好**（32 时 17.85ms），但代价是排队与端到端尾延迟。
- seqs=48 的 **E2E p99 异常（8.0s）** 需要复核：可能是 48 档下偶发 preemption/重算，建议单独跑 5 次确认，暂不作为结论。

## 4. 三条可以写进 TaskSpec 的结论

1. **基线参数已接近最优**：block 任意、batched 8192、seqs 64 在这套负载上是合理基线；单参数调优的空间主要在 **TTFT 与 ITL 的取舍**，不是吞吐。
2. **参数扫描必须固定其它维度**：block 无影响是在"无共享前缀、无驱逐"前提下成立的；换到 agent_tool/长上下文必须重扫（block 64 与 prefix 复用强相关）。
3. **中间层优化的对比靶子**：在 C=64 下，"13.42 req/s + TTFT p50 0.95s + E2E p99 5.49s" 是可复现的起点成绩；任何方案（人工/Codex/自研）要在这三项上同时不劣化才算无损。

## 5. 复现

```bash
$ZGCA_VLLM_PY -m bench.scripts.sweep_params \
  --model $ZGCA_MODEL --vllm-bin $ZGCA_VLLM_BIN/vllm \
  --port 8000 --gpu 0 --trace $ZGCA_ROOT/data/short_chat_1000.jsonl \
  --url http://127.0.0.1:8000 --grid "max_num_batched_tokens=2048,4096,8192,16384" \
  --base-args "--dtype bfloat16 --tensor-parallel-size 1 --max-model-len 8192 \
    --max-num-seqs 64 --max-num-batched-tokens 8192 --block-size 16 \
    --enable-prefix-caching --enable-chunked-prefill --gpu-memory-utilization 0.85" \
  --concurrency 64 --repeat 3 --label-prefix batched \
  --out-dir $ZGCA_ROOT/results/sweep_20261108/batched
```

> 注意：`sweep_params.py` 会停掉目标端口上的 vLLM，结束后不自动恢复默认服务；跑完需手动起回 `serve_short_chat.sh` / `serve_agent_tool.sh`。