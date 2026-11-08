# 实验 4：长上下文 KV 压力（32K 服务，16 并发）

> 环境：54153 · 卡 1 · 端口 8001 · Qwen3-8B（BF16）· vLLM 0.30.0
> 配置：`max-model-len 32768`、`max-num-seqs 16`、`max-num-batched-tokens 8192`、`block-size 64`、`gpu-memory-utilization 0.85`
> KV 池：50.5 GiB / **367,808 token**（32K 下最大并发 11.2×）
> 负载：合成长上下文，输出固定 128 token、贪心、`ignore_eos`；闭式并发 C=16，2 次运行取中位
> 结果：`results/exp_20261108_longctx/`

## 1. 两条 trace

| trace | 构成 | 总 prompt token | 与 KV 池关系 |
|---|---|---|---|
| mixed | 8K/16K/24K/28K 各 4 条 | 311,260 | 低于池（367,808） |
| all-28K | 28.7K × 16 条 | 458,704 | **超过池 ~25%** |

> 构造修正：第一版用 `ids[:n]` 截断，基础文本只有 ~4.5K token，标称 28K 实际仅 4.5K；已改为"按 token 精确重复拼接"，并重新生成/重跑（旧结果已删除）。

## 2. 结果

| 场景 | 请求/s | 输出 tok/s | TTFT p50 / p95 / p99 | E2E p50 / p95 / p99 | 失败 | 抢占 |
|---|---|---|---|---|---|---|
| mixed run0 | 2.32 | 296.5 | 2,663 / 3,059 / 3,060 ms | 6,890 / 6,902 / 6,905 ms | 0 | 0 |
| mixed run1 | 3.35 | 428.3 | 332 / ~ / ~ ms | ~4,775 ms | 0 | 0 |
| all-28K（2 次） | **2.79–2.81** | **356–359** | **641 / 1,095 / 1,126 ms** | **5,621 / 5,717 / 5,720 ms** | 0 | **0** |

`vllm:num_preemptions_total` 全程保持 **0**。

## 3. 结论

1. **16 条 28.7K 的需求（458.7K token）超过 KV 池 25%，但没有触发驱逐/抢占，也没有 OOM**：vLLM V1 用**准入排队**吸收超量——约 12–13 条先进队，其余等待，池满时不再 admit 新请求，而不是杀掉已运行请求。代价体现在吞吐和队列延迟，而不是失败。
2. **长上下文是 prefill 瓶颈**：输出吞吐只有 **357–428 tok/s**，约为短对话（1,717 tok/s）的 1/5；28.7K prompt 的 TTFT p50 641ms，E2E p50 5.6s（128 token 输出）。
3. **mixed run0 的 TTFT 异常高（2.66s）**，run1 降到 332ms：首轮包含 kernel/组合核 autotune 与缓存建立，**长上下文实验必须丢弃首跑**（与 prefix caching 实验的"冷启动单独记账"是同一条原则）。
4. **要观察真实的 KV 驱逐/重算**，当前"一次性 16 并发"还不够：需要构造"已准入请求的 KV 持续增长"的场景——例如更长输出（512–1024 token）、持续会话、或把 `gpu-memory-utilization` 调低以压缩池。这是中间层优化（多级缓存/卸载）收益能否显形的关键实验条件。

## 4. 对中间层基准的启示

- 传统基线在长上下文场景的瓶颈是 **prefill 算力 + KV 容量**，两者要用不同手段观测：
  - prefill：TTFT 与输出吞吐（本实验）；
  - KV 容量：准入队列长度、`gpu_cache_usage_perc`、以及"长时间会话下的驱逐次数"（下一步）。
- 若只报吞吐，会误以为"32K 也能跑满 16 并发"；实际上约 1/4 的请求在排队。**报告必须同时给 TTFT p99 与请求完成时间**。
- 下一步（P1 剩余）：更长输出（512/1024）压驱逐、`gpu-memory-utilization` 0.6/0.7 缩小池、以及 10k 合成 trace 的回放时序自测。

## 5. 复现

```bash
# 生成 trace（服务器上，tokenizer 精确拼接）
# 见本次运行内联脚本：make([8192,16384,24576,28672], 4, "/tmp/longctx_mixed.jsonl")
#                          make([28672], 16, "/tmp/longctx_28k.jsonl")
$ZGCA_VLLM_PY -m bench.scripts.run_baseline --trace /tmp/longctx_28k.jsonl \
  --mode closed --concurrency 16 --repeat 2 --label longctx_28k \
  --out-dir $ZGCA_ROOT/results/exp_20261108_longctx \
  --url http://127.0.0.1:8001 --warmup 1 --no-warmup-trace
```