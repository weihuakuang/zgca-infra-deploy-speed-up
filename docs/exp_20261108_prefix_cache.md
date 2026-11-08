# 实验 1+2：冷启动 TTFT 与 prefix caching 开/关对照（2026-11-08）

> 环境：54153 · 卡 1 · 端口 8001 · Qwen3-8B（BF16）· vLLM 0.30.0
> 配置：`max-model-len 32768`、`max-num-seqs 16`、`max-num-batched-tokens 8192`、`block-size 64`、`gpu-memory-utilization 0.85`
> 负载：agent_tool 20 会话 × 3 轮（4K/8K/12K，工具等待 2/4/8s），会话并发 8
> 方法：每次改动都**重启服务**并等 `/v1/models` 就绪；每次测 3 轮（`--no-warmup-trace`，不预先跑 trace），取中位数；引擎侧 `/metrics` 抓前缀缓存计数交叉校验。
> 结果文件：`results/exp_20261108/{prefix_on,prefix_off}/`

## 1. 总体对照

| 指标 | prefix ON 热缓存（r1/r2 中位） | prefix ON 冷缓存（r0：服务刚起） | prefix OFF（3 轮中位） | ON/OFF 倍数 |
|---|---|---|---|---|
| 请求吞吐 | **1.35 req/s** | 1.12 req/s | 0.90 req/s | 1.50× |
| 输出 token 吞吐 | **172.8 tok/s** | 143.0 tok/s | 115.3 tok/s | 1.50× |
| TTFT p50 | **59.3 ms** | 716.6 ms | 922.0 ms | **15.5×** |
| TTFT p95 | 91.4 ms | 1400.4 ms（t2） | 2439.2 ms（t2） | — |
| E2E p50 | **1.75–2.01 s** | 3.40 s（t3） | 5.62 s（t3） | — |
| E2E p99 | **2.10 s** | 3.57 s | 6.30 s | 3.0× |
| 引擎前缀命中率 | **99.3%**（316,352/318,648 token） | 53.7%（171,264/318,648） | 0%（缓存禁用） | — |

> 冷缓存 r0 的命中率 53.7% 不是"冷启动全 miss"：同一会话内，第 2、3 轮能命中第 1 轮刚写入的前缀，所以只有 t1 和每轮的增量是冷 prefill。

## 2. 按轮次拆解（TTFT p50 / p95，ms）

| 轮次 | cache ON 冷（r0） | cache ON 热（r1） | cache OFF（r0） |
|---|---|---|---|
| t1（4K 档，首轮无前缀） | 558.2 / 1053.4 | **59.7 / 76.8** | 669.8 / 1130.8 |
| t2（8K 档，命中 t1 前缀） | 721.9 / 1400.4 | **59.0 / 76.8** | 977.1 / 2439.2 |
| t3（12K 档，命中 t1+t2 前缀） | 717.5 / 1615.8 | **62.6 / 106.0** | 1646.0 / 3969.4 |

**读法**：
- **热缓存**：三轮 TTFT 都在 60ms 左右，因为上一轮（以及预热轮）写下的 KV 全部命中，只剩几十 token 的增量 prefill。
- **冷缓存首跑**：t1 是完整 prefill（558ms）；t2/t3 命中同会话前序轮次，但每轮仍有 2.7K–4K 新 token 要算，所以 720ms 左右，且随并发排队波动（p95 1.4–1.6s）。
- **关闭缓存**：每轮都要把 4K/8K/12K 全文重算，TTFT 随上下文单调上涨（670→977→1646ms，p95 到 3.97s），E2E 同步变长（3.2→4.2→5.6s）。

## 3. 结论

1. **prefix caching 对多轮工具调用是量级收益**：稳态 TTFT 59ms vs 922ms（**15.5×**），E2E p99 2.10s vs 6.30s（**3×**），吞吐 +50%。这与计划里"精确前缀缓存【已有】、多轮共享前缀是主要压力之一"的判断一致。
2. **"冷启动"必须单独记账**：服务刚起时的第一遍 TTFT p50 是 717ms、E2E p99 3.57s，约为热稳态的 12×/1.7×；跑完一遍后进入 59ms 稳态。因此**所有对比必须固定缓存状态**（要么都预热，要么都取首跑），否则测的是"缓存冷热"而不是"中间层优化"。
3. **关闭缓存后 TTFT 随上下文线性恶化**（t3 是 t1 的 2.5×），说明长上下文场景下重算代价高——这正是 KV 复用/多级缓存要解决的问题；也解释了为什么 agent_tool 的"恢复"语义值得单独设计。
4. 与基线报告的口径关系：v1.1 报告里的 agent_tool 热缓存 TTFT 58.5ms 对应本表"cache ON 热"；冷启动 TTFT 此前缺失/被污染，本实验补齐为 **716.6ms**（首跑）。

## 4. 对评测入口的要求（建议写进 TaskSpec）

- 每条结果必须记录**缓存状态**（`预热`/`首跑`/`禁用`）与引擎侧命中率，否则数字不可比。
- 同一个"任务类型 × 请求分布"的对比，必须用相同的预热策略（建议：统一预热 1 遍再计时，另单独报"首跑"一组）。
- 关闭 prefix caching 只能作为对照实验，不能作为传统基线的一部分——计划里的"传统基线"是**精确前缀缓存开启**。

## 5. 复现

```bash
# 冷→热（prefix ON，服务重启后不预热直接计时）
bash $ZGCA_ROOT/code/bench/scripts/serve_agent_tool.sh 8001 1
$ZGCA_VLLM_PY -m bench.scripts.run_baseline --trace $ZGCA_ROOT/data/agent_tool_20x3.jsonl \
  --mode session --concurrency 8 --repeat 3 --no-warmup-trace \
  --label agent_tool_cache_on --out-dir $ZGCA_ROOT/results/exp_20261108/prefix_on --url http://127.0.0.1:8001 --warmup 0

# prefix OFF（重启并加 --no-enable-prefix-caching）
bash $ZGCA_ROOT/code/bench/scripts/serve_agent_tool.sh 8001 1 --no-enable-prefix-caching
$ZGCA_VLLM_PY -m bench.scripts.run_baseline --trace $ZGCA_ROOT/data/agent_tool_20x3.jsonl \
  --mode session --concurrency 8 --repeat 3 --no-warmup-trace \
  --label agent_tool_cache_off --out-dir $ZGCA_ROOT/results/exp_20261108/prefix_off --url http://127.0.0.1:8001 --warmup 0
```