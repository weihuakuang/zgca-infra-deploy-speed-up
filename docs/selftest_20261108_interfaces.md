# 接口自测记录（2026-11-08）

> 对应研究计划 §4「接口本身的评测」5 项建议阈值 + 额外项。环境：54153，vLLM 0.30.0，Qwen3-8B。
> 自测脚本：`bench/scripts/selftest_roundtrip.py`、`selftest_errors.py`，以及 `run_baseline --mode open`。

## 汇总

| # | 项 | 阈值 | 结果 | 状态 |
|---|---|---|---|---|
| 1 | 内容保真 | 往返后文本/字节哈希 100% 一致 | **1,060/1,060 条通过，字段差异 0，哈希不符 0** | ✅ PASS |
| 2 | 时序与依赖 | 1 万条回放，发出时刻偏差 P99 ≤ 1ms；依赖违例 0 | **P99 = 0.498 ms**（max 67.73 ms 单点异常）；0 失败 | ✅ PASS |
| 3 | 跨适配器可复现 | 3 个适配器各 3 次，输出一致、时延 CV ≤ 3% | **2 个传输实现（httpx/urllib）**：串行 20/20×6 次输出一致、时延 CV 0.01–2.34%；并发下输出跨运行漂移（引擎批组成，非适配器差异）。引擎级第 3 适配器（LMCache/SGLang）阻塞 | ◐ 部分 |
| 4 | 错误检测 | 丢请求/伪造超时/乱序工具结果/KV 篡改 100% 检出并正确归因 | **8/8 项通过**：OOM、TIMEOUT、DROP、依赖违例、篡改工具结果、乱序依赖、KV 块篡改、正常请求 | ✅ PASS |
| 5 | 额外开销 | 时延 +≤2%、常驻内存 ≤1GB | **时延 +0.17%（噪声级）、RSS +19.1 MB**（29886 / vLLM 0.16 上 A/B） | ✅ PASS |

## 1. 内容保真（自测 #1）

对仓库 `data/` 下全部 JSONL 做"解析 → 内存 → JSON → 解析"两轮往返，并重算每个输入片段的 sha256：

```
OK agent_tool_20x3.jsonl: 60 条
OK short_chat_1000.jsonl: 1000 条
合计 1060 条，通过
```

## 2. 时序（自测 #2，1 万条 open 模式回放）

- trace：1 万条合成短对话（prompt 128 token、输出 32 token、指数到达，平均 **20 qps**，跨度 501.3s）
- 运行：`--mode open --concurrency 256`，实测 19.93 req/s、637.9 tok/s、TTFT p50 32.3ms、E2E p99 388.8ms、**0 失败**
- **Handoff 偏差：P99 = 0.498 ms**（≤ 1ms ✅），P50 未单列；**max = 67.73 ms**（单点，疑似 GC/调度抖动）

结论：评测入口的"计划时刻 → 交给适配器"精度达标；但最大值 67.7ms 说明**长时间运行仍有个别抖动**，正式报告应同时给 P99 与 max，并对 max 做归因（后续加 GC 冻结/CPU 亲和）。

## 3. 错误检测（自测 #4）

用假 SSE 服务注入故障，验证统一结果的 `失败原因`：

| 注入 | 服务端行为 | 期望 | 实测 |
|---|---|---|---|
| OOM | 500 + "CUDA out of memory" | 失败/OOM | ✅ 失败/OOM |
| TIMEOUT | 挂起 6s，客户端超时 2s | 失败/TIMEOUT | ✅ 失败/TIMEOUT |
| DROP | 直接断连（无响应） | 失败/CRASH | ✅ 失败/CRASH |
| 依赖违例 | trace 里前置缺失 | 显式报错 | ✅ 调度器抛 `ValueError`（不静默排队） |

已补齐（2026-11-08）：
- **乱序依赖**：session 模式按轮次执行，前置未完成 → `DEPENDENCY_VIOLATION`；
- **篡改工具结果**：比对 `依赖.工具结果哈希` 与工具实际文本 sha256 → 不符记 `RESUME_CHECKSUM_MISMATCH`；
- **KV 块篡改**：`bench/guards/kv_checksum.py` 的接口层 block 校验和，篡改后可检出（`ValueError` + `detected`）。
  注意：vLLM 内部 KV block 无法从客户端篡改，该校验器目前用于自测与将来接入改过的引擎，**尚未接入推理路径**。

## 4. 跨适配器（自测 #3，传输层两实现）

同服务、同 trace，httpx 与 stdlib urllib 两个独立实现各 3 次：

| 场景 | 输出一致性 | TTFT p50 CV | E2E p50 CV |
|---|---|---|---|
| 串行 C=1（20 条 × 6 次） | **0 不一致** | httpx 2.34% / urllib 0.63% | 0.02% / 0.01% |
| 并发 C=16（200 条 × 6 次） | 140 条漂移（批组成导致） | 1.37% / 1.40% | 0.14% / 0.15% |

**结论**：适配器抽象与传输层等价性成立；但"输出一致"不能按裸文本哈希在连续批处理下判——同一 prompt 串行 5 次完全一致，16 并发下即使 `VLLM_BATCH_INVARIANT=1`（vLLM 0.16）仍漂移。计划阈值需改为"固定批组成参考 + 容差"，或等 0.30 的完整 batch-invariant 支持。
引擎级第 3 适配器阻塞原因：全机群无 SGLang；LMCache 仅在 29139（无 Qwen3-8B 权重、无外网、机器间不可直连）。详见 [exp_20261108_cross_adapter.md](exp_20261108_cross_adapter.md)。

## 5. 额外开销（自测 #5，已完成）

同一 trace（short_chat 1000 条、C=64）各 3 次：插桩 ON vs OFF

| 指标 | ON | OFF | 差值 | 阈值 |
|---|---|---|---|---|
| 请求吞吐 | 13.215 req/s | 13.193 req/s | +0.17% | — |
| TTFT p50 | 572.8 ms | 573.0 ms | −0.03% | ≤ +2% ✅ |
| Harness 峰值 RSS | 95.9 MB | 76.8 MB | +19.1 MB | ≤ 1 GB ✅ |

明细见 [exp_20261108_instrument_overhead.md](exp_20261108_instrument_overhead.md)（因 54153 被对方训练抢占，A/B 在 29886/vLLM 0.16 上完成，属客户端相对开销）。

## 6. 复现

```bash
# #1 内容保真（本地或服务器均可）
python3 bench/scripts/selftest_roundtrip.py --data data

# #4 故障注入（服务器，需 httpx）
$ZGCA_VLLM_PY -m bench.scripts.selftest_errors

# #2 1 万条 open 回放（服务器）
$ZGCA_VLLM_PY -m bench.scripts.run_baseline --trace /tmp/timing_10k.jsonl \
  --mode open --concurrency 256 --repeat 1 --label timing_10k \
  --out-dir $ZGCA_ROOT/results/exp_20261108_timing \
  --url http://127.0.0.1:8000 --warmup 8 --no-warmup-trace
```