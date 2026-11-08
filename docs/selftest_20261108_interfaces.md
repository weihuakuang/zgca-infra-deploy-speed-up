# 接口自测记录（2026-11-08）

> 对应研究计划 §4「接口本身的评测」5 项建议阈值 + 额外项。环境：54153，vLLM 0.30.0，Qwen3-8B。
> 自测脚本：`bench/scripts/selftest_roundtrip.py`、`selftest_errors.py`，以及 `run_baseline --mode open`。

## 汇总

| # | 项 | 阈值 | 结果 | 状态 |
|---|---|---|---|---|
| 1 | 内容保真 | 往返后文本/字节哈希 100% 一致 | **1,060/1,060 条通过，字段差异 0，哈希不符 0** | ✅ PASS |
| 2 | 时序与依赖 | 1 万条回放，发出时刻偏差 P99 ≤ 1ms；依赖违例 0 | **P99 = 0.498 ms**（max 67.73 ms 单点异常）；0 失败 | ✅ PASS |
| 3 | 跨适配器可复现 | 3 个适配器各 3 次，输出一致、时延 CV ≤ 3% | 只有 1 个适配器；**单适配器 3 次重复 CV：rps 0.21%、TTFT p50 0.79%** | ◐ 部分 |
| 4 | 错误检测 | 丢请求/伪造超时/乱序工具结果/KV 篡改 100% 检出并正确归因 | 注入 OOM / TIMEOUT / DROP + 依赖违例 **全部正确归因**；KV 篡改、乱序工具结果未实现 | ◐ 部分 |
| 5 | 额外开销 | 时延 +≤2%、常驻内存 ≤1GB | 尚未做 A/B（缺 `--no-instrument` 开关） | ☐ 未做 |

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

未覆盖：**KV 块篡改校验、乱序工具结果**——当前适配器/回放器没有工具结果校验和与顺序断言，需要后续补（计划要求这两项 100% 检出）。

## 4. 可复现性（自测 #3 的部分证据）

单一 HTTP 适配器、同 trace 同配置 3 次重复（short_chat C=64）：

| 指标 | 三次值 | CV |
|---|---|---|
| 请求吞吐 | 13.475 / 13.412 / 13.417 req/s | **0.21%** |
| TTFT p50 | 928.2 / 946.0 / 939.8 ms | **0.79%** |

与阈值（CV ≤ 3%）相比有充足余量；但"3 个适配器"（vLLM / LMCache / SGLang）尚未实现，故本项只算部分通过。

## 5. 仍未做（自测 #5）

插桩开销 A/B：需要给 runner 加 `--no-instrument`（跳过采样与结果构造，仅计时），同 trace 各 3 次比较时延与常驻内存。当前所有数字都带插桩（pynvml 20Hz + 结果 JSON 落盘），开销未量化。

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