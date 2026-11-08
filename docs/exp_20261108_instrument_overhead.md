# 实验 5：插桩开销 A/B（自测 #5）

> 目标：验证"只读插桩层"的额外开销满足计划阈值——**时延增加 ≤2%、常驻内存 ≤1GB**。
> 做法：同一 trace、同一服务、同一并发，`--instrument`（默认）与 `--no-instrument` 各跑 3 次。
> 环境说明：54153 在实验开始时被另一项目的 stage3 continuation 训练抢占（我们的两个 vLLM 服务被停），
> 因此 A/B 改在备份机 **29886**（1×A100、vLLM **0.16.0**）上完成。这是**客户端侧相对开销**，与引擎版本无关。

## 1. 设置

| 项 | 值 |
|---|---|
| 机器 | 29886 · 1×A100-80G · vLLM 0.16.0 |
| 服务 | `:8000`，Qwen3-8B，`max-model-len 8192`、`max-num-seqs 64`、0.85 显存比、prefix caching + chunked prefill |
| 负载 | short_chat 1000 条，闭式并发 C=64，输出 128 token，贪心 |
| 运行 | 每种模式 3 次，取中位数；每次先发 8 条 warmup，不跑 warmup-trace |
| 插桩内容 | pynvml 20Hz 显存采样、psutil RSS、`/metrics` 抓取、逐请求结果构造 + JSONL 落盘 |

## 2. 结果

| 指标 | 插桩 ON（中位） | 插桩 OFF（中位） | 差值 | 阈值 | 判定 |
|---|---|---|---|---|---|
| 请求吞吐 | 13.215 req/s（13.195–13.242） | 13.193 req/s（13.192–13.221） | **+0.17%**（噪声级） | — | — |
| TTFT p50 | 572.8 ms（570.7–574.0） | 573.0 ms（572.8–573.2） | **−0.03%**（无退化） | ≤ +2% | ✅ |
| 引擎侧 E2E p99 | 7.07–7.13 s | 7.06–7.09 s | ≈ 0 | — | — |
| Harness 峰值 RSS | **95.9 MB**（84.9–98.5） | 76.8 MB（69.8–77.8） | **+19.1 MB** | ≤ 1 GB | ✅ |

额外时延 ≈ **0.2%**（在 run-to-run 噪声内），常驻内存增加 **19 MB**（约为上限的 1.9%），两项均通过。

## 3. 说明与限制

1. **这是"客户端插桩"的开销**：采样线程、结果构造、JSONL 写入都在 harness 进程内；引擎内部计时（如果将来开启 `--enable-per-request-metrics`）会额外增加服务端 CPU 开销，需单独 A/B。
2. RSS 97MB 里主要是 Python + httpx + numpy 的基线；结果 JSONL 是流式写出，不随请求数线性增长（1 万条时也只有几十 MB 量级，见 1 万条时序自测）。
3. 29886 的绝对数字（TTFT 573ms、吞吐 13.2 req/s）与 54153（TTFT 940ms、13.4 req/s）不同，原因是引擎版本 0.16 vs 0.30 与默认批参数差异；**本实验只比较同一机器上的 ON/OFF**。
4. 54153 上的 A/B 首次失败记录（供复跑参考）：① 服务被对方训练抢占 → 1000 条全部连接失败；② `--no-instrument` 分支有一个未绑定变量 bug（已修）。复跑命令见下。

## 4. 复现

```bash
# 同一 trace、同一服务，各 3 次
$ZGCA_VLLM_PY -m bench.scripts.run_baseline --trace data/short_chat_1000.jsonl \
  --mode closed --concurrency 64 --repeat 3 --label overhead_on \
  --out-dir results/exp_20261108_overhead --url http://127.0.0.1:8000 \
  --warmup 8 --no-warmup-trace

$ZGCA_VLLM_PY -m bench.scripts.run_baseline --trace data/short_chat_1000.jsonl \
  --mode closed --concurrency 64 --repeat 3 --label overhead_off \
  --out-dir results/exp_20261108_overhead --url http://127.0.0.1:8000 \
  --warmup 8 --no-warmup-trace --no-instrument
```

> 29886 上跑需要先 `unset HTTP_PROXY HTTPS_PROXY ALL_PROXY`（该机 shell 带 SOCKS 代理，httpx 缺 socksio 会直接报错）。