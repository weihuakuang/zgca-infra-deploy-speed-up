# TTL pinning 原型：agent_tool 实测（负结果）

> 日期：2026-11-14  
> 机器：54153 · GPU1 · Qwen3-8B · vLLM 0.30.0+cu129  
> 负载：agent_tool 20 会话 × 3 轮，session 模式，C=20，60 请求  
> 调度器：`autotune.ttl_scheduler.TTLScheduler`（`--scheduler-cls`）  
> 对照：同策略 baseline（seqs=16 / batch=8192 / block=64 / mem=0.85 / prefix on）

---

## 1. 实现

- 纯策略：`autotune/ttl_policy.py`
  - `compute_ttl_ms(tool_wait, recompute, pressure)`
  - `select_evictions(pins, now, max_blocks, pressure)`
- vLLM hook：`autotune/ttl_scheduler.py`
  - 覆盖 `Scheduler._free_request_blocks`：结束请求 `pop_blocks_for_free` 后不立即归还，挂到 TTL pin 表；
  - `schedule()` 每步释放过期/超限/高压 pin；
  - `reset_prefix_cache()` 前释放全部 pin，避免 `num_used_blocks == 1` 断言失败。
- 环境变量：`AUTOTUNE_TTL_MS`、`AUTOTUNE_TTL_MAX_BLOCKS`。
- 启动方式：`vllm serve ... --scheduler-cls autotune.ttl_scheduler.TTLScheduler`。

单测：`python3 -m unittest autotune.tests.test_ttl_policy` → 4 tests OK；全量 **311 tests OK**。

---

## 2. 实测结果

| 配置 | TTL | max blocks | 吞吐 | TTFT p50 | E2E p99 | 显存 |
|---|---|---|---|---|---|---|
| baseline（无 TTL） | — | — | **4.14 rps** | 1983.7 ms（p99） | **3413.3 ms** | 68.09 GB |
| TTL 8s / 512 | 8000 ms | 512 | 3.12 rps | 146.1 ms | 6358.7 ms | 68.09 GB |
| TTL 3s / 128 | 3000 ms | 128 | 2.94 rps | 133.7 ms | 6332.6 ms | 68.16 GB |

> baseline 的 TTFT 是 p99；TTL 行是 bench 打印的 p50，口径不同，不能直接比 TTFT。关键看吞吐与 E2E p99。

相对 baseline：

- TTL 8s/512：吞吐 **-24.6%**，E2E p99 **+86.3%**；
- TTL 3s/128：吞吐 **-29.0%**，E2E p99 **+85.5%**。

---

## 3. 结论

**naive TTL pinning 在 agent_tool 上是负收益。**

原因分析：

1. agent_tool 的精确前缀命中已经 **99.3%**；prefix caching 本身会按 LRU 保留刚结束会话的 blocks。
2. TTL pin 把这些 blocks 从“可复用池”里扣住，**减少可用 block 数**，导致后续会话排队/抢占；TTFT p50 看起来低，但 E2E 被排队拉长。
3. 只有“回访首块 miss 率”足够高（例如 >10–20%）时，TTL pin 才可能补偿；当前 trace 不满足。
4. 这也验证了设计文档的门禁：先测 S0 首块 miss；<2% 就不实现。当前证据说明**不该继续加 TTL 复杂度**。

---

## 4. 产物

```text
reports/ai4ai_harness_v0.5_ttl_base_20261114.json
reports/ai4ai_harness_v0.5_ttl_small_20261114.json
reports/ttl_pinning_design_20261114.md
```

---

## 5. 下一步

- TTL 方向先冻结；除非换到“工具等待更长、会话回访间隔更大”的负载。
- 保留 `TTLScheduler` 作为 S2 原型，不默认启用。
- 继续 strict-safe / 双卡 PD（需 GPU0 释放与 nixl 安装）。
