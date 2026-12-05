# EvoInfra Minimal Demo 运行结果

> 运行时间：`2026-12-05T07:15:27.175167+00:00` · 场景：`多轮 Agent tool_wait KV 策略 S2 代码演化`（真实 `git worktree` + 两级漏斗验证 + 60/60 严格无损）

## 1. 核心对比：Baseline vs Large-Only vs EvoInfra Full

| 方案 | TTFT P99 (ms) | E2E P99 (ms) | 吞吐 (req/s) | 显存峰值 (GB) | 60/60 严格无损 | 0-GPU 审稿拦截重写 | 失败试错次数 | Best Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline**（朴素 `drop_recompute`, seqs=16） | 1251.46 | 2987.91 | 3.3 | 22.85 | ✅ | — | — | 0.0000 |
| **Large-Only**（无小模型盲搜） | 292.57 | 1994.97 | 4.93 | 27.24 | 4/4 | 0 | 0 | +0.3394 |
| **EvoInfra Full**（Infra-LoRA 掌舵 + Critic 审稿） | **292.57** | **1994.97** | **4.93** | **26.29** | **4/4** | **0** | **0** | **+0.3436** |

- **相对 Baseline 收益（EvoInfra Full）**：`{"e2e_p50_pct": -32.36, "e2e_p99_pct": -33.23, "throughput_rps_pct": 49.39, "ttft_p50_pct": -89.99, "ttft_p99_pct": -76.62, "vram_peak_gb_pct": 15.05}`
- **外循环数据导出**（可直接喂给 Qwen3.5-4B/9B LoRA 微调）：`SFT=4 条` / `DPO=5 对` / `GRPO=4 条`（路径：`evoinfra/runs/live_training_free_v2_clean/exports`）

## 2. 演化出的最优策略 Diff（真实 Worktree 验证产物）

```diff
diff --git a/kv_wait_policy.py b/kv_wait_policy.py
index 7dd5f7d..93382cc 100644
--- a/kv_wait_policy.py
+++ b/kv_wait_policy.py
@@ -1,9 +1,13 @@
-"""Baseline Agent tool_wait KV Policy (naive drop_recompute + low concurrency)."""
+"""Lossless KV policy for agent sessions waiting on tools."""
 
-MAX_CONCURRENT_SESSIONS = 16
-PREFETCH_OVERLAP_RATIO = 0.0
+MAX_CONCURRENT_SESSIONS = 20
+PREFETCH_OVERLAP_RATIO = 0.85
 ALLOW_LOSSY_APPROX = False
 
+_GPU_KV_POOL_GIB = 46.0
+_GPU_KV_KEEP_BUDGET_GIB = 36.8
+_SPILL_DELAY_BUDGET_S = 0.020
+
 
 def decide_kv_action(
     context_tokens: int,
@@ -14,5 +18,47 @@ def decide_kv_action(
     pcie_bw_gbps: float,
     prefill_tok_per_s: float,
 ) -> dict:
-    # Naive baseline: always drop KV during tool_wait and recompute on resume
+    uncached_tokens = max(0, context_tokens - max(0, prefix_tokens))
+    if kv_gib <= 0.0 or uncached_tokens == 0:
+        return {"action": "drop_recompute", "verify_checksum": True}
+
+    recompute_delay_s = float("inf")
+    if prefill_tok_per_s > 0.0:
+        recompute_delay_s = uncached_tokens / prefill_tok_per_s
+
+    wait_s = max(0.0, tool_wait_s)
+    offload_delay_s = float("inf")
+    copy_burst_s = float("inf")
+    if pcie_bw_gbps > 0.0:
+        # KV is measured in GiB and PCIe bandwidth in decimal GB/s.
+        transfer_s = kv_gib * (1 << 30) / (pcie_bw_gbps * 1e9)
+        copy_out_tail_s = max(0.0, transfer_s - wait_s)
+        hidden_reload_s = min(
+            transfer_s * PREFETCH_OVERLAP_RATIO,
+            max(0.0, wait_s - transfer_s),
+        )
+        offload_delay_s = copy_out_tail_s + transfer_s - hidden_reload_s
+
+        # Allow for simultaneous copy-outs and prefetches when deciding to keep KV.
+        copy_burst_s = (
+            transfer_s * MAX_CONCURRENT_SESSIONS * (1.0 + PREFETCH_OVERLAP_RATIO)
+        )
+
+    resident_gib = max(gpu_kv_util, 0.0) * _GPU_KV_POOL_GIB
+    session_share_gib = _GPU_KV_KEEP_BUDGET_GIB / MAX_CONCURRENT_SESSIONS
+    can_keep = (
+        kv_gib <= session_share_gib
+        and resident_gib + kv_gib <= _GPU_KV_KEEP_BUDGET_GIB
+    )
+    recompute_is_cheap = recompute_delay_s <= _SPILL_DELAY_BUDGET_S
+    offload_fits_wait = (
+        offload_delay_s <= _SPILL_DELAY_BUDGET_S and wait_s >= copy_burst_s
+    )
+    if can_keep and not recompute_is_cheap and not offload_fits_wait:
+        return {"action": "keep_gpu", "verify_checksum": True}
+
+    if offload_delay_s < recompute_delay_s and (
+        not recompute_is_cheap or wait_s >= copy_burst_s
+    ):
+        return {"action": "offload_cpu", "verify_checksum": True}
     return {"action": "drop_recompute", "verify_checksum": True}
```
