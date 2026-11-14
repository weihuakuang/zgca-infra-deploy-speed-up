# autotune MVP 报告 · agent_tool

- 日期：2026-11-14
- seed：42
- machine：54153 · NVIDIA A100-SXM4-80GB ×2 · 80GB
- workload：agent_tool · mode=session · concurrency=20 · limit=60 · repeat=1 · trace=agent_tool_tau_20x3.jsonl
- engine：vLLM 0.30.0+cu129
- budget：90 min
- 记录数：7（ok 7）
- 数据来源：真实 replay / 历史导入

## 候选结果

| id | source | 关键配置 (block/seqs/batch/mem/prefix/offload) | verdict | TTFT p99 (ms) | E2E p99 (ms) | throughput (rps) | VRAM (GB) | Δ baseline | 证据路径 |
|---|---|---|---|---|---|---|---|---|---|
| mvp_c000 | anchor | 64/16/8192/0.85/prefix:on/off:0 | ok | 1980.7 | 3409.5 | 4.2 | 68.1 | baseline | /vepfs-mlp2/xts001/400119/zgca-deploy-bench/code/autotune/runs/mvp_c000 |
| mvp_c001 | anchor | 16/24/8192/0.88/prefix:on/off:0 | ok | 367.0 | 2090.4 | 4.6 | 69.7 | -38.7% | /vepfs-mlp2/xts001/400119/zgca-deploy-bench/code/autotune/runs/mvp_c001 |
| mvp_c002 | anchor | 64/8/4096/0.8/prefix:on/off:0 | ok | 3364.4 | 4873.8 | 3.8 | 65.2 | +42.9% | /vepfs-mlp2/xts001/400119/zgca-deploy-bench/code/autotune/runs/mvp_c002 |
| mvp_c003 | diverse | 128/16/8192/0.85/prefix:on/off:0 | ok | 2048.8 | 3478.2 | 4.1 | 68.2 | +2.0% | /vepfs-mlp2/xts001/400119/zgca-deploy-bench/code/autotune/runs/mvp_c003 |
| mvp_c004 | diverse | 64/32/16384/0.88/prefix:on/off:0 | ok | 407.9 | 2106.1 | 4.5 | 69.9 | -38.2% | /vepfs-mlp2/xts001/400119/zgca-deploy-bench/code/autotune/runs/mvp_c004 |
| mvp_c005 | diverse | 64/8/4096/0.78/prefix:off/off:8 | ok | 3784.6 | 5394.1 | 3.6 | 62.3 | +58.2% | /vepfs-mlp2/xts001/400119/zgca-deploy-bench/code/autotune/runs/mvp_c005 |
| mvp_preset_agent_tool_c005 | preset | 64/24/8192/0.88/prefix:on/off:0 | ok | 394.8 | 2110.6 | 4.5 | 70.5 | -38.1% | /vepfs-mlp2/xts001/400119/zgca-deploy-bench/code/autotune/runs/mvp_preset_agent_tool_c005 |

## Pareto 前沿

目标：最小化 E2E p99 / VRAM，最大化 throughput；仅 verdict=ok 且 sanity_lossless≠false。

| run_id | 关键配置 | E2E p99 (ms) | throughput (rps) | VRAM (GB) |
|---|---|---|---|---|
| mvp_c001 | 16/24/8192/0.88/prefix:on/off:0 | 2090.4 | 4.6 | 69.7 |
| mvp_c000 | 64/16/8192/0.85/prefix:on/off:0 | 3409.5 | 4.2 | 68.1 |
| mvp_c002 | 64/8/4096/0.8/prefix:on/off:0 | 4873.8 | 3.8 | 65.2 |
| mvp_c005 | 64/8/4096/0.78/prefix:off/off:8 | 5394.1 | 3.6 | 62.3 |

## 失败签名汇总

| 签名 | 次数 | run_id |
|---|---|---|
| E2E 尾部偏高 (`high_tail`) | 3 | mvp_c002, mvp_c003, mvp_c005 |
| 吞吐偏低 (`low_throughput`) | 1 | mvp_c005 |

## 下一轮建议

1. E2E 尾部偏高（mvp_c002, mvp_c003, mvp_c005）：在这些候选附近下调 max_num_seqs 或提高 gpu_memory_utilization，并开 prefix caching 以压 p99。
2. 吞吐偏低（mvp_c005）：把 max_num_seqs 提到 96/128、max_num_batched_tokens 提到 16384，同时确认没有 OOM 后再比吞吐。
3. 沿当前 Pareto 前沿做局部变异：对第 1 名只改 1 个字段（seqs 或 gpu_memory_utilization），每轮保留 baseline 作为对照。
4. 对 Pareto 前 2 名做 repeat≥2 复测，报告均值与极差；单次测量差异小于极差时不要调整结论。
5. 把本轮失败签名写回 lessons 表，下一轮 build 时优先从历史 top-6 出发并避开已失败区域。

## 诚实声明

- 指标口径来自本轮 replay；如果 meta.fake 为 true，则所有数字均为 fake evaluator 的合成结果，只能用于离线闭环/流程验证，不能当作真实部署性能结论。
- sanity 无损（4 条固定 prompt、greedy 对比）只是本轮附加检查，**不是**正式的无损门禁；Pareto 只按 verdict=ok 且 metrics.sanity_lossless 不为 false 过滤。
- 共享机器上的单次测量有波动；跨候选比较前建议对 Pareto 前列做 repeat≥2 复测。

---

生成时间（UTC）：2026-11-14T18:29:34+00:00
