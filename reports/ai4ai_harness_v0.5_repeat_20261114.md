# autotune MVP 报告 · short_chat

- 日期：2026-11-14
- seed：42
- machine：54153 · NVIDIA A100-SXM4-80GB ×2 · 80GB
- workload：short_chat · mode=closed · concurrency=64 · limit=120 · repeat=1 · trace=short_chat_1000.jsonl
- engine：vLLM 0.30.0+cu129
- budget：75 min
- 记录数：7（ok 7）
- 数据来源：真实 replay / 历史导入

## 候选结果

| id | source | 关键配置 (block/seqs/batch/mem/prefix/offload) | verdict | TTFT p99 (ms) | E2E p99 (ms) | throughput (rps) | VRAM (GB) | Δ baseline | 证据路径 |
|---|---|---|---|---|---|---|---|---|---|
| mvp_rep_m78_0 | mutation | 16/64/8192/0.78/prefix:on/off:0 | ok | 2893.1 | 5978.5 | 13.0 | 63.4 | +0.5% | /vepfs-mlp2/xts001/400119/zgca-deploy-bench/code/autotune/runs/mvp_rep_m78_0 |
| mvp_rep_m78_1 | mutation | 16/64/8192/0.78/prefix:on/off:0 | ok | 2985.4 | 6016.2 | 12.9 | 63.4 | +1.1% | /vepfs-mlp2/xts001/400119/zgca-deploy-bench/code/autotune/runs/mvp_rep_m78_1 |
| mvp_rep_m78_2 | mutation | 16/64/8192/0.78/prefix:on/off:0 | ok | 2919.9 | 5959.7 | 13.0 | 63.4 | +0.2% | /vepfs-mlp2/xts001/400119/zgca-deploy-bench/code/autotune/runs/mvp_rep_m78_2 |
| mvp_rep_base | mutation | 16/64/8192/0.85/prefix:on/off:0 | ok | 2910.6 | 5948.7 | 13.0 | 69.0 | baseline | /vepfs-mlp2/xts001/400119/zgca-deploy-bench/code/autotune/runs/mvp_rep_base |
| mvp_rep_c004_0 | mutation | 64/128/16384/0.85/prefix:on/off:0 | ok | 2886.2 | 4985.8 | 13.1 | 69.2 | -16.2% | /vepfs-mlp2/xts001/400119/zgca-deploy-bench/code/autotune/runs/mvp_rep_c004_0 |
| mvp_rep_c004_1 | mutation | 64/128/16384/0.85/prefix:on/off:0 | ok | 2863.5 | 4963.5 | 13.1 | 69.4 | -16.6% | /vepfs-mlp2/xts001/400119/zgca-deploy-bench/code/autotune/runs/mvp_rep_c004_1 |
| mvp_rep_c004_2 | mutation | 64/128/16384/0.85/prefix:on/off:0 | ok | 2870.6 | 4974.3 | 13.1 | 69.5 | -16.4% | /vepfs-mlp2/xts001/400119/zgca-deploy-bench/code/autotune/runs/mvp_rep_c004_2 |

## Pareto 前沿

目标：最小化 E2E p99 / VRAM，最大化 throughput；仅 verdict=ok 且 sanity_lossless≠false。

| run_id | 关键配置 | E2E p99 (ms) | throughput (rps) | VRAM (GB) |
|---|---|---|---|---|
| mvp_rep_c004_1 | 64/128/16384/0.85/prefix:on/off:0 | 4963.5 | 13.1 | 69.4 |
| mvp_rep_c004_0 | 64/128/16384/0.85/prefix:on/off:0 | 4985.8 | 13.1 | 69.2 |
| mvp_rep_base | 16/64/8192/0.85/prefix:on/off:0 | 5948.7 | 13.0 | 69.0 |
| mvp_rep_m78_2 | 16/64/8192/0.78/prefix:on/off:0 | 5959.7 | 13.0 | 63.4 |
| mvp_rep_m78_0 | 16/64/8192/0.78/prefix:on/off:0 | 5978.5 | 13.0 | 63.4 |

## 失败签名汇总

- 无失败签名。

## 下一轮建议

1. 沿当前 Pareto 前沿做局部变异：对第 1 名只改 1 个字段（seqs 或 gpu_memory_utilization），每轮保留 baseline 作为对照。
2. 对 Pareto 前 2 名做 repeat≥2 复测，报告均值与极差；单次测量差异小于极差时不要调整结论。
3. 把本轮失败签名写回 lessons 表，下一轮 build 时优先从历史 top-6 出发并避开已失败区域。

## 诚实声明

- 指标口径来自本轮 replay；如果 meta.fake 为 true，则所有数字均为 fake evaluator 的合成结果，只能用于离线闭环/流程验证，不能当作真实部署性能结论。
- sanity 无损（4 条固定 prompt、greedy 对比）只是本轮附加检查，**不是**正式的无损门禁；Pareto 只按 verdict=ok 且 metrics.sanity_lossless 不为 false 过滤。
- 共享机器上的单次测量有波动；跨候选比较前建议对 Pareto 前列做 repeat≥2 复测。

---

生成时间（UTC）：2026-11-14T14:06:39+00:00
