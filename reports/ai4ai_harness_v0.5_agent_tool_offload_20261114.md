# autotune MVP 报告 · agent_tool

- 日期：2026-11-14
- seed：42
- machine：54153 · NVIDIA A100-SXM4-80GB ×2 · 80GB
- workload：agent_tool · mode=session · concurrency=20 · limit=60 · repeat=1 · trace=agent_tool_tau_20x3.jsonl
- engine：vLLM 0.30.0+cu129
- budget：90 min
- 记录数：4（ok 4）
- 数据来源：真实 replay / 历史导入

## 候选结果

| id | source | 关键配置 (block/seqs/batch/mem/prefix/offload) | verdict | TTFT p99 (ms) | E2E p99 (ms) | throughput (rps) | VRAM (GB) | Δ baseline | 证据路径 |
|---|---|---|---|---|---|---|---|---|---|
| mvp_ret_base | mutation | 64/24/8192/0.88/prefix:on/off:0 | ok | 384.0 | 2098.9 | 4.5 | 70.5 | n/a | /vepfs-mlp2/xts001/400119/zgca-deploy-bench/code/autotune/runs/mvp_ret_base |
| mvp_ret_off8 | mutation | 64/24/8192/0.88/prefix:on/off:8 | ok | 406.0 | 2124.5 | 4.5 | 69.7 | n/a | /vepfs-mlp2/xts001/400119/zgca-deploy-bench/code/autotune/runs/mvp_ret_off8 |
| mvp_ret_off16 | mutation | 64/24/8192/0.88/prefix:on/off:16 | ok | 390.9 | 2110.0 | 4.5 | 69.7 | n/a | /vepfs-mlp2/xts001/400119/zgca-deploy-bench/code/autotune/runs/mvp_ret_off16 |
| mvp_ret_off8_noprefix | mutation | 64/24/8192/0.88/prefix:off/off:8 | ok | 823.7 | 2622.4 | 4.3 | 71.0 | n/a | /vepfs-mlp2/xts001/400119/zgca-deploy-bench/code/autotune/runs/mvp_ret_off8_noprefix |

## Pareto 前沿

目标：最小化 E2E p99 / VRAM，最大化 throughput；仅 verdict=ok 且 sanity_lossless≠false。

| run_id | 关键配置 | E2E p99 (ms) | throughput (rps) | VRAM (GB) |
|---|---|---|---|---|
| mvp_ret_base | 64/24/8192/0.88/prefix:on/off:0 | 2098.9 | 4.5 | 70.5 |
| mvp_ret_off16 | 64/24/8192/0.88/prefix:on/off:16 | 2110.0 | 4.5 | 69.7 |
| mvp_ret_off8 | 64/24/8192/0.88/prefix:on/off:8 | 2124.5 | 4.5 | 69.7 |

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

生成时间（UTC）：2026-11-14T14:51:41+00:00
