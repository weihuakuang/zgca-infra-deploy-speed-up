# autotune MVP 报告 · agent_tool

- 日期：2026-11-14
- seed：42
- machine：54153 · NVIDIA A100-SXM4-80GB ×2 · 80GB
- workload：agent_tool · mode=session · concurrency=20 · limit=60 · repeat=1 · trace=agent_tool_tau_20x3.jsonl
- engine：vLLM 0.30.0+cu129
- budget：60 min
- 记录数：6（ok 6）
- 数据来源：真实 replay / 历史导入

## 候选结果

| id | source | 关键配置 (block/seqs/batch/mem/prefix/offload) | verdict | TTFT p99 (ms) | E2E p99 (ms) | throughput (rps) | VRAM (GB) | Δ baseline | 证据路径 |
|---|---|---|---|---|---|---|---|---|---|
| mvp_am_base | mutation | 64/16/8192/0.85/prefix:on/off:0 | ok | 1976.1 | 3404.9 | 4.2 | 68.1 | n/a | /vepfs-mlp2/xts001/400119/zgca-deploy-bench/code/autotune/runs/mvp_am_base |
| mvp_am_b16s24m85_0 | mutation | 16/24/8192/0.85/prefix:on/off:0 | ok | 370.6 | 2098.2 | 4.5 | 68.1 | n/a | /vepfs-mlp2/xts001/400119/zgca-deploy-bench/code/autotune/runs/mvp_am_b16s24m85_0 |
| mvp_am_b16s24m85_1 | mutation | 16/24/8192/0.85/prefix:on/off:0 | ok | 377.3 | 2101.1 | 4.5 | 68.1 | n/a | /vepfs-mlp2/xts001/400119/zgca-deploy-bench/code/autotune/runs/mvp_am_b16s24m85_1 |
| mvp_am_b16s24m88_0 | mutation | 16/24/8192/0.88/prefix:on/off:0 | ok | 382.4 | 2101.8 | 4.5 | 70.5 | n/a | /vepfs-mlp2/xts001/400119/zgca-deploy-bench/code/autotune/runs/mvp_am_b16s24m88_0 |
| mvp_am_b16s24m88_1 | mutation | 16/24/8192/0.88/prefix:on/off:0 | ok | 370.0 | 2093.5 | 4.6 | 70.5 | n/a | /vepfs-mlp2/xts001/400119/zgca-deploy-bench/code/autotune/runs/mvp_am_b16s24m88_1 |
| mvp_am_c005 | mutation | 64/24/8192/0.88/prefix:on/off:0 | ok | 400.9 | 2113.3 | 4.5 | 70.5 | n/a | /vepfs-mlp2/xts001/400119/zgca-deploy-bench/code/autotune/runs/mvp_am_c005 |

## Pareto 前沿

目标：最小化 E2E p99 / VRAM，最大化 throughput；仅 verdict=ok 且 sanity_lossless≠false。

| run_id | 关键配置 | E2E p99 (ms) | throughput (rps) | VRAM (GB) |
|---|---|---|---|---|
| mvp_am_b16s24m88_1 | 16/24/8192/0.88/prefix:on/off:0 | 2093.5 | 4.6 | 70.5 |
| mvp_am_b16s24m85_0 | 16/24/8192/0.85/prefix:on/off:0 | 2098.2 | 4.5 | 68.1 |

## 失败签名汇总

| 签名 | 次数 | run_id |
|---|---|---|
| E2E 尾部偏高 (`high_tail`) | 1 | mvp_am_base |

## 下一轮建议

1. E2E 尾部偏高（mvp_am_base）：在这些候选附近下调 max_num_seqs 或提高 gpu_memory_utilization，并开 prefix caching 以压 p99。
2. 沿当前 Pareto 前沿做局部变异：对第 1 名只改 1 个字段（seqs 或 gpu_memory_utilization），每轮保留 baseline 作为对照。
3. 对 Pareto 前 2 名做 repeat≥2 复测，报告均值与极差；单次测量差异小于极差时不要调整结论。
4. 把本轮失败签名写回 lessons 表，下一轮 build 时优先从历史 top-6 出发并避开已失败区域。

## 诚实声明

- 指标口径来自本轮 replay；如果 meta.fake 为 true，则所有数字均为 fake evaluator 的合成结果，只能用于离线闭环/流程验证，不能当作真实部署性能结论。
- sanity 无损（4 条固定 prompt、greedy 对比）只是本轮附加检查，**不是**正式的无损门禁；Pareto 只按 verdict=ok 且 metrics.sanity_lossless 不为 false 过滤。
- 共享机器上的单次测量有波动；跨候选比较前建议对 Pareto 前列做 repeat≥2 复测。

---

生成时间（UTC）：2026-11-14T18:37:36+00:00
