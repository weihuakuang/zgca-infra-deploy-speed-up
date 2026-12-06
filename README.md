# zgca-infra-deploy-speed-up

## EvoDeploy × InfraWM (IWM)（当前主线）

> 对外正式定名为 **`EvoDeploy`**（*Evolving Deployment Infra Optimization*）× **`EvoDeploy-Bench`** × **`InfraWM`**；内部 Python 包 `evoinfra/` 暂维持不变以保障在途实验零中断，对外开源前统一切换。

以本地轻量小模型（`Qwen3.5-4B / 9B`）+ 真机实验记忆库构建自进化 **Infra World Model（`InfraWM` / IWM · 系统世界模型）**，在不修改冻结前沿大模型（`Codex` / `AGY`）权重的前提下，通过 **内循环（Steer 物理规划 → 受控合成 → Critique 0-GPU 脑内仿真拦截 → 两级真机验证 → Distill 误差校准）** 与 **外循环（SFT → OPD → Online GRPO）** 实现 AI 部署中间层自主进化，内置自动 HTML+SVG 可视化大屏。

### 核心规划与文档索引

- **[90 天 CTO 总路线图（3 篇正交论文 × 商业交付 × 实习生分工）](evoinfra/ROADMAP.md)** —— Paper 1（`EvoDeploy` Training-Free Framework）、Paper 2（`EvoDeploy-Bench`）、Paper 3（`InfraWM` SFT/OPD/RL Training）与 90 天滚动计划
- **[任务 Scope、边界规格与竞品定位（SCOPE）](evoinfra/SCOPE.md)** —— 六大 Infra 优化问题域、无损/有损/应用层红线、FreeToken / Mem0 / OpenEvolve Harness 工单拆解、BP 竞品矩阵与外部 Infra Benchmark 对标
- **[架构与三阶段设计文档](evoinfra/DESIGN.md)** —— IWM 双循环协议、`training_free → sft → rl` 三阶段门禁、54153（2×A100）物理隔离双卡拓扑与自动可视化
- **[实习生招聘 JD（4 岗）](evoinfra/RECRUITING_JD.md)** —— 系统/多引擎评测、语料/基线评测、IWM 后训练（SFT/OPD/RL）、全栈可视化与开源生态
- **[IWM 交互式概念与架构可视化（HTML）](evoinfra/docs/evoinfra_idea_visual.html)** —— 交互式切换 Steer / Critique / Distill 三大挂载点与实测帕累托前沿
- **[54153 双卡真机实测汇报（2026-12-05）](evoinfra/docs/54153_showcase_20261205.md)** · **[交互式对比大屏（HTML）](evoinfra/docs/54153_showcase_dashboard.html)** —— Case 2 S2 代码补丁演化仅用 93.3s GPU1 卡时拿下 E2E -35.9%、TTFT -77.7%、VRAM -12.9%（-8.76 GB）新帕累托前沿

### 快速启动

```bash
# 运行全部单元测试（EvoInfra 35 + Autotune 328）
python3 -m unittest discover -s evoinfra/tests -t .
python3 -m unittest discover -s autotune/tests -t .

# 离线一键消融并自动生成 HTML + SVG 可视化对比大屏
python3 -m evoinfra ablate --workload agent_tool --rounds 2 --candidates 2 --out /tmp/evoinfra_ablate

# 54153 双卡联调（GPU0: Qwen3.5-4B, GPU1: vLLM 0.30.0 真机验证）
./evoinfra/scripts/server_54153.sh status
./evoinfra/scripts/server_54153.sh sync
./evoinfra/scripts/server_54153.sh tunnel
python3 -m evoinfra run --config evoinfra/configs/case2_s2_patch_54153.json
```

---

## 背景与前期基线归档

最近有一些任务发你一份研究计划，先简单说下背景：我们要做一个模型部署的评测基准，专门比较 KV 缓存、多级缓存、CPU/GPU 数据搬运这些"中间层"怎么优化，能让大模型跑得更快、更省显存。模型和效果都固定不动，对比三种做法：人工调参、Codex，还有我们自己做的智能体，目标是看自己的智能体能不能比 Codex 强。我们三个人一人负责一个方向。

你可以负责 LLM 方向吗，先用 Qwen3-8B，另外还要把评测入口搭起来。下周可以先做两件事：用 vLLM 把 Qwen3-8B 在我们机器上跑通，再在"高并发短对话"和"智能体工具调用"这两种请求上跑一版基线，记下时延和显存。下周就可以讲讲这个基线结果。

这个是做AI自动模型部署

openevolve 就是让AI这种智能体自动设计优化的时候可以参考上面那个github项目

## 文档索引

- [启动运行方案（LLM · Qwen3-8B · 首周）](docs/run_plan.md) —— 结论、机器分配、D0–D5 步骤、验收标准与风险预案
- [汇报文档（2026-11-09）](reports/首周进展汇报_20261109.docx) —— 面向非专业听众的两页说明（[Markdown 版](reports/首周进展汇报_20261109.md)）
- [已有实验结果（2026-11-09）](reports/已有实验结果_20261109.html) —— 只列已完成实验的结果汇总，网页版（[PDF](reports/已有实验结果_20261109.pdf) / [docx](reports/已有实验结果_20261109.docx) / [Markdown](reports/已有实验结果_20261109.md)）
- [汇报幻灯片（2026-11-09）](reports/deck_20261109.html) —— 进展汇报 13 页（含背景/计划）；PDF 版：[deck_20261109.pdf](reports/deck_20261109.pdf)
- [结果幻灯片（2026-11-09）](reports/results_slides_20261109.html) —— 只放已完成的实验结果，9 页（← → 翻页 / F 全屏 / P 打印）；PDF 版：[results_slides_20261109.pdf](reports/results_slides_20261109.pdf)
- [实验总览（2026-11-08）](docs/experiments_summary_20261108.md) —— 所有实验结果一页汇总（建议先读）
- [首周基线报告 v1.1](docs/baseline_v1.md) —— 两类负载实测数据、结论、限制与复现命令
- [实验：冷启动 TTFT + prefix caching 开/关](docs/exp_20261108_prefix_cache.md) —— 多轮工具调用下 15.5× TTFT 收益与冷启动记账口径
- [实验：参数扫参](docs/exp_20261108_param_sweep.md) —— block-size / batched-tokens / max-num-seqs 三组扫参与基线选择依据
- [实验：长上下文 KV 压力](docs/exp_20261108_long_context.md) —— 16×28.7K 超池场景、无抢占、准入排队与 prefill 瓶颈
- [接口自测记录](docs/selftest_20261108_interfaces.md) —— 内容保真 / 1 万条时序 / 故障注入 / 可复现性
- [实验：插桩开销 A/B](docs/exp_20261108_instrument_overhead.md) —— 时延 +0.17%、内存 +19MB（阈值 ≤2% / ≤1GB）
- [实验：跨适配器一致性](docs/exp_20261108_cross_adapter.md) —— httpx/urllib 两实现、串行逐字节一致、并发批组成漂移
- [实验：真实 τ-bench 轨迹](docs/exp_20261108_tau_bench.md) —— 真实任务/标注动作/真实观测，TTFT 43.8ms、前缀命中 97.8%
- [实验：真实 SWE-bench 长上下文](docs/exp_20261109_swe_bench.md) —— 50+10 条真实 issue，8.11 req/s、TTFT 62.7ms
- [AI for AI Infra Harness v0.5 首轮结果](reports/ai4ai_harness_v0.5_results_20261114.md) —— 自迭代 loop、lesson 生效、延迟 -17.3% / 显存 -8.0% 两个 Pareto 点
- [Harness v0.5 一页汇报（HTML）](reports/ai4ai_harness_v0.5_summary_20261115.html) —— 组会用汇总（[PDF](reports/ai4ai_harness_v0.5_summary_20261115.pdf) / [文字稿](reports/ai4ai_harness_v0.5_summary_20261115_script.md)）
- [strict 无损诊断与 batch 边界](reports/ai4ai_harness_v0.5_strict_diagnosis_20261114.md) —— `batch>8192` 即非全量 strict；`8192` 下 120/120 通过
- [agent_tool 调参平台期](reports/ai4ai_harness_v0.5_agent_plateau_20261114.md) —— 6 个邻近配置 E2E 跨度 0.8%，-38% 收益可复现
- [跨批次稳定性复核](reports/ai4ai_harness_v0.5_crossbatch_20261114.md) —— 显存 -8.0% 三批可复现；E2E 只在噪声内；否掉一个假收益
- [long_context 覆盖](reports/ai4ai_harness_v0.5_long_context_coverage_20261114.md) —— strict-safe 配置在长上下文下同样只赚显存（-7.7%）
- [起点代码与守卫](docs/start_code_20261108.md) —— engine/ 可改区边界、冻结/白名单校验、fork 迁移计划
- [任务 Checklist 与进度](docs/checklist_20261108.md) —— 文档任务逐条对照、现有实验结果、下一步优先级
- [服务器环境盘点](docs/server_inventory.md) —— 三台可达 GPU 机、权重位置、环境差距清单
- [基线配置与前期资料](docs/prior_art.md) —— 两套可直接复制的启动命令、参数表、LMCache / OpenEvolve
- [评测入口接口设计](docs/eval_harness_design.md) —— 统一数据/结果 JSON、适配器、插桩层、首周排期
- 计划原件：`模型部署中间层优化基准_研究实施计划.docx`

## 已验证配置（presets）

```bash
# 列出已验证配置（含 strict 状态与证据口径）
python3 -m autotune presets
python3 -m autotune presets --workload short_chat --json

# 把 preset 直接作为候选跑（会与 propose 的候选合并）
python3 -m autotune run --workload short_chat --preset short_chat_strict_safe_m78 \
  --gpu 1 --port 8011 --db /tmp/mvp.db --report-out /tmp/report.md \
  --model "$ZGCA_MODEL" --vllm-bin "$ZGCA_VLLM_BIN" --root "$ZGCA_ROOT"
```

| preset | workload | strict | 结论 |
|---|---|---|---|
| `short_chat_strict_safe_m78` | short_chat | **120/120 pass** | 显存 -8.0%、E2E 不退化（三批） |
| `short_chat_high_gain_c004` | short_chat | 115/120 partial | E2E -17%，只能标“非全量 strict” |
| `agent_tool_b16s24m85` | agent_tool | **60/60 pass** | E2E -38.3%、TTFT -81.1%、显存 0.0%（×2） |
| `agent_tool_c005` | agent_tool | untested | E2E -38.0%、TTFT -80.0%、显存 +3.6%（旧默认，对照） |
| `long_context_strict_safe_m78` | long_context | **10/10 pass** | 显存 -7.7%、E2E 持平 |

代码入口：`autotune/presets.py`（每条 preset 绑定指标 + 证据路径 + strict 状态）。

## 首周（2026-11-09 ~ 11-13）

- 主用机：`ssh -p 54153 root@115.190.90.101`（2×A100-80G，有外网；Qwen3-8B 已下载、vLLM 0.30.0 服务已冒烟通过）
- 交付：✅ 已完成——short_chat / agent_tool 基线各 3 次（见 [docs/baseline_v1.md](docs/baseline_v1.md)），评测入口最小闭环跑通，manifest 已冻结
- 54153 原 stage2 流水线已于 11-07 20:50 停止并留档可恢复（见 `docs/evidence/54153_stop_record_20261107/`）
- 29886（1×A100，vLLM 0.16.0）保留为跨版本对照机；29139（双卡 + LMCache）在权重搬运通道打通后进入第二阶段