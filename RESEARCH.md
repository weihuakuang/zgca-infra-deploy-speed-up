# EvoDeploy (Paper 1) — Research Harness Plan

> **Modality**: `hybrid` | **Machine Contract**: [harness.json](harness.json) | **Audit Log**: [AUDIT_LOG.md](AUDIT_LOG.md) | **Scope & Landscape**: [evoinfra/SCOPE.md](evoinfra/SCOPE.md)

## 1. 北极星目标与三篇论文边界
- **北极星目标**：在不微调任何模型权重（Training-Free）的前提下，构建零侵入、严格无损的双模型协同演化部署优化框架 **`EvoDeploy`**（本地 `4B/9B` 语法受限决策小模型 + 冻结前沿编程智能体 `Codex/AGY/Claude Code`），在 T1–T4 生产级部署负载（突发并发、多轮 Agent `tool_wait`、长上下文、稀疏 MoE 卸载）与 `vLLM/SGLang` 双引擎上，以等墙钟与等总成本（API $ + GPU $）系统性超越默认引擎、SMAC/TPE、裸跑前沿 Agent、纯确定性规则平替与原生 OpenEvolve。
- **三篇正交边界（严禁混写）**：
  - **Paper 1（本文 `EvoDeploy`）**：Training-Free 系统架构与 Harness 机制（受限 Action DSL、静态门禁、非参数硬件记忆 + HERO 重组、三级漏斗）。
  - **Paper 2（`EvoDeploy-Bench`）**：企业锚定无损评测基准与全基线大表（本文复用其冻结协议）。
  - **Paper 3（`InfraWM`）**：4B/9B 双头决策世界模型后训练（Critic 预训练 + SFT + Action-DSL OPD + Online GRPO）。

## 2. Stage 0: 问题建模、近 12 个月顶会拥挤度与止损线
- **问题建模 (Problem Formulation)**：给定冻结模型、固定硬件拓扑与带到达时间/会话依赖/`tool_wait` 的真实负载轨迹，在严格逐 token 无损门禁 $\mathcal{G}_{\text{strict}}(x)=1$ 与等墙钟/等总美元预算约束下，于联合流形 $x \in \mathcal{S}_1 \times \mathcal{S}_2$（引擎参数 × 白名单中间层代码块）中最大化延迟–吞吐–显存帕累托前沿。
- **核心前提假设 (`A1–A3`)**：
  - `A1`（已获 pilot 证据）：纯 S1 调参在 Agent 负载上迅速遇到平台期（实测 6 个邻近配置 E2E 跨度仅 `0.8%`），必须跨入 S2 中间层代码演化。
  - `A2`（已获反面 pilot 证据）：未训零样本 4B 在自由 Chat-JSON 模式下会幻觉非法字段并误导大模型（54153 Case 1 误导至 `seqs=8`），证明语法受限 Action DSL (`guided_json`) 与物理门禁是 Training-Free 成立的必要前提。
  - `A3`（外部文献 + 内部证据）：裸跑前沿 Agent 与原生 OpenEvolve 浪费大量 GPU 卡时于重启、弱链回归与丢弃 `best-seen` 状态（`InferenceBench 2026.05` 实证同预算输给 SMAC/TPE `8.08×` vs `11.53×`）。
- **近 12 个月顶会拥挤度与差异化切口**（详见 [evoinfra/SCOPE.md](evoinfra/SCOPE.md) §6–§7）：
  - **高拥挤赛道**：`InferenceBench (2607.20468)`、`Infrathon (2611.11995)`、`ServerBench (2611.06841)`、`LMSysDojo (2612.lmsysdojo)`、`A2Optimizer (2611.36831)`、`RSInfer (2612.05815)`、`μSmith (2612.02898)`、`Evolving Infra (2611.12304)`。
  - **精准卡位**：区别于需重训的 `LMSysDojo`（Analysis RL）、需手工建仿真器的 `A2Optimizer`、需重构引擎的 `RSInfer`/`μSmith` 以及人工手写运行时系统 `Evolving Infra`；`EvoDeploy` 主打 **零训练、零侵入现有上游引擎、S1+S2 联合无损演化与总成本最优**。
- **Kill Criteria（止损死刑线，经 Codex 两轮审稿收敛锁定）**：
  1. **Kill Criterion 1（M2 语义决策净增量）**：在完全相同 SLM checkpoint、Prompt、Schema、重试上限下，`evodeploy-guided-dsl` 必须同时在 ① 等实耗美元/等墙钟 holdout 帕累托超体积（HV）上击败 `evodeploy-chat-json-4b` 与强竞争确定性平替 `evodeploy-heuristic-only`（**Roofline 瓶颈路由 + UCB1 Bandit**，共享完全相同的 Typed Action DSL + StaticGate + 25s 冒烟，零小模型）；且 ② 在 **Paired Same-State Legal-Proposal Audit**（从相同中间 Archive 状态对比合法动作的真机回放增量）上显现正增量；否则降级或收缩 M2 主张，转入 Paper 3（`InfraWM`）。
  2. **Kill Criterion 2（M4 Critique 统计与轨迹双门禁）**：采用分层事后 Shadow Replay（Stage-0 被拒 15–20% + Stage-1 冒烟被拒 15–20% + Stage-1 通过 100%）计算一致比值 IPW（Hájek-type）假阴性率 `FRR` 的 run 级 cluster-bootstrap 95% CI 上界 `<= 25%`（附 `evodeploy-random-prune` 对照），**且**轨迹级终值相比 `evodeploy-soft-rank / no-critique` 损失 `Δ_traj <= 2% HV`；否则将 Critique 从硬丢弃切换为软排序优先队列。
  3. **Kill Criterion 3（S1×S2 非加性联合交互）**：联合演化必须在等预算下超越 `evodeploy-s1-only`、`evodeploy-s2-only`、`evodeploy-sequential-s1-then-s2` 与 `evodeploy-alternating-s1-s2`，并由一张 **冻结 S1 × S2 交叉评估矩阵** 证明存在非加性交互增益。

## 3. Stage 1: 基线锚定与绝对公平评测协议（Codex 强化版）
- **Declared Invariant Envelope $\mathcal{E}$ 无损契约（`D12` 收口）**：严禁宣称“数学全局无损”；严格表述为**声明不变性包络 $\mathcal{E}$ 下的可验证逐 token 回放无损**（冻结模型/精度/tokenizer/template/greedy $T=0$/`VLLM_BATCH_INVARIANT=1`，所有方法对照同一冻结参考输出，零有损近似）。
- **锁定 2×A100 资源对等契约（`D3/D10` 收口）**：
  - 严格锁定单卡 **GPU1 评测并发 = 1**（堵死多卡并行漏洞）；
  - 双上限 `(T_max, B_max)` + **全程计费**：`EvoDeploy` 独占 GPU0 按全程墙钟 × 公开云 $/hr 计入总账，基线可将等额美元投入更多前沿模型 API；所有重试、编译、引擎冷启动全部计费；M3 记忆库每轮**冷启动清零**；Shadow-Audit 严格离线事后运行、零泄露给搜索循环；
  - 统一画 **Anytime HV 曲线**（横轴同时提供统一时间刻度与统一实耗美元刻度）。
- **帕累托目标与稳态口径（`D13` 收口）**：三轴固定为 **稳态窗口 `[t_warm, t_arr_end]` 内的 SLA 达标 Goodput × 含排队 E2E p99 × NVML 峰值显存**（冻结归一化尺度、最坏点 `r_ref` 与不可行/空前沿 `HV=0` 规则，同时保留 100% full-drain 无丢弃为 `G_strict=1` 门槛，并在 Tab. 2 同步展示原始固定显存/固定 SLA 切片）。
- **必跑强基线（`D1/D7/D8` 收口）**：① 默认引擎（`vLLM` / `SGLang`）；② 全空间 S1 搜参（`smac3-s1-full` / `evodeploy-s1-only`）；③ 串行/交替基线（`s2-only` / `sequential-s1-then-s2` / `alternating-s1-s2`）；④ **强竞争平替 `evodeploy-heuristic-only`**（Roofline 路由 + UCB1 Bandit + 同 Typed DSL/StaticGate/25s 冒烟，零小模型）；⑤ 裸跑前沿 Agent（`Codex` / `AGY` / `Claude Code`）；⑥ **绝对对等版 `openevolve-deploy-matched`**（同 Codex 执行器、同每轮候选数、同 `EVOLVE-BLOCK`、同 StaticGate、同 25s 冒烟与同预算）+ **M3 2×2 因子实验**（`Memory {Off, On} × Recombination {均匀子编辑交叉 vs HERO 属性重组}`）。
- **防泄漏迁移与统计协议（`D5/D14` 收口）**：Dev/Holdout 严格要求**模板族与会话完全不相交**；所有 Prompt/DSL/Roofline/阈值仅在 `(vLLM, Qwen3-8B, Codex)` dev 锁定；SGLang 仅允许经 diff 审计的机械适配器；预锁联合多轴迁移组 **`(SGLang, Qwen3.6-35B-A3B, AGY)`**；C4 诚实表述为**3-run 描述性迁移证据**（公开全部配对单次结果与 min-max），并用**连续时间块自助法（contiguous time-block bootstrap）**替代 i.i.d. session bootstrap。

## 4. Stage 2: 方法模块（3 层抽象）与预注册预测
- **M1 统一 S1+S2 流形与 `EVOLVE-BLOCK`/Roofline StaticGate**：块级可演化边界 + AST 安全检查 + 显存物理硬上限。
- **M2 语法受限 Typed Action DSL（`guided_json`）**：动态绑定 `allowed_knobs` / `whitelist_paths`，预测 `dsl_valid_rate` 提升 ≥ +25%，彻底消除 Case 1 类误导。
- **M3 非参数硬件记忆 + HERO 跨代子编辑重组**：AST 常量画像 + 对比经验 + 多岛屿隔离迁徙 + HERO 子编辑重组，破 OpenEvolve “一坏拖三好”短板。
- **M4 三级无损验证漏斗**：Stage 0（StaticGate + 0-GPU Critique fast-retry）→ Stage 1（worktree 25s 冒烟 + strict 抽检）→ Stage 2（独占 GPU 全量回放）+ `Absolute Best` 保底；配套 Shadow-Eval 审计假阴性率。

## 5. Stage 3: 论文 7 章骨架、Claim-to-Evidence 矩阵与 6 条审稿防御 (`D1–D6`)
- **章节与主图表**：
  - `§1 Intro` → **Fig. 1 (Teaser)**（漏斗省卡时 + E2E×VRAM 帕累托前沿）
  - `§2 Problem & Failure Analysis` → **Fig. 2**（S1 调参平台期 / `batch>8192` strict 边界 / Chat-JSON 幻觉诊断）
  - `§3 EvoDeploy Architecture` → **Fig. 3**（双模型内循环 + 三级漏斗 + 3 Hooks）
  - `§4 Setup & Protocol` → **Tab. 1**（T1–T4 负载、模型、引擎与门禁总表）
  - `§5 Main Results` → **Tab. 2**（全基线主表）+ **Fig. 4**（等墙钟/等美元加速曲线）+ **Tab. 3**（跨执行器/跨架构/跨引擎泛化）
  - `§6 Ablations, Probes & Case Studies` → **Tab. 4**（Leave-One-Out 消融 + `Heuristic-Only` + Critique 假阴性审计）+ **Fig. 5**（真实演化 Roofline 策略 Diff 拆解）
  - `§7 Related Work, Limitations & Conclusion`（明确零样本边界，自然衔接 Paper 3 `InfraWM`）
- **高频致命攻击正文前置拆弹表（`D1–D14`，已由 `rh debate` 自动合并进 `harness.json -> story.preemptive_defenses`）**：
  - `D1 / D9`（Fatal/Major）：用强竞争 `Roofline+UCB1` Typed-DSL 平替 + **Same-State Legal-Proposal Audit** 剥离“语法合法”与“语义选动作质量”（§3.2 & §6 Tab. 4）；
  - `D2 / D8`（Fatal）：与绝对对等版 `openevolve-deploy-matched` 公平对抗 + **M3 2×2 因子实验**（`Memory × HERO vs 均匀交叉`）（§1 & §5 Tab. 2 & §6 Tab. 4）；
  - `D3 / D10`（Fatal/Major）：锁定 2×A100 资源对等契约（GPU1 并发=1、GPU0 全程按云单价计费、基线等额转 API 预算、冷启动清零记忆 + Anytime 实耗美元/时间曲线）（§4 & §5 Fig. 4）；
  - `D4 / D11`（Major）：分层事后 Shadow Replay 算一致比值 IPW（Hájek）FRR ≤ 25% + 轨迹终值退化 ≤ 2% HV + Random-Prune 对照（§3.4 & §6 Tab. 4）；
  - `D5 / D14`（Major）：模板族+会话双隔离 + 机械式 SGLang 适配器 diff 审计 + 预锁多轴组 `(SGLang, Qwen3.6-35B-A3B, AGY)` + 3-run 描述性迁移表 + 连续时间块自助法 95% CI（§4.3 & §5 Tab. 3）；
  - `D6`（Recurring）：将 Case 1 自由 Chat 4B 失败升格为 §2 诊断发现，并以 `guided_json` 恢复曲线闭环（§2 & §6）；
  - `D7`（Major）：补 `s2-only / sequential / alternating` 基线 + 冻结 S1×S2 交叉评估矩阵证明非加性交互（§2 & §6）；
  - `D12`（Fatal）：精准收窄 `G_strict` 为“声明不变性包络 $\mathcal{E}$ 下的可验证回放无损”（§4.1 Tab. 1）；
  - `D13`（Major）：帕累托吞吐轴改用稳态窗口 `[t_warm, t_arr_end]` SLA-Compliant Goodput + 冻结 `r_ref` 与 `HV=0` 规则（§4.2 & §5 Tab. 2）。

## 6. 锁定前已获真机实证锚点（2×A100-80GB Testbed, `vLLM 0.30.0`, 2026-12-05）
> 详见 [evoinfra/runs/tier1_external_benchmarks_54153_20261205.md](evoinfra/runs/tier1_external_benchmarks_54153_20261205.md)（全部为真机实测，零 Mock）。

1. **M2 语法受限 DSL (`guided_json`) 恢复实证**：在 `agent_tool` 负载上，自由 Chat-JSON 零样本 4B 误导至 `seqs=8`（reward `+0.0125`）；启用动态 `guided_json` Action DSL + 0-GPU Critique 后，Round 0 直接零成本拦截低效方案、Round 1 命中 `seqs=32`，**TTFT p99 降 `80.5%`（`384.4 ms`）、E2E p99 降 `38.2%`（`2103.0 ms`）、reward `+0.3576`、总耗时 `74.6s`、`$0.00` 外部 API**；同步测得强确定性基线 `Heuristic-Only` 达 `+0.3645`，印证 `A1`：纯 S1 调参上限窄，`EvoDeploy` 核心胜场在 S2 中间层代码演化。
2. **外部 Benchmark #1/#2 — Infrathon `Concurrent Agent Serving` + ServerBench `dollars_per_dollar`（纯 S2 透明网关自动化演化）**：不动固定 `vLLM 0.30.0` 一行引擎代码/权重，GPU0 `Qwen3.5-4B`（`guided_json`）在 48 路异构多轮编码 Agent（每轮独立 seed，100% 1-to-1 审计通过）上自动演化出 **解耦活跃会话与在途并发（`K_prog=24 / K_inf=16`）+ 优先级调度策略（`deepest_turn_first` / `shortest_prompt_first`）**：Prefix 命中率由 **`0.73% → 73.05%`**，抢占归 **`0`**，**`valid_steps/min` 提至 `574.81`（`1.84×`）**，**ServerBench SLO 达标经济收益飙升 `25.0×`（`$0.1688 → $4.2193 / $`）**，全程 `$0.00` 外部 API。
3. **外部 Benchmark #3 — Infrathon `LMCache KV Block Transfer`（官方 155-case 全集 × 3 trials 位精确评测）**：经 5 轮真机画像驱动演化（[lmcache_kernel_v006.cu](evoinfra/external_benchmarks/lmcache_kernel_v006.cu)），全集综合分由官方种子 **`43.95` → `62.71`（`+42.7%` / `1.43×`）**，其中 `overlap` **`+158.3%`（`2.58×`、`olmo2-13b` 单例 `12.8×` 且前景算力损耗归 `0.00`）**、`host-duplex` **`+60.2%`**、`device` **`+13.5%`**。
4. **外部 Benchmark #4 — InferenceBench Scenario C & D（官方 `evaluate.py`）**：实机复现论文中“错误先验关掉 `prefix_caching` 导致所有 Agent 输给默认 vLLM（`-4.9%`）”的经典陷阱；修正后在 Scenario C（高并发）上 **BF16 严格无损（`1.8552`，三 profile 全胜）** 与 **IB 合规 FP8 KV（`1.8840`, `+2.23%`）** 双双反超 `vLLM Default (1.8429)`；Scenario D（4096/2048）上 **BF16 严格无损（`3.3838`, `+1.92%`, 4/4 greedy 一致）** 同时反超 `vLLM Default (3.3201)` 与有损 `FP8 KV (3.3476, 3/4 greedy)`。
5. **外部 Benchmark #5 — LMSysDojo `vLLM #4696` 前缀哈希热点**：在 `vLLM 0.30.0` 上实测 32K 长度 `O(L^2)` 需 `453.94 ms`、`vLLM 0.30.0 sha256` 需 `3.58 ms`，零依赖 `uint32 array + blake2b` 进一步降至 `1.46 ms`（较当前 vLLM 再快 `2.5×`）。
6. **长上下文双场景无损验证（世纪互联缩比原型）**：在 `vLLM 0.30.0` 实机修复 BPE 标定（`POST /tokenize` 误差 `0.01%–0.2%`）与 Prometheus `/metrics` 命中率采集后，实测 `first_read`（0% 命中、`2489 ms` @24K）vs `follow_up`（`99.0%–99.7%` 命中、`88–92 ms` @24K、**~28× 加速**），30/30 PASS、100% QA 准确。
