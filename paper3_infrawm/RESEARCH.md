# Paper 3 (`InfraWM`) — Research Harness Plan

> **Modality**: `training` | **Machine Contract**: [harness.json](harness.json) | **Audit Log**: [AUDIT_LOG.md](AUDIT_LOG.md)
> **Target Venues**: ICML / NeurIPS / ICLR (Algorithm & Post-Training Main Track)
> **Hardware Testbed**: `54153` (`2×NVIDIA A100-SXM4-80GB`, VEPFS `/vepfs-mlp2/xts001/400119/zgca-deploy-bench`, local `Qwen3.5-4B`, `Qwen3-8B`, `Llama-3.1-8B-Instruct`, `Qwen3.6-35B-A3B`)

---

## 1. 北极星目标与省 Token 纪律
- **北极星目标**：针对 Paper 1（*EvoDeploy*）在真实 `2×A100-80GB` 全栈计费下暴露的**零样本 4B 小模型双重失败**（KC1：规划落后确定性 `Roofline+UCB1`；KC2：未校准硬 Critic 3/4 轮误杀有效补丁致总成本暴涨 `3.36×`），构建面向真实硬件部署优化的后训练双头世界与决策模型 **`InfraWM`**（`Calibrated Dual-Head Critic Pretraining` + `Privileged-Telemetry On-Policy Distillation (PT-OPD)` + `Calibration-Aware Hardware-Grounded GRPO & Cost-Aware Routing`）。在**与 Paper 1 完全一致的全栈计费（GPU0 + GPU1 + API $）与严格无损门禁**下，证明后训练后的 `Qwen3.5-4B` 能以 `<50ms` 批量预筛多候选 S2 源码补丁，显著击败轻量表格/代码嵌入代理（`XGBoost`、`Code-Embed Ridge`）、零样本 4B、以及 Paper 1 的 `Roofline+UCB1` 与 `EvoDeploy-Hybrid`，并零样本迁移至未见引擎（`SGLang 0.5.9`）与未见架构（`67GB Sparse MoE`）。
- **执行铁律**：
  0. 本立项与 Paper 1 根目录（已锁 `../harness.story.lock.json`）严格物理隔离；本目录须经 `rh debate` 盲审抗压并由研究者确认定位后再执行 `rh lock --project-dir paper3_infrawm`。
  1. 任何真机批量轨迹采集或训练前，先在 `harness.json -> experiments` 登记实验目标、对照、预算上限与验收门槛，并做 `--dry-run` 检查。
  2. 所有强基线（零样本 4B、`XGBoost/AST-RF`、`Code-Embed MLP`、Paper 1 `Roofline+UCB1`、`EvoDeploy-Hybrid`）在 `dev` 与 `holdout_test` 上严格隔离；跨引擎（`SGLang`）与跨架构（`67GB MoE`）仅作为严格零样本测试集，严禁参与训练或调参。
  3. **禁止“重炮打蚊子”**：每一个神经模块（Dual-Head Critic、PT-OPD、CA-GRPO、Cost-Aware Router）必须提供同输入、同预算的非神经/轻量消融对照，反例直接作为正文边界发现。

---

## 2. Stage 0: 问题建模、文献调研、顶会态势与止损线

### 2.1 问题建模 (Problem Formulation)
给定冻结基础模型 $M$、上游推理引擎 $E \in \{\text{vLLM}, \text{SGLang}\}$、真实硬件拓扑 $H$（`2×A100-80GB`）及多轮 Agent 负载轨迹 $W$，系统处于当前部署状态 $s_t = (x_t, \tau_t, \mathcal{M}_t)$（包含当前 $\mathcal{S}_1$ 参数与 $\mathcal{S}_2$ 中间层源码、Prometheus/NVML 真实硬件遥测 $\tau_t$ 与历史对比记忆）。我们联合优化双头本地小模型 $f_\theta = (\pi_\theta, V_\theta)$（底座 `Qwen3.5-4B` + LoRA）：
1. **World-Model / Calibrated Critic Head $V_\theta(s_t, \Delta c)$**：给定遥测状态 $s_t$ 与候选 $\mathcal{S}_2$ 源码补丁 diff $\Delta c$，在 `<50ms` 内联合预测连续帕累托增量与校准风险概率
   $$V_\theta(s_t, \Delta c) = \bigl(\hat{\Delta \mathrm{HV}},\; \hat{\Delta \mathrm{TTFT}}_{p90},\; \hat{p}_{\mathrm{strict}},\; \hat{p}_{\mathrm{improve}}\bigr),$$
   用于在 GPU1 真机验证前对前沿大模型批量生成的 $K \in \{8, 16, 32\}$ 个候选补丁执行**校准风险门控与 Top-$k$ 批量预筛**。
2. **Action-DSL Policy & Cost-Aware Routing Head $\pi_\theta(a_t, r_t \mid s_t)$**：在语法受限 Typed Action DSL 空间输出下一步演进动作 $a_t$ 与路由决策 $r_t \in \{\text{direct\_apply}, \text{steer\_codex}, \text{steer\_agy}, \text{batch\_prescreen}, \text{early\_stop}\}$。
3. **优化目标（全栈净成本约束）**：在满足严格无损门禁 $\mathcal{G}_{\mathrm{strict}}(x; W, \mathcal{E}) = 1$ 的前提下，最大化端到端 3D 帕累托超体积 $\mathrm{HV}_3(\mathcal{P})$ 同时最小化包含本地 GPU0 驻留计费的**全栈美元成本** $C_{\mathrm{total}} = C_{\mathrm{API}} + \frac{t_{\mathrm{GPU1}}}{3600} r_{\mathrm{A100}} + \mathbb{I}[\text{SLM}] \frac{t_{\mathrm{wall}}}{3600} r_{\mathrm{A100}}$。

### 2.2 核心前提假设 (`A1..A3`)
- **`A1`（零样本 SLM 双重失败的真实性 — 已由 Paper 1 真机证实）**：在 `2×A100-80GB` 全栈计费下，未训练零样本 `Qwen3.5-4B` 规划落后确定性 `Roofline+UCB1`（HV `0.1866 vs 0.2184`，成本 `$0.650 vs $0.416`），硬 Critic 3/4 轮误杀有效补丁导致总成本暴涨 `3.36×`（`$1.396`）。
- **`A2`（代码语义理解对跨栈风险预测的必要性）**：纯遥测+浅层 AST 统计的轻量表格代理（`XGBoost / LightGBM`）在同分布参数微调上有竞争力，但在**未见 $\mathcal{S}_2$ 源码补丁 diff（如状态机准入控制、KV 增长预留算式、队列优先级改动）及跨引擎迁移（`vLLM → SGLang`）**上缺乏代码语义泛化能力，导致排序相关性与校准度急剧下降。
- **`A3`（特权遥测在线蒸馏的样本效率优势）**：在每次真机验证耗费 `60–120s` GPU 时间的物理约束下，仅靠稀疏标量奖励的纯 RLVR/GRPO 样本效率过低且易产生过度自信；利用真机运行后暴露的**特权遥测事后归因（Privileged Telemetry）**构造高密 Token 级在线蒸馏信号（`PT-OPD`），可在千级真机轨迹规模内稳定训出超越 SFT 与纯 GRPO 的策略与校准头。

### 2.3 近 12 个月顶会投稿态势、出分偏好与定位指导

| 顶会 & 状态 | 相近投稿拥挤度 | 典型工作量标尺 (Bench/模型/消融) | 高分出分偏好 | 高频拒稿雷区 |
| :--- | :---: | :--- | :--- | :--- |
| **ICLR 2026 (`accepted / openreview`)** | **High**（OPSD / VOPD / 代码 Verifier 密集） | 2+ 基座规模或强跨域泛化、严格校准指标（ECE/Brier/AUROC）、非神经/轻量强对照 | 清晰的理论/校准损失构造（如 CAPO、OPSD）、样本效率分析、跨分布零样本迁移 | 仅报告准确率不报校准度（ECE）；拿未调优的零样本基线当稻草人；纯工程拼装无算法洞察 |
| **ICML 2025/2026 (`accepted / spotlight`)** | **High**（Critique-GRPO / ExecuCritic / World Feedback RL） | 阶梯式完整消融（SFT → OPD → RL）、统计置信区间、计算/美元等预算帕累托 | 将环境执行反馈从二值 pass/fail 升维到细粒度校准诊断与在线蒸馏（Critique-GRPO / ExecuCritic） | 仅在廉价 CPU 单测玩具基准上评测；忽略 Critic 自身推理算力成本；数据规模过小导致过拟合质疑 |
| **NeurIPS 2025/2026 (`accepted / submissions`)** | **Medium-High**（系统优化 Agent：LMSysDojo, InferenceBench, A2Optimizer） | 真实硬件端到端评测（非纯模拟器）、开源复现承诺、诚实边界与负结果分析 | 拒绝黑盒模拟器（真实硬件物理信号）、严格防数据泄露划分、可复现的成本-质量帕累托 | 用手工模拟器代替真机（sim-to-real gap）；把训练数据来源与测试堆栈混在一起造成泄露 |

- **定位指导 (Positioning Guidance)**：主投 **ICML / NeurIPS / ICLR 算法与后训练主会**。与现有三类热点形成锐利差异：
  1. 对比 **ExecuCritic / Critique-GRPO / CAPO**（纯 CPU 毫秒级单测代码生成，二值 pass/fail，无 GPU 成本账本）：我们面向**高成本物理硬件部署（单次验证 60–120s GPU）**，预测**连续多目标帕累托增量 + 无损风险概率**，且将 Critic 自身 GPU0 成本计入端到端账本；
  2. 对比 **LMSysDojo (2026)**（历史单 PR 文本分析 RL，无校准世界模型与实时部署全栈计费）与 **A2Optimizer (2026)**（依赖手工离散事件集群模拟器）：我们完全零模拟器、基于真实 GPU 遥测轨迹训练，并用 **Privileged-Telemetry OPD** 解决真机采样昂贵瓶颈；
  3. **反向传导必做底线**：必须纳入 **`XGBoost / LightGBM (Telemetry+AST)`** 与 **`Code-Embedding Ridge/MLP`** 作为 Critic 强非神经对照；必须构建 **`N ≥ 1,200` 条真机带标签轨迹库**（严格按未见补丁模板、未见负载、未见引擎/架构四重切分防泄露）；必须给出 **2 个小模型规模（`Qwen3.5-4B` 主线 + 轻量 `1.5B/3B` 或 `9B` 规模律对照）** 或跨家族验证。

### 2.4 Heilmeier 门禁 & 预注册 Kill Criteria
- **瓶颈**：零样本 4B SLM 缺乏真实硬件物理先验与概率校准，在全栈计费下做规划打不过确定性规则、做 Critic 误杀 75% 有效补丁。
- **差异**：首次将 **Code+Telemetry 校准双头世界模型（Critic Head）** 与 **特权遥测在线自蒸馏（PT-OPD）+ 校准感知真机 GRPO（CA-GRPO）** 结合，在真实 `2×A100-80GB` 全栈计费下实现 `<50ms` 批量代码补丁预筛与跨引擎零样本迁移。
- **预注册 Kill Criteria（任一触发即立刻止损或重构）**：
  - **KC-P3-1（神经 Critic vs. 表格/嵌入平替）**：在未见 $\mathcal{S}_2$ 代码补丁 diff 与跨引擎（`vLLM → SGLang`）测试集上，`InfraWM-Critic` 必须在 `Spearman ρ`、`AUROC`、`ECE (≤0.08)` 及 `Top-K` 预筛 Regret 上**显著击败 `XGBoost(Telemetry+AST)`、`Code-Embed MLP` 与零样本 4B**，且有效补丁误杀率从 Paper 1 的 `75%` 压降至 `≤10%`；否则收缩 Critic 适用范围或止损。
  - **KC-P3-2（全栈 GPU0 计费净反超 Paper 1）**：在完全相同的全栈计费口径（`GPU0 $1.64/hr + GPU1 $1.64/hr + API $`）下，端到端 `InfraWM-4B` 必须在 3 种子 Holdout 上**同时击败零样本 4B、Paper 1 确定性 `Roofline+UCB1` 与 `EvoDeploy-Hybrid`**（更高 3D HV 或同 HV 下更低总成本），证明后训练真正逆转了 Paper 1 的负结论。
  - **KC-P3-3（后训练阶梯归因）**：`Zero-Shot 4B → SFT → +Calibrated Critic → +PT-OPD → +CA-GRPO` 阶梯中每个模块必须带来可测量的增量；若 `PT-OPD` 不优于纯 `SFT` 或 `CA-GRPO` 破坏校准度，则直接剔除或转为正文反例。
  - **KC-P3-4（零样本跨引擎/跨架构迁移）**：仅用 `vLLM`（`Qwen3-8B / Llama-3.1-8B`）轨迹训练的 `InfraWM-4B` 在完全零样本的 `SGLang 0.5.9` 与 `67GB Sparse MoE` 上必须保持正的预筛加速与帕累托净收益（ECE 漂移有界）。

---

## 3. Stage 1: 数据底座、Baseline 锚定与评测协议锁定

### 3.1 真机轨迹与反事实数据底座（防过拟合与数据泄露）
1. **Stage-0 现有种子池**：Paper 1 已沉淀 `150` 条真机 A100 轨迹（用于验证导出器、特征管线与训练脚本冒烟，严禁作为论文最终训练集）。
2. **Phase-1 真机轨迹蓄水工厂（`54153` `2×A100-80GB`，目标 `N ≥ 1,200` 条真机验证轨迹）**：
   - **来源 A（真机演化与多候选展开）**：在 `vLLM 0.30.0` × (`Qwen3-8B`, `Llama-3.1-8B-Instruct`) 多负载切片（多轮 Agent Coding、突发高并发、工具等待长尾）下，每轮采样 $K=8$ 候选 $\mathcal{S}_2$ 补丁并全部走真机验证，天然产出同状态多候选排序对（Ranking Pairs）与正负风险标签。
   - **来源 B（受控负样本与反事实变异）**：通过 AST 语义扰动（调大准入阈值诱发 KV 抖动、破坏 headroom 预留诱发排队崩溃、越界批大小诱发 strict 漂移、OOM 配置）在真机上打标，将负样本/退化样本占比提升至 `35%–45%`，消除类别极度不平衡。
   - **来源 C（辅助冷启动语料，单独消融）**：从 `vLLM/SGLang` 开源性能 PR + 解析 Roofline 瓶颈题构建 `~2,000` 条 Action-DSL 冷启动样本（消融 `With vs. Without Aux PR SFT`）。
3. **严格四重防泄露切分**：
   - `Train`：`vLLM 0.30.0` (`Qwen3-8B`, `Llama-3.1-8B`), 训练集负载种子与补丁族；
   - `Val / Dev`：独立负载种子 + 保留补丁模板（用于超参、校准温度标定与 `bad+canary` 快循环）；
   - `Holdout-ID`：Paper 1 冻结的 3 种子 Holdout（`6026 / 7026 / 8026`，严格只触碰最终定稿）；
   - `Holdout-OOD (Zero-Shot Transfer)`：未见引擎 **`SGLang 0.5.9` RadixAttention** + 未见架构 **`Qwen3.6-35B-A3B (67GB Sparse MoE)`** + 未见执行器 **`AGY`**（零训练样本泄露）。

### 3.2 冻结强基线矩阵（Stage 1 锚定）

| Baseline 类别 | Arm 名称 | 描述与公平性口径 | 锚定目标 |
| :--- | :--- | :--- | :--- |
| **Paper 1 零样本 4B** | `zeroshot-4b-nocrit` / `zeroshot-4b-crit` | 冻结 `Qwen3.5-4B` (`guided_json`)，全栈 GPU0 计费 | 复现 Paper 1 KC1/KC2 失败基线（HV `0.1866/0.2079`, 成本 `$0.650/$1.396`, 误杀率 `75%`） |
| **Paper 1 无训练 SOTA** | `roofline-ucb1` / `evodeploy-hybrid` | Paper 1 冻结 3 种子 Holdout 与 SGLang 冠军基线 | 端到端必须正面反超的黄金标尺（vLLM Med HV `0.2045/0.2100`, 成本 `$0.314/$0.384`） |
| **非神经 Critic 平替** | `xgb-telemetry-ast` / `code-embed-mlp` | `XGBoost`（遥测+AST 特征）与冻结代码嵌入+Ridge/MLP 预测头 | 拆解“为何必须用 4B 读源码 diff 而非 1ms 表格模型”（KC-P3-1） |
| **标准后训练对照** | `sft-only-4b` / `standard-grpo-4b` / `uncalibrated-critic-4b` | 无特权遥测 OPD、无校准正则的标准 SFT / 标准 GRPO / 无校准 Critic | 严格隔离 `M1`（校准损失）、`M2`（PT-OPD）、`M3`（CA-GRPO+Router）单变量贡献 |

---

## 4. Stage 2: Claims、Contributions、方法模块与一致性预测

### 4.1 方法模块 (`M1..M3`)
- **`M1`（Calibrated Code+Telemetry Dual-Head Critic）**：共享 `Qwen3.5-4B` LoRA 编码 `(telemetry_state, S2_code_diff)`，挂接轻量多任务头输出连续增量与校准风险概率，联合优化 Huber + Pairwise Ranking + Brier/ECE 校准损失 + 风险门控阈值（Conformal/ECE 保证误杀率 $\le 10\%$）。支持 GPU0 上 `<50ms` 批量预筛 $K \in \{8, 16, 32\}$ 个候选补丁。
- **`M2`（Privileged-Telemetry On-Policy Distillation, PT-OPD）**：在学生 on-policy 演化轨迹上，构造“观测到真机事后遥测与反事实归因”的特权教师，对学生 Action-DSL 分布施加 Token 级前向/逆向 KL 在线蒸馏，将昂贵的单次真机标量反馈转化为高密度策略梯度。
- **`M3`（Calibration-Aware Hardware-Grounded GRPO & Cost-Aware Routing, CA-GRPO）**：在组相对奖励中显式嵌入**全栈美元成本惩罚（GPU0+GPU1+API）**与**校准一致性项**，联合训练策略头与路由头（动态决定直接应用、调用 Codex/AGY 单次生成、批量生成+Critic 预筛或早停）。

### 4.2 预注册一致性预测 (`PRED-P3-*`)

| `PRED_ID` | 模块 | 正向预期 | 内部探针 (`probes`) | 控制边界 |
| :--- | :--- | :--- | :--- | :--- |
| `PRED-M1-CRITIC` | `M1` Calibrated Critic | 未见 S2 diff 上 `AUROC ≥ 0.85`, `Spearman ρ ≥ 0.70`, 击败 `XGBoost` $\ge +0.10$ `ρ` | `ECE ≤ 0.08`; 有效补丁误杀率从 `75%` 降至 `≤ 10%`; 批量预筛 `K=16` 延迟 `< 50ms` | GPU0 推理增量成本 `< $0.03/run` |
| `PRED-M2-OPD` | `M2` PT-OPD | 相同真机轨迹数下 Action-DSL 策略 HV 超过 `SFT-only` 与 `Standard-GRPO` $\ge +0.02$ | Token-level KL 收缩 + 合法 Action 率 `100%` + 少于 `50%` 真机样本即收敛 | 无 Canary 回归（退化 `≤ 0.005` HV） |
| `PRED-M3-E2E` | `M1+M2+M3` Full `InfraWM-4B` | 3 种子 Holdout 中位 HV 超过 Paper 1 `EvoDeploy-Hybrid` (`0.2100`) 且全栈总成本（含 GPU0）持平或更低 | 批量预筛剪枝率 `≥ 70%`；路由命中高 ROI 动作率提升 | 严格无损合规率 `100%`；跨引擎 `SGLang` 零样本保持正收益 |

---

## 5. Stage 3: 论文骨架、实验矩阵与正文前置拆弹 (`D1..D6`)

| Claim ID | 核心主张 | `EXP_ID` | 对应图表 |
| :--- | :--- | :--- | :--- |
| **C1** | `InfraWM-Critic` 在未见 S2 源码 diff 与跨引擎上击败 `XGBoost`/嵌入代理与零样本 4B，并将误杀率压至 `≤10%` | `EXP-P3-CRITIC` | Table 1 + Fig 2 (Reliability Diagram & ECE) |
| **C2** | `PT-OPD + CA-GRPO` 显著提升样本效率与帕累托质量，阶梯消融逐级单调递增 | `EXP-P3-LADDER` | Fig 1b / Fig 3 (Stepwise Ladder & Sample Efficiency) |
| **C3** | 端到端 `InfraWM-4B` 在**含 GPU0 计费的全栈对等口径**下逆转 Paper 1 负结论，击败 `Roofline+UCB1` 与 `EvoDeploy-Hybrid` | `EXP-P3-E2E` | Table 2 + Fig 1a (Full-Stack Cost–HV Pareto) |
| **C4** | 零样本跨引擎（`SGLang 0.5.9`）、跨架构（`67GB MoE`）与跨执行器（`AGY`）物理迁移成立 | `EXP-P3-TRANSFER` | Table 3 + Fig 4 (OOD Transfer & Case Studies) |

### 高频审稿攻击前置拆弹表（初版，待 `rh debate` 盲审抗压升级）
- **`D1` (`fatal/recurring`)**：*为何不用 1ms 的 XGBoost / LightGBM 替代 4B 神经网络做 Critic？* → 正文设置 `XGBoost(Telemetry+AST)` 与 `Code-Embed MLP` 强基线，明确展示表格模型在同模板 S1 参数上接近、但在**未见 S2 源码 diff 与跨引擎迁移**上崩溃的对比曲线。
- **`D2` (`fatal/recurring`)**：*GPU0 跑 4B 模型本身要烧卡费，省下的 GPU1 卡时是否抵得过 GPU0 租金与训练摊销？* → 严格沿用 Paper 1 全栈账本（GPU0 按整段墙钟 `$1.64/hr` 计费），并单独汇报离线训练一次性 GPU-h 成本与部署复用回本周期（Break-even deployments）。
- **`D3` (`fatal/recurring`)**：*真机轨迹样本量有限（千级），4B 模型是否只是记住了模板而非学到硬件物理？* → 强制执行四重隔离切分（未见源码补丁模板、未见负载种子、未见 `SGLang` 引擎、未见 `67GB MoE` 架构），并汇报 OOD ECE 与排序相关性。
- **`D4` (`major/recurring`)**：*Privileged-Telemetry OPD 与普通 OPSD / SFT / GRPO 的本质区别是什么？* → 在完全相同的真机轨迹预算下做受控四臂消融（`SFT` vs `Standard GRPO` vs `Unprivileged Self-Distill` vs `PT-OPD` vs `PT-OPD+CA-GRPO`）。
- **`D5` (`major/recurring`)**：*为什么只测单个 4B 模型，小模型规模律如何？* → 补充轻量底座对照（如 `1.7B/3B` vs `Qwen3.5-4B` vs `8B/9B` 离线 Critic/Policy 规模律）与多随机种子 95% CI。
