# EvoDeploy · 90-Day CTO Master Roadmap（3 篇正交论文 × 商业交付 × 团队与实习生编制）

> 定位：**灵境开物 / AI4AI 团队**核心技术底座  
> 架构主线：**`EvoDeploy`**（*Evolving Deployment Infra Optimization*，双循环协同演化框架；代码包暂沿用 `evoinfra/`）× **`InfraWM` / IWM**（本地 4B/9B 自进化系统世界模型撬动 Codex / AGY 等前沿大模型）  
> 目标：90 天内同步交付 **3 篇正交顶会论文（`EvoDeploy` / `EvoDeploy-Bench` / `InfraWM`）** + **商汤/世纪互联客户落地** + **¥30M 融资技术尽调包**。  
> 配套规格：详见 [SCOPE.md](SCOPE.md)（六大 Infra 问题域边界、FreeToken / Mem0 / OpenEvolve 落地工单、BP 竞品矩阵与外部 Bench 对标）及 [DESIGN.md](DESIGN.md)。

---

## 1. 三篇论文正交矩阵（切口零重叠、互相引用背书）

| 论文编号 | 暂定标题与定位 | 目标顶会 | 核心科学贡献（严格边界，互不踩脚） | 关键主表 / 必杀图 |
|---|---|---|---|---|
| **Paper 1** | **`EvoDeploy`: A Training-Free Dual-Model Co-Evolution Framework for AI Deployment Optimization** | MLSys / OSDI / SOSP（系统与 Agent 架构篇） | **不依赖小模型微调**，聚焦系统级非参数机制：<br>1. 统一 S1（参数）+ S2（白名单代码补丁）流形与 AST/Roofline 静态门禁；<br>2. **Typed Action DSL + vLLM `guided_json` 语法受限解码**（动态绑定 `allowed_knobs` / 白名单，零训练根除小模型非法参数幻觉）；<br>3. 非参数 IWM 记忆支点（AST 常量画像 + 对比经验 + **HERO 细粒度跨代编辑重组**）；<br>4. 0-GPU Critique fast-retry 漏斗 + 两级隔离 Worktree 真机验证器，实证在零训练条件下大幅压降 GPU 试错卡时并在 S2 代码演化上超越原生 OpenEvolve 与纯 Codex | • 漏斗剪枝省卡时曲线（GPU-s vs Reward）<br>• S2 代码演化 E2E×VRAM 帕累托前沿<br>• Chat-JSON vs `guided_json` Action DSL 合法率消融<br>• HERO 重组 vs MAP-Elites vs Pareto 消融<br>• 跨大模型（Codex / AGY）通用性验证 |
| **Paper 2** | **`EvoDeploy-Bench`: An Enterprise-Grounded, Lossless-Verified Benchmark for Autonomous AI Deployment Engineering** | NeurIPS D&B / MLSys / ICML Benchmark | **以真实企业需求与严苛无损门禁立行业标准**：<br>1. 五大生产任务：T1 突发高并发（Burst）、T2 多轮 Agent 工具等待（映射**商汤订单**，含会话级 strict）、T3 128K–1M 超长上下文首读/追问双分账（映射**世纪互联 1M ≤5s**）、T4 稀疏 MoE 显存受限卸载、T5 跨引擎（**`vLLM / SGLang / llama.cpp`**）；<br>2. 统一冻结评测协议、防静默截断、逐 token 严格无损门禁与统一成本账本（API $ + GPU-s）；<br>3. 全面评测人工专家 vs 工业引擎 vs Codex / Claude Code / AGY / FunSearch / EoH / OpenEvolve，系统揭示通用 Coding Agent 的物理边界盲区 | • 全基线大表（10h 等墙钟 + 等成本加速曲线）<br>• 严格无损边界诊断（如 `batch>8192` 数值漂移）<br>• 失败归因分布（OOM / strict fail / 假收益噪声）<br>• 公开 Leaderboard 网页与脱敏数据集 |
| **Paper 3** | **Training `InfraWM`: Turning Small LMs into Dual-Head Decision Models via Critic Pretraining, OPD, and Hardware-Grounded RL** | ICML / NeurIPS / ICLR（算法与后训练篇） | **把 4B/9B 从“自由聊天器”彻底改造成双头“Infra Decision Model（Policy Head + Calibrated Value/Risk Critic Head）”**：<br>1. **Critic World-Model 监督预训练**：全量利用历史正/负真机轨迹（含 OOM、strict fail、退化样本）训练校准价值/风险头，直接预测 `[ΔE2E%, ΔTTFT%, ΔVRAM%, P(OOM), P(strict_pass)]`，实现 **<50ms 批量预筛 16–64 个候选**（剪枝 85%–95%）；<br>2. **Stage 1 Cold-Start Policy SFT**：5k 开源推理 PR + Roofline 推导题 + 优胜轨迹，在紧致 **Typed Action DSL** 空间做冷启动；<br>3. **Stage 2a Action-DSL OPD（On-Policy Distillation）**：在学生真实 on-policy 演化状态上对 Action DSL 分布做前沿教师 + 真机反事实归因在线蒸馏，消除离线 SFT 分布漂移；<br>4. **Stage 2b Hardware-Grounded RL & 成本感知路由**：离线 DPO + 夜间在线 GRPO + Contextual Bandit 路由（自主决策 `direct_apply / codex / agy / reject`），实现 **Super-Teacher / Super-Human SOTA** | • `Chat-Mode 4B → Constrained-DSL 4B → SFT → OPD → Dual-Head Decision Model (OPD+GRPO)` 阶梯跃迁主曲线<br>• Critic 风险预测 ECE 校准图 + 16–64 候选批量剪枝省卡时曲线<br>• 成本感知路由帕累托（API $ × GPU-s × Reward）<br>• 小模型规模律：`Qwen3.5-4B` vs `9B` vs `14B`<br>• 同一个 InfraWM 跨大模型（Codex / AGY / Claude / DeepSeek）与跨架构/跨引擎（Dense→MoE、vLLM→SGLang·llama.cpp）零样本迁移 |

> **依赖顺序（流水线并行，绝不互相卡死）**：  
> `Paper 2 (EvoDeploy-Bench 协议与基线)` ──► 为 `Paper 1 (EvoDeploy Training-Free)` 提供公认靶场 ──► `Paper 1` 在靶场上跑出的真机轨迹直接喂给 `Paper 3 (InfraWM: SFT → OPD → GRPO)`！

---

## 2. 90 天滚动推进计划（学术 × 商业 × 融资同步）

### Phase 1 · W1–W4（第 1 个月）：立 `EvoDeploy-Bench`、收口 Paper 1、保商汤交付
- **工程与评测**：
  - 冻结 `EvoDeploy-Bench` v1.0 协议（T1–T4 + 跨引擎 `vLLM / SGLang / llama.cpp` 适配器 + 会话级 strict 校验 + 1M 阶梯压测）。
  - 在 `SLMHttpAdapter` 上线 **vLLM `guided_json` 受限 Action DSL 解码**（动态绑定 `allowed_knobs` / 白名单，零训练即止血 4B 幻觉），并落盘**全量正/负真机轨迹**（含 OOM / strict fail / 退化样本），为 Paper 3 的 Critic Head 预训练蓄水。
  - 跑完人工基线 + `Codex / AGY / Claude Code / OpenEvolve` 裸考大表，沉淀首批大规模 `Experiment Memory` 轨迹。
  - 打磨 **Paper 1（Training-Free `EvoInfra`）**：强化 S2 代码级补丁演化（vLLM V1 调度/缓存白名单 + 25s 冒烟漏斗 + HERO 重组），在 T1–T4 跑齐 Training-Free 消融实验（含 `Chat-JSON vs guided_json DSL` 合法率消融）。
- **数据冷启动（为 Paper 3 铺垫）**：
  - 实习生 #2 启动五大开源推理仓库性能 PR 爬虫 + Roofline 屋脊线生成器，攒齐 5,000+ 条 Stage 1 Action-DSL SFT 语料与 Critic 负样本标签。
- **商业与交付**：
  - 用 `EvoInfra` 承接**商汤多轮 Agent KV 缓存优化**真实流量回放，输出可复现容器 + 自动生成的 `dashboard.html` 验收报告。
- **月底硬产出**：
  - ✅ 开源 `EvoInfra` + `EvoDeploy-Bench` v1.0（GitHub）
  - ✅ **Paper 2（`EvoDeploy-Bench`）** 完整实验数据冻结 & arXiv 初稿
  - ✅ **Paper 1（Training-Free `EvoInfra`）** 实验收口 & 撰写初稿
  - ✅ 商汤正式订单阶段交付包 + 融资 Live Demo

### Phase 2 · W5–W8（第 2 个月）：发布 Paper 1 & 2、打穿 Paper 3（Dual-Head Decision Model：Critic → SFT → OPD → GRPO）
- **论文投稿 / 挂出**：
  - W5–W6：**Paper 1** 与 **Paper 2** 先后挂 arXiv 并建立公开 Leaderboard，同步形成行业声誉与引用闭环。
- **Paper 3（`IWM Decision Model` 后训练核心攻坚）**：
  - 在 `54153`（及扩充训练卡）VEPFS 隔离环境 `$ZGCA_ROOT/venv-train` 跑通完整四步决策模型管线，并上线 `DecisionModelAdapter`（实现同一 `InfraAdapterProtocol`）：
    1. **Dual-Head Critic 监督预训练**：利用全量正/负真机轨迹（含 OOM / strict fail）在 `Qwen3.5-4B/9B` 上训练校准 Value & Risk Critic Head（输出 `[ΔE2E%, ΔTTFT%, ΔVRAM%, P(OOM), P(strict_pass)]`），打通 **<50ms 16–64 候选批量 Top-K 预筛**；
    2. **Stage 1 Cold-Start Policy SFT**：在紧致 **Typed Action DSL** 空间训出 `IWM-4B-SFT (Gen 0)` 与 `IWM-9B-SFT (Gen 0)`，通过 `vLLM --enable-lora` 热挂 GPU0 验证全面反超零样本 4B 与纯 Codex；
    3. **Stage 2a Action-DSL OPD（On-Policy Distillation）**：在真实 `EvoInfra` 运行轨迹上对学生的 Action DSL 分布做前沿教师 + 真机归因在线蒸馏，消除离线 SFT 分布漂移；
    4. **Stage 2b Hardware-Grounded RL & 成本感知路由**：离线 DPO + 夜间在线 GRPO + Contextual Bandit 路由（学会自主决策 `direct_apply / codex / agy / reject`），跑齐 `Chat-Mode 4B vs Constrained-DSL 4B vs Dual-Head Decision Model (4B/9B)` 主消融、Critic ECE 校准曲线与跨大模型/跨架构/跨引擎零样本迁移。
- **月底硬产出**：
  - ✅ **Paper 1 + Paper 2** 挂 arXiv 并完成顶会投稿准备
  - ✅ 私有核心资产：**`IWM-4B / 9B` Dual-Head Decision Model（Critic / SFT / OPD / RL 各代 checkpoint）+ 万级正负真机轨迹库**
  - ✅ **Paper 3（`Training IWM`）** 全部核心实验曲线封板

### Phase 3 · W9–W12（第 3 个月）：发 Paper 3、大客户交付产品化、融资交割
- **Paper 3 收口**：完成 95% CI 配对自助法统计、Case Study 代码拆解，挂 arXiv & 冲刺 ICML / NeurIPS / ICLR。
- **商业产品化与扩面**：
  - 将训好的 `IWM` 切入 **世纪互联 8×H20/H100 1M 上下文调优**（支撑 W4 可行性评审与 W8 调优演示）。
  - 封装 **EvoInfra 企业版工具 v1.0**（实时 Web 监控台 + 一键部署/回退包 + PDF 验收报告生成），完成 BP 阶段一“项目服务”向阶段二“企业软件订阅”的跃迁。
  - 启动 **VLA 端侧（`llama.cpp` / Orin）** 预研，为下一阶段融资与续作铺路。

---

## 3. 核心团队 + 4 名实习生分工架构

### 核心成员泳道（对齐 BP Slide 17）
- **技术负责人（你）**：统筹 `EvoInfra` 顶层架构、JSON 契约与冻结红线；主抓 **Paper 1** 核心设计与 **Paper 3** OPD/RL 方法定型；把控商汤/世纪互联技术方案与融资技术答辩。
- **胡政（CTO）/ 耿玮（COO）**：产品化路线、客户需求对接（商汤/世纪互联）、融资推进与算力资源协调。
- **付靖文（首席科学家）**：三篇论文学术立意把关、理论形式化与顶会审稿模拟。
- **杨松波 + 钟芳梽**：主导 **Paper 3（IWM 训练：SFT / OPD / GRPO）** 核心算法与消融实验（钟芳梽同步衔接压缩/高效推理方向）。
- **石博文**：主导 **Paper 2（`EvoDeploy-Bench` 评测集群运维、多引擎真机压测与测试集盲跑）**。
- **唐婕怡**：负责长上下文/企业样本质量核验（世纪互联前中后取证 QA），并为 Phase 3 的 VLA 端侧拓展做准备。

### 实习生编制（3 名 P0 必招 + 1 名 P1 增配 = 4 人）
| 岗位 | 编制 | 协同导师 | 专属代码目录 / 契约边界 | 负责论文与业务 | 2 周试金石交付 |
|---|---|---|---|---|---|
| **#1 系统与多引擎评测实习生** | P0 · 1 人 | 你 + 石博文 | `bench/adapters/`、`evoinfra/s2_targets/` | Paper 2 (`EvoDeploy-Bench`) + 商汤/世纪互联压测 | 接入 `SGLang` 跑通 T1/T2 产出同口径对比 JSON |
| **#2 语料与基线评测实习生** | P0 · 1 人 | 你 + 杨松波 | `evoinfra/evolution/datasets/`、`eval_scripts/` | Paper 2 基线大表 + Paper 3 SFT/Roofline 语料 | 交付 500 条清洗后 vLLM 性能 PR + Roofline 生成器 |
| **#3 IWM 决策模型后训练实习生** | P0 · 1 人 | 杨松波 + 钟芳梽 | `evoinfra/evolution/trainers/`、`evoinfra/adapters/decision_model.py` | Paper 3 (`Dual-Head Critic + Action-DSL SFT / OPD / GRPO`) | 跑通 `Qwen3.5-4B` Action-DSL SFT + Value/Risk Critic 预训练并热挂载 GPU0 |
| **#4 全栈工具与开源生态实习生** | P1 · 1 人（W3 进场） | 你 + 胡政 | `evoinfra/viz/`、`docs/`、`leaderboard/` | 企业版 Web 控制台 + 开源 Leaderboard + 融资 Demo | 把 `dashboard.html` 升级为实时轮询 Web 监控台 |

*(可选 **#5 机动位**：待世纪互联 8×H20/H100 进场或 VLA 端侧立项时再招 1 名多卡/端侧专项实习生。)*

---

## 4. 工程与算力治理铁律（全员通用）

1. **只读冻结区保护**：任何实习生与实验分支严禁修改 `bench/` 核心评测口径与 `configs/freeze_manifest.json`；`evoinfra/contracts.py` 变更必须经技术负责人评审。
2. **CI 单测门禁**：所有 PR 合入前必须全绿通过 `evoinfra/tests`（当前 35/35）与 `autotune/tests`（当前 328/328）。
3. **双卡/多卡物理隔离**：推理评测 GPU 与训练/小模型 GPU 严格物理隔离（如 `54153` GPU0 专供 IWM 与夜间训练，GPU1 专供目标真机验证，严禁测试期挂占位进程干扰计时）。
4. **自动可视化沉淀**：每次实验与消融必须保留 `summary.json`、`memory.db` 与自动生成的 `dashboard.html`，做到所有论文图表和客户汇报 100% 可一键复现。
