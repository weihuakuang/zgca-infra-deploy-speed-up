# 灵境开物（AI4AI）· EvoInfra 研发实习生招聘 JD（4 岗）

> **关于我们**：我们是一支由中科院自动化所、中关村学院、中科大、北大核心硕博组成的 **AI for AI Infra** 创业与科研团队，正在打造 **EvoInfra × Infra World Model (IWM)**——用本地可进化的 4B/9B 系统世界模型撬动前沿大模型（Codex / AGY / Claude），自主优化大模型推理部署栈（vLLM / SGLang / llama.cpp / 8 卡 1M 上下文 / MoE 卸载）。  
> **你能收获**：
> - 冲刺 **3 篇顶会论文（MLSys / ICML / NeurIPS / OSDI）** 核心署名（一作/共同一作机会按贡献开放）；
> - 直接上手 **A100 / H20 / H100 真机集群** 与头部大厂真实生产推理订单（多轮 Agent KV 优化、8 卡 1M 上下文）；
> - 完整经历 2026 最前沿的 **Coding Agent × World Model × SFT / OPD / Online GRPO** 工程与算法闭环；
> - 实习补贴按一线标准（支持远程/北京线下灵活配合，每周 ≥4 天，连续 ≥3 个月优先，表现优异可转正或推荐深造）。

---

## 岗位 #1：AI 推理系统与多引擎评测实习生（P0 · 1 人）

**你将负责**：
1. 参与建设企业级自主部署评测基准 **`EvoInfraBench`**，负责接入与维护 **`vLLM`、`SGLang`、`LMCache`、`Mooncake`、`llama.cpp`** 的标准化基线容器与自动化评测适配器；
2. 补齐超长上下文（128K–1M）、多轮 Agent 工具调用（会话级严格无损校验）与稀疏 MoE（30B–35B）显存受限卸载等核心测试任务；
3. 协助客户生产级环境（2×A100 / 8×H20·H100）的真实负载回放、性能剖析（TTFT / TPOT / VRAM / PCIe）与排障。

**我们希望你**：
- 计算机/软件/自动化等相关专业高年级本科生或硕博生；
- 熟悉 Linux、Docker、CUDA 基础与 Python，**有 vLLM / SGLang / llama.cpp / TensorRT-LLM 任一引擎部署或源码阅读经验**；
- 对系统性能调优、KV Cache、并行切分（TP/PP/EP）或分布式推理有浓厚兴趣。

**加分项**：给 vLLM / SGLang / llama.cpp 提过 PR，或有 Triton / CUDA / Nsight 剖析经验。

---

## 岗位 #2：AI Infra 数据工程与 Agent 评测实习生（P0 · 1 人）

**你将负责**：
1. 构建 **`Infra World Model (IWM)`** 的高质量冷启动数据管线：自动化爬取与清洗 `vLLM / SGLang / LMCache / Mooncake / llama.cpp` 仓库中带性能实测数据的真实优化 PR（3,000–5,000 条）；
2. 开发自动化 **Hardware Roofline（显存/带宽/算力屋脊线）物理推演题生成器**，构建高信噪比系统决策语料；
3. 在 `EvoInfraBench` 上统筹运行前沿 Coding Agent 与演化算法基线（`Codex CLI` / `Claude Code` / `AGY` / `FunSearch` / `EoH` / `OpenEvolve`），维护统一 Token/美元/GPU 卡时账本与配对自助法（95% CI）统计脚本。

**我们希望你**：
- Python 工程能力扎实，擅长数据处理、爬虫清洗、API 异步批处理与自动化测试；
- 熟悉 GitHub API、主流 LLM API 调用及基本的统计学显著性检验；
- 做事严谨细致，对评测公平性、防数据泄漏和可复现性有强迫症。

**加分项**：参与过 Benchmark 构建、SWE-bench / OpenEvolve 类项目或 Kaggle/算法竞赛。

---

## 岗位 #3：IWM 决策模型后训练实习生（Critic / SFT / OPD / RL 方向，P0 · 1 人）

**你将负责**：
1. 维护 GPU 集群上隔离、可复现的小模型后训练管线（`Qwen3.5-4B / 9B` 及 `14B` 对照），覆盖 **`peft / trl / verl / ms-swift`**；
2. 深度参与核心算法论文 **`Training Infra World Models`（把 4B/9B 改造成双头 Infra Decision Model）**：
   - **Dual-Head Critic 预训练**：在 `Qwen3.5-4B/9B` 骨干上挂载校准 Value & Risk Critic Head，利用全量正/负真机轨迹（含 OOM / strict fail）回归 `[ΔE2E%, ΔTTFT%, ΔVRAM%, P(OOM), P(strict_pass)]`，实现 <50ms 批量预筛 16–64 个候选；
   - **Stage 1 Cold-Start Policy SFT**：基于紧致 **Typed Action DSL**（配合 vLLM `guided_json` 受限解码），融合开源引擎 PR、Roofline 物理题与真机优胜轨迹训练初代 IWM LoRA；
   - **Stage 2a Action-DSL On-Policy Distillation (OPD)**：在学生真实 on-policy 状态上针对 Action DSL 分布做前沿教师 + 真机归因在线蒸馏；
   - **Stage 2b Hardware-Grounded RL & 成本感知路由**：落地离线 DPO + 夜间在线 GRPO 与 `direct_apply / codex / agy / reject` 自适应路由自进化；
3. 完成 **Chat-Mode vs Constrained-DSL vs Dual-Head Decision Model**、规模律（4B vs 9B）、Critic ECE 校准及跨大模型/跨架构零样本迁移消融实验。

**我们希望你**：
- 熟悉 PyTorch 与 HuggingFace 生态，**有实际跑过 LoRA SFT / DPO / GRPO / PPO 或模型蒸馏的炼丹实战经验**；
- 会诊断训练中的 reward hacking、KL 散度爆炸、分布漂移与显存 OOM 问题；
- 具备良好的英文论文阅读与实验记录习惯。

**加分项**：熟悉 `verl` / `OpenRLHF` / `TRL`，或有代码/数学/推理小模型后训练论文发表经历。

---

## 岗位 #4：全栈工具与开源生态实习生（P1 · 1 人）

**你将负责**：
1. 把现有离线自动可视化模块（`evoinfra/viz/`）升级为面向企业客户与融资路演的 **EvoInfra Web 实时监控台**（实时展示帕累托前沿跃迁、0-GPU 拦截日志、S2 代码 Diff 对比、一键导出 PDF 验收报告）；
2. 搭建并维护 **`EvoInfraBench` 公开排行榜（Leaderboard）** 网页与开发者文档；
3. 打磨企业级一键部署 CLI / 容器体验，参与 GitHub 开源社区发布、Demo 制作与 Issue 维护。

**我们希望你**：
- 熟练掌握 **Python + TypeScript / React（或 Next.js）**，有良好的工程审美与数据可视化直觉（SVG / ECharts / Canvas）；
- 喜欢做干净好用的 Developer Tools / 开源项目，能独立完成前后端联调；
- 沟通清晰，能快速把硬核系统指标做成客户和投资人一眼看懂的产品界面。

**加分项**：维护过个人开源项目、做过 AI Agent 控制台或技术可视化页面。

---

## 投递方式（发帖时替换为你的联系信息）
- **简历发送至**：`<your-email@example.com>`（邮件标题：`[EvoInfra实习] 岗位#X - 姓名 - 学校年级 - 每周可实习天数`）
- **附带材料（任选）**：GitHub 主页 / 论文链接 / 技术博客 / 个人最满意的一个工程或实验项目简述。
