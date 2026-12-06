# EvoDeploy · AI Infra 优化任务 Scope、技术边界与竞品定位

> **对外品牌与论文命名（2026-12-05 定名）**：**`EvoDeploy`**（*Evolving Deployment Infra Optimization*），配套基准 **`EvoDeploy-Bench`**、决策世界模型 **`InfraWM` (IWM)**；用于彻底避开 MIT/Berkeley 开源运行时系统 `Evolving Infra (arXiv:2611.12304)` 的命名冲突。内部代码目录 `evoinfra/` 暂保持不变，待开源发布前统一切换。  
> **文档目的**：统一团队在论文（`Paper 1–3`）、评测基准（`EvoDeploy-Bench`）与企业交付（商汤、世纪互联等）上的任务边界，明确哪些 Infra 优化问题在 **In-Scope**、哪些单列有损通道、哪些属于 **Out-of-Scope / 协同层**，并沉淀 **FreeToken (`arXiv:2608.16157`)**、**Mem0 (`arXiv:2504.19413`)** 与 **OpenEvolve Harness** 的落地工单及 **BP 竞品定位矩阵**。  
> **上游对齐文档**：[ROADMAP.md](ROADMAP.md) · [DESIGN.md](DESIGN.md) · [prior_art.md](../docs/prior_art.md) · [模型部署中间层优化基准_研究实施计划.docx](../模型部署中间层优化基准_研究实施计划.docx) · [AI4AI融资BP_重构升级版-v3.pptx](file:///Users/wk/code/zgca-ai4ai-infra/bp/AI4AI融资BP_重构升级版-v3.pptx) · [llm_30_openevolve.html](file:///Users/wk/code/zgca-ai4ai-infra/bp/llm_30_openevolve.html)

---

## 1. 核心原则与三层红线

为避免不同优化手段混淆评测口径、产生“假收益”或破坏业务可用性，所有 AI Infra 优化任务严格按以下三层隔离管理：

1. **主赛道 · 无损推理中间层（Lossless Middleware，P0–P1 核心）**
   - **边界**：模型权重、精度、tokenizer/chat template、采样参数（`temperature=0` greedy）、工具 schema、评测入口与测试数据**全部冻结禁改**。
   - **硬门禁**：必须通过逐 token 严格无损校验（`strict_lossless`，含 `VLLM_BATCH_INVARIANT` 基准或约定容差登记）与零依赖违例检查。
2. **并行赛道 · 有损压缩与近似复用（Lossy Track，单独质检）**
   - **边界**：允许 FP8/INT4 KV 量化、视觉/文本 Token 动态剪枝（`AutoPrune`）、近似前缀复用、模型压缩+后训练修复联合闭环（对齐 BP 场景一/二）。
   - **硬门禁**：**禁止混入无损基线榜**；必须同时报告原始任务质量指标（准确率、代码通过率、抓取成功率等）退化幅度，超阈值直接判失败。
3. **协同/外部层 · 应用层语义记忆与上层编排（App/Memory Co-Design，P2）**
   - **边界**：类似 **Mem0 / RAG** 的外部记忆抽取、摘要改写属于应用层语义变换，不作为纯 Infra 无损优化项；仅在“**Memory × KV Cache 端到端协同**”赛道联合评测，或将其记忆维护机制反哺我方 **IWM `Experiment Memory`**。

---

## 2. 六大 Infra 优化问题域与任务 Scope 清单

| # | 问题域 | 行业常见痛点 / 物理瓶颈 | 任务 Scope（S1 参数 / S2 代码策略空间） | 分期 | 门禁口径 | 对应基准 / 客户 |
|---|---|---|---|---|---|---|
| **D1** | **KV 缓存与 Agent 状态复用** | ① 多轮 Agent `tool_wait` 期间 KV 滞留占显存或被丢弃重算；<br>② Prefix Cache 块粒度失配或被动态内容击穿；<br>③ 混合注意力（Hybrid-Attention / Recurrent）模型在 Agent 修改历史上下文后整段重算 | • **S1**：`enable_prefix_caching`、`prefix_caching_hash_algo`、`block_size`、`prefix_match_unit`<br>• **S2**：`tool_wait` 代价决策（`keep_gpu` / `offload_cpu` / `drop_recompute`）、TTL Pinning、恢复校验和校验；<br>• **S2（扩展）**：语义边界 State Checkpoint（`<think>`、`</tool_call>` 等边界快照，覆盖混合注意力模型） | **P0**（精确前缀 + tool_wait）<br>**P1**（混合注意力 Checkpoint） | 严格无损 + 会话级 strict | **商汤订单**；`EvoDeploy-Bench` **T2** |
| **D2** | **多级存储分层、分页与弹性显存管理** | ① 固定块大小造成短对话碎片高或长文记账开销大；<br>② KV 池超限触发抢占/OOM；<br>③ KV Cache 与 Expert/激活显存静态切分导致资源浪费或长文崩溃；<br>④ 权重加载与冷编译启动慢 | • **S1**：`gpu_memory_utilization`、`kv_offloading_size_gib`、`kv_offloading_backend`、`OffloadingConnector`<br>• **S2**：GPU HBM ↔ CPU RAM ↔ NVMe Disk 三层统一接入（vLLM Offload / LMCache / SGLang HiCache）；<br>• **S2（扩展）**：安全点免重启**弹性显存重配**（动态调整 KV vs Expert VRAM 配比）、优化布局直读冷启动 | **P0**（分页 + 单层 CPU Offload）<br>**P1**（三层统一 + 弹性重配） | 严格无损 + OOM=0 + 搬运字节分账 | T1 / T2 / T3 / T4 通用底层 |
| **D3** | **CPU/GPU 异构搬运与稀疏 MoE 卸载协同** | ① 同步拷贝阻塞计算流、PCIe 带宽受限；<br>② 稀疏 MoE 权重超单卡显存，静态专家放置导致 decode miss 极高；<br>③ Prefill 激活广谱专家导致严重 I/O 停顿；<br>④ 纯 PCIe 拉取或纯 CPU 计算在异构硬件下均非最优 | • **S2（搬运）**：Pinned Memory、异步 DMA、分批传输、按层预取与计算重叠（Full-Layer Double Buffering）；<br>• **S2（MoE 协同）**：**带宽自适应执行（$q^\star$ 策略）**——按实测 PCIe 带宽 vs Host RAM 带宽动态拆分缺失专家（部分流式进 GPU 缓存 `F`，部分在 CPU 就地算 `C`）+ CUDA-Graph 兼容全局 LRU 专家缓存；<br>• **记账规范**：严格区分“CPU 仅作仓库（GPU 算注意力）”与“CPU 直接参与计算” | **P0**（异步拷贝重叠）<br>**P1**（T4 MoE 带宽自适应协同） | 严格无损（CPU 计算路径须单独校验数值一致） | `EvoDeploy-Bench` **T4**；消费级/边缘降本 |
| **D4** | **请求调度、批处理、超长上下文并行与尾延迟** | ① 长短请求混跑导致队头阻塞（HOL blocking）；<br>② Chunked Prefill 预算失衡（TTFT vs ITL 权衡）；<br>③ FCFS + 重算式抢占推高 P99；<br>④ 1M 超长上下文下单卡装不下、多卡 TP/CP/EP 通信与 Prefill 成为主瓶颈；<br>⑤ 大 batch（如实测 `batch>8192`）引起数值路径漂移 | • **S1**：`max_num_seqs`、`max_num_batched_tokens`、`enable_chunked_prefill`、`scheduling_policy`、多卡 TP/PP/CP/EP 配比；<br>• **S2**：防队头阻塞的分桶/优先级调度、准入控制、P/D（Prefill/Decode）分离与跨卡 KV 迁移；<br>• **1M 专项目标**：明确区分“首次阅读（冷 Prefill）”与“连续追问（缓存复用）”双口径，严防静默截断 | **P0**（单卡批处理 + strict 边界）<br>**P1**（多卡 1M + P/D 分离） | 严格无损 + 首次阅读/追问双分账 + 实际 token 计数核验 | **T1** 突发高并发；**世纪互联 8卡 1M ≤5s**（**T3**） |
| **D5** | **有损压缩、近似复用与语义层记忆协同** | ① 物理显存/算力硬顶下，超长多会话场景仍有高 token 成本与注意力退化；<br>② 应用层 RAG / Memory 动态注入内容容易击穿底层 Prefix Cache | • **中间层有损（单列赛道）**：FP8/INT4 KV 量化、视觉/文本 Token 动态剪枝（`AutoPrune`）、近似/非前缀 KV 复用（CacheBlend 类）、模型压缩+后训练修复闭环；<br>• **应用记忆协同（P2）**：KV-Aware Memory Layout（静态/稳定记忆置前、动态检索置后）+ 端到端检索/推理延迟联合评测 | **P1**（FP8 KV / 视觉剪枝）<br>**P2**（Memory × KV 联合优化） | **有损通道独立计分**：必须过业务质量下限（准确率/通过率/F1/Judge） | BP 场景一（压缩-后训练-部署）& 场景二（VLA 端侧） |
| **D6** | **跨引擎、跨硬件适配与编译/算子层** | ① 参数与策略跨引擎（vLLM/SGLang/llama.cpp）或跨芯片（A100/H20/H100/RTX/Orin/昇腾）不可复用；<br>② 动态控制流破坏 CUDA Graph 导致吞吐暴跌（实测 eager 仅 ~1/10 吞吐）；<br>③ 算子融合与访存墙难以手工穷举 | • **跨引擎适配（T5）**：统一 `BenchAdapter` 覆盖 `vLLM` → `SGLang` → `llama.cpp`；<br>• **图捕获与内核**：避免 eager 回退、探索 CUDA-Graph 友好控制流内核与算子调度；<br>• **远期（BP 场景二/三）**：VLA 端侧（Orin）边缘量化编译、跨芯片瓶颈图谱沉淀与 AI for Chip | **P1**（T5 跨引擎）<br>**P2**（VLA 端侧 / 算子融合 / Chip） | 跨引擎同口径 JSON + 跨硬件零样本迁移评估 | `EvoDeploy-Bench` **T5**；Paper 3 迁移；BP 场景二/三 |

---

## 3. 前沿论文机制拆解与可执行工单

针对 **FreeToken (`arXiv:2608.16157`)** 与 **Mem0 (`arXiv:2504.19413`)** 两篇代表性工作，拆解为可直接排入 `ROADMAP.md` 泳道的具体子任务：

### Track A：吸收 FreeToken (`arXiv:2608.16157`) —— 攻克 T4 MoE 卸载与 T2 混合注意力

> FreeToken 针对消费级/异构硬件部署超大规模 MoE（35B–753B）提出三套核心原语：带宽自适应执行（$q^\star$）、语义感知状态/专家缓存、弹性显存管理。

| 工单 ID | 子任务名称 | 具体工程与研究内容 | 落盘位置 / 模块 | 目标泳道 | 阶段 & 验收标准 |
|---|---|---|---|---|---|
| **FT-01** | **带宽自适应 $q^\star$ CPU/GPU 协同拆分（S2 目标）** | 构建 MoE 缺失专家拆分策略目标函数：输入实测 PCIe 带宽 $B_P$、Host 内存带宽 $B_H$、缺失专家数 $m$ 与缓存命中统计，自动演化/校准拆分比 $q^\star \approx m \cdot (B_P / B_H)$（`F` 组流式进 GPU LRU 缓存，`C` 组 CPU 就地计算并合并输出），对比静态卸载与纯 PCIe 拉取 | `evoinfra/s2_targets/moe_bandwidth_policy.py` + `bench/configs/taskspec/` | 系统实习生 #1 + 石博文 | **P1（W4–W6）**：在 `Qwen3.6-35B-A3B` 显存受限场景下，相对静态卸载 decode 吞吐显著提升且数值误差受控 |
| **FT-02** | **语义边界 State Checkpoint（Hybrid-Attention / Agent）** | 在多轮 Agent 回放器与 S2 缓存策略中增加语义边界标记（`<think>`、`</tool_call>`、工具返回边界），支持历史上下文局部编辑后从最近有效 checkpoint 恢复，仅重算增量后缀，纳入 `EvoDeploy-Bench` T2 扩展子集 | `bench/entry/`、`evoinfra/s2_targets/` | 石博文 + 系统实习生 #1 | **P1（W5–W7）**：Agent 历史改写场景下 TTFT P99 显著下降，恢复后逐 token 校验 100% 通过 |
| **FT-03** | **Prefill Full-Layer Double Buffering 流水线重叠** | 在 S2 搬运策略与 Roofline 物理建模中引入双缓冲流水线（计算第 $l$ 层同时异步加载第 $l+1$ 层专家/KV 权重），把长上下文 Prefill 从串行阻塞压到传输带宽上限，并在 `StatePacket` 中暴露 `pcie_bw_gbps` / `host_mem_bw_gbps` 硬件画像字段 | `evoinfra/contracts.py`、`evoinfra/s2_targets/` | 技术负责人 + 系统实习生 #1 | **P1（W5–W6）**：双缓冲开关消融确认 Prefill 吞吐收益可复现，Roofline 静态门禁能准确预估带宽墙 |
| **FT-04** | **弹性显存配比与冷启动基准字段** | 在 `bench/records/schema.py` 中补充 `bootstrap_ms`（冷启动/权重加载耗时）与 `kv_vs_expert_vram_ratio` 观测字段；将 FreeToken / `KTransformers` / `llama.cpp` / `MoE-Infinity` 纳入 T4 & T5 对照基线 | `bench/records/schema.py`、`bench/adapters/` | 语料/基线实习生 #2 + 石博文 | **P1（W6–W8）**：T4/T5 基线表完整覆盖 4 个边缘/MoE 引擎，冷启动与稳态分开记账 |

### Track B：厘清 Mem0 (`arXiv:2504.19413`) 边界 —— 端到端协同 + 反哺 IWM 记忆库

> Mem0 在应用层通过 LLM 增量操作（`ADD/UPDATE/DELETE/NOOP`）和图记忆（`Mem0g`）压缩跨会话上下文（LOCOMO 降 91% p95 延迟、省 90%+ token）。它属于**应用层有损上下文压缩**，不属于无损推理中间层；但对我们有两项高价值落地：

| 工单 ID | 子任务名称 | 具体工程与研究内容 | 落盘位置 / 模块 | 目标泳道 | 阶段 & 验收标准 |
|---|---|---|---|---|---|
| **M0-01** | **IWM `Experiment Memory` 增量冲突消解与图谱化（内部架构升级）** | 借鉴 Mem0 的 `ADD / UPDATE / DELETE / NOOP` 机制与 `Mem0g` 实体关系图，升级 EvoInfra 记忆层：将 `InfraLesson` 抽象为结构化三元组 `(Hardware, Engine, Workload, Policy) -[effect/guardrail]-> (MetricDelta, Risk)`；新实测结论入库前自动检测与旧经验冲突并标记失效（保留时间戳用于跨版本溯源），替代纯追加式文本记忆 | `evoinfra/memory/store.py`、`evoinfra/memory/graph_memory.py` | 杨松波 + 技术负责人 | **P1（W4–W6）**：多轮长周期演化（≥50 轮）中 `StatePacket` 提示词长度受控、过时/假收益经验自动淘汰、检索命中相关性提升 |
| **M0-02** | **KV-Aware Memory Layout 端到端协同基准（P2 扩展赛道）** | 面向商汤等真实多轮 Agent 业务，建立“外部记忆检索（Mem0/RAG）+ 推理引擎（vLLM Prefix Cache）”联合压测套件：对比“动态记忆插头部（击穿 KV）” vs “静态前缀 + 稳定长期记忆分块 + 动态短期检索置尾”布局，分别记账 `memory_search_ms`、`ttft_ms`、`prefix_hit_rate` 与任务质量分（F1 / Judge） | `bench/data/`、`evoinfra/vianet/` 或独立扩展目录 | 唐婕怡 + 系统实习生 #1 | **P2（W8–W10）**：量化验证 KV-Aware 记忆布局在保持任务质量不变下对 Prefix 命中率与端到端 P95 延迟的净增益 |

### Track C：参考 OpenEvolve Harness —— 演化底座能力补齐与改造边界

> **现状盘点**：`evoinfra/` 已落地 OpenEvolve 的部分雏形——Pareto/二维网格/HERO 归档（`evoinfra/memory/archive.py`）、两级漏斗验证（`evoinfra/verifiers/worktree_s2.py`）、文件级白名单与 AST 门禁（`evoinfra/artifacts/patch_s2.py`）及对比经验回灌（`evoinfra/memory/experience.py`）。以下拆解 **5 项仍值得从 OpenEvolve 吸收的 Harness 升级工单** 与 **4 项不可照搬的部署改造红线**：

| 工单 ID | 借鉴的 OpenEvolve 机制 | 相对当前 `evoinfra/` 的差距与升级内容 | 落盘位置 / 模块 | 目标泳道 | 阶段 & 验收标准 |
|---|---|---|---|---|---|
| **OE-01** | **`EVOLVE-BLOCK` 块级可演化边界 + `SEARCH/REPLACE` Diff** | 当前 `PatchS2Adapter` 仅做文件级白名单，修改 vLLM 复杂文件易误改导入/签名/插桩；增加 `# EVOLVE-BLOCK-START / END` 锚点校验，块外任何改动在 `static_gate` 直接拦截，精确锁定核心调度/缓存热区 | `evoinfra/artifacts/patch_s2.py`、`evoinfra/s2_targets/` | 技术负责人 + 系统实习生 #1 | **P0–P1（W2–W3）**：块外改动 100% 在 0-GPU 阶段拦截，S2 补丁编译/语法通过率显著提升 |
| **OE-02** | **真正的多岛屿隔离 + 周期迁徙 + 三维特征网格** | 当前 `IslandArchive` 仅为单岛 3×3（延迟×显存）二维格；升级为多岛屿独立种群（`num_islands=4–5`）+ `migration_interval` 周期精英迁徙 + 全局 `Absolute Best` 保护，支持三维特征网格（`TTFT/E2E × VRAM 峰值 × Prefix 命中率/搬运字节`） | `evoinfra/memory/archive.py` | 技术负责人 + 杨松波 | **P1（W3–W4）**：长周期（≥50 轮）S2 演化中种群多样性与帕累托超体积优于单岛/纯贪心 |
| **OE-03** | **Execution `Artifacts` 侧信道 + 双通道 Prompt Sampler** | 借鉴 OpenEvolve 的 `enable_artifacts` 与 `top-K + diverse-K inspirations`：把 vLLM stderr、OOM 堆栈、preemption 日志、strict mismatch 首个分歧 token 与 logprob 差压缩为结构化 `artifact` 回灌下一代；取样时同时注入最优精英与跨岛多样参考，避免围绕单一配置微调 | `evoinfra/runner.py`、`evoinfra/adapters/prompts.py`、`evoinfra/verifiers/` | 技术负责人 + 语料实习生 #2 | **P0–P1（W2–W4）**：失败重试修复率提升，减少同类 OOM/strict 报错重复出现 |
| **OE-04** | **异构 LLM Ensemble 网关与原生 OpenEvolve 受控对照** | 借鉴 OpenEvolve 的多模型 `LLM Ensemble`，在 `evoinfra/executors/` 支持按权重或 IWM `executor_route` 动态路由多后端（`direct_apply / Codex / AGY / Claude / DeepSeek / Gemini`），并在完全相同的数据库与验证器上跑出「原生 OpenEvolve（无 IWM 均匀轮询）vs EvoInfra（IWM 掌舵）」受控消融 | `evoinfra/executors/`、`evoinfra/runner.py` | 语料/基线实习生 #2 + 技术负责人 | **P1（W3–W5）**：同预算等成本曲线验证 IWM 相对原生 OpenEvolve 实现 3–5× 样本效率提升 |
| **OE-05** | **三级 Cascade 漏斗与全种群 Checkpoint/Resume** | 细化为三级级联评测：`Stage 0`（AST + `EVOLVE-BLOCK` + IWM 0-GPU Critique，<50ms）→ `Stage 1`（25s 边界冒烟 + strict 抽检，淘汰 ~75%）→ `Stage 2`（4m 全量回放）；补齐整库 Checkpoint/Resume（含岛屿状态、随机种子、预算账本断点续跑） | `evoinfra/runner.py`、`evoinfra/memory/store.py` | 系统实习生 #1 + 全栈实习生 #4 | **P1（W3–W5）**：支持 10 小时无人值守中断零损失续跑，且 3 次同种子可复现 |

> **不可照搬 OpenEvolve 的 4 条部署场景红线**（对齐 [prior_art.md](../docs/prior_art.md) §7）：  
> 1. **进程与 GPU 独占编排**：OpenEvolve 假设“单文件脚本 + 秒级评估”，部署场景是分钟级引擎重启 + 端口/显存清理 + GPU/NUMA 物理隔离，评测必须走串行独占验证器（禁止训练/多候选抢同一张评测卡导致计时抖动）；  
> 2. **时序与依赖回放器**：OpenEvolve 无到达时间分布、会话依赖与 `tool_wait` 注入，必须坚持使用自研 `bench/` ReplayScheduler；  
> 3. **前置严格无损门禁 + 负样本留存**：严禁无校验直接入精英池，未通过 `strict_lossless` 的候选不进精英但必须落盘为 Critic 预训练负样本；  
> 4. **保留 Pareto 前沿而非过早标量化**：时延与显存存在天然权衡，不可仅用单一 `combined_score` 覆盖不同业务档位的最优配置。

---

## 4. In-Scope vs Out-of-Scope 契约红线表

| 维度 | ✅ In-Scope（P0–P1 主线） | ⚠️ 单列有损通道（独立计分） | ❌ Out-of-Scope（明确不做/仅协同） |
|---|---|---|---|
| **模型与权重** | 冻结模型结构与权重（BF16/官方基准精度） | 压缩 Agent 产出量化/剪枝权重 + 后训练恢复（BP 场景一/二） | 从零预训练百亿/千亿通用基座大模型 |
| **KV 与缓存** | 精确前缀复用、语义边界 Checkpoint、HBM/CPU/Disk 多级卸载、分页与弹性显存 | FP8/INT4 KV 量化、Token 丢弃/剪枝、近似前缀匹配 | 修改业务 Prompt 语义或截断输入冒充长上下文 |
| **计算与搬运** | 异步 DMA 拷贝、计算-传输重叠、MoE 带宽自适应 CPU/GPU 协同、CUDA Graph 兼容内核 | 边缘低比特量化算子融合（Orin/VLA） | 自研通用深度学习框架替代 PyTorch |
| **调度与并行** | Chunked Prefill、准入控制、P/D 分离、防 HOL 调度、多卡 TP/CP/EP 拓扑 | — | 云厂商底层 Kubernetes/裸金属集群运维平台 |
| **记忆与上层** | IWM 自身 `Experiment Memory`（借鉴 Mem0 增量图记忆）；KV-Aware 布局协同 | — | 面向终端用户的通用 RAG / Agent 长期记忆 SaaS 本体（如 Mem0/Zep） |

---

## 5. 竞品全景与差异化定位（对齐 BP Slide 12 & Slide 13）

依据 [AI4AI融资BP_重构升级版-v3.pptx](file:///Users/wk/code/zgca-ai4ai-infra/bp/AI4AI融资BP_重构升级版-v3.pptx) 的调研，我们的竞争格局分为 **5 类商业竞品** 与 **2 类技术/论文基线**，对应不同的竞争与借力策略：

### 5.1 五大商业竞品矩阵（BP 原口径）

| 类别 | 代表企业 / 对象 | 核心定位与切入点（BP 调研） | 与我们（EvoInfra / 灵境开物）的差异与策略 |
|---|---|---|---|
| **① 直接同行：AI4AI 自主研发创业公司**（BP Slide 12） | • **Hiloop Autoresearch**<br>• **Adaption Labs**（`AutoScientist`）<br>• **元环智能 MetaCircle**<br>• **超衍智能 Apex Intelligence**（`Apex Research` / `Apex-35B`） | • **Hiloop**：给定任务与基线提供自动研究与优化服务；<br>• **Adaption Labs**：自动联合优化数据与训练配方，走 API/产品路线；<br>• **MetaCircle**：用元模型设计与理解 AI、搭建实验工作台；<br>• **Apex**：让 AI 参与模型自身迭代，用自研 35B 模型自证价值 | **差异**：不押注自研大基座，也不止步于单点训练配方；走 **“`<4B` 决策小模型（IWM）撬动 100B+ 大模型 + 真实硬件 Experiment Memory 闭环”** 路线，先从约束最明确的部署/压缩现金流场景（商汤、世纪互联）切入，再延展至 VLA 端侧与 AI for Chip |
| **② 强相邻竞争者 + 潜在合作伙伴：AI Infra 平台**（BP Slide 13 重点双栏对比） | • **无问芯穹（Infinigence）**<br>• **Modular** | • 定位 **AI Infra + 异构算力 + M×N 模型芯片适配**；<br>• 解决 **“AI 在哪里跑、如何被运行”**（更低部署成本、更高算力利用率） | **差异 & 关系**：我们不做另一个传统 AI Infra，而是站在上层的 **“AI 研发自动化层”**，解决 **“下一代 AI 如何被设计和优化出来”**（模型×算法×系统跨层联合搜索）；在推理部署上有相邻竞争，但可作为上下游算力/底座伙伴合作 |
| **③ 通用 Coding Agent**（BP Slide 13） | • **OpenAI Codex**<br>• **Cursor**<br>• **Devin**<br>• **GitHub Copilot**（补充：**Claude Code**） | • 通用端到端代码生成与工程 Agent | **转化对手为杠杆**：通用 Coding Agent 缺乏硬件物理世界模型（HBM/PCIe/Roofline/strict 边界），裸搜效率低且易 OOM；在 `EvoDeploy-Bench` 中将其作为核心基线，在 `EvoInfra` 架构中直接**将其纳为被 `<4B` IWM 掌舵的执行端** |
| **④ 传统模型优化工具链 & AutoML / NAS**（BP Slide 13） | • **硬件工具链**：**NVIDIA（TensorRT 等）**、**Qualcomm**、**AMD**<br>• **AutoML / NAS**：**Google AutoML**、**Microsoft NNI**、**Weights & Biases** | • 硬件工具链偏人工驱动的底层编译/部署套件；<br>• AutoML/NAS 偏单点超参搜索与实验追踪 | **差异**：我们站在这些工具链之上，用自主搜索与代码演化（S1+S2）取代高昂的人工跨栈试错，突破人工启发式规则的局部最优天花板 |
| **⑤ 早期最现实的隐形竞品**（BP Slide 13 特别标注） | • **客户自研工程团队**（5–20 名模型/系统/编译/硬件工程师手工研发） | • 企业内部用专家团队手工调参、写一次性脚本、反复试错 | **破局点**：以 **10–50× 更低试错开销** + **可复现严格无损验收包** + **超越人工手调 SOTA 的帕累托前沿** 证明 ROI，从单项目交付过渡到企业软件订阅 |

### 5.2 技术与论文基线对照（EvoDeploy-Bench 必测对手）

- **自动演化与搜索算法基线**（BP Slide 5–6 & Paper 1/2）：`OpenEvolve`、`Shinka`、`EoH`、`FunSearch`、`Best-N`、纯 `Codex` / `Claude Code` / `AGY`。
- **细分推理引擎与卸载基线**（Paper 2 & Track A）：`vLLM`、`SGLang (HiCache)`、`LMCache`、`llama.cpp`、`KTransformers`、`Ollama`、`MoE-Infinity`、`FreeToken`。
- **应用层 Agent 记忆基线**（Track B 协同对照）：`Mem0 / Mem0g`、`Zep`、`LangMem`、`MemGPT`。

---

## 6. 外部 Infra Benchmark 全景与 `EvoDeploy-Bench` 差异化定位（Paper 2 底稿）

2026 年下半年（尤其是 9–12 月）AI-for-Infra 评测基准呈井喷态势。按评测目标与软件栈层级，现有外部基准可分为 **5 大类**：

### 6.1 五类外部基准全景表（截至 2026.12）

| 类别 | 代表基准 | 时间 / 机构 | 评测对象、规模与核心机制 | 局限 / 与 `EvoDeploy-Bench` 的关系 |
|---|---|---|---|---|
| **① 端到端推理服务优化（Agent）** | **InferenceBench** (`2607.20468`) | 2026.05（ELLIS Tübingen / MPI） | 1×H100 + 2h 预算，部署 OpenAI 兼容服务（Prefill / Decode / 并发吞吐 / 综合 4 场景）+ 95% MMLU-Pro + Integrity Judge | 实证通用 Agent 同预算打不过传统搜参（`8.08×` vs `11.53×`）；局限在单卡 2h 静态单轮负载，无 `tool_wait`、1M 双分账、MoE 卸载与逐 token 无损门禁 |
| **① 端到端推理服务优化（Agent）** | **ServerBench** (`2611.06841`) | 2026.11（CMU InfiniAI Lab / USC） | 让 Agent 设计专用 LLM 服务系统，统一商业指标 **`dollars per dollar`**（达标延迟下每美元 GPU 算力产出 token 价值）+ 有状态会话回放 + 独立验证；Claude Sonnet 5.5 达 vLLM 的 `4.87×` | 非常强的相邻基准，验证了有状态会话回放与经济口径；偏从头/深度定制专用服务，未聚焦标准化中间层无损门禁与跨引擎迁移 |
| **① 端到端推理服务优化（Agent）** | **LMSysDojo-100** (`2612.lmsysdojo-...`) | 2026.11（Google / Dartmouth / Rice） | 从 vLLM & SGLang 的 39,411 个合并 PR 中筛出 **900 个自包含性能优化 PR**，重建封存真机 Playground，以**相对人类专家 PR 增益的归一化得分**打分 | 极高信噪比的“有已知优化余量 + 人类上限对照”范式；偏历史单 PR 复现，缺 1M 超长文、MoE 卸载及真实多轮工具等待企业场景 |
| **② 全栈 AI Infra 优化（训练+推理）** | **Infrathon** (`2611.11995`) | 2026.11（UW / AI2 / Stanford 等） | **25 题**（10 训练 + 15 推理，覆盖 Operator 12h / Module 24h / System 24h），Work / Controller（AI 审稿防作弊）/ Judge 三容器隔离，超 10,000 GPU-h 评测 | 验证了长视野必要性（135/150 在后半段持续涨点，且 25%→50% 预算模型排名翻转）；范围跨训练+推理较宽，与我们的纯推理中间层深挖互补 |
| **② 全栈 AI Infra 优化（训练+推理）** | **Φ-Bench** (`2609.10226`) | 2026.09（中科大 / StepFun / 北大 / 港科大 / 耶鲁 / 宾大） | **85 题**（55 KFC 核函数 + 20 LHI 长视野多文件实现 + 10 E2EO 端到端优化），覆盖 9 大领域，单卡 H20 + AB-BA 成对测速；最强模型 Claude Opus 5 总分仅 `36.53%` | 系统揭示多文件实现（LHI）与硬件边缘优化（最高仅 `5.4%`）是当前大模型最弱项；单卡 H20 为主、E2EO 仅 10 题 |
| **② 全栈 AI Infra 优化（训练+推理）** | **RSIBench-Infra** (`2611.24395`) | 2026.11（清华 AIR / 字节 Seed） | **20 题**生产级训练与推理任务，支持高达 **32 卡 NVIDIA GPU & 华为昇腾 NPU**，跨引擎/内核/指令层改写，首创 **OCI 镜像层提交协议**（防 patch 漏环境依赖） | 生产规模与多卡/NPU 标杆（66.2% 超 `1.10×` 加速）；其 OCI 镜像层隔离交付协议值得我们企业验收借鉴 |
| **② 全栈 AI Infra 优化（训练+推理）** | **AscendInfraBench** (`2612.03065`) | 2026.12（华为 / 浙大） | 面向**华为昇腾 NPU** 的全生命周期 LLM 基础设施工程评测 | 国产算力生态重要对照，对应我们 BP 上游昇腾适配场景 |
| **③ 生产级 Infra 仓库工程（PR / Feature）** | **SWE-Serve** (`2609.26777`) | 2026.09（NVIDIA / UC Berkeley） | 基于 SGLang 真实合并 PR 构建 **53 题**（6 大推理工程族），CPU/单卡 H100 + 闭卷执行 + E2E 回归；发现 **1/3 通过单测的补丁在 E2E 服务测试中被拒**（`45.9%` vs `69.4%`） | 侧重**功能开发与生产正确性**而非极限性能搜索；其“生产正确性鸿沟”与闭卷审计机制直接佐证我们端到端回放门禁的必要性 |
| **③ 生产级 Infra 仓库工程（PR / Feature）** | **InfraDev** (`2610.36589`) | 2026.10（爱丁堡大学 / 腾讯混元） | 从 `Megatron-LM / vLLM / verl` 筛出 **36 个多文件多卡大 PR**（均改 17.4 文件 / 1,818 行，20 题需多卡）；首创**对抗补丁驱动的 Hidden-Probe 联合生成**（拒掉 32% 过官测的伪补丁）；最强模型仅解 `38.9%` | 偏代码仓库开发复现；其共享依赖环境（省 52–57% 存储）与“把失败模式写进 Skill 提分 +10.5%”直接呼应我们的 IWM 记忆机制 |
| **④ GPU 算子 / 内核与软硬协同** | **KernelBench / KernelBench-X** · **FlashInfer-Bench** · **TritonBench / MultiKernelBench** · **KACoBench** (`2612.05286`) | Stanford / FlashInfer(MLSys'26) / 字节 Seed·CUHKSZ·HKUST | 单算子/融合内核生成（`KernelBench`）、生产 trace 热注入（`FlashInfer-Bench`）、Triton/跨芯片内核、**算子-算法联合优化**（`KACoBench`） | 聚焦底层算子/内核层，与我们的上层推理中间层（KV/调度/多级卸载）呈上下层互补 |
| **⑤ 系统压测套件 & Agentic 负载基准** | **MLPerf Inference (v5–v6)** · **InferenceMAX (InferenceX)** · **AIPerf** · **AgentPerfBench** (`2609.34683`) · **MAServeBench** (`2610.40293`) · **PrefixBench-H100** (`2609.19657`) · **BurstGPT / Mooncake / ServeGen** | MLCommons / SemiAnalysis / NVIDIA / IC·剑桥·牛津 / 北大 | 测系统/引擎本身的性能与多智能体层级协作负载（`MAServeBench`）、Agentic 推理性能剖析（`AgentPerfBench`）、前缀复用特征（`PrefixBench-H100`） | **可作底座与负载源**：直接提供真实脉冲、前缀复用与多智能体层级工作流 trace，供 `EvoDeploy-Bench` 复用对照 |

### 6.2 `EvoDeploy-Bench`（Paper 2）的四大不可替代切口

1. **中间层真实生产负载（非单算子、非历史单 PR、非静态单轮）**：覆盖 T1 脉冲高并发、T2 多轮 Agent `tool_wait` 状态迁移（商汤）、T3 128K–1M 超长上下文首读/追问双分账（世纪互联）、T4 稀疏 MoE 带宽自适应卸载（吸纳 FreeToken）、T5 跨引擎（`vLLM / SGLang / llama.cpp`）。
2. **严苛无损与防作弊门禁**：强制防静默截断、校验实际 tokenizer 长度、逐 token `strict_lossless`（实证抓出 `batch>8192` 数值漂移）+ 会话级交叉盲测 + 借鉴 Infrathon/InfraDev 的三容器隔离与对抗探针。
3. **统一双维度成本账本（API $ × GPU-s）**：所有基线（人工调参、原生引擎、Codex / Claude Code / AGY、OpenEvolve / FunSearch / EoH、EvoInfra + IWM）在同一墙钟/等成本帕累托前沿上同台竞技。
4. **评测—训练一体化闭环靶场**：不仅离线打榜，更能直接作为 `EvoInfra`（Paper 1）与 `IWM` 后训练（Paper 3）的真机轨迹与正/负样本生产靶场。

---

## 7. 前沿 AI-for-Infra 优化方法全景（alphaXiv 2026.06–12 调研）

结合 `alphaXiv` 最新文献调研，当前 AI Infra 优化方法正沿 **两条主线** 快速演进，每条都直接对应我们的架构升级或差异化立意：

### 7.1 主线 A：AI Agent / 世界模型驱动的自主 Infra 优化范式（直接对标 Paper 1 & Paper 3）

| 论文 / 系统 | 时间 / 机构 | 核心方法机制 | 对 `EvoInfra × IWM` 的直接借鉴与差异化 |
|---|---|---|---|
| **LMSysDojo** (`2612.lmsysdojo-...`) | 2026.11（Google / Dartmouth / Rice） | 提出 **Gap Analysis**（分析器定位瓶颈→提机制→先预测收益，仅实现预测最高方案；50 路并行达人类专家 `103.8%`）+ **Analysis RL**（**冻结实现器、只训分析器**，有效学习信号 rollout 占比从全求解器 `0%` 升至 `67%`，训后 `Qwen3.5-9B` 追平未训 `27B`） | **最强范式共鸣 & 必须重点区分**：Google 用实证直接背书了我们“**冻结大执行器 + 只训小决策脑**”的核心路线！我们的差异化：① **双头决策模型**（Policy Head + 校准风险头预测 `P(OOM)/P(strict_pass)`）而非纯分析文本；② **Typed Action DSL + `guided_json`** 零幻觉；③ **SFT → Action-DSL OPD → Online GRPO + 成本感知路由**（`direct_apply / codex / agy`） |
| **A2Optimizer** (`2611.36831`) | 2026.11（KAIST / a2sys） | 针对“每次迭代都要跑真机 GPU 压测拖慢 Time-to-Efficiency”的痛点，用 **A2Sim 性能仿真器**作为目标集群的 CPU 代理模型，大部分候选在 CPU 仿真过滤，GPU 只做最终验证 | 与我们 **IWM 0-GPU 脑内仿真（Critique）** 目标一致；A2Optimizer 偏手工离散事件仿真器（建模新算子/复杂缓存有偏差），我们用 **真机正负轨迹持续校准的神经世界模型（Critic Head）**，并可融合确定性 Roofline 硬约束形成“物理+神经混合预筛” |
| **RoofLang** (`2609.12551`) | 2026.09（微软研究院 MSR / 上海星云智算） | 跳出基于现有框架的 profiling 局部寻优，用**计算图 + 硬件拓扑图 DSL + 语义等价图变换 + Roofline 离散事件仿真器**，让 Agent 在实现无关层探索全新推理架构（如 CP/TP/PD 分离/KV 搬运拓扑） | 直接呼应我们 BP 的 **GraphIR / ADSL** 思想！可在远期（BP 场景三 AI for Chip / 多卡 1M 架构搜索）结合 RoofLang 风格的语义等价图变换 |
| **RSInfer** (`2612.05815`) | 2026.12（港科大 / 阿里） | 解决现有引擎（vLLM/SGLang）每次改代码需 **1–15.5 分钟重启**、热补丁污染 CUDA Graph 与残余状态的问题：微内核解耦常驻 GPU 状态与无状态逻辑，实现 **1.00–2.22s 事务级热重载（提速 32×–99×）** + 零 HBM 残余回滚 + 异步冷启动复验 | **极强工程参考**：直接命中我们 S2 代码演化最大的壁垒（重启慢、验证贵）；后续可在验证器层探索“权重常驻守护进程 + 受控热重载 + 异步冷启 strict 复核”，大幅压降演化墙钟时间 |
| **μSmith** (`2612.02898`) & **WeaveLayer** (`2612.03253`) | 2026.12（NVIDIA / 多伦多大学） | **μSmith**：打破通用引擎分层抽象，让 Agent 按“模型×硬件×负载”从头编译**显式内核图专用引擎**（GB300 同速吞吐高达通用引擎 `16×`，A100 跑 DeepSeek-V4.1-Flash 超 H100 vLLM `1.72×`）；**WeaveLayer**：介于通用引擎与一次性专用栈之间的 Agent 友好推理框架 | 代表“专用化引擎工厂”趋势；与我们的 S2 中间层演化互补，同时支撑 BP 长期“按场景交付专用引擎/配方 IP”的商业叙事 |
| **Arbor** (`2606.12563`) | 2026.06（AMD） | 系统研究**搜索策略（Search Policy）如何塑造系统优化 Agent 的行为**，跨越内核、融合、KV 管理、量化、调度与通信重叠 | 可作为 Paper 1 搜索策略消融（HERO vs MAP-Elites vs 树搜索/束搜索）的直接参考文献 |

### 7.2 主线 B：Agentic Serving & KV 缓存系统底层优化方法（直接反哺 Scope D1–D4）

| 论文 / 系统 | 时间 / 机构 | 核心系统创新 | 对应 Scope 落点 |
|---|---|---|---|
| **Evolving Infra** (`2611.12304`) | 2026.11（MIT Song Han / Berkeley Ion Stoica 等） | 解耦计算（PD 角色）与分布式 KV 缓存管理，节点可在 Prefill/Decode 间动态切换，结合 Agent 上下文管理信号指导分布式 KV 驱逐与迁移（256×GB300 上 E2E 降 `4.1×`、P95 TTFT 降 `14×` over NVIDIA Dynamo） | **D1 + D4（多卡 PD 动态切换 + Agent 感知 KV）**；⚠️ **命名冲突预警**：该高热度论文（`mit-han-lab/EvolvingInfra`）与我方 `EvoInfra` 高度撞名，论文投稿前需注意命名区分或清晰界定！ |
| **TripleKV** (`2611.25112`) | 2026.11（UIUC / IBM Research） | 面向多轮工具调用 Agent 的三层 KV 管理（Predict–Prefetch–Protect）：用**工具耗时预测器**提前将 SSD 里的 KV 预取进 Host DRAM（不抢占宝贵 GPU 显存）+ 消除 GPU/DRAM 重复副本 + Victim Cache；关键路径 SSD 读取从 `45–76%` 降至 `<10%`，P95 TTFT 降 `49%` | **D1 + D2（商汤 `tool_wait` 升级版）**：直接补强我们现有 2 层（GPU↔CPU）向 3 层（GPU↔DRAM↔SSD）预测预取的策略原语 |
| **Flat KV Cache Storage** (`2610.38355`) | 2026.10（复旦 / 北大 / 中科院计算所 / 小红书） | 打破传统 DRAM 作为 NVMe 上级缓存的分层假设，提出**扁平化 DRAM+NVMe KV 存储架构**解决生产负载下的容量与写放大瓶颈 | **D2（多级存储重构参考）** |
| **LoomKV** (`2611.32954`) & **FlashOffloading** (`2611.07542`) | 2026.11（华东师大·中兴 / 华为昇腾） | **LoomKV**：GPU→SSD 的**严格无损 KV 压缩卸载**；**FlashOffloading**：超长上下文低延迟 KV 卸载流水线 | **D2 + D4（严格无损下的 1M 显存扩充）**，可直接作为世纪互联 1M 调优的无损候选思路 |
| **MORTIS** (`2611.08638`) · **Barter** (`2611.36233`) · **Contexture** (`2611.26980`) · **HEAR Protocol** (`2610.06597`) | 2026.10–11（上交·密歇根 / 中大 / NTU·微软 / 哈工大深圳） | 编译器引导细粒度 KV 切分（`MORTIS`）、工具交错工作流中权衡 KV 保留与作业进度（`Barter`）、运行时上下文驱逐（`Contexture`）、Agent Harness 与推理引擎双向协同协议（`HEAR`） | **D1 + D5（Agent Harness × 推理引擎协同）** |
| **Serving Agentic Robot Fleets** (`2611.01404`) | 2026.11（华为） | 研究“VLM 大脑 + 工具框架 + VLA 动作策略”机器人车队服务中的 KV Cache 颠簸（Thrashing）与准入控制 | **D6 + BP 场景二（具身 VLA 端云服务）**直接参考 |

### 7.3 调研后的 3 条高优先级战略提醒

1. **命名决策已定稿（避坑 `Evolving Infra`）**：MIT Song Han + Berkeley Ion Stoica 团队已于 2026 年 11 月开源运行时自适应服务系统 **`Evolving Infra`**（`mit-han-lab/EvolvingInfra`，与我方技术路线完全正交但高度撞名）。我方已正式定名对外品牌与三篇论文系列为 **`EvoDeploy`**（*Evolving Deployment Infra Optimization*）× **`EvoDeploy-Bench`** × **`InfraWM` (IWM)**，彻底消除撞名风险；内部代码目录 `evoinfra/` 在开源前统一切换。
2. **Paper 3 与 Google `LMSysDojo` 的正交护城河**：`LMSysDojo`（2026.11）已验证“冻结大实现器 + RL 训 `Qwen3.5-9B` 分析器”，我们要把差异点打穿在：**① Dual-Head Calibrated Critic（含 OOM/strict 风险校准与批量 <50ms 预筛）**、**② Typed Action DSL + `guided_json` 零幻觉约束**、**③ Action-DSL OPD + 成本感知路由（`direct_apply / codex / agy`）**、**④ 跨引擎/跨架构（Dense→MoE）零样本迁移**。
3. **验证速度的下一代杠杆（吸收 `RSInfer` + `A2Optimizer`）**：`RSInfer`（热重载提速 32–99×）与 `A2Optimizer`（CPU 仿真器预筛）分别从“缩单次真机验证耗时”和“减真机验证次数”两个方向打穿瓶颈——前者可指导我们升级 S2 验证器，后者与我们的 IWM 0-GPU Critique 路线高度互补。
