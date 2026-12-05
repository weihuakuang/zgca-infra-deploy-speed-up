# EvoInfra — Self-Evolving Infra World Model (IWM) × Frontier Coding Agent Framework

> **核心定位**：以本地轻量小模型（`Qwen3.5-4B / 9B`）+ 真机实验记忆库构建可自进化的 **Infra World Model（IWM · 系统世界模型）**，在不修改冻结前沿编程智能体（`Codex` / `AGY`）权重的前提下，通过 **内循环（Steer 物理规划 → Execute 受控合成 → Critique 0-GPU 脑内仿真拦截 → Two-Stage Verify 真机验证 → Distill 误差归因）** 与 **外循环（Trajectory Export → SFT/DPO/GRPO 校准 IWM 权重）**，以小博大撬动跨负载、跨引擎、跨芯片的 AI Infra 自主进化。

---

## 1. 核心范式：为什么需要「Infra World Model (IWM)」

冻结的通用编程智能体（`Codex` / `AGY`）擅长代码阅读、跨文件重构与补丁合成，但天生缺乏对目标硬件与推理引擎（HBM、NVLink/PCIe 带宽、KV 分页、Roofline、strict 数值边界）的**物理世界模型**——直接盲搜不仅编译/校验通过率低，还会反复在真机上试错烧卡时。

**EvoInfra** 用本地 `Qwen3.5-4B / 9B` + `Experiment Memory` 构成可塑的 **Infra World Model (IWM)**，以三个挂载点包裹冻结大模型（$System^* = Agent_0 \oplus IWM_{\theta}$）：

1. **Hook ① `steer`（物理规划 / Planning）**：IWM 将硬件画像、Roofline 账本与历史成败记忆压缩为结构化 `InfraAdapterPacket`（瓶颈诊断 + 先验锚定残差假设 + 不可触碰红线 + 编辑白名单），定向引导 `Codex` / `AGY`。
2. **Hook ② `critique`（0-GPU 脑内仿真 / Mental Rollout）**：在候选配置/代码补丁上真机前，先过确定性 `StaticGate`（Schema / AST / 白名单 / 显存硬预算），再由 IWM 在 GPU 外毫秒级推演该改动是否会 OOM、破坏 strict 无损或收益偏弱：
   - `PASS`：放行进入两级真机验证；
   - `REVISE`：附具体物理反驳理由，打回 `Codex` / `AGY` 当场重写（0 GPU 成本 fast-retry）；
   - `REJECT`：直接剪枝记账，不浪费 GPU 卡时。
3. **Hook ③ `distill`（世界模型校准与外循环反哺）**：真机返回 `Telemetry` 后，IWM 对比「脑内推演 vs 真机实测」生成结构化 `InfraLesson` 写回记忆库，同时落盘完整 `TrajectoryRecord`；外循环一键导出 **SFT / DPO（同父代胜负对）/ GRPO（带标量 reward）** 数据微调 `Qwen3.5-4B/9B` LoRA 权重（`Gen 0 → Gen 1 → Gen K`），实现**不改大模型权重却让大模型越跑越懂硬件物理**。

---

## 2. 端到端双循环数据流

```text
                ┌───────────────────────────────────────────────────────┐
                │      外循环 · Self-Evolution（离线 / 夜间）            │
                │  TrajectoryExporter (SFT / DPO / GRPO) ─► LoRA Train  │
                └──────────────────────────▲────────────────────┬───────┘
                                           │ Trajectory + Reward│ 热加载新权重
┌──────────────────────────────────────────┴────────────────────▼───────────┐
│                      内循环 · EvoInfra Runner                              │
│                                                                            │
│  Archive & Memory ──StatePacket──► [Hook ① SmallModel.steer()]            │
│  (Pareto / Island / HERO)                  │ InfraAdapterPacket (ΔKnow)   │
│         ▲                                  ▼                              │
│         │                         [LargeExecutor: Codex / AGY]            │
│         │                                  │ CandidateArtifact (S1/S2)    │
│         │                                  ▼                              │
│         │                         [StaticGate + Hook ② SmallModel.critique]│
│         │                          └─ REVISE (≤K) ─► 打回大模型重写 (0 GPU) │
│         │                          └─ PASS ────────┐                      │
│         │                                          ▼                      │
│  [Hook ③ SmallModel.distill()] ◄──Telemetry── [TwoStageVerifier]          │
│   写入 Lesson + Archive + Trajectory           Stage1 冒烟 → Stage2 全量   │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. 三阶段演进路线（对齐 `@bp` 设计文档：`training_free` → `sft` → `rl`）

| 阶段 | 标识 (`--stage`) | 小模型状态（`Qwen3.5-4B/9B`） | 训练动作 | 54153 双卡分工（2×A100-80GB） | 晋级门禁 |
|---|---|---|---|---|---|
| **Stage 0 · Training-Free** | `training_free` | 零样本基座 + 非参数 `Experiment Memory`（对比经验 / 硬红线 / HERO 重组） | 无参数更新 | GPU0 `:8020` 跑小模型；GPU1 `:8011` 跑被测服务 + Verifier | 跑通端到端双模型闭环，积累 ≥6 条 `strict_ok` 轨迹并导出 SFT 种子 |
| **Stage 1 · SFT 冷启动** | `sft` | `Qwen3.5-4B/9B + SFT LoRA (Gen 0)`（vLLM `--enable-lora` 热加载） | 开源引擎 PR + Roofline 物理题 + Stage 0 优胜轨迹做 LoRA SFT | 白天 GPU0 服务 SFT-LoRA + GPU1 评测；空闲时段 GPU0/1 训 LoRA | 对比 `training_free` 提效，产出 ≥12 条 `strict_ok` 与 ≥10 对同负载 DPO 偏好对 |
| **Stage 2 · RL 自进化** | `rl` | `Qwen3.5-4B/9B + DPO/GRPO LoRA (Gen 1→K)` | 离线 DPO + 夜间在线 GRPO（以真机多目标 Reward 为信号） | 白天 GPU0 `Gen t` 撬动 Codex/AGY + GPU1 真机验证；夜间 GPU0 在线 GRPO 产出 `Gen t+1` | 产出 `Gen 0→K` 自进化曲线、4B vs 9B 规模律、Codex vs AGY 迁移与 MoE 零样本迁移 |

---

## 4. IWM Decision Model 演进架构（从 Chat-JSON 到真正决策模型）

54153 真机首测揭示了一个关键事实：当未微调的 `Qwen3.5-4B` 以自由聊天（Chat-JSON）模式工作时，容易把算力消耗在冗长自然语言上，甚至幻觉出不存在的调度策略（如 `pctp` / `stack`）或给出未校准的 `win_prob`。因此，IWM 的中长期核心架构是把小模型从**自由文本聊天器**彻底改造成**基础设施决策模型（Infra Decision Model）**，包含四大组件：

### 4.1 Typed Action Space（类型化决策 DSL）+ 语法受限解码
把小模型的输出空间从开放式长文本压缩为紧致、可静态验证的 **Action DSL**，并在推理期通过 vLLM `guided_json` / `structured_outputs`（FSM 语法受限解码）强制约束词表采样，从物理上消灭非法字段、非法枚举与 JSON 损坏：

```json
{
  "bottleneck_type": "kv_capacity | prefill_compute | decode_bw | pcie_offload | scheduler_queue | strict_boundary",
  "decision_op": "tune_s1_knobs | edit_s2_policy | recombine_hero | rollback_anchor | early_stop",
  "target_scope": ["max_num_seqs", "gpu_memory_utilization"],
  "delta_spec": {"max_num_seqs": "+16", "gpu_memory_utilization": "0.80"},
  "executor_route": "direct_apply | codex | agy | reject",
  "confidence": 0.82
}
```
- **`target_scope` 动态白名单绑定**：运行时仅允许从当前任务的 `allowed_knobs`（S1）或 `whitelist_paths`（S2）中采样，零训练即可彻底杜绝修改冻结字段与幻觉字段。
- **`executor_route` 成本感知路由**：简单 S1 残差调参可走 `direct_apply`（0 大模型 API 费用），复杂 S2 跨文件补丁再路由至 `codex` / `agy`，明显劣质方案直接 `reject`。

### 4.2 Dual-Head Decision Architecture（策略头 + 校准价值/风险评估头）
在共享的 `Qwen3.5-4B / 9B`（+ LoRA）骨干上挂载双头结构，使 IWM 同时承担 **Decision Policy（决策器）** 与 **World-Model Critic（物理仿真器）**：

```text
StatePacket (硬件画像 + Roofline + 历史记忆 + 候选 Diff/参数)
                    │
                    ▼
    [ Qwen3.5-4B / 9B + IWM LoRA Backbone ]
           │                        │
           ▼                        ▼
  ┌────────────────────┐   ┌──────────────────────────────────────────┐
  │  Policy Head       │   │  Calibrated Value & Risk Critic Head     │
  │  (Constrained DSL) │   │  (Lightweight MLP on final hidden state) │
  ├────────────────────┤   ├──────────────────────────────────────────┤
  │ • bottleneck_type  │   │ • 连续预测: [ΔE2E%, ΔTTFT%, ΔVRAM%]       │
  │ • decision_op      │   │ • 风险校准: [P(OOM), P(strict_pass)]      │
  │ • target_scope     │   │ • 综合打分: ExpectedReward + Uncertainty  │
  │ • executor_route   │   │ • <50ms 批量预筛 16–64 个候选 (Top-K剪枝) │
  └────────────────────┘   └──────────────────────────────────────────┘
```
- **<50ms 批量 Best-of-N 预筛**：单次 GPU0 前向即可并发打分 16–64 个候选配置或代码补丁，先按 `P(OOM)` / `P(strict_pass)` 硬门控过滤，再取 Top-K 送入 Codex/AGY 或 GPU1 真机验证，目标剪枝率 **85%–95%**。

### 4.3 Decision-Oriented 三步训练法（负样本全利用）
1. **Step A · Critic World-Model 监督预训练（全量轨迹利用）**：不仅用成功轨迹，更充分利用所有 OOM、strict fail、假收益退化的**负样本轨迹**（常规 SFT 会直接丢弃），用 Huber Loss 回归 `[ΔE2E%, ΔTTFT%, ΔVRAM%]`、用 BCE + Temperature Scaling 校准 `[P(OOM), P(strict_pass)]`，大幅降低预期校准误差（ECE）。
2. **Step B · Policy SFT + Action-DSL OPD（On-Policy Distillation）**：在学生模型自身真实的 on-policy 演化状态上，以紧致 Action DSL 分布（而非冗长 CoT 散文）为蒸馏对象，融合前沿教师策略与真机遥测反事实归因，消除离线 SFT 分布漂移。
3. **Step C · Hardware-Grounded RL + 自适应路由**：基于真实多目标 `Reward` 与 `CostLedger`（API $ + GPU-s），执行离线 DPO + 夜间在线 GRPO + Contextual Bandit 路由优化，学会在效果与成本帕累托前沿上自主决策。

### 4.4 平滑工程演进路径（零破坏现有 `InfraAdapterProtocol`）
- **近期（Stage 0 / Paper 1）**：在 `SLMHttpAdapter` 中接入 vLLM `guided_json` 动态受限决策解码，不训权重即先消除小模型幻觉。
- **中期（Stage 1–2 / Paper 3）**：新增 `DecisionModelAdapter`（实现同一 `InfraAdapterProtocol`），支持独立 Value/Risk Head 推理与批量候选 Top-K 预筛，现有 `Runner / Memory / Verifier` 零改造无缝切换。

---

## 5. 54153（2×A100-80GB）双卡联调拓扑

- **服务器**：`ssh -p 54153 root@115.190.90.101`（2×A100-SXM4-80GB NV12，有外网，根盘 30G 仅剩 ~3.1G → 所有权重、缓存、训练 venv、checkpoint 强制落盘 `/vepfs-mlp2/xts001/400119/zgca-deploy-bench`）。
- **物理隔离原则（防计时抖动）**：
  - **GPU0 (`:8020`)**：专供本地小模型 `Qwen3.5-4B / 9B`（`--enable-lora`）及离线 SFT/RL 微调；通过 SSH 端口转发映射到本机 `http://127.0.0.1:18020/v1`。
  - **GPU1 (`:8011`)**：专供被优化目标模型（已就绪权重：`Qwen3-8B-ms`、`Llama-3.1-8B-Instruct`、`qwen3.6-35b-a3b`）与 `bench/` 真机评测，由本机 `RemoteSSHVerifier` 远程触发并拉回标准 `VerifyResult`。
- **一键运维脚本**：`evoinfra/scripts/server_54153.sh`（支持 `status` / `sync` / `download-slm` / `serve-slm` / `stop-slm` / `tunnel` / `check-train-env`）。

---

## 6. 一套框架支撑三类核心任务

| 下游场景 | Artifact 模式 | 大模型 Executor | 小模型 Adapter | Verifier |
|---|---|---|---|---|
| **商汤多轮 Agent KV 优化 / 世纪互联 1M 调优** | `param_s1`（引擎启动/多卡参数） | `codex` / `agy` | 本地 `Qwen3.5-4B/9B` | 桥接现有 `bench/` + `strict_lossless` |
| **30 天纯 LLM 论文（vLLM V1 插件演化）** | `patch_s2`（白名单文件 diff + AST 门禁） | `codex` / `agy`（支持隔离 worktree） | `Qwen3.5-4B/9B`（Gen 0 → Gen 3） | 25s 冒烟 + 4m 全量两级漏斗 |
| **论文受控消融实验（零代码改动）** | `param_s1` / `patch_s2` | `codex` / `agy` / `noop`（纯小模型） | `slm_http` / `decision_model` / `heuristic` / `null`（纯大模型） | 同口径统一 Verifier + `CostLedger` |

---

## 7. 模块与契约边界

- `evoinfra/contracts.py`：全部 JSON 数据契约（`StatePacket` / `InfraAdapterPacket` / `CandidateArtifact` / `GateResult` / `CritiqueDecision` / `VerifyResult` / `InfraLesson` / `TrajectoryRecord` / `CostEntry`）与 5 个核心 `Protocol`。
- `evoinfra/config.py`：统一配置 dataclass，支持 YAML/JSON 加载与内置消融预设（`full` / `large_only` / `large_rag` / `small_only` / `heuristic`）。
- `evoinfra/artifacts/`：统一 S1（参数配置，复用 `autotune.space`）与 S2（白名单代码补丁 + AST 静态安全检查 + worktree 应用/回滚）。
- `evoinfra/adapters/`：`Qwen3.5-4B/9B` OpenAI-compatible HTTP 适配器（支持 vLLM `guided_json` 受限解码 / SGLang / Ollama / MLX / llama-server）、规划中的 `DecisionModelAdapter`（Dual-Head Policy + Calibrated Value/Risk Critic）、Heuristic 适配器、Null 适配器（Large-Only 消融）、Fake 适配器。
- `evoinfra/executors/`：`CodexCLIExecutor`（`codex exec --output-schema --json`）、`AGYCLIExecutor`（`agy -p --output-format json --json-schema`）、`NoOpExecutor`（Small-Only 消融）、`FakeExecutor` 与统一 `CostLedger`。
- `evoinfra/verifiers/`：两级漏斗验证器协议、`AutotuneVerifierBridge`（无缝复用现有 `autotune/evaluate.py` + `strict_lossless.py`）与 `FakeVerifier`。
- `evoinfra/memory/`：SQLite 持久化 `ExperimentStore` + 可插拔归档策略（`ParetoArchive` / `IslandArchive` / `HeroRecombiner`）。
- `evoinfra/evolution/`：一键导出 SFT / DPO / GRPO / Critic 监督训练数据集 JSONL + 外循环训练回调契约。
- `evoinfra/viz/`：零外部依赖自包含 HTML + 矢量 SVG 可视化引擎（每次 `run` 自动出 `dashboard.html`、每次 `ablate` 自动出 `ablation_dashboard.html`，并提供 `evoinfra visualize` 多实验同轴帕累托对比）。
- `evoinfra/runner.py` & `evoinfra/cli.py`：核心状态机（支持预算控制、Critic fast-retry、断点续跑、消融对比）与命令行入口 `python3 -m evoinfra`。

---

## 8. 不破坏现有仓库边界

- **只读复用**：`bench/`、`engine/`、`autotune/space.py`、`autotune/evaluate.py`、`autotune/strict_lossless.py`。
- **零重依赖**：核心框架仅使用 Python 标准库（JSON / SQLite / urllib / subprocess / ast / unittest），无须安装额外包即可离线完整运行和单测。
