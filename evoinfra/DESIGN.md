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

## 4. 54153（2×A100-80GB）双卡联调拓扑

- **服务器**：`ssh -p 54153 root@115.190.90.101`（2×A100-SXM4-80GB NV12，有外网，根盘 30G 仅剩 ~3.1G → 所有权重、缓存、训练 venv、checkpoint 强制落盘 `/vepfs-mlp2/xts001/400119/zgca-deploy-bench`）。
- **物理隔离原则（防计时抖动）**：
  - **GPU0 (`:8020`)**：专供本地小模型 `Qwen3.5-4B / 9B`（`--enable-lora`）及离线 SFT/RL 微调；通过 SSH 端口转发映射到本机 `http://127.0.0.1:18020/v1`。
  - **GPU1 (`:8011`)**：专供被优化目标模型（已就绪权重：`Qwen3-8B-ms`、`Llama-3.1-8B-Instruct`、`qwen3.6-35b-a3b`）与 `bench/` 真机评测，由本机 `RemoteSSHVerifier` 远程触发并拉回标准 `VerifyResult`。
- **一键运维脚本**：`evoinfra/scripts/server_54153.sh`（支持 `status` / `sync` / `download-slm` / `serve-slm` / `stop-slm` / `tunnel` / `check-train-env`）。

---

## 5. 一套框架支撑三类核心任务

| 下游场景 | Artifact 模式 | 大模型 Executor | 小模型 Adapter | Verifier |
|---|---|---|---|---|
| **商汤多轮 Agent KV 优化 / 世纪互联 1M 调优** | `param_s1`（引擎启动/多卡参数） | `codex` / `agy` | 本地 `Qwen3.5-4B/9B` | 桥接现有 `bench/` + `strict_lossless` |
| **30 天纯 LLM 论文（vLLM V1 插件演化）** | `patch_s2`（白名单文件 diff + AST 门禁） | `codex` / `agy`（支持隔离 worktree） | `Qwen3.5-4B/9B`（Gen 0 → Gen 3） | 25s 冒烟 + 4m 全量两级漏斗 |
| **论文受控消融实验（零代码改动）** | `param_s1` / `patch_s2` | `codex` / `agy` / `noop`（纯小模型） | `slm_http` / `heuristic` / `null`（纯大模型） | 同口径统一 Verifier + `CostLedger` |

---

## 4. 模块与契约边界

- `evoinfra/contracts.py`：全部 JSON 数据契约（`StatePacket` / `InfraAdapterPacket` / `CandidateArtifact` / `GateResult` / `CritiqueDecision` / `VerifyResult` / `InfraLesson` / `TrajectoryRecord` / `CostEntry`）与 5 个核心 `Protocol`。
- `evoinfra/config.py`：统一配置 dataclass，支持 YAML/JSON 加载与内置消融预设（`full` / `large_only` / `large_rag` / `small_only` / `heuristic`）。
- `evoinfra/artifacts/`：统一 S1（参数配置，复用 `autotune.space`）与 S2（白名单代码补丁 + AST 静态安全检查 + worktree 应用/回滚）。
- `evoinfra/adapters/`：`Qwen3.5-4B/9B` OpenAI-compatible HTTP 适配器（支持 vLLM / SGLang / Ollama / MLX / llama-server）、Heuristic 适配器、Null 适配器（Large-Only 消融）、Fake 适配器。
- `evoinfra/executors/`：`CodexCLIExecutor`（`codex exec --output-schema --json`）、`AGYCLIExecutor`（`agy -p --output-format json --json-schema`）、`NoOpExecutor`（Small-Only 消融）、`FakeExecutor` 与统一 `CostLedger`。
- `evoinfra/verifiers/`：两级漏斗验证器协议、`AutotuneVerifierBridge`（无缝复用现有 `autotune/evaluate.py` + `strict_lossless.py`）与 `FakeVerifier`。
- `evoinfra/memory/`：SQLite 持久化 `ExperimentStore` + 可插拔归档策略（`ParetoArchive` / `IslandArchive` / `HeroRecombiner`）。
- `evoinfra/evolution/`：一键导出 SFT / DPO / GRPO 训练数据集 JSONL + 外循环训练回调契约。
- `evoinfra/viz/`：零外部依赖自包含 HTML + 矢量 SVG 可视化引擎（每次 `run` 自动出 `dashboard.html`、每次 `ablate` 自动出 `ablation_dashboard.html`，并提供 `evoinfra visualize` 多实验同轴帕累托对比）。
- `evoinfra/runner.py` & `evoinfra/cli.py`：核心状态机（支持预算控制、Critic fast-retry、断点续跑、消融对比）与命令行入口 `python3 -m evoinfra`。

---

## 5. 不破坏现有仓库边界

- **只读复用**：`bench/`、`engine/`、`autotune/space.py`、`autotune/evaluate.py`、`autotune/strict_lossless.py`。
- **零重依赖**：核心框架仅使用 Python 标准库（JSON / SQLite / urllib / subprocess / ast / unittest），无须安装额外包即可离线完整运行和单测。
