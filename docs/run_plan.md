# 启动运行方案：Qwen3-8B 部署中间层基准（LLM 方向 · 首周）

> 版本：v1 / 2026-11-07（周六）
> 依据：`README.md`（组内分工与首周要求）、`模型部署中间层优化基准_研究实施计划.docx`（2026-11-01）
> 支撑材料：[服务器盘点](server_inventory.md) · [基线配置与前期资料](prior_art.md) · [评测入口接口设计](eval_harness_design.md)
> 本文回答三件事：**任务边界是什么、在哪台机器上怎么起、首周每一步怎么验收。**

---

## 0. 一页纸结论

> **2026-11-07 21:05 更新：主用机由 29886 改为 54153**（用户确认该机 stage2 流水线可停）。变更原因、停止记录与实测数据见 §11。

1. **首周主用机 = 端口 54153**（`di-20260615120621-792lc`，2×A100-SXM4-80GB NVLink）：原占用的 stage2 蒸馏流水线已按"停 monitor → 停蒸馏 → 停 vLLM"顺序停止并留档可恢复；Qwen3-8B 权重经 ModelScope 落到本机，**vLLM 0.30.0 服务已起并冒烟通过**（详见 §0.1）。
2. **29886 降为备份/对照机**（1×A100，vLLM 0.16.0 + 现成 base 权重）：不装包即可起服务，用来做"同模型换引擎版本"的交叉校验；也保留为主用机被回收时的替代。
3. **29139 仍是第二阶段机**（2×A100，各剩 43.9G，0.22.0 + LMCache 0.4.5）：权重问题现在有解——54153 有外网可直接下载，再经 TOS/对象存储或平台通道进入 29139；TOS 通道本身仍未验证。
4. **本方案的核心风险不是算法，是环境**：根盘小（54153 剩 5.4G）必须把缓存/权重全放共享盘；三机共享盘前缀互不可见、内网不通；三机 vLLM 版本 0.16/0.22/0.30 不一致；hf-mirror 直连只有 0.4MB/s（ModelScope 32MB/s）。
5. **首周交付**：两类负载（高并发短对话 / 智能体工具调用）各 3 次的时延-显存基线 + 一个能跑通的"统一数据→评测入口→适配器→插桩→统一结果"最小闭环；D5 冻结 schema v1 与起点 commit。

### 0.1 当前实测状态（2026-11-07 21:05，54153）

| 项 | 实测值 | 证据 |
|---|---|---|
| 引擎 | vLLM **0.30.0+cu129**（torch 2.13.0+cu129，私有 venv 只读复用） | `results/smoke_serve.log` |
| 模型 | Qwen3-8B（ModelScope 版，16G，chat template **存在**） | `models/Qwen3-8B-ms` |
| 起服务参数 | `max-model-len 8192`、`max-num-seqs 64`、`max-num-batched-tokens 8192`、`block-size 16`、`gpu-memory-utilization 0.85`、prefix caching + chunked prefill 开 | 日志 `non-default args` |
| 冷启动 | **186 s**（含首次 kernel/图编译；权重加载 16.6s） | 轮询 `/v1/models` 计时 |
| KV 池 | **50.38 GiB / 366,832 token**，8K 上下文下**最大并发 44.78×** | `gpu_worker.py` + `kv_cache_utils.py` 日志 |
| 生成正确性 | `/v1/completions` 与 `/v1/chat/completions` 均返回合理文本 | 冒烟响应 |
| prefix caching | 4,006-token 前缀：冷 322ms → 热 29ms（≈11×）；`prefix_cache_hits_total=8000` | 服务 `/metrics` |
| GPU 占用 | 卡 0 68.0 GiB / 51%（生成中），卡 1 空闲 | `nvidia-smi` |


### 0.2 首周基线结果（2026-11-07 完成，详见 [baseline_v1.md](baseline_v1.md)）

| 场景 | 并发 | 吞吐 | TTFT p50 | E2E p99 | 显存峰值 | 前缀命中 |
|---|---|---|---|---|---|---|
| short_chat（ShareGPT 1000 条，ISL p50=739） | 64 | 13.42 req/s · 1,717 tok/s | 0.94 s | 5.48 s | 69.3 GB | 0% |
| short_chat | 128 | 13.48 req/s · 1,725 tok/s | 5.59 s | 11.19 s | 69.3 GB | 0% |
| short_chat | 256 | 13.42 req/s · 1,718 tok/s | 14.88 s | 20.90 s | 69.3 GB | 0% |
| agent_tool（20 会话×3 轮，4K/8K/12K） | 8 | 1.35 req/s · 172.8 tok/s（含工具等待） | 0.059 s | 2.11 s | 69.3 GB | 99.3% |

**一句话结论**：单卡 A100-80G 在 Qwen3-8B + 128 输出 token 下吞吐饱和在 ~1,720 tok/s / 13.4 req/s，并发 64→256 只增加排队（TTFT 0.94s→14.88s）；长上下文 12K 的单请求 ITL 只比 740 token 慢约 20%（11ms→13.3ms）；多轮工具调用的精确前缀命中 99.3%，热缓存 TTFT 仅 58.5ms。中间层优化的着力点因此是"同等吞吐下的尾延迟 + prefill 复用 + 显存容量"，而不是 decode 带宽。

> **11-08 补测**：冷启动 TTFT（首跑 716.6ms vs 热稳态 59.3ms）与 prefix caching 开/关对照（TTFT 15.5×、E2E p99 3×、吞吐 +50%）已完成，见 [exp_20261108_prefix_cache.md](exp_20261108_prefix_cache.md)。
>
> **v1.1 更正（11-08）**：v1 里 agent_tool 的 0.79 req/s / TTFT 119ms / E2E 6.2s 与"12K 解码慢 4×"是 `VLLM_BATCH_INVARIANT=1` 污染的结果，已作废；short_chat 复现误差 <1%。详见 [baseline_v1.md](baseline_v1.md) §4.7。

---

## 1. 任务解读与边界

### 1.1 这个基准在比较什么

模型、质量要求、评测入口全部固定，只允许动**部署中间层**：KV 缓存管理、多级缓存、分页与内存块、CPU/GPU 数据搬运、计算切换与权重卸载、请求调度、压缩与近似复用（研究计划 §3 表 2）。三类方法（人工调参 / Codex / 自研智能体）在同一硬件、同一数据、同一 10 小时预算下各出方案，看谁能把"时延 × 显存 × 稳定性"做得更好。

`README.md` 给到我的角色是：**LLM 方向负责人（Qwen3-8B）+ 评测入口搭建**。首周两件事：用 vLLM 把 Qwen3-8B 跑通；在"高并发短对话"和"智能体工具调用"两种请求上跑一版基线，记时延与显存，下周汇报。

### 1.2 三类改动边界（先钉死，否则后面所有数字都不可比）

| 类别 | 内容 | 谁可以改 |
|---|---|---|
| **固定无损基线** | 模型权重与精度（BF16）、tokenizer/chat template、采样（`temperature=0` 贪心、`max_tokens`、stop）、数据集与到达时间、会话/工具依赖、工具 schema、评测入口、引擎版本 | 谁都不能改，改了就是换题 |
| **中间层白名单** | 块大小与 KV 块池、`max-num-seqs`、`max-num-batched-tokens`、chunked prefill、prefix caching 开关与驱逐策略、CPU/磁盘 offload、LMCache、调度与抢占、同步/异步拷贝与预取、P/D 迁移 | 三类方法可改，但必须过无损门禁（逐 token 一致，口径见 §5-Q2） |
| **有损，单独质检** | FP8/INT4 KV、token 丢弃、近似前缀匹配、相邻帧/缩放图近似复用 | 单独实验，不进无损基线 |

> 计划里的关键提醒沿用：**KV 搬到 CPU 存储 ≠ 计算搬到 CPU 执行**；**相似输入 ≠ 可无损复用**。两者在结果里分开记账（`搬运.下沉_GB` / `搬运.取回_GB` / `扩展.恢复一致率`）。

### 1.3 首周"算够"的验收线

| 项 | 够 | 不够（推到下周） |
|---|---|---|
| 服务 | 54153 上 A/B 两套配置起得来；`/v1/models` 的 model 与 `max_model_len` 与 argv 一致；短请求探针 200 | 多机、TP、LMCache |
| 负载 | short_chat 1000 条按到达时间回放；agent_tool 20 会话 × 3 轮含工具等待 | 全量 ShareGPT/BurstGPT、SWE-bench 评测 |
| 指标 | TTFT/TPOT/ITL/E2E 的 P50/P99、GPU 显存峰值、KV 池 token 数、每轮命中 token | 碎片率、搬运字节、CPU 峰值（二周目） |
| 无损 | 同 prompt 贪心输出与参考 token 全等（或按 §5-Q2 登记偏差）；两配置各 3 次 CV ≤ 3% | 跨模型、跨精度 |
| 复现 | 版本/argv/权重 SHA/数据集版本/seed 全部落盘；冷启动耗时已知 | 测试集、正式评分 |

---

## 2. 资源现状与机器分配

三台可达机都是 Ubuntu 22.04.5、驱动 535.129.03、nvcc 12.9、128 CPU 可见，**根盘都是 20–30G overlay**（不是数据盘）。详细证据见 [server_inventory.md](server_inventory.md)（盘点时点 20:31–20:40，之后 54153 已按 §11 变更）。

| 端口 | 机器 | GPU | 当前状态 | 可用额 | 环境 | 网络 | 定位 |
|---|---|---|---|---|---|---|---|
| **54153** | di-20260615120621-792lc | 2×A100-80G（NV12 有 NVLink） | 原 stage2 流水线已停；卡 0 跑我们的 Qwen3-8B，卡 1 空闲 | **2 张整卡** | vLLM **0.30.0**+cu129（私有 venv，只读复用）；权重已下载到本机 VEPFS | **有外网**（pypi/hf-mirror/ModelScope） | ✅ **首周主用**（基线 + 下载 + 装依赖） |
| 29886 | di-20261010215752-jjnv4 | 1×A100-80G | 全空 | 整卡 | vLLM **0.16.0** + Qwen3-8B 现成；无 lmcache | 无外网 | 🔁 **备份/跨版本对照**（零安装即可跑） |
| 29139 | di-20261102122504-s5txf | 2×A100-80G（NV12） | 各 37G 被他人 vLLM 预占（util 0%，`gpu-mem-util=0.45`） | 43.9G/卡 | vLLM **0.22.0** + LMCache 0.4.5（CUDA 后端回退告警） | 无外网 | ⏸ **第二阶段**：TP=2、LMCache、KV offload |
| 17648 | — | — | publickey 拒绝 | — | — | — | ❌ 无权限，需对方加公钥 |

**三条硬结论**

1. **首选 54153 的理由是"三个能力同时具备"**：2 张 A100（可 A/B 两套配置各占一卡并发跑）、有外网（权重/依赖都能自取）、VEPFS 574T 可写（根盘只剩 5.4G，所有大文件必须放共享盘）。代价是要停掉它原来的 stage2 流水线（已留档，见 §11）。
2. **三机共享盘前缀互不可见、内网 :22 互不通**：权重无法机器间直传。但 54153 能上网，ModelScope 32MB/s，16G 权重约 5 分钟；`hf-mirror` 直连只有 0.4MB/s，**不要走 hf-mirror 下大文件**。
3. **版本必须锁**：54153=0.30.0、29886=0.16.0、29139=0.22.0。首周基线报告写死"引擎版本 0.30.0"；29886 只用于交叉校验，换版本必须整批重跑。

> 内存/CPU 不是瓶颈：54153 有 456 GiB 内存、128 vCPU；瓶颈是**根盘**（5.4G）与**显存**（单卡 80G，KV 池决定并发上限）。卡 1 空着，**A/B 两套配置可各占一卡同时跑**，省一半排队时间。

---

## 3. 启动架构（先看这张图）

```text
┌─ 本地 Mac（开发/数据/报告）────────────────────────────┐
│  repo: bench/ 代码、configs、data 构造脚本、报告生成     │
│  数据：ShareGPT 1000 条 + BurstGPT 到达时间 → JSONL     │
└──────────────┬────────────────────────────────────────┘
               │ rsync/scp -P 54153（代码+原始数据，几百 MB）
               │ ssh -N -L 8000:127.0.0.1:8000（访问服务）
┌──────────────▼────────────────────────────────────────┐
│ 54153  /vepfs-mlp2/xts001/400119/zgca-deploy-bench/    │
│   code/  data/  models/Qwen3-8B-ms/  results/  cache/  │
│   vllm serve @127.0.0.1:8000（卡 0，short_chat）        │
│              @127.0.0.1:8001（卡 1，agent_tool 可并行） │
│   bench 回放器 → HTTP → vLLM；插桩：pynvml 20Hz + RSS   │
└──────────────┬────────────────────────────────────────┘
               │ results/*.jsonl 拉回本地
┌──────────────▼────────────────────────────────────────┐
│ 本地：统一结果 → P50/P99 表 + 显存曲线 → 基线报告       │
└───────────────────────────────────────────────────────┘
```

**为什么这么切**：服务必须待在模型权重所在的机器；代码与原始数据从本地过去（除 54153 外的机器无外网，不能 git clone / pip download）；结果必须回本地，因为服务器根盘只有 5.4G 且实例可能被回收。54153 有外网，所以权重和 pip 依赖可以在服务器侧自取。

**访问端口**：所有服务只监听 `127.0.0.1`，本地通过 SSH 转发访问，不暴露公网：

```bash
ssh -N -L 8000:127.0.0.1:8000 -L 8001:127.0.0.1:8001 \
    -i ~/.ssh/id_rsa -o IdentitiesOnly=yes -p 54153 root@115.190.90.101
```

---

## 4. 分阶段执行方案（D0–D5）

日期按"下周"= 2026-11-09（周一）至 11-13（周五）；D0 是今天/明天（周六日）先把环境钉死，避免周一开工卡在环境上。

### D0（11/7，✅ 已完成）环境钉死 + 冒烟

**结果**：54153 上服务已起、两个端点均返回合理文本，冷启动 186s，KV 池 50.38 GiB / 366,832 token，prefix cache 冷 322ms→热 29ms。证据见 §0.1 与远端 `results/smoke_serve.log`。

**已固化的事实（后续脚本直接引用）**

```bash
# 远端工作根目录（一切大文件都在 VEPFS，根盘只剩 5.4G）
ROOT=/vepfs-mlp2/xts001/400119/zgca-deploy-bench
# 引擎（原 autofigure 项目的 venv，只读复用；不要往里面 pip install）
VBIN=/vepfs-mlp2/xts001/400119/autofigure_repro/.venv-vllm/bin
# 模型（ModelScope 下载；hf-mirror 只有 0.4MB/s，不要用）
M=$ROOT/models/Qwen3-8B-ms
# 自建 venv（有 huggingface_hub 1.33 + hf_transfer + modelscope，用于数据/脚本，不含 vLLM）
OURVENV=$ROOT/venv
# 缓存目录（必须显式指，否则编译缓存写根盘）
export VLLM_CACHE_ROOT=$ROOT/cache/vllm TRITON_CACHE_DIR=$ROOT/cache/triton
export TORCHINDUCTOR_CACHE_DIR=$ROOT/cache/inductor TMPDIR=$ROOT/tmp
export HF_HOME=$ROOT/cache/hf HF_HUB_OFFLINE=1
```

**实际启动命令（已跑通，写进 `scripts/serve_short_chat.sh`）**

```bash
CUDA_VISIBLE_DEVICES=0 nohup setsid $VBIN/vllm serve $M \
  --served-model-name qwen3-8b --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --tensor-parallel-size 1 \
  --max-model-len 8192 --max-num-seqs 64 --max-num-batched-tokens 8192 \
  --block-size 16 --gpu-memory-utilization 0.85 \
  --enable-prefix-caching --enable-chunked-prefill \
  > $ROOT/results/smoke_serve.log 2>&1 &
```

**冒烟判据（每次都跑）**：`/v1/models` 的 `id` 与 `max_model_len` 与 argv 一致；`/v1/completions` 与 `/v1/chat/completions` 各返回一次；`nvidia-smi` 显存与日志 KV 池对得上；根盘剩余空间不变。

**D0 的三个副产物**
1. 54153 上用 ModelScope 下模型（16G / 约 5 分钟）：`MODELSCOPE_CACHE=$ROOT/cache/ms modelscope download --model Qwen/Qwen3-8B --local_dir $M`；`hf-mirror` 慢 80 倍，只作备用。
2. 自建 venv：`$VBIN/python -m venv --system-site-packages $ROOT/venv`（注意 venv 的 system-site 指向 base python，不含 vLLM，所以数据脚本够用、服务仍需 $VBIN）。
3. 原 stage2 流水线停止与可恢复记录：见 §11 与 `docs/evidence/54153_stop_record_20261107/`。

**已知坑（D0 实测）**
- 0.30 的 `vllm serve --help` 改为分组帮助（`--help=all`），旧文档里"把参数贴进 --help 搜"的姿势失效。
- 权重是 Qwen3-8B 标准版（**不是** `-Instruct` 命名，hf-mirror 上 `Qwen3-8B-Instruct` 404），tokenizer **自带 chat_template**；但默认会输出 `<think>`，基线必须钉 `enable_thinking=false`。
- GPFS 上权重加载不走 prefetch（日志提示可用 `--safetensors-load-strategy=prefetch`），冷启动 16.6s 加载 + 约 3 分钟编译，属正常。
- **`VLLM_BATCH_INVARIANT=1` 只能用于生成参考输出**：带进计时服务会把 matmul 换成 persistent kernel，实测单请求 ITL 从 11ms 变成 34ms、吞吐 1,721→1,076 tok/s（11-08 复现时踩过，误以为是机器变慢）。现在 `env_54153.sh` 已移除该 export。
- 服务器上曾同时有 `code/scripts/`（旧副本）与 `code/bench/scripts/`（新）；只同步其一会出现"改了脚本不生效"。已删除旧目录，统一用 `code/bench/scripts/`。
- 同机其他项目的 **keep-alive 占位程序**（如 `llm_benchmark/idle_gpu.py` 的无限 matmul）会占 GPU0 算力：实测 20 请求 C=8 从 1.5 rps 掉到 0.82 rps。测量前先 `nvidia-smi` + `pgrep -af idle_gpu` 检查，并确认没有 `watchdog/driver` 会自动重启它。

### D1（11/7，✅ 已完成）仓库骨架 + 统一数据

**目标**：把"统一数据"这一层做实——首周所有对比的输入从这里出。

1. 建 `bench/` 骨架（目录职责见 §6），先只落地 `records/`、`data/`、`configs/taskspec/llm.yaml`、`scripts/`。
2. **原始数据**：本地下载 ShareGPT V3 cleaned split 与 BurstGPT CSV（88MB 量级），确认 SHA256 后随代码一起 scp 到 54153 的 `data/raw/`；54153 有外网，若本地不便也可直接在服务器侧取，但**来源与哈希必须写进 manifest**。
3. ShareGPT → short_chat：取 1000 条，过滤 input 64–1024 token、output ≥ 64，**输出统一截到 128**（固定输出长度才能跨方法比）；生成 JSONL，含 `来源/输入/到达/输出限制/缓存提示`。
4. **tokenize 与预渲染在服务器上做**（必须与推理同一套词表）：用 54153 的 `$VBIN/python` 渲染成最终 prompt 字节（`enable_thinking=false` 固定），字节哈希写回请求记录；同一输入两次渲染哈希必须一致。
5. BurstGPT 到达时间：取一段窗口算 `Δt`，按目标 QPS 线性缩放（注意原始 `Δt` 单位是秒）；`arrival_seed` 写入配置，test 集将来换种子。
6. agent_tool：20 条 τ-bench 风格会话 × 3 轮，上下文 4K/8K/12K 三档，轮间注入 2/4/8s 工具等待，工具结果固定（不依赖模型自主调工具）——base 权重下这是唯一诚实的做法。
7. 同步到 54153：`rsync -az -e "ssh -p 54153 -i ~/.ssh/id_rsa" ./bench root@115.190.90.101:$ROOT/code/`，再在服务器上跑一次数据构建脚本产出 `data/*.jsonl`。

**验收**（已达成）：1000 条 short_chat + 60 条 agent_tool 全部过 `RequestRecord.validate()`；材料见 [DATA_META](../data/DATA_META.json) 与 `bench/data/README.md`。数据源：ShareGPT V3（hf-mirror，本地下载后 scp）+ 真 BurstGPT 到达时间（`BurstGPT_1.csv`，373s 窗口缩放到 50s，QPS≈19.95）；agent_tool 为固定轨迹合成，逐字节前缀扩展 40/40 通过。

### D2（11/7，✅ 已完成）两套服务配置起稳 + 参数口径核对

**目标**：A（短对话）/ B（工具调用）两套配置按 `--help` 核对后固化，形成 `serve_short_chat.sh` / `serve_agent_tool.sh`。

- **A 短对话**：`max-model-len 8192`、`max-num-seqs 64`（已跑通值）→ 再扫 128/256、`max-num-batched-tokens 8192`、`block-size 16`、0.85 显存比、prefix caching + chunked prefill 显式开。
- **B 工具调用**：`max-model-len 32768`、`max-num-seqs 16`（KV 账：12K 上下文/条 ≈1.73 GiB，50 GiB 池上限约 28 条，取 16 留余量）、`block-size 64`；工具解析 `--enable-auto-tool-choice --tool-call-parser hermes` 在 0.30 已确认存在，但首周走固定轨迹回放，不依赖模型自主调工具。
- **两个必查项**：① 0.30 的 `vllm serve --help` 是分组帮助，用 `--help=all` 核对参数；已确认存在 `--enable-prefix-caching/--no-enable-prefix-caching`、`--prefix-caching-hash-algo`、`--enable-chunked-prefill`、`--block-size`、`--kv-offloading-size`、`--kv-transfer-config`、`--prefix-match-unit`；② prefix caching 在 0.30 默认 `None`（实测开=true）——**做"无 prefix"对照必须显式 `--no-enable-prefix-caching`**。
- **prefix caching 有效性冒烟**：同一 4K 前缀连发两次，第二次 TTFT 应显著下降；日志命中率 > 0。命不中先查 block 对齐（block-size 与请求长度取整）。
- **就绪检查脚本**（每次起服务都跑，写进 `scripts/readycheck.sh`）：`/v1/models` 的 id 与 `max_model_len` 对齐 argv；短生成探针 200；`nvidia-smi` 显存与 KV 池 token 数与日志一致；记录 PID **并核对命令行**（不要只信 PID）。

**验收**（已达成）：A 服务（卡 0，8000，8K）冷启动 186s；B 服务（卡 1，8001，32K）冷启动 196s；两套 argv 落盘、`readycheck.sh` 通过；A 的 KV 池 50.38 GiB/366,832 token（8K 并发 44.8×），B 的 KV 池 50.51 GiB/367,808 token（32K 并发 11.2×）。

### D3（11/7，✅ 已完成）评测入口最小闭环

**目标**：`统一请求 → ReplayScheduler → vllm_async 适配器 → instrument → 统一结果 JSON` 跑通，且接口自测过门禁。

1. 适配器：**主路径 = HTTP 流式适配器**——`vllm serve` 已起，用 `/v1/completions` 的 SSE 流拿逐 token 事件（`AsyncOpenAI`/`httpx`），本机到 `127.0.0.1` 的额外开销在 1ms 内且可测。理由：0.16 的进程内 `AsyncLLMEngine` 接口随版本变动、且会与已验证的 `vllm serve` 路径重复加载权重；进程内引擎作为第二阶段能力（要独占 GPU 与暂停/恢复钩子时再切）。**工具等待用两段式请求 + 前缀缓存命中模拟**（第一段在工具调用边界停，等待后第二段复用前缀），这与"下沉后恢复"的差别在结果里显式标注。
2. 回放器：预构造 + 单调时钟 + sleep/spin 混合 + 200µs 合并窗（细节见 [eval_harness_design.md](eval_harness_design.md) §3.3）；1 万条合成 trace 测 `Handoff` 偏差 **P99 ≤ 1 ms**。
3. 插桩：`pynvml` 20Hz 采显存、`psutil` 采 RSS、ring buffer 聚合；**计时只由 `ResultBuilder` 写**（适配器禁止写时间字段）。
4. 结果 JSON：与计划示例 7 个根键逐字段对齐（中文键 canonical），另加 `失败原因` 与 `扩展`。
5. 接口自测：内容保真 100%、偏差 P99 ≤1ms、依赖违例 0、故障注入 3 项、插桩开销 A/B（+≤2%、≤1GB）。

**验收**（部分达成）：统一结果 JSON 与计划示例 7 个根键逐字段对齐（中文键），`ResultRecord.validate()` 全部通过；三种回放模式（closed/open/session）跑通，200 并发内无失败。**未做**：1 万条 P99≤1ms 的正式时序自测（当前 open 模式 handoff 统计已具备，尚未压 1 万条）与插桩开销 A/B——列入下周。

### D4（11/7，✅ 已完成）两类负载正式回放

- short_chat：1000 请求 × 并发档 64/128/256 × 3 次重复；**每轮重启服务或换 arrival_seed**（否则 prefix 命中虚高）。
- agent_tool：20 会话 × 3 轮，工具等待按 2/4/8s；记录每轮命中 token、恢复一致率。
- **双卡并行**：卡 0 跑 A（short_chat）、卡 1 跑 B（agent_tool），两套配置互不干扰，墙钟时间省一半；一旦要测 TP=2 才需要双卡合跑。
- 采样与统计：P50/P99 的 TTFT/TPOT/ITL/E2E、显存峰值、KV 池占用、失败归因计数。

**验收**（已达成）：short_chat 3 并发档 × 3 次、agent_tool 8 并发 × 3 次，全部 0 失败；结果在服务器 `results/` 与仓库 `results/server_54153/`。说明：agent_tool 实测用的是"8 并发 × 20 会话"而不是"3 种工具等待各一遍"（工具等待已由 trace 决定 2/4/8s，无需分档）。

> **11-08 复测更正**：short_chat 复现误差 <1%；agent_tool 因去掉误带的 `VLLM_BATCH_INVARIANT=1`，真实性能约为 v1 的 2×（1.35 req/s、TTFT 58.5ms、E2E p99 2.11s）。v1 报告已更新为 v1.1，见 [baseline_v1.md](baseline_v1.md) §4.7。

### D5（11/7，✅ 已完成）基线报告 + 冻结

1. 出报告：两张主表（short_chat / agent_tool）+ 显存-并发曲线 + 与"起点代码"的对照口径说明。
2. 冻结：`freeze_manifest.json`（逐文件 sha256）、schema v1、起点 commit、权重哈希、数据集哈希、seed、argv 原文。
3. 汇报物料：一页背景 + 两张表 + 三条结论 + 下周计划（29139 双卡/LMCache）。
4. **明确不做的**：不在本周声称任何"优于 Codex"结论（计划要求正式对比阶段才做统计检验）。

**验收**（已达成）：[baseline_v1.md](baseline_v1.md)（v1.1）含两张主表 + 结论/限制/下一步；`results/server_54153/manifest_20261107.json` 与 `manifest_20261108.json` 记录 vLLM 0.30.0、torch 2.13.0、GPU、16 个模型文件 sha256、5 个数据文件 sha256、代码文件 sha256 与两条服务命令行。

---

## 5. 关键决策记录（首周生效，需组内知会）

| # | 决策 | 结论 | 理由 |
|---|---|---|---|
| **Q1** | 结果 JSON 键名 | **中文键 canonical**（写盘/交换/评分），内部用英文 dataclass 映射；不提供英文报告口径 | 计划示例就是中文键；一旦冻结再改会让 VLM/VLA 转换脚本出现双口径。需 VLM/VLA 负责人确认 |
| **Q2** | "逐 token 一致"怎么判 | **两级**：`strict` = 与"固定批组成参考"（`VLLM_BATCH_INVARIANT=1` 生成）逐 token 全等，用于前 6 类无损任务；`numeric-tolerant`（前 64 token 全等 + 后续编辑距离阈值）只作诊断，不作门禁 | 连续批处理会改浮点累加顺序，贪心输出跨批组成不必然逐位一致；不定义清楚，无损门禁不可复现 |
| **Q3** | ≤1ms 时序阈值的测量边界 | 偏差 = `实际交给 adapter 入口的时刻 − 计划时刻`，**引擎准入排队不计**；另报 wall-clock 端到端 | 把引擎内部调度算进去等于用一个不受控量约束评测入口，不公平也不可修 |
| **Q4** | 接口形态 | 数据层**预渲染 prompt**，走 `/v1/completions`；`enable_thinking=false` 钉死在请求里 | 实测 tokenizer 自带 chat template（可直接用 chat 端点），但预渲染能保证输入字节跨配置一致、且不受引擎模板版本差异影响；该模型默认会吐 ` thinking`，必须关 |
| **Q5** | 权重版本 | 用 **Qwen3-8B 标准版**（ModelScope `Qwen/Qwen3-8B`，16G，非 `-Instruct` 命名）出时延/显存基线；报告显式标注权重来源与哈希；质量门禁待确认是否有对应 Instruct/对齐版 | 54153 有外网可直接取权重；该权重对"只比中间层"的时延/显存结论有效，但工具调用语义质量需单独评估 |
| **Q6** | agent_tool 负载 | 首周**固定轨迹回放**（不依赖模型自主决定是否调工具），合成会话链并标注 | 同上，且工具等待注入本身要可控可复现 |
| **Q7** | 引擎版本 | 首周锁 **vLLM 0.30.0（54153）**；0.16.0（29886）只作交叉校验；换版本必须整批重跑 | 三机版本不一致，跨版本数字不可横比 |
| **Q8** | 适配器主路径 | 首周走 **HTTP 流式**（`vllm serve` + SSE），进程内 `AsyncLLMEngine` 留到第二阶段 | 0.16 的进程内 API 易变；`vllm serve` 已验证；工具等待用"两段式请求 + 前缀命中"就能跑通最小闭环 |

---

## 6. 目录与写入边界

### 6.1 仓库骨架（D1 落地，11-08 增加 engine/ 起点代码）

```text
bench/
  records/    # 统一请求/结果 dataclass + JSON Schema + 中英键名映射（schema 唯一权威）
  data/       # ShareGPT/BurstGPT/τ-bench 转换、预渲染、字节哈希、精确前缀预计算
  entry/      # ReplayScheduler、工具等待注入、依赖 DAG、run_id 与冻结校验
  adapters/   # Adapter ABC + vllm_async + fake（自测）
  engine/     # 起点代码：runtime（只读启动器）+ middleware（唯一可改区）+ configs/engine
  configs/    # taskspec（只读）+ engine（可改参数）+ freeze_manifest.json
  instrument/ # 只读插桩：ring buffer、采样、ResultBuilder（唯一写时序的地方）
  scoring/    # 无损判定、失败归因、分位数（几何平均留 stub）
  guards/     # freeze_manifest、白名单 diff 校验、故障注入
  configs/    # taskspec/llm.yaml、replay.yaml、whitelist.yaml
  scripts/    # convert / replay / baseline / readycheck / selftest / report
  tests/
docs/         # 本方案 + 三份支撑材料
模型部署中间层优化基准_研究实施计划.docx   # 计划原件，只读
```

### 6.2 远端目录（54153）

```text
/vepfs-mlp2/xts001/400119/zgca-deploy-bench/
  code/                  # 从本地 rsync 过去的 bench/
  data/                  # 原始数据、JSONL、预渲染 prompt、参考输出哈希
  models/Qwen3-8B-ms/    # 权重（ModelScope 下载，16G）
  venv/                  # 自建 venv：huggingface_hub/modelscope（不含 vLLM）
  results/               # 服务日志、逐请求结果、汇总
  cache/                 # hf / ms / vllm / triton / inductor（全部编译缓存）
  logs/                  # 下载/启动日志
  tmp/                   # TMPDIR
```

### 6.3 三条硬规则

1. **冻结**：`bench/{entry,instrument,records,data,scoring,guards}`、数据、参考输出、权重、tokenizer、采样配置只读；每次 run 启动先 `verify_freeze()`，不一致则本次结果作废。
2. **白名单**：三类方法只允许改 `engine/middleware/**` 与 `configs/engine/**`；`guards` 对提交做 diff 校验，越界即方案作废。
3. **单源计时**：`ResultRecord` 只能由 `instrument.ResultBuilder` 构造；适配器/引擎自报时间只作交叉校验，不进报告。

---

## 7. 数据与确定性

| 项 | 做法 |
|---|---|
| short_chat 数据 | ShareGPT V3 cleaned split，1000 条，ISL 64–1024，OSL 截 128；本地预渲染成最终 prompt 字节 |
| 到达时间 | BurstGPT `BurstGPT_without_fails_2.csv`，取窗口算 `Δt`（单位秒），按目标 QPS 缩放；`arrival_seed` 固定 |
| agent_tool 数据 | 20 会话 × 3 轮，上下文 4K/8K/12K，工具等待 2/4/8s，工具 schema 固定 5–8 个函数，工具结果固定哈希 |
| 参考输出 | 起点配置 + greedy + `VLLM_BATCH_INVARIANT=1` 跑一次，token ids 哈希落盘，后续所有对比对它 |
| 重复 | 每个分布 3 次取中位数与范围；test 集另换到达种子 |
| 交叉保管 | LLM 测试集由 VLM 负责人保管，本地只存 dev 划分（`test_data.holder` 写进 taskspec） |

---

## 8. 风险与预案

| # | 风险 | 触发信号 | 预案 |
|---|---|---|---|
| R1 | **根盘被写爆**（54153 剩 5.4G，29886 剩 5.7G） | `df /` 快速下降、服务异常退出 | 一切缓存/权重/数据指 VEPFS；pip 一律装进自建 venv（`$ROOT/venv`）不碰系统盘；先在根盘装个 100MB 探针确认变量生效 |
| R2 | 单卡放不下长上下文 | 起服务 OOM / KV 池 < 10 条 32K | 先 `max-model-len 8192` 出短对话；agent_tool 降 16384；长上下文整体推后 |
| R3 | 共享实例被回收/他人扩容 | SSH 掉线、显存被占 | 结果随跑随拉回本地；54153 的 vLLM venv 只读复用不修改；单次不跑 > 2h 的批 |
| R4 | TOS 通道未验证 | `rclone lsd` 超时 | **先用 1MB 小文件验证**，再传 16G 到 29139；同时走平台工单让 VEPFS/FSX 互挂 |
| R5 | 29139 的 LMCache CUDA 后端回退 | 导入即 `non_cuda_equivalents` 警告 | 不在它上面出 LMCache 性能结论；先用 vLLM 原生 offload 建"下沉/取回"基线，LMCache 只做可行性探针 |
| R6 | 引擎参数/依赖漂移（0.16 vs 0.30） | 启动报 unknown argument；`vllm bench` 缺依赖 | 以 `--help=all` 为准，argv 原文入库；缺 bench 依赖就用自建回放器（我们本来就需要它注入工具等待） |
| R7 | 权重版本质量不可评 | 输出与预期不符（本模型默认吐 `<think>`） | 请求里钉 `enable_thinking=false`；报告标注权重来源与哈希；本周只出时延/显存与无损一致性，语义质量单独评估 |
| R8 | 跨配置贪心不逐位一致 | strict 档不过、偏差集中在长输出 | 按 Q2 两级判定，参考用 `VLLM_BATCH_INVARIANT=1`；不许悄悄放宽门禁 |
| R9 | 版本漂移导致数字不可比 | 有人用 0.22/0.30 跑了一组 | 报告首页写死引擎版本；换版本=整批重跑 |
| R10 | 测试集泄漏 | 前缀命中率异常高、dev/test 有重复会话 | 按会话划分；dev 只存本地；test 由保管人注入 |
| R11 | 原 stage2 流水线恢复时与我们抢卡 | 对方 monitor 重启、显存被占 | 基线期（至 11/13）不恢复；恢复前确认端口/显存空闲，按 `docs/evidence/54153_stop_record_20261107/RESTART.md` 操作 |
| R12 | 模型/数据下载源慢或 404 | hf-mirror 0.4MB/s、`Qwen3-8B-Instruct` 404 | 大文件一律 ModelScope（实测 32MB/s）；权重/数据集哈希入 manifest；源不可用时回退 29886 现成权重 |

---

## 9. 下周汇报清单（11/13–11/15）

1. **一页背景**：基准要比较什么、只改中间层、三类方法。
2. **环境事实**：三台机定位、首周锁定 0.30.0（54153）、为什么 54153 是唯一"双卡+有外网+共享盘"都具备的机器。
3. **两张基线表**：short_chat（并发 64/128/256 的 TTFT/TPOT/E2E P50/P99、显存峰值、命中率）；agent_tool（3 轮上下文增长、工具等待 2/4/8s 的暂停/恢复开销、显存峰值）。
4. **三条结论**：① 单卡 80G 下 Qwen3-8B 的并发-显存前沿在哪；② prefix caching 对多轮/工具调用的实际收益；③ 下一阶段最大瓶颈（KV 卸载 vs 调度）。
5. **一条风险**：base 权重与 Instruct 的差距、29139 权重搬运未打通。
6. **下周计划**：权重入 29139 → TP=2 → 原生 offload → LMCache → 接口三适配器可复现。

---

## 10. 需要拍板/协调的事（挡在 D2 之前）

| # | 事项 | 默认建议 | 找谁 |
|---|---|---|---|
| 1 | 54153 原 stage2 流水线何时恢复 | 建议基线跑完（D5，11/13）后再恢复；恢复前先确认端口/显存已释放，按 `docs/evidence/54153_stop_record_20261107/RESTART.md` 操作 | 流水线负责人 |
| 2 | Qwen3-8B **Instruct** 权重要不要在正式对比前拿到 | 要；本周先用 base，正式对比前整批重跑 | 有外网的 54153 / 平台 |
| 3 | 结果 JSON 中文键冻结 | 同意（§5-Q1） | VLM/VLA 负责人 |
| 4 | 无损口径（§5-Q2）| 同意两级判定 | 全组 |
| 5 | LLM 测试集交 VLM 负责人保管 | 同意 | VLM 负责人 |
| 6 | 29139 的 43.9G/卡可用额度与"不 kill 他人进程"约定 | 写进运行守则 | 机器归属人 |

---

## 11. 变更记录：主用机 29886 → 54153（2026-11-07）

### 11.1 为什么换

用户指定 54153 可用并确认其上的 stage2 流水线可停。相比 29886，54153 同时满足三件事：**2 张 A100**（A/B 两套配置可各占一卡并行）、**有外网**（权重与 pip 依赖能自取）、**VEPFS 574T 可写**（根盘只剩 5.4G，大文件必须放共享盘）。代价是必须先停掉它原来的流水线，并承担"对方可能随时要恢复"的协调成本（见 R11）。

### 11.2 停掉了什么（可恢复）

按用户授权，以 **停 monitor → 停蒸馏 → 停 vLLM** 的顺序停止，避免 monitor 把服务自动拉起：

| 顺序 | 对象 | PID | 结果 |
|---|---|---|---|
| 1 | tmux `af-stage2-monitor`（`monitor_stage2.py`，40 分钟周期自愈） | 79975 | 已停 |
| 2 | `two_stage_distill.py collect-critic`（蒸馏数据采集，1.5h） | 82809 | 已停 |
| 3 | `run_stage2_followon.py`（编排器） | 80077 | 已停 |
| 4 | `vllm serve qwen3.8-27b`（TP=2、131K ctx、LoRA） | 80081 | 已停，显存释放 |

- 停止时间：2026-11-07 20:50（CST）；停后两张卡各 4 MiB / 0%。
- **可恢复材料**：`docs/evidence/54153_stop_record_20261107/` 内含停止前完整 `ps`、vLLM 原始命令行、编排器命令行、tmux 画面、`RESTART.md`（含恢复顺序与注意事项）。
- 未触碰：`af-llada-stage3` tmux 会话、mihomo 代理进程（`80004`，仅网络代理）、他人其他目录与容器。

### 11.3 环境搭建（54153）

1. 工作根目录：`/vepfs-mlp2/xts001/400119/zgca-deploy-bench/`（code/data/models/results/cache/logs/tmp）。
2. 权重：ModelScope `Qwen/Qwen3-8B` → `models/Qwen3-8B-ms`（16G，5 分片；hf-mirror 实测 0.4MB/s，ModelScope 32MB/s）。
3. 自建 venv：`$ROOT/venv`（huggingface_hub 1.33 + hf_transfer + modelscope），**不装 vLLM**；服务用原 autofigure 项目的 `.venv-vllm`（0.30.0，只读）。
4. 服务：卡 0、`127.0.0.1:8000`、`max-model-len 8192 / max-num-seqs 64 / block-size 16 / gpu-mem 0.85`，冷启动 186s，见 §0.1。

### 11.4 对既有结论的影响

| 原结论 | 现在 | 处理 |
|---|---|---|
| 首周用 29886（0.16.0，零安装） | 改为 54153（0.30.0，可下载/可装依赖） | 29886 保留为跨版本对照机 |
| base 权重、无 chat template | 标准版权重、**带 chat template**、默认吐 `<think>` | Q4 改为"预渲染 + 钉死 `enable_thinking=false`" |
| hf-mirror 可作为下载源 | 大文件不可用（0.4MB/s） | 一律 ModelScope，hf-mirror 只作备用 |
| 29139 权重需 TOS 搬运 | 仍有解：54153 可下载后经 TOS/平台通道进入 29139 | TOS 通道仍未验证，R4 保留 |

---

## 附录 A：一页命令速查

```bash
# 0. SSH（所有操作都从这里进）
ssh -i ~/.ssh/id_rsa -o IdentitiesOnly=yes -p 54153 root@115.190.90.101

# 1. 环境（每次新 shell 都 source）
source /public_fast_storage/qwen3-8b-baseline/code/scripts/env.sh

# 2. 起短对话服务
bash $ROOT/code/scripts/serve_short_chat.sh

# 3. 起工具调用服务
bash $ROOT/code/scripts/serve_agent_tool.sh

# 4. 就绪检查
bash $ROOT/code/scripts/readycheck.sh 8000

# 5. 回放（本地，经 SSH 转发）
python -m bench.scripts.replay --taskspec configs/taskspec/llm.yaml \
  --trace data/short_chat_1000.jsonl --endpoint http://127.0.0.1:8000 \
  --repeat 3 --out results/short_chat/

# 6. 结果拉回本地
rsync -az -e "ssh -p 54153 -i ~/.ssh/id_rsa" \
  root@115.190.90.101:$ROOT/results/ ./results/server_54153/
```

## 附录 B：证据与支撑材料

- 机器/环境明细与证据命令：[server_inventory.md](server_inventory.md)
- 参数默认值、两套启动命令、LMCache/OpenEvolve、负载构造：[prior_art.md](prior_art.md)
- 评测入口/适配器/插桩接口、结果 JSON 字段表、首周 D1–D5 排期：[eval_harness_design.md](eval_harness_design.md)
- 计划原件：`模型部署中间层优化基准_研究实施计划.docx`