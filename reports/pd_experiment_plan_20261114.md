# 54153 · Qwen3-8B · PD（prefill / decode 分离）可执行实验方案

> 版本：v1 / 2026-11-14（服务器时间 2026-11-14 16:36–16:42 UTC 只读巡检）
> 机器：`ssh -p 54153 root@115.190.90.101`（2×A100-SXM4-80GB **NV12**）
> 引擎：vLLM **0.30.0+cu129**（`/vepfs-mlp2/xts001/400119/autofigure_repro/.venv-vllm`，共享 venv，**禁止 pip install 进去**）
> 模型：`/vepfs-mlp2/xts001/400119/zgca-deploy-bench/models/Qwen3-8B-ms`
> 目标：GPU0 跑 prefill、GPU1 跑 decode，对比"同卡 colocated"，负载 `short_chat` + `agent_tool`，指标 TTFT p99 / TPOT / E2E p99 / goodput / 显存
> 本文只描述方案，**不启动服务、不安装依赖、不改仓库代码**。

---

## 0. 结论速览

### 0.1 三条硬结论（先看这个）

1. **🚫 GPU0 被外部实验（`ai4ai-deployment-bench`，PID 790188，35.8 GB）占用时，本方案任何一条命令都不得执行。** 见 §2-G1。同理，GPU1 若被他人作业占用（巡检时 PID 808187 占用 56.3 GB）也不得执行。
2. **本机 vLLM 0.30.0 的跨实例 KV 传输需要外部传输引擎，而 54153 当前一个都没装**：`nixl` / `mooncake` / `lmcache` / `mori` 在 venv 与整个 VEPFS 可见前缀内均不存在（实测证据见 §1.2）。因此**真实 PD 在"零安装"前提下不可执行**，必须先过一次一次性安装闸门（§2-G2，需书面批准，本方案不执行）。可执行的部分是 §3.1 的 colocated 基线与 §3.2 的双实例"专精"对照。
3. **在 2×A100 同机 NVLink 下，PD 对这两类负载的期望收益偏低、对 `agent_tool` 甚至可能为负**：单卡 colocated 已经饱和在 ~1720 tok/s；`agent_tool` 精确前缀命中 99.3%，而 pull 式 PD **每一轮都要把整条 prompt 的 KV 搬一次**（12K ≈ 1.8 GB/轮），单卡本地前缀复用比"搬一次"更便宜。方案因此把"判定阈值 + 负收益留档"写成一等交付物（§6、§7）。

### 0.2 connector 选择

| 优先级 | connector | 数据面 | 现状 | 结论 |
|---|---|---|---|---|
| **P0（方案默认）** | `NixlConnector`（pull：D 从 P 拉） | NIXL/UCX，GPU 直传（`kv_buffer_device=cuda`），同机走 NVLink/cuda_ipc | 类可加载，运行时 **`NIXL is not available`**（wheel 未装） | 装上 `nixl==1.5.2 + nixl_cu12==1.5.2`（cp312 x86_64 wheel 存在）即可用；**唯一推荐路径** |
| P1（备选/对照） | `NixlPushConnector`（push：P 写 D） | 同上，协议与 pull 不兼容（compat hash 含 `transfer_mode`） | 同上 | 只在 P0 出现"P 侧等待/超时"方向性问题时做一次对照 |
| P2（不推荐） | `MooncakeConnector` | TransferEngine，需自建 C++ 依赖 | 类可加载，运行时提示 `Please install mooncake` | 需源码编译，根盘只剩 3.0 GB，**不建议在本机做** |
| P3（不推荐） | `LMCacheConnectorV1` | LMCache（可用 TCP/CPU 层） | `LMCacheConnectorV1` 可导入、`LMCacheMPConnector` 直接 `ModuleNotFoundError: lmcache` | 语义是"缓存池"而非 PD 传输，且需 pip 安装；**不在本方案路径上** |
| ✗ | `PyNcclConnector` | — | **该版本已不存在**（`grep -r PyNccl` 只剩 weight_transfer 相关） | 不要再照旧文档抄这个 connector 名 |
| ✗ | `MoRIIOConnector` | — | `ModuleNotFoundError: msgpack` | 排除 |
| — | `ExampleConnector` / `DecodeBenchConnector` | 无真实 KV 搬运 | 可加载 | 仅限调度行为测试，**不得用于性能结论** |

**一句话**：主路径 = `NixlConnector` + `kv_role=kv_producer/kv_consumer` + `kv_buffer_device=cuda`；没有 `nixl` 就跑不了真 PD，只能跑 §3.1/§3.2。

---

## 1. 只读调查结论（含可复验证据）

### 1.1 机器现状（2026-11-14 16:36–16:42 UTC 三次采样）

| 项 | 观测 | 含义 |
|---|---|---|
| GPU0 | 37,598 MiB / 0%，compute app PID 790188（35.8 GB）+ 1245557（1.8 GB） | 外部 `ai4ai-deployment-bench`；**仅余 ~42 GB** |
| GPU1 | 16:36 时 16.5 GB/61% → 16:38 回落到 7 MiB → **16:42 又被他作业占 56,639 MiB（PID 808187）** | **"GPU1 通常可用"不能当成条件**，必须每次现场核验 |
| 拓扑 | `nvidia-smi topo -m` → GPU0↔GPU1 = **NV12**；NIC2(mlx5_3) 对两卡 PXB | 同机 GPU 直传有硬件基础（约 2 条 NVLink bond） |
| RDMA | 无 `ibv_devinfo`；`ldconfig` 只有 `libibverbs.so.1`，无 `libucx` | 无 RDMA；NIXL 只能走 UCX/cuda_ipc 或 TCP 回退 |
| CPU / RAM | 128 vCPU / 463 GB（可用 407 GB） | 两实例 + 可选 host buffer 不会撞内存 |
| 根盘 | `/` 30 G，已用 90%，**剩 3.0 GB** | 任何安装/缓存必须落 VEPFS（`TMPDIR` 已指向 VEPFS） |
| 端口 | 8000/8001/5600 等**当前无监听** | 端口可规划（§3.3） |
| 编译缓存 | `cache/vllm 1.4G`、`cache/triton 35M`、`cache/inductor 40M` 均在 VEPFS | 第二次起服务约 60–90 s（冷启 186 s 是首编口径） |

### 1.2 vLLM 0.30.0 的 P/D 能力面（实测）

```
$ vllm --version                     → 0.30.0+cu129
$ vllm serve --help=all | grep -iE 'kv-transfer|kv_connector|kv_role|kv_buffer|disagg|scheduler-cls'
  1991:  --kv-transfer-config KV_TRANSFER_CONFIG      ← 唯一的 P/D 入口（JSON 字符串）
  1662:  --scheduler-cls SCHEDULER_CLS
```

- **没有** `--kv-connector` / `--kv-role` / `--kv-buffer-size` / `--enable-disaggregated-prefill` 这些独立 flag（0.30 已合并进 `--kv-transfer-config` 的 JSON；旧文档/旧脚本里的这几个参数会直接报 unrecognized argument）。
- `KVTransferConfig`（`vllm/config/kv_transfer.py`）字段与取值：
  - `kv_connector: str`、`kv_role: "kv_producer" | "kv_consumer" | "kv_both"`（**没有 `kv_prefill`/`kv_decode` 这种写法**）
  - `engine_id`（默认 UUID；NIXL agent 名，**必须两实例不同**）
  - `kv_buffer_device: "cuda" | "cpu" | "xpu"`（`cpu` = 额外一份**整份 host KV 副本**，见 §3.2 注 3）
  - `kv_buffer_size: float = 1e9`（字节；**仅 TorchDistributed 类 connector 使用**，NIXL 忽略但建议显式写死）
  - `kv_ip` / `kv_port`（14579）：**NIXL 路径不读**（`grep kv_ip|kv_port` 在 `kv_transfer/…/nixl/` 下为空）；两实例同机不会冲突，保留默认即可
  - `kv_connector_extra_config: dict`：NIXL 认 `kv_lease_duration`(默认 30s)、`kv_recompute_threshold`(默认 64 tok)、`enforce_handshake_compat`(默认 true)、`nixl_backends`、`num_threads`、`bidirectional_kv_xfer`
  - `kv_load_failure_policy: "fail" | "recompute"`（默认 `fail`）
- 两实例必须过 **compatibility hash**：`vllm_version`、`model`、`dtype`、`num_kv_heads`、`hidden_layers`、`attn_backend`、`cache_dtype`、`is_hma_enabled`、`speculative_config`、`transfer_mode`（`metadata.py:143-207`）。`block_size`/TP 不在 hash 内，但在 `_validate_remote_agent_handshake` 里运行时校验 → **实用规则：两侧 `block-size` 必须一致**。
- 请求侧协议（**这点决定了 proxy 怎么写**）：
  - `POST /v1/completions` 与 `/v1/chat/completions` 的 body **都接受** `kv_transfer_params`（`completion/protocol.py:214`、`chat_completion/protocol.py:143`），响应体也带 `kv_transfer_params`（`completion/protocol.py:669`、`chat_completion/protocol.py:482）。
  - P 侧收到 `{"do_remote_decode": true}` → 只做 prefill，`request_finished` 返回 `do_remote_prefill/remote_block_ids/remote_engine_id/remote_request_id/remote_host/remote_port/remote_num_tokens/transfer_mode`（`nixl/pull_scheduler.py:268-292`）。
  - D 侧收到 `{"do_remote_prefill": true, ...P 返回的那一坨}` → 从 P pull KV 后 decode（`nixl/pull_scheduler.py:60-95`）。
  - D 连 P 的地址来自 P 返回的 `remote_host/remote_port`，即 **P 的 `VLLM_NIXL_SIDE_CHANNEL_HOST/PORT`**（默认 `localhost:5600`）→ 两实例同机**必须改用两个不同端口**。
- 传输侧指标（Prometheus）：`vllm:nixl_xfer_time_seconds`、`vllm:nixl_post_time_seconds`、`vllm:nixl_bytes_transferred`、`vllm:nixl_num_failed_transfers`、`vllm:nixl_num_kv_expired_reqs`（`nixl/stats.py:158-231`）。

**connector 可用性实测**（只 import，不起服务）：

```
用 KVConnectorFactory.get_connector_class_by_name(name) 逐个探测：
  OK   NixlConnector / NixlPullConnector / NixlPushConnector   ← 但运行期 NIXL is not available
  OK   MooncakeConnector / MooncakeStoreConnector              ← 运行期 "Please install mooncake"
  OK   LMCacheConnectorV1                                      ← 运行期需要 lmcache（另一个 connector 已证实缺失）
  OK   FlexKVConnectorV1 / HF3FSKVConnector / OffloadingConnector / SimpleCPUOffloadConnector
  OK   MultiConnector / ExampleConnector / DecodeBenchConnector / HiSparseConnector
  FAIL LMCacheMPConnector  → ModuleNotFoundError: lmcache
  FAIL MoRIIOConnector     → ModuleNotFoundError: msgpack
环境：pip list 中 nixl/mooncake/lmcache/mori 全部不存在；全 VEPFS 可见的 8 个 venv 里也没有。
```

### 1.3 成本模型（决定"值不值得做"）

Qwen3-8B：36 层、8 KV heads（GQA）、head_dim 128、BF16 → **KV = 144 KiB/token**（已有基线同口径：`docs/server_inventory.md:94`）。

| prompt 长度 | 单请求 KV 体积 | NVLink 40 GB/s 有效带宽 | host-staged TCP 10 GB/s |
|---|---|---|---|
| 739 tok（short_chat p50） | 109 MB | ~3 ms | ~11 ms |
| 4 096 tok | 604 MB | ~15 ms | ~60 ms |
| 8 192 tok | 1.21 GB | ~30 ms | ~120 ms |
| 12 288 tok（agent_tool 最大轮） | 1.81 GB | ~45 ms | ~180 ms |
| 32 768 tok | 4.83 GB | ~121 ms | ~483 ms |

结论：**short_chat 的迁移量可以忽略（~3 ms），瓶颈在"多一跳 + P 侧排队"；agent_tool 的迁移量不可忽略（~45 ms/轮，且每轮重搬全量 prompt）**。这直接决定了 §6 的预期与阈值方向。

---

## 2. 前置条件（Gate 0–G6，逐条必须绿）

> 任一 Gate 红 → **停**，不许"先跑起来再说"。所有 Gate 都是只读命令，可在 60 s 内跑完。

### G1（硬门禁）GPU 独占确认

```bash
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader
```

判定（**两条同时成立才可继续**）：

| 卡 | 条件 |
|---|---|
| GPU0（P） | `memory.used < 2000 MiB` 且 **无任何 compute app**（PID 790188/1245557 必须消失） |
| GPU1（D） | 同上（巡检时刻 PID 808187 占用 56.3 GB，等价于"不可执行"） |

- **只要 GPU0 还有外部实验进程，本方案第 3 节之后的所有命令一律不得执行**（不是"降参数凑合"）。
- 若用户书面批准"与外部作业共存"：仅允许 `--gpu-memory-utilization ≤ 0.40`（GPU0 剩 ~42 GB，权重 16.4 GB → KV 池 ~15 GB ≈ 109 K token），且**必须在 §8 风险登记里记录、结论加脚注**。默认视为违规操作。
- 每次起服务前重新执行本 Gate（不看历史结论）。
- 另查"静默占卡"：历史事故里同机他人的 keep-alive 占位程序（`llm_benchmark/idle_gpu.py`，无限 matmul）会让吞吐掉 45%（`docs/baseline_v1.md:4.7`）。判定口径：**连续 30 s 采样 `utilization.gpu`，空闲卡应持续为 0%**；有抖动就等 5 分钟再测。

### G2（依赖闸门）KV 传输引擎是否就位

```bash
$ZGCA_VLLM_PY -c 'from vllm.distributed.nixl_utils import is_nixl_available; print("nixl:", is_nixl_available())'
```

- `False`（当前就是 False）→ **真实 PD 不可执行**，走 §3.1 + §3.2，并在报告里明写"PD 因缺传输引擎未执行"。
- `True` → 继续。

一次性安装（**需批准后才可执行；本次方案不执行**）：

```bash
source bench/scripts/env_54153.sh
NIXL_DIR=$ZGCA_ROOT/python_deps/nixl-1.5.2          # 落在 VEPFS，不碰根盘、不碰共享 venv
mkdir -p "$NIXL_DIR"
$ZGCA_VLLM_PY -m pip install --no-deps --target "$NIXL_DIR" nixl==1.5.2 nixl_cu12==1.5.2
PYTHONPATH="$NIXL_DIR" $ZGCA_VLLM_PY -c 'import nixl, nixl._api; print("nixl ok")'
```

- 版本风险：vLLM 0.30.0 的 `NIXL_CONNECTOR_VERSION=11`，按上游惯例兼容 nixl 1.x 的 `nixl_agent` / `nixl_agent_config` 接口；若 `import nixl._api` 或首次握手报 `compat` / `AttributeError`，改试 `nixl==1.0.1` 或 `0.6.0`（同样的 `--target` 目录，删目录即回滚）。
- **绝不** `pip install` 到 `.venv-vllm`（别人在用它跑作业）；**绝不**全局装。

### G3 端口

| 用途 | 端口 | 说明 |
|---|---|---|
| P API（OpenAI） | **8100** | 草案占用；避开历史 8000/8001 |
| D API（OpenAI） | **8200** | |
| P/D 代理（客户端唯一入口） | **8500** | `run_baseline --url http://127.0.0.1:8500` |
| P NIXL side channel | **5601** | `VLLM_NIXL_SIDE_CHANNEL_PORT` |
| D NIXL side channel | **5602** | 同机两实例**端口必须不同** |
| colocated 基线（GPU1） | 8300 | 与 8000/8001 历史结果区分 |

```bash
ss -ltn | grep -E ':(8100|8200|8500|8300|5601|5602)\b'   # 期望：空
```

### G4 环境变量与缓存（每次新 shell 一次）

> 除特别说明外，本方案所有 `bench/...` 相对路径命令都在服务器仓库根 `cd $ZGCA_ROOT/repo` 下执行。

```bash
source bench/scripts/env_54153.sh      # ZGCA_ROOT / VLLM_BIN / MODEL / 各类 cache → 全在 VEPFS
export PYTHONPATH="$ZGCA_ROOT/python_deps/nixl-1.5.2${PYTHONPATH:+:$PYTHONPATH}"   # 仅 G2 通过后
export VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1
RUN=$ZGCA_ROOT/results/pd_20261114
mkdir -p "$RUN"/{short_chat,agent_tool,logs}
```

注意：**不要**带 `VLLM_BATCH_INVARIANT=1`（会让解码慢 2–3×，历史事故见 `docs/baseline_v1.md:4.7`）。只有当次要跑一次"参考输出"做逐 token 对比时才显式加，且不计量。

### G5 编译缓存与冷启预算

- `VLLM_CACHE_ROOT / TRITON_CACHE_DIR / TORCHINDUCTOR_CACHE_DIR / TMPDIR` 全部指向 VEPFS（`env_54153.sh` 已做）。根盘只剩 3.0 GB，**起服务前再确认一次** `df -h /`。
- 冷启 186 s（含首编）；缓存热后 60–90 s。两实例同时起，**给 8 分钟超时**，不要 3 分钟就判失败。

### G6 代码副本与冻结清单

服务器上有两份同步副本 `$ZGCA_ROOT/code` 与 `$ZGCA_ROOT/repo`（方案编写时 `bench/scripts/run_baseline.py` 的 md5 一致：`491bb5ba…`；两者都不是 git 仓库，别指望 `git status`）。

```bash
R=$ZGCA_ROOT/repo
md5sum "$R/bench/scripts/run_baseline.py" "$ZGCA_ROOT/code/bench/scripts/run_baseline.py"   # 必须相同
cd "$R" && python3 bench/scripts/guard_check.py verify --manifest configs/freeze_manifest.json
```

只读区被改过 → 本次结果作废（沿用既有门禁口径）。代码不新增文件也能跑；§4.4 的 proxy 是 D2 阶段唯一需要新增的脚本（放 `$R/bench/scripts/pd_proxy.py`）。

---

## 3. 拓扑定义

### 3.1 T0：colocated 基线（单卡混跑，**今天就能跑**）

| 臂 | 卡 | 端口 | 参数 | 用途 |
|---|---|---|---|---|
| T0-a `short_chat` | GPU1 | 8300 | `max-model-len 8192, max-num-seqs 64, max-num-batched-tokens 8192, block-size 16, gpu-util 0.85, prefix-cache+chunked on` | 与 PD 臂逐字对齐的对照 |
| T0-b `agent_tool` | GPU1 | 8300（重起） | `max-model-len 32768, max-num-seqs 16, max-num-batched-tokens 8192, block-size 64, gpu-util 0.85` | 同上 |

要点：**colocated 臂与 PD 臂必须同 `block-size`、同 `max-model-len`、同 KV 口径**，否则不可横比（历史上 8000 用 16、8001 用 64，不能直接拿来做 PD 对照）。

### 3.2 T1：prefill / decode 两进程（真 PD）

| 维度 | P（prefill） | D（decode） |
|---|---|---|
| 卡 | GPU0（`CUDA_VISIBLE_DEVICES=0`） | GPU1（`CUDA_VISIBLE_DEVICES=1`） |
| API 端口 | 8100 | 8200 |
| `kv_connector` | `NixlConnector` | `NixlConnector` |
| `kv_role` | `kv_producer` | `kv_consumer` |
| `engine_id` | `prefill-0` | `decode-0` |
| `kv_buffer_device` | `cuda` | `cuda` |
| `kv_buffer_size` | `1000000000`（NIXL 不读，显式固定口径） | 同左 |
| `kv_connector_extra_config` | `{"kv_lease_duration":15,"kv_recompute_threshold":64,"num_threads":4}` | 同左 |
| `VLLM_NIXL_SIDE_CHANNEL_PORT` | **5601** | **5602** |
| `VLLM_NIXL_SIDE_CHANNEL_HOST` | `127.0.0.1` | `127.0.0.1` |
| 模型/精度 | `$ZGCA_MODEL` / `bfloat16` | **必须完全一致**（否则 compat hash 不过） |
| `max-num-seqs`（short_chat） | 32 | 64 |
| `max-num-seqs`（agent_tool） | 8 | 16 |
| `max-num-batched-tokens` | 8192（agent_tool：16384） | 8192 |
| `block-size` | 16（agent_tool：64） | **与 P 相同** |
| 显存 | `0.85` | `0.85` |
| 其余 | `--enable-prefix-caching --enable-chunked-prefill` | `--enable-prefix-caching` |

> 注 1：`kv_buffer_size` 在 0.30 只对 `TorchDistributed` 类 connector 生效，写 `1e9` 是为了口径固定与向前兼容，**不要**指望它控制 NIXL 的缓冲。
> 注 2：`kv_ip/kv_port`（默认 `127.0.0.1:14579`）NIXL 不读，两实例可共用默认值；真正要分开的是 `VLLM_NIXL_SIDE_CHANNEL_PORT`。
> 注 3：`kv_buffer_device=cpu` 会给**每一层**分配一份与 GPU KV cache 同形状的 host 张量（`base_worker.py:1050-1052`）= 额外几十 GB host 内存 + 每块 D2H/H2D 拷贝。只在 GPU 直传失败时作为诊断回退，**不用于性能结论**。
> 注 4：`kv_lease_duration` 默认 30 s = P 完成 prefill 后**把 KV 块钉住 30 s** 等 D 来拉。高并发短对话下这会吃掉 P 的 KV 池，压到 15 s（过小会触发 `vllm:nixl_num_kv_expired_reqs`，该指标必须为 0）。

### 3.3 T1'：`agent_tool` 的 P/D 参数变体

`agent_tool` 单轮 prompt 最大 12 K，P 侧一次 prefill 需 `max-num-batched-tokens ≥ 12 K` 才不分块（分块也能工作，只是多一步）；`block-size=64` 与 T0-b 对齐。D 侧 KV 池按 8 并发 × 12 K × 144 KiB ≈ 14 GB 规划，`0.85 × 80 GB − 16.4 GB 权重 ≈ 51 GB`，余量充足。

---

## 4. 命令模板

> 统一约定：`source bench/scripts/env_54153.sh` 已执行；`$RUN` 见 G4；启动前先过 §2 全部 Gate。

### 4.1 colocated 基线（T0）

```bash
# short_chat 臂（GPU1）
CUDA_VISIBLE_DEVICES=1 nohup setsid "$ZGCA_VLLM_BIN/vllm" serve "$ZGCA_MODEL" \
  --served-model-name qwen3-8b --host 127.0.0.1 --port 8300 \
  --dtype bfloat16 --tensor-parallel-size 1 \
  --max-model-len 8192 --max-num-seqs 64 --max-num-batched-tokens 8192 \
  --block-size 16 --gpu-memory-utilization 0.85 \
  --enable-prefix-caching --enable-chunked-prefill \
  > "$RUN/logs/coloc_short_8300.log" 2>&1 &
echo $! > "$RUN/logs/coloc_short.pid"
```

`agent_tool` 臂：把 `--max-model-len 8192 → 32768`、`--max-num-seqs 64 → 16`、`--block-size 16 → 64`、端口/日志名换成 `8300/coloc_agent`，其余不变。

### 4.2 P 进程（prefill，GPU0）

```bash
CUDA_VISIBLE_DEVICES=0 \
VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1 \
VLLM_NIXL_SIDE_CHANNEL_PORT=5601 \
nohup setsid "$ZGCA_VLLM_BIN/vllm" serve "$ZGCA_MODEL" \
  --served-model-name qwen3-8b --host 127.0.0.1 --port 8100 \
  --dtype bfloat16 --tensor-parallel-size 1 \
  --max-model-len 8192 --max-num-seqs 32 --max-num-batched-tokens 8192 \
  --block-size 16 --gpu-memory-utilization 0.85 \
  --enable-prefix-caching --enable-chunked-prefill \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer","engine_id":"prefill-0","kv_buffer_device":"cuda","kv_buffer_size":1000000000,"kv_connector_extra_config":{"kv_lease_duration":15,"kv_recompute_threshold":64,"num_threads":4}}' \
  > "$RUN/logs/prefill_8100.log" 2>&1 &
echo $! > "$RUN/logs/prefill.pid"
```

### 4.3 D 进程（decode，GPU1）

```bash
CUDA_VISIBLE_DEVICES=1 \
VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1 \
VLLM_NIXL_SIDE_CHANNEL_PORT=5602 \
nohup setsid "$ZGCA_VLLM_BIN/vllm" serve "$ZGCA_MODEL" \
  --served-model-name qwen3-8b --host 127.0.0.1 --port 8200 \
  --dtype bfloat16 --tensor-parallel-size 1 \
  --max-model-len 8192 --max-num-seqs 64 --max-num-batched-tokens 8192 \
  --block-size 16 --gpu-memory-utilization 0.85 \
  --enable-prefix-caching \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","engine_id":"decode-0","kv_buffer_device":"cuda","kv_buffer_size":1000000000,"kv_connector_extra_config":{"kv_lease_duration":15,"kv_recompute_threshold":64,"num_threads":4}}' \
  > "$RUN/logs/decode_8200.log" 2>&1 &
echo $! > "$RUN/logs/decode.pid"
```

`agent_tool` 变体：`--max-model-len 32768`、P `--max-num-seqs 8 --max-num-batched-tokens 16384`、D `--max-num-seqs 16`、两侧 `--block-size 64`。

### 4.4 客户端代理（P/D 唯一入口，端口 8500）

`bench/scripts/pd_proxy.py`（**新增文件，D2 阶段实现；本次任务不写代码**）。契约：

| 方法/路径 | 行为 |
|---|---|
| `GET /health` | 两侧都 200 才 200 |
| `GET /v1/models` | 透传 D |
| `POST /v1/completions` | 见下；`stream:true` 时逐块透传 D 的 SSE |
| `GET /__pd/stats` | 返回 `{p_calls, d_calls, p_ms_ewma, d_ms_ewma, errors}`，用于排查 |

请求处理（严格两步）：

1. 向 P（`http://127.0.0.1:8100`）发**非流式**请求：body = 原 body + `{"max_tokens":1,"stream":false,"kv_transfer_params":{"do_remote_decode":true}}`；
2. 从 P 响应取 `kv_transfer_params`（含 `remote_block_ids/remote_engine_id/remote_request_id/remote_host/remote_port/remote_num_tokens/transfer_mode`），向 D（`http://127.0.0.1:8200`）发**原始 body**（`stream` 保持客户端要求）+ `{"kv_transfer_params":{"do_remote_prefill":true, **P 返回的那一坨}}`，把 D 的 SSE 原样回吐。

环境变量：`PD_PREFILL_URL`、`PD_DECODE_URL`、`PD_MODE=pd|d_only`（**`d_only` = 控制臂：跳过 P 直接打 D，用于量化"多一跳"本身的开销**）。
硬性要求：P 与 D 必须收到**逐字节一致**的 prompt / stop / ignore_eos / temperature，否则 token 化不同、KV 不可复用（表现为 D 侧 `num_external_tokens=0`，日志里能看到）。

### 4.5 客户端回放

```bash
cd "$ZGCA_ROOT/repo"

# short_chat（C=64，3 次取中位数）
"$ZGCA_VLLM_PY" -m bench.scripts.run_baseline \
  --trace data/short_chat_1000.jsonl --mode closed --concurrency 64 \
  --url http://127.0.0.1:8500 --model qwen3-8b \
  --repeat 3 --label pd_short_c64 --device -1 \
  --out-dir "$RUN/short_chat"

# agent_tool（C=8，3 次）
"$ZGCA_VLLM_PY" -m bench.scripts.run_baseline \
  --trace data/agent_tool_20x3.jsonl --mode session --concurrency 8 \
  --url http://127.0.0.1:8500 --model qwen3-8b \
  --repeat 3 --label pd_agent_c8 --device -1 \
  --out-dir "$RUN/agent_tool"
```

- `--device -1` 才会同时采样两张卡（`bench/instrument/collector.py:GpuSampler`）。
- `--mode session` 保留多轮依赖；`agent_tool` 三轮回放必须用 session 语义，否则前缀命中口径与基线不一致。
- 同一条命令把 `--url` 换成 `http://127.0.0.1:8300` 就是 T0 对照；换成 `PD_MODE=d_only` 的 8500 就是"多一跳"控制臂。

### 4.6 停止与清理（顺序不能反）

```bash
# 1) 先停代理（不再产生新请求）
[ -f "$RUN/logs/proxy.pid" ] && kill -TERM "$(cat "$RUN/logs/proxy.pid")"
# 2) 停 D，再停 P（让 in-flight 迁移自然结束）
kill -TERM -"$(cat "$RUN/logs/decode.pid")"    ; sleep 20
kill -TERM -"$(cat "$RUN/logs/prefill.pid")"   ; sleep 20
# 3) 兜底（仍按 pid 精确杀，禁止 pkill -f vllm —— 会连 GPU0 的外部作业一起杀）
kill -0 "$(cat "$RUN/logs/decode.pid")" 2>/dev/null && kill -KILL -"$(cat "$RUN/logs/decode.pid")"
kill -0 "$(cat "$RUN/logs/prefill.pid")" 2>/dev/null && kill -KILL -"$(cat "$RUN/logs/prefill.pid")"
# 4) 验收
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
ss -ltn | grep -E ':(8100|8200|8500|5601|5602)\b' || echo "[ok] 端口已释放"
```

- `setsid` 起的是独立进程组，`kill -TERM -<pid>` 才会带走 EngineCore 子进程；只杀父进程会留孤儿占卡。
- NIXL 卸载（回滚 G2）：`rm -rf "$ZGCA_ROOT/python_deps/nixl-1.5.2"` 并从 shell 去掉 `PYTHONPATH`；共享 venv 不受影响。
- 现场不留任何东西：日志/结果都在 `$RUN`（VEPFS），根盘不动。

---

## 5. 健康检查与失败回退

### 5.1 起服务后的三段检查

```bash
# (1) 就绪（两实例分别做，超时 8 分钟）
timeout 480 bash -c 'until curl -sf -m 2 http://127.0.0.1:8100/health >/dev/null; do sleep 3; done'
timeout 480 bash -c 'until curl -sf -m 2 http://127.0.0.1:8200/health >/dev/null; do sleep 3; done'

# (2) 模型与 KV 池
curl -sS http://127.0.0.1:8100/v1/models | head -c 400; echo
curl -sS http://127.0.0.1:8200/v1/models | head -c 400; echo
grep -hE "GPU KV cache size|Maximum concurrency|Model loading took" "$RUN"/logs/{prefill,decode}_*.log

# (3) 连接器
grep -hE "NIXL is available|Initializing NIXL Scheduler|Creating v1 connector" "$RUN"/logs/{prefill,decode}_*.log
```

期望日志（**首次请求之后**才出现最后一条）：

```
INFO ... Initializing NIXL Scheduler prefill-0 / decode-0
INFO ... Creating v1 connector with name: NixlPullConnector and engine_id: ...
INFO ... NIXL compatibility check passed (hash: ...)
```

### 5.2 单请求连通性冒烟（必经）

```bash
curl -sS -m 120 http://127.0.0.1:8500/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-8b","prompt":"The capital of France is","max_tokens":8,"temperature":0,"ignore_eos":true}' | head -c 400; echo
```

判定：返回 200 且文本非空；D 日志出现一次 `pull`/`xfer` 记录；`curl -s http://127.0.0.1:8200/metrics | grep -E 'nixl_num_failed_transfers|nixl_bytes_transferred'` 显示失败数为 0。

### 5.3 失败模式 → 处置

| 现象（定位串） | 根因 | 处置 |
|---|---|---|
| `NIXL is not available` / `NIXL agent config is not available` | nixl wheel 没装 | **停**。真实 PD 不可执行 → 走 §3.1+§3.2，报告写"未执行，缺传输引擎" |
| `Unsupported connector type: xxx` | connector 名拼错或该版本没有（如 `PyNcclConnector`） | 改 `NixlConnector`；不确定时用 §附录 A 的探测脚本 |
| `does not support HMA but HMA is enabled` | 用了不支持 HMA 的 connector | 换 NIXL，或加 `--disable-hybrid-kv-cache-manager` |
| `NIXL compatibility hash mismatch` | 两侧 model/dtype/attn backend/cache dtype/transfer_mode 不一致 | 逐项对齐启动参数；**不要**先关 `enforce_handshake_compat`，只在定位时临时关（关掉后结果不可用于结论） |
| 首请求后 D 侧 `num_external_tokens=0`，P/D 各跑各的 | prompt 或采样参数被代理改写（token 化不同）/ 未带 `do_remote_prefill` | 代理透传原 body；检查 `kv_transfer_params` 是否合并成功 |
| 握手超时 `zmq ... timeout` / 连接被拒 | 两实例 side-channel 端口相同或 host 写错 | P=5601 / D=5602，两侧 host 都是 `127.0.0.1` |
| `nixl_num_kv_expired_reqs > 0` | P 侧块在 D 来拉之前过期（`kv_lease_duration` 太小 / D 排队太久） | 先把 `kv_lease_duration` 抬到 30，再降 concurrency；该指标必须为 0 才出结论 |
| `nixl_num_failed_transfers > 0` | 传输失败（多半是 cuda_ipc/UCX 环境） | 先试 `UCX_TLS=cuda_ipc`；仍失败 → `kv_buffer_device=cpu`（慢，仅诊断）；再失败 → 停 |
| P 侧 CUDA OOM / `Free memory ... less than desired` | GPU0 被外部作业挤占（违反 G1）或 util 太高 | **停并按 G1 处理**；严禁偷偷降 util 继续（会污染"独占"前提） |
| D 侧 OOM | `max-num-seqs` 太大 / KV 池不足 | 降 `max-num-seqs`，或降 `max-model-len`（与 P 同步改） |
| 请求 5xx 且 D 日志有 `KV load failure` | 传输失败策略为 `fail` | 定位传输后重跑；`kv_load_failure_policy="recompute"` 只用于鲁棒性冒烟，不用于计时 |

**回退层级**：真 PD →（失败）→ `NixlPushConnector` 对照 →（失败）→ `kv_buffer_device=cpu` 诊断 →（失败）→ **停做 PD，交付 colocated + 缺依赖说明**。

---

## 6. 指标、SLO 与判定阈值

### 6.1 指标定义（全部可由既有产物算出）

| 指标 | 定义 | 来源 |
|---|---|---|
| TTFT p50/p95/p99 | `时间_毫秒.首token` 分位 | `results/**/<label>_r*_summary.json` |
| TPOT | `(完成_ms − 首token_ms) / max(1, 输出token−1)`，逐请求算再取 p50/p99 | 逐请求 `_r{i}.jsonl`（`*_summary.json` 只给 ITL） |
| E2E p99 | `时间_毫秒.完成` 分位 | summary |
| **goodput** | 满足 SLO 的**完成**请求数 ÷ 墙钟秒数 | 由逐请求 jsonl 现算（现有 `summarize_run` 不含，`analyze-results` 阶段补脚本） |
| 显存峰值 | 两卡 `GpuSampler` 峰值（`--device -1`）；**注意 summary 里的 `显存峰值_GB` 是"被采样卡中的最大值"**（`collector.py:118-121`），要分 P/D 两卡需再用 `--device 0` / `--device 1` 各跑一次或直接读 raw samples | summary `显存峰值_GB` |
| 迁移量/耗时 | `vllm:nixl_bytes_transferred` / `vllm:nixl_xfer_time_seconds` 增量 | 两实例 `/metrics` |
| transfer_share | Σ `nixl_xfer_time` ÷ Σ 请求 E2E | 派生（**判定 PD 是否有意义的核心量**） |
| 前缀命中 | `vllm:prefix_cache_hits_total / queries_total`（P 与 D 分开记） | `/metrics` |
| 正确性 | 与 colocated 贪心输出**逐 token 一致率** | 单请求串行 20 条对比 |

### 6.2 SLO（用于 goodput，锚定实测基线）

| 负载 | TTFT | TPOT | E2E | 依据（colocated 基线） |
|---|---|---|---|---|
| short_chat | ≤ 1500 ms | ≤ 40 ms | ≤ 6000 ms | TTFT p50 940 ms / p95 1980 ms；ITL 均值 29.6 ms；E2E p99 5480 ms（`docs/baseline_v1.md` §1） |
| agent_tool | ≤ 150 ms | ≤ 20 ms | ≤ 2500 ms | TTFT p50 58.5 ms / p99 97.2 ms；ITL 均值 13.3 ms；E2E p99 2110 ms（同上 §2） |

SLO 取基线 p50 的 ~1.2–1.6×：基线 goodput 应**严格介于 0 与峰值吞吐之间**（可判别），而不是 0% 或 100%。

### 6.3 判定阈值（先写死，避免事后解释）

| 判定 | 条件（三项同时） | 动作 |
|---|---|---|
| **P/D 有效** | Δgoodput ≥ **+10%** ∧ ΔTTFT p99 ≤ **−20%** ∧ transfer_share ≤ **15%** | 保留为正向结论，进 Pareto 表 |
| **P/D 中性** | 所有指标 Δ 在 **±10%** 内 | 记"同机 2 卡 NVLink PD 对短请求无可测收益"，作为平台事实留档 |
| **P/D 负收益** | Δgoodput ≤ **−5%** ∨ ΔTTFT p99 ≥ **+20%** ∨ transfer_share > **30%** | 明确写负收益 + 归因（多一跳 / P 排队 / 迁移量） |

### 6.4 预期（写在这里，结果出来对账）

| 负载 | 预期方向 | 理由（量化） |
|---|---|---|
| short_chat C=64 | **吞吐 −10% ~ +10%，TTFT p99 变差 50–200 ms** | 迁移只 109 MB（~3 ms），但多一跳 + P 侧串行排队；两实例各占半张卡的 KV 池，总容量并无增加 |
| short_chat C=128 | goodput 可能**改善** | 单卡在 C≥128 时 TTFT p50 已经 5.59 s（纯排队），P 侧可把 prefill 从 decode 流里摘出来，尾延迟结构可能变好 |
| agent_tool C=8 | **大概率负收益**（TTFT +30~80 ms，goodput −5~−20%） | 99.3% 前缀命中在**单卡本地**几乎零成本；PD 下每轮仍要搬 1.2–1.8 GB（~30–45 ms）+ 握手，纯增量开销 |
| agent_tool「冷前缀首轮」 | 可能 **+10~25% TTFT** | prefill 不再阻塞其他会话的 decode；这是 PD 在这台机器上最可能的正向点，值得单独切一档 |

> 如果实测与上表方向相反，**优先怀疑配置不一致/代理改写 prompt**（§5.3），再怀疑结论。

---

## 7. 试验顺序（每步都有"停"条件）

| 步 | 内容 | 命令要点 | 通过标准 | 不通过则 |
|---|---|---|---|---|
| **D0** | 只读/静态校验（**不启动服务**） | `vllm serve --help=all \| grep`；`is_nixl_available()`；`KVTransferConfig(**json)` 构造两侧配置；`ss -ltn`；G1/G4/G5 | JSON 能被 `KVTransferConfig` 正确解析（`is_kv_producer/is_kv_consumer` 打印 True）；G1 全绿 | 停在 D0，写"环境不具备" |
| **D1** | T0 colocated 基线（GPU1，8300） | §4.1 + §4.5（`--url 8300`） | 两负载各 3 次成功，显存峰值 ≈69 GB，TTFT p50 与历史基线差 <10% | 参数对齐出错 → 修参数重跑 |
| **D2** | 双实例**无传输**专精对照（§3.2 拓扑但两侧都不带 `--kv-transfer-config`） | P 打 P-only 小 trace；D 打 D-only 小 trace | 两实例共存不 OOM；各自 `/health` 200 | 内存/端口冲突 → 降 util 或换端口 |
| **D3** | 单请求 PD 连通性 | §4.2+§4.3+§4.4+§5.2 | 200 + 日志有 `compatibility check passed` + `failed_transfers=0` | 见 §5.3 表 |
| **D4** | `short_chat` 小流量（C=8，前 100 条；3 次） | `--trace data/short_chat_1000.jsonl --concurrency 8`（临时 trace 切片） | 成功率 100%，逐 token 一致率 100% | 不一致 → 停（正确性门禁） |
| **D5** | `short_chat` 正式（C=64、C=128，各 3 次） | §4.5 | 产出 TTFT/TPOT/E2E/goodput/显存/transfer_share | — |
| **D6** | `agent_tool`（C=8 session，3 次）+ 冷前缀档 | §4.5 + 清 P/D 前缀缓存后重跑一轮 | 同上 | — |
| **D7（可选）** | 交叉点探针：`data/swe_issue_50.jsonl`（长 prompt/短输出） | 同 D5 参数 | 若能翻正，给出"需要多长 prompt 才回本"的曲线 | 无收益就如实写 |

- D1 与 D5/D6 必须**同一天、同一批参数、同一台机器**完成，否则跨时段 GPU 干扰不可控。
- D4 之前**不允许**跑全量 trace（1000 条 × 3 次容易把问题放大成 30 分钟白跑）。
- 每步结束把 `$RUN/logs` 与 summary 落盘，标签里带 `coloc|pd|d_only`。

---

## 8. 风险登记与回滚

| # | 风险 | 概率/影响 | 缓解 | 回滚 |
|---|---|---|---|---|
| R1 | **GPU0 外部作业 OOM 或被我们挤崩** | 中 / **高**（他人实验） | G1 硬门禁；默认禁止共存；只在独占时执行；`gpu-memory-utilization ≤0.85` 且不超剩余显存 | 立刻停 P；恢复外部作业由其 owner 处理 |
| R2 | 无传输引擎 → PD 无法执行 | **已发生（当前就是）** | G2 前置检查；缺则走 T0/T1' 并写"未执行" | 无需回滚，仅降级 |
| R3 | `nixl` 装到共享 venv 污染他人作业 | 中 / 高 | **只用 `--target` + `PYTHONPATH`**，落 VEPFS；安装前 `pip freeze > $RUN/pip_freeze_before.txt` | `rm -rf` 目标目录 + 去 `PYTHONPATH` |
| R4 | nixl 1.5.2 与 vLLM 0.30.0 API 不兼容 | 中 / 中 | 先单请求冒烟；失败换 1.0.1 / 0.6.0；日志留档 | 删目录即回滚 |
| R5 | KV 传输超时/过期导致 5xx | 中 / 中 | `kv_lease_duration=15→30`；`nixl_num_kv_expired_reqs` 必须为 0；先小流量 | 降 concurrency；仍失败则停 |
| R6 | 根盘写满（剩 3.0 GB） | 中 / 中 | 全部 cache/log/结果在 VEPFS；`TMPDIR` 已改；每小时 `df -h /` | 清 `$RUN/logs`、`cache/triton` |
| R7 | 代理引入隐藏延迟，结论不算 PD 收益 | 高 / 中 | **必跑 `PD_MODE=d_only` 控制臂**，把"多一跳"从 PD 收益里减掉 | 无需回滚 |
| R8 | 两侧参数不一致导致"假 PD"（D 自己重算 prefill） | 中 / 高（隐蔽） | `num_external_tokens>0` 与 `nixl_bytes_transferred>0` 作为断言；不满足即判无效 | 重跑 |
| R9 | 实验结果外推到多机/大模型 | 高 / 中 | 报告只声明"54153 2×A100 NV12 同机 + Qwen3-8B 8B dense"边界 | — |

**总回滚开关**：任一时刻执行 §4.6 的停止序列 + G2 卸载，机器回到"零新增"状态；不触碰他人的进程/文件。

---

## 9. 交付物与时间预算

| 时点 | 交付 |
|---|---|
| D0 | `$RUN/logs/d0_preflight.txt`（G1–G6 全量输出 + `is_nixl_available()` 结论） |
| D1 | colocated summary × 2 负载（对齐基线复现误差 <10%） |
| D3 | `$RUN/logs/smoke_pd.json` + 两实例日志片段 + `metrics` 快照 |
| D5/D6 | 三臂对照表（`coloc` / `d_only` / `pd`）× 指标 × 3 次中位数 |
| 汇总 | 本仓库新增 `docs/exp_202611xx_pd.md`（结论 + 负收益归因 + 判定阈值对账） |

时间预算（不含 D0 之外的安装审批）：D0 10 min；D1 2×25 min；D2 20 min；D3 15 min；D5 2 h；D6 40 min ⇒ **约 4 h**（含两实例冷启各 3–8 min）。若 G2 未通过，总预算降到 **1 h**（只有 T0）。

---

## 附录 A：只读复验命令（任何人可重跑）

```bash
ssh -o BatchMode=yes -p 54153 root@115.190.90.101

# 1) 硬件与占用
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv
nvidia-smi topo -m
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv

# 2) CLI 能力面
V=/vepfs-mlp2/xts001/400119/autofigure_repro/.venv-vllm/bin
$V/vllm --version
$V/vllm serve --help=all | grep -nE 'kv-transfer-config|scheduler-cls|disagg'

# 3) connector 可用性（不起服务）
$V/python - <<'EOF'
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.nixl_utils import is_nixl_available
print("nixl available:", is_nixl_available())
for n in ["NixlConnector","NixlPushConnector","MooncakeConnector","LMCacheConnectorV1",
          "MoRIIOConnector","FlexKVConnectorV1","SimpleCPUOffloadConnector","ExampleConnector"]:
    try:
        print("OK  ", n, KVConnectorFactory.get_connector_class_by_name(n).__module__)
    except Exception as e:
        print("FAIL", n, type(e).__name__, e)
EOF

# 4) 配置 JSON 能否被引擎接受（纯构造，不启动）
$V/python - <<'EOF'
import json
from vllm.config import KVTransferConfig
c = KVTransferConfig(**json.loads('{"kv_connector":"NixlConnector","kv_role":"kv_producer","engine_id":"prefill-0","kv_buffer_device":"cuda","kv_buffer_size":1000000000,"kv_connector_extra_config":{"kv_lease_duration":15}}'))
print(c.is_kv_producer, c.is_kv_consumer, c.engine_id)
EOF

# 5) 源码事实（写方案引用用）
SP=/vepfs-mlp2/xts001/400119/autofigure_repro/.venv-vllm/lib/python3.12/site-packages/vllm
sed -n '1,60p' $SP/config/kv_transfer.py
grep -rn 'register_connector' $SP/distributed/kv_transfer/kv_connector/factory.py | tail -20
```

## 附录 B：`pd_proxy.py` 关键片段（D2 阶段实现，仅示意）

```python
# bench/scripts/pd_proxy.py  —— 无状态、只做两跳转发
import os, httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse

P = os.environ.get("PD_PREFILL_URL", "http://127.0.0.1:8100")
D = os.environ.get("PD_DECODE_URL", "http://127.0.0.1:8200")
MODE = os.environ.get("PD_MODE", "pd")          # pd | d_only
app = FastAPI(); client = httpx.AsyncClient(timeout=180.0)

@app.post("/v1/completions")
async def completions(req: Request):
    body = await req.json()
    if MODE == "d_only":                         # 控制臂：只量"多一跳"
        return await _forward(D, body)
    p_body = {**body, "max_tokens": 1, "stream": False,
              "kv_transfer_params": {"do_remote_decode": True}}
    r = await client.post(f"{P}/v1/completions", json=p_body)
    if r.status_code >= 400:
        return JSONResponse({"error": "prefill_failed", "detail": r.text[:400]}, status_code=502)
    kv = r.json().get("kv_transfer_params")
    if not kv:                                   # P 没返回迁移参数 → 立刻失败，别静默降级
        return JSONResponse({"error": "no_kv_transfer_params"}, status_code=502)
    d_body = {**body, "kv_transfer_params": {"do_remote_prefill": True, **kv}}
    return await _forward(D, d_body)

async def _forward(base, body):
    if body.get("stream"):
        async def gen():
            async with client.stream("POST", f"{base}/v1/completions", json=body) as s:
                async for chunk in s.aiter_raw():
                    yield chunk
        return StreamingResponse(gen(), media_type="text/event-stream")
    r = await client.post(f"{base}/v1/completions", json=body)
    return JSONResponse(r.json(), status_code=r.status_code)
```

要点：P 段必须 `max_tokens=1` + 非流式（要拿 `kv_transfer_params`）；D 段保留客户端的 `stream`；**P 没返回 `kv_transfer_params` 就 502**，绝不静默改成"让 D 自己 prefill"（那会把 PD 实验变成假数据）。
