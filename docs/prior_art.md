# Qwen3-8B + vLLM 基线的前期资料与可直接照抄的配置

> **2026-11-07 后记**：主用机已由 29886 改为 54153（vLLM 0.30.0、有外网、双卡），文中的"29886 主用"结论与 0.16 参数核对项按 [run_plan.md](run_plan.md) §11 的变更记录执行；参数表本身仍然有效。

> 任务：task-2。仅整理，不装包、不连服务器、不改本仓库其他文件。
> 本地路径简写：`ARC=~/code/OntoCUA-runtime-opt-20261103/archive/legacy_20261017/experiments`；`GUI=~/code/gui_agent/experiments/ontocua_round1`。
> 外部结论均附 URL；本地结论附 `路径:行号`。版本事实：本机 29886=vLLM **0.16.0**、29139=**0.22.0**+lmcache 0.4.5、54153=0.30.0（见 `docs/server_inventory.md:35,61,75,107`）；PyPI 当前 latest=**0.33.0**。

## 0. 结论先行（TL;DR）

1. **基线机先跑 29886**（1×A100-80G、权重现成、vLLM 0.16.0）；29139 留给 TP=2/LMCache，但缺 Qwen3-8B 权重且单卡仅剩 43 GiB（`server_inventory.md:85,104,114`）。
2. 首周两台**启动命令**都按「BF16 + 单卡 + 80G + OpenAI 兼容 server」写；差异只在 `max-model-len / max-num-seqs / batched-tokens / tool parser`。
3. **prefix caching 在新版默认已开启**（0.33 `CacheConfig.enable_prefix_caching=True`），想要「无 prefix」对照必须显式 `--no-enable-prefix-caching`；0.16 行为需以 `vllm serve --help` 复核。
4. **FP8 KV 是量化，不属无损基线**；无损基线必须是 BF16 KV + greedy(temp=0)。逐 token 一致在变 batch 组成时可能被数值路径打破，需 `VLLM_BATCH_INVARIANT=1` 或按容差判定（§2.4）。
5. **LMCache 接入是中等难度、非首周**：29139 的 0.4.5 是 legacy in-process connector，且已见 CUDA 后端回退警告；先做 vLLM 原生 CPU offload 建立「下沉/取回」基线，再上 LMCache。
6. **OpenEvolve 可借鉴的是「ProgramDatabase(Map-Elites+islands) + Evaluator(artifacts/cascade) + prompt 取样器」三件套**，不可照搬的是「单文件程序 + 秒级打分」的执行模型，部署场景要自建进程编排与回放。

## 1. 本机既有 vLLM 运行经验（VLM/35B 场景，标注可迁移性）

既有资料是双 A100 上的 **Qwen3.5-35B-A3B（VLM）** 服务，不是 Qwen3-8B，但工程细节高度可迁移。

| # | 事实（原文要点） | 出处 | 对 Qwen3-8B 的可迁移性 |
|---|---|---|---|
| 1 | 每卡一副本、独立端口；`max-num-seqs=16`、`max-num-batched-tokens=4096`、`gpu-memory-utilization=0.92`、BF16、`--enable-prefix-caching`、`--generation-config vllm` | `ARC/ontocua_harness_v2/SERVING_RUNBOOK_20260924.md:9-15`；实际进程参数 `SERVICE_STATUS_20260923.md:14` | ✅ 参数骨架/就绪口径可迁移；❌ 具体数值（16/4096/65536）是 35B+双卡产物，8B 单卡要重扫 |
| 2 | 640 次压测实测：4 并发+eager+batch2048→**43.80** tok/s；16 并发+batch4096+eager→103.62；**编译+CUDA Graph**→457.66；再开 prefix→**519.91** tok/s；GPU 利用率 25%→94–98%；显存 73.53→73.98 GiB；p95 69.9s→16.9s | `ARC/ontocua_round1/teacher_bootstrap_v3/throughput_20260919/RUN_REPORT.md:11-18` | ✅ 结论可迁移：**编译/CUDA Graph 是主收益，prefix 约 +15%**；⚠️ 该 15% 非隔离因果、且重复模板利于缓存（同文件 `:20`） |
| 3 | 双卡冷缓存 32 请求合计 513.39 tok/s，明确「不能乘二」 | 同上 `:24` | ✅ 报告口径：单卡/双卡分开记账，冷/暖缓存分开 |
| 4 | 启动脚本工程细节：`VLLM_CACHE_ROOT/TRITON_CACHE_DIR/TORCHINDUCTOR_CACHE_DIR/CUDA_CACHE_PATH/TMPDIR` 全部指节点本地；JIT 前做 create/fsync/rename/unlink 文件系统探测；`HF_HUB_OFFLINE=1`；`unset *_PROXY`；补 `LD_LIBRARY_PATH` cuda compat | `GUI/ontocua_round1/teacher_bootstrap_v3/throughput_20260919/serve_replica_optimized.sh:3-29` | ✅ 强可迁移；本机根盘仅 20G，这些变量必须改指 VEPFS（`server_inventory.md:106`） |
| 5 | 就绪判定：`GET /v1/models` 返回正确 model 且 `max_model_len` 符合；再发一次短 chat 探针 HTTP 200；**PID 只作线索**，要核对进程命令行与 GPU UUID | `SERVING_RUNBOOK:49-59`；`SERVICE_RELOAD_20260924.md:12` | ✅ 直接抄 |
| 6 | 「每卡最多 4 个在途请求」是**派发器预算**，不由服务端 `max-num-seqs=16` 保证 | `SERVING_RUNBOOK:15` | ✅ 关键：我们的回放器必须自己限流，不能指望引擎排队 |
| 7 | 重启含权重 `sha256sum -c SHA256SUMS` + 冷编译，可能数分钟；根盘余 783 MiB 时改用 `/dev/shm` 做编译缓存；重启后缓存消失允许重编译 | `SERVICE_RELOAD:3-5`；`SERVING_RUNBOOK:17-19` | ✅ 权重校验与冷启动预算可迁移；⚠️ `/dev/shm` 方案在 29886 应改为 VEPFS |
| 8 | VLM 专属：`--limit-mm-per-prompt`、`--mm-processor-kwargs`、XGrammar `disable_any_whitespace`、`--default-chat-template-kwargs '{"enable_thinking":false}'` | `serve_replica_optimized.sh:33-37` | ❌ 前三项纯文本模型不需要；✅ `enable_thinking=false` 与结构化输出思路可迁移到 JSON 工具参数 |
| 9 | 三台机 vLLM 版本不一致（0.16/0.22/0.30），跨机基线不可直接横比 | `server_inventory.md:107` | ✅ 基线报告必须写死「引擎版本 + commit/镜像」字段 |

**不可迁移的坑（避免照抄）**：35B-A3B 是 MoE，日志提示缺 A100 专用 MoE 配置（`RUN_REPORT.md:32`）；`max-model-len=65536` 对 8B 单卡是浪费；双卡副本模式对 8B 单卡无意义。

## 2. 官方现状核对（vLLM 0.33 / Qwen3-8B）

### 2.1 参数默认值（0.33 源码为准，务必显式覆盖）

| 参数 | 0.33 默认 | 说明 | 出处 |
|---|---|---|---|
| `--max-num-seqs` | 128 | 每 iteration 最大序列数；`max_num_seqs` 还决定 model runner 缓冲与 CUDA graph 捕获尺寸 | [scheduler.py](https://github.com/vllm-project/vllm/blob/main/vllm/config/scheduler.py) |
| `--max-num-batched-tokens` | 2048 | chunked prefill 的单步 token 预算；**必须 ≥ max-num-seqs**，否则启动报错 | 同上 |
| `--enable-chunked-prefill` | True | V1 默认开；关闭时要求 batched_tokens > max_model_len | 同上 |
| `--enable-prefix-caching` | **True** | 新版默认开；旧版（≤0.10 量级）默认关，跨版本必须显式写 | [cache.py](https://github.com/vllm-project/vllm/blob/main/vllm/config/cache.py) |
| `--prefix-caching-hash-algo` | sha256 | 可选 `sha256_cbor`（跨环境可复现）、`xxhash`/`xxhash_cbor`（快、非加密） | [prefix_caching.md](https://github.com/vllm-project/vllm/blob/main/docs/design/prefix_caching.md) |
| `--block-size` | 64 (tokens) | 只缓存**完整 block**，命中粒度=block | 同上 |
| `--gpu-memory-utilization` | 0.92（启用 extensible KV 时 1.0） | 本机 A100 建议显式 0.85–0.90 留 CUDA graph/对端余量 | `cache.py`；Qwen 文档亦建议按 OOM 情况下调 |
| `--kv-cache-dtype` | auto（=模型精度 bf16） | `fp8/fp8_e4m3/fp8_e5m2/...` 均为**量化**，日志会提示可能掉精度 | `cache.py` |

### 2.2 调优规则（官方原文要点）

- chunked prefill：**小** `max_num_batched_tokens`（如 2048）→ ITL 更好；**大** → TTFT 更好；官方建议吞吐场景 `>8192`（小模型+大卡）。见 [optimization.md](https://github.com/vllm-project/vllm/blob/main/docs/configuration/optimization.md)。
- APC 只省 prefill、不省 decode；只缓存完整 block；多轮对话/长文档重复查询收益最大，答案很长或无共享前缀时无收益。见 [automatic_prefix_caching.md](https://github.com/vllm-project/vllm/blob/main/docs/features/automatic_prefix_caching.md)。
- `--max-model-len` 越小显存越省、可承载并发越高；Qwen3 原生 32768，`config.json` 的 `max_position_embeddings=40960`，更长才需 YaRN（静态缩放会伤短文本）。见 [config.json](https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json)、[Qwen vLLM 文档](https://qwen.readthedocs.io/en/latest/deployment/vllm.html)。
- Qwen3-8B 官方起法：`vllm serve Qwen/Qwen3-8B`；thinking 用 `--reasoning-parser qwen3`；工具调用用 `--enable-auto-tool-choice --tool-call-parser hermes`；非 thinking 采样建议 temp 0.7/top_p 0.8/presence_penalty 1.5（thinking 为 0.6/0.95/top_k 20）。同上 Qwen 文档。

### 2.3 Qwen3-8B 的 KV 账（决定并发上限）

36 层、32 Q heads、8 KV heads、head_dim 128 → **KV = 2×36×8×128×2B = 144 KiB/token**；权重 BF16 ≈16.4 GB。
0.85×80GB≈68GB 预算 −16.4GB 权重 −激活/图 ≈ **KV 池 ~44–48 GB ≈ 31–34 万 token**：640 token 短对话 ≈ 500 条；8K/条 ≈ 1.125 GiB → 约 40 条；32K/条 ≈ 4.5 GiB → 约 10 条。故「短对话高并发」与「长上下文 agent」必须两套 `max-num-seqs`。

### 2.4 一个方法论要点：batch 变了，greedy 未必逐 token 一致

不同 batch 组成/调度会让 kernel 数值路径变化，贪心输出可能在近似 logits 处翻转。官方 trace-replay 文档明确：只有 `VLLM_BATCH_INVARIANT=1` 时才与无投机解码逐位一致（[trace_replay.md](https://github.com/vllm-project/vllm/blob/main/docs/serving/online_serving/trace_replay.md)）。**建议**：参考输出固定用 `VLLM_BATCH_INVARIANT=1` 生成；无损门禁先判 token 全等，不通过再按「logprob 差/编辑距离」登记偏差，而不是直接判失败。

## 3. 多级缓存/CPU offload 的接入与限制

| 方案 | 接入方式 | 关键限制 | 首周建议 |
|---|---|---|---|
| **vLLM 原生 CPU offload**（新，单进程） | `--kv-offloading-size <GiB>` + `--kv-offloading-backend native`（0.3x；**0.16 很可能无此参数**） | 用 pinned host + DMA 异步搬运；`offload_prompt_only` 类逻辑下 decode block 通常不卸载 | 首选第一步，用来建立「下沉/取回」无损基线；先在 0.22/0.33 上验证参数存在 |
| **`OffloadingConnector`**（`--kv-transfer-config`） | `{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":..., "block_size":64}}`；多层用 `TieringOffloadingSpec` + `secondary_tiers`(fs/obj/p2p) | 仅 CUDA/ROCm/XPU；`cpu_bytes_to_use` 是**所有 worker 总量**；`offload_prompt_only` 默认 **true**（tool-wait 想下沉 decode KV 必须显式关）；`max_load/offload_tokens` 为实验特性 | 第二选择；若要复现「工具等待期下沉 KV」，必须确认 decode 块可被卸载 |
| **LMCache 0.4.5（29139 已装）** | legacy in-process：`--kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}'` + 环境变量（chunk size / CPU 容量；connector 名与键名均以本机 0.4.5 集成文档为准） | 分块必须与前缀对齐；已观测 `Fallback to python backend lmcache.non_cuda_equivalents` → CUDA 加速未启用，卸载性能未知（`server_inventory.md:62,108`） | 首周只做**可行性探针**，不出性能结论 |
| **LMCache MP（当前文档架构）** | 独立 `lmcache server --l1-size-gb --chunk-size 256`；vLLM 侧 `LMCacheMPConnector` + `lmcache.mp.host/port`；vLLM≥0.20 可指定 LMCache 自带实现 | 多一个进程与端口；vLLM/LMCache 版本兼容矩阵；L2 后端需额外存储 | 二周目；先测 CPU 单层 |
| **SGLang HiCache** | `--enable-hierarchical-cache --page-size 64 --hicache-ratio/--hicache-size --hicache-io-backend --hicache-write-policy --hicache-storage-backend --hicache-storage-prefetch-policy` | 另一套引擎与 Adapter；三层 GPU/CPU/存储 | 不属首周；作为「已有开源」对照写进 related work |

参考：[KV Offloading Usage](https://github.com/vllm-project/vllm/blob/main/docs/features/kv_offloading_usage.md)、[vLLM KV offloading blog](https://vllm.ai/blog/2026-01-08-kv-offloading-connector)、[LMCache Quickstart](https://docs.lmcache.ai/getting_started/quickstart.html)、[SGLang HiCache 最佳实践](https://sglang.org/zh/advanced_features/hicache_best_practices)。

## 4. 两张「参数-取值」表

### 4.1 表 A：高并发短对话（short_chat；ISL≈128–1K、OSL≈128–256、并发 64–256）

| 参数 | 传统基线值（起点） | 首周建议 | 影响 | 是否无损 |
|---|---|---|---|---|
| `--tensor-parallel-size` | 1 | **1** | 8B 单卡足够；TP 增通信开销 | ✅ |
| `--dtype` | bfloat16 | **bfloat16** | 固定，不可动 | ✅（基线固定） |
| `--max-model-len` | 32768/40960 | **8192**（须 ≥ 数据集 p100 ISL+OSL） | 显存↓、可并发↑ | ✅（不截断即无损） |
| `--max-num-seqs` | 128 | **128 起步，扫 64/128/256** | 并发↑，P99 TTFT 与显存↑ | ✅ |
| `--max-num-batched-tokens` | 2048 | **8192** | TTFT↓，ITL↑ | ✅（需 §2.4 校验） |
| `--enable-chunked-prefill` | True | **True（显式写）** | 默认即可，勿关 | ✅（同上） |
| `--gpu-memory-utilization` | 0.92 | **0.85** | KV 池↑；过高易 OOM/抢占 | ✅ |
| `--enable-prefix-caching` | True(0.33) / 旧版 False | **True** | 前缀命中→TTFT↓、吞吐↑ | ✅ |
| `--prefix-caching-hash-algo` | sha256 | **sha256_cbor** | 跨环境可复现 | ✅（只影响命中） |
| `--block-size` | 64 | **16**（短请求省内部碎片、命中更细） | 块数↑、记账开销↑ | ✅（分页属中间层） |
| `--kv-cache-dtype` | auto(bf16) | **bf16（基线）** | — | ✅；fp8 见 §4.3 |
| `--scheduling-policy` | fcfs | **fcfs** | — | ✅ |

### 4.2 表 B：智能体工具调用（agent_tool；ISL 4K–32K、多轮共享前缀、工具等待 2–8 s）

| 参数 | 传统基线值 | 首周建议 | 影响 | 是否无损 |
|---|---|---|---|---|
| `--max-model-len` | 40960 | **32768** | 覆盖 12K 上下文+输出；再大浪费 KV | ✅ |
| `--max-num-seqs` | 128 | **16**（KV 账：12K/条≈1.73 GiB，48 GB 池≈28 条上限） | 并发过高必触发 preemption/重算 | ✅ |
| `--max-num-batched-tokens` | 2048 | **8192**（长 prefill 分块，保 ITL；TTFT 可接受） | 调大→TTFT↓/ITL↑ | ✅（§2.4） |
| `--gpu-memory-utilization` | 0.92 | **0.85**（29139 上 ≤0.45） | — | ✅ |
| `--enable-prefix-caching` | True | **True（必须）** | 多轮/工具返回后复用历史 KV | ✅ |
| `--prefix-caching-hash-algo` | sha256 | **sha256_cbor** | 复现性 | ✅ |
| `--prefix-match-unit` | None(=block) | **默认** | 更细命中粒度（亚块） | ✅（调了也只影响命中） |
| `--block-size` | 64 | **64** | 长序列块数少、搬运粒度大 | ✅ |
| `--kv-cache-dtype` | bf16 | **bf16（基线）** | — | ✅ |
| `--enable-auto-tool-choice` | off | **on** | 任务规格，非中间层 | ⚠️ 固定配置 |
| `--tool-call-parser` | — | **hermes**（Qwen3 官方推荐） | 决定 tool call 解析 | ⚠️ 固定配置 |
| `--reasoning-parser` | — | 不开；thinking 另立分布 | `enable_thinking=false` 为基线 | ⚠️ 固定配置 |
| `--enforce-eager` | off | **off（勿用）** | 实测 eager 约 1/10 吞吐（`RUN_REPORT.md:11-14`） | ✅ |
| `--enable-per-request-metrics` | off | **off**（仅诊断时开） | 增加服务端 CPU 开销 | ✅ 但不进计分 |

### 4.3 三类改动边界（这是「只优化中间层」的判据）

- **固定无损基线（禁改）**：模型权重与精度、tokenizer/chat template、`enable_thinking`、采样（temp=0/greedy、max_tokens、stop）、数据集/到达时间/会话依赖、工具 schema、评测入口、引擎版本、`--max-model-len` 的任务级取值。改这些等价于换题。
- **被优化的中间层白名单（三类方法可改，但必须过无损门禁）**：`block-size`/KV 块池、`max-num-seqs`、`max-num-batched-tokens`、chunked prefill、prefix caching 开关与 hash/eviction、`prefix-match-unit`、CPU/磁盘 offload、LMCache、调度与抢占策略、同步/异步拷贝与预取、P/D 与 KV 迁移。判据：输出逐 token 一致（或 §2.4 容差内）+ 质量指标不变。
- **有损，单独质检、不进无损基线**：`--kv-cache-dtype fp8/fp8_e5m2/int4_*`、KV 量化、token 丢弃、近似前缀匹配、有损恢复。对应研究计划「压缩与近似复用」一行。

## 5. 两套可直接复制的启动命令（A100-80G、Qwen3-8B、OpenAI 兼容）

公共约定：单卡、BF16、`--host 127.0.0.1`；`ROOT` 必须在 VEPFS（根盘仅 20G，`server_inventory.md:106`）。29886 的 venv 与权重路径取自 `server_inventory.md:35,85,129`。

### 5.1 命令 A：高并发短对话（端口 8000）

```bash
export ROOT=/public_fast_storage/qwen3-8b-baseline
export HF_HOME=$ROOT/cache/hf VLLM_CACHE_ROOT=$ROOT/cache/vllm
export TRITON_CACHE_DIR=$ROOT/cache/triton TORCHINDUCTOR_CACHE_DIR=$ROOT/cache/inductor
export TMPDIR=$ROOT/tmp CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
mkdir -p "$HF_HOME" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TMPDIR" "$ROOT/results"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
V=/public_fast_storage/learn_from_failure_runtime/.venv-vllm/bin   # vllm 0.16.0，只读复用
M=/public_fast_storage/alignment-transfer-evolution-multiagent/models/Qwen3-8B
$V/vllm serve "$M" \
  --served-model-name qwen3-8b --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --tensor-parallel-size 1 \
  --max-model-len 8192 --max-num-seqs 128 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.85 --enable-prefix-caching --enable-chunked-prefill \
  --prefix-caching-hash-algo sha256_cbor --block-size 16 \
  --generation-config vllm \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  2>&1 | tee "$ROOT/results/serve_short_chat.log"
```

### 5.2 命令 B：智能体工具调用（端口 8001）

```bash
# 环境变量同上（ROOT/HF_HOME/cache/proxy），仅换端口与引擎参数
V=/public_fast_storage/learn_from_failure_runtime/.venv-vllm/bin
M=/public_fast_storage/alignment-transfer-evolution-multiagent/models/Qwen3-8B
$V/vllm serve "$M" \
  --served-model-name qwen3-8b --host 127.0.0.1 --port 8001 \
  --dtype bfloat16 --tensor-parallel-size 1 \
  --max-model-len 32768 --max-num-seqs 16 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.85 --enable-prefix-caching --enable-chunked-prefill \
  --prefix-caching-hash-algo sha256_cbor --block-size 64 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --generation-config vllm \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  2>&1 | tee "$ROOT/results/serve_agent_tool.log"
```

**差异说明（A vs B）**：B 的 `max-model-len` 32K（长上下文）、`max-num-seqs` 16（KV 约束）、`block-size` 64（少块大块）、工具解析三件套；prefix caching 与 chunked prefill 两者都开，但 B **依赖**它们（多轮复用 + 长 prefill 分块），A 只是增益。29139 上跑时改成 `--tensor-parallel-size 2 --gpu-memory-utilization 0.45`，且不得触碰他人 PID（`server_inventory.md:114,151`）。

**就绪检查（两套通用，照抄）**

```bash
curl -sS http://127.0.0.1:8000/v1/models | python3 -m json.tool | head -20   # 核对 id 与 max_model_len
curl -sS http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-8b","messages":[{"role":"user","content":"OK"}],"max_tokens":2,"temperature":0}'
# 再核对：nvidia-smi 显存峰值；日志里的 "GPU KV cache size"/"Maximum concurrency"
```

### 5.3 压测命令（0.16 可用的最小集）

```bash
# A：ShareGPT + Poisson 到达（BurstGPT 到达时间见 §6.1 的转换）
$V/vllm bench serve --backend openai-chat --endpoint /v1/chat/completions \
  --host 127.0.0.1 --port 8000 --model qwen3-8b \
  --dataset-name sharegpt --dataset-path $ROOT/data/ShareGPT_V3_unfiltered_cleaned_split.json \
  --num-prompts 1000 --request-rate 20 --burstiness 1.0 --max-concurrency 128 \
  --ignore-eos --seed 42 --percentile-metrics ttft,tpot,itl,e2el \
  --save-result 2>&1 | tee $ROOT/results/short_chat_poisson.txt
```

**版本/依赖坑**：`--bfcl-categories`、`--dataset-name timed_trace`、`--kv-offloading-size` 都是 0.3x 才有的新能力，**0.16 上不存在**。agent 负载在 29886 上请用自建回放器直接打 `/v1/chat/completions`（带 tools + 注入工具等待）；或到 29139（0.22）再试 BFCL。`vllm bench` 还需 `vllm[bench]` 依赖（pandas/datasets/matplotlib），29886 的只读 venv 可能没装，缺则用自建回放器。命令里任何参数若被拒，以其 `--help` 为准并在冻结清单里记录实际 argv；若 0.16 不认 `--prefix-caching-hash-algo` / `--default-chat-template-kwargs`，删前者、后者改为请求体 `chat_template_kwargs`。

## 6. 基线负载的最小可行构造（首周只求跑通）

### 6.1 高并发短对话

1. **数据**：ShareGPT V3 cleaned split（官方 bench 指定源）：`https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json`；取 1000 条，过滤 ISL∈[64,1024]、OSL≥64，**OSL 统一截到 128/256**（固定输出长度才能跨方法比）。
2. **到达时间**：BurstGPT `BurstGPT_without_fails_2.csv`（列：`Timestamp`(秒)、`Model`、`Request tokens`、`Response tokens`、`Total tokens`、`Log Type`，见 [BurstGPT 格式说明](https://github.com/ai-dynamo/aiperf/blob/main/docs/tutorials/burst-gpt-trace.md)）。取一段窗口，`Δt_i = t_i − t_{i−1}` 作为到达间隔，按目标 QPS 线性缩放；**不要**直接把 0.123 s 的原始间隔当毫秒。
3. **两条实现路径**：① `vllm bench serve --dataset-name burstgpt --dataset-path <csv>`（长度分布）+ `--request-rate/--burstiness`（节律）；② 自建回放器按 `Δt` 发请求（我们最终要的，因为要注入依赖与工具等待）。路径 ② 的到达时刻偏差目标：P99 ≤ 1 ms（研究计划 §接口评测）。
4. **最小交付**：1000 请求 × 3 个并发档（64/128/256）× 3 次重复；每轮**重启服务或换 seed**，否则 prefix cache 命中会虚高吞吐（[Benchmark CLI 警告](https://github.com/vllm-project/vllm/blob/main/docs/benchmarking/cli.md)）。

### 6.2 智能体工具调用

1. **首周最小**：20 条 τ-bench 风格会话 × 每会话 3 轮（system+tools → 工具返回 → 追问），上下文按 4K/8K/12K 三档；轮间注入 2/4/8 s 工具等待；同一会话前缀逐轮增长（天然测 prefix 复用）。τ-bench：[sierra-research/tau-bench](https://github.com/sierra-research/tau-bench)。
2. **SWE-bench 只借轨迹、不做全量评测**：从 [SWE-bench](https://github.com/swe-bench/SWE-bench) Verified 取 10 条 issue 文本作为「长上下文+代码工具」提示材料，构造 8K–16K prefill 压力；首周不跑容器化评测。
3. **工具 schema 固定**：一套 5–8 个函数的 JSON schema，所有方法共用；`tool_choice` 固定（如 `auto`），结构化约束行为必须一致，否则不算同一题。
4. **记录**：每轮到达时刻、工具等待起止、KV 命中 token 数、显存峰值、TTFT/TPOT/ITL/E2EL；字段对齐 `docs/eval_harness_design.md` §2。
5. **可回放的确定性**：参考输出用 greedy + `VLLM_BATCH_INVARIANT=1` 生成一次并落盘（token ids 哈希），后续所有配置对比都对着它。

### 6.3 首周「算够」的验收线

| 项 | 够 | 不够 |
|---|---|---|
| 服务 | 29886 上 A/B 两套命令起得来；`/v1/models` 的 model 与 `max_model_len` 与 argv 一致；短 chat 探针 200 | 多机、TP、LMCache |
| 负载 | short_chat 1000 条按到达时间回放；agent_tool 20 会话×3 轮含工具等待 | 全量 ShareGPT/BurstGPT、SWE-bench 评测 |
| 指标 | P50/P99 的 TTFT/TPOT/ITL/E2EL；GPU 显存峰值；KV 池 token 数；每轮命中 token | 碎片率、搬运字节、CPU 峰值（二周目） |
| 无损 | 同 prompt greedy 输出与参考 token 全等（或登记 §2.4 偏差）；两配置各跑 3 次 CV ≤ 3%（接口目标） | 跨模型、跨精度 |
| 复现 | 版本/argv/权重 SHA/数据集版本/seed 全部落盘；冷启动耗时已知 | 测试集、正式评分 |

## 7. OpenEvolve 架构要点与可借鉴模块

仓库：[codelion/openevolve](https://github.com/codelion/openevolve)（现 org `algorithmicsuperintelligence/openevolve`）。它是 AlphaEvolve 的开源实现：LLM 变异程序 + MAP-Elites/island 种群演化。

| 组件 | 机制 | 对「自研部署优化智能体」的用法 |
|---|---|---|
| Program Database | MAP-Elites 网格 + `population_size=500`、`num_islands=5`、`migration_interval=20`、`feature_dimensions`（可自定义）、embedding 去重 | 直接映射「历史记录/策略库」：网格维度用 `p99 TTFT × 显存峰值 × 命中率`，天然产出时延-显存前沿 |
| Evaluator | `evaluate(program_path)` 返回 metrics；`cascade_evaluation` 多级测试、`enable_artifacts` 把 stderr/profiling 回灌、`use_llm_feedback` | 映射「实验验证」：多级=语法/启动/OOM→短回放→全回放；artifacts=把 vLLM 日志、OOM、preemption 警告回灌给下一轮 |
| Prompt Sampler | `num_top_programs=3` + `num_diverse_programs=2` + artifacts，模板随机化 | 映射「策略生成」：精英+多样双通道取样，避免只围绕一个配置微调 |
| Diff 演化 | `diff_based_evolution`、`EVOLVE-BLOCK-START/END`、`enforce_evolve_blocks` | 天然对应「中间层白名单」：只允许改 `engine/middleware/**`，块外 diff 直接回退 |
| Island 调度/种群策略 hooks | `island_selector`、`replace_cell`/`admit`/`evict`/`migrate` | 映射 10h 预算调度：按 pending 与 GPU 占用挑 island |
| 可复现 | 全组件 seeded（默认 42）、checkpoint/resume | 对应冻结与 3 次重跑 |

**不能照搬的**：① 执行模型假设「单文件程序 + 秒级 evaluate」，部署是**分钟级重启 + GPU 独占**，必须自建进程/端口/冷启动编排与串行化；② OpenEvolve 没有「按到达时间回放 + 工具等待 + 会话依赖」的负载模型，ReplayScheduler 必须自研；③ 它默认允许任意代码变异，我们需要**前置无损门禁**（先跑 token 一致性再进种群）；④ 其打分是标量 `combined_score`，我们要保留 Pareto 前沿与失败归因，不能过早标量化。

## 8. 风险与待确认（首周开工前）

1. **权重只有 Qwen3-8B base，无 Instruct**（`server_inventory.md:85-86`）：chat/tool 质量存疑。基线时延/显存可用，但「工具调用轨迹」应走**固定轨迹回放**（不依赖模型自主决定是否调工具），并在报告标注权重来源。
2. **0.16 vs 0.33 参数漂移**：本文默认值表来自 0.33；0.16 上逐条 `--help` 核对，argv 原样入库。
3. **prefix caching 默认值随版本变化**：任何「无 prefix」对照必须显式 `--no-enable-prefix-caching`。
4. **无损判定**：跨配置 batch 组成不同，需 `VLLM_BATCH_INVARIANT=1` 或容差，不能默认 bitwise 相等。
5. **29139 只有 43 GiB/卡可用且 lmcache CUDA 后端回退**：不要把 LMCache 性能结论建立在它上面；先搬权重、修后端。
6. **20G 根盘**：任何 `~/.cache`、`pip install`、模型下载都会撑爆；ROOT 必须 VEPFS。

## 9. 外部来源

- vLLM 优化/默认值：https://github.com/vllm-project/vllm/blob/main/docs/configuration/optimization.md ；https://github.com/vllm-project/vllm/blob/main/vllm/config/scheduler.py ；https://github.com/vllm-project/vllm/blob/main/vllm/config/cache.py
- 前缀缓存：https://github.com/vllm-project/vllm/blob/main/docs/features/automatic_prefix_caching.md ；https://github.com/vllm-project/vllm/blob/main/docs/design/prefix_caching.md
- KV 卸载/多级：https://github.com/vllm-project/vllm/blob/main/docs/features/kv_offloading_usage.md ；https://vllm.ai/blog/2026-01-08-kv-offloading-connector ；https://docs.lmcache.ai/getting_started/quickstart.html ；https://sglang.org/zh/advanced_features/hicache_best_practices
- 工具调用/思考解析：https://github.com/vllm-project/vllm/blob/main/docs/features/tool_calling.md ；https://qwen.readthedocs.io/en/latest/deployment/vllm.html
- 基准与 trace：https://github.com/vllm-project/vllm/blob/main/docs/benchmarking/cli.md ；https://github.com/vllm-project/vllm/blob/main/docs/serving/online_serving/trace_replay.md ；https://github.com/ai-dynamo/aiperf/blob/main/docs/tutorials/burst-gpt-trace.md
- OpenEvolve：https://github.com/codelion/openevolve ；https://github.com/algorithmicsuperintelligence/openevolve/blob/main/docs/how-it-works.md ；https://github.com/algorithmicsuperintelligence/openevolve/blob/main/docs/configuration.md
- 模型配置：https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json