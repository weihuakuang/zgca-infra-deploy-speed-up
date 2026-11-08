# GPU 服务器环境盘点（Qwen3-8B + vLLM 首周基线）

> **2026-11-07 21:05 后记**：54153 的占用方已由用户确认可停，本项目已停止其 stage2 流水线并在该机跑通 Qwen3-8B 基线，主用机因此由 29886 改为 54153。变更细节、停止记录与实测数据见 [run_plan.md](run_plan.md) §11；本文的 54153 状态（100% 占用）是 20:31–20:40 时点的快照。

- **采集时间**：2026-11-07 20:31–20:40 CST（远端 `date` 返回 `2026-11-07 12:37:39 UTC`，与本地一致）
- **采集人**：server-inventory（Team task-1）
- **方式**：跳板机 `115.190.90.101` 多端口 SSH，`-i ~/.ssh/id_rsa -o BatchMode=yes -o ConnectTimeout=8`，单条命令均带 `timeout`/短连接
- **约束**：全程只读。未 kill 进程、未安装、未启动服务、未改动远端文件、未上传文件
- **适用目标**（据研究实施计划 §3/§4 与 README）：Qwen3-8B + vLLM 跑通，采集「高并发短对话」与「智能体工具调用」两类负载的时延/显存基线，后续接 KV 缓存/多级缓存（LMCache 类）中间层优化

---

## 1. 机器清单

| 端口 | hostname | GPU | 显存占用 / 剩余 | util | 判定 | 关键限制 |
|---|---|---|---|---|---|---|
| **29886** | di-20261010215752-jjnv4 | 1×A100-SXM4-80GB | 4 MiB / **81.9 GB 全空** | 0% | ✅ **首周主用机** | 单卡无 TP；根盘 20G 仅剩 5.7G；venv 属他人项目目录 |
| **29139** | di-20261102122504-s5txf | 2×A100-SXM4-80GB（NV12 有 NVLink） | 各 37.0/37.1 GiB 已占用 / 各 **~43 GiB 剩余** | 0% | ✅ 次选（双卡/TP=2、LMCache 机） | 无外网；无 Qwen3-8B 权重；37G 是他人 vLLM，不可动 |
| 54153 | di-20260615120621-792lc | 2×A100-SXM4-80GB（NV12） | 各 56.7 GiB 已占用 / 各 ~22.4 GiB | **100%** | ⛔ 勿用（忙） | 他人 vLLM TP=2 正在服务 qwen3.8-27b @131k ctx；仅可当下载代理（有外网） |
| 17648 | — | — | — | — | ❌ 无权限 | `Permission denied (publickey,keyboard-interactive)`；`id_rsa`/`id_ed25519`/`zenith_ed25519` 三把 key 均失败 |
| 1183 / 12148 / 15139 / 29318 / 30382 / 32321 / 36965 | — | — | — | — | ❌ 端口关闭 | `connect ... Operation timed out`（来自 `known_hosts` 的历史端口，实例已释放） |

> 平台事实：三台可用机 OS 均为 Ubuntu 22.04.5 LTS、驱动 `535.129.03`、`nvcc 12.9`、`Intel Xeon Platinum 8362 @2.80GHz`、cgroup 可见 128 CPU。
> 全部机器根盘都是 **20G overlay（containerd overlay）**，不是独立数据盘：29886 剩 5.7G、29139 剩 9.7G、54153 剩 5.4G。

---

## 2. 逐台明细与证据

### 2.1 端口 29886 — di-20261010215752-jjnv4（首周主用）

| 项 | 值 |
|---|---|
| GPU | 1×A100-SXM4-80GB，4 MiB 占用，0%，**无 GPU 计算进程** |
| 内存 / CPU | 227 GiB 总，0 GiB used；128 CPU 可见 |
| Python | miniconda base `/root/miniconda3`，Python 3.11.4（**只有 torch 2.9.1，无 vllm/lmcache**） |
| 可直接复用的 vLLM | `/public_fast_storage/learn_from_failure_runtime/.venv-vllm`（10G，Python 3.11.4，**vllm 0.16.0**，torch 2.9.1+cu128，transformers 4.57.6，bin/ 下有 `vllm` 可执行） |
| CUDA 自检 | `torch 2.9.1+cu128 True 1 NVIDIA A100-SXM4-80GB (8, 0)` → **可用，SM 8.0** |
| 磁盘 | `/` 20G 用 14G 剩 5.7G；`/public_fast_storage`、`/personal_fast_storage` = VEPFS 3.8P，**剩 575T，root 可写** |
| 模型权重 | Qwen3-8B 见 §3 |
| 网络 | `hf-mirror.com`/`modelscope`/`pypi`/`mirrors.ivolces.com` 全 `000`；DNS 可解析（`100.96.0.2`）但 `1.1.1.1:443` TCP 不通；平台代理 `127.0.0.1:17897`（http/socks5）已死 → **无外网** |
| 上传工具 | `tosutil`、`rclone` 已装（可作搬运通道，但见 §4 风险 R4） |
| 已有他人服务 | docker 容器 `oseco-*` 多个（1 个 Up，端口 17700–17702 loopback）、`docker_loopback_proxy.py`；不影响 GPU |

证据：
```bash
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv,noheader
# 0, NVIDIA A100-SXM4-80GB, 81920 MiB, 4 MiB, 0 %
df -h / /public_fast_storage
# overlay 20G 14G 5.7G 71% /     |  fs_vepfs-cnbj2c98dea54433 3.8P 3.2P 575T 85% /public_fast_storage
/public_fast_storage/learn_from_failure_runtime/.venv-vllm/bin/python -c "import torch;print(torch.__version__,torch.cuda.is_available(),torch.cuda.get_device_name(0))"
# 2.9.1+cu128 True NVIDIA A100-SXM4-80GB
```
⚠️ `/root/code/SERVER_ENVIRONMENT.md` 是 2026-10-11 的旧快照，写「2×A100、26 vCPU」——**实测已是 1×A100、128 CPU，该文档对本机已过期**，不要引用其 GPU 数量结论。

### 2.2 端口 29139 — di-20261102122504-s5txf（双卡 / LMCache 机）

| 项 | 值 |
|---|---|
| GPU | 2×A100-SXM4-80GB，**NV12（有 NVLink）**，各 37.0/37.1 GiB 已占用，util 0%，剩余 43.9/43.9 GiB |
| 占用者 | 他人项目（osworld 评测）：`python -m vllm.entrypoints.openai.api_server --model /public_fast_storage/s-kwh26/model/Qwen3.5-4B-BF16 --served-model-name osw-info-student --port 18501 --tensor-parallel-size 1 --gpu-memory-utilization 0.45`，PID 32473/32482(GPU1)、761410(GPU0)。**37GB 正是 `gpu-memory-utilization 0.45` 的预分配，属"占住但没在算"（util 0%）** |
| 内存 / CPU | 463 GiB，16 GiB used；128 CPU |
| Python | 系统 `/usr/bin/python3` 3.12.13，pip 26.1.1；**vllm 0.22.0+cu129、lmcache 0.4.5、torch 2.11.0+cu129、transformers 5.9.0、fastapi 0.136.3 已装**（`/usr/local/lib/python3.12/dist-packages`） |
| LMCache 细节 | `import lmcache.c_ops` 退出码 0；但导入时输出 `LMCache WARNING: Fallback to python backend lmcache.non_cuda_equivalents` → **CUDA 加速后端未启用，KV 卸载性能需实测** |
| 磁盘 | `/` 20G 剩 9.7G；`/c20250405/kwh` = FSX 8.0E **可写**；`/nix` 3.5T 剩 653G（系统镜像层，勿当数据盘） |
| 模型 | 无 Qwen3-8B；有 `/c20250405/kwh/model/Qwen3.8-27B`、`/public_fast_storage/s-kwh26/model/{Qwen3.5-4B-BF16,Qwen3.8-27B}`（后者是软链，指向 FSX） |
| 网络 | 全外网 `000`，`mirrors.ivolces.com` 亦 `000`；`~/.pip/pip.conf` → `index-url=https://mirrors.ivolces.com/pypi/simple/`（当前不可达）→ **装包必须离线** |
| 搬运工具 | `rclone`（remote `volces-tos:`）+ `tosutil` + `/root/.tosutilconfig`（含 endpoint/region/ak/sk 字段）已配置 |
| 其他 | `/root/code`+`/root/endpoints`+`/root/LAUNCH.json`+`/root/BASELINE_LEDGER.sqlite` 为他人项目产物 |

### 2.3 端口 54153 — di-20260615120621-792lc（忙，勿用）

| 项 | 值 |
|---|---|
| GPU | 2×A100，各 58081 MiB 占用、**util 100%**，剩 22.9 GiB/卡 |
| 占用者 | 他人项目：`.venv-vllm/bin/vllm serve /vepfs-mlp2/xts001/400119/autofigure_repro/models/qwen3.8-27b --served-model-name qwen3.8-27b --tensor-parallel-size 2 --max-model-len 131072 --max-num-seqs 4`；`GET 127.0.0.1:8000/v1/models` 返回该模型 |
| 环境 | 系统 python3 3.10（无 vllm）；项目私有 venv `/vepfs-mlp2/xts001/400119/autofigure_repro/.venv-vllm`：Python 3.12.15、**vllm 0.30.0+cu129**、torch 2.13.0+cu129、transformers 5.10.4 |
| 磁盘 | `/` 30G 剩 5.4G；`/vepfs-mlp2/xts001/400119` VEPFS 剩余 575T 可写 |
| 网络 | **唯一有外网的机器**：`pypi.org 200`、`www.modelscope.cn 302`、`hf-mirror.com 200`，且有 `mihomo` 监听 `127.0.0.1:7890` |

---

## 3. 模型权重盘点（重点：Qwen3-8B）

| 权重 | 位置 | 大小 | 可见性 |
|---|---|---|---|
| **Qwen3-8B（base）** | `/public_fast_storage/alignment-transfer-evolution-multiagent/models/Qwen3-8B` | **16G**（5 个 safetensors 分片 + tokenizer + index，完整） | ✅ **仅 29886**；29139/54153 均不可见 |
| Qwen3-8B-Instruct | — | — | ❌ 全库未找到（`find /public_fast_storage -maxdepth 4 -iname "Qwen3-8B*"` / `*Qwen3*Instruct*` 无结果） |
| Llama-3.1-8B-Instruct | `/vepfs-mlp2/xts001/400119/models/Llama-3.1-8B-Instruct` | 15G | 仅 54153 |
| Qwen3.8-27B | `/c20250405/kwh/model/Qwen3.8-27B`（29139）；`/vepfs…/autofigure_repro/models/qwen3.8-27b`（54153） | 52G | 各自可见 |
| Qwen3.5-4B-BF16 / OLMo-2-7B / qwen3.6-35b-a3b / qwen2.5-7B/14B/32B | vepfs 各项目目录 | — | 各自可见 |

Qwen3-8B 结构（`AutoConfig` 实测）：`qwen3, 36 层, hidden 4096, 32 attn heads, 8 KV heads(GQA), max_position 40960`
→ 权重 bf16 ≈ **16.4 GB**；KV 每 token = 2×36×8×128×2B = **144 KiB**
→ 64 并发×640 token 短对话 ≈ **5.9 GiB KV**；8K 上下文/条 ≈ 1.125 GiB/条

**关键拓扑结论**：VEPFS 是同一套 `fs_vepfs-cnbj2c98dea54433` 但各机挂的是不同子前缀（29886 挂公共前缀、54153 挂 `/xts001/400119`），**互不可见**；29139 只挂 FSX（`/c20250405`），与 VEPFS 不通。主机间也不通：`9.132.103.32`(29139) ↔ `9.131.27.254`(29886) ↔ `9.132.115.15`(54153) 的 `:22` 全部 `closed`。
→ **16GB 权重无法机器间直传**，跨机搬运只能靠 TOS/对象存储或平台上传通道。

---

## 4. 环境差距清单（跑通 Qwen3-8B + vLLM 还缺什么）

| 优先级 | 缺口 | 现状 | 影响 | 处置 |
|---|---|---|---|---|
| **P0** | 权重与机器不重合 | 权重只在 29886；vllm+lmcache 只在 29139 | 29139 无法立刻起服务 | 首周先在 29886 起（权重+venv 都在），双重卡实验等搬完权重 |
| **P0** | 29139 无外网、也无法从内网取权重 | 外网全 `000`，与 29886 不通 | 16G 权重送不进去 | 本地→TOS→29139 `/c20250405/kwh/model/`（FSX 可写、8EB） |
| **P1** | 20G overlay 根盘（剩 5.7/9.7/5.4G） | 权重 16G 放不下；vLLM 编译缓存默认写 `~/.cache` | 装包/编译/下载会撑爆根盘并拖垮实例 | 权重与 venv 全放共享盘；`HF_HOME`/`VLLM_CACHE_ROOT`/`TRITON_CACHE_DIR`/`TORCHINDUCTOR_CACHE_DIR`/`TMPDIR` 全部改指向 VEPFS；不在根盘 `pip install` |
| **P1** | vLLM 版本不统一 | 29139: 0.22.0+cu129；29886: 0.16.0；54153: 0.30.0（私有） | 三台基线不可直接横向比较 | 首周只用 29886 的 0.16.0 出基线，并在报告中锁死「引擎版本」字段 |
| **P2** | LMCache（本项目核心中间层） | 只有 29139 有 0.4.5，且回退到 `non_cuda_equivalents` | KV 卸载/多级缓存实验需在 29139 做 | 先确认 CUDA 后端为何回退（版本/编译件不匹配），再谈卸载性能 |
| **P2** | 无外网装包 | 两台机器 pip 源不可达 | 补装 lmcache/wheel 会卡住 | 用 54153（有外网）下载 wheel 到它自己的 vepfs 子树，或走 TOS；不要指望 `pip install` |
| **P3** | 驱动 535.129.03 + cu128/129 wheel | 实测正常（torch CUDA 可用、SM 8.0） | — | 无需处理，但别升级驱动 |
| **P3** | 17648 不可达 | publickey 拒绝 | 少一台候选 | 需要对方加公钥，否则从清单剔除 |

> 风险 R4：TOS 通道**已验证存在但未验证可用** —— `rclone lsd volces-tos: --timeout 8s` 18s 内**无任何输出**（未列出 bucket）。不要把 TOS 当作唯一搬运方案，需先用小文件跑通再传 16G。
> 风险 R5：29139 的 37GB/卡是他人在跑的评测服务（util 0%），`gpu-memory-utilization 0.45` 预分配。**不得 kill、不得抢占**；我们最多用 43 GiB/卡（`--gpu-memory-utilization ≤0.45`），且对方随时可能扩容。
> 风险 R6：29886 的 `.venv-vllm` 属 `learn_from_failure_runtime` 项目目录，只能只读复用；需要改依赖时复制到自己目录。

---

## 5. 首周可执行结论

**结论：首周基线跑在 29886（`root@115.190.90.101 -p 29886`），它不需要装任何东西、不需要外网，当天即可起服务。29139 留给「双卡 TP=2 + LMCache」实验，前提是先把 16G 权重搬进去。54153 只当下载代理。**

### 5.1 机器与目录分配

| 用途 | 机器/端口 | 目录 |
|---|---|---|
| 基线服务 + 压测脚本 | 29886 | 代码/结果：`/public_fast_storage/s-kwh26/model/…` 属他人，**自建** `/public_fast_storage/qwen3-8b-baseline/`（含 `code/`、`results/`、`cache/`） |
| 模型权重（只读引用，不复制） | 29886 | `/public_fast_storage/alignment-transfer-evolution-multiagent/models/Qwen3-8B` |
| 运行环境 | 29886 | `/public_fast_storage/learn_from_failure_runtime/.venv-vllm`（vllm 0.16.0，只读使用） |
| 双卡/TP=2 + LMCache | 29139 | 权重 `/c20250405/kwh/model/Qwen3-8B`；代码 `/c20250405/kwh/<自建>/`；环境用系统 python3.12（vllm 0.22.0 + lmcache 0.4.5） |

### 5.2 29886 启动前 checklist（按优先级）

1. **P0 切缓存目录**（不切必炸根盘，只剩 5.7G）
   ```bash
   export ROOT=/public_fast_storage/qwen3-8b-baseline
   mkdir -p $ROOT/{cache/hf,cache/triton,cache/inductor,tmp,results,code}
   export HF_HOME=$ROOT/cache/hf VLLM_CACHE_ROOT=$ROOT/cache/vllm
   export TRITON_CACHE_DIR=$ROOT/cache/triton TORCHINDUCTOR_CACHE_DIR=$ROOT/cache/inductor
   export TMPDIR=$ROOT/tmp
   ```
2. **P0 起服务**（单卡 80G，`gpu-memory-utilization 0.85` → 约 68G 预算：权重 16.4G + KV 池 ≈48G ≈ 340K token）
   ```bash
   export V=/public_fast_storage/learn_from_failure_runtime/.venv-vllm/bin
   $V/vllm serve /public_fast_storage/alignment-transfer-evolution-multiagent/models/Qwen3-8B \
     --served-model-name qwen3-8b --dtype bfloat16 --max-model-len 8192 \
     --gpu-memory-utilization 0.85 --max-num-seqs 64 --port 8000 --host 127.0.0.1
   ```
3. **P0 采基线**：①高并发短对话（input 512 / output 128，并发 8/32/64，BurstGPT 式到达时间）；②智能体工具调用（多轮、上下文 8–12K、注入 2–8s 工具等待）。记录 TTFT/TPOT/E2E 的 P50/P95、`nvidia-smi` 显存峰值、`--max-num-seqs` 溢出数。
4. **P1 权重搬运**（为了启 29139）：先用 1 个小文件验证 `rclone`/`tosutil` 到 `volces-tos:` 通不通，再传 16G 到 `/c20250405/kwh/model/Qwen3-8B`；合格的替代方案是让平台侧把 VEPFS 与 FSX 互挂。
5. **P1 29139 起服务时**：`CUDA_VISIBLE_DEVICES=0,1 --tensor-parallel-size 2 --gpu-memory-utilization 0.45`（43G/卡），**不得触碰 PID 32473/32482/761410**。
6. **P2 版本字段**：基线报告必须写明引擎版本（29886=vLLM 0.16.0），后续换 0.22.0 需重跑，否则跨机对比无效。

### 5.3 明确不要做的事

- 不要在 54153 上跑任何服务（他人 100% util 的 TP=2 27B 服务在跑）。
- 不要把权重或 venv 放 20G overlay 根盘（29886 剩 5.7G、29139 剩 9.7G，16G 权重放不下）。
- 不要假设三台机器共享存储或内网互通——实测均不通。
- 不要引用 `/root/code/SERVER_ENVIRONMENT.md` 的 GPU 数量（10-11 旧快照，与实测不符）。

---

## 6. 附：证据命令索引

```bash
# 端口可达性（11 个已知端口，8s 超时）
ssh -i ~/.ssh/id_rsa -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=8 \
    -p <port> root@115.190.90.101 'hostname'
# 29139/29886/54153 可达；17648 publickey 拒绝；其余 7 个 TCP timeout

# GPU / 占用进程
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv,noheader
nvidia-smi topo -m | head -4                    # 29139/54153: GPU0-GPU1 = NV12

# 谁在跑什么
for pid in $(pgrep -f "vllm.entrypoints|vllm serve"); do tr '\0' ' ' < /proc/$pid/cmdline; done

# 磁盘 / 共享存储
df -h / /root /c20250405/kwh /public_fast_storage /vepfs-mlp2/xts001/400119
findmnt -T /public_fast_storage -o TARGET,SOURCE,FSTYPE

# 环境与版本
python3 -c "import torch;print(torch.__version__,torch.cuda.is_available(),torch.cuda.get_device_name(0))"
pip list | grep -iE "^(vllm|lmcache|torch|transformers) "

# 权重定位（带超时，避免扫爆共享盘）
timeout 20 find /public_fast_storage -maxdepth 3 -iname "*8B*"

# 外网（结论：29139/29886 全 000；54153 pypi 200 / modelscope 302 / hf-mirror 200）
curl -sS -m 5 -o /dev/null -w "%{http_code}\n" https://www.modelscope.cn
getent hosts pypi.org; timeout 4 bash -c "cat < /dev/tcp/1.1.1.1/443" && echo open || echo closed
```