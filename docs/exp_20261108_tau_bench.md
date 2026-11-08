# 实验 7：接真实 τ-bench 轨迹（替换合成 agent_tool）

> 目标：把 agent_tool 负载从"合成会话"换成 τ-bench 的真实任务，为三类方法对比提供更可信的多轮工具调用分布。
> 环境：54153 · 1×A100-80G（卡 1）· vLLM 0.30.0 · 32K 配置（`max-num-seqs 16`、block 64、batched 8192）
> 结果：`results/exp_20261108_tau/`，构建脚本 `bench/data/build_tau_bench_traces.py`

## 1. 数据从哪来、怎么造

来源：[sierra-research/tau-bench](https://github.com/sierra-research/tau-bench) 的 `tasks_test`（retail 115 条、airline 50 条）。

| 环节 | 做法 | 真实性 |
|---|---|---|
| 任务 instruction | 直接取 τ-bench 任务原文 | ✅ 真实 |
| system prompt | τ-bench 官方 policy `wiki.md`（retail 5.7KB / airline 6.2KB）+ 工具 schema 列表 | ✅ 真实 |
| 动作序列 | 任务标注的 gold actions（前 2 个动作） | ✅ 真实标注（**不是模型生成**） |
| 工具观测 | 在 τ-bench 本地 JSON 库上真实执行只读工具（find_user_id_by_name_zip / get_order_details / get_product_details / get_user_details / get_reservation_details / get_flight_details / list_all_* 等） | ✅ 真实观测 |
| 写操作 | 只回放、不执行（观测文本标注 `write/unknown tool, replay marked`） | ⚠️ 标注 |

选 10 个 retail + 10 个 airline 任务，每个 3 轮（system+instruction → 第 1 个动作+观测 → 第 2 个动作+观测），轮间工具等待 2/4/8s。
共 **20 会话 × 3 轮 = 60 条**；prompt token p50=1,934、max=2,391（含官方 policy）；前缀严格扩展 **0 断裂**。

> 与合成版的差别：合成版是 4K/8K/12K 长上下文 + 预写死工具返回；真实版是 ~2K 上下文 + **真实任务/标注动作/真实库观测**，但 assistant 动作来自标注而非模型输出。两者都保留，分别对应"长上下文合成"与"真实任务回放"两种分布。

## 2. 结果（C=8，session 模式，3 次中位，热缓存）

| 指标 | 值 |
|---|---|
| 吞吐 | **1.91 req/s · 244.7 tok/s**（含工具等待） |
| TTFT | p50 **43.8** / p95 69.5 / p99 86.7 ms |
| E2E | p50 1,482.7 / p95 1,535.2 / p99 **1,536.0** ms |
| ITL | 均值 11.34 ms |
| 前缀命中 | **97.8%**（99,264 / 101,545 token） |
| 显存峰值 | 67.83 GB |
| 失败 | 0 |

按轮次 TTFT p50：t1 51.1ms / t2 43.9ms / t3 43.7ms（热缓存下随前缀增长基本持平）。

**与合成 agent_tool 对比（两者分布不同，不能直接横比）**

| 版本 | 上下文 | 请求/s | tok/s | TTFT p50 | E2E p99 | 前缀命中 |
|---|---|---|---|---|---|---|
| 合成（4K/8K/12K） | 长 | 1.35 | 172.8 | 58.5 ms | 2,105 ms | 99.3% |
| **真实 τ-bench（~2K）** | 短 | **1.91** | **244.7** | **43.8 ms** | **1,536 ms** | **97.8%** |

## 3. 服务器部署镜像化 + 冻结校验（同批完成）

- 在 54153 建 `$ROOT/repo/{bench,engine,configs,data}`，与仓库布局一致；
- 服务器侧重建冻结清单：**41 个文件**（含 `.sh`，修复了之前只冻结 `.py` 的漏洞），`verify` 通过；
- 篡改测试：改 `.sh` / `.py` 都能检出；篡改后 `run_baseline --freeze-manifest` **拒绝运行（exit 2）**；
- 带冻结校验的冒烟（`repo/` 根、8000 服务）：**冻结 41 文件通过 + 20 请求 0 失败**（2.49 req/s）。
- 证据：`results/exp_20261108_tau/smoke/`。

## 4. 事故记录：服务被另一会话关闭

15:56:57 两个 vLLM 服务被外部 SIGTERM 关闭（日志显示优雅 shutdown），当时 τ-bench 首轮跑出 60/60 连接失败。
排查：`last` 显示 **三个 root 会话（pts/4-6，来源 125.35.71.202）仍在线**，`.codex` 目录同时在更新——是**另一个 agent/人工会话**在同一台机器上操作，不是平台回收。
处理：重启服务后重跑，0 失败。**共享机器上跑长实验前需要先协调会话/时间窗**，否则任何一方都可能被另一方打断。

## 5. 下一步

1. 用 SWE-bench Verified 的 issue 文本补 `long_context` 真实分布（当前长上下文仍是合成填充）。
2. 三类方法对比：以本 τ-bench 轨迹 + short_chat 基线为靶子，跑人工/Codex/自研智能体（10h 预算、提交冻结、几何平均 + 配对自助法）。
3. 把 τ-bench 的写操作真正执行（in-memory 环境），让轨迹更接近真实交互。

## 6. 复现

```bash
# 数据（本地 clone tau-bench 后）
python3 bench/data/build_tau_bench_traces.py --tau-root /tmp/tau-bench-main \
  --out data/agent_tool_tau_20x3.jsonl --per-domain 10

# 基线（54153，8001）
$ZGCA_VLLM_PY -m bench.scripts.run_baseline --trace data/agent_tool_tau_20x3.jsonl \
  --mode session --concurrency 8 --repeat 3 --label agent_tool_tau_c8 \
  --out-dir results/exp_20261108_tau --url http://127.0.0.1:8001 --warmup 2 --warmup-trace
```