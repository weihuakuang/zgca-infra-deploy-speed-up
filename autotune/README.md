# autotune —— LLM 部署中间层自主搜索 MVP

> 一条命令完成：**读历史 → 生成候选 → 排序 → 真跑 top-k（或 fake）→ 写证据 → 出 Pareto 报告**。

当前 MVP 只做 **S1 参数级搜索**（不改引擎源码），单机、单模型、`short_chat` 负载；
目标不是“赢 Codex”，而是证明 **搜索—运行—记忆闭环可复现、可追责**。

---

## 1. 边界

允许写：

- `autotune/**`
- `configs/engine/mvp_*.json`（由 runner 生成）
- `autotune/runs/**`（证据、日志、报告）

只读复用：

- `bench/**`：统一回放、插桩、评分、冻结/白名单
- `engine/runtime/launch.py`：唯一启动入口
- `engine/middleware/policy.py`：策略接口

禁止：

- 改 `bench/**`、`data/**`、`configs/taskspec/**`、`engine/runtime/**`
- 把有损配置（FP8 KV、近似复用）混进无损 Pareto

---

## 2. 搜索空间（MVP 6 个旋钮）

| 旋钮 | 取值 |
|---|---|
| `block_size` | 16 / 32 / 64 / 128 |
| `max_num_seqs` | 32 / 48 / 64 / 96 / 128 |
| `max_num_batched_tokens` | 4096 / 8192 / 16384 |
| `gpu_memory_utilization` | 0.78–0.90 |
| `enable_prefix_caching` | on / off |
| `kv_offloading_size_gib` | 0 / 8 / 16（引擎不支持则跳过） |

固定：Qwen3-8B、BF16、`max_model_len=8192`、`scheduling_policy=fcfs`、`kv_cache_dtype=auto`、贪心、温度 0。

---

## 3. 快速开始（离线，不碰 GPU）

```bash
# 1) 导入历史扫参结果
python3 -m autotune seeds --from results --db autotune/runs/mvp.db

# 2) 生成 24 个候选并排序
python3 -m autotune propose --workload short_chat --n 24 --top 5 --seed 42

# 3) 用 fake evaluator 跑完整闭环（离线演示）
python3 -m autotune mvp --workload short_chat --fake --seed 42

# 4) 报告
#    autotune/runs/report.md
#    autotune/runs/report.json
```

## 4. 真机运行（54153，GPU 1，端口 8010）

### 4.1 前置检查（必须）

```bash
# 在 54153 上
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
# 目标卡已用显存必须 ≤5 GiB，否则 preflight 会拒绝启动；不要 kill 别人的进程。
```

### 4.2 同步代码（本地 → 54153）

```bash
ROOT=/vepfs-mlp2/xts001/400119/zgca-deploy-bench
rsync -az --checksum -e "ssh -p 54153 -i ~/.ssh/id_rsa" \
  bench data engine configs autotune root@115.190.90.101:$ROOT/code/
```

### 4.3 运行

```bash
# 在 54153 上
cd $ROOT/code
source bench/scripts/env_54153.sh
$ZGCA_VLLM_PY -m autotune mvp \
  --workload short_chat --gpu 1 --port 8010 \
  --budget-min 90 --seed 42 \
  --n 24 --top 5 --no-sanity \
  --model "$ZGCA_MODEL" --vllm-bin "$ZGCA_VLLM_BIN" --root "$ZGCA_ROOT"
```

> 首轮建议加 `--no-sanity`：4 条 sanity 在非 batch-invariant kernel 上可能误报；
> 等 baseline 参考稳定后再打开，作为“附加检查”而不是正式无损门禁。

真机流程：

```text
preflight（nvidia-smi / 端口 / freeze）
  → 写 configs/engine/mvp_<id>.json
  → engine.runtime.launch 起服务
  → /v1/models 就绪（≤240s）
  → sanity 无损（4 条 greedy）
  → bench.scripts.run_baseline（120 条 trace，C=64，repeat=1）
  → 解析 summary
  → killpg 回收
  → 写 SQLite + 报告
```

失败分类：`boot_fail` / `oom` / `timeout` / `lossless_fail` / `invalid` / `skipped`。

---

## 5. 目录

```text
autotune/
  __main__.py          # CLI
  config.py            # 路径、默认值、机器画像
  contracts.py         # Policy/Candidate/EvalResult/RunRecord + Protocol
  space.py             # 搜索空间、约束、KV 账、变异
  memory.py            # SQLite 档案、seed 导入、kNN 查询
  seeds/import_results.py
  propose.py           # 规则锚点 + 变异 + 多样性 + kNN 排序
  report.py            # Pareto + Markdown/JSON
  evaluate.py          # fake + 真实评估器
  runtime_guard.py     # preflight、冻结/白名单、GPU 锁
  tests/
  runs/                # 运行期产物（.gitignore）
```

---

## 6. 测试

```bash
python3 -m unittest autotune.tests.test_contracts -v
python3 -m unittest autotune.tests.test_space -v
python3 -m unittest autotune.tests.test_memory -v
python3 -m unittest autotune.tests.test_propose -v
python3 -m unittest autotune.tests.test_report -v
python3 -m unittest autotune.tests.test_evaluate -v
python3 -m unittest autotune.tests.test_loop_fake -v
```

全部测试不依赖 GPU、网络；使用 `tempfile`。

---

## 7. 诚实边界

- `--fake` 报告会明确标注 **fake data**，不能当实验结果引用。
- 4 条 sanity 检查 **不是**正式无损门禁；正式门禁需要 `VLLM_BATCH_INVARIANT=1` 参考 + 全集对照。
- MVP 的 Pareto 只覆盖 `short_chat` 120 条、`C=64`、单次重复；正式对比需要多负载、多次重复、统计检验。
- 当前不做：代码级 diff、LMCache/PD、VLM/VLA、LLM 提议器、桌面 UI。

---

## 8. 等卡 watcher（自动等 GPU 空闲后跑 MVP）

只读监控，不 kill 任何进程；只有连续 N 次采样都空闲、且 `preflight` 通过，才启动 `autotune mvp`。

```bash
# 一次性看当前状态（0=有空卡，1=全忙）
bash autotune/scripts/watch_and_run.sh --once

# 干跑：检测到空闲后只打印命令，不启动
bash autotune/scripts/watch_and_run.sh --dry-run --interval-s 10

# 后台等待（推荐）
nohup setsid bash autotune/scripts/watch_and_run.sh \
  --gpus 0,1 --timeout-hours 24 --interval-s 60 --stable-checks 3 \
  > "$ZGCA_ROOT/results/watch_console.log" 2>&1 &
```

默认行为：

| 项 | 默认 |
|---|---|
| 目标 GPU | `0,1` |
| 采样间隔 | 60s |
| 连续空闲次数 | 3 次（约 3 分钟） |
| 等待超时 | 24h |
| 显存阈值 | ≤5 GiB |
| 利用率阈值 | ≤5% |
| 应用显存阈值 | ≤2 GiB（容忍已知 keep-alive 残留） |
| sanity | 默认关闭（`--sanity` 打开） |
| 启动前 | 再跑 `runtime_guard.preflight`（显存/端口/冻结） |

产物：

```text
autotune/runs/watch_status.json          # 当前状态、pid、选中 GPU/端口、命令
autotune/runs/watch_<ts>.log             # watcher 自己的日志
autotune/runs/watch_run_<ts>_gpuX/
  mvp.db  report.md  report.json  candidates.json  mvp_console.log
```

停止：

```bash
python3 - <<'PY'
import json
p=json.load(open('autotune/runs/watch_status.json'))
print(p.get('pid'))
PY
# kill <pid>
```

> watcher 不碰别人的进程；如果目标卡一直有真实任务，它会一直等到 `--timeout-hours`。
> 想先验证整条链路，可加 `--fake`：检测到空闲后跑 fake evaluator，不占 GPU。

## 9. v0.5 自迭代（lessons → space → 下一轮）

```bash
# 离线 3 轮，不碰 GPU
python3 -m autotune.loop --fake --rounds 3 --patience 2 \
  --db /tmp/loop.db --out /tmp/loop.json

# 真机 2 轮（GPU1，端口 8011）
python3 -m autotune.loop \
  --db autotune/runs/loop.db --workload short_chat \
  --gpu 1 --port 8011 --rounds 2 --patience 1 --top 5 --n 24 \
  --seed 2028 --no-sanity --batch-id loop2v2 \
  --out autotune/runs/loop.json
```

流程：

```text
plan → analyze → space.update → propose → rank
     → evaluate → memory → surrogate.fit → stop → report
```

产物：

```text
rounds/<round_id>/      # plan / space_version / candidates / lessons / stop_reason
space_snapshots         # ss-0001 -> ss-0002，含 forced 高并发
lessons                 # low_throughput_family / no_effect_dimension / ...
report.json             # 轮次 + 快照 + lessons + Pareto
```

**证据隔离**：`batch-id` + `round_id` + `candidate.id` 组成 run_id，避免不同实验覆盖同一 `autotune/runs/mvp_*`。

首轮真机结果见 [reports/ai4ai_harness_v0.5_results_20261114.md](../reports/ai4ai_harness_v0.5_results_20261114.md)。

### 9.1 Strict lossless（batch-invariant token 比对）

```bash
python3 -m autotune.strict_lossless \
  --reference-policy configs/engine/strict_baseline.json \
  --candidate-policy configs/engine/strict_c004.json \
  --gpu 1 --ref-port 8012 --cand-port 8013 \
  --model "$ZGCA_MODEL" --vllm-bin "$ZGCA_VLLM_BIN" --root "$ZGCA_ROOT" \
  --out results/strict_lossless.json
```

- 两个服务都带 `VLLM_BATCH_INVARIANT=1`；
- 8 条固定 prompt、单请求顺序采集、`return_token_ids=true`；
- 逐 token 比对 + 文本全等；`status=pass/fail`。

### 9.2 agent_tool workload

```bash
python3 -m autotune run --workload agent_tool --top 1 \
  --gpu 1 --port 8011 --budget-min 60 --no-sanity \
  --candidates <agent_candidates.json> --db <out>/mvp.db --report-out <out>/report.md
```

`Evaluator` 会从 `workloads.load_workload("agent_tool")` 读取：
`mode=session`、`concurrency=20`、`limit=60`、`trace=agent_tool_tau_20x3.jsonl`。

## 10. 下一步

1. Day 2：真跑 baseline + 4 候选，出第一份真机报告。
2. 加 `agent_tool` 负载与 TTL 保留维度。
3. 接 `--kv-offloading-size` 建“下沉/取回”无损基线。
4. 把失败签名做成检索特征，接代理模型 v1。
5. 再谈 OpenEvolve 式岛屿进化与代码级 diff。
