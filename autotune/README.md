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

## 8. 下一步

1. Day 2：真跑 baseline + 4 候选，出第一份真机报告。
2. 加 `agent_tool` 负载与 TTL 保留维度。
3. 接 `--kv-offloading-size` 建“下沉/取回”无损基线。
4. 把失败签名做成检索特征，接代理模型 v1。
5. 再谈 OpenEvolve 式岛屿进化与代码级 diff。
