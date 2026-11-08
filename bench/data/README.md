# bench/data —— 请求数据构建

两类负载的统一请求 JSONL（schema 见 [`bench/records/schema.py`](../records/schema.py)）：

| 文件 | 内容 | 条数 |
| --- | --- | --- |
| `short_chat_1000.jsonl` | ShareGPT V3 cleaned split，输入 64–1024 token，BurstGPT 真实到达形状 | 1000 |
| `agent_tool_20x3.jsonl` | 20 会话 × 3 轮固定轨迹回放，严格前缀扩展 | 60 |
| `DATA_META.json` | 数据源 URL/SHA256、tokenizer、到达模型、过滤规则、种子、自检结果 | — |
| `sample_5.jsonl` | 各取几条样例（本地 review 用） | 5 |

服务器上的权威产物在 `/vepfs-mlp2/xts001/400119/zgca-deploy-bench/data/`，
仓库 `data/` 下是同一份拷贝（供本地 review）；>10MB 的文件不复制。

## 构建（服务器，仓库根 `/vepfs-mlp2/xts001/400119/zgca-deploy-bench/code`）

```bash
PY=/vepfs-mlp2/xts001/400119/autofigure_repro/.venv-vllm/bin/python
ROOT=/vepfs-mlp2/xts001/400119/zgca-deploy-bench
MODEL=$ROOT/models/Qwen3-8B-ms          # 与 $ZGCA_MODEL 同一份 tokenizer

# 1) short_chat
$PY -m bench.data.build_short_chat \
  --sharegpt $ROOT/data/raw_download/ShareGPT_V3_unfiltered_cleaned_split.json \
  --burstgpt $ROOT/data/raw_download/BurstGPT_1.csv \
  --tokenizer $MODEL \
  --out $ROOT/data/short_chat_1000.jsonl \
  --meta  $ROOT/data/DATA_META.json

# 2) agent_tool
$PY -m bench.data.build_agent_tool \
  --tokenizer $MODEL \
  --out  $ROOT/data/agent_tool_20x3.jsonl \
  --meta $ROOT/data/DATA_META.json

# 3) 产物指纹 + 到达统计回填 DATA_META
$PY -m bench.data.finalize_meta --meta $ROOT/data/DATA_META.json \
  --short-chat $ROOT/data/short_chat_1000.jsonl \
  --agent-tool $ROOT/data/agent_tool_20x3.jsonl \
  --raw $ROOT/data/raw_download/ShareGPT_V3_unfiltered_cleaned_split.json \
        $ROOT/data/raw_download/BurstGPT_1.csv

# 4) 自检（读回 + validate + 前缀/依赖校验 + 抽样打印）
$PY -m bench.data.verify_data \
  --short-chat $ROOT/data/short_chat_1000.jsonl \
  --agent-tool $ROOT/data/agent_tool_20x3.jsonl \
  --tokenizer $MODEL \
  --sample-out bench/data/sample_5.jsonl
```

## 口径约定

- **token 数**一律用 `$ZGCA_MODEL` 的 tokenizer 实算；`short_chat` 的 token 数 =
  `len(tokenizer(prompt).input_ids)`，`prompt` 是 `apply_chat_template(tokenize=False,
  add_generation_prompt=True, enable_thinking=False)` 的渲染结果。
- **片段 token 数**用累计切分口径：`sum(片段) == len(tokenizer(整条 prompt).input_ids)`，
  避免“分段 token 之和不等于整条”的经典坑。
- **到达时刻**是相对 run 起点的毫秒整数，单调不减；`short_chat` 用 BurstGPT
  （`BurstGPT_1.csv` 的 API log 时间戳）的真实每秒请求数形状，线性缩放到目标 QPS 20，
  秒内按 seed 均匀抖动展开；`agent_tool` 用会话链式：`到达(n) = 到达(n-1) + 500ms + 工具等待`。
- **agent_tool 严格前缀扩展**是硬约束：第 n+1 轮 prompt 的前 N 字节与第 n 轮完全一致，
  构建时 `assert prompt_next.startswith(prompt_prev)`，写盘后回读再断言一次；
  `缓存提示.前缀token数` = `len(tokenizer(上一轮 prompt).input_ids)`，`复用=exact`。
  因此 prefix cache 的“精确命中”在数据层面可自证，不依赖服务端日志。
- 固定输出限制（两类共用）：`最大新token=128`、`贪心=true`、`温度=0`、`截止毫秒=60000`、`停止串=[]`。
- 随机性全部走显式 seed（`20261101`），同一份原始数据重跑得到逐字节相同的结果。