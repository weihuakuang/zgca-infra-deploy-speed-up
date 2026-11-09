# 实验 8：接真实 SWE-bench 长上下文负载

> 目标：用 SWE-bench Verified 的真实 issue 文本替换"合成填充"的 long_context 分布。
> 数据：[princeton-nlp/SWE-bench_Verified](https://hf-mirror.com/datasets/princeton-nlp/SWE-bench_Verified)（500 条 / 12 个仓库）的 `problem_statement`。
> 环境：**29886** · 1×A100-80G · vLLM **0.16.0** · 8K 服务（`max-num-seqs 64`、batched 2048 默认、prefix caching + chunked prefill）
> 说明：54153（vLLM 0.30）当时被另一项目的 keepalive 占用，本轮在 29886 跑；**绝对数字不能与 54153/0.30 的长上下文实验横比**，趋势与量级可参考。
> 结果：`results/exp_20261109_swe/`，构建脚本 `bench/data/build_swebench_traces.py`

## 1. 两条 trace

| trace | 构成 | 精确 token（Qwen tokenizer 重算） | 用途 |
|---|---|---|---|
| swe_issue_50 | 跨 12 仓库随机 50 条真实 issue | p50 **340** / max 2,348 | 自然长度的真实分布 |
| swe_issue_long_10 | 最长的 10 条 issue | p50 **2,805** / max **7,804** | 接近 8K 上下文上限 |

Prompt 结构：SWE-bench 风格 agent 指令（repo + base commit + 工作规则）+ 原始 `problem_statement` + `Proposed patch:`；输出固定 128 token、贪心、`ignore_eos`。
说明：**只借 issue 文本做负载压力**，不跑 SWE-bench 修复评测（需要 checkout repo + 打补丁，不在本基准范围；见 prior_art 的同类判断）。

## 2. 结果（预热后 3 次中位，0 失败）

| trace | 并发 | 请求/s | 输出 tok/s | TTFT p50 / p95 / p99 | E2E p50 / p99 | ITL 均值 | 显存峰值 |
|---|---|---|---|---|---|---|---|
| swe_issue_50 | 16 | **8.11** | **1,038** | **62.7** / 70.2 / 71.6 ms | 1,589 / **1,616** ms | 12.1 ms | 69.6 GB |
| swe_issue_long_10 | 4 | **2.10** | **269** | **54.4** / 84.3 / 84.4 ms | 1,571 / **1,716** ms | 12.0 ms | 69.6 GB |

**读法**：
1. 真实 issue 的自然分布（p50 340 token）在 C=16 下能跑到 8.1 req/s / 1,038 tok/s；TTFT 稳定在 60–65ms。
2. 最长 issue（2.8K–7.8K token）即使在 C=4 下，TTFT 也只有 54ms（p95 84ms）——A100 上 8B 模型的 prefill 吞吐约 50–60K tok/s，长 prompt 的代价主要体现在**每请求完成时间**与**并发容量**（KV 占用），而不是 TTFT 本身。
3. E2E 基本由 128 token decode 决定（ITL ~12ms × 127 ≈ 1.5s），说明这条分布下 decode 与 prefill 大致均衡。

## 3. 与前序长上下文实验的关系

| 实验 | 上下文 | 机器/引擎 | 吞吐 | TTFT p50 | 说明 |
|---|---|---|---|---|---|
| 合成 28.7K ×16（§3.4） | 28.7K | 54153 / 0.30 | 357 tok/s | 641 ms | 超 KV 池 25%，准入排队 |
| **SWE 真实 issue（本实验）** | 0.3K–7.8K | 29886 / **0.16** | 269–1,038 tok/s | 54–63 ms | 真实文本、未超 8K 服务容量 |

两者不可直接横比（引擎版本不同、上下文长度差 1–2 个数量级），但共同指向：**长上下文的瓶颈是 prefill 算力与 KV 容量，而不是逐 token decode**。要构造真正的 KV 驱逐压力仍需要 ≥28K 的上下文（用 32K 服务）。

## 4. 已提交的数据与可复现命令

```bash
# 构建（本地，需要 pyarrow）
python3 bench/data/build_swebench_traces.py --parquet /tmp/swe.parquet \
  --out-dir data --n-short 50 --n-long 10 --seed 20261109

# 服务器上用 Qwen tokenizer 重算精确 token 数（见本次运行内联脚本）
# 运行（29886，8000 服务）
$ZGCA_VLLM_PY -m bench.scripts.run_baseline --trace data/swe_issue_50.jsonl \
  --mode closed --concurrency 16 --repeat 3 --label swe_issue_50_c16 \
  --out-dir results/exp_20261109_swe --url http://127.0.0.1:8000 --warmup 2 --warmup-trace
```

## 5. 下一步

1. 54153 空闲时用 0.30 + 32K 服务复跑这两条 trace（消除引擎版本差异），并补 28K–32K 的 SWE 长 issue 压力（当前 8K 服务放不下）。
2. 进三类方法对比：short_chat（合成 ShareGPT）+ τ-bench（真实工具调用）+ SWE issue（真实长上下文）三套靶子已齐。
3. 若要评"修复质量"，需要单独的 SWE-bench harness（checkout + patch + 测试），与部署中间层基准分开做。