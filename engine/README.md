# engine/ —— 起点代码（LLM 方向）

本目录是三类方法（人工 / Codex / 自研智能体）共用的**起点代码**。边界是硬约束：

```
engine/
  runtime/         只读：启动 vLLM 的编排层（版本 pin、argv 生成、启动）
  middleware/      唯一可改区：中间层策略实现
    policy.py      只读：接口定义（MiddlewarePolicy），不可改
    baseline_default.py   可改/可替换：起点默认策略
configs/engine/    唯一可改区（参数级）：可提交的引擎参数 JSON
```

| 区域 | 允许改 | 校验 |
|---|---|---|
| `engine/middleware/**`（除 `policy.py`） | ✅ 三类方法可改 | `bench/guards/whitelist.py` |
| `configs/engine/**` | ✅ 三类方法可改 | 同上 |
| `engine/runtime/**`、`engine/middleware/policy.py` | ❌ 只读 | `bench/guards/freeze.py` |
| `bench/**`、`data/**`、`configs/taskspec/**` | ❌ 只读（评测入口/数据/任务规格） | 同上 |
| 模型权重、tokenizer、采样设置 | ❌ 只读 | 不进代码仓库；manifest 记录哈希 |

## 为什么现在不直接 fork vLLM

计划里的起点代码是"vLLM 分支"，但**当前阶段先做策略层而不是改引擎源码**：

1. 7 类中间层任务里有 5 类可以通过 vLLM 的公开扩展点表达（block size、max-num-seqs、batched tokens、prefix caching、KV offload、kv-transfer-config、调度策略）；
2. 改引擎源码需要固定 commit、编译、镜像分发，成本高；而机器是共享的、随时可能被回收；
3. 先把"可改区 / 只读区 / 参数如何进引擎"这三件事定死，等需要改内核（例如真正的 KV 分层、拷贝重叠）时，再把 `engine/runtime` 换成"编译好的 vLLM 分支 + 同一套 policy 接口"，**上层评测入口和结果口径不变**。

迁移路径见 `engine/runtime/vllm_pin.json` 的 `fork_plan` 字段。

## 快速使用

```bash
# 1) 生成冻结清单（提交前/实验前）
python3 bench/scripts/guard_check.py build --out configs/freeze_manifest.json

# 2) 校验当前树是否被改动过
python3 bench/scripts/guard_check.py verify --manifest configs/freeze_manifest.json

# 3) 校验一次提交只改了允许的区域（相对 origin/main 或某个 commit）
python3 bench/scripts/guard_check.py diff --ref origin/main

# 4) 用策略启动引擎（dry-run 只打印 argv）
python3 -m engine.runtime.launch --config configs/engine/baseline.json --port 8000 --gpu 0 --dry-run
```