# 起点代码（engine/）与冻结/白名单守卫（2026-11-08）

> 对应研究计划 §2「起点代码（vLLM 分支）【待实现】」与 §4「不得改评测入口/测试数据/白名单」。
> 本轮交付：**策略层起点代码 + 可改区/只读区机制 + 冻结与白名单校验**；vLLM 源码分支按计划推迟（见 §4）。

## 1. 目录与边界

```text
engine/
  runtime/                 只读：启动编排（策略→argv、版本 pin）
    launch.py
    vllm_pin.json          vLLM 版本/模型修订/fork 迁移计划
  middleware/              唯一可改区（policy.py 除外）
    policy.py              只读：MiddlewarePolicy 接口
    baseline_default.py    起点默认策略（可替换）
configs/engine/            唯一可改区（参数级）：baseline_short_chat.json / baseline_agent_tool.json
configs/freeze_manifest.json   只读区 35 个文件的 sha256 快照
```

| 区域 | 可改 | 校验 |
|---|---|---|
| `engine/middleware/**`（policy.py 除外）、`configs/engine/**` | ✅ 三类方法 | 白名单 |
| `engine/runtime/**`、`engine/middleware/policy.py` | ❌ | 冻结 |
| `bench/**`、`configs/taskspec/**`、`data/**` | ❌（评测入口/任务规格/数据） | 冻结 |
| 模型权重、tokenizer、采样设置 | ❌ | manifest 记录哈希（不进仓库） |

## 2. 策略层能表达什么

`MiddlewarePolicy` 把 7 类中间层任务里**可由 vLLM 公开参数表达**的部分统一成语义化配置：

| 任务 | 策略字段 | 状态 |
|---|---|---|
| 分页与内存块 | `block_size` | ✅ 参数级 |
| 请求调度 | `max_num_seqs`、`max_num_batched_tokens`、`scheduling_policy` | ✅ 参数级 |
| KV 缓存管理 | `enable_prefix_caching`、`prefix_caching_hash_algo` | ✅ 参数级 |
| 多级缓存 | `kv_transfer_config`（LMCache/HiCache 连接器 JSON） | ✅ 参数级（待接引擎） |
| 计算切换/权重卸载 | `kv_offloading_size_gib` | ✅ 参数级（待接引擎） |
| 压缩与近似复用 | `kv_cache_dtype`（有损，单独质检） | ✅ 参数级 |
| 代码级改动（KV block manager、拷贝重叠、CPU 计算切换） | — | ⏸ 需 vLLM 分支 |

启动器 `engine.runtime.launch` 直接把这些字段翻译成 `vllm serve` argv：

```bash
python3 -m engine.runtime.launch --config configs/engine/baseline_short_chat.json \
    --model $ZGCA_MODEL --port 8000 --gpu 0 --dry-run
# [argv] vllm serve ... --block-size 16 --max-num-seqs 64 --max-num-batched-tokens 8192 ...
```

## 3. 守卫机制

```bash
# 1) 冻结清单（提交/实验前生成一次）
python3 bench/scripts/guard_check.py build --out configs/freeze_manifest.json
# 2) 运行前校验：只读区被改则拒绝运行
python3 bench/scripts/guard_check.py verify --manifest configs/freeze_manifest.json
# 3) 提交校验：diff 只能落在白名单
python3 bench/scripts/guard_check.py diff --ref origin/main
# 4) 自测（9 项）
python3 bench/scripts/selftest_guards.py
```

- `bench/guards/freeze.py`：只读区逐文件 sha256（35 个文件），检出 changed/missing/extra；
- `bench/guards/whitelist.py`：只允许 `engine/middleware/**`（`policy.py` 除外）与 `configs/engine/**`；
- `run_baseline --freeze-manifest configs/freeze_manifest.json --freeze-root .`：启动即校验，失败退出码 2。

自测结果（2026-11-08）：**9/9 通过**——正常树通过、篡改只读区可检出、白名单 6 组用例全对、策略→argv 正确。

## 4. 为什么不现在就 fork vLLM

1. 7 类任务里 5 类用公开参数即可表达（见 §2 表），足够支撑"人工调参 / Codex"两类方法，以及自研智能体的第一版；
2. 源码分支需要固定 commit、编译、镜像与共享盘分发，而机器是共享的、随时可能被回收（今天已被 train_llada 抢占两次）；
3. 先把**边界、参数入口、冻结机制**定死；等实验证实"必须改内核"（KV block manager / copy engine / CPU compute），再按 `engine/runtime/vllm_pin.json` 的 `fork_plan` 换编译好的分支，评测入口与结果口径不变。

## 5. 已知限制 / 下一步

1. **服务器部署布局**：当前 54153/29886 上是 `code/bench/` + 独立 `data/`，与仓库根布局（bench/engine/data/configs 同级）不一致，冻结校验要在仓库根跑。下一步把部署改成 `$ROOT/repo/{bench,engine,data,configs}` 镜像仓库布局，`run_baseline` 才能真正在服务器上做启动校验。
2. **KV 篡改**目前只有接口层校验器（`bench/guards/kv_checksum.py`），未接引擎；接入需要 vLLM 分支。
3. `scheduling_policy=priority` 只是参数占位（vLLM 需配合优先级字段），尚未验证。
4. 策略目前是"一策略一服务"，还不支持运行中动态切换；动态切换属于后续自研智能体的实验能力。