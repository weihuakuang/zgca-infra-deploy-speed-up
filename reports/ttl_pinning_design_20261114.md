# 工具等待期 TTL Pinning（vLLM 0.30）调度器级 Hook 设计

> 版本：S2 设计稿 · 2026-11-14
> 目标版本：vLLM 0.30.0（`/vepfs-mlp2/xts001/400119/autofigure_repro/.venv-vllm/.../vllm/`，`_version` 与 `engine/runtime/vllm_pin.json` 一致）
> 本文只做设计，不含实现；所有行号基于上述安装目录（0.30.0 站点包）实测。
> 结论先写：**不需要修改 vLLM 任何一行源码即可落地 S2**（`--scheduler-cls` + 实例级包装），fork 只在 S5 阶段为了正式 CLI/指标而做。

---

## 0. 一页纸结论

| 项 | 结论 |
|---|---|
| 核心 hook | **`vllm.v1.core.sched.scheduler.Scheduler._free_request_blocks(request)`**（`scheduler.py:2610`）——请求结束与抢占**共用**的 block 分离点（不含运行中滑动窗口回收 `remove_skipped_blocks`，那条与 pin 无关） |
| 为什么是它 | 它在 `_free_request → _free_blocks`（`scheduler.py:2590`）与 `_preempt_request`（`scheduler.py:1493`）之间被共用；此处 block 已被 `cache_blocks` 写入哈希表，ref 仍归属该请求 |
| 如何区分"结束"与"抢占" | 该函数被调用时 `request.status` 在结束路径已是 `FINISHED_*`，在抢占路径仍是 `RUNNING`；用 `request.status >= RequestStatus.FINISHED_STOPPED` 过滤 |
| pin 的物理语义 | **"延迟归还 ref"**：`kv_cache_manager.pop_blocks_for_free(request)` 拿走 bookkeeping 但不减 ref，hash 保留 → block 既不可被分配、也仍可被 prefix cache 命中 |
| 释放 | `block_pool.free_blocks(reversed(blocks))` 各减 1，回到 free queue 尾（LRU 序）→ 平滑退化为原生行为 |
| session 从哪来 | **默认零改动**：内容派生 —— 用块哈希索引做"最深共享块匹配"反查 `session_key`（§7.2 路径 A）；`X-Session-ID` 头（`request.py:195`）是可选增强。`bench/**` 冻结，所以不能靠改 adapter 加头 |
| 不引入 OOM | KV pool 是预分配的，pin 只改变"谁占着"，不会申请新显存；真实代价是**准入/抢占**变差 |
| 最大风险 | **`reset_prefix_cache()` 会因 pin 而失败**（`block_pool.py:821`：`num_used_blocks != 1` 即返回 False）；必须重写该入口先全量释放 pin |
| 第二风险 | 用 `--scheduler-cls` 传**非 AsyncScheduler 子类**会关闭 async scheduling（`config/scheduler.py:222-229` 明确警告）；必须提供 Async/非 Async 两个入口类 |
| 是否值得做 | 现有热缓存基线命中率已达 **99.3%**（`docs/exp_20261108_prefix_cache.md`）→ pin 只在**压力场景**（高并发/长上下文/混跑）才有增量；S0 必须先量化"回访 miss 率"，否则不该写代码 |

---

## 1. 背景与经济性（决定 TTL 值不值得）

### 1.1 已测事实（引用现有实验，不重新跑）

| 量 | 值 | 来源 |
|---|---|---|
| 热缓存 TTFT p50 | 59.3 ms（t1/t2/t3 均 ~60 ms） | `docs/exp_20261108_prefix_cache.md` |
| 冷/首跑 TTFT p50 | 716.6 ms；prefix OFF 922 ms | 同上 |
| 4K 全量 prefill | 558.2 ms（并发 8） | 同上 t1 冷 |
| 引擎前缀命中率（热） | 99.3%（316,352/318,648 tok） | 同上 |
| 工具等待 | 2 / 4 / 8 s（20 会话 × 3 轮） | `data/agent_tool_20x3.jsonl` |

### 1.2 Qwen3-8B 的 KV 单价（用于预算换算）

`config.json`：36 层、8 个 KV head、head_dim 128、bf16。

```
每 token 每层 K+V = 2 × 8 × 128 × 2 B = 4,096 B
每 token 全模型   = 4,096 × 36 = 147,456 B ≈ 144 KiB/token
block=64 → 9.00 MiB/block;  block=16 → 2.25 MiB/block
4K ctx ≈ 576 MiB   8K ≈ 1.13 GiB   12K ≈ 1.69 GiB
```

对应到本仓库基线配置（`configs/engine/baseline_agent_tool.json`：`block_size=64`、`max_model_len=32768`）：
**pin 住一个 12K 会话 8 秒 = 1.69 GiB × 8 s**，换回的是 **0.6–1.6 s** 的 prefill 节省（下限=仅末轮增量被重算 558 ms 量级，上限=整段 12K 被全量重算，按 0.136 ms/token × 12K 计）。**注意这个换算是"每命中一次"的量级，不是每 8 秒一次**——工具等待期间 GPU 通常还在服务别的会话。
→ 结论：**预算必须按 GB·s 计，且必须设上限**；20 会话 × 8 并发工具等待若全 pin 12K，峰值 13+ GiB，会把 `max_num_seqs=16` 的准入直接打死。

### 1.3 收益只在"会被驱逐"时兑现

`prefix caching` 已经让 99.3% 的前缀复用命中。TTL pin 的边际价值 = **原本会被 LRU 挤掉的回访块**。形式化：

```
Δ收益 = P(回访 | TTL) × [ P(无 pin 时该块已被驱逐) ] × recompute_cost(tokens)
      − TTL_hold_bytes × pressure_price
```

- `P(无 pin 时已被驱逐)` 在 8 并发 / 12K 上下文时明显 > 0；在 20 会话 / 8 并发 / 1.35 req/s 的现有负载下 ≈ 0.7%。
- 因此 **S0 必须先测**：在 `max_num_seqs=16` 下把并发推到 16/24、上下文推到 16K/24K，统计"回访首块 miss 率"与 `num_preemptions`。若 miss 率 < 2%，本项目按"不做"收尾（把结论写进 reports）。

---

## 2. 0.30 的可扩展点盘点（实测）

### 2.1 CLI（`vllm serve --help=all` 实测存在）

| 参数 | 说明 | 本设计用途 |
|---|---|---|
| `--scheduler-cls SCHEDULER_CLS` | `config/scheduler.py:159`，`resolve_obj_by_qualname` | **主入口**，挂插件 |
| `--enable-prefix-caching` / `--no-enable-prefix-caching` | APC 开关 | pin 的前提，关闭时本特性自动禁用 |
| `--prefix-caching-hash-algo {sha256,sha256_cbor,xxhash,xxhash_cbor}` | 哈希算法 | 不影响 pin（按 `block_hash is not None` 判定） |
| `--kv-cache-metrics` / `--kv-cache-metrics-sample` | `KVCacheMetricsCollector` | 借用其 block 生命周期（birth/access/evict/idle）做**观测**，见 §7.3 |
| `--kv-transfer-config` | KVConnector（P/D、offload） | 与 pin **互斥**，见 §9.5 |
| `--kv-offloading-size` | CPU 层 offload | 同上 |
| `--watermark` | 准入保底空闲块比例（`kv_cache_manager.py:500-509`） | 与 pin 抢同一份"空闲"，需联合标定 |
| `--scheduling-policy {fcfs,priority}` | 抢占策略 | pin 不改变策略，但影响压力释放顺序 |
| `--async-scheduling` | 默认 None→False | 决定插件基类，见 §9.2 |

**不存在**：`--kv-ttl-*`、`--kv-cache-manager-cls`、pin/unpin 公共 API。

### 2.2 代码级事实（决定 hook 形态）

1. `v1/request.py:77/195` — `Request.session_id: str | None`；`resumable: bool`（`request.py:76/229`）是 0.30 的流式输入会话开关。
2. `entrypoints/generate/base/serving.py:46` — `SESSION_ID_HEADER = "X-Session-ID"`；`_get_session_id()`（同文件 261）依次取 body `session_id` → 头 → `vllm_xargs["session_id"]`。**普通 chat/completions 也会透传，不需要 stream/resumable。**
3. `v1/core/kv_cache_manager.py` 关键 API：`get_computed_blocks`(265) / `allocate_slots`(370) / `free`(603) / **`pop_blocks_for_free`**(632) / `cache_blocks`(788) / `reset_prefix_cache`(653)。
4. `v1/core/block_pool.py`：`get_new_blocks`(664) / **`touch`**(749，ref+1 并移出 free queue) / **`free_blocks`**(770，ref-1，有 hash 的追加到队尾) / `unpin_blocks`(705，另一套"延迟读"语义) / `get_usage`(869)。
5. `v1/core/single_type_kv_cache_manager.py:302` — 前缀命中时 `block_pool.touch(new_computed_blocks)`（**这条保证了 pin 的 block 被回访时 ref 正确 +1，见 §5**）。
6. `scheduler.py:561 schedule()` 内的准入循环：`~925` 调 `_get_local_prefix_cache_hit`（前缀查找），`~727/1159` 调 `allocate_slots`。
7. `scheduler.py:2561 _free_request` / `2590 _free_blocks` / `2610 _free_request_blocks` / `2621 _free_cow_retained_blocks` / `2632 _drain_deferred_frees`。
8. `scheduler.py:1477 _preempt_request` 在 `1493` 调 `_free_request_blocks`。
9. `scheduler.py:2671 has_requests()` — 无请求且无 connector 时返回 False → 引擎 loop 不去 step（**影响 TTL 到期时机，见 §9.7**）。
10. `block_pool.py:821 reset_prefix_cache()` — `num_used_blocks != 1` 就返回 False（**pin 会直接踩这条，见 §9.1**）。

---

## 3. 精确 hook 点

### 3.1 主 hook：`Scheduler._free_request_blocks`

**位置**：`vllm/v1/core/sched/scheduler.py:2610`

**现状职责**：把 `kv_cache_manager` 里该请求的 block 归还。两条路径共用：

```
_finish:  update_from_output L2124 / finish_requests L2557
            → _free_request L2561
              → _free_blocks L2590            # 删 self.requests 条目
                → _free_request_blocks L2610  # ← 只在这里动 block
_preempt: _preempt_request L1477 → _free_request_blocks L1493
```

**为什么选它而不是 `_free_request`**：
- `_free_request` 里已经 `encoder_cache_manager.free()`、`finished_req_ids.add()`，且对 connector 的 `delay_free_blocks` 做分叉——在它里面拿走 block 会与 connector 语义打架。
- `_free_blocks` 会 `del self.requests[request_id]`；在它之后 block 已经回池，再 `touch` 回来属于"free 完再抢"，虽然单线程下等价，但多一次 free/touch 往返，且会打乱 free queue 的 LRU 位次。**在 `_free_request_blocks` 里"不归还"是最干净的**。

**hook 形态（设计，不是代码）**：

```
TTLPinningScheduler._free_request_blocks(request):
    if not self._ttl_should_pin(request):          # 见 §3.2 判定
        return super()._free_request_blocks(request)

    blocks = self.kv_cache_manager.pop_blocks_for_free(request)   # 取走所有权，ref 不变
    fence  = self.sched_step_seq if self.defer_block_free else -1 # 沿用现有 fence 语义
    self.ttl.pin(request, blocks, fence)                           # §4
```

之后 `_free_blocks` 继续执行 `del self.requests[...]` —— **请求 bookkeeping 干净卸载，只有 block 的 ref 被本模块接管**。

**必须遵守的三条不变量**（S2 验收即检这三条）：

1. `pop_blocks_for_free` 之后**绝不**再让 `kv_cache_manager.free(request_id)` 跑到（否则二次减 ref）——因为 manager 的 `req_to_blocks` 已被 pop 清空（`single_type_kv_cache_manager.py:554-571`），天然安全。
2. 每个 pin 生成（generation）对每个 block **恰好持有 1 个 ref**；释放时对该生成的全部 block 做**恰好一次** `free_blocks(reversed(blocks))`。
3. 只 pin `block_hash is not None and not is_null` 的块；其余（末尾未凑满的 partial 块、null 块）**立即归还**。

### 3.2 pin 判定（`_ttl_should_pin`）

按顺序短路，任一不满足即不 pin：

| 条件 | 判据 | 理由 |
|---|---|---|
| 全局开关 | `--kv-ttl-ms > 0` 且 `enable_prefix_caching` | 无 APC 时 pin 是纯浪费 |
| 结束语义 | `request.status ∈ {FINISHED_STOPPED, FINISHED_LENGTH_CAPPED}`（可选 `FINISHED_REPETITION`） | 中止/错误（`FINISHED_ABORTED/ERROR/IGNORED`）不 pin，否则给死会话留显存 |
| 非 resumable | `not request.resumable` | resumable 会话根本不会走到 `_free_request`（`_handle_stopped_request` L2329 返回 False），若走到说明是真结束 |
| 有 session key | `session_id`（有则优先）否则用哈希索引做**深度匹配**（§7.2 路径 A），二者皆无则不 pin | 无 key 无法关联回访 |
| 非 connector | `self.connector is None`（S2 硬门禁） | P/D、offload 自己有一套 `delay_free_blocks`，见 §9.5 |
| 规模门槛 | `request.num_tokens >= --kv-ttl-min-tokens`（默认 1024） | 小上下文重算便宜，不值得占位 |
| 预算门槛 | `pinned_bytes + this_bytes <= cap`（含单会话上限） | §6.4 |
| 压力门槛 | `free_blocks - this_blocks >= --kv-ttl-reserve-blocks` | 别把空闲打到 0 |

### 3.3 辅助 hook（共 4 个，全部在子类里，不改上游文件）

| # | 位置 | 作用 |
|---|---|---|
| H1 | `_free_request_blocks`（2610） | 建 pin（主） |
| H2 | `_update_after_schedule`（1520） | **同一步内**释放"被新一轮取代"的旧生成；TTL 到期清理（step 末尾，分配已结束，安全） |
| H3 | `kv_cache_manager.allocate_slots` 的**实例级包装**（`__init__` 内） | 压力释放：返回 None 时先放 pin 再重试一次，然后才走原生抢占 |
| H4 | `reset_prefix_cache`（2688）重写 | 先全量释放 pin，再调 `super()`（否则必然 False，见 §9.1）。**这一个 hook 同时覆盖三条外部路径**：`/reset_prefix_cache`、权重重载、`pause_generation(clear_cache=True)` / `EngineCore.sleep(level≥1)`（后者经 `_finish_pause → _reset_caches → reset_prefix_cache`，`core.py:819-867`） |

H2 的顺序为什么必须放在"步末"而不是"步首"：
`schedule()` 的准入循环里，`_get_local_prefix_cache_hit`（L925）与 `allocate_slots`（L1159）是**逐请求顺序执行**的；若在步首释放旧 pin，同一批等待队列里排在前面的请求可能先把这些块分配走（`get_new_blocks` 会 `_maybe_evict_cached_block` 把哈希删掉），回访请求就拿不到命中。**放到 `_update_after_schedule`：此时该会话的新请求已经通过 `touch` 拿到自己的 +1，释放旧生成的 -1 恰好把账做平，且块不会丢。**

H3 用"实例上包一层"而不是改 `kv_cache_manager.py`，设计意图按顺序为：

1. 构造期保存 `kv_cache_manager.allocate_slots` 的原函数引用；
2. 在该**实例**上替换成一个"先调用原函数"的前置壳（不改类、不改文件，只影响本 scheduler 实例）；
3. 若原函数返回 `None`（块不足），先算"大概还差多少块"（用 `coordinator.get_num_blocks_to_allocate` 的现有口径，或退化成"释放到 reserve 水位"），调 `ledger.release_for_pressure(n)`，再调原函数一次；
4. 第二次仍为 `None`，立即返回 `None`，把决策权交回原生抢占逻辑（不递归、不循环，最多一次重试）。

风险与对策见 §9.6（这是全篇唯一"魔法"处，S2 阶段用开关 `ZGCA_KV_TTL_PRESSURE_WRAP=0` 可关掉做对照）。

---

## 4. pin 的数据结构

### 4.1 三级结构

```
PinLedger                                  # 挂在 scheduler 实例上，单线程访问（scheduler 线程）
├── blocks: dict[(pool_id, block_id)] -> PinSlot
│      PinSlot{ block: KVCacheBlock, pin_count: int, generation_ids: set[int] }
├── generations: dict[gen_id] -> PinGen
│      PinGen{ session_key, gen_id, blocks_key: list[(pool_id,block_id)],
│              n_bytes, created_at: float(monotonic), expire_at: float,
│              fence: int, request_id, superseded_by: gen_id | None }
├── by_session: dict[session_key] -> SessionState
│      SessionState{ live_gen: gen_id | None,
│                    last_finish_ts, last_arrival_ts,
│                    gap_hist: deque[float](maxlen=8),
│                    est_tool_wait_ms, total_pinned_bytes,
│                    confidence: "strong"(header) | "deep"(>=K/2 块命中) | "weak",
│                    misses_on_return: int, hits_on_return: int }
├── session_index: dict[BlockHash, session_key]     # 建 pin 时登记该生成全部块哈希；
│                                                   # 释放时按生成摘除（§7.2 路径 A）
├── expire_heap: list[(expire_at, gen_id)]     # 惰性小顶堆，允许脏条目
└── counters: pinned_bytes, pinned_blocks, pinned_sessions,
              pins_created, pins_expired, pins_evicted_pressure,
              pins_superseded, pin_hits, pin_misses, release_assert_failures
```

**为什么按 `(pool_id, block_id)` 而不是 `block_id`**：`kv_cache_coordinator.reset_prefix_cache` 对 pool 做了去重（`dict.fromkeys(manager.block_pool ...)`），说明混合模型（full attn + sliding window / Mamba）可能**存在多个 BlockPool**，block_id 只在 pool 内唯一。`free_blocks` 已支持跨 pool 委托（`block_pool.py:770-800` 的 `other_pools`），但我们仍按 pool 建键以免账目混淆。

**为什么需要 `pin_count`（而不是"一会话一条"）**：跨会话共享的系统提示块（同一 system prompt / 工具 schema）会被多个会话同时 pin；同一会话的旧生成与新生成也可能短暂共存。计数是唯一能保证"每个 +1 都有主"的写法。

**为什么不存 `block_ids: set[int]` 而存有序 list**：释放必须 `reversed(blocks)`（`single_type_kv_cache_manager.py:573-580`：尾块先出，LRU 语义），顺序即语义，不能丢。

### 4.2 refcount 语义（唯一权威表述）

```
对任一 block b：
  ref_cnt(b) = [被活跃请求持有] + [被 N 个 pin 生成持有, N=pin_count] + [b.is_null ? 不记账 : 0]

pin(gen, blocks):
  对每个 b: 断言 b.pool is not None and b.ref_cnt >= 1
            pin_count[b] += 1; 记账 n_bytes += page_size_bytes(b.group)
  不调用 touch / free —— ref 是"取消归还"得来的，不是"新加"的

release(gen):
  对每个 b: 断言 b.ref_cnt >= 1 and b in blocks
            pin_count[b] -= 1
            if pin_count[b] == 0: 待释放列表.append(b)   # 保持 reversed 顺序
  对待释放列表 free_blocks(reversed(...))      # 一次批量调用，保持 LRU 位次
  gen 从 generations/by_session 摘除（幂等：重复 release 直接 return）
```

**防重复释放**四道闸：

1. **所有权唯一**：block 从 `pop_blocks_for_free` 出来就只归 ledger；manager 侧已无 bookkeeping。
2. **生成幂等**：`release` 先查 `generations.pop(gen_id, None)`，None 即返回。
3. **断言**：`ref_cnt >= 1`；`b in blocks` 双向校验（debug 模式把 block 的 `_ttl_owner_gen` 打上影子标记，release 时比对）。
4. **不变量巡检**（`KV_TTL_ASSERT=1`，每步末）：`Σ ref_cnt(所有 block) == len(所有请求的 block) + Σ pin_count + 1(null)`；`free_queue.num_free_blocks + 全部 ref>0 的块数 == num_gpu_blocks - 1`。

### 4.3 与 `deferred_frees` 的合流

`defer_block_free` 只在"async/PP 多 in-flight batch + KV consumer connector"时置位（`scheduler.py:157-163`），S2 既已禁用 connector，正常情况下为 False。但仍要写对：

- pin 时记录 `fence = sched_step_seq`（与 `_free_request_blocks` 现有行为一致）。
- 释放时若 `fence > processed_step_seq` → 走 `deferred_frees`；为保证 `_drain_deferred_frees` 的**单调**前提（`scheduler.py:2632-2645` 遇到第一个未到的 fence 就 break），入队 fence 取 `max(fence, current sched_step_seq)`。宁可晚一步归还，也不打破单调性。

---

## 5. 与 prefix cache 的关系

### 5.1 pin 的块**仍然可以命中**（这是设计的关键，也是它可行的原因）

| 环节 | 行为 |
|---|---|
| 命中查找 | `find_longest_cache_hit` → `BlockPool.get_cached_block`（`block_pool.py:204`）查 `cached_block_hash_to_block`。pin **从不动这个字典**，也不 `reset_hash()`。 |
| 命中后引用 | `single_type_kv_cache_manager.py:302` `block_pool.touch(new_computed_blocks)`：`ref_cnt == 0` 才从 free queue 摘除；pin 的块 ref≥1、本来就不在队列里，于是只 `ref_cnt += 1`。 |
| 命中概率 | pin 的块不在 free queue → `get_new_blocks` 拿不到它 → `_maybe_evict_cached_block` 不会跑 → **哈希不会被删**。因此在 TTL 内是**确定性命中**（前提：同 pool、同 group、前缀哈希一致，即 `cache_salt`/LoRA/多模态位置不变）。 |
| 释放后 | `free_blocks` 把它追加到 free queue **尾部**（有 hash → `blocks_to_evict_last`，`block_pool.py:770-800`），行为与"没 pin 过的普通 APC 块"完全相同 → **降级平滑**，不会出现"pin 一停就雪崩"。 |
| 写保护 | `is_block_writable` 要求 `ref_cnt == 1 and block_hash is None`（`block_pool.py:766`）。pin 块有 hash 且 ref≥1 → 永不可写 → 回访请求扩展该块时走 CoW 拷贝（`take_kv_cache_block_copies`），语义与普通共享前缀一致。 |

### 5.2 避免"重复引用"的三条规则

1. **一个生成一份 ref**：新旧生成共存时 `pin_count` 累加，释放按生成各减一（§4.2）。
2. **同一会话只保留最新生成**：新一轮 `pin` 建好后，旧生成标记 `superseded_by`，在**本步末**释放（§3.3 H2）。不做"同块合并去重"，因为合并需要重新推导"谁还欠一个 ref"，出错就是泄漏。
3. **跨会话共享块不要去重成一个 ref**：共享块被两个会话各 pin 一份（`pin_count=2`）完全正确，去重反而会在一个会话结束时把另一个会话的命中搞没。

### 5.3 不要 pin 的块

- `block_hash is None` 的尾块（未凑满 / 未被 `cache_blocks` 提交）→ 下一轮**不可能命中**，纯占位。
- `is_null` 的占位块（滑动窗口/Mamba 跳块）→ `free_blocks` 对它不计账（`block_pool.py:770-800` 里 `not block.is_null` 分支），pin 会让账目错位。
- 已 `skip_reading_prefix_cache`（prompt logprobs / pooling 全池化）的请求产物 → 语义上不保证可复用。

**一个必须提前说清的精度**：最后一步采样出的 token 所在的块，其 `cache_blocks` 从未再跑过（每步只在 `allocate_slots` 里提交到 `min(total_computed+new, request.num_tokens)`），所以**末尾 ≤1 个块永远不在哈希表里**。因此 pin 的真实保证是"命中到最后一个**满**块"，回访时仍要重算 ≤ `block_size` 个 token（block=64 时 ≤64 token ≈ 2 ms 级）。G1 的"回访首块命中率"指标不要按 token 级完美命中来设阈值。

---

## 6. 策略：TTL = f(tool_wait, recompute_cost, queue_pressure)

### 6.1 tool_wait 的估计（三级，从粗到细）

1. **客户端显式提示（最准，零改内核）**：把等待时长编码进 `X-Session-ID`，例如 `s-7f3a2c|w=4000`。调度器侧解析 `w=`（毫秒）作为 `hint_ms`。这是不改 serving/protocol 的唯一"带内"通道（`session_id` 本身是自由字符串），但**需要 harness 真的发出这个头**——`bench/**` 冻结，所以只有 §7.2 路径 B 才拿得到。
2. **服务端观测（无客户端配合，S2/S3 的默认路径）**：`SessionState.gap_hist` 记录同一 `session_key` 相邻两轮 `arrival_time` 之间的间隔（从上一轮 `last_finish_ts` 到本轮 `request.arrival_time`），取中位数作为 `est_tool_wait_ms`；样本 < 2 时回落到全局分位数。注意这条量的是"从上一轮结束到本轮到达"的间隔，其中**包含**上一轮自身的 decode 时间，因此对 2/4/8 s 的工具等待是**上偏**估计（偏保守，方向安全）。
3. **全局先验**：启动时用 `--kv-ttl-tool-wait-prior-ms`（默认 4000，与现有 trace 的 2/4/8 s 中位一致），冷启动时使用。

### 6.2 合成公式

```
est_wait       = clamp(hint_ms or p50(gap_hist) or prior_ms, 200, 600_000)
recompute_cost = est_prefill_ms(req.num_tokens)        # 现标定：0.136 ms/token（558ms/4K，并发8）
ttl_value      = min(mult  × est_wait,                 # mult 默认 1.5：容忍"回来晚 50%"
                     alpha × recompute_cost,           # alpha 默认 3.0：最多等 3 倍重算时间
                     max_ms = 30_000)
ttl            = clamp(ttl_value, min_ms = 500, max_ms = 30_000)
ttl            = ttl × pressure_scale(queue_pressure)  # 三档，见 §6.3
ttl            = ttl × jitter(0.9 + 0.2·rand)           # 防止同批到期，见 §9.4
```

`mult` 的经济含义：`mult=1.5` 意味着"只要回访概率 > 1/1.5 ≈ 67%，pin 的期望收益为正"（在机会成本可忽略时）。另一条硬边界 `ttl ≤ alpha × recompute_cost`（`alpha` 默认 3.0，可配）表达"最多用 3 倍重算时间去等一次可能的重算"。两个数字**必须靠 S1 的 trace 回放标定**，不能拍。

### 6.3 压力调制与释放顺序

`queue_pressure = 1 - free_blocks / (num_blocks - 1)`（等价 `block_pool.get_usage()`）。

| 区间 | 动作 |
|---|---|
| `< 0.70` | 全量 TTL |
| `0.70 ~ 0.85` | `pressure_scale = 0.5`（新 pin 减半），并主动释放 `expire_at` 最早的一半 |
| `> 0.85` 或 `free_blocks < reserve` | **不再新建 pin**；`allocate_slots` 返回 None 时（H3）按顺序放：① 已过期 → ② `superseded` → ③ `est_wait` 已过（早该回来却没回，说明判断错了）→ ④ `n_bytes` 最大的（省块最多）→ ⑤ `expire_at` 最早的 |
| 仍不足 | 交回原生 FCFS 抢占（不干预） |

**释放优先级的设计理由**：③ 优先于 ⑤ —— "预测失效的 pin"是最该先牺牲的（它证明模型错了），比"还差 200ms 到期的 pin"更没希望；④ 在"块数"维度上最快恢复可调度性。

### 6.4 上限（四道，全部硬约束）

| 上限 | 参数 | 默认 | 说明 |
|---|---|---|---|
| 字节上限 | `--kv-ttl-max-gb` | 4.0 | 或 `--kv-ttl-max-frac`（默认 0.10 × KV pool 字节），二者取小 |
| 生成数上限 | `--kv-ttl-max-sessions` | 256 | 限制元数据与扫描成本；超出按 `expire_at` 淘汰最旧 |
| 单会话字节上限 | `--kv-ttl-max-session-gb` | 2.0 | 防单条 30K 上下文把预算吃光 |
| 保留空闲 | `--kv-ttl-reserve-blocks` | `max(32, 2% × num_blocks)` 与 `--watermark` 取大 | 与 `watermark_blocks`（`kv_cache_manager.py:500-509`）联动，避免"pin 把准入水位吃掉"导致空转 |

---

## 7. 接口

### 7.1 约束：`engine/middleware/policy.py` 是只读区

`policy.py` 头部明确"三类方法不得修改本文件"，且 `validate()` 是白名单式的。因此**不在 policy dataclass 里加字段**，改用已有的 `extra_args: List[str]` + 环境变量两条通道：

```json
// configs/engine/agent_tool_ttl.json  （新增文件，属于可改区）
{
  "block_size": 64, "max_num_seqs": 16, "max_num_batched_tokens": 8192,
  "enable_prefix_caching": true, "max_model_len": 32768, "gpu_memory_utilization": 0.85,
  "extra_args": [
    "--scheduler-cls", "engine.middleware.ttl_pinning.scheduler.TTLPinningScheduler"
  ]
}
```

TTL 参数走环境变量（**理由**：`--kv-ttl-*` 在 0.30 的 argparse 里不存在，传了会直接启动失败；S5 的 fork 才补正式 CLI）：

| 环境变量 | 默认 | 对应 CLI（fork 后） |
|---|---|---|
| `ZGCA_KV_TTL_MS` | `0`（关） | `--kv-ttl-ms` |
| `ZGCA_KV_TTL_MAX_GB` | `4.0` | `--kv-ttl-max-gb` |
| `ZGCA_KV_TTL_MAX_FRAC` | `0.10` | `--kv-ttl-max-frac` |
| `ZGCA_KV_TTL_TOOL_WAIT_MULT` | `1.5` | `--kv-ttl-tool-wait-multiplier` |
| `ZGCA_KV_TTL_ALPHA` | `3.0` | `--kv-ttl-alpha`（TTL ≤ α × 重算时间） |
| `ZGCA_KV_TTL_JITTER` | `0.2` | `--kv-ttl-jitter`（±10%，防同批到期） |
| `ZGCA_KV_TTL_MIN_MS` / `MAX_MS` | `500` / `30000` | `--kv-ttl-min-ms` / `--kv-ttl-max-ms` |
| `ZGCA_KV_TTL_MIN_TOKENS` | `1024` | `--kv-ttl-min-tokens` |
| `ZGCA_KV_TTL_SESSION_PREFIX_TOKENS` | `2048` | `--kv-ttl-session-prefix-tokens`（深度匹配的扫描上限，见 §7.2） |
| `ZGCA_KV_TTL_MAX_SESSIONS` | `256` | `--kv-ttl-max-sessions` |
| `ZGCA_KV_TTL_PRESSURE_HIGH` | `0.85` | `--kv-ttl-pressure-high` |
| `ZGCA_KV_TTL_TOOL_WAIT_PRIOR_MS` | `4000` | `--kv-ttl-tool-wait-prior-ms` |
| `ZGCA_KV_TTL_ASSERT` | `0` | 仅测试开不变量巡检 |
| `ZGCA_KV_TTL_CONFIG` | 空 | 指向 JSON，一次性覆盖全部（便于扫参） |

两个前置条件（都无需改 `launch.py` 本体）：

1. **`PYTHONPATH`**：`resolve_obj_by_qualname` 要在 vLLM 进程里 `import engine.middleware.ttl_pinning.scheduler`，因此启动前 `export PYTHONPATH=<repo 根>`（`launch.py` 的 `env = dict(os.environ)` 会天然透传）。
2. **`ZGCA_KV_TTL_*`**：同上，环境变量天然透传 ✅。

`policy.to_cli_args()` 会把 `extra_args` 原样拼到 argv 末尾，`--scheduler-cls` 因此生效，`policy.py` 一行不动。

### 7.2 session 从哪里来（**这是本设计最关键的落地约束**）

`bench/**` 属于**冻结区**（`bench/guards/whitelist.py`：`ALLOWED_PREFIXES = ("engine/middleware/", "configs/engine/")`），所以"在 adapter 里加 `X-Session-ID`"在"三类方法"的合规范围内**做不到**。三条可行路径，按推荐顺序：

**路径 A（默认，零改动）：内容派生的 session_key（哈希索引 + 深度匹配）**

维护一张 `session_index: dict[BlockHash, session_key]`：建 pin 时把该生成**所有块**的 `block_hash` 都登记进去；回访时用**本请求自己的 `block_hashes` 从最深往最浅扫**，第一个命中的哈希所属的 key 就是它的会话。

```
resolve_key(request):
    if request.session_id:                       return ("header", session_id, strong)
    for h in reversed(request.block_hashes[:K]): # K 默认 = ceil(2048 / hash_block_size)
        if h in session_index:                   return ("content", session_index[h], match_depth(h))
    return ("content", request.block_hashes[-1], weak)   # 首次出现：自成一户
```

- **为什么不是 `block_hashes[0]` 当 key**：哈希按 `hash_block_size` 粒度沿全前缀链式计算（`kv_cache_utils.py:812-869`），`hash_block_size` 可能小于调度 `block_size`。若 hbs=16，`block_hashes[0]` 只覆盖前 16 token —— **所有共用同一条 system prompt 的会话会全部撞成一个 key**。
- **为什么不用"固定深度 K 的哈希"当 key**（本稿前版本的错误）：首轮 prompt 若短于 K 个块，`block_hashes[K-1]` 不存在，退化成"最后一个可用哈希"，会话一长 key 就变了 → 旧 pin 永不被 supersede、间隔统计被劈成两段。**索引 + 深度匹配对"会话任意增长"都稳定**：第 1 轮 pin 的块哈希全部留在索引里，第 2/3 轮总能以最深的共享块反查到同一个 key。
- **首次出现（索引里查不到）**：`key = 本请求最深块哈希`，自成一户，置信度 `weak`。
- **弱置信度的处置**（这是把"碰撞"变成"可控损失"的关键）：`weak` 的 key 不做间隔学习、`mult` 固定 1.0、单会话字节上限折半 —— 即使两个会话被误并，损失的上界是"一个 TTFT 的 pin 预算"，而不是"错把 A 的显存记在 B 头上"。
- 完全不需要客户端配合、不需要改 bench、不需要改 serving —— `Request.block_hashes` 在 `request.py:219` 已就绪，由 `EngineCore` 在 `enable_prefix_caching` 时注入 hasher（`v1/engine/core.py:231`）。
- 索引成本：条目数 ≈ pin 的块数（4 GiB cap / 9 MiB ≈ 450 条），释放时按生成摘除，无泄漏路径。
- 代价：会话 fork 出两条分支时会被并成一个 key（`pin_count` 与释放仍然正确，只是预算归属合并）。S2 接受。

**路径 B（有 header 时，原生增强）：`X-Session-ID`**

vLLM 0.30 原生支持（`entrypoints/generate/base/serving.py:46`，`Request.session_id`），且 completion/chat 两条 API 都有（`entrypoints/openai/completion/protocol.py:152`）。可直接带 `w=<wait_ms>` 作为工具等待 hint（`s-7f3a2c|w=4000`）。

要让 harness 发出该头，只有两种合规方式：

1. **`engine/middleware/` 内起一个本地转发代理**（可改区）：监听 `port+1`，从请求体/连接元数据推出 session 并注入头，再转发到 vLLM；harness 的 `--url` 指向代理。**代价 = 一次 HTTP 转发**，必须按仓库既有的插桩开销口径（`docs/exp_20261108_instrument_overhead.md`：时延 ≤2%）先测代理自身的开销，并做 A/B（代理 vs 直连）。
2. **由评测 owner 一次性改 adapter**（不属于三类方法，属于 harness 维护动作），改动极小：`headers={"Content-Type": ..., "X-Session-ID": req.arrival.session}`（trace 里已有 `arrival.session`）。这条最干净，但需要 owner 配合，且会让 `configs/freeze_manifest.json` 失效（需重新 build manifest 并记档）。

**路径 C（最差）：把 session 编进 `prompt`** —— 会改变 prompt token，直接污染 KV 复用与评分，**禁止**。

**不要**用 `priority` / `cache_salt` 传 hint：前者与 `--scheduling-policy priority` 冲突，后者参与哈希计算会**打碎前缀复用**（自伤）。

> 建议：S2/S3 全部按路径 A 实现并度量（这样结论对"三类方法公平性"是无争议的）；路径 B 只在 S4 作为"上界对照"跑一次，回答"如果客户端能告诉引擎等待时长，收益还能多多少"。

### 7.3 观测接口（三级，按投入递增）

1. **S2（无内核改动）**：`_log_ttl_stats()` 每 5 s 或每 200 步打一行 `pins=… bytes=… hits=… misses=… expired=… evicted_pressure=… preemptions=…`；同时把上述计数写进 `SchedulerStats` **之外**的独立 logger，保证 `/metrics` 口径不变（避免污染现有对比基线）。
2. **S2+**：把 pin 块登记进 `--kv-cache-metrics` 的 `KVCacheMetricsCollector`（`kv_cache_metrics.py`，已有 `on_block_allocated / on_block_accessed / on_block_evicted`，单块层面还有 `BlockMetricsState.get_reuse_gaps_seconds()`）→ **可以直接从引擎侧统计"pin 块被复用间隔"与"被驱逐时机"**，无需自己埋点。这是 0.30 送的观测捷径。
3. **S5（fork）**：给 `SchedulerStats` 加 `kv_ttl_pinned_bytes / kv_ttl_hit_rate / kv_ttl_evicted_total`，并在 `stat_loggers` 里出 Prometheus 指标。

---

## 8. 正确性、测试与故障注入

### 8.1 测试分层（先不碰 GPU）

| 层 | 内容 | 判据 |
|---|---|---|
| T1 单元（纯 CPU，真 `BlockPool`） | pin/release 的 ref 账目；`pin_count` 多主；幂等 release；reversed 顺序；partial/null 过滤 | §4.2 三条不变量 + 随机 10 万次 pin/release fuzz 后账目为 0 |
| T2 单元（真 `KVCacheManager`，假 config） | `pop_blocks_for_free` → pin → 模拟下一轮 `get_computed_blocks` 命中 → 再次 pin，验证 ref 序列为 1→2→1→2 | 命中数与 `num_new_computed_tokens` 符合预期 |
| T3 时序（假时钟） | TTL 到期、`updates` 乱序、`expire_heap` 脏条目、`max_sessions` 淘汰 | 无悬挂 gen；`pinned_bytes` 单调收敛 |
| T4 内建集成（真 `Scheduler` 对象，假 executor） | **不启服务、不用 GPU**：照搬 vLLM 自带 `tests/v1/core/test_scheduler.py` 的构造方式，手搓 `VllmConfig`/`KVCacheConfig` 后**只实例化 `TTLPinningScheduler`**，直接调 `add_request` / `finish_requests` / `_preempt_request` | 同一条 `_free_request_blocks` 在 `finish` 与 `preempt` 两条路径行为不同（断言 pin 只在 finish 发生、preempt 后 ref 归零） |
| T5 端到端（本仓库 harness） | 8/16 并发 × 20 会话 × 3 轮，`no-warmup-trace`，A/B（TTL=0 vs TTL=8000） | §10 的 G1–G6 |

T4 是这段设计里最容易被忽略但价值最高的一层：**它能证明"抢占路径不会误 pin"**，而那正是最容易写出泄漏的地方。

### 8.2 故障注入清单

| 故障 | 注入方式 | 期望行为 |
|---|---|---|
| 同一 session 并发两请求 | trace 里造重 | 旧 gen 在步末释放；`pin_count` 正确；日志告警 `duplicate_session` |
| session_id 超长/含控制字符 | 直接构造 | 截断到 128 B 并哈希；不参与任何格式化输出 |
| 客户端断连 / 中止 | `finish_requests(..., FINISHED_ABORTED)` | **不 pin**（§3.2） |
| `reset_prefix_cache(reset_running_requests=True)` | 调 `/reset_prefix_cache` | H4 先释放全部 pin → 返回 True；**这是最容易漏的用例** |
| `reset_prefix_cache` 与 pin 并发 | 在 pin 存续期调用 | 同上，且释放后 `cached_block_hash_to_block` 被清空，pin 记录必须一并清掉（否则下次 release 断言失败） |
| sleep / pause_generation / 权重重载 | `engine.sleep(level=1)`、`pause_generation(clear_cache=True)` | 经 H4 先释放 pin → reset 成功；随后 block 池被清空，registry 必须为空 |
| `finish_requests(None, FINISHED_ABORTED)`（pause abort 模式） | `sleep(level=1)` 内部会先 abort 全部请求 | **不 pin**（§3.2 结束语义），断言 pin 数为 0 |
| 引擎长期空闲 | 停发请求 60 s | pin 在空闲期**不会**被释放（无 step），见 §9.7；断言不会因此泄漏（下一次 step 内清掉） |
| 时钟 | 用 `time.monotonic()`；测试里调快 | 不出现负 TTL / 永久 pin |
| 显存压力 | `gpu_memory_utilization` 压到 0.6 使池变小 | 压力释放生效，`pins_evicted_pressure > 0`，`num_preemptions` 增幅 ≤ 5% |
| 异常路径 | 在 `pin()` 中途抛异常（注入） | 已入账部分回滚（`try/except` 里逆向 release），绝不半账 |

### 8.3 block 泄漏检测（必须内置，否则不可信）

三层：

1. **计数不变量**（每步末，`ZGCA_KV_TTL_ASSERT=1`）：见 §4.2 第 4 条。
2. **幽灵 pin 扫描**（每 N 步）：`generation.expire_at < now - grace(60s)` 却仍在账上 → 计 `stale_pin` 并强制释放 + WARN。
3. **离线对账**：跑完一轮后，`pins_created - pins_expired - pins_evicted_pressure - pins_superseded - pins_aborted == pinned_blocks`，任何非 0 差额直接判失败（写进 harness 的断言，不是靠肉眼看日志）。

### 8.4 OOM 回退

- **不会 CUDA OOM**：KV pool 在启动 profiling 时定容（`cache_config.num_gpu_blocks`），pin 只是"不归还"，不 `torch.empty`。写清楚这点，避免评审被"pin 会不会 OOM"带偏。
- **会有"假 OOM"**：`allocate_slots` 返回 None → 抢占 → 重算 → 尾延迟尖刺。回退链：
  `pressure release（H3）→ 原生抢占 → （若仍失败）` 触发熔断：`--kv-ttl-fuse`（默认开）在连续 K=3 次"释放后仍不足"时把 `kv_ttl_ms` 临时置 0 持续 30 s，并把事件计数暴露出去。
- **单请求级**：`full_sequence_must_fit`（`kv_cache_manager.py:510-533`，由 `--scheduler-reserve-full-isl` 控制）仍然生效，长请求的准入判断不受 pin 影响（它看的是 `get_num_free_blocks()`，pin 已如实减少空闲，语义正确）。

---

## 9. 风险

### 9.1 【最高】`reset_prefix_cache` 与 pin 冲突

`block_pool.py:821` 要求 `num_used_blocks == 1`（只有 null）。pin 的块都算 used → 直接返回 False。后果：**权重更新、benchmark 的"清缓存重跑"、RLHF 全流程失败**。本仓库的对比实验就依赖清缓存（"所有对比必须固定缓存状态"）。
**处置**：H4 重写入口先释放全部 pin；并把"pin 数为 0 时 reset 必须成功"写成单测（T1）。

**同一条风险还有三个隐蔽触发点**（都经 `reset_prefix_cache`，`core.py:819-867`）：`pause_generation(clear_cache=True)`、`EngineCore.sleep(level≥1)`、权重重载。它们在生产里比手工调 `/reset_prefix_cache` 更常见，且失败表现为"整个 pause 流程抛 500"，不会有人立刻联想到 TTL pin。**必须在 S3 之前把这三条路径各跑一遍**。

### 9.2 【高】`--scheduler-cls` 会关掉 async scheduling

`config/scheduler.py:222-229` 的 warning：传**非 AsyncScheduler** 的类会看到性能退化。当前基线**没有**加 `--async-scheduling`（`configs/engine/baseline_agent_tool.json` 无该字段，`async_scheduling` 默认 None→False），所以 `TTLPinningScheduler(Scheduler)` 是**行为等价**的。
**处置**：同时提供 `TTLPinningAsyncScheduler(AsyncScheduler)`；启动时打印一行 `scheduler_cls / async_scheduling / pin enabled` 的自检日志；A/B 必须先跑"空插件 vs 不开插件"确认 ≤0.3% 差异，否则测出来的不是 TTL 的收益。

### 9.3 公平性与抢占

pin 块对调度策略不可见：新来的交互请求可能触发抢占（`_preempt_request` → 重算），而"被 pin 的 1.6 GiB 正躺着等一个可能不回来的会话"。这是**最本质的公平性风险**。
**处置**：字节上限 + `reserve_blocks` + H3 优先放 pin 再抢占；把 `num_preemptions`、`e2e p99` 作为门禁（§10），任何一个恶化超阈值即回滚。

### 9.4 显存碎片

pin 的是整块（block 粒度），不产生字节级碎片；但会让空闲块**在时间上成簇**（一批 pin 同时到期 → 一批块同时入队尾部）。影响是 `get_new_blocks` 的分配序而不是容量。
**处置**：释放时保持 `reversed` + 尾部入队（与原生一致）；TTL 加 ±10% 抖动（`jitter = 0.9 + 0.2*rand`）避免同批到期。抖动是设计的一部分，不是可选优化。

### 9.5 与 offload / P/D 的交互

- `--kv-offloading-size` / `--kv-transfer-config` 走 `KVConnector`，其 `request_finished` 通过 `delay_free_blocks` 自己管理块的生命周期（`scheduler.py:2561-2588`）。
- **S2 硬互斥**：`connector is not None` 时不 pin（§3.2）。理由：offload 的语义是"把块换到 CPU"，与"留在 GPU 等回访"直接冲突；P/D 的 prefill 节点更不该 pin（它的产物本该发给 decode 节点）。
- **fork 之后（S5+）才考虑协同**：offload 场景下"pin 在 host tier"其实更划算（DRAM 便宜），那是另一套设计（把 TTL 交给 offloading connector 的 host 池），不在本文范围。**明确写进报告，避免被理解成"我们支持 offload 下的 TTL"**。

### 9.6 其他

| 风险 | 处置 |
|---|---|
| 会话亲和/多副本：DP 下 `X-data-parallel-rank` 把请求分到别的 rank → pin 无效 | S2 单副本；多副本要求网关 sticky（`X-Session-ID` 哈希路由），否则只在日志里记 `pin_miss_other_rank` |
| session_id 被滥用做显存 DoS | 上限 + 单会话字节上限 + 建 pin 速率限制（如 ≤200/s） |
| 元数据开销 | `max_sessions=256`、`gap_hist` 定长 8、`expire_heap` 惰性清理；目标 S3/S4 实测调度步 p99 增量 ≤ 20 µs |
| 采样口径污染 | pin 命中会抬高 `prefix_cache_stats` 命中率，**必须同时报"回访首块命中率"**，否则和现有 99.3% 基线不可比 |
| 与 `--watermark` 双水位打架 | §6.4 指定 `reserve_blocks = max(32, 2%, watermark_blocks)` |
| H3 的实例级包装（"魔法"处） | 只在 `Scheduler.__init__` 内替换**本实例**的 `allocate_slots`，不碰类；上游若改签名/加参数，包装壳会因 `*args, **kwargs` 透传而静默适配，因此**必须在 T1 里加"上游签名冒烟"用例**；可用 `ZGCA_KV_TTL_PRESSURE_WRAP=0` 完全关闭做对照，确认它没有偷偷改变基线性状 |
| 版本漂移 | 本文所有行号锚定 `0.30.0+cu129`；fork/升级前用 `scripts` 级别的 anchor 检查（`grep -n "_free_request_blocks"`）确认没被改名，改名即视为不兼容并重新评估 |

### 9.7 TTL 是"惰性"的（必须写进文档）

到期判定发生在 **scheduler step** 里；引擎空转时 `has_requests()`（`scheduler.py:2671`）为 False，loop 不 step，pin 会**超期驻留**。
- 可选修法：重写 `has_requests()`，`pins and now >= min(expire_at)` 时返回 True，让 loop 醒来做一次清理（代价：空转期按 step 频率空跑，需实测 CPU 占用）。
- S2 默认**不做**（空转无压力，留着不影响正确性），但必须在报告里写明，否则"TTL 到点必释放"会被当成事实错误。

---

## 10. 分阶段实现计划

| 阶段 | 交付 | 门禁（不过则停） |
|---|---|---|
| **S0 测量（1 天，无代码）** | 用现有 trace 回放 + 日志，量化**回访首块 miss 率**、`num_preemptions`、`kv_cache_usage` 曲线，在 8/16/24 并发 × 12K/16K/24K 上下文下取 9 个点 | miss 率 < 2% → **不做**，出结论报告；≥5% 才进 S1 |
| **S1 离线标定（1 天）** | 用 §6.2 公式在 trace 上算 `mult / alpha / cap` 的可行域；产出"每 GB·s 换多少 ms p95"的曲线 | 最优 cap 若 > 20% KV pool → 说明负载不适合 pin，停 |
| **S2 插件 + 单测（2–3 天，仍不上 GPU 服务）** | `engine/middleware/ttl_pinning/` 包（scheduler 子类 + ledger + 压力包装）；T1–T4 全绿；`reset_prefix_cache` 用例通过 | 三条不变量 fuzz 10 万次零差额 |
| **S3 小流量真机（半天）** | 1×A100、`max_num_seqs=8`、20 会话 × 3 轮、TTL=8000、cap=2 GB；A/B：空插件 / pin | 见下方 G1–G6 |
| **S4 加量（1 天）** | cap=10% pool、并发 16、30 min soak、开 `ZGCA_KV_TTL_ASSERT=1` | 零断言失败、零 stale pin |
| **S5（可选，fork）** | 补 `--kv-ttl-*` CLI、`SchedulerStats` 指标、`X-VLLM-TTL-Ms` 头（3 行 serving 补丁）、offload 参考实现 | 由 S3/S4 结果决定是否值得动 fork（`engine/runtime/vllm_pin.json` 的 fork 计划） |

**S3 门禁指标（A/B，同一预热策略、同一 trace、3 轮中位）**

| # | 指标 | 阈值 |
|---|---|---|
| G1 | 回访首块命中率 | 提升 ≥ 30% 相对值（绝对值 ≥ 5pp），否则无意义 |
| G2 | TTFT p95 | 不恶化；改善 ≥ 5% 为佳 |
| G3 | E2E p99 | 恶化 ≤ 2% |
| G4 | `num_preemptions` | 增幅 ≤ 5% |
| G5 | 请求吞吐 | 恶化 ≤ 1% |
| G6 | pin 峰值字节 | ≤ cap × 1.0（含抖动），且不触发 fuse |

---

## 11. 被否决的替代方案（记录理由，避免重复讨论）

| 方案 | 为什么否决 |
|---|---|
| **用 `resumable` 流式会话原生长保** | 它 = **无限 TTL + 无上限 + 无压力释放**：`_handle_stopped_request`（L2329）在 `WAITING_FOR_STREAMING_REQ` 期间不释放块。20 会话 × 12K = 34 GiB，必炸。但它是本设计的**上限参照**：TTL pin 就是"给 resumable 加一个有界 TTL 和压力阀"。另外它要求客户端以流式方式续写同一请求，与"每轮一个独立 chat completion"的 agent 框架不兼容。 |
| **KVConnector + `delay_free_blocks=True`** | 语义上是"延迟释放"，但需要实现完整 connector（scheduler + worker 两侧）、且 `delay_free_blocks` 的释放由 connector 回调驱动，没有 TTL 概念；更要紧的是它会**打开 offload/P-D 整条链路**，把变量从 1 个变成 5 个。 |
| **`block_pool.unpin_blocks(blocks, on_reuse)`** | 它做的是"释放 ref 但仍可读，直到被复用"（`block_pool.py:705`）——是 **Hisparse host spill 用的写回缓存语义**，块会立刻成为可分配候选，**不提供任何保护**，与"pin 住别动"正相反。 |
| **直接 `touch()` 加 ref 当 pin** | 需要先 `free` 再 `touch`，多一次 free-queue 往返、打乱 LRU 位次，且中间窗口内块可被 `get_new_blocks` 拿走并 `_maybe_evict_cached_block` 删哈希（单线程下窗口为 0，但依赖"没人插入代码"这一隐含前提）。"不归还"更强且更简单。 |
| **只调 `--watermark`** | 水位只影响准入，不让"特定的块"活下来；它保护的是"平均空闲"，不是"某会话的前缀"。二者互补：watermark 是全局水位，pin 是定向保留。 |
| **改 `policy.py` 加字段** | 该文件是只读区（文档明示），且改它会让三类方法的对比失去可比性。走 `extra_args` + env。 |
| **在 serving 层加 `X-VLLM-TTL-Ms`** | 需要改 `entrypoints/`（不属于中间层白名单）；S5 fork 阶段再做，S2 先用 `session_id` 内嵌 hint 或内容派生 key 达成同一目的。 |
| **改 `bench/adapters/*` 注入 `X-Session-ID`** | `bench/**` 在 `bench/guards/whitelist.py` 里是冻结区，三类方法的提交会被 `check_paths()` 拒绝。只能由评测 owner 一次性改（并重建 `configs/freeze_manifest.json`），或走 §7.2 路径 A（不需要头）。 |
| **把 session 编进 prompt** | 改变 token 序列 → 前缀哈希变化 → 直接破坏被优化的对象本身，且污染评分口径。禁止。 |

---

## 12. 交付物与本文的边界

- 本文只到设计。落地物（S2 起）：
  - `engine/middleware/ttl_pinning/`（新目录，可改区）：`scheduler.py`（两个子类）、`ledger.py`、`policy.py`（纯函数）、`config.py`
  - `configs/engine/agent_tool_ttl.json`
  - `engine/middleware/ttl_pinning/tests/test_ledger.py`、`test_scheduler_paths.py`（T1–T4）——**测试也必须放可改区**，`bench/**` 是冻结区
  - `reports/ttl_pinning_s0_measure_*.md`（S0 结论，**先于代码**）
- 明确**不做**：offload / P-D 下的 TTL、跨副本亲和、hint 头（S5 前不做）、任何有损 KV（fp8 与本设计正交，同时开会污染归因）。
