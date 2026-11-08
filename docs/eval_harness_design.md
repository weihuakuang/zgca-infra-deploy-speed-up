# 评测入口、适配器与插桩层接口设计

> 输入：`模型部署中间层优化基准_研究实施计划.docx`（2026-11-01）。本文只做「能直接写代码」的接口落点，不重复计划论证。
> 硬约束（全文生效）：三类方法只经 Adapter 进入同一入口；**计时与统计只由插桩层产生**；前 6 类优化无损（贪心逐 token 一致）；不改权重、采样设置、评测入口、测试数据；三组共用起点代码与硬件。
> 本周目标：LLM 方向用 vLLM 跑通 Qwen3-8B + 两类负载基线。文中 `【首周】`/`【下周】` 标记决定当下是否实现。

---

## 1. 模块边界与目录结构

单向数据流，禁止反向依赖（`scoring` 不 import `adapters`，`instrument` 不 import `engine` 业务代码）：

```text
统一数据(records) → 评测入口(entry) → 适配器(adapters) → 推理引擎(engine + 白名单中间层)
                                                          ↓ 只读事件
                                                       插桩(instrument) → 统一结果(records) → 评分(scoring)
```

```text
bench/
  records/     # 统一数据/结果 dataclass + JSON Schema + 中英键名映射；唯一 schema 权威
  data/        # trace 转换、字节哈希、精确前缀预计算、参考输出 store、dev/test 划分
  entry/       # ReplayScheduler、工具等待注入、依赖 DAG、运行编排（run_id/冻结校验）
  adapters/    # Adapter ABC + vllm_async（首选）+ vllm_offline（快速基线）+ fake（自测）
  engine/      # 起点代码（vLLM 分支）；唯一可修改区在 engine/middleware/**
  instrument/  # 只读插桩：事件环形缓冲、采样线程、聚合、ResultBuilder（唯一写 result 时序的地方）
  scoring/     # 无损校验、失败归因汇总、P50/P99、几何平均、配对自助法
  guards/      # freeze_manifest 校验、白名单 diff 校验、故障注入器
  configs/     # taskspec(llm/vlm/vla).yaml、replay.yaml、whitelist.yaml
  scripts/     # convert / replay / baseline / selftest / report 五个 CLI
  tests/
docs/
```

| 模块 | 一句话职责 | 首周最小实现 |
|---|---|---|
| `records` | 定义 RequestRecord / ResultRecord / FailureReason 与 JSON Schema，收发只走这层 | `【首周】` 请求与结果两套 schema + 中英映射 |
| `data` | 把 ShareGPT/BurstGPT/Mooncake/τ-bench 转成统一请求，并预计算精确前缀与字节哈希 | `【首周】` ShareGPT+BurstGPT 到达时间；τ-bench 工具轨迹合成 1 条会话链 |
| `entry` | 按到达时间回放、注入工具等待、维持会话依赖、产出 run_id | `【首周】` 1 万条 P99 ≤ 1 ms 的回放闭环 |
| `adapters` | 把统一请求翻译成引擎调用，把引擎事件翻译回统一事件 | `【首周】` vllm_async 一个真适配器 + fake 适配器（自测用） |
| `engine` | 起点代码（vLLM 分支）+ 中间层白名单；不属本方向的改动类型 | `【首周】` 只做「可运行 + 白名单目录留空」 |
| `instrument` | 采集、聚合、构造结果；接管全部计时字段 | `【首周】` e2e/首 token/ITL/显存/RSS + 开关 A/B |
| `scoring` | 无损判定、失败归因、分位数与综合得分 | `【首周】` 只做无损判定 + 分位数（得分合成留 stub） |
| `guards` | 冻结文件哈希校验 + 提交 diff 白名单校验 | `【首周】` 只做 freeze 校验（启动即校验） |
| `configs` | 每方向一份 TaskSpec：目标、模型/硬件、资源上限、质量要求、白名单、10h 预算 | `【首周】` `llm.yaml` |

---

## 2. 统一数据（逐请求 JSON）

### 2.1 字段定义（canonical 键名：中文，见 §6.3 键名决策）

| 中文键 | 子键 | 类型 | 必填 | 说明 |
|---|---|---|---|---|
| `请求` | — | str | ✓ | 全局唯一，`{会话}-t{轮次}`，与结果 JSON 同值 |
| `来源` | `数据集`/`版本`/`原始ID`/`划分` | str | ✓ | 划分 ∈ dev/test；test 由测试集保管人持有 |
| `输入` | 数组，每段 `模态`/`角色`/`内容`/`字节哈希`/`token数` | list | ✓ | 按顺序拼接；`模态` ∈ text/image/video/state（VLM/VLA 用）；`字节哈希` 对 text 取 UTF-8 字节 sha256，对媒体取原始文件字节 sha256 |
| `到达` | `毫秒`/`控制步`/`会话`/`轮次`/`父请求` | int/str | ✓ | 二选一：LLM/VLM 用 `毫秒`（相对 run 起点），VLA 用 `控制步`；`父请求` 构成会话链 |
| `依赖` | `前置`/`工具等待毫秒`/`工具结果哈希`/`工具结果token数` | list/int | ✗ | `前置` 未完成不得发出（违例记 `依赖违例`）；`工具等待毫秒` 为 0 表示非工具轮 |
| `输出限制` | `最大新token`/`停止串`/`温度`/`贪心`/`截止毫秒` | — | ✓ | `温度`=0 且 `贪心`=true 为无损对照前提；`截止毫秒` 用于按时完成统计 |
| `质量参考` | `参考输出哈希`/`参考token数`/`指标`/`参考指标值`/`质量阈值` | — | ✗ | `参考输出哈希` = 起点代码同配置贪心输出的 token ids 哈希（见 §5.4 一致性口径） |
| `缓存提示` | `前缀token数`/`复用` | int/str | ✗ | `复用` ∈ exact/approx；exact 由 `data` 侧精确前缀预计算得出，harness 不信任引擎自报 |
| `来源.负载类型` | — | str | ✓ | ∈ short_chat / agent_tool / long_context / shared_prefix；用于「任务类型 × 请求分布」配对比较，评分器按它分组 |

### 2.2 真实感示例（Qwen3-8B 代码智能体第 3 轮，12,288 token，工具等待 8 s）

```json
{"请求":"s17-t3",
 "来源":{"数据集":"tau-bench","版本":"2026-10","原始ID":"retail-0042","划分":"dev","负载类型":"agent_tool"},
 "到达":{"毫秒":12040,"控制步":null,"会话":"s17","轮次":3,"父请求":"s17-t2"},
 "输入":[{"模态":"text","角色":"system","内容":"你是一个代码智能体，可用工具：search_file、run_tests、apply_patch…","字节哈希":"sha256:6d1c…","token数":812},
          {"模态":"text","角色":"history","内容":"<前 2 轮完整轨迹：工具调用与返回>","字节哈希":"sha256:1ba7…","token数":10188},
          {"模态":"text","角色":"user","内容":"把重试逻辑抽成 backoff 模块，并让 test_retry 通过。",
           "字节哈希":"sha256:4f9e…","token数":1288}],
 "依赖":{"前置":["s17-t2"],"工具等待毫秒":8000,"工具结果哈希":"sha256:77aa…","工具结果token数":1200},
 "输出限制":{"最大新token":512,"停止串":["<|im_end|>"],"温度":0,"贪心":true,"截止毫秒":30000},
 "缓存提示":{"前缀token数":11000,"复用":"exact"},
 "质量参考":{"参考输出哈希":"sha256:0c31…","参考token数":214,"指标":"pass@1","参考指标值":1.0,"质量阈值":0.0}}
```

校验规则（`bench/records/schema.py`，`pytest -k schema` 覆盖）：`Σ token数 == 前缀token数 + 新增`；`Σ 字节哈希` 与 `data` 侧 manifest 一致；`前置` 必须存在且同会话；同一 run 内 `请求` 不重复；`截止毫秒` > 0。

### 2.3 统一任务规格（`configs/taskspec/*.yaml`，每方向一份）

```yaml
direction: llm
objective: {主指标: e2e_p99, 次指标: [显存峰值, 每命中token搬运字节]}
model: {name: Qwen3-8B, dtype: bfloat16, max_model_len: 32768, tp: 1}   # 待确认，见 §10
hardware: {gpu: null, driver: null}          # 首周据实填，冻结进 manifest
resources: {gpu_mem_GB: 40, cpu_mem_GB: 64, deadline_ms: 30000}
quality: {mode: lossless, 说明: "贪心逐 token 一致；压缩类单独 quality 检验"}
whitelist: [engine/middleware/**, configs/engine/**]
budget: {wall_clock_h: 10, gpu_hours: 10, fence: "期满按起点代码成绩计"}
test_data: {split: dev, seed: 20261101, holder: "VLM 方向"}
```

---

## 3. 评测入口 API（按到达时间回放）

### 3.1 接口签名

```python
# bench/entry/scheduler.py
class ReplayConfig(BaseModel):
    trace: Path; tool_wait_mode: Literal["real", "fast_forward"] = "real"  # fast_forward 仅用于正确性测试
    dispatch_window_us: int = 200      # 合并窗口：窗内到期的请求成批交给 adapter
    spin_margin_us: int = 1500         # sleep 最后 1.5 ms 改为自旋
    deadline_slack_ms: int = 0; repeat: int = 3; arrival_seed: int = 0

class ReplayScheduler:
    def __init__(self, adapter: Adapter, sink: Instrumentor, cfg: ReplayConfig) -> None: ...
    def load(self, requests: Sequence[RequestRecord]) -> None:      # 预排序 + 预构造，t0 之前完成
    def prepare(self) -> None:                                    # adapter.load/warmup、freeze 校验、打点
    def run(self) -> RunSummary:                                   # 返回预分配结果，不抛异常
    def _wait_until(self, deadline_ns: int) -> None:                # sleep + spin 混合
    def _dispatch(self, batch: list[RequestRecord]) -> None:        # 记录 Handoff 后调 adapter.submit_many
    def _on_engine_event(self, ev: EngineEvent) -> None:            # token/done/error/tool_wait 事件

@dataclass(frozen=True, slots=True)
class Handoff:  # 发出时刻偏差的唯一度量对象
    request_id: str; scheduled_ns: int; actual_ns: int; batch_size: int
```

### 3.2 主循环伪代码

```python
t0 = time.monotonic_ns(); freeze_ok = guards.verify_freeze(); assert freeze_ok
i = 0; pending_tool: MinHeap[(due_ns, req_id)] = []
while i < len(reqs) or pending_tool or adapter.inflight:
    now = time.monotonic_ns()
    if pending_tool and pending_tool[0].due_ns <= now:
        due, rid = heappop(pending_tool); adapter.tool_done(rid, tool_refs[rid]); sink.on_tool_resume(rid)
    if i < len(reqs):
        due, batch = collect_window(reqs, i, t0, cfg.dispatch_window_us)   # 无分配：预建索引
        if due <= now: _wait_until(t0 + due); _dispatch(batch); i += len(batch); continue
    for ev in adapter.poll(now): _on_engine_event(ev)      # 非阻塞，事件由 instrument 打时间戳
```

### 3.3 1 万条请求 P99 ≤ 1 ms 的实现要点

1. **t0 之前做完全部重活**：tokenize、字节哈希、精确前缀匹配、请求对象与 JSON 序列化、adapter warmup（含 CUDA graph capture）都在 `prepare()` 完成；热路径零 JSON、零文件 IO。
2. **不按请求起线程/定时器**：到达时间已排序，主循环用指针 + 小顶堆（工具等待）即可；`epoll`/`asyncio` 一律不用。
3. **混合等待**：剩余 > `spin_margin_us` 用 `time.sleep(remaining-1.5ms)`，最后 1.5 ms 自旋 `perf_counter_ns()`；实测超出量通常在 20–60 µs，远低于 1 ms。
4. **合并窗口**：`dispatch_window_us=200`，窗内到期请求一次 `submit_many`，摊薄 Python→引擎的调用开销；偏差按「窗起点」记账，窗内抖动 ≤ 窗宽，需在报告中单列 P99（否则 1 ms 目标会被窗口吃掉）。
5. **降低干扰**：`gc.freeze()` 后 `gc.disable()`（run 结束 `gc.enable()`）、事件只写预分配 ring buffer（≤64 MB）、CPU 亲和 + `nice`，可选 `SCHED_FIFO`（无 root 时跳过并记录）。
6. **时钟**：只用 `time.monotonic_ns()`/`perf_counter_ns()`，不混用 wall clock；偏差别名 = `actual_ns - (t0 + scheduled_ns)`，HDR 直方图（3 位有效数字）存 P50/P99/P999/max。
7. **测量边界（需全组确认，见 §10-Q3）**：偏差定义在「调度器交给 adapter 入口」时刻；**引擎侧准入排队不计入**，否则该阈值受 vLLM 内部批调度支配、不可控也不公平。
8. **保底方案**：若 `vllm.add_request` 的同步开销使 P99 超阈值，降级为 pull 模式——调度器只把 `Handoff` 写入 ring buffer，adapter 线程按 `due_ns` 批量拉取；对外口径不变。

### 3.4 工具等待注入 / 依赖 / 失败归因

- `tool_wait` 不是 `sleep`：引擎在 `EngineEvent(type="pause_point")` 后进入挂起态，调度器把 `tool_done` 放入堆；`tool_wait_ms` 来自 trace（BurstGPT 抖动）或固定 8000（示例场景）。
- 恢复路径必须校验：`tool_done` 时比对 `工具结果哈希`，不符 → `恢复校验失败`，回退「丢弃重算」并计数。
- 依赖：派发前检查 `前置` 全部 `完成`；不满足记 `依赖违例`，**不派发**、直接产出失败结果（不能静默排队，否则掩盖调度策略问题）。
- 归因链：`EngineEvent.error` → `FailureReason`；adapter 内异常一律转换，禁止向调度器抛；调度器自身异常 → 整个分布记 `崩溃`（对应计划「方案崩溃则该分布全部记失败」）。
- `fast_forward` 模式只允许跑正确性自测，产物结果 markdown 标注 `不可用于报告时延`。

---

## 4. 适配器接口（三类方法共用）

### 4.1 抽象基类

```python
# bench/adapters/base.py
class Adapter(ABC):
    name: str
    def load(self, spec: TaskSpec) -> LoadReport: ...              # 起引擎、加载权重、建缓存目录
    def warmup(self, n: int = 8) -> None: ...                      # 预热图/编译，保证首请求不夹带编译时延
    def submit(self, req: RequestRecord) -> None: ...               # 非阻塞，目标 < 100 µs，不写任何时间字段
    def submit_many(self, reqs: Sequence[RequestRecord]) -> None: ...  # 批提交，默认 for submit
    def poll(self, now_ns: int) -> Sequence[EngineEvent]: ...       # 非阻塞；返回 token/done/error/pause_point
    def tool_wait(self, req_id: str, expected_ms: int, policy: ToolWaitPolicy) -> ToolWaitDecision:
        ...                                                         # 下沉/丢弃由中间层策略决定，适配器只执行
    def tool_done(self, req_id: str, tool_ref: ToolResultRef) -> ResumeReport: ...
    def pause(self, req_id: str) -> None: ...; def resume(self, req_id: str) -> None: ...
    def stats(self) -> AdapterStats: ...                            # 命中率、活跃批、已下沉字节（供交叉校验）
    def shutdown(self) -> None: ...
```

约定：
- `submit`/`poll` 走同一线程（调度线程），**不得**阻塞 > 1 ms；所有重活（编译、拷贝、下沉）在引擎线程或线程池。
- 适配器**只能**返回 `EngineEvent`，不构造 `ResultRecord`；结果时序由 `instrument.ResultBuilder` 写（计划「计时与统计只由插桩层产生」的机制化保证）。
- `EngineEvent` 带 `engine_ts_ns`（引擎自报）与 `harness_ts_ns`（采集点），两者都存，报告用 harness 侧。

### 4.2 与 vLLM 的对接边界

```text
scheduler ──submit_many──▶  vllm_async（AsyncLLMEngine.add_request / generate(stream)）
                            ├─ token 流 ─▶ EngineEvent("token") → instrument
                            └─ 结束    ─▶ EngineEvent("done")  → instrument
```
> **2026-11-07 更新**：首周适配器主路径改为 **HTTP 流式**（`vllm serve` + SSE，工具等待用两段式请求 + 前缀命中模拟），进程内 `AsyncLLMEngine` 推到第二阶段。原因与替代方案见 [run_plan.md](run_plan.md) §5-Q8；本节的 `Adapter` ABC 接口不变，只换实现。

- 首周首选 `AsyncLLMEngine`（continuous batching，真实并发）；`LLM.generate` 仅用于「一次性批量吞吐」快速基线（离线模式），报告里标明不能代表到达时间回放。
- 引擎事件到统一事件的映射：`RequestOutput.outputs[0].token_ids` 增量 → `token`；`finished` → `done`；`ValueError/OOM` → `error(OOM|CRASH)`。
- 不碰 tokenizer 与采样参数：`SamplingParams` 由 `输出限制` 生成，harness 侧校验 `temperature==0`、`top_p==1`，引擎侧不得覆盖。

### 4.3 可修改白名单 vs 只读插桩层

| 类别 | 内容 | 强制手段 |
|---|---|---|
| 可修改（中间层） | `engine/middleware/**`：KV 分配/回收、精确前缀复用、多级缓存层级策略、块大小与碎片控制、拷贝/预取/合批、抢占与暂停恢复、卸载策略；`configs/engine/**` | `guards/whitelist.assert_patch_allowed(diff_paths, whitelist)`，提交即校验，越界记 `白名单违例`、方案作废 |
| 只读（插桩/评测） | `bench/entry`、`bench/instrument`、`bench/records`、`bench/data`、`bench/scoring`、`bench/guards`、测试数据、参考输出 store、权重、tokenizer、采样配置、引擎非白名单文件 | `freeze_manifest.json`（逐文件 sha256）；每次 run 启动 `verify_freeze()`，不一致 → run 无效、不出结果 |
| 引擎原生代码 | vLLM 分支非 `middleware` 部分 | 白名单未列即只读；改动须走 PR 并在 manifest 例外登记（需 Lead 批准） |

---

## 5. 插桩层

### 5.1 采集项

| 指标 | 来源/手段 | 频率 | 落点（结果 JSON） |
|---|---|---|---|
| 首 token 时延 | 适配器 token 事件（harness 侧时间戳） - Handoff | 每请求 | `时间_毫秒.首token` |
| 逐 token / ITL | 相邻 token 事件差分 | 每 token（仅聚合） | `扩展.ITL_P50/P99` |
| 端到端 | `done` 事件 - Handoff | 每请求 | `时间_毫秒.完成` |
| 工具等待 / 恢复 | 事件状态机（pause_point → resume），含校验耗时 | 每请求 | `时间_毫秒.工具等待`、`时间_毫秒.恢复` |
| 显存峰值/均值 | `pynvml` 独立采样线程（device 级 used/total） | 20 Hz | `内存_GB.显存峰值`、`扩展.显存均值` |
| 显存分配/碎片 | `torch.cuda.memory_stats`（allocated/reserved/num_alloc_retries） | 1 Hz（采样线程） | `扩展.碎片率` |
| CPU 内存 | `psutil.Process().memory_info`（采样线程） | 20 Hz | `内存_GB.CPU峰值` |
| 精确命中 token | harness 侧对 trace 精确前缀预计算（**不读引擎自报**） | 每请求、t0 前 | `缓存.精确命中token`；引擎 `gpu_prefix_cache_hit_rate` 只作交叉校验 |
| 搬运字节 | 中间层 connector 的 copy 钩子计数（下沉/取回 GB）；eBPF 可选 | 每批次 | `搬运.下沉_GB/取回_GB` |
| 重叠比例 | 下沉/取回与计算重叠的墙钟占比（钩子区间求交） | 每批次 | `搬运.重叠比例` |
| 恢复一致率 | 恢复后前 32 token 与参考贪心比对；抽样全量 | 每恢复 | `扩展.恢复一致率` |
| vLLM 内部指标 | `/metrics` Prometheus 抓取（排队、命中率、preemption） | 1 Hz | `扩展.engine_metrics`（不入评分） |

### 5.2 采样与开销预算

| 预算 | 目标 | 实现约束 |
|---|---|---|
| 额外时延 | ≤ 2%（计划硬性），工程内部目标 ≤ 0.3% | 热路径只写 ring buffer；无 per-token Python 回调额外拷贝（复用 `RequestOutput` 增量）；采样线程与调度线程分离，pynvml 20 Hz 单次 < 5 ms 且不占调度线程 |
| 常驻内存 | ≤ 1 GB | ring buffer 固定 64 MB；每请求聚合记录 ≤ 2 KB，1 万条 ≤ 20 MB；原始 token 序列默认不落盘（仅失败与抽样请求存前 64 token） |
| CPU 占用 | 采样线程 ≤ 0.3 core | 所有采样 sleep 驱动；`memory_stats` 1 Hz，不每 batch 调用（其内部会同步） |
| 关停 | 一键 `--no-instrument` 出对照 | 同一 trace 同配置跑 3 次，取 P50/P99 与 RSS 的差值作为开销本身 |

`eBPF`/CUPTI 默认关闭（需 root，且对时延有扰动），仅在下周做「搬运字节精确归因」时开启并单独标注。

### 5.3 唯一数据源规则（可测试）

`ResultRecord` 构造器私有，仅 `instrument.ResultBuilder.build(events, samples)` 可创建；每个结果带 `instrument_run_id`，`scoring` 拒绝缺该字段的结果。`tests/test_single_source.py` 用 monkeypatch 断言 adapter 无法写入 `时间_毫秒`。

### 5.4 「逐 token 一致」的口径（与计划对齐、需确认）

参考输出 = 起点代码 + 同 trace + 同采样（贪心）**在固定批组成下** 的运行结果哈希。因 vLLM 的批组成/chunked prefill 会改变浮点累加顺序，跨批组成的逐 token 一致不必然成立，所以：无损判定分两级——`strict`（与固定批组成参考逐 token 一致，用于前 6 类）与 `numeric-tolerant`（前 64 token 一致、后续按 token 级编辑距离 ≤ 阈值，仅用于诊断）；报告须注明当前档位。此口径待 §10-Q2 确认。

---

## 6. 统一结果 JSON

### 6.1 与 docx 示例逐字段对齐

docx 示例的 7 个根键**全部保留、类型与单位不变**，不重命名、不改单位；新增根键只有 `失败原因`（计划 §4 列表 3 明确要求、示例中省略）与 `扩展`（其余全部细节，可省略）。结果是原示例的**严格超集**；评分器只读示例键，`扩展` 仅供诊断，不进综合得分。

| docx 键 | 类型 | 示例值 | 产生者 | 计算规则 | 缺失策略 |
|---|---|---|---|---|---|
| `请求` | str | `s17-t3` | records | 同请求 JSON | 必填 |
| `状态` | enum | `完成` | scoring/entry | ∈ `完成`/`失败` | 必填 |
| `校验` | enum | `通过` | scoring | 无损判定结果 ∈ `通过`/`不通过`/`未检` | 必填 |
| `时间_毫秒.首token` | float | 410 | instrument | Handoff → 首个 token 事件 | 未出 token 为 `null` |
| `时间_毫秒.工具等待` | float | 8020 | instrument | pause_point → resume 起点 | 非工具轮为 `0` |
| `时间_毫秒.恢复` | float | 96 | instrument | resume 起点 → 恢复完成（含校验） | 无恢复为 `0` |
| `时间_毫秒.完成` | float | 15230 | instrument | Handoff → done；失败时为截止时刻 | 必填（失败=截止值） |
| `内存_GB.显存峰值` | float | 31.2 | instrument | 采样窗口内 max(used)；含采样误差 ±0.1 | 无采样为 `null` |
| `内存_GB.CPU峰值` | float | 6.4 | instrument | 进程 RSS max | 同上 |
| `缓存.精确命中token` | int | 11000 | data+instrument | t0 前预计算的精确前缀长度 | 必填（无命中为 0） |
| `搬运.下沉_GB` | float | 1.8 | instrument | GPU→CPU 字节/1e9 | 无下沉为 0 |
| `搬运.取回_GB` | float | 1.8 | instrument | CPU→GPU 字节/1e9 | 无取回为 0 |
| `搬运.重叠比例` | float | 0.83 | instrument | 重叠时长 / 搬运总时长 ∈ [0,1] | 无搬运为 `0` |

### 6.2 canonical 输出示例

```json
{"请求":"s17-t3","状态":"完成","校验":"通过",
 "时间_毫秒":{"首token":410,"工具等待":8020,"恢复":96,"完成":15230},
 "内存_GB":{"显存峰值":31.2,"CPU峰值":6.4},
 "缓存":{"精确命中token":11000},
 "搬运":{"下沉_GB":1.8,"取回_GB":1.8,"重叠比例":0.83},
 "失败原因":null,
 "扩展":{"schema":"result/1.0","运行":"run-20261107-01","适配器":"vllm_async","仪器版本":"instr/1.0",
        "ITL_P50":11.8,"ITL_P99":46.2,"显存均值_GB":27.5,"碎片率":0.04,"恢复一致率":1.0,
        "命中占比":0.896,"每命中token搬运字节":163840,"依赖违例":0,"重试次数":1,
        "engine_metrics":{},"备注":""}}
```

### 6.3 键名决策：保留中文键

- **canonical = 中文键**（写盘、跨方向交换、评分）。理由：计划第 5 节示例已是中文键，结果 JSON 是对外交付物与对比口径，改英文会让 VLM/VLA 的转换脚本与报告出现双口径。
- **内部实现用英文 dataclass 属性**（`request_id`/`timing.first_token_ms`…），`records/mapping.py` 用显式 dict 做中英双向映射，不做启发式转换；`JSON Schema` 的 `properties` 用中文键，`description` 写英文术语。
- **请求 JSON 同样 canonical 中文**（与结果同风格，减少一份心智负担）；`data.parse()` 输出英文 dataclass。
- 可选 `--key-style en` 仅用于调试导出，**不进报告、不进评分**。需 VLM/VLA 方向确认（§10-Q1）。

### 6.4 失败原因枚举（`FailureReason`，用于 `失败原因` 与 `状态=失败`）

| 值 | 语义 | 触发点 | 是否计入按时完成 |
|---|---|---|---|
| `OOM` | 显存不足（含 KV 分配失败、`torch.OutOfMemoryError`） | engine 事件 / 分配失败 | 否（按截止时刻入分位） |
| `TIMEOUT` | 超过 `截止毫秒`，或工具等待超过上限 | entry 计时 | 否 |
| `QUALITY_REGRESSION` | 质量参考指标低于 `质量阈值`（数据集原指标/通过率） | scoring | 否 |
| `RESUME_CHECKSUM_MISMATCH` | 恢复后校验和不符 / 与参考不一致 | tool_done 校验、无损判定 | 否 |
| `DEPENDENCY_VIOLATION` | 前置未完成即派发，或会话链断 | entry DAG | 否 |
| `CRASH` | 引擎/适配器异常退出；整体崩溃时该分布全量记此值 | adapter/entry 异常 | 否 |
| `WHITELIST_VIOLATION` | 提交 diff 触碰只读区（方案级失败，非请求级） | guards | 该方案全失败 |
| `UNKNOWN` | 兜底，须带 `备注` 与堆栈摘要 | 任意 | 否 |

`状态=失败` 时 `失败原因` 必填；`状态=完成` 时必为 `null`。失败/超时的 `时间_毫秒.完成` 一律填截止时刻（计划：时延按截止时间计入分位数）。

---

## 7. 接口自测（对应计划 4 项阈值 + 额外开销）

| # | 项 | 判定方法 | 阈值 | 首周 |
|---|---|---|---|---|
| 1 | 内容保真 | 全量 trace 经 `parse → 内存 → JSON → parse` 两轮往返：文本 sha256、媒体原始字节 sha256、token ids 全等 | 100% 一致 | ✅ 必做（门禁） |
| 2 | 时序与依赖 | 1 万条合成 trace 回放（BurstGPT 到达时间 + 种子扰动）：`Handoff` 偏差与依赖违例计数 | 偏差 P99 ≤ 1 ms；违例 = 0 | ✅ 必做（门禁） |
| 3 | 跨适配器可复现 | 3 个适配器（起点 vLLM、vLLM+LMCache、SGLang HiCache）各跑 3 次，比输出哈希与时延 CV | 输出一致；CV ≤ 3% | ⚠️ 首周只做「单适配器 3 次重复」的 CV；三适配器推到下周（依赖另外两个适配器就位；「3 个」具体指代待确认） |
| 4 | 错误检测 | 故障注入：丢请求、伪造超时、乱序工具结果、（下周）篡改 KV 块校验和 | 100% 检出且 `失败原因` 正确 | ⚠️ 首周做前 3 项；KV 篡改下周 |
| 5 | 额外开销 | 同 trace 同配置 `--instrument/--no-instrument` 各 3 次 | 时延 +≤2%；常驻内存 ≤ 1 GB | ✅ 必做（首周就量） |
| 6 | 无损（内部附加） | §5.4 strict 档：贪心输出与参考逐 token 一致 | 一致率 100%（抽样 10% 请求全量比对） | ✅ 抽样版；全量下周 |

门禁语义：1、2、5 任一不过 → 首周基线数字不得对外报告。

---

## 8. 与计划逐条对照

| 计划要求（docx 位置） | 设计元素（本文） | 验证方式 |
|---|---|---|
| 三类方法只通过适配器接入同一评测入口（§4） | §4.1 唯一 `Adapter` ABC；三类方法只换 `Adapter` 实现与 TaskSpec | `tests/test_adapter_contract.py` 参数化跑 fake + vllm 两实现 |
| 计时与统计只由插桩层产生（§4） | §5.3 ResultBuilder 私有构造 + `instrument_run_id`，adapter 禁止写时序 | 单源测试 + scoring 拒绝无 stamp 结果 |
| 统一数据格式 6 项（§4 列表 1） | §2.1 全部字段（来源/输入片段/到达/依赖/输出限制/质量参考）+ `缓存提示`/`负载类型` | §7-#1 内容保真 + schema 校验 |
| 统一任务规格：目标/模型硬件/资源上限/质量/白名单/预算（§4 列表 2） | §2.3 `taskspec/*.yaml` | schema + `freeze_manifest` 启动校验 |
| 统一结果含失败原因（§4 列表 3） | §6.1 字段表 + §6.4 枚举（OOM/超时/质量/恢复校验/依赖/崩溃 + 白名单/UNKNOWN） | §7-#4 故障注入 |
| 前 6 类无损、压缩类单独检验质量（§3） | `quality.mode: lossless` + §5.4 strict/numeric-tolerant 双档；压缩类走 `QUALITY_REGRESSION` | §7-#6；压缩类下周 |
| 不改权重/采样/评测入口/测试数据（§3） | §4.3 白名单 + freeze + `SamplingParams` 校验断言 `temperature==0` | guards 单测 + 启动即校验 |
| 三组共用起点代码与硬件（§6） | `engine/` 起点分支 + `hardware` 冻结进 manifest；TaskSpec 单一来源 | 每次 run 校验 manifest 哈希一致 |
| 每类任务 10 小时、期满按起点成绩（§6） | `budget.wall_clock_h` 写入 TaskSpec 与 RunSummary | 运行时长统计对账 |
| 只优化中间层：KV/多级缓存/分页/搬运/切换卸载/调度/压缩（§3 表 2） | §4.3 白名单按 7 类任务组织目录；`engine/middleware/` 内 7 个子包 | 白名单 glob 覆盖检查 |
| 指标：首 token/逐 token/e2e P50/P99、按时完成数、显存 CPU 峰均与碎片、命中率、每命中 token 搬运字节、恢复一致率、成本（§7 表 4） | §5.1 采集表 + §6 `扩展` 字段 | 报告生成器逐项断言字段存在 |
| 失败/超时不计入按时完成，崩溃则分布全失败（§7 列表 1） | §6.4 枚举 + 崩溃时整分布标 `CRASH` | §7-#4 |
| 综合得分：任务类型×分布提升几何平均，内存成本单列（§7 列表 2） | `scoring/geo_mean` 只读 canonical 键，内存/成本另表 | 下周实现，用固定假数据做单测 |
| 数据划分按会话/任务、test 另换到达种子跑 3 次取中位数（§7 列表 3） | `entry` 的 `arrival_seed` + `repeat: 3`；划分在 `来源.划分` | run summary 记录 seed 与 3 次重复 |
| 首周：Qwen3-8B + 高并发短对话与智能体工具调用、KV 管理与多级缓存、接口评测通过（§8 列表 1） | §9 排期；两类负载 = `short_chat` / `agent_tool` | 基线报告 + §7 门禁 |
| 测试集交叉保管（LLM 由 VLM 负责人保管）（§2） | `test_data.holder` + harness 只接受 `划分=dev` 的本地 trace | 启动时校验 `划分` 与 holder 配置 |
| 现状：数据转换/入口/插桩/适配器【待实现】（§9 表 5） | `data` / `entry` / `instrument` / `adapters` 四模块即此四项 | §7 全部自测 |

---

## 9. 首周最小实现清单（LLM 方向负责人排期）

原则：**先让「入口→适配器→插桩→结果」跑通一条链路，再谈优化**；三类方法/多级缓存统一接入本周不做。唯一必须真跑的是 vLLM + Qwen3-8B + 两类负载基线。

| 天 | 交付 | 验收 |
|---|---|---|
| D1 | `records` schema 中英映射 + RequestRecord/ResultRecord；`data` 转 ShareGPT→short_chat（含 BurstGPT 到达时间）；taskspec/llm.yaml 初版 | schema 测试通过；1 万条请求可解析 |
| D2 | vLLM 起 Qwen3-8B（bf16、TP=1、max_model_len 按卡定）；`vllm_async` 适配器最小实现（load/warmup/submit_many/poll/stats） | 单请求贪心输出正确；引擎 `/metrics` 可抓 |
| D3 | `instrument` v1：e2e/首 token/ITL、pynvml 20 Hz、psutil RSS、ring buffer、ResultBuilder；`--no-instrument` 开关 | 结果 JSON 过 schema；开销 A/B 有数 |
| D4 | `ReplayScheduler` 1 万条回放（真实到达时间，short_chat 无工具等待）；合成 agent_tool 会话链（含 8 s 工具等待 + 附件校验和 + 恢复）+ 故障注入 3 项 | §7-#1/#2/#4(前3)/#5 全绿 |
| D5 | 两类负载基线各跑 3 次取中位数；出基线报告（时延/显存/命中/搬运）；冻结 schema v1 与起点 commit，登记 manifest | 报告可讲；freeze 校验通过 |

`【首周】` 明确不做（推到下周）：三适配器可复现、多级缓存统一接入、LMCache/SGLang 适配器、eBPF/CUPTI 搬运归因、KV 篡改注入、压缩类质量检验、几何平均综合得分、VLM/VLA 适配器、`long_context`/`shared_prefix` 两类分布。

风险与对策：① 若 D2 的 Qwen3-8B 在单卡放不下（显存/上下文），先降到 `max_model_len=16384` 并把 `long_context` 分布整体推后；② 若 `AsyncLLMEngine` 的 `submit` 开销撑不住 1 ms，按 §3.3-8 降级 pull 模式；③ 若 D4 的 agent_tool 轨迹拿不到真 τ-bench 数据，先用合成会话链（必须标注），不得对外称「智能体负载基线」。

---

## 10. 待澄清（阻塞级，需 Lead 拍板）

> **2026-11-07 Lead 已拍板**，结论与理由见 [run_plan.md](run_plan.md) §5-Q1/Q2/Q3：Q1 保持中文 canonical；Q2 采纳 fixed-batch-composition strict 档 + 跨批诊断；Q3 测量边界定在 adapter 入口（引擎准入不计）。另 Q4/Q5 决定：数据层预渲染 prompt 走 `/v1/completions`（权重为 base，无 chat template），首周用 base 出时延/显存基线。

1. **Q1 键名语言与冻结**：结果 JSON 保持中文 canonical（§6.3）需 VLM/VLA 方向确认；一旦冻结，转换脚本与报告模板都以此为准。若组内更倾向英文键，需现在就改，因为结果 JSON 是对比口径。
2. **Q2 无损「逐 token 一致」的参考口径**：是否接受 §5.4 的 fixed-batch-composition strict 档，并把跨批组成的不一致标为诊断项？否则前 6 类的判定在连续批处理下不可复现（vLLM 数值非确定性）。
3. **Q3 ≤1 ms 的测量边界与硬件基线**：偏差是否只测到「交给 adapter 入口」（本文建议是）；另外 docx 示例「显存峰值 31.2 GB」对应哪张卡、Qwen3-8B 用哪个变体/量化/max_model_len？这决定 OOM 阈值、`resources` 与基线可复现性。