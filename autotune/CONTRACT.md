# autotune MVP 契约（唯一权威）

> 版本：v0.1 / 2026-11-14  
> 所有子 Agent 只按本文件实现；接口变更必须由 Lead 更新本文件并广播。

---

## 1. 边界

允许写：
- `autotune/**`
- `configs/engine/mvp_*.json`（只由 runner 写）
- `autotune/runs/**`

禁止写：
- `bench/**`、`data/**`、`configs/taskspec/**`
- `engine/runtime/**`、`engine/middleware/policy.py`
- 任何 `git add/commit`（只有 Lead 提交）

禁止：
- 起 vLLM / 跑 GPU（只有 runner 可以）
- 改别人的 owner 文件
- 引入新第三方依赖（标准库 + 仓库已有 numpy 除外）

---

## 2. 文件所有权

| 文件 | Owner |
|---|---|
| `autotune/contracts.py`、`config.py`、`__main__.py`、`CONTRACT.md` | Lead |
| `autotune/space.py`、`memory.py`、`seeds/**` | Agent A |
| `autotune/propose.py`、`report.py` | Agent B |
| `autotune/evaluate.py`、`runtime_guard.py` | Agent C |
| `autotune/tests/test_acceptance.py`、`README.md` | Agent D |

---

## 3. 数据结构

以 `autotune/contracts.py` 为准：

- `Policy`：6 个搜索字段 + `max_model_len` / `scheduling_policy` / `kv_cache_dtype`
- `Candidate`：`id`、`policy`、`source`、`predicted`、`reason`、`valid`
- `EvalResult`：`run_id`、`candidate_id`、`verdict`、`metrics`、`artifacts`、`budget`、`argv`、`error`
- `RunRecord`：`run_id`、`ts`、`machine`、`workload`、`policy`、`argv`、`metrics`、`verdict`、`artifacts`、`budget`

verdict 常量：`ok / boot_fail / oom / timeout / lossless_fail / invalid / skipped`。

---

## 4. 模块 API

### 4.1 `space.py`（Agent A）

必须提供：

```python
class Space:
    def __init__(self, workload: str = "short_chat") -> None: ...
    def anchors(self) -> list[Policy]: ...
    def validate(self, policy: Policy) -> tuple[bool, str]: ...
    def kv_budget(self, policy: Policy, profile: dict | None = None) -> dict: ...
    def mutate(self, policy: Policy, rng: random.Random) -> Policy: ...
    def canonical(self, policy: Policy) -> str: ...

def anchors(workload: str = "short_chat") -> list[Policy]: ...
def validate(policy: Policy) -> tuple[bool, str]: ...
def kv_budget(policy: Policy, profile: dict | None = None) -> dict: ...
def mutate(policy: Policy, rng: random.Random) -> Policy: ...
def canonical(policy: Policy) -> str: ...
```

约束：
- `block_size ∈ {16,32,64,128}`
- `max_num_seqs ∈ {32,48,64,96,128}`
- `max_num_batched_tokens ∈ {4096,8192,16384}`
- `gpu_memory_utilization ∈ [0.75, 0.92]`
- `max_num_batched_tokens ≥ max_num_seqs`
- `kv_offloading_size_gib ∈ {0,8,16}`
- `max_model_len` 固定 8192（short_chat）；不值得为 MVP 搜索
- 非法配置返回 `(False, reason)`，不抛异常

KV 账（Qwen3-8B）：
- `kv_bytes_per_token = 2 * 36 * 8 * 128 * 2 = 147456`（144 KiB）
- `kv_pool_gib ≈ vram_gb * gpu_memory_utilization - 16.4 - 3.0`（权重+激活/图经验值）
- `max_concurrent_8k ≈ kv_pool_gib * 1024**3 / (kv_bytes_per_token * 8192)`

`kv_budget` 返回：

```python
{
  "kv_bytes_per_token": 147456,
  "kv_pool_gib": 50.3,
  "max_concurrent_8k": 44.7,
  "vram_gb": 80,
  "weights_gib": 16.4,
  "headroom_gib": 3.0,
}
```

`anchors` 至少 3 个：
1. baseline：16 / 64 / 8192 / 0.85 / prefix on / offload 0
2. high_conc：16 / 96 / 8192 / 0.88 / prefix on / offload 0
3. mem_saver：32 / 48 / 4096 / 0.80 / prefix on / offload 0

`mutate`：随机改 1–2 个字段，改完调用 `validate`；非法则重试最多 20 次，仍非法则返回原 policy。

### 4.2 `memory.py` + `seeds/import_results.py`（Agent A）

必须提供：

```python
class Memory:
    def __init__(self, db_path: str | Path) -> None: ...
    def insert(self, record: RunRecord) -> None: ...
    def query(self, workload: str, machine: str = "", k: int = 8) -> list[RunRecord]: ...
    def add_lesson(self, run_id: str, kind: str, text: str) -> None: ...
    def list_runs(self, prefix: str = "") -> list[RunRecord]: ...

def init_db(db_path: str | Path) -> None: ...
def seed_database(db_path: str | Path, results_root: str = "results") -> int: ...
def insert_run(db_path: str | Path, record: RunRecord) -> None: ...
def query_runs(db_path: str | Path, workload: str, machine: str = "", k: int = 8) -> list[RunRecord]: ...
def add_lesson(db_path: str | Path, run_id: str, kind: str, text: str) -> None: ...
def list_runs(db_path: str | Path, prefix: str = "") -> list[RunRecord]: ...
def make_record(candidate: Candidate, result: EvalResult, workload: dict, machine: dict) -> RunRecord: ...
```

SQLite 表：

```sql
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY,
  ts TEXT NOT NULL,
  machine TEXT NOT NULL,
  workload TEXT NOT NULL,
  policy TEXT NOT NULL,
  argv TEXT NOT NULL,
  metrics TEXT NOT NULL,
  verdict TEXT NOT NULL,
  artifacts TEXT NOT NULL,
  budget TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS lessons (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  text TEXT NOT NULL,
  ts TEXT NOT NULL
);
```

`make_record`：
- `run_id` 用 `result.run_id`
- `ts` 用 UTC ISO
- `machine` / `workload` 原样 dict
- `policy` 用 `candidate.policy.to_dict()`
- `argv` 用 `result.argv`
- `metrics` / `artifacts` / `budget` 用 result 的
- `verdict` 用 result 的

`seed_database`：
- 扫 `results/sweep_20261108/*/sweep_summary.json` 的 `rows`
- 扫 `results/server_54153/short_chat/*_summary.json`
- 扫 `results/exp_20261108*/**/*summary*.json`（有可识别字段才导入）
- 只导入有至少 `E2E_p99` 或 `请求吞吐_rps` 的记录
- 用 `run_id = "seed:<相对路径>"` 去重，重复插入用 `INSERT OR REPLACE`
- 返回导入/更新条数

指标归一化键（写进 `RunRecord.metrics`）：

```text
throughput_rps, output_tps, ttft_p50, ttft_p99,
e2e_p50, e2e_p99, itl_mean, vram_peak_gb, failures
```

### 4.3 `propose.py`（Agent B）

必须提供：

```python
class Proposer:
    def __init__(self, space: Space, memory: Memory, workload: str = "short_chat") -> None: ...
    def build(self, n: int = 24, seed: int = 42) -> list[Candidate]: ...
    def rank(self, candidates: list[Candidate], top_k: int = 5) -> list[Candidate]: ...

def build_candidates(db_path: str | Path, workload: str = "short_chat", n: int = 24, seed: int = 42) -> list[Candidate]: ...
def rank_candidates(candidates: list[Candidate], memory_rows: list[RunRecord], top_k: int = 5) -> list[Candidate]: ...
def save_candidates(candidates: list[Candidate], path: str | Path) -> None: ...
def load_candidates(path: str | Path) -> list[Candidate]: ...
```

`build`：
- 3 个 anchor
- 18 个 mutation（从历史 top-6 或 anchor 出发）
- 3 个 diverse（保证 block_size / max_num_seqs / batched_tokens / gpu_mem 各至少一个不同值）
- 去重（`Policy.canonical()`）
- 固定 `id = c000..c023`，`source ∈ {anchor,mutation,diverse,random}`
- 同一 `(n, seed)` 输出完全一致

`rank`：
- 历史为空时：启发式打分（baseline 优先，距离 baseline 越远惩罚越大）
- 历史非空时：kNN（参数归一化距离 + workload 匹配），预测 `e2e_p99`、`ttft_p99`、`vram_peak_gb`、`throughput_rps`
- `predicted` 至少包含上面 4 个 + `uncertainty` + `score`
- `top_k` 里至少包含 1 个 baseline 和 1 个 diverse
- 排序不修改候选的顺序（返回新 list）

### 4.4 `report.py`（Agent B）

必须提供：

```python
class Reporter:
    def render(self, records: list[RunRecord], out_path: str, meta: dict | None = None) -> str: ...

def pareto_front(records: list[RunRecord]) -> list[RunRecord]: ...
def next_suggestions(records: list[RunRecord]) -> list[str]: ...
def render_report(records: list[RunRecord], out_path: str, meta: dict | None = None) -> str: ...
def load_records_from_db(db_path: str | Path, prefix: str = "") -> list[RunRecord]: ...
```

报告必须包含：
- 标题、日期、seed、machine、workload、engine、budget
- 候选表：id、source、关键配置、verdict、TTFT p99、E2E p99、throughput、VRAM、Δ baseline、证据路径
- Pareto 前沿表（E2E p99 vs VRAM；最少 2 个维度）
- 失败签名汇总
- 下一轮建议（3–5 条）
- 诚实声明：fake 数据 / sanity 无损不是正式门禁
- 同时写 `report.json`（与 md 同目录）

Pareto 规则：最小化 `e2e_p99`、`vram_peak_gb`，最大化 `throughput_rps`；只在 `verdict == ok` 且 `metrics.sanity_lossless != false` 的记录里选。

### 4.5 `runtime_guard.py`（Agent C）

```python
def preflight(gpu: int = 1, port: int = 8010) -> tuple[bool, str]: ...
def verify_freeze(root: str = ".") -> tuple[bool, str]: ...
def verify_submission(paths: list[str]) -> tuple[bool, str]: ...
def port_free(port: int) -> bool: ...
def gpu_memory_used_mib(gpu: int) -> int | None: ...
@contextmanager
def gpu_lock(path: str | Path, timeout_s: int = 60): ...
def write_policy_config(policy: Policy, path: str | Path) -> None: ...
```

`preflight`：
- `nvidia-smi --query-gpu=index,memory.used --format=csv,noheader`
- GPU 不存在 → fail
- 显存已用 > 5 GiB → fail（提示换卡）
- 端口已占用 → fail
- `verify_freeze` 失败 → fail

`verify_freeze`：调 `python3 bench/scripts/guard_check.py verify --manifest configs/freeze_manifest.json --root <root>`，返回码 0 则通过。

`verify_submission`：用 `bench.guards.whitelist.check_paths(paths)`，返回越界列表。

`gpu_lock`：`fcntl.flock` 排他锁，超时抛 `TimeoutError`。

### 4.6 `evaluate.py`（Agent C）

```python
class Evaluator:
    def __init__(self, db_path, workload="short_chat", gpu=1, port=8010,
                 budget_min=90, trace=None, limit=120, fake=False, ...): ...
    def evaluate(self, candidate: Candidate) -> EvalResult: ...

def run_candidates(db_path, candidates, workload="short_chat", gpu=1, port=8010,
                   budget_min=90, trace=None, limit=120, fake=False, ...) -> list[EvalResult]: ...
def fake_evaluate(candidate: Candidate, out_dir=None) -> EvalResult: ...
```

真实评估流程：
1. `runtime_guard.preflight`
2. `runtime_guard.gpu_lock`
3. 写 `configs/engine/mvp_<id>.json`
4. `runtime_guard.verify_submission([config_path])`
5. 启动：`python -m engine.runtime.launch --config <path> --port <port> --gpu <gpu> --model <model> --vllm-bin <bin> --root <root>`；解析输出里的 `pid=`
6. 轮询 `/v1/models`（超时 240s）
7. 可选 sanity：4 条固定 prompt，greedy；baseline 首次写参考，候选对比
8. 跑 `python -m bench.scripts.run_baseline --trace <subset> --mode closed --concurrency 64 --repeat 1 --label mvp_<id> --out-dir <run_dir> --no-warmup-trace --warmup 8 --url http://127.0.0.1:<port> --engine "<engine>"`
9. 解析 `<label>_summary.json`
10. finally：`os.killpg(pid, SIGTERM)` → 等 10s → `SIGKILL`
11. 返回 `EvalResult`

失败分类：
- 启动超时/非零退出 → `boot_fail`
- 日志含 `out of memory` / `CUDA out of memory` → `oom`
- replay 超时 → `timeout`
- sanity 不一致 → `lossless_fail`
- 配置非法 → `invalid`

`metrics` 至少：
```text
ttft_p50, ttft_p99, e2e_p50, e2e_p99,
throughput_rps, output_tps, itl_mean, vram_peak_gb,
failures, boot_s, sanity_lossless
```

`fake_evaluate`：
- 确定性公式，输入 policy，输出合理指标
- `artifacts = {"fake": True}`
- `verdict = ok`
- 用于 Day 1 离线闭环和单测

### 4.7 `__main__.py`（Lead）

```bash
python -m autotune seeds   --from results --db autotune/runs/mvp.db
python -m autotune propose --workload short_chat --n 24 --top 5 --seed 42
python -m autotune run     --workload short_chat --gpu 1 --port 8010 --budget-min 90
python -m autotune report  --db autotune/runs/mvp.db --out autotune/runs/report.md
python -m autotune mvp     --workload short_chat --gpu 1 --budget-min 90 --seed 42 [--fake] [--no-sanity]
```

> `--no-sanity`：跳过 4 条 sanity 对照；首轮真机建议关闭，避免批组成变化导致的误报。

---

## 5. 测试

每个 Agent 在自己的 `autotune/tests/test_<module>.py` 写 `unittest`：

```bash
python3 -m unittest autotune.tests.test_space -v
python3 -m unittest autotune.tests.test_memory -v
python3 -m unittest autotune.tests.test_propose -v
python3 -m unittest autotune.tests.test_report -v
python3 -m unittest autotune.tests.test_evaluate -v
```

要求：**不依赖 GPU、不依赖网络、不写仓库外路径**；临时目录用 `tempfile.TemporaryDirectory()`。

---

## 5.5 v0.5 自迭代契约（Lead 冻结）

新增数据结构（`autotune/contracts.py`）：
`Lesson / SpaceSnapshot / Plan / RoundRecord / LoopReport / LosslessResult / WorkloadProfile / Job / JobResult`。

离线 fake（`autotune/tests/fakes.py`）：
`FakeEvaluator(mode=...)`、`make_candidate`、`synthetic_record`、`synthetic_records`。
模式：`seqs_high_best / block_no_effect / offload_bad / flat`。

### A. `analyze.py` + `memory.py` 扩展

```python
extract_lessons(records: list[RunRecord], baseline: RunRecord | None,
                round_id: str) -> list[Lesson]
init_round_tables(db_path) -> None
insert_round(db_path, record: RoundRecord) -> None
insert_snapshot(db_path, snapshot: SpaceSnapshot) -> None
list_rounds(db_path, prefix="") -> list[RoundRecord]
list_snapshots(db_path) -> list[SpaceSnapshot]
```

要求：
- 只从 runs 生成 lesson，不访问 GPU；
- 至少覆盖 `low_throughput_family / no_effect_dimension / oom_condition / winner_family / predictor_bias`；
- lesson 必须带 `evidence` run_id 列表；
- 重复写入幂等。

### B. `space.py` + `propose.py` 扩展

```python
Space.update(lessons: list[Lesson]) -> SpaceSnapshot
Space.load_snapshot(snapshot: SpaceSnapshot) -> "Space"
Proposer.build(space, memory, lessons, n, seed) -> list[Candidate]
Proposer.rank(candidates, surrogate, top_k) -> list[Candidate]
```

要求：
- `update` 只改权重/开关，不加违反约束的取值；
- baseline 永远保留；
- `low_throughput_family` → 强制至少 2 个高并发候选；
- `no_effect_dimension` → 该维度权重 0/冻结；
- 同 `(n, seed)` 可复现；
- `rank` 接受 `surrogate`（有 `predict(candidates)` 即可），没有则回退现有 kNN。

### C. `surrogate.py` + `meta.py`

```python
class Surrogate:
    def fit(self, records: list[RunRecord]) -> None: ...
    def predict(self, candidates: list[Candidate]) -> list[dict]: ...
    def save(self, path) -> None: ...
    @classmethod
    def load(cls, path) -> "Surrogate": ...

class Meta:
    def choose(self, state: dict) -> Plan: ...
```

要求：
- Surrogate 先用 kNN/加权回归即可，接口保持可替换 GBDT/GP；
- `predict` 返回 `e2e_p99 / ttft_p99 / vram_peak_gb / throughput_rps / uncertainty / score`；
- Meta 用 UCB/bandit 在 `seqs/batch/block/mem/prefix/offload` 中选方向；
- 不依赖 GPU/网络。

### D. `loop.py` + `orchestrator.py`

```python
class HarnessLoop:
    def __init__(self, db_path, space, workload, gpu, port, budget_min,
                 patience=2, fake=False, no_sanity=True, ...): ...
    def run(self, rounds=5) -> LoopReport: ...
    def _should_stop(self, state) -> tuple[bool, str]: ...

class Orchestrator:
    def submit(self, job: Job) -> str: ...
    def run(self) -> list[JobResult]: ...
```

要求：
- loop 顺序：plan → analyze → update → propose → rank → evaluate → memory → surrogate → stop；
- 每轮写 `RoundRecord` + `SpaceSnapshot`；
- stop：max_rounds / patience / budget / consecutive failures；
- `orchestrator` 按 GPU 串行、不同 GPU 并行；端口/DB 隔离；
- 测试用 `FakeEvaluator`，不碰 GPU。

### E. `lossless.py` + `workloads.py`

```python
class LosslessGate:
    def check(self, candidate, reference) -> LosslessResult: ...

def load_workload(name: str) -> WorkloadProfile: ...
def list_workloads() -> list[str]: ...
```

要求：
- workload 至少支持 `short_chat / agent_tool / long_context`；
- lossless 先支持 `skipped/pass/fail/tolerance` 四态；
- 参考输出/严格门禁留接口，不在本 MVP 真跑；
- 不修改 bench/**。

### 5.6 交付格式

每个 Agent 返回：
1. 改动文件
2. 公开函数/类
3. 关键假设
4. TODO
5. 测试命令与结果

---

## 6. 交付格式（每个 Agent 返回）

```text
1. 改动文件
2. 公开函数/类
3. 关键假设
4. 未完成/TODO
5. 测试命令与结果
```
