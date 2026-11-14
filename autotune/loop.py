"""自迭代 harness 主循环：plan → analyze → space.update → propose → rank →
evaluate → memory → surrogate.fit → stop。

设计原则（与 CONTRACT.md §5.5 D 对齐）：

- 不直接起 GPU：评估器必须注入（测试用 ``autotune.tests.fakes.FakeEvaluator``），
  未注入时才懒加载 :class:`autotune.evaluate.Evaluator`。
- A/B/C/E 的 v0.5 模块可能尚未落地：``analyze / surrogate / meta`` 全部懒加载，
  缺失时退化为安全默认（空 lesson / kNN 排序 / 固定方向），**绝不 import 失败**。
- 每轮都把 ``RoundRecord`` 与 ``SpaceSnapshot`` 写入注入的 memory；若 memory
  没有 v0.5 的 ``insert_round / insert_snapshot``，则尝试 ``autotune.memory``
  的模块级函数；再失败就只保留在 ``self.rounds / self.snapshots``（本地审计）。
- 停止条件：max_rounds / budget / consecutive_failures / patience。

公开 API：

    HarnessLoop(...)
    HarnessLoop.run(rounds=None) -> LoopReport
    HarnessLoop._should_stop(state) -> (bool, str)

仅标准库，Python 3.9 兼容。
"""
from __future__ import annotations

import argparse
import inspect
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from autotune import config
from autotune.contracts import (
    Candidate,
    EvalResult,
    Lesson,
    LoopReport,
    Plan,
    Policy,
    RoundRecord,
    RunRecord,
    SpaceSnapshot,
    VERDICT_INVALID,
    VERDICT_OK,
)

DEFAULT_ROUNDS = 3
DEFAULT_PATIENCE = 2
DEFAULT_TOP_K = 5
DEFAULT_N = 24
DEFAULT_SEED = 42

# 停止原因（写进 RoundRecord.stop_reason / LoopReport.stop_reason）
STOP_MAX_ROUNDS = "max_rounds"
STOP_PATIENCE = "patience"
STOP_BUDGET = "budget"
STOP_FAILURES = "consecutive_failures"
STOP_NO_CANDIDATES = "no_candidates"


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------
def utc_now_iso() -> str:
    """当前 UTC 秒级 ISO 时间（与 memory.utc_now_iso 保持一致）。"""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _state_get(state: Any, key: str, default: Any = None) -> Any:
    """同时支持 dict / 对象两种 state 形态。"""
    if isinstance(state, dict):
        return state.get(key, default)
    return getattr(state, key, default)


def _invoke(
    func: Callable[..., Any],
    values: Dict[str, Any],
    positional: Sequence[Any],
) -> Any:
    """按参数名调用函数，兼容 v0.1 与 v0.5 两套签名。

    - 能拿到签名时：只按名字映射；映射不了（存在未知必填参数）才退回位置参数。
    - 拿不到签名时：直接按 ``positional`` 调用。
    - 不使用 ``except TypeError`` 盲目重试，避免函数内部 TypeError 被误吞。
    """
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return func(*positional)

    args: List[Any] = []
    kwargs: Dict[str, Any] = {}
    for param in sig.parameters.values():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        if param.name in values:
            if param.kind == param.POSITIONAL_ONLY:
                args.append(values[param.name])
            else:
                kwargs[param.name] = values[param.name]
        elif param.default is param.empty:
            # 未知必填参数：按位置参数兜底
            return func(*positional)
    return func(*args, **kwargs)


def _as_dict(value: Any) -> Dict[str, Any]:
    """把 Plan/Lesson/SpaceSnapshot 等对象转成 JSON 友好 dict。"""
    if isinstance(value, dict):
        try:
            json.dumps(value)
            return dict(value)
        except (TypeError, ValueError):
            return {str(k): v for k, v in value.items()}
    if hasattr(value, "to_dict") and callable(value.to_dict):
        out = value.to_dict()
        return dict(out) if isinstance(out, dict) else {}
    if hasattr(value, "__dict__"):
        return dict(vars(value))
    return {}


def _record_e2e(record: RunRecord) -> Optional[float]:
    """取 e2e_p99；缺失/非法返回 None。"""
    try:
        value = float((record.metrics or {}).get("e2e_p99"))
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _record_metric(record: RunRecord, key: str) -> Optional[float]:
    try:
        return float((record.metrics or {}).get(key))
    except (TypeError, ValueError):
        return None


def _is_usable(record: RunRecord) -> bool:
    """Pareto / best 只接受 verdict=ok 且 sanity 未显式为 False 的记录。"""
    if record.verdict != VERDICT_OK:
        return False
    if (record.metrics or {}).get("sanity_lossless") is False:
        return False
    return _record_e2e(record) is not None


def _pareto_ids(records: Sequence[RunRecord]) -> List[str]:
    """本地 Pareto：最小化 e2e_p99、vram_peak_gb，最大化 throughput_rps。

    不依赖 :mod:`autotune.report`（该模块属于 Agent B），保证本模块可独立测试。
    """
    usable = [r for r in records if _is_usable(r)]
    front: List[str] = []
    for i, record in enumerate(usable):
        e2e_i = _record_e2e(record) or float("inf")
        vram_i = _record_metric(record, "vram_peak_gb")
        thr_i = _record_metric(record, "throughput_rps")
        dominated = False
        for j, other in enumerate(usable):
            if i == j:
                continue
            e2e_j = _record_e2e(other) or float("inf")
            vram_j = _record_metric(other, "vram_peak_gb")
            thr_j = _record_metric(other, "throughput_rps")
            better_or_equal = e2e_j <= e2e_i
            strictly_better = e2e_j < e2e_i
            if vram_i is not None and vram_j is not None:
                better_or_equal = better_or_equal and vram_j <= vram_i
                strictly_better = strictly_better or vram_j < vram_i
            if thr_i is not None and thr_j is not None:
                better_or_equal = better_or_equal and thr_j >= thr_i
                strictly_better = strictly_better or thr_j > thr_i
            if better_or_equal and strictly_better:
                dominated = True
                break
        if not dominated:
            front.append(record.run_id)
    return front


# ---------------------------------------------------------------------------
# HarnessLoop
# ---------------------------------------------------------------------------
class HarnessLoop:
    """一轮轮“提议 → 评估 → 记忆 → 更新空间”的闭环。"""

    def __init__(
        self,
        db_path: Any = "",
        space: Any = None,
        workload: str = "short_chat",
        evaluator: Any = None,
        proposer: Any = None,
        analyzer: Any = None,
        surrogate: Any = None,
        meta: Any = None,
        memory: Any = None,
        budget_min: int = 90,
        patience: int = DEFAULT_PATIENCE,
        rounds: int = DEFAULT_ROUNDS,
        no_sanity: bool = True,
        fake: bool = False,
        *,
        gpu: int = config.DEFAULT_GPU,
        port: int = config.DEFAULT_PORT,
        top_k: int = DEFAULT_TOP_K,
        n_candidates: int = DEFAULT_N,
        seed: int = DEFAULT_SEED,
        batch_id: Optional[str] = None,
        clock: Optional[Callable[[], float]] = None,
        machine: Optional[Dict[str, Any]] = None,
        workload_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.db_path = str(db_path) if db_path else ""
        self.workload = workload or config.DEFAULT_WORKLOAD
        self.gpu = int(gpu)
        self.port = int(port)
        self.budget_min = int(budget_min)
        self.patience = max(1, int(patience))
        self.rounds = max(0, int(rounds))
        self.no_sanity = bool(no_sanity)
        self.fake = bool(fake)
        self.top_k = max(1, int(top_k))
        self.n_candidates = max(1, int(n_candidates))
        self.seed = int(seed)
        # 每个 HarnessLoop 一个批次前缀，避免不同实验复用 r001_c000 证据目录。
        self.batch_id = str(batch_id or datetime.now().strftime("%Y%m%d_%H%M%S"))
        self._clock = clock or time.monotonic
        self.machine = dict(machine or config.MACHINE)
        if workload_meta is not None:
            self.workload_meta = dict(workload_meta)
        else:
            try:
                from autotune.workloads import load_workload

                profile = load_workload(self.workload)
                self.workload_meta = {
                    "name": profile.name,
                    "mode": profile.mode,
                    "concurrency": profile.concurrency,
                    "limit": profile.limit,
                    "trace": profile.trace,
                }
            except Exception:  # noqa: BLE001 - 未注册负载回退默认
                self.workload_meta = dict(config.WORKLOAD)
        self.workload_meta["name"] = self.workload

        # 注入依赖（懒解析）
        self.space = space
        self.evaluator = evaluator
        self.proposer = proposer
        self.analyzer = analyzer
        self.surrogate = surrogate
        self.meta = meta
        self.memory = memory

        # 审计缓存（即使 DB 写入失败也可读）
        self.rounds_log: List[RoundRecord] = []
        self.snapshots: List[SpaceSnapshot] = []
        self.lessons_log: List[Lesson] = []
        self.records: List[RunRecord] = []
        self.last_report: Optional[LoopReport] = None

        self._space_version = "v0"
        self._last_lessons: List[Lesson] = []

    # -- 依赖解析 ---------------------------------------------------------
    def _get_space(self) -> Any:
        if self.space is not None:
            return self.space
        from autotune.space import Space

        self.space = Space(self.workload)
        return self.space

    def _get_memory(self) -> Any:
        if self.memory is not None:
            return self.memory
        if not self.db_path:
            return None
        try:
            from autotune.memory import Memory

            self.memory = Memory(self.db_path)
        except Exception:  # noqa: BLE001 - DB 不可用时退化为内存审计
            self.memory = None
        return self.memory

    def _get_evaluator(self) -> Any:
        if self.evaluator is not None:
            return self.evaluator
        from autotune.evaluate import Evaluator

        self.evaluator = Evaluator(
            db_path=self.db_path or str(config.DEFAULT_DB),
            workload=self.workload,
            gpu=self.gpu,
            port=self.port,
            budget_min=self.budget_min,
            fake=self.fake,
            sanity=not self.no_sanity,
        )
        return self.evaluator

    def _get_proposer(self) -> Any:
        if self.proposer is not None:
            return self.proposer
        try:
            from autotune.propose import Proposer

            self.proposer = Proposer(self._get_space(), self._get_memory(), self.workload)
        except Exception:  # noqa: BLE001 - 提议器不可用时用 anchors 兜底
            self.proposer = _AnchorProposer(self._get_space())
        return self.proposer

    # -- 阶段 1：plan ------------------------------------------------------
    def _make_plan(
        self,
        state: Dict[str, Any],
        lessons: Optional[List[Lesson]] = None,
        history: Optional[List[RunRecord]] = None,
    ) -> Plan:
        context: Dict[str, Any] = {
            "workload": self.workload,
            "history": list(history or []),
            "lessons": list(lessons or []),
            "budget_min": self.budget_min,
            "max_rounds": self.rounds,
        }
        context.update(state)
        context.setdefault("budget", {})
        if isinstance(context["budget"], dict):
            budget = dict(context["budget"])
            elapsed_min = float(state.get("elapsed_s", 0.0) or 0.0) / 60.0
            budget.setdefault("total_min", self.budget_min)
            budget.setdefault("remaining_min", max(0.0, self.budget_min - elapsed_min))
            context["budget"] = budget

        plan: Any = None
        if self.meta is not None:
            choose = getattr(self.meta, "choose", None)
            if choose is None and callable(self.meta):
                choose = self.meta
            if choose is not None:
                try:
                    plan = _invoke(choose, dict(context, state=context), [context])
                except Exception:  # noqa: BLE001 - meta 失败退回固定方向
                    plan = None
        if isinstance(plan, Plan):
            return plan
        if isinstance(plan, dict):
            data = dict(plan)
            data.setdefault("workload", self.workload)
            data.setdefault("direction", "balanced")
            return Plan.from_dict(data)
        return Plan(
            workload=self.workload,
            direction="balanced",
            explore_ratio=0.2,
            reason="default policy (no meta)",
        )

    def _update_meta(self, plan: Plan, reward: float) -> None:
        """把本轮 reward 反馈给 meta bandit；失败静默（分析不是硬依赖）。"""
        if self.meta is None:
            return
        update = getattr(self.meta, "update", None)
        if update is None:
            return
        try:
            _invoke(
                update,
                {"direction": plan.direction, "reward": reward, "plan": plan},
                [plan.direction, reward],
            )
        except Exception:  # noqa: BLE001 - meta 反馈失败不影响主循环
            return

    # -- 阶段 2：analyze ---------------------------------------------------
    def _history(self) -> List[RunRecord]:
        rows: List[RunRecord] = []
        memory = self.memory
        if memory is not None:
            try:
                rows = list(memory.query(self.workload, k=64) or [])
            except Exception:  # noqa: BLE001
                rows = []
        merged: Dict[str, RunRecord] = {}
        for record in rows:
            merged[record.run_id] = record
        for record in self.records:
            merged[record.run_id] = record
        return list(merged.values())

    def _best_record(self) -> Optional[RunRecord]:
        usable = [r for r in self._history() if _is_usable(r)]
        if not usable:
            return None
        return min(usable, key=lambda r: (_record_e2e(r) or float("inf"), r.run_id))

    def _extract_lessons(
        self,
        records: List[RunRecord],
        baseline: Optional[RunRecord],
        round_id: str,
    ) -> List[Lesson]:
        extractor: Any = None
        if self.analyzer is not None:
            extractor = getattr(self.analyzer, "extract_lessons", None)
            if extractor is None and callable(self.analyzer):
                extractor = self.analyzer
        if extractor is None:
            try:
                from autotune import analyze as analyze_mod  # 懒加载，可能尚未落地

                extractor = getattr(analyze_mod, "extract_lessons", None)
            except Exception:  # noqa: BLE001 - 模块不存在时安全降级
                extractor = None
        if extractor is None:
            return []

        values = {
            "records": records,
            "runs": records,
            "baseline": baseline,
            "round_id": round_id,
            "round": round_id,
        }
        try:
            raw = _invoke(extractor, values, [records, baseline, round_id])
        except Exception:  # noqa: BLE001 - 分析失败不拖垮主循环
            return []

        out: List[Lesson] = []
        for index, item in enumerate(raw or []):
            lesson = _coerce_lesson(item, round_id, index)
            if lesson is not None:
                out.append(lesson)
        return out

    # -- 阶段 3：space.update ---------------------------------------------
    def _update_space(
        self,
        lessons: List[Lesson],
        records: List[RunRecord],
        previous_version: str,
    ) -> SpaceSnapshot:
        space = self._get_space()
        update = getattr(space, "update", None)
        snapshot: Any = None
        if update is not None:
            values = {"lessons": lessons, "history": records, "records": records}
            try:
                snapshot = _invoke(update, values, [lessons])
            except Exception:  # noqa: BLE001 - Space v0.5 未就绪时手工建快照
                snapshot = None
        if isinstance(snapshot, SpaceSnapshot):
            version = snapshot.version or self._next_version(previous_version)
            self._space_version = version
            return SpaceSnapshot(
                version=version,
                parent=snapshot.parent or previous_version,
                space=dict(snapshot.space or self._space_state()),
                change_reason=snapshot.change_reason or _lessons_reason(lessons),
                created_at=snapshot.created_at or utc_now_iso(),
            )
        if isinstance(snapshot, dict):
            data = dict(snapshot)
            data.setdefault("version", self._next_version(previous_version))
            data.setdefault("parent", previous_version)
            data.setdefault("space", self._space_state())
            data.setdefault("change_reason", _lessons_reason(lessons))
            data.setdefault("created_at", utc_now_iso())
            try:
                coerced = SpaceSnapshot.from_dict(data)
            except TypeError:
                coerced = None
            if coerced is not None:
                self._space_version = coerced.version
                return coerced

        version = self._next_version(previous_version)
        self._space_version = version
        return SpaceSnapshot(
            version=version,
            parent=previous_version,
            space=self._space_state(),
            change_reason=_lessons_reason(lessons),
            created_at=utc_now_iso(),
        )

    def _next_version(self, previous: str) -> str:
        try:
            number = int(str(previous).lstrip("v") or 0) + 1
        except (TypeError, ValueError):
            number = len(self.snapshots) + 1
        return "v%d" % number

    def _space_state(self) -> Dict[str, Any]:
        """快照里保存的可审计空间状态（权重/方向/锚点）。"""
        state: Dict[str, Any] = {"workload": self.workload}
        space = self._get_space()
        anchors: List[Dict[str, Any]] = []
        try:
            anchors = [policy.to_dict() for policy in space.anchors() if isinstance(policy, Policy)]
        except Exception:  # noqa: BLE001
            anchors = []
        state["anchors"] = anchors
        for attr in ("weights", "state", "preferences", "frozen", "forced", "directions"):
            value = getattr(space, attr, None)
            if value is None:
                continue
            try:
                json.dumps(value)
            except (TypeError, ValueError):
                continue
            state[attr] = value
        return state

    # -- 阶段 4：propose / rank -------------------------------------------
    def _propose(self, lessons: List[Lesson], round_id: str = "") -> List[Candidate]:
        proposer = self._get_proposer()
        build = getattr(proposer, "build", None)
        if build is None:
            candidates = _fallback_candidates(self._get_space(), self.n_candidates)
        else:
            values = {
                "space": self._get_space(),
                "memory": self._get_memory(),
                "mem": self._get_memory(),
                "lessons": lessons,
                "n": self.n_candidates,
                "limit": self.n_candidates,
                "seed": self.seed,
            }
            try:
                candidates = _invoke(build, values, [self.n_candidates, self.seed])
            except Exception:  # noqa: BLE001 - 提议器异常时用 anchors 兜底
                candidates = _fallback_candidates(self._get_space(), self.n_candidates)
        out = [c for c in (candidates or []) if isinstance(c, Candidate)]
        # 每轮给 candidate.id 加批次 + 轮次前缀：真实 evaluator 的 run_id 由
        # candidate.id 生成，不加前缀会导致跨轮/跨实验覆盖 evidence。
        prefix = self.batch_id
        if round_id:
            prefix = f"{prefix}_{round_id}" if prefix else round_id
        if prefix:
            prefixed: List[Candidate] = []
            for candidate in out:
                if candidate.id.startswith(prefix + "_"):
                    prefixed.append(candidate)
                    continue
                clone = Candidate.from_dict(candidate.to_dict())
                clone.id = f"{prefix}_{candidate.id}"
                prefixed.append(clone)
            out = prefixed
        return out

    def _rank(self, candidates: List[Candidate]) -> List[Candidate]:
        if not candidates:
            return []
        proposer = self._get_proposer()
        rank = getattr(proposer, "rank", None)
        if rank is None:
            return candidates[: self.top_k]
        values = {
            "candidates": candidates,
            "cands": candidates,
            "surrogate": self.surrogate,
            "top_k": self.top_k,
            "k": self.top_k,
        }
        try:
            ranked = _invoke(rank, values, [candidates, self.surrogate, self.top_k])
        except Exception:  # noqa: BLE001 - 排序失败时按原顺序截断
            return candidates[: self.top_k]
        ranked = [c for c in (ranked or []) if isinstance(c, Candidate)]
        return ranked[: self.top_k] if ranked else candidates[: self.top_k]

    # -- 阶段 5：evaluate / memory ---------------------------------------
    def _evaluate(self, candidates: List[Candidate]) -> Tuple[List[EvalResult], List[RunRecord]]:
        evaluator = self._get_evaluator()
        results: List[EvalResult] = []
        records: List[RunRecord] = []
        for candidate in candidates:
            result = self._evaluate_one(evaluator, candidate)
            results.append(result)
            records.append(self._make_run_record(candidate, result))
        return results, records

    def _evaluate_one(self, evaluator: Any, candidate: Candidate) -> EvalResult:
        evaluate = getattr(evaluator, "evaluate", None)
        if evaluate is None and callable(evaluator):
            evaluate = evaluator
        if evaluate is None:
            return _eval_error(candidate, "evaluator 既没有 evaluate() 也不可调用")
        try:
            result = evaluate(candidate)
            if isinstance(result, EvalResult):
                return result
            if isinstance(result, dict):
                data = dict(result)
                data.setdefault("candidate_id", candidate.id)
                data.setdefault("run_id", "cand_%s" % candidate.id)
                data.setdefault("verdict", VERDICT_INVALID)
                return EvalResult.from_dict(data)
            return _eval_error(
                candidate, "evaluator.evaluate 返回了非法类型 %s" % type(result).__name__
            )
        except Exception as exc:  # noqa: BLE001 - 单次失败不中断整轮
            return _eval_error(candidate, str(exc))

    def _make_run_record(self, candidate: Candidate, result: EvalResult) -> RunRecord:
        try:
            from autotune.memory import make_record

            record = make_record(candidate, result, self.workload_meta, self.machine)
        except Exception:  # noqa: BLE001 - memory 模块不可用时手工构造
            record = RunRecord(
                run_id=str(result.run_id),
                ts=utc_now_iso(),
                machine=dict(self.machine),
                workload=dict(self.workload_meta),
                policy=candidate.policy.to_dict(),
                argv=list(result.argv or []),
                metrics=dict(result.metrics or {}),
                verdict=str(result.verdict),
                artifacts=dict(result.artifacts or {}),
                budget=dict(result.budget or {}),
            )
        self.records.append(record)
        return record

    def _persist_records(self, records: List[RunRecord]) -> None:
        memory = self._get_memory()
        if memory is None:
            return
        for record in records:
            try:
                memory.insert(record)
            except Exception:  # noqa: BLE001 - 单条写失败不阻塞
                continue

    def _fit_surrogate(self, records: List[RunRecord]) -> bool:
        if self.surrogate is None:
            return False
        fit = getattr(self.surrogate, "fit", None)
        if fit is None:
            return False
        try:
            _invoke(fit, {"records": records, "runs": records}, [records])
            return True
        except Exception:  # noqa: BLE001
            return False

    # -- 阶段 6：停止 ------------------------------------------------------
    def _should_stop(self, state: Any) -> Tuple[bool, str]:
        """返回 (stop, reason)。

        state 需要（dict 或对象属性）：
        ``rounds_done / max_rounds / elapsed_s / budget_s /
        consecutive_failures / no_improve_rounds / patience``。
        """
        rounds_done = int(_state_get(state, "rounds_done", 0) or 0)
        max_rounds = int(_state_get(state, "max_rounds", self.rounds) or 0)
        elapsed_s = float(_state_get(state, "elapsed_s", 0.0) or 0.0)
        budget_s = float(_state_get(state, "budget_s", 0.0) or 0.0)
        failures = int(_state_get(state, "consecutive_failures", 0) or 0)
        no_improve = int(_state_get(state, "no_improve_rounds", 0) or 0)
        patience = max(1, int(_state_get(state, "patience", self.patience) or 1))

        if rounds_done >= max_rounds:
            return True, STOP_MAX_ROUNDS
        if budget_s > 0 and elapsed_s >= budget_s:
            return True, STOP_BUDGET
        if failures >= patience:
            return True, STOP_FAILURES
        if no_improve >= patience:
            return True, STOP_PATIENCE
        return False, ""

    # -- 主循环 -----------------------------------------------------------
    def run(self, rounds: Optional[int] = None) -> LoopReport:
        """执行至多 ``rounds`` 轮，返回 :class:`LoopReport`。"""
        max_rounds = self.rounds if rounds is None else max(0, int(rounds))
        self._get_space()
        self._get_memory()

        report = LoopReport()
        started = self._clock()
        budget_s = max(0.0, self.budget_min * 60.0)
        best_e2e: Optional[float] = None
        no_improve = 0
        consecutive_failures = 0
        state: Dict[str, Any] = {}

        if max_rounds <= 0:
            report.stop_reason = STOP_MAX_ROUNDS
            self.last_report = report
            return report

        for index in range(1, max_rounds + 1):
            round_id = "r%03d" % index
            started_at = utc_now_iso()
            history = self._history()
            plan = self._make_plan(state, lessons=self._last_lessons, history=history)
            baseline = self._best_record()
            best_before = best_e2e
            lessons = self._extract_lessons(history, baseline, round_id)

            snapshot = self._update_space(lessons, history, self._space_version)
            self._write_snapshot(snapshot)

            candidates = self._propose(lessons, round_id)
            ranked = self._rank(candidates)

            results: List[EvalResult] = []
            records: List[RunRecord] = []
            if ranked:
                results, records = self._evaluate(ranked)
                self._persist_records(records)
            else:
                # 提议器完全失效：记录本轮并停止，避免空转
                consecutive_failures += 1

            fitted = self._fit_surrogate(self._history())
            ok_records = [r for r in records if _is_usable(r)]

            round_best: Optional[float] = None
            for record in ok_records:
                value = _record_e2e(record)
                if value is not None and (round_best is None or value < round_best):
                    round_best = value
            if round_best is not None and (best_e2e is None or round_best < best_e2e - 1e-9):
                best_e2e = round_best
                no_improve = 0
            else:
                no_improve += 1

            if records and not ok_records:
                consecutive_failures += 1
            elif ok_records:
                consecutive_failures = 0

            reward = _round_reward(best_before, round_best)
            self._update_meta(plan, reward)

            self._last_lessons = list(lessons)
            elapsed_s = max(0.0, self._clock() - started)
            stop, reason = self._should_stop(
                {
                    "rounds_done": index,
                    "max_rounds": max_rounds,
                    "elapsed_s": elapsed_s,
                    "budget_s": budget_s,
                    "consecutive_failures": consecutive_failures,
                    "no_improve_rounds": no_improve,
                    "patience": self.patience,
                }
            )
            if not ranked:
                stop, reason = True, STOP_NO_CANDIDATES

            round_record = RoundRecord(
                round_id=round_id,
                workload=self.workload,
                plan=_as_dict(plan),
                space_version=snapshot.version,
                candidates=[c.id for c in candidates],
                evaluated=[r.candidate_id for r in results],
                lessons=[lesson.lesson_id for lesson in lessons],
                stop_reason=reason if stop else None,
                budget={
                    "index": index,
                    "batch_id": self.batch_id,
                    "elapsed_s": round(elapsed_s, 3),
                    "budget_min": self.budget_min,
                    "candidates": len(candidates),
                    "ranked": len(ranked),
                    "evaluated": len(results),
                    "ok": len(ok_records),
                    "no_improve_rounds": no_improve,
                    "consecutive_failures": consecutive_failures,
                    "surrogate_fit": fitted,
                },
                started_at=started_at,
                finished_at=utc_now_iso(),
            )
            self._write_round(round_record)
            report.rounds.append(round_record)
            for lesson in lessons:
                if all(existing.lesson_id != lesson.lesson_id for existing in self.lessons_log):
                    self.lessons_log.append(lesson)

            state = {
                "rounds_done": index,
                "max_rounds": max_rounds,
                "elapsed_s": elapsed_s,
                "budget_s": budget_s,
                "consecutive_failures": consecutive_failures,
                "no_improve_rounds": no_improve,
                "patience": self.patience,
                "best_e2e_p99": best_e2e,
            }
            if stop:
                report.stop_reason = reason
                break

        if not report.stop_reason:
            # 正常跑满轮数（循环没有 break）
            report.stop_reason = STOP_MAX_ROUNDS if len(report.rounds) >= max_rounds else ""

        all_records = self._history()
        best = None
        for record in all_records:
            if not _is_usable(record):
                continue
            if best is None or (_record_e2e(record) or float("inf")) < (_record_e2e(best) or float("inf")):
                best = record
        report.best_run_id = best.run_id if best is not None else None
        report.pareto = _pareto_ids(all_records)
        report.lessons = list(self.lessons_log)
        self.last_report = report
        return report

    # -- 轮次/快照落库 ----------------------------------------------------
    def _write_round(self, record: RoundRecord) -> None:
        self.rounds_log.append(record)
        target = self._get_memory()
        if target is not None:
            writer = getattr(target, "insert_round", None)
            if writer is not None:
                try:
                    writer(record)
                    return
                except Exception:  # noqa: BLE001 - 退化为模块级函数
                    pass
        try:
            from autotune import memory as memory_mod

            writer = getattr(memory_mod, "insert_round", None)
            if writer is not None and self.db_path:
                writer(self.db_path, record)
        except Exception:  # noqa: BLE001 - v0.5 表未就绪时只保留内存审计
            pass

    def _write_snapshot(self, snapshot: SpaceSnapshot) -> None:
        self.snapshots.append(snapshot)
        target = self._get_memory()
        if target is not None:
            writer = getattr(target, "insert_snapshot", None)
            if writer is not None:
                try:
                    writer(snapshot)
                    return
                except Exception:  # noqa: BLE001
                    pass
        try:
            from autotune import memory as memory_mod

            writer = getattr(memory_mod, "insert_snapshot", None)
            if writer is not None and self.db_path:
                writer(self.db_path, snapshot)
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------
# 安全兜底实现
# ---------------------------------------------------------------------------
class _AnchorProposer:
    """propose.py 不可用时的最小提议器：只返回 anchors。"""

    def __init__(self, space: Any) -> None:
        self.space = space

    def build(self, n: int = DEFAULT_N, seed: int = DEFAULT_SEED) -> List[Candidate]:
        return _fallback_candidates(self.space, n)

    def rank(self, candidates: List[Candidate], top_k: int = DEFAULT_TOP_K) -> List[Candidate]:
        return list(candidates[:top_k])


def _fallback_candidates(space: Any, n: int) -> List[Candidate]:
    policies: List[Policy] = []
    try:
        policies = [p for p in space.anchors() if isinstance(p, Policy)]
    except Exception:  # noqa: BLE001
        policies = [Policy()]
    out: List[Candidate] = []
    for index, policy in enumerate(policies[: max(1, n)]):
        out.append(
            Candidate(
                id="c%03d" % index,
                policy=policy,
                source="anchor",
                reason="fallback anchor",
            )
        )
    return out


def _round_reward(best_before: Optional[float], round_best: Optional[float]) -> float:
    """把本轮最好 e2e 换算成 [-1, 1] 的 bandit reward。"""
    if round_best is None:
        return -1.0
    if best_before is None or best_before <= 0:
        return 0.0
    reward = (best_before - round_best) / max(abs(best_before), 1e-9)
    return max(-1.0, min(1.0, reward))


def _eval_error(candidate: Candidate, message: str) -> EvalResult:
    """评估器抛异常时的可审计占位结果（verdict=invalid）。"""
    return EvalResult(
        run_id="evalerr_%s" % candidate.id,
        candidate_id=candidate.id,
        verdict=VERDICT_INVALID,
        metrics={},
        artifacts={"error": True},
        budget={},
        argv=[],
        error="evaluator_error: %s" % message,
    )


def _coerce_lesson(item: Any, round_id: str, index: int) -> Optional[Lesson]:
    if isinstance(item, Lesson):
        lesson = item
    elif isinstance(item, dict):
        data = dict(item)
        data.setdefault("lesson_id", "%s_l%03d" % (round_id, index))
        data.setdefault("round_id", round_id)
        data.setdefault("kind", "predictor_bias")
        data.setdefault("condition", "")
        data.setdefault("action", "")
        data.setdefault("expected_effect", "")
        try:
            lesson = Lesson.from_dict(data)
        except TypeError:
            return None
    else:
        return None
    lesson.round_id = lesson.round_id or round_id
    lesson.lesson_id = lesson.lesson_id or "%s_l%03d" % (round_id, index)
    lesson.ts = lesson.ts or utc_now_iso()
    return lesson


def _lessons_reason(lessons: Sequence[Lesson]) -> str:
    if not lessons:
        return "no lessons"
    kinds = []
    for lesson in lessons:
        if lesson.kind not in kinds:
            kinds.append(lesson.kind)
    return "lessons: " + ", ".join(kinds)


# ---------------------------------------------------------------------------
# CLI（供 orchestrator 的默认 runner 调用：python -m autotune.loop）
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="autotune.loop", description="自迭代 harness 主循环（可离线 fake）"
    )
    parser.add_argument("--db", default=str(config.DEFAULT_DB))
    parser.add_argument("--workload", default=config.DEFAULT_WORKLOAD)
    parser.add_argument("--gpu", type=int, default=config.DEFAULT_GPU)
    parser.add_argument("--port", type=int, default=config.DEFAULT_PORT)
    parser.add_argument("--budget-min", type=int, default=config.DEFAULT_BUDGET_MIN)
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--top", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--n", type=int, default=DEFAULT_N)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--batch-id", default="", help="证据批次前缀；默认按时间生成")
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--no-sanity", action="store_true")
    parser.add_argument(
        "--out", default=str(config.RUNS_DIR / "loop" / "report.json")
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)

    from autotune.evaluate import Evaluator
    from autotune.memory import Memory
    from autotune.space import Space

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(args.db).parent.mkdir(parents=True, exist_ok=True)

    evaluator = Evaluator(
        db_path=args.db,
        workload=args.workload,
        gpu=args.gpu,
        port=args.port,
        budget_min=args.budget_min,
        fake=args.fake,
        sanity=not args.no_sanity,
    )
    loop = HarnessLoop(
        db_path=args.db,
        space=Space(args.workload),
        workload=args.workload,
        evaluator=evaluator,
        memory=Memory(args.db),
        budget_min=args.budget_min,
        patience=args.patience,
        rounds=args.rounds,
        no_sanity=args.no_sanity,
        fake=args.fake,
        gpu=args.gpu,
        port=args.port,
        top_k=args.top,
        n_candidates=args.n,
        seed=args.seed,
        batch_id=args.batch_id or None,
    )
    report = loop.run(rounds=args.rounds)
    payload = {
        "report": report.to_dict(),
        "rounds": [record.to_dict() for record in loop.rounds_log],
        "snapshots": [snapshot.to_dict() for snapshot in loop.snapshots],
        "lessons": [lesson.to_dict() for lesson in loop.lessons_log],
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[ok] %d rounds, stop=%s -> %s" % (len(report.rounds), report.stop_reason, out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
