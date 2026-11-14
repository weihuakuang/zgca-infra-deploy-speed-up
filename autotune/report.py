"""报告渲染（CONTRACT.md §4.4）。

产物：
- ``<out_path>``：人读 Markdown；
- ``<out_dir>/report.json``：机器读 JSON（记录、Pareto、失败签名、建议）。

所有指标读取都容忍 str / 中文单位 / 缺失键；缺 baseline 时 Δ 一律 ``n/a``，
不做除零。
"""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from autotune import config
from autotune.contracts import (
    VERDICT_BOOT_FAIL,
    VERDICT_INVALID,
    VERDICT_LOSSLESS_FAIL,
    VERDICT_OK,
    VERDICT_OOM,
    VERDICT_SKIPPED,
    VERDICT_TIMEOUT,
    Policy,
    RunRecord,
)

TITLE = "autotune MVP 报告"

_NUM_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")

FAILURE_LABELS = {
    "oom": "OOM",
    "boot_fail": "启动失败",
    "timeout": "replay 超时",
    "lossless_fail": "sanity 不一致",
    "invalid": "配置非法",
    "high_tail": "E2E 尾部偏高",
    "low_throughput": "吞吐偏低",
    "prefix_miss": "prefix 命中率低",
    "request_failures": "请求失败",
}

HONESTY_LINES = [
    "指标口径来自本轮 replay；如果 meta.fake 为 true，则所有数字均为 fake evaluator 的合成结果，"
    "只能用于离线闭环/流程验证，不能当作真实部署性能结论。",
    "sanity 无损（4 条固定 prompt、greedy 对比）只是本轮附加检查，**不是**正式的无损门禁；"
    "Pareto 只按 verdict=ok 且 metrics.sanity_lossless 不为 false 过滤。",
    "共享机器上的单次测量有波动；跨候选比较前建议对 Pareto 前列做 repeat≥2 复测。",
]


# ---------------------------------------------------------------------------
# 数值 / 格式化工具
# ---------------------------------------------------------------------------
def _num(value: Any) -> Optional[float]:
    """宽松解析指标值；解析失败返回 None（不抛异常）。"""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            out = float(value)
        except (TypeError, ValueError):
            return None
        return out if out == out and abs(out) != float("inf") else None
    if isinstance(value, str):
        match = _NUM_RE.search(value.replace(",", "").replace("_", ""))
        if not match:
            return None
        try:
            return float(match.group(0))
        except ValueError:
            return None
    return None


def _fmt(value: Any, digits: int = 1, suffix: str = "") -> str:
    number = _num(value)
    if number is None:
        return "n/a"
    return f"{number:.{digits}f}{suffix}"


def _metric(record: RunRecord, key: str) -> Optional[float]:
    metrics = record.metrics if isinstance(record.metrics, dict) else {}
    return _num(metrics.get(key))


def _policy_of(record: RunRecord) -> Policy:
    try:
        return Policy.from_dict(record.policy or {})
    except Exception:  # noqa: BLE001
        return Policy()


def _policy_short(record: RunRecord) -> str:
    policy = _policy_of(record)
    return (
        f"{policy.block_size}/{policy.max_num_seqs}/{policy.max_num_batched_tokens}/"
        f"{policy.gpu_memory_utilization:g}/"
        f"prefix:{'on' if policy.enable_prefix_caching else 'off'}/"
        f"off:{policy.kv_offloading_size_gib:g}"
    )


def _md_cell(value: Any) -> str:
    text = str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _source_of(record: RunRecord) -> str:
    artifacts = record.artifacts if isinstance(record.artifacts, dict) else {}
    for key in ("source", "candidate_source"):
        value = artifacts.get(key)
        if isinstance(value, str) and value:
            return value
    # fallback：从 run_id 前缀猜，再不行按默认 baseline 参数标注
    for prefix in ("anchor", "baseline", "mutation", "diverse", "random"):
        if record.run_id.startswith(prefix):
            return prefix
    if _is_default_baseline(_policy_of(record)):
        return "baseline"
    return "record"


def _evidence_of(record: RunRecord) -> str:
    artifacts = record.artifacts if isinstance(record.artifacts, dict) else {}
    for key in ("run_dir", "summary", "summary_path", "evidence", "path", "report", "config"):
        value = artifacts.get(key)
        if isinstance(value, str) and value:
            return value
    for value in artifacts.values():
        if isinstance(value, str) and ("/" in value or value.endswith((".json", ".md", ".log"))):
            return value
    return "n/a"


def _machine_text(machine: Any) -> str:
    if isinstance(machine, dict):
        ident = machine.get("id") or machine.get("name") or "machine"
        gpu = machine.get("gpu") or ""
        count = machine.get("gpu_count")
        vram = machine.get("vram_gb")
        parts = [str(ident)]
        if gpu:
            parts.append(f"{gpu} ×{count}" if count else str(gpu))
        if vram:
            parts.append(f"{vram}GB")
        return " · ".join(parts)
    if machine is None:
        return "n/a"
    return str(machine)


def _workload_text(workload: Any) -> str:
    if isinstance(workload, dict):
        name = workload.get("name") or workload.get("workload") or "workload"
        parts = [str(name)]
        for key in ("mode", "concurrency", "limit", "repeat"):
            if workload.get(key) is not None:
                parts.append(f"{key}={workload[key]}")
        trace = workload.get("trace")
        if trace:
            parts.append(f"trace={Path(str(trace)).name}")
        return " · ".join(parts)
    if workload is None:
        return "n/a"
    return str(workload)


def _budget_text(meta: Dict[str, Any]) -> str:
    budget = meta.get("budget")
    if isinstance(budget, dict):
        return ", ".join(f"{k}={v}" for k, v in budget.items()) or "n/a"
    if budget is not None:
        return str(budget)
    minutes = _num(meta.get("budget_min"))
    if minutes is not None:
        return f"{minutes:g} min"
    return "n/a"


# ---------------------------------------------------------------------------
# baseline / Δ
# ---------------------------------------------------------------------------
def _is_default_baseline(policy: Policy) -> bool:
    return (
        policy.block_size == 16
        and policy.max_num_seqs == 64
        and policy.max_num_batched_tokens == 8192
        and abs(policy.gpu_memory_utilization - 0.85) < 1e-6
        and policy.enable_prefix_caching is True
        and float(policy.kv_offloading_size_gib) == 0.0
    )


def _is_workload_baseline(record: RunRecord) -> bool:
    """该记录是否等于它所属 workload 的 baseline anchor。

    agent_tool / long_context 的 baseline 不是全局默认策略（block 64 / max_model_len 32K），
    只看 :func:`_is_default_baseline` 会把它们漏掉，导致整批 Δ 变成 n/a。
    """
    workload = record.workload if isinstance(record.workload, dict) else {}
    name = workload.get("name")
    if not name:
        return False
    try:
        from autotune.space import anchors

        return _policy_of(record).canonical() == anchors(str(name))[0].canonical()
    except Exception:  # noqa: BLE001 - 未知 workload / 坏记录不参与 baseline 判定
        return False


def _baseline_record(records: Sequence[RunRecord]) -> Optional[RunRecord]:
    """优先 artifacts 标记，其次默认 baseline 参数 / workload baseline anchor，最后第一个 ok 记录。"""
    for record in records:
        artifacts = record.artifacts if isinstance(record.artifacts, dict) else {}
        if artifacts.get("baseline") is True:
            return record
    for record in records:
        if _source_of(record) == "baseline":
            return record
    for record in records:
        if record.verdict == VERDICT_OK and (
            _is_default_baseline(_policy_of(record)) or _is_workload_baseline(record)
        ):
            return record
    return None


def _delta_text(record: RunRecord, baseline: Optional[RunRecord]) -> str:
    if baseline is None:
        return "n/a"
    if record.run_id == baseline.run_id:
        return "baseline"
    base_e2e = _metric(baseline, "e2e_p99")
    value = _metric(record, "e2e_p99")
    if base_e2e is None or value is None or base_e2e <= 0:
        return "n/a"
    delta = (value - base_e2e) / base_e2e * 100.0
    return f"{delta:+.1f}%"


# ---------------------------------------------------------------------------
# Pareto
# ---------------------------------------------------------------------------
def _pareto_rows(records: Sequence[RunRecord]) -> List[Tuple[RunRecord, float, float, float]]:
    """返回 (record, e2e_p99, throughput_rps, vram_peak_gb)。缺失 VRAM 按 +inf。"""
    rows: List[Tuple[RunRecord, float, float, float]] = []
    seen = set()
    for record in records:
        if record.verdict != VERDICT_OK:
            continue
        metrics = record.metrics if isinstance(record.metrics, dict) else {}
        if metrics.get("sanity_lossless") is False:
            continue
        e2e = _num(metrics.get("e2e_p99"))
        throughput = _num(metrics.get("throughput_rps"))
        if e2e is None or throughput is None:
            continue
        vram = _num(metrics.get("vram_peak_gb"))
        if vram is None:
            vram = float("inf")
        if record.run_id in seen:
            continue
        seen.add(record.run_id)
        rows.append((record, e2e, throughput, vram))
    return rows


def pareto_front(records: List[RunRecord]) -> List[RunRecord]:
    """最小化 e2e_p99 / vram_peak_gb，最大化 throughput_rps。

    仅考虑 verdict=ok 且 metrics.sanity_lossless 不为 False 的记录；
    其他维度缺失时按“不可比较”跳过（VRAM 缺失视为 +inf）。
    """
    rows = _pareto_rows(records)
    tol = 1e-9
    front: List[Tuple[RunRecord, float, float, float]] = []
    for index, (record, e2e, throughput, vram) in enumerate(rows):
        dominated = False
        for other_index, (_, other_e2e, other_tp, other_vram) in enumerate(rows):
            if other_index == index:
                continue
            no_worse = (
                other_e2e <= e2e + tol
                and other_tp >= throughput - tol
                and other_vram <= vram + tol
            )
            strictly_better = (
                other_e2e < e2e - tol
                or other_tp > throughput + tol
                or other_vram < vram - tol
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            front.append((record, e2e, throughput, vram))

    front.sort(key=lambda item: (item[1], -item[2], item[0].run_id))
    return [item[0] for item in front]


# ---------------------------------------------------------------------------
# 失败签名
# ---------------------------------------------------------------------------
def _failure_signatures(records: Sequence[RunRecord]) -> Dict[str, List[str]]:
    signatures: Dict[str, List[str]] = {}

    def add(kind: str, record: RunRecord) -> None:
        signatures.setdefault(kind, [])
        if record.run_id not in signatures[kind]:
            signatures[kind].append(record.run_id)

    ok_records = [r for r in records if r.verdict == VERDICT_OK]
    e2e_values = [v for v in (_metric(r, "e2e_p99") for r in ok_records) if v and v > 0]
    tp_values = [v for v in (_metric(r, "throughput_rps") for r in ok_records) if v and v > 0]
    best_e2e = min(e2e_values) if e2e_values else None
    best_tp = max(tp_values) if tp_values else None

    for record in records:
        verdict = record.verdict
        if verdict == VERDICT_OOM:
            add("oom", record)
        elif verdict == VERDICT_BOOT_FAIL:
            add("boot_fail", record)
        elif verdict == VERDICT_TIMEOUT:
            add("timeout", record)
        elif verdict == VERDICT_LOSSLESS_FAIL:
            add("lossless_fail", record)
        elif verdict in (VERDICT_INVALID, VERDICT_SKIPPED):
            add("invalid", record)

        metrics = record.metrics if isinstance(record.metrics, dict) else {}
        failures = _num(metrics.get("failures"))
        if failures is not None and failures > 0:
            add("request_failures", record)

        if verdict != VERDICT_OK:
            continue
        # baseline 是参照，不参与“尾部偏高/吞吐偏低”的失败归因
        artifacts = record.artifacts if isinstance(record.artifacts, dict) else {}
        if (
            artifacts.get("baseline") is True
            or _is_default_baseline(_policy_of(record))
            or _is_workload_baseline(record)
        ):
            continue
        e2e = _metric(record, "e2e_p99")
        if best_e2e and e2e is not None and e2e > best_e2e * 1.5:
            add("high_tail", record)
        throughput = _metric(record, "throughput_rps")
        if best_tp and throughput is not None and throughput < best_tp * 0.8:
            add("low_throughput", record)

        policy = _policy_of(record)
        if policy.enable_prefix_caching:
            for key in ("prefix_hit_rate", "prefix_cache_hit_rate", "cache_hit_rate"):
                hit = _num(metrics.get(key))
                if hit is not None:
                    fraction = hit / 100.0 if hit > 1.0 else hit
                    if fraction < 0.3:
                        add("prefix_miss", record)
                    break
    return signatures


# ---------------------------------------------------------------------------
# 下一轮建议
# ---------------------------------------------------------------------------
def next_suggestions(records: List[RunRecord]) -> List[str]:
    """基于失败签名给出 3–5 条可执行建议。"""
    signatures = _failure_signatures(records)
    suggestions: List[str] = []

    def ids(kind: str, limit: int = 3) -> str:
        return ", ".join(signatures.get(kind, [])[:limit]) or "-"

    if "oom" in signatures:
        suggestions.append(
            f"OOM 命中 {len(signatures['oom'])} 次（{ids('oom')}）：把 gpu_memory_utilization 降到 0.80/0.78，"
            "max_num_seqs 压到 ≤64，并把 max_num_batched_tokens 固定 8192 后重测这些 id。"
        )
    if "boot_fail" in signatures:
        suggestions.append(
            f"启动失败 {len(signatures['boot_fail'])} 次（{ids('boot_fail')}）：先看 run_dir 里的 launch log，"
            "核对端口/显存占用，再单独复跑一条 baseline 确认环境干净。"
        )
    if "timeout" in signatures:
        suggestions.append(
            f"replay 超时 {len(signatures['timeout'])} 次（{ids('timeout')}）：把 --limit 降到 60、"
            "并发降到 32 先跑通，再逐档恢复，避免把超时误判成慢。"
        )
    if "lossless_fail" in signatures:
        suggestions.append(
            f"sanity 不一致 {len(signatures['lossless_fail'])} 次（{ids('lossless_fail')}）：优先检查 max_num_batched_tokens "
            "和 block_size 是否触发实现差异；若确认只是数值噪声，在报告里显式标注，不要当作无损证据。"
        )
    if "invalid" in signatures:
        suggestions.append(
            f"配置非法 {len(signatures['invalid'])} 次（{ids('invalid')}）：先跑 Space.validate，把非法组合从搜索空间剔除，"
            "不要让它们占用 GPU 预算。"
        )
    if "high_tail" in signatures:
        suggestions.append(
            f"E2E 尾部偏高（{ids('high_tail')}）：在这些候选附近下调 max_num_seqs 或提高 gpu_memory_utilization，"
            "并开 prefix caching 以压 p99。"
        )
    if "low_throughput" in signatures:
        suggestions.append(
            f"吞吐偏低（{ids('low_throughput')}）：把 max_num_seqs 提到 96/128、max_num_batched_tokens 提到 16384，"
            "同时确认没有 OOM 后再比吞吐。"
        )
    if "prefix_miss" in signatures:
        suggestions.append(
            f"prefix 命中率低（{ids('prefix_miss')}）：确认 trace 的共享前缀长度与 enable_prefix_caching，"
            "必要时固定 block_size=16 重测以排除缓存碎片影响。"
        )
    if "request_failures" in signatures:
        suggestions.append(
            f"存在请求失败（{ids('request_failures')}）：先看 failures 的 HTTP 状态分布，"
            "排除 429/连接重置后再谈 p99。"
        )

    if len(suggestions) < 3:
        suggestions.append(
            "沿当前 Pareto 前沿做局部变异：对第 1 名只改 1 个字段（seqs 或 gpu_memory_utilization），"
            "每轮保留 baseline 作为对照。"
        )
    if len(suggestions) < 4:
        suggestions.append(
            "对 Pareto 前 2 名做 repeat≥2 复测，报告均值与极差；单次测量差异小于极差时不要调整结论。"
        )
    if len(suggestions) < 5:
        suggestions.append(
            "把本轮失败签名写回 lessons 表，下一轮 build 时优先从历史 top-6 出发并避开已失败区域。"
        )

    return suggestions[:5]


# ---------------------------------------------------------------------------
# JSON / DB
# ---------------------------------------------------------------------------
def _json_field(raw: Any, default: Any) -> Any:
    if raw is None:
        return default
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except (TypeError, ValueError):
            return default
    return default


def _load_sqlite(db_path: Path, prefix: str = "") -> List[RunRecord]:
    if not db_path.exists():
        return []
    try:
        conn = sqlite3.connect(str(db_path))
    except sqlite3.Error:
        return []
    try:
        cursor = conn.execute(
            "SELECT run_id, ts, machine, workload, policy, argv, metrics, verdict, artifacts, budget "
            "FROM runs ORDER BY ts ASC, run_id ASC"
        )
        rows = cursor.fetchall()
    except sqlite3.Error:
        return []
    finally:
        conn.close()

    records: List[RunRecord] = []
    for row in rows:
        (run_id, ts, machine, workload, policy, argv, metrics, verdict, artifacts, budget) = row
        if prefix and not str(run_id).startswith(prefix):
            continue
        data = {
            "run_id": str(run_id),
            "ts": str(ts),
            "machine": _json_field(machine, {}),
            "workload": _json_field(workload, {}),
            "policy": _json_field(policy, {}),
            "argv": _json_field(argv, []),
            "metrics": _json_field(metrics, {}),
            "verdict": str(verdict),
            "artifacts": _json_field(artifacts, {}),
            "budget": _json_field(budget, {}),
        }
        records.append(RunRecord.from_dict(data))
    return records


def load_records_from_db(db_path: Any, prefix: str = "") -> List[RunRecord]:
    """从 SQLite 读 RunRecord；优先复用 memory.list_runs，失败则直接查表。"""
    path = Path(db_path)
    try:
        from autotune.memory import list_runs  # type: ignore

        rows = [r for r in list_runs(path, prefix=prefix) if isinstance(r, RunRecord)]
        if rows or path.exists():
            if prefix:
                rows = [r for r in rows if r.run_id.startswith(prefix)]
            return rows
    except Exception:  # noqa: BLE001 - memory 未就绪/DB 未初始化时走直接查询
        pass
    return _load_sqlite(path, prefix=prefix)


# ---------------------------------------------------------------------------
# Reporter
# ---------------------------------------------------------------------------
class Reporter:
    """把 RunRecord 渲染成 Markdown + report.json。"""

    def render(
        self,
        records: List[RunRecord],
        out_path: str,
        meta: Optional[Dict[str, Any]] = None,
    ) -> str:
        meta = dict(meta or {})
        out = Path(out_path)
        if out.parent and str(out.parent) not in ("", "."):
            out.parent.mkdir(parents=True, exist_ok=True)

        records = [r for r in (records or []) if isinstance(r, RunRecord)]
        date = str(meta.get("date") or datetime.now(timezone.utc).strftime("%Y-%m-%d"))
        seed = meta.get("seed", getattr(config, "DEFAULT_SEED", 42))
        machine = meta.get("machine", getattr(config, "MACHINE", {}))
        workload = meta.get("workload", getattr(config, "WORKLOAD", {}))
        engine = meta.get("engine", getattr(config, "ENGINE", "n/a"))
        budget = _budget_text(meta)
        fake = bool(meta.get("fake", False))

        baseline = _baseline_record(records)
        front = pareto_front(records)
        signatures = _failure_signatures(records)
        suggestions = next_suggestions(records)
        verdict_counts: Dict[str, int] = {}
        for record in records:
            verdict_counts[record.verdict] = verdict_counts.get(record.verdict, 0) + 1

        lines: List[str] = []
        lines.append(f"# {TITLE} · {_workload_text(workload).split(' · ')[0]}")
        lines.append("")
        lines.append(f"- 日期：{date}")
        lines.append(f"- seed：{seed}")
        lines.append(f"- machine：{_machine_text(machine)}")
        lines.append(f"- workload：{_workload_text(workload)}")
        lines.append(f"- engine：{engine}")
        lines.append(f"- budget：{budget}")
        counts_text = " / ".join(f"{k} {v}" for k, v in sorted(verdict_counts.items())) or "无记录"
        lines.append(f"- 记录数：{len(records)}（{counts_text}）")
        lines.append(f"- 数据来源：{'fake evaluator（合成指标）' if fake else '真实 replay / 历史导入'}")
        lines.append("")
        lines.append("## 候选结果")
        lines.append("")
        lines.append(
            "| id | source | 关键配置 (block/seqs/batch/mem/prefix/offload) | verdict | "
            "TTFT p99 (ms) | E2E p99 (ms) | throughput (rps) | VRAM (GB) | Δ baseline | 证据路径 |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        if not records:
            lines.append("| n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
        for record in records:
            metrics = record.metrics if isinstance(record.metrics, dict) else {}
            mark = ""
            if metrics.get("sanity_lossless") is False:
                mark = " ⚠sanity"
            lines.append(
                "| {id}{mark} | {source} | {policy} | {verdict} | {ttft} | {e2e} | {tp} | {vram} | {delta} | {ev} |".format(
                    id=_md_cell(record.run_id),
                    mark=mark,
                    source=_md_cell(_source_of(record)),
                    policy=_md_cell(_policy_short(record)),
                    verdict=_md_cell(record.verdict),
                    ttft=_fmt(_metric(record, "ttft_p99")),
                    e2e=_fmt(_metric(record, "e2e_p99")),
                    tp=_fmt(_metric(record, "throughput_rps")),
                    vram=_fmt(_metric(record, "vram_peak_gb")),
                    delta=_delta_text(record, baseline),
                    ev=_md_cell(_evidence_of(record)),
                )
            )
        lines.append("")
        lines.append("## Pareto 前沿")
        lines.append("")
        lines.append("目标：最小化 E2E p99 / VRAM，最大化 throughput；仅 verdict=ok 且 sanity_lossless≠false。")
        lines.append("")
        lines.append("| run_id | 关键配置 | E2E p99 (ms) | throughput (rps) | VRAM (GB) |")
        lines.append("|---|---|---|---|---|")
        if not front:
            lines.append("| n/a | 无记录满足条件 | n/a | n/a | n/a |")
        for record in front:
            lines.append(
                "| {id} | {policy} | {e2e} | {tp} | {vram} |".format(
                    id=_md_cell(record.run_id),
                    policy=_md_cell(_policy_short(record)),
                    e2e=_fmt(_metric(record, "e2e_p99")),
                    tp=_fmt(_metric(record, "throughput_rps")),
                    vram=_fmt(_metric(record, "vram_peak_gb")),
                )
            )
        lines.append("")
        lines.append("## 失败签名汇总")
        lines.append("")
        if signatures:
            lines.append("| 签名 | 次数 | run_id |")
            lines.append("|---|---|---|")
            for kind, run_ids in signatures.items():
                lines.append(
                    "| {label} (`{kind}`) | {count} | {ids} |".format(
                        label=FAILURE_LABELS.get(kind, kind),
                        kind=kind,
                        count=len(run_ids),
                        ids=_md_cell(", ".join(run_ids)),
                    )
                )
        else:
            lines.append("- 无失败签名。")
        lines.append("")
        lines.append("## 下一轮建议")
        lines.append("")
        for index, suggestion in enumerate(suggestions, start=1):
            lines.append(f"{index}. {suggestion}")
        lines.append("")
        lines.append("## 诚实声明")
        lines.append("")
        for item in HONESTY_LINES:
            lines.append(f"- {item}")
        lines.append("")
        lines.append("---")
        lines.append("")
        lines.append(f"生成时间（UTC）：{datetime.now(timezone.utc).isoformat(timespec='seconds')}")
        lines.append("")

        markdown = "\n".join(lines)
        out.write_text(markdown, encoding="utf-8")

        payload = {
            "title": TITLE,
            "date": date,
            "seed": seed,
            "machine": machine,
            "workload": workload,
            "engine": engine,
            "budget": budget,
            "fake": fake,
            "meta": _json_safe(meta),
            "counts": {
                "total": len(records),
                "by_verdict": verdict_counts,
                "pareto": len(front),
            },
            "baseline_run_id": baseline.run_id if baseline is not None else None,
            "records": [_json_safe(record.to_dict()) for record in records],
            "pareto": [record.run_id for record in front],
            "pareto_rows": [
                {
                    "run_id": record.run_id,
                    "e2e_p99": _metric(record, "e2e_p99"),
                    "throughput_rps": _metric(record, "throughput_rps"),
                    "vram_peak_gb": _metric(record, "vram_peak_gb"),
                    "policy": record.policy,
                }
                for record in front
            ],
            "failure_signatures": signatures,
            "suggestions": suggestions,
            "honesty": HONESTY_LINES,
        }
        json_path = out.parent / "report.json"
        json_path.write_text(
            json.dumps(_json_safe(payload), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return markdown


def _json_safe(value: Any) -> Any:
    """把 dataclass / Path / 非有限浮点转成可 JSON 序列化的结构。"""
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return _json_safe(to_dict())
    return str(value)


def render_report(
    records: List[RunRecord],
    out_path: str,
    meta: Optional[Dict[str, Any]] = None,
) -> str:
    """渲染报告，返回 Markdown 文本；report.json 写到 out_path 同目录。"""
    return Reporter().render(records, out_path, meta)
