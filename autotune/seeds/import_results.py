"""历史实验结果导入器。

把 ``results/`` 下的三类历史产物归一化成 :class:`RunRecord` 后写入 SQLite：

1. ``sweep_20261108/*/sweep_summary.json`` 的 ``rows``（每行一个配置）
2. ``server_54153/short_chat/*_summary.json``（单次/多次重复汇总）
3. ``exp_20261108*/**/*summary*.json``（仅导入字段可识别的文件）

归一化指标键：
``throughput_rps, output_tps, ttft_p50, ttft_p99, e2e_p50, e2e_p99,
itl_mean, vram_peak_gb, failures``。

去重键：``run_id = "seed:<相对路径>"``（sweep 行追加 ``#<行号>``）。
只导入至少含有 ``e2e_p99`` 或 ``throughput_rps`` 的记录。
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from autotune import config
from autotune.contracts import Policy, RunRecord

METRIC_KEYS = (
    "throughput_rps",
    "output_tps",
    "ttft_p50",
    "ttft_p99",
    "e2e_p50",
    "e2e_p99",
    "itl_mean",
    "vram_peak_gb",
    "failures",
)

_SOURCE_SWEEP = "sweep"
_SOURCE_SERVER = "server"
_SOURCE_EXP = "exp"


# ---------------------------------------------------------------------------
# 基础取值工具
# ---------------------------------------------------------------------------
def _num(value: Any) -> Optional[float]:
    """把 int/float/数字字符串转成 float；bool、None、非法值返回 None。"""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _first_num(data: Dict[str, Any], keys: Iterable[str]) -> Optional[float]:
    """按优先级返回第一个能解析为数字的键值。"""
    for key in keys:
        if key in data:
            value = _num(data[key])
            if value is not None:
                return value
    return None


def _percentile(data: Dict[str, Any], keys: Iterable[str], pct: str) -> Optional[float]:
    """取 ``{"p50": ..., "p99": ...}`` 嵌套值，或扁平键（如 ``E2E_p99``）。"""
    for key in keys:
        value = data.get(key)
        if isinstance(value, dict):
            number = _num(value.get(pct))
            if number is not None:
                return number
    # 扁平写法（sweep_summary 的 TTFT_p50 / E2E_p99）
    for key in keys:
        for candidate in (f"{key}_{pct}", f"{key}{pct}"):
            if candidate in data:
                number = _num(data[candidate])
                if number is not None:
                    return number
    return None


def _failures(data: Dict[str, Any]) -> int:
    """统计失败数：优先 ``失败数``，其次 ``失败归因`` 求和，最后用请求数差值。"""
    raw = _num(data.get("失败数"))
    if raw is not None:
        return int(raw)

    attribution = data.get("失败归因")
    if isinstance(attribution, dict):
        total = 0
        found = False
        for value in attribution.values():
            number = _num(value)
            if number is not None:
                total += int(number)
                found = True
        if found:
            return total
        return len(attribution)

    requested = _num(data.get("请求数"))
    completed = _num(data.get("完成数"))
    if requested is not None and completed is not None:
        return max(0, int(requested - completed))
    return 0


# ---------------------------------------------------------------------------
# 指标归一化
# ---------------------------------------------------------------------------
def extract_metrics(data: Dict[str, Any]) -> Dict[str, Any]:
    """从一份 bench summary / sweep row 中抽取归一化指标。

    缺失的可选指标不会出现在返回 dict 里；``failures`` 总是存在。
    """
    metrics: Dict[str, Any] = {}

    throughput = _first_num(
        data,
        ("请求吞吐_rps", "throughput_rps", "完成吞吐_rps", "请求/s"),
    )
    if throughput is not None:
        metrics["throughput_rps"] = throughput

    output_tps = _first_num(
        data,
        ("输出token吞吐_tps", "output_tps", "输出tok/s"),
    )
    if output_tps is not None:
        metrics["output_tps"] = output_tps

    ttft_p50 = _percentile(data, ("首token_ms", "TTFT", "ttft"), "p50")
    if ttft_p50 is not None:
        metrics["ttft_p50"] = ttft_p50
    ttft_p99 = _percentile(data, ("首token_ms", "TTFT", "ttft"), "p99")
    if ttft_p99 is not None:
        metrics["ttft_p99"] = ttft_p99

    e2e_p50 = _percentile(data, ("完成_ms", "E2E", "e2e"), "p50")
    if e2e_p50 is not None:
        metrics["e2e_p50"] = e2e_p50
    e2e_p99 = _percentile(data, ("完成_ms", "E2E", "e2e"), "p99")
    if e2e_p99 is not None:
        metrics["e2e_p99"] = e2e_p99

    itl_mean = _first_num(data, ("ITL均值_中位", "ITL均值", "itl_mean"))
    if itl_mean is not None:
        metrics["itl_mean"] = itl_mean

    vram_peak = _first_num(data, ("显存峰值_GB", "显存峰值", "vram_peak_gb"))
    if vram_peak is not None:
        metrics["vram_peak_gb"] = vram_peak

    metrics["failures"] = _failures(data)
    return metrics


def _has_required_metrics(metrics: Dict[str, Any]) -> bool:
    """至少要有 E2E p99 或请求吞吐，才认为这条历史记录值得入库。"""
    return metrics.get("e2e_p99") is not None or metrics.get("throughput_rps") is not None


# ---------------------------------------------------------------------------
# Policy / workload 归一化
# ---------------------------------------------------------------------------
def _to_bool(value: Any) -> bool:
    """把 ``"true" / "1" / 1`` 等历史写法转成 bool。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("1", "true", "yes", "on", "t"):
            return True
        if lowered in ("0", "false", "no", "off", "f", ""):
            return False
    raise ValueError(f"无法解析 bool: {value!r}")


def policy_from_config(raw: Any) -> Policy:
    """从 sweep 的 ``配置`` dict 重建 Policy，无法识别的键忽略。"""
    policy = Policy()
    if not isinstance(raw, dict):
        return policy

    int_fields = ("block_size", "max_num_seqs", "max_num_batched_tokens", "max_model_len")
    float_fields = ("gpu_memory_utilization", "kv_offloading_size_gib")
    for name in int_fields:
        if name in raw:
            value = _num(raw[name])
            if value is not None and float(value).is_integer():
                setattr(policy, name, int(value))
    for name in float_fields:
        if name in raw:
            value = _num(raw[name])
            if value is not None:
                setattr(policy, name, value)
    if "enable_prefix_caching" in raw:
        try:
            policy.enable_prefix_caching = _to_bool(raw["enable_prefix_caching"])
        except ValueError:
            pass
    for name in ("scheduling_policy", "kv_cache_dtype"):
        if isinstance(raw.get(name), str):
            setattr(policy, name, raw[name])
    return policy


def _infer_workload(rel_parts: Tuple[str, ...], data: Dict[str, Any], default: str) -> str:
    """推断 workload 名：summary 的 ``负载`` > 路径关键字 > 默认值。

    聚合 summary 文件经常缺 ``负载`` 字段，这里按实验目录补全：
    ``longctx`` -> ``long_context``；adapters/overhead/timing 属于 short_chat。
    """
    value = data.get("负载")
    if isinstance(value, str) and value:
        return value
    joined = "/".join(rel_parts)
    if "longctx" in joined or "long_context" in joined:
        return "long_context"
    if "agent_tool" in joined:
        return "agent_tool"
    if "swe" in joined:
        return "swe"
    if any(name in joined for name in ("short_chat", "adapters", "overhead", "timing")):
        return "short_chat"
    return default


def _workload_dict(name: str, data: Dict[str, Any], extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """构造 RunRecord.workload（保留并发/模式/重复等可比字段）。"""
    workload: Dict[str, Any] = {"name": name}
    for src, dst in (("模式", "mode"), ("并发", "concurrency"), ("重复", "repeat")):
        if src in data:
            workload[dst] = data[src]
    if "label" in data:
        workload["label"] = data["label"]
    if extra:
        workload.update(extra)
    return workload


# ---------------------------------------------------------------------------
# 记录构造
# ---------------------------------------------------------------------------
def _file_ts(path: Path) -> str:
    """用文件 mtime 作为记录时间（UTC ISO，秒级），保证重复导入稳定。"""
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    return datetime.fromtimestamp(mtime, timezone.utc).replace(microsecond=0).isoformat()


def _make_seed_record(
    run_id: str,
    path: Path,
    rel: str,
    metrics: Dict[str, Any],
    policy: Policy,
    workload: Dict[str, Any],
    machine: Dict[str, Any],
    extra_budget: Optional[Dict[str, Any]] = None,
) -> RunRecord:
    """组装一条 seed RunRecord（verdict 由失败数推断）。"""
    failures = int(metrics.get("failures") or 0)
    verdict = "ok" if failures == 0 else "timeout"
    budget: Dict[str, Any] = {"seed": True, "source": rel}
    if extra_budget:
        budget.update(extra_budget)
    return RunRecord(
        run_id=run_id,
        ts=_file_ts(path),
        machine=dict(machine),
        workload=dict(workload),
        policy=policy.to_dict(),
        argv=[],
        metrics=metrics,
        verdict=verdict,
        artifacts={"seed": True, "summary": rel},
        budget=budget,
    )


def _records_from_sweep(path: Path, root: Path) -> Iterator[RunRecord]:
    """导入 sweep_summary.json 的 rows（每行一个 run_id）。"""
    data = _load_json(path)
    if not isinstance(data, dict):
        return
    rows = data.get("rows")
    if not isinstance(rows, list):
        return
    rel = path.relative_to(root).as_posix()
    max_model_len = config.FIXED.get("max_model_len", 8192)
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        metrics = extract_metrics(row)
        if not _has_required_metrics(metrics):
            continue
        policy = policy_from_config(row.get("配置"))
        policy.max_model_len = max_model_len
        workload = _workload_dict(
            "short_chat",
            {"并发": data.get("concurrency"), "模式": "closed", "重复": data.get("repeat")},
            extra={"grid": data.get("grid")},
        )
        yield _make_seed_record(
            run_id=f"seed:{rel}#{index}",
            path=path,
            rel=rel,
            metrics=metrics,
            policy=policy,
            workload=workload,
            machine=config.MACHINE,
            extra_budget={"kind": _SOURCE_SWEEP, "concurrency": data.get("concurrency")},
        )


def _records_from_summary_file(
    path: Path,
    root: Path,
    source_kind: str,
    default_workload: str,
) -> Iterator[RunRecord]:
    """导入单文件 summary（dict 或 dict 列表）。"""
    data = _load_json(path)
    if data is None:
        return
    rel = path.relative_to(root).as_posix()
    entries: List[Tuple[str, Dict[str, Any]]]
    if isinstance(data, list):
        entries = [(f"#{i}", item) for i, item in enumerate(data) if isinstance(item, dict)]
    elif isinstance(data, dict):
        # 少数文件把结果放在 rows/results 里
        nested = data.get("rows") or data.get("results")
        if isinstance(nested, list) and not extract_metrics(data).get("e2e_p99"):
            entries = [
                (f"#{i}", item) for i, item in enumerate(nested) if isinstance(item, dict)
            ]
        else:
            entries = [("", data)]
    else:
        return

    for suffix, entry in entries:
        metrics = extract_metrics(entry)
        if not _has_required_metrics(metrics):
            continue
        parts = path.relative_to(root).parts
        workload_name = _infer_workload(parts, entry, default_workload)
        workload = _workload_dict(workload_name, entry)
        policy = Policy()
        yield _make_seed_record(
            run_id=f"seed:{rel}{suffix}",
            path=path,
            rel=rel,
            metrics=metrics,
            policy=policy,
            workload=workload,
            machine=config.MACHINE,
            extra_budget={"kind": source_kind, "concurrency": entry.get("并发")},
        )


# ---------------------------------------------------------------------------
# 文件遍历
# ---------------------------------------------------------------------------
def _load_json(path: Path) -> Any:
    """读取 JSON；坏文件返回 None（导入器不能因单个文件崩掉）。"""
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _resolve_root(results_root: Any) -> Optional[Path]:
    """解析 results 根目录；相对路径找不到时回退到仓库根。"""
    path = Path(str(results_root))
    if path.is_dir():
        return path
    alt = config.ROOT / path
    if alt.is_dir():
        return alt
    return None


def _iter_sources(root: Path) -> Iterator[Tuple[Path, str]]:
    """按契约顺序生成 (path, kind)，路径排序保证导入确定性。"""
    sweep_dir = root / "sweep_20261108"
    if sweep_dir.is_dir():
        for path in sorted(sweep_dir.glob("*/sweep_summary.json")):
            yield path, _SOURCE_SWEEP

    server_dir = root / "server_54153" / "short_chat"
    if server_dir.is_dir():
        for path in sorted(server_dir.glob("*_summary.json")):
            yield path, _SOURCE_SERVER

    for path in sorted(root.glob("exp_20261108*/**/*summary*.json")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        # 避免 sweep/server 文件被 exp 规则重复扫描
        if rel_parts and rel_parts[0] in ("sweep_20261108", "server_54153"):
            continue
        yield path, _SOURCE_EXP


# ---------------------------------------------------------------------------
# 公开入口
# ---------------------------------------------------------------------------
def import_results(db_path: Any, results_root: str = "results") -> int:
    """扫描历史结果目录并导入记忆库，返回导入/更新的记录数。

    - 重复调用是幂等的（``INSERT OR REPLACE``，run_id 稳定）
    - 目录不存在时返回 0，不报错
    - 只导入至少有 ``e2e_p99`` 或 ``throughput_rps`` 的记录
    """
    root = _resolve_root(results_root)
    if root is None:
        return 0

    # 延迟导入，避免 memory <-> seeds 的循环依赖
    from autotune.memory import insert_run

    count = 0
    for path, kind in _iter_sources(root):
        if kind == _SOURCE_SWEEP:
            records: Iterator[RunRecord] = _records_from_sweep(path, root)
        elif kind == _SOURCE_SERVER:
            records = _records_from_summary_file(
                path, root, _SOURCE_SERVER, default_workload="short_chat"
            )
        else:
            records = _records_from_summary_file(
                path, root, _SOURCE_EXP, default_workload="short_chat"
            )
        for record in records:
            insert_run(db_path, record)
            count += 1
    return count
