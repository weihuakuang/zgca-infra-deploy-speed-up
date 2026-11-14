"""多 GPU 作业编排：按 GPU 串行、不同 GPU 并行、端口/DB 隔离。

设计：

- :meth:`Orchestrator.submit` 只做校验 + 资源分配（端口/DB/输出目录）+ 入队；
- :meth:`Orchestrator.run` 把队列按 ``Job.gpu`` 分组，每组一个线程顺序执行，
  组间并行；结果按 submit 顺序返回。
- 真正执行由可注入的 ``runner(job) -> JobResult | int`` 完成；默认 runner 用
  子进程调用 ``python -m autotune.loop``（懒加载，不在 import 时碰 GPU/网络）。
- 队列可选持久化到 ``queue.yaml``；本模块自带最小 YAML 读写（只用标准库），
  格式与仓库里的示例文件一致。测试可只用内存队列。

Python 3.9 兼容；仅标准库。
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from autotune import config
from autotune.contracts import Job, JobResult

Runner = Callable[[Job], Any]

_TRUE_TEXT = ("true", "yes", "on", "1")
_SAFE_RE = re.compile(r"[^0-9A-Za-z_.-]+")


def utc_now_iso() -> str:
    """UTC 秒级 ISO 时间。"""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _safe_name(text: str, fallback: str = "job") -> str:
    """把 job_id 变成可用作文件名的片段。"""
    cleaned = _SAFE_RE.sub("_", str(text or "")).strip("_")
    return cleaned or fallback


def default_argv(job: Job) -> List[str]:
    """默认 runner 的 argv：``python -m autotune.loop`` 执行单个 job。"""
    report = _report_path(job)
    argv = [
        sys.executable,
        "-m",
        "autotune.loop",
        "--db",
        str(job.db),
        "--workload",
        str(job.workload),
        "--gpu",
        str(job.gpu),
        "--port",
        str(job.port),
        "--budget-min",
        str(job.budget_min),
        "--rounds",
        str(job.rounds),
        "--out",
        str(report),
    ]
    if job.fake:
        argv.append("--fake")
    if job.no_sanity:
        argv.append("--no-sanity")
    return argv


def _report_path(job: Job) -> Path:
    out_dir = Path(job.output_dir) if job.output_dir else Path(config.RUNS_DIR) / "orchestrator" / _safe_name(job.job_id)
    return out_dir / "report.json"


def run_job_subprocess(job: Job, timeout_s: Optional[float] = None) -> JobResult:
    """默认 runner：子进程执行，返回 JobResult（不抛异常给编排层）。"""
    started = utc_now_iso()
    argv = default_argv(job)
    env = dict(os.environ)
    env.setdefault("AUTOTUNE_JOB_ID", str(job.job_id))
    env.setdefault("AUTOTUNE_ORCHESTRATOR", "1")
    try:
        completed = subprocess.run(
            argv,
            cwd=str(config.ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
        )
        error = ""
        if completed.returncode != 0:
            tail = (completed.stderr or completed.stdout or "").strip().splitlines()
            error = "\n".join(tail[-20:])
        return JobResult(
            job_id=job.job_id,
            exit_code=int(completed.returncode),
            report_path=str(_report_path(job)),
            started_at=started,
            finished_at=utc_now_iso(),
            error=error,
        )
    except subprocess.TimeoutExpired:
        return JobResult(
            job_id=job.job_id,
            exit_code=124,
            report_path=str(_report_path(job)),
            started_at=started,
            finished_at=utc_now_iso(),
            error="timeout after %ss" % timeout_s,
        )
    except Exception as exc:  # noqa: BLE001 - 启动失败也要变成 JobResult
        return JobResult(
            job_id=job.job_id,
            exit_code=127,
            report_path=str(_report_path(job)),
            started_at=started,
            finished_at=utc_now_iso(),
            error=str(exc),
        )


# ---------------------------------------------------------------------------
# 最小 YAML 读写（只覆盖 Job 列表这一种 schema）
# ---------------------------------------------------------------------------
_YAML_FIELD_TYPES: Dict[str, Callable[[str], Any]] = {
    "job_id": str,
    "gpu": int,
    "port": int,
    "workload": str,
    "rounds": int,
    "budget_min": int,
    "db": str,
    "output_dir": str,
    "fake": bool,
    "no_sanity": bool,
}

_JOB_DEFAULTS: Dict[str, Any] = {
    "job_id": "",
    "gpu": 0,
    "port": 0,
    "workload": config.DEFAULT_WORKLOAD,
    "rounds": 3,
    "budget_min": config.DEFAULT_BUDGET_MIN,
    "db": "",
    "output_dir": "",
    "fake": False,
    "no_sanity": True,
}


def _yaml_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps("" if value is None else str(value), ensure_ascii=False)


def _yaml_value(text: str) -> Any:
    value = text.strip()
    if not value:
        return ""
    if value[0] in "\"'":
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return value.strip("\"'")
    lowered = value.lower()
    if lowered in ("true", "yes", "on"):
        return True
    if lowered in ("false", "no", "off"):
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def dumps_queue(jobs: Sequence[Job]) -> str:
    """把 Job 列表渲染成 queue.yaml 文本。"""
    lines = ["# autotune orchestrator queue", "jobs:"]
    for job in jobs:
        data = job.to_dict()
        first = True
        for field in _JOB_DEFAULTS:
            prefix = "  - " if first else "    "
            first = False
            lines.append("%s%s: %s" % (prefix, field, _yaml_scalar(data.get(field))))
    if not jobs:
        lines.append("  []")
    return "\n".join(lines) + "\n"


def _job_from_mapping(mapping: Dict[str, Any]) -> Job:
    data = dict(_JOB_DEFAULTS)
    for key, value in mapping.items():
        if key not in _YAML_FIELD_TYPES:
            continue
        if isinstance(value, str):
            caster = _YAML_FIELD_TYPES[key]
            if caster is bool:
                data[key] = value.strip().lower() in _TRUE_TEXT
            elif caster is int:
                try:
                    data[key] = int(float(value))
                except ValueError:
                    data[key] = _JOB_DEFAULTS[key]
            else:
                data[key] = value
        else:
            data[key] = value
    return Job.from_dict(data)


def load_queue(path: Any) -> List[Job]:
    """读取 queue.yaml；文件不存在返回空列表。"""
    file_path = Path(path)
    if not file_path.exists():
        return []
    text = file_path.read_text(encoding="utf-8")
    jobs: List[Job] = []
    current: Optional[Dict[str, Any]] = None
    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped == "jobs:":
            continue
        if stripped.startswith("- "):
            if current is not None:
                jobs.append(_job_from_mapping(current))
            current = {}
            body = stripped[2:].strip()
            if body:
                key, _, value = body.partition(":")
                current[key.strip()] = _yaml_value(value)
            continue
        if current is None:
            continue
        key, sep, value = stripped.partition(":")
        if not sep:
            continue
        current[key.strip()] = _yaml_value(value)
    if current is not None:
        jobs.append(_job_from_mapping(current))
    return jobs


def save_queue(path: Any, jobs: Sequence[Job]) -> str:
    """原子写入 queue.yaml（tmp + replace），返回路径字符串。"""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = file_path.with_name(file_path.name + ".tmp")
    tmp.write_text(dumps_queue(jobs), encoding="utf-8")
    tmp.replace(file_path)
    return str(file_path)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
class Orchestrator:
    """多 GPU 作业队列。"""

    def __init__(
        self,
        jobs: Optional[Iterable[Job]] = None,
        runner: Optional[Runner] = None,
        queue_path: Any = None,
        workdir: Any = None,
        base_port: int = 8100,
        port_step: int = 10,
        timeout_s: Optional[float] = None,
        autoload: bool = True,
    ) -> None:
        self.queue_path = Path(queue_path) if queue_path else None
        self.runner: Runner = runner or (lambda job: run_job_subprocess(job, timeout_s=timeout_s))
        self.workdir = Path(workdir) if workdir else (Path(config.RUNS_DIR) / "orchestrator")
        self.base_port = int(base_port)
        self.port_step = max(1, int(port_step))
        self.timeout_s = timeout_s

        self._jobs: Dict[str, Job] = {}
        self._order: List[str] = []
        self._results: Dict[str, JobResult] = {}
        self._used_ports: set = set()
        self._used_dbs: set = set()
        self._lock = threading.RLock()

        if jobs:
            for job in jobs:
                self.submit(job)
        if self.queue_path is not None and autoload and self.queue_path.exists():
            for job in load_queue(self.queue_path):
                self.submit(job)

    # -- 查询 -------------------------------------------------------------
    def jobs(self) -> List[Job]:
        """按 submit 顺序返回队列快照。"""
        with self._lock:
            return [self._jobs[job_id] for job_id in self._order]

    def results(self) -> List[JobResult]:
        """按 submit 顺序返回已完成结果（未跑完的忽略）。"""
        with self._lock:
            return [self._results[job_id] for job_id in self._order if job_id in self._results]

    # -- 入队 -------------------------------------------------------------
    def submit(self, job: Job) -> str:
        """校验并分配资源，入队后返回 job_id。"""
        if not isinstance(job, Job):
            raise TypeError("job 必须是 contracts.Job: %s" % type(job).__name__)
        with self._lock:
            if job.job_id and job.job_id in self._jobs:
                raise ValueError("job_id 重复: %s" % job.job_id)
            prepared = self._prepare(job)
            if prepared.job_id in self._jobs:
                raise ValueError("job_id 重复: %s" % prepared.job_id)
            self._jobs[prepared.job_id] = prepared
            self._order.append(prepared.job_id)
            self._persist_queue_locked()
            return prepared.job_id

    def _prepare(self, job: Job) -> Job:
        """分配 job_id / 端口 / DB / 输出目录，返回新 Job（不改调用方对象）。"""
        data = job.to_dict()
        if not data.get("job_id"):
            data["job_id"] = "job%03d" % (len(self._jobs) + 1)
        job_id = str(data["job_id"])
        safe = _safe_name(job_id)

        port = int(data.get("port") or 0)
        if port > 0:
            if port in self._used_ports:
                raise ValueError("端口冲突（需端口隔离）: %s" % port)
        else:
            port = self._alloc_port()

        db = str(data.get("db") or "")
        if db:
            resolved_db = str(Path(db))
            if resolved_db in self._used_dbs:
                raise ValueError("DB 冲突（需 DB 隔离）: %s" % resolved_db)
        else:
            resolved_db = str(self.workdir / "jobs" / ("%s.db" % safe))

        output_dir = str(data.get("output_dir") or "")
        if not output_dir:
            output_dir = str(self.workdir / "jobs" / safe)

        # 全部校验通过后再占用资源，避免失败路径泄漏端口/DB
        self._used_ports.add(port)
        self._used_dbs.add(resolved_db)

        data["job_id"] = job_id
        data["port"] = port
        data["db"] = resolved_db
        data["output_dir"] = output_dir
        return Job.from_dict(data)

    def _alloc_port(self) -> int:
        port = self.base_port
        while port in self._used_ports:
            port += self.port_step
        return port

    def _persist_queue_locked(self) -> None:
        if self.queue_path is None:
            return
        save_queue(self.queue_path, [self._jobs[job_id] for job_id in self._order])

    # -- 执行 -------------------------------------------------------------
    def run(self) -> List[JobResult]:
        """按 GPU 分组执行队列：同 GPU 串行、不同 GPU 并行。

        返回顺序与 submit 顺序一致。
        """
        jobs = self.jobs()
        if not jobs:
            return []

        groups: Dict[int, List[Job]] = {}
        for job in jobs:
            groups.setdefault(int(job.gpu), []).append(job)

        results: Dict[str, JobResult] = {}

        def worker(gpu_jobs: List[Job]) -> None:
            for job in gpu_jobs:
                result = self._execute(job)
                with self._lock:
                    results[job.job_id] = result

        workers = max(1, len(groups))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="autotune-gpu") as pool:
            futures = [pool.submit(worker, group) for group in groups.values()]
            for future in futures:
                try:
                    future.result()
                except Exception:  # noqa: BLE001 - worker 内部已兜底，这里防御性忽略
                    continue

        with self._lock:
            self._results.update(results)
            return [self._results[job_id] for job_id in self._order if job_id in self._results]

    def _execute(self, job: Job) -> JobResult:
        started = utc_now_iso()
        try:
            raw = self.runner(job)
        except Exception as exc:  # noqa: BLE001 - runner 异常 → 失败结果
            return JobResult(
                job_id=job.job_id,
                exit_code=1,
                report_path=str(_report_path(job)),
                started_at=started,
                finished_at=utc_now_iso(),
                error="runner_error: %s" % exc,
            )
        result = self._coerce_result(job, raw, started)
        if result.started_at == "":
            result.started_at = started
        if result.finished_at == "":
            result.finished_at = utc_now_iso()
        if not result.report_path:
            result.report_path = str(_report_path(job))
        return result

    def _coerce_result(self, job: Job, raw: Any, started: str) -> JobResult:
        if isinstance(raw, JobResult):
            raw.job_id = job.job_id
            return raw
        if isinstance(raw, int) and not isinstance(raw, bool):
            return JobResult(
                job_id=job.job_id,
                exit_code=int(raw),
                report_path="",
                started_at=started,
                finished_at=utc_now_iso(),
                error="" if raw == 0 else "exit code %d" % raw,
            )
        if isinstance(raw, dict):
            data = dict(raw)
            data.setdefault("job_id", job.job_id)
            data.setdefault("exit_code", 0)
            data.setdefault("started_at", started)
            data.setdefault("finished_at", utc_now_iso())
            return JobResult.from_dict(data)
        if raw is None:
            return JobResult(
                job_id=job.job_id,
                exit_code=0,
                report_path="",
                started_at=started,
                finished_at=utc_now_iso(),
            )
        exit_code = getattr(raw, "exit_code", None)
        if exit_code is not None:
            return JobResult(
                job_id=job.job_id,
                exit_code=int(exit_code),
                report_path=str(getattr(raw, "report_path", "") or ""),
                started_at=str(getattr(raw, "started_at", "") or started),
                finished_at=str(getattr(raw, "finished_at", "") or utc_now_iso()),
                error=str(getattr(raw, "error", "") or ""),
            )
        return JobResult(
            job_id=job.job_id,
            exit_code=1,
            report_path="",
            started_at=started,
            finished_at=utc_now_iso(),
            error="无法识别的 runner 返回值: %s" % type(raw).__name__,
        )
