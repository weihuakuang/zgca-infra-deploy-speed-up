"""SQLite 记忆库：历史 run 记录 + 经验教训（lessons）+ 自迭代轮次。

v0.4 两张表（见 CONTRACT.md §4.2）：

- ``runs``：一行 = 一次完整评估（RunRecord）
- ``lessons``：一行 = 一条可复用的经验（成功/失败模式）

v0.5 追加两张表（见 CONTRACT.md §5.5 A）：

- ``rounds``：一行 = 一轮自迭代（RoundRecord）
- ``space_snapshots``：一行 = 一个搜索空间版本（SpaceSnapshot）

JSON 列一律 `ensure_ascii=False`，方便报告里直接展示中文键值。
本模块只做本地 SQLite 读写，不读 GPU、不联网。
"""
from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

from autotune.contracts import Candidate, EvalResult, RoundRecord, RunRecord, SpaceSnapshot

DBPath = Union[str, Path]

_SCHEMA = """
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
CREATE INDEX IF NOT EXISTS idx_runs_ts ON runs(ts);
CREATE INDEX IF NOT EXISTS idx_lessons_run_id ON lessons(run_id);
"""

_ROUND_SCHEMA = """
CREATE TABLE IF NOT EXISTS rounds (
  round_id TEXT PRIMARY KEY,
  workload TEXT NOT NULL,
  plan TEXT NOT NULL,
  space_version TEXT NOT NULL,
  candidates TEXT NOT NULL,
  evaluated TEXT NOT NULL,
  lessons TEXT NOT NULL,
  stop_reason TEXT,
  budget TEXT NOT NULL,
  started_at TEXT NOT NULL,
  finished_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS space_snapshots (
  version TEXT PRIMARY KEY,
  parent TEXT NOT NULL,
  space TEXT NOT NULL,
  change_reason TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_rounds_workload ON rounds(workload);
CREATE INDEX IF NOT EXISTS idx_snapshots_created ON space_snapshots(created_at);
"""

_RUN_COLUMNS = (
    "run_id",
    "ts",
    "machine",
    "workload",
    "policy",
    "argv",
    "metrics",
    "verdict",
    "artifacts",
    "budget",
)

_TRAILING_INDEX_RE = re.compile(r"(_\d+)+$")


# ---------------------------------------------------------------------------
# JSON / 时间工具
# ---------------------------------------------------------------------------
def _json_default(value: Any) -> Any:
    """兜底序列化：numpy 标量 / Path / datetime 等都转成 JSON 友好类型。"""
    if hasattr(value, "item") and callable(getattr(value, "item")):
        try:
            return value.item()
        except Exception:  # pragma: no cover - 极少数 numpy 对象
            pass
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _dumps(value: Any) -> str:
    """统一 JSON 序列化（不转义中文，键排序便于稳定比较）。"""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=_json_default)


def _loads(text: Any, default: Any) -> Any:
    """容错 JSON 反序列化：空值/坏数据返回 default。"""
    if text is None or text == "":
        return default
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return default


def utc_now_iso() -> str:
    """当前 UTC 时间（秒级 ISO 8601，带 +00:00 偏移）。"""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# ---------------------------------------------------------------------------
# 连接与 schema
# ---------------------------------------------------------------------------
def _connect(db_path: DBPath) -> sqlite3.Connection:
    """打开（必要时创建父目录的）SQLite 连接。"""
    path = Path(db_path)
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def _db(db_path: DBPath) -> Iterator[sqlite3.Connection]:
    """短连接事务上下文：成功 commit、异常 rollback、始终 close。"""
    conn = _connect(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: DBPath) -> None:
    """创建 ``runs`` / ``lessons`` 表与索引（幂等）。"""
    with _db(db_path) as conn:
        conn.executescript(_SCHEMA)


def init_round_tables(db_path: DBPath) -> None:
    """创建 v0.5 的 ``rounds`` / ``space_snapshots`` 表与索引（幂等）。"""
    with _db(db_path) as conn:
        conn.executescript(_ROUND_SCHEMA)


# ---------------------------------------------------------------------------
# RunRecord <-> 行
# ---------------------------------------------------------------------------
def _record_to_values(record: RunRecord) -> tuple:
    """按 schema 列顺序把 RunRecord 摊平成 SQL 参数。"""
    return (
        str(record.run_id),
        str(record.ts),
        _dumps(record.machine),
        _dumps(record.workload),
        _dumps(record.policy),
        _dumps(list(record.argv or [])),
        _dumps(record.metrics),
        str(record.verdict),
        _dumps(record.artifacts),
        _dumps(record.budget),
    )


def _row_to_record(row: sqlite3.Row) -> RunRecord:
    """把 SQL 行还原成 RunRecord（JSON 列容错解析）。"""
    return RunRecord(
        run_id=row["run_id"],
        ts=row["ts"],
        machine=_loads(row["machine"], {}),
        workload=_loads(row["workload"], {}),
        policy=_loads(row["policy"], {}),
        argv=_loads(row["argv"], []),
        metrics=_loads(row["metrics"], {}),
        verdict=row["verdict"],
        artifacts=_loads(row["artifacts"], {}),
        budget=_loads(row["budget"], {}),
    )


def make_record(
    candidate: Candidate,
    result: EvalResult,
    workload: Dict[str, Any],
    machine: Dict[str, Any],
) -> RunRecord:
    """把一次评估（Candidate + EvalResult）落成可入库的 RunRecord。

    - ``run_id`` 取 ``result.run_id``，``ts`` 取当前 UTC ISO 时间
    - ``policy`` 取 ``candidate.policy.to_dict()``（调用方保证 consistent）
    - ``workload`` / ``machine`` 原样深拷贝成 dict
    - ``argv`` / ``metrics`` / ``artifacts`` / ``budget`` / ``verdict`` 取自 result
    """
    if candidate is None or result is None:
        raise ValueError("candidate / result 不能为空")
    if not isinstance(workload, dict) or not isinstance(machine, dict):
        raise TypeError("workload / machine 必须是 dict")
    return RunRecord(
        run_id=str(result.run_id),
        ts=utc_now_iso(),
        machine=dict(machine),
        workload=dict(workload),
        policy=candidate.policy.to_dict(),
        argv=list(result.argv or []),
        metrics=dict(result.metrics or {}),
        verdict=str(result.verdict),
        artifacts=dict(result.artifacts or {}),
        budget=dict(result.budget or {}),
    )


# ---------------------------------------------------------------------------
# 过滤工具
# ---------------------------------------------------------------------------
def _workload_name(workload: Any) -> str:
    """从 workload dict 中提取稳定名字。

    优先 ``name``，其次历史数据的 ``负载``；都没有时从 trace 文件名
    推断（去掉 ``_1000`` 之类的尾部数字）。
    """
    if isinstance(workload, dict):
        for key in ("name", "负载", "workload"):
            value = workload.get(key)
            if isinstance(value, str) and value:
                return value
        trace = workload.get("trace")
        if isinstance(trace, str) and trace:
            stem = Path(trace).stem
            return _TRAILING_INDEX_RE.sub("", stem) or stem
        return ""
    if isinstance(workload, str):
        return workload
    return ""


def _machine_matches(machine: Any, wanted: str) -> bool:
    """machine 过滤：空串匹配全部；否则匹配 id/name/host/gpu 字段。"""
    if not wanted:
        return True
    if isinstance(machine, dict):
        for key in ("id", "name", "host", "hostname", "gpu"):
            value = machine.get(key)
            if value is not None and str(value) == wanted:
                return True
        return wanted in _dumps(machine)
    return wanted in str(machine)


def _escape_like(text: str) -> str:
    """转义 LIKE 通配符，避免 prefix 里的 % 和 _ 被当成模式。"""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------
class Memory:
    """SQLite 记忆库的面向对象封装（每次操作短连接，线程安全）。"""

    def __init__(self, db_path: DBPath) -> None:
        """打开/初始化数据库（表不存在则创建）。"""
        self.db_path = Path(db_path)
        init_db(self.db_path)
        init_round_tables(self.db_path)

    def insert(self, record: RunRecord) -> None:
        """插入或替换一条 run 记录（``run_id`` 主键去重）。"""
        insert_run(self.db_path, record)

    def query(self, workload: str, machine: str = "", k: int = 8) -> List[RunRecord]:
        """按 workload / machine 过滤，按 ``ts`` 倒序返回最多 ``k`` 条。"""
        return query_runs(self.db_path, workload, machine=machine, k=k)

    def add_lesson(self, run_id: str, kind: str, text: str) -> None:
        """追加一条经验教训（同一 run 可有多条）。"""
        add_lesson(self.db_path, run_id, kind, text)

    def list_runs(self, prefix: str = "") -> List[RunRecord]:
        """按 ``run_id`` 前缀列出记录（``ts`` 倒序）。"""
        return list_runs(self.db_path, prefix=prefix)

    def insert_round(self, record: RoundRecord) -> None:
        """插入或替换一轮 ``RoundRecord``（``round_id`` 去重）。"""
        insert_round(self.db_path, record)

    def insert_snapshot(self, snapshot: SpaceSnapshot) -> None:
        """插入或替换一个 ``SpaceSnapshot``（``version`` 去重）。"""
        insert_snapshot(self.db_path, snapshot)

    def list_rounds(self, prefix: str = "") -> List[RoundRecord]:
        """按 ``round_id`` 前缀列出轮次（``started_at`` 正序）。"""
        return list_rounds(self.db_path, prefix=prefix)

    def list_snapshots(self) -> List[SpaceSnapshot]:
        """列出所有空间快照（``created_at`` 正序）。"""
        return list_snapshots(self.db_path)


# ---------------------------------------------------------------------------
# 模块级 API
# ---------------------------------------------------------------------------
def insert_run(db_path: DBPath, record: RunRecord) -> None:
    """插入或替换一条 RunRecord（幂等，重复 run_id 覆盖旧值）。"""
    if not isinstance(record, RunRecord):
        raise TypeError(f"record 必须是 RunRecord: {type(record).__name__}")
    init_db(db_path)
    placeholders = ", ".join("?" for _ in _RUN_COLUMNS)
    sql = (
        f"INSERT OR REPLACE INTO runs ({', '.join(_RUN_COLUMNS)}) "
        f"VALUES ({placeholders})"
    )
    with _db(db_path) as conn:
        conn.execute(sql, _record_to_values(record))


def query_runs(
    db_path: DBPath,
    workload: str,
    machine: str = "",
    k: int = 8,
) -> List[RunRecord]:
    """查询历史记录。

    - ``workload``：匹配 ``workload.name``（空字符串表示不过滤）
    - ``machine``：匹配 ``machine.id`` 等字段（空字符串表示不过滤）
    - ``k``：最多返回条数，按 ``ts`` 倒序；``k <= 0`` 返回空列表
    """
    if k <= 0:
        return []
    init_db(db_path)
    with _db(db_path) as conn:
        rows = conn.execute("SELECT * FROM runs ORDER BY ts DESC, run_id ASC").fetchall()

    wanted_workload = workload or ""
    wanted_machine = machine or ""
    out: List[RunRecord] = []
    for row in rows:
        record = _row_to_record(row)
        if wanted_workload and _workload_name(record.workload) != wanted_workload:
            continue
        if not _machine_matches(record.machine, wanted_machine):
            continue
        out.append(record)
        if len(out) >= k:
            break
    return out


def add_lesson(db_path: DBPath, run_id: str, kind: str, text: str) -> None:
    """追加一条 lesson，``ts`` 为写入时的 UTC ISO 时间。"""
    init_db(db_path)
    with _db(db_path) as conn:
        conn.execute(
            "INSERT INTO lessons (run_id, kind, text, ts) VALUES (?, ?, ?, ?)",
            (str(run_id), str(kind), str(text), utc_now_iso()),
        )


def list_runs(db_path: DBPath, prefix: str = "") -> List[RunRecord]:
    """列出 run 记录；``prefix`` 非空时按 run_id 前缀过滤。"""
    init_db(db_path)
    with _db(db_path) as conn:
        if prefix:
            pattern = _escape_like(str(prefix)) + "%"
            rows = conn.execute(
                "SELECT * FROM runs WHERE run_id LIKE ? ESCAPE '\\' "
                "ORDER BY ts DESC, run_id ASC",
                (pattern,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY ts DESC, run_id ASC"
            ).fetchall()
    return [_row_to_record(row) for row in rows]


# ---------------------------------------------------------------------------
# v0.5：RoundRecord / SpaceSnapshot <-> 行
# ---------------------------------------------------------------------------
_ROUND_COLUMNS = (
    "round_id",
    "workload",
    "plan",
    "space_version",
    "candidates",
    "evaluated",
    "lessons",
    "stop_reason",
    "budget",
    "started_at",
    "finished_at",
)

_SNAPSHOT_COLUMNS = (
    "version",
    "parent",
    "space",
    "change_reason",
    "created_at",
)


def _round_to_values(record: RoundRecord) -> tuple:
    return (
        str(record.round_id),
        str(record.workload),
        _dumps(record.plan),
        str(record.space_version),
        _dumps(list(record.candidates or [])),
        _dumps(list(record.evaluated or [])),
        _dumps(list(record.lessons or [])),
        None if record.stop_reason is None else str(record.stop_reason),
        _dumps(record.budget),
        str(record.started_at),
        str(record.finished_at),
    )


def _row_to_round(row: sqlite3.Row) -> RoundRecord:
    return RoundRecord(
        round_id=row["round_id"],
        workload=row["workload"],
        plan=_loads(row["plan"], {}),
        space_version=row["space_version"],
        candidates=_loads(row["candidates"], []),
        evaluated=_loads(row["evaluated"], []),
        lessons=_loads(row["lessons"], []),
        stop_reason=row["stop_reason"],
        budget=_loads(row["budget"], {}),
        started_at=row["started_at"],
        finished_at=row["finished_at"],
    )


def _snapshot_to_values(snapshot: SpaceSnapshot) -> tuple:
    return (
        str(snapshot.version),
        str(snapshot.parent),
        _dumps(snapshot.space),
        str(snapshot.change_reason),
        str(snapshot.created_at),
    )


def _row_to_snapshot(row: sqlite3.Row) -> SpaceSnapshot:
    return SpaceSnapshot(
        version=row["version"],
        parent=row["parent"],
        space=_loads(row["space"], {}),
        change_reason=row["change_reason"],
        created_at=row["created_at"],
    )


def insert_round(db_path: DBPath, record: RoundRecord) -> None:
    """插入或替换一轮 ``RoundRecord``（``round_id`` 主键，重复写入幂等）。"""
    if not isinstance(record, RoundRecord):
        raise TypeError(f"record 必须是 RoundRecord: {type(record).__name__}")
    init_round_tables(db_path)
    placeholders = ", ".join("?" for _ in _ROUND_COLUMNS)
    sql = (
        f"INSERT OR REPLACE INTO rounds ({', '.join(_ROUND_COLUMNS)}) "
        f"VALUES ({placeholders})"
    )
    with _db(db_path) as conn:
        conn.execute(sql, _round_to_values(record))


def insert_snapshot(db_path: DBPath, snapshot: SpaceSnapshot) -> None:
    """插入或替换一个 ``SpaceSnapshot``（``version`` 主键，重复写入幂等）。"""
    if not isinstance(snapshot, SpaceSnapshot):
        raise TypeError(f"snapshot 必须是 SpaceSnapshot: {type(snapshot).__name__}")
    init_round_tables(db_path)
    placeholders = ", ".join("?" for _ in _SNAPSHOT_COLUMNS)
    sql = (
        f"INSERT OR REPLACE INTO space_snapshots ({', '.join(_SNAPSHOT_COLUMNS)}) "
        f"VALUES ({placeholders})"
    )
    with _db(db_path) as conn:
        conn.execute(sql, _snapshot_to_values(snapshot))


def list_rounds(db_path: DBPath, prefix: str = "") -> List[RoundRecord]:
    """列出轮次；``prefix`` 非空时按 ``round_id`` 前缀过滤。"""
    init_round_tables(db_path)
    with _db(db_path) as conn:
        if prefix:
            pattern = _escape_like(str(prefix)) + "%"
            rows = conn.execute(
                "SELECT * FROM rounds WHERE round_id LIKE ? ESCAPE '\\' "
                "ORDER BY started_at ASC, round_id ASC",
                (pattern,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM rounds ORDER BY started_at ASC, round_id ASC"
            ).fetchall()
    return [_row_to_round(row) for row in rows]


def list_snapshots(db_path: DBPath) -> List[SpaceSnapshot]:
    """列出全部空间快照（``created_at`` 正序，``version`` 稳定兜底）。"""
    init_round_tables(db_path)
    with _db(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM space_snapshots ORDER BY created_at ASC, version ASC"
        ).fetchall()
    return [_row_to_snapshot(row) for row in rows]


def seed_database(db_path: DBPath, results_root: str = "results") -> int:
    """把历史实验目录导入记忆库，返回导入/更新的记录数。

    具体扫描规则见 :mod:`autotune.seeds.import_results`。
    """
    from autotune.seeds.import_results import import_results

    return import_results(db_path, results_root=results_root)


def list_lessons(db_path: DBPath, run_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """按可选 run_id 读取 lessons（报告/调试用，按写入顺序）。"""
    init_db(db_path)
    with _db(db_path) as conn:
        if run_id is None:
            rows = conn.execute(
                "SELECT id, run_id, kind, text, ts FROM lessons ORDER BY id ASC"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, run_id, kind, text, ts FROM lessons "
                "WHERE run_id = ? ORDER BY id ASC",
                (str(run_id),),
            ).fetchall()
    return [dict(row) for row in rows]
