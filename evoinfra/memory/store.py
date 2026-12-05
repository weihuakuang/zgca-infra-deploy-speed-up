"""SQLite-backed Experiment Memory storing trajectories, lessons, and cost ledger."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from evoinfra.contracts import (
    LESSON_GUARDRAIL,
    CostEntry,
    InfraLesson,
    TrajectoryRecord,
)


class ExperimentStore:
    """Durable Experiment Memory ('Archimedes Fulcrum') for both inner and outer loops."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS trajectories (
                    trajectory_id TEXT PRIMARY KEY,
                    round_id TEXT NOT NULL,
                    generation INTEGER NOT NULL,
                    workload TEXT NOT NULL,
                    artifact_kind TEXT NOT NULL,
                    canonical_key TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    reward REAL NOT NULL,
                    payload_json TEXT NOT NULL,
                    ts TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS lessons (
                    lesson_id TEXT PRIMARY KEY,
                    round_id TEXT NOT NULL,
                    candidate_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    condition TEXT NOT NULL,
                    rule TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    evidence_json TEXT NOT NULL,
                    ts TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS costs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    round_id TEXT NOT NULL,
                    candidate_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    wall_time_s REAL NOT NULL,
                    gpu_seconds REAL NOT NULL,
                    usd_estimate REAL NOT NULL,
                    ts TEXT NOT NULL
                );
                """
            )

    def insert_trajectory(self, record: TrajectoryRecord) -> None:
        canonical = str(record.candidate.get("canonical_key", ""))
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO trajectories
                (trajectory_id, round_id, generation, workload, artifact_kind, canonical_key, verdict, reward, payload_json, ts)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.trajectory_id,
                    record.round_id,
                    record.generation,
                    record.workload,
                    record.artifact_kind,
                    canonical,
                    record.verdict,
                    float(record.reward),
                    record.to_json(),
                    record.ts,
                ),
            )

    def list_trajectories(self, workload: str = "", limit: int = 200) -> List[TrajectoryRecord]:
        sql = "SELECT payload_json FROM trajectories"
        params: List[Any] = []
        if workload:
            sql += " WHERE workload = ?"
            params.append(workload)
        sql += " ORDER BY rowid ASC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [TrajectoryRecord.from_dict(json.loads(r["payload_json"])) for r in rows]

    def has_canonical_key(self, workload: str, canonical_key: str) -> bool:
        if not canonical_key:
            return False
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM trajectories WHERE workload = ? AND canonical_key = ? LIMIT 1",
                (workload, canonical_key),
            ).fetchone()
        return row is not None

    def insert_lesson(self, lesson: InfraLesson) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO lessons
                (lesson_id, round_id, candidate_id, kind, condition, rule, confidence, evidence_json, ts)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    lesson.lesson_id,
                    lesson.round_id,
                    lesson.candidate_id,
                    lesson.kind,
                    lesson.condition,
                    lesson.rule,
                    float(lesson.confidence),
                    json.dumps(lesson.evidence, ensure_ascii=False),
                    lesson.ts,
                ),
            )

    def list_lessons(self, limit: int = 50) -> List[InfraLesson]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM lessons ORDER BY confidence DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            InfraLesson(
                lesson_id=r["lesson_id"],
                round_id=r["round_id"],
                candidate_id=r["candidate_id"],
                kind=r["kind"],
                condition=r["condition"],
                rule=r["rule"],
                confidence=float(r["confidence"]),
                evidence=json.loads(r["evidence_json"]),
                ts=r["ts"],
            )
            for r in rows
        ]

    def hard_guardrails(self) -> List[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT rule FROM lessons WHERE kind = ? ORDER BY confidence DESC, rowid DESC LIMIT 20",
                (LESSON_GUARDRAIL,),
            ).fetchall()
        return [r["rule"] for r in rows]

    def insert_cost(self, entry: CostEntry) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO costs
                (round_id, candidate_id, role, backend, model, prompt_tokens, completion_tokens, wall_time_s, gpu_seconds, usd_estimate, ts)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.round_id,
                    entry.candidate_id,
                    entry.role,
                    entry.backend,
                    entry.model,
                    int(entry.prompt_tokens),
                    int(entry.completion_tokens),
                    float(entry.wall_time_s),
                    float(entry.gpu_seconds),
                    float(entry.usd_estimate),
                    entry.ts,
                ),
            )

    def cost_summary(self) -> Dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT role,
                       COUNT(*) AS calls,
                       SUM(prompt_tokens) AS prompt_tokens,
                       SUM(completion_tokens) AS completion_tokens,
                       SUM(wall_time_s) AS wall_time_s,
                       SUM(gpu_seconds) AS gpu_seconds,
                       SUM(usd_estimate) AS usd_estimate
                FROM costs
                GROUP BY role
                """
            ).fetchall()
        by_role: Dict[str, Any] = {}
        totals = {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "wall_time_s": 0.0,
            "gpu_seconds": 0.0,
            "usd_estimate": 0.0,
        }
        for r in rows:
            item = {
                "calls": int(r["calls"]),
                "prompt_tokens": int(r["prompt_tokens"] or 0),
                "completion_tokens": int(r["completion_tokens"] or 0),
                "wall_time_s": round(float(r["wall_time_s"] or 0.0), 4),
                "gpu_seconds": round(float(r["gpu_seconds"] or 0.0), 4),
                "usd_estimate": round(float(r["usd_estimate"] or 0.0), 6),
            }
            by_role[r["role"]] = item
            for k in totals:
                totals[k] = round(totals[k] + item[k], 6) if isinstance(totals[k], float) else totals[k] + item[k]
        return {"totals": totals, "by_role": by_role}
