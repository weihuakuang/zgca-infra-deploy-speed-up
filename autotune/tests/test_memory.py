"""memory.py / seeds.import_results 单元测试。

全部使用 tempfile.TemporaryDirectory()，不写仓库外固定路径，不依赖 GPU/网络。
"""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from autotune.contracts import (
    Candidate,
    EvalResult,
    Policy,
    RoundRecord,
    RunRecord,
    SpaceSnapshot,
)
from autotune.memory import (
    Memory,
    add_lesson,
    init_db,
    init_round_tables,
    insert_round,
    insert_run,
    insert_snapshot,
    list_lessons,
    list_rounds,
    list_runs,
    list_snapshots,
    make_record,
    query_runs,
    seed_database,
    utc_now_iso,
)
from autotune.seeds.import_results import extract_metrics, import_results


def _record(
    run_id: str,
    ts: str = "2026-11-14T00:00:00+00:00",
    workload: Dict[str, Any] | None = None,
    machine: Dict[str, Any] | None = None,
    metrics: Dict[str, Any] | None = None,
    verdict: str = "ok",
) -> RunRecord:
    """构造测试用 RunRecord。"""
    return RunRecord(
        run_id=run_id,
        ts=ts,
        machine=machine or {"id": "54153", "gpu": "A100"},
        workload=workload or {"name": "short_chat", "concurrency": 64},
        policy=Policy().to_dict(),
        argv=["python", "-m", "bench"],
        metrics=metrics or {"e2e_p99": 5000.0, "throughput_rps": 13.0},
        verdict=verdict,
        artifacts={"summary": "run_summary.json"},
        budget={"minutes": 90},
    )


def _write_json(path: Path, payload: Any) -> None:
    """在临时目录里写 JSON fixture。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _build_results_tree(root: Path) -> None:
    """构造覆盖三类扫描规则的临时 results 目录。"""
    _write_json(
        root / "sweep_20261108" / "block" / "sweep_summary.json",
        {
            "grid": "block_size=16,32,64",
            "concurrency": 64,
            "repeat": 1,
            "rows": [
                {
                    "配置": {"block_size": "16"},
                    "请求/s": 13.4,
                    "输出tok/s": 1700.0,
                    "TTFT_p50": 900.0,
                    "TTFT_p99": 2600.0,
                    "E2E_p50": 4700.0,
                    "E2E_p99": 5400.0,
                    "ITL均值": 29.6,
                    "显存峰值": 69.1,
                },
                {
                    "配置": {"block_size": "32"},
                    "请求/s": 13.3,
                },
                {
                    # 只有 TTFT，没有 E2E p99 / 吞吐 -> 必须跳过
                    "配置": {"block_size": "64"},
                    "TTFT_p50": 900.0,
                },
            ],
        },
    )

    _write_json(
        root / "server_54153" / "short_chat" / "short_chat_c64_summary.json",
        {
            "重复次数": 3,
            "请求吞吐_rps": 13.42,
            "输出token吞吐_tps": 1717.4,
            "ITL均值_中位": 29.6,
            "显存峰值_GB": 69.29,
            "首token_ms": {"p50": 939.8, "p95": 1980.1, "p99": 2629.3},
            "完成_ms": {"p50": 4758.1, "p95": 5225.9, "p99": 5478.7},
            "失败归因": {},
            "并发": 64,
            "模式": "closed",
            "label": "short_chat_c64",
        },
    )

    _write_json(
        root / "server_54153" / "short_chat" / "short_chat_c128_summary.json",
        {
            "请求吞吐_rps": 12.0,
            "完成_ms": {"p50": 5000.0, "p99": 6000.0},
            "失败归因": {"timeout": 2},
            "并发": 128,
        },
    )

    _write_json(
        root / "exp_20261108" / "prefix_off" / "agent_tool_summary.json",
        {
            "引擎": "vLLM",
            "负载": "agent_tool",
            "模式": "session",
            "并发": 8,
            "请求吞吐_rps": 0.9,
            "输出token吞吐_tps": 114.7,
            "首token_ms": {"p50": 933.6, "p99": 3785.1},
            "完成_ms": {"p50": 4187.9, "p99": 6313.3},
            "ITL均值_中位": 21.98,
            "显存峰值_GB": 69.29,
            "失败归因": {},
        },
    )

    # 只有吞吐、没有 E2E p99：按契约仍然导入
    _write_json(
        root / "exp_20261108" / "prefix_on" / "throughput_only_summary.json",
        {"请求吞吐_rps": 5.0, "负载": "agent_tool"},
    )

    # 完全无法识别的字段：跳过
    _write_json(
        root / "exp_20261108" / "bogus" / "unknown_summary.json",
        {"foo": 1, "bar": [2, 3]},
    )


class TestMakeRecord(unittest.TestCase):
    def test_fields_copied_from_contract(self) -> None:
        policy = Policy(block_size=32, max_num_seqs=96,
                        max_num_batched_tokens=16384,
                        gpu_memory_utilization=0.88,
                        enable_prefix_caching=True,
                        kv_offloading_size_gib=8.0)
        candidate = Candidate(id="c001", policy=policy, source="anchor")
        result = EvalResult(
            run_id="mvp_c001",
            candidate_id="c001",
            verdict="ok",
            metrics={"e2e_p99": 5000.0, "throughput_rps": 13.5},
            artifacts={"summary": "run_summary.json"},
            budget={"minutes": 90},
            argv=["python", "-m", "engine.runtime.launch"],
            error="",
        )
        workload = {"name": "short_chat", "concurrency": 64}
        machine = {"id": "54153", "gpu": "A100"}
        record = make_record(candidate, result, workload, machine)

        self.assertEqual(record.run_id, "mvp_c001")
        self.assertEqual(record.policy, policy.to_dict())
        self.assertEqual(record.argv, result.argv)
        self.assertEqual(record.metrics, result.metrics)
        self.assertEqual(record.verdict, "ok")
        self.assertEqual(record.artifacts, result.artifacts)
        self.assertEqual(record.budget, result.budget)
        self.assertEqual(record.machine, machine)
        self.assertEqual(record.workload, workload)

        parsed = datetime.fromisoformat(record.ts)
        self.assertIsNotNone(parsed.tzinfo)
        self.assertEqual(parsed.utcoffset().total_seconds(), 0)

    def test_ts_is_utc_now(self) -> None:
        record = make_record(
            Candidate(id="c0", policy=Policy()),
            EvalResult(run_id="r0", candidate_id="c0", verdict="ok"),
            {"name": "short_chat"},
            {"id": "54153"},
        )
        self.assertLessEqual(abs(datetime.fromisoformat(record.ts)
                                 - datetime.fromisoformat(utc_now_iso())).total_seconds(), 5)


class TestMemoryStorage(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "nested" / "mvp.db"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_init_db_creates_tables(self) -> None:
        init_db(self.db)
        self.assertTrue(self.db.exists())
        with sqlite3.connect(str(self.db)) as conn:
            names = {row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertIn("runs", names)
        self.assertIn("lessons", names)

    def test_insert_is_idempotent_and_replaces(self) -> None:
        insert_run(self.db, _record("r1", metrics={"e2e_p99": 1.0}))
        insert_run(self.db, _record("r1", metrics={"e2e_p99": 2.0}))
        rows = list_runs(self.db)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].metrics["e2e_p99"], 2.0)

    def test_round_trip_preserves_json(self) -> None:
        record = _record(
            "r-json",
            workload={"name": "short_chat", "备注": "中文负载"},
            metrics={"e2e_p99": 1.5, "备注": "中文"},
        )
        insert_run(self.db, record)
        restored = list_runs(self.db)[0]
        self.assertEqual(restored.workload, record.workload)
        self.assertEqual(restored.metrics, record.metrics)
        with sqlite3.connect(str(self.db)) as conn:
            raw = conn.execute("SELECT metrics FROM runs WHERE run_id='r-json'").fetchone()[0]
        self.assertIn("中文", raw)  # ensure_ascii=False

    def test_query_filters_workload_and_machine(self) -> None:
        insert_run(self.db, _record(
            "a", ts="2026-11-14T01:00:00+00:00",
            workload={"name": "short_chat"}, machine={"id": "54153"}))
        insert_run(self.db, _record(
            "b", ts="2026-11-14T02:00:00+00:00",
            workload={"name": "short_chat"}, machine={"id": "other"}))
        insert_run(self.db, _record(
            "c", ts="2026-11-14T03:00:00+00:00",
            workload={"name": "agent_tool"}, machine={"id": "54153"}))

        short = query_runs(self.db, "short_chat")
        self.assertEqual([r.run_id for r in short], ["b", "a"])  # ts 倒序
        self.assertEqual([r.run_id for r in query_runs(self.db, "short_chat", machine="54153")], ["a"])
        self.assertEqual([r.run_id for r in query_runs(self.db, "agent_tool")], ["c"])
        self.assertEqual(query_runs(self.db, "missing"), [])
        self.assertEqual(query_runs(self.db, "short_chat", k=0), [])
        self.assertEqual(len(query_runs(self.db, "short_chat", k=1)), 1)

    def test_query_derives_workload_from_trace(self) -> None:
        insert_run(self.db, _record("t", workload={"trace": "/data/short_chat_1000.jsonl"}))
        self.assertEqual([r.run_id for r in query_runs(self.db, "short_chat")], ["t"])

    def test_list_runs_prefix(self) -> None:
        insert_run(self.db, _record("seed:x/one", ts="2026-11-14T01:00:00+00:00"))
        insert_run(self.db, _record("seed:x/two", ts="2026-11-14T02:00:00+00:00"))
        insert_run(self.db, _record("mvp:c001", ts="2026-11-14T03:00:00+00:00"))
        self.assertEqual([r.run_id for r in list_runs(self.db, "seed:x/")],
                         ["seed:x/two", "seed:x/one"])
        self.assertEqual([r.run_id for r in list_runs(self.db)], ["mvp:c001", "seed:x/two", "seed:x/one"])

    def test_lessons(self) -> None:
        add_lesson(self.db, "r1", "oom", "gpu_memory_utilization 0.92 会 OOM")
        add_lesson(self.db, "r1", "win", "block_size=16 更快")
        lessons = list_lessons(self.db, "r1")
        self.assertEqual(len(lessons), 2)
        self.assertEqual(lessons[0]["kind"], "oom")
        self.assertIn("OOM", lessons[0]["text"])
        self.assertTrue(lessons[0]["ts"])
        self.assertEqual(len(list_lessons(self.db)), 2)

    def test_memory_class_api(self) -> None:
        memory = Memory(self.db)
        memory.insert(_record("m1", workload={"name": "short_chat"}))
        memory.add_lesson("m1", "note", "hello")
        self.assertEqual([r.run_id for r in memory.query("short_chat")], ["m1"])
        self.assertEqual([r.run_id for r in memory.list_runs("m")], ["m1"])
        self.assertEqual(len(list_lessons(self.db, "m1")), 1)


class TestRoundAndSnapshotTables(unittest.TestCase):
    """v0.5 rounds / space_snapshots 的建表、幂等与 JSON 往返。"""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "nested" / "mvp.db"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _round(self, round_id: str = "r1", started_at: str = "2026-11-14T00:00:00+00:00") -> RoundRecord:
        return RoundRecord(
            round_id=round_id,
            workload="short_chat",
            plan={"workload": "short_chat", "direction": "seqs", "备注": "高并发"},
            space_version="v1",
            candidates=["c1", "c2"],
            evaluated=["c1"],
            lessons=["L-r1-oom-condition-oom"],
            stop_reason=None,
            budget={"minutes": 30, "备注": "预算"},
            started_at=started_at,
            finished_at=started_at,
        )

    def test_init_round_tables_is_idempotent(self) -> None:
        init_round_tables(self.db)
        init_round_tables(self.db)
        self.assertTrue(self.db.exists())
        with sqlite3.connect(str(self.db)) as conn:
            names = {row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertIn("rounds", names)
        self.assertIn("space_snapshots", names)

    def test_round_round_trip_and_idempotent_write(self) -> None:
        record = self._round()
        insert_round(self.db, record)
        insert_round(self.db, record)
        rows = list_rounds(self.db)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].to_dict(), record.to_dict())
        self.assertIsNone(rows[0].stop_reason)

        with sqlite3.connect(str(self.db)) as conn:
            raw = conn.execute("SELECT plan FROM rounds WHERE round_id='r1'").fetchone()[0]
        self.assertIn("高并发", raw)  # ensure_ascii=False

    def test_insert_round_replaces_same_id(self) -> None:
        insert_round(self.db, self._round())
        changed = self._round()
        changed.stop_reason = "patience"
        changed.finished_at = "2026-11-14T01:00:00+00:00"
        insert_round(self.db, changed)
        rows = list_rounds(self.db)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].stop_reason, "patience")

    def test_list_rounds_prefix_and_order(self) -> None:
        insert_round(self.db, self._round("r2", "2026-11-14T02:00:00+00:00"))
        insert_round(self.db, self._round("r1", "2026-11-14T01:00:00+00:00"))
        insert_round(self.db, self._round("other", "2026-11-14T03:00:00+00:00"))
        self.assertEqual([r.round_id for r in list_rounds(self.db)], ["r1", "r2", "other"])
        self.assertEqual([r.round_id for r in list_rounds(self.db, "r")], ["r1", "r2"])

    def test_snapshot_round_trip_and_replace(self) -> None:
        snapshot = SpaceSnapshot(
            version="v1",
            parent="v0",
            space={"weights": {"max_num_seqs": 1.0}, "备注": "中文"},
            change_reason="low_throughput_family",
            created_at="2026-11-14T00:00:00+00:00",
        )
        insert_snapshot(self.db, snapshot)
        insert_snapshot(self.db, snapshot)
        rows = list_snapshots(self.db)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].to_dict(), snapshot.to_dict())

        updated = SpaceSnapshot(
            version="v1",
            parent="v0",
            space={"weights": {"max_num_seqs": 0.5}},
            change_reason="manual",
            created_at="2026-11-14T00:30:00+00:00",
        )
        insert_snapshot(self.db, updated)
        rows = list_snapshots(self.db)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].change_reason, "manual")

    def test_list_snapshots_order(self) -> None:
        insert_snapshot(self.db, SpaceSnapshot(
            version="v2", parent="v1", space={},
            created_at="2026-11-14T02:00:00+00:00"))
        insert_snapshot(self.db, SpaceSnapshot(
            version="v1", parent="v0", space={},
            created_at="2026-11-14T01:00:00+00:00"))
        self.assertEqual([s.version for s in list_snapshots(self.db)], ["v1", "v2"])

    def test_type_guard(self) -> None:
        with self.assertRaises(TypeError):
            insert_round(self.db, _record("not-a-round"))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            insert_snapshot(self.db, _record("not-a-snapshot"))  # type: ignore[arg-type]

    def test_memory_class_wrapper(self) -> None:
        memory = Memory(self.db)
        memory.insert_round(self._round("m1"))
        memory.insert_snapshot(SpaceSnapshot(
            version="vm1", parent="", space={"a": 1},
            created_at="2026-11-14T00:00:00+00:00"))
        self.assertEqual([r.round_id for r in memory.list_rounds("m")], ["m1"])
        self.assertEqual([s.version for s in memory.list_snapshots()], ["vm1"])
        # 原有 runs/lessons 行为不受影响
        memory.insert(_record("keep"))
        self.assertEqual([r.run_id for r in memory.list_runs()], ["keep"])


class TestSeedImport(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "results"
        _build_results_tree(self.root)
        self.db = Path(self.tmp.name) / "mvp.db"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_import_count_and_ids(self) -> None:
        count = import_results(self.db, str(self.root))
        # sweep 2 行（第 3 行缺 E2E/吞吐）+ server 2 + exp 2
        self.assertEqual(count, 6)
        rows = list_runs(self.db)
        self.assertEqual(len(rows), 6)
        ids = [r.run_id for r in rows]
        self.assertEqual(len(ids), len(set(ids)))
        for run_id in ids:
            self.assertTrue(run_id.startswith("seed:"), run_id)
        self.assertIn("seed:sweep_20261108/block/sweep_summary.json#0", ids)
        self.assertIn("seed:server_54153/short_chat/short_chat_c64_summary.json", ids)
        self.assertIn("seed:exp_20261108/prefix_off/agent_tool_summary.json", ids)

    def test_import_is_idempotent(self) -> None:
        first = import_results(self.db, str(self.root))
        second = import_results(self.db, str(self.root))
        self.assertEqual(first, second)
        self.assertEqual(len(list_runs(self.db)), first)

    def test_metrics_normalized(self) -> None:
        import_results(self.db, str(self.root))
        rows = {r.run_id: r for r in list_runs(self.db)}

        sweep = rows["seed:sweep_20261108/block/sweep_summary.json#0"]
        self.assertEqual(sweep.metrics["throughput_rps"], 13.4)
        self.assertEqual(sweep.metrics["output_tps"], 1700.0)
        self.assertEqual(sweep.metrics["ttft_p50"], 900.0)
        self.assertEqual(sweep.metrics["ttft_p99"], 2600.0)
        self.assertEqual(sweep.metrics["e2e_p50"], 4700.0)
        self.assertEqual(sweep.metrics["e2e_p99"], 5400.0)
        self.assertEqual(sweep.metrics["itl_mean"], 29.6)
        self.assertEqual(sweep.metrics["vram_peak_gb"], 69.1)
        self.assertEqual(sweep.metrics["failures"], 0)
        self.assertEqual(sweep.policy["block_size"], 16)
        self.assertEqual(sweep.workload["name"], "short_chat")
        self.assertEqual(sweep.workload["concurrency"], 64)
        self.assertEqual(sweep.artifacts["summary"], "sweep_20261108/block/sweep_summary.json")

        server = rows["seed:server_54153/short_chat/short_chat_c64_summary.json"]
        self.assertEqual(server.metrics["throughput_rps"], 13.42)
        self.assertEqual(server.metrics["ttft_p99"], 2629.3)
        self.assertEqual(server.metrics["e2e_p99"], 5478.7)
        self.assertEqual(server.metrics["itl_mean"], 29.6)
        self.assertEqual(server.metrics["vram_peak_gb"], 69.29)
        self.assertEqual(server.metrics["failures"], 0)
        self.assertEqual(server.verdict, "ok")
        self.assertEqual(server.workload["concurrency"], 64)

        exp = rows["seed:exp_20261108/prefix_off/agent_tool_summary.json"]
        self.assertEqual(exp.workload["name"], "agent_tool")
        self.assertEqual(exp.metrics["e2e_p99"], 6313.3)
        self.assertEqual(exp.metrics["failures"], 0)

    def test_failures_attribution(self) -> None:
        import_results(self.db, str(self.root))
        rows = {r.run_id: r for r in list_runs(self.db)}
        failed = rows["seed:server_54153/short_chat/short_chat_c128_summary.json"]
        self.assertEqual(failed.metrics["failures"], 2)
        self.assertEqual(failed.verdict, "timeout")

    def test_throughput_only_record_imported(self) -> None:
        import_results(self.db, str(self.root))
        rows = {r.run_id: r for r in list_runs(self.db)}
        only = rows["seed:exp_20261108/prefix_on/throughput_only_summary.json"]
        self.assertEqual(only.metrics["throughput_rps"], 5.0)
        self.assertNotIn("e2e_p99", only.metrics)
        self.assertFalse(any("unknown_summary" in rid for rid in rows))

    def test_seed_database_wrapper_and_missing_root(self) -> None:
        self.assertEqual(seed_database(self.db, str(self.root)), 6)
        self.assertEqual(import_results(Path(self.tmp.name) / "other.db",
                                        str(Path(self.tmp.name) / "nope")), 0)

    def test_extract_metrics_english_keys(self) -> None:
        metrics = extract_metrics({
            "throughput_rps": 9.5,
            "e2e_p99": 123.0,
            "ttft_p99": 45.0,
            "vram_peak_gb": 70.0,
        })
        self.assertEqual(metrics["throughput_rps"], 9.5)
        self.assertEqual(metrics["e2e_p99"], 123.0)
        self.assertEqual(metrics["failures"], 0)


if __name__ == "__main__":
    unittest.main()
