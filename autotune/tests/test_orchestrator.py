"""Orchestrator 单元测试：GPU 并行/串行、资源隔离、队列持久化、runner 容错。

runner 全部注入 fake；不启动 GPU/子进程、不联网。
"""
from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

from autotune.contracts import Job, JobResult
from autotune.orchestrator import (
    Orchestrator,
    default_argv,
    dumps_queue,
    load_queue,
    save_queue,
)


# ---------------------------------------------------------------------------
# 测试替身
# ---------------------------------------------------------------------------
class RecordingRunner:
    """记录每个 job 的开始/结束时间，并 sleep 模拟真实评估耗时。"""

    def __init__(self, delay: float = 0.2, fail_ids: Optional[List[str]] = None) -> None:
        self.delay = float(delay)
        self.fail_ids = set(fail_ids or [])
        self.events: List[Dict[str, Any]] = []
        self.jobs: List[Job] = []
        self._lock = threading.Lock()

    def __call__(self, job: Job) -> JobResult:
        start = time.monotonic()
        with self._lock:
            self.jobs.append(job)
        time.sleep(self.delay)
        end = time.monotonic()
        with self._lock:
            self.events.append(
                {
                    "job_id": job.job_id,
                    "gpu": job.gpu,
                    "port": job.port,
                    "db": job.db,
                    "output_dir": job.output_dir,
                    "start": start,
                    "end": end,
                }
            )
        if job.job_id in self.fail_ids:
            raise RuntimeError("runner boom: %s" % job.job_id)
        return JobResult(
            job_id=job.job_id,
            exit_code=0,
            report_path=str(Path(job.output_dir) / "report.json"),
        )


def make_job(job_id: str, gpu: int, **kwargs: Any) -> Job:
    data: Dict[str, Any] = {
        "job_id": job_id,
        "gpu": gpu,
        "port": 0,
        "workload": "short_chat",
        "rounds": 2,
        "budget_min": 5,
        "fake": True,
    }
    data.update(kwargs)
    return Job.from_dict(data)


def _event(events: List[Dict[str, Any]], job_id: str) -> Dict[str, Any]:
    for event in events:
        if event["job_id"] == job_id:
            return event
    raise AssertionError("no event for %s" % job_id)


def _overlap(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    return min(a["end"], b["end"]) - max(a["start"], b["start"])


class TestOrchestrator(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.workdir = self.root / "work"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_different_gpus_run_in_parallel(self) -> None:
        runner = RecordingRunner(delay=0.2)
        orch = Orchestrator(runner=runner, workdir=self.workdir, base_port=8100)
        orch.submit(make_job("a", gpu=0))
        orch.submit(make_job("b", gpu=1))

        results = orch.run()

        self.assertEqual([r.job_id for r in results], ["a", "b"])
        self.assertTrue(all(r.exit_code == 0 for r in results))
        a = _event(runner.events, "a")
        b = _event(runner.events, "b")
        self.assertGreater(_overlap(a, b), 0.05, "不同 GPU 应并行")

    def test_same_gpu_serial_in_submit_order(self) -> None:
        runner = RecordingRunner(delay=0.15)
        orch = Orchestrator(runner=runner, workdir=self.workdir, base_port=8200)
        orch.submit(make_job("first", gpu=0))
        orch.submit(make_job("second", gpu=0))

        results = orch.run()

        self.assertEqual([r.job_id for r in results], ["first", "second"])
        first = _event(runner.events, "first")
        second = _event(runner.events, "second")
        self.assertLessEqual(first["end"], second["start"] + 0.01, "同 GPU 必须串行")
        self.assertEqual([event["job_id"] for event in runner.events], ["first", "second"])

    def test_mixed_groups(self) -> None:
        runner = RecordingRunner(delay=0.2)
        orch = Orchestrator(runner=runner, workdir=self.workdir)
        orch.submit(make_job("a", gpu=0))
        orch.submit(make_job("b", gpu=0))
        orch.submit(make_job("c", gpu=1))

        orch.run()

        a = _event(runner.events, "a")
        b = _event(runner.events, "b")
        c = _event(runner.events, "c")
        self.assertLessEqual(a["end"], b["start"] + 0.01)
        self.assertGreater(max(_overlap(c, a), _overlap(c, b)), 0.05)

    def test_resource_isolation(self) -> None:
        runner = RecordingRunner(delay=0.01)
        orch = Orchestrator(runner=runner, workdir=self.workdir)
        orch.submit(make_job("j0", gpu=0))
        orch.submit(make_job("j1", gpu=1))
        orch.submit(make_job("j2", gpu=0))

        orch.run()

        ports = [job.port for job in runner.jobs]
        dbs = [job.db for job in runner.jobs]
        outputs = [job.output_dir for job in runner.jobs]
        self.assertEqual(len(set(ports)), 3, "端口必须唯一")
        self.assertEqual(len(set(dbs)), 3, "DB 必须隔离")
        self.assertEqual(len(set(outputs)), 3, "输出目录必须隔离")
        for job in runner.jobs:
            self.assertGreater(job.port, 0)
            self.assertIn("jobs", Path(job.db).parts)
            self.assertTrue(job.db.endswith(".db"))

    def test_explicit_port_and_db_are_preserved(self) -> None:
        runner = RecordingRunner(delay=0.01)
        orch = Orchestrator(runner=runner, workdir=self.workdir)
        db = self.root / "explicit.db"
        orch.submit(make_job("x", gpu=0, port=8300, db=str(db), output_dir=str(self.root / "out")))

        orch.run()

        job = runner.jobs[0]
        self.assertEqual(job.port, 8300)
        self.assertEqual(Path(job.db), db)
        self.assertEqual(Path(job.output_dir), self.root / "out")

    def test_conflicts_raise(self) -> None:
        orch = Orchestrator(runner=RecordingRunner(delay=0.0), workdir=self.workdir)
        orch.submit(make_job("dup", gpu=0))
        with self.assertRaises(ValueError):
            orch.submit(make_job("dup", gpu=1))

        orch2 = Orchestrator(runner=RecordingRunner(delay=0.0), workdir=self.workdir)
        orch2.submit(make_job("p0", gpu=0, port=8400))
        with self.assertRaises(ValueError):
            orch2.submit(make_job("p1", gpu=1, port=8400))

        shared_db = str(self.root / "shared.db")
        orch3 = Orchestrator(runner=RecordingRunner(delay=0.0), workdir=self.workdir)
        orch3.submit(make_job("d0", gpu=0, db=shared_db))
        with self.assertRaises(ValueError):
            orch3.submit(make_job("d1", gpu=1, db=shared_db))

    def test_runner_return_coercion_and_failure(self) -> None:
        def runner(job: Job) -> Any:
            if job.job_id == "boom":
                raise RuntimeError("runner boom")
            if job.job_id == "int":
                return 3
            if job.job_id == "dict":
                return {"exit_code": 7, "report_path": "/tmp/x.json"}
            return JobResult(job_id=job.job_id, exit_code=0)

        orch = Orchestrator(runner=runner, workdir=self.workdir)
        for job_id in ("boom", "int", "dict", "ok"):
            orch.submit(make_job(job_id, gpu=0))

        results = {result.job_id: result for result in orch.run()}

        self.assertEqual(results["boom"].exit_code, 1)
        self.assertIn("runner_error", results["boom"].error)
        self.assertIn("runner boom", results["boom"].error)
        self.assertEqual(results["int"].exit_code, 3)
        self.assertEqual(results["dict"].exit_code, 7)
        self.assertEqual(results["dict"].report_path, "/tmp/x.json")
        self.assertEqual(results["ok"].exit_code, 0)

    def test_empty_queue(self) -> None:
        orch = Orchestrator(runner=RecordingRunner(delay=0.0), workdir=self.workdir)
        self.assertEqual(orch.run(), [])
        self.assertEqual(orch.jobs(), [])

    def test_queue_yaml_roundtrip(self) -> None:
        path = self.root / "queue.yaml"
        jobs = [
            make_job("g0", gpu=0, port=8100, rounds=3, db=str(self.root / "g0.db")),
            make_job("g1", gpu=1, port=8110, rounds=5, fake=False, no_sanity=False,
                     db=str(self.root / "g1.db")),
        ]
        save_queue(path, jobs)
        self.assertTrue(path.exists())
        text = path.read_text(encoding="utf-8")
        self.assertIn("jobs:", text)
        self.assertIn("gpu: 0", text)
        self.assertIn("fake: false", text)

        loaded = load_queue(path)
        self.assertEqual([job.to_dict() for job in loaded], [job.to_dict() for job in jobs])
        self.assertEqual(load_queue(self.root / "missing.yaml"), [])
        self.assertEqual(dumps_queue([]).strip().splitlines()[0], "# autotune orchestrator queue")

    def test_queue_file_autoload_and_run(self) -> None:
        path = self.root / "queue.yaml"
        jobs = [
            make_job("q0", gpu=0, port=8500, db=str(self.root / "q0.db")),
            make_job("q1", gpu=1, port=8510, db=str(self.root / "q1.db")),
        ]
        save_queue(path, jobs)

        runner = RecordingRunner(delay=0.01)
        orch = Orchestrator(runner=runner, workdir=self.workdir, queue_path=path)
        self.assertEqual([job.job_id for job in orch.jobs()], ["q0", "q1"])

        results = orch.run()
        self.assertEqual([r.job_id for r in results], ["q0", "q1"])
        self.assertTrue(all(r.exit_code == 0 for r in results))

        # submit 后队列文件被同步（仍能再次 load）
        orch.submit(make_job("q2", gpu=0, port=8520, db=str(self.root / "q2.db")))
        self.assertEqual([job.job_id for job in load_queue(path)], ["q0", "q1", "q2"])

    def test_default_argv(self) -> None:
        job = make_job(
            "cli",
            gpu=1,
            port=8600,
            rounds=4,
            db=str(self.root / "cli.db"),
            output_dir=str(self.root / "cli-out"),
        )
        argv = default_argv(job)
        self.assertEqual(argv[1:3], ["-m", "autotune.loop"])
        self.assertIn("--gpu", argv)
        self.assertEqual(argv[argv.index("--gpu") + 1], "1")
        self.assertEqual(argv[argv.index("--port") + 1], "8600")
        self.assertEqual(argv[argv.index("--rounds") + 1], "4")
        self.assertIn("--fake", argv)
        self.assertIn("--no-sanity", argv)
        self.assertEqual(argv[argv.index("--out") + 1], str(self.root / "cli-out" / "report.json"))


if __name__ == "__main__":
    unittest.main()
