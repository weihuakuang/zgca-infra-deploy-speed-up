"""report.py 单测（不依赖 GPU / 网络）。"""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from autotune.contracts import Policy, RunRecord
from autotune.report import (
    Reporter,
    load_records_from_db,
    next_suggestions,
    pareto_front,
    render_report,
)

WORKLOAD = {"name": "short_chat", "mode": "closed", "concurrency": 64, "limit": 120}
MACHINE = {"id": "54153", "gpu": "NVIDIA A100-SXM4-80GB", "gpu_count": 2, "vram_gb": 80}
META = {
    "date": "2026-11-14",
    "seed": 42,
    "budget_min": 90,
    "fake": True,
    "engine": "vLLM 0.30.0+cu129",
    "machine": MACHINE,
    "workload": WORKLOAD,
}

BASELINE = Policy()


def make_record(
    run_id,
    *,
    policy=None,
    e2e=10.0,
    ttft=500.0,
    throughput=20.0,
    vram=70.0,
    verdict="ok",
    sanity_lossless=None,
    failures=0,
    artifacts=None,
    extra_metrics=None,
    workload=None,
) -> RunRecord:
    metrics = {
        "e2e_p99": e2e,
        "ttft_p99": ttft,
        "throughput_rps": throughput,
        "vram_peak_gb": vram,
        "failures": failures,
    }
    if sanity_lossless is not None:
        metrics["sanity_lossless"] = sanity_lossless
    if extra_metrics:
        metrics.update(extra_metrics)
    return RunRecord(
        run_id=run_id,
        ts="2026-11-14T10:00:00+00:00",
        machine=dict(MACHINE),
        workload=dict(workload or WORKLOAD),
        policy=(policy or Policy()).to_dict(),
        argv=["python", "-m", "bench.scripts.run_baseline"],
        metrics=metrics,
        verdict=verdict,
        artifacts=dict(artifacts or {"run_dir": f"autotune/runs/{run_id}"}),
        budget={"budget_min": 90},
    )


def sample_records():
    return [
        make_record(
            "run-baseline",
            policy=BASELINE,
            e2e=10.0,
            ttft=500.0,
            throughput=20.0,
            vram=70.0,
            artifacts={"run_dir": "autotune/runs/run-baseline", "source": "baseline"},
        ),
        make_record(
            "run-fast",
            policy=Policy(max_num_seqs=96, gpu_memory_utilization=0.88),
            e2e=8.0,
            ttft=420.0,
            throughput=25.0,
            vram=74.0,
            artifacts={"run_dir": "autotune/runs/run-fast", "source": "diverse"},
        ),
        make_record(
            "run-oom",
            policy=Policy(max_num_seqs=128, gpu_memory_utilization=0.90),
            e2e=None,
            ttft=None,
            throughput=None,
            vram=None,
            verdict="oom",
            artifacts={"run_dir": "autotune/runs/run-oom", "source": "mutation"},
        ),
        make_record(
            "run-lossy",
            policy=Policy(block_size=32),
            e2e=1.0,
            ttft=100.0,
            throughput=50.0,
            vram=60.0,
            sanity_lossless=False,
            artifacts={"run_dir": "autotune/runs/run-lossy", "source": "mutation"},
        ),
    ]


class ParetoTest(unittest.TestCase):
    def test_pareto_filters_and_dominance(self):
        records = [
            make_record("a", e2e=10.0, throughput=20.0, vram=70.0),
            make_record("b", e2e=9.0, throughput=22.0, vram=72.0),
            make_record("c", e2e=12.0, throughput=15.0, vram=75.0),  # 被 a 支配
            make_record("d", e2e=1.0, throughput=99.0, vram=50.0, verdict="oom"),
            make_record(
                "e",
                e2e=1.0,
                throughput=99.0,
                vram=50.0,
                sanity_lossless=False,
            ),
            make_record("f", e2e=None, throughput=10.0),
        ]
        front = pareto_front(records)
        self.assertEqual({r.run_id for r in front}, {"a", "b"})
        # 排序：e2e 升序
        self.assertEqual([r.run_id for r in front], ["b", "a"])

    def test_pareto_missing_vram_is_not_dropped(self):
        records = [
            make_record("no-vram", e2e=8.0, throughput=5.0, vram=None),
            make_record("with-vram", e2e=9.0, throughput=20.0, vram=70.0),
        ]
        # no-vram 的 VRAM 视为 +inf：e2e 更优，仍在前沿
        front = pareto_front(records)
        self.assertEqual({r.run_id for r in front}, {"no-vram", "with-vram"})

    def test_pareto_empty(self):
        self.assertEqual(pareto_front([]), [])
        self.assertEqual(pareto_front([make_record("x", verdict="timeout")]), [])


class SuggestionsTest(unittest.TestCase):
    def test_suggestions_cover_failure_signatures(self):
        records = [
            make_record("run-baseline", e2e=10.0, throughput=25.0, vram=70.0),
            make_record("run-oom", e2e=None, throughput=None, vram=None, verdict="oom"),
            make_record("run-timeout", e2e=None, throughput=None, vram=None, verdict="timeout"),
            make_record(
                "run-slow",
                e2e=40.0,
                throughput=2.0,
                vram=75.0,
                policy=Policy(max_num_seqs=32),
                extra_metrics={"prefix_hit_rate": 0.05},
            ),
        ]
        suggestions = next_suggestions(records)
        self.assertGreaterEqual(len(suggestions), 3)
        self.assertLessEqual(len(suggestions), 5)
        joined = "\n".join(suggestions)
        self.assertIn("OOM", joined)
        self.assertIn("超时", joined)
        self.assertIn("run-oom", joined)
        for suggestion in suggestions:
            self.assertTrue(suggestion.strip())

    def test_suggestions_without_failures(self):
        records = [make_record("run-baseline", e2e=10.0, throughput=20.0, vram=70.0)]
        suggestions = next_suggestions(records)
        self.assertGreaterEqual(len(suggestions), 3)
        self.assertLessEqual(len(suggestions), 5)


class RenderTest(unittest.TestCase):
    def test_render_markdown_and_json(self):
        records = sample_records()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.md"
            markdown = Reporter().render(records, str(out), dict(META))

            self.assertTrue(out.exists())
            self.assertEqual(out.read_text(encoding="utf-8"), markdown)

            for token in (
                "autotune MVP 报告",
                "2026-11-14",
                "seed：42",
                "54153",
                "short_chat",
                "vLLM 0.30.0+cu129",
                "90 min",
                "| id | source |",
                "TTFT p99",
                "E2E p99",
                "Pareto 前沿",
                "失败签名汇总",
                "下一轮建议",
                "诚实声明",
                "fake",
                "sanity",
                "run-baseline",
                "autotune/runs/run-fast",
                "n/a",
            ):
                self.assertIn(token, markdown, token)

            # Δ baseline：run-fast 比 baseline 低 20%
            self.assertIn("-20.0%", markdown)

            json_path = Path(tmp) / "report.json"
            self.assertTrue(json_path.exists())
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["counts"]["total"], 4)
            self.assertEqual(payload["seed"], 42)
            self.assertEqual(payload["baseline_run_id"], "run-baseline")
            self.assertEqual(
                {row["run_id"] for row in payload["pareto_rows"]}, {"run-baseline", "run-fast"}
            )
            self.assertGreaterEqual(len(payload["suggestions"]), 3)
            self.assertEqual(len(payload["records"]), 4)
            self.assertIn("oom", payload["failure_signatures"])

    def test_render_without_baseline_uses_na(self):
        records = [
            make_record(
                "run-only",
                policy=Policy(max_num_seqs=96),
                e2e=10.0,
                throughput=20.0,
                vram=70.0,
            )
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "no_baseline.md"
            markdown = render_report(records, str(out), {**META, "fake": False})
            self.assertIn("n/a", markdown)
            row = next(
                line for line in markdown.splitlines() if line.startswith("| run-only")
            )
            self.assertIn("n/a", row)

    def test_render_empty_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "empty.md"
            markdown = render_report([], str(out), dict(META))
            self.assertIn("autotune MVP 报告", markdown)
            payload = json.loads((Path(tmp) / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["counts"]["total"], 0)
            self.assertEqual(payload["pareto"], [])

    def test_render_handles_string_metrics(self):
        record = make_record("run-str", e2e="1,234.5ms", throughput="18.2", vram="70.1GB")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "str.md"
            markdown = render_report([record], str(out), dict(META))
            self.assertIn("1234.5", markdown)
            payload = json.loads((Path(tmp) / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(len(payload["records"]), 1)


class LoadRecordsTest(unittest.TestCase):
    def _make_db(self, path: Path) -> None:
        conn = sqlite3.connect(str(path))
        try:
            conn.execute(
                "CREATE TABLE runs ("
                "run_id TEXT PRIMARY KEY, ts TEXT NOT NULL, machine TEXT NOT NULL, "
                "workload TEXT NOT NULL, policy TEXT NOT NULL, argv TEXT NOT NULL, "
                "metrics TEXT NOT NULL, verdict TEXT NOT NULL, artifacts TEXT NOT NULL, "
                "budget TEXT NOT NULL)"
            )
            for record in (
                make_record("seed:a", e2e=10.0),
                make_record("run:b", e2e=9.0),
            ):
                conn.execute(
                    "INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (
                        record.run_id,
                        record.ts,
                        json.dumps(record.machine),
                        json.dumps(record.workload),
                        json.dumps(record.policy),
                        json.dumps(record.argv),
                        json.dumps(record.metrics),
                        record.verdict,
                        json.dumps(record.artifacts),
                        json.dumps(record.budget),
                    ),
                )
            conn.commit()
        finally:
            conn.close()

    def test_load_all_and_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mvp.db"
            self._make_db(db)

            all_records = load_records_from_db(db)
            self.assertEqual({r.run_id for r in all_records}, {"seed:a", "run:b"})
            by_id = {r.run_id: r for r in all_records}
            self.assertAlmostEqual(by_id["seed:a"].metrics["e2e_p99"], 10.0)
            self.assertAlmostEqual(by_id["run:b"].metrics["e2e_p99"], 9.0)

            filtered = load_records_from_db(db, prefix="seed:")
            self.assertEqual([r.run_id for r in filtered], ["seed:a"])

    def test_load_missing_db_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(load_records_from_db(Path(tmp) / "nope.db"), [])


if __name__ == "__main__":
    unittest.main()
