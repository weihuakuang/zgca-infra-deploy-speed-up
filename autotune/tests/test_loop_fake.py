"""离线闭环集成测试：seeds → propose → fake evaluate → report。

不碰 GPU、不碰网络；依赖 A/B/C 三个模块的实现。
"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from autotune import config
from autotune.contracts import VERDICT_OK
from autotune.evaluate import fake_evaluate
from autotune.memory import (
    init_db,
    insert_run,
    list_runs,
    make_record,
    seed_database,
)
from autotune.propose import build_candidates, rank_candidates
from autotune.report import load_records_from_db, render_report


class TestLoopFake(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "mvp.db"
        init_db(self.db)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_seed_propose_fake_report(self) -> None:
        root = Path(config.ROOT) / "results"
        n_seed = seed_database(self.db, str(root))
        self.assertGreaterEqual(n_seed, 1)

        cands = build_candidates(self.db, "short_chat", n=12, seed=42)
        self.assertEqual(len(cands), 12)
        self.assertEqual(len({c.policy.canonical() for c in cands}), len(cands))

        again = build_candidates(self.db, "short_chat", n=12, seed=42)
        self.assertEqual([c.to_dict() for c in cands], [c.to_dict() for c in again])

        rows = list_runs(self.db)
        top = rank_candidates(cands, rows, top_k=3)
        self.assertEqual(len(top), 3)
        self.assertTrue(any(c.source == "anchor" for c in top))

        for c in top:
            r = fake_evaluate(c)
            self.assertEqual(r.verdict, VERDICT_OK)
            insert_run(self.db, make_record(c, r, config.WORKLOAD, config.MACHINE))

        records = load_records_from_db(self.db)
        self.assertGreaterEqual(len(records), len(top))

        out = Path(self.tmp.name) / "report.md"
        render_report(records, str(out), {"seed": 42, "fake": True})
        self.assertTrue(out.exists())
        text = out.read_text(encoding="utf-8")
        self.assertIn("Pareto", text)
        self.assertIn("short_chat", text)
        self.assertTrue((out.parent / "report.json").exists())


if __name__ == "__main__":
    unittest.main()
