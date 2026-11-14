"""报告 baseline 识别：不同 workload 的 baseline anchor 必须被认出来。

否则 agent_tool / long_context 批次的报告里 Δ baseline 全是 n/a。
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from autotune.__main__ import _baseline_policies, _persist
from autotune.contracts import VERDICT_OK, Candidate, EvalResult, Policy
from autotune.memory import init_db
from autotune.space import anchors


def _result(candidate_id: str) -> EvalResult:
    return EvalResult(
        run_id=f"run_{candidate_id}",
        candidate_id=candidate_id,
        verdict=VERDICT_OK,
        metrics={"e2e_p99": 2000.0, "throughput_rps": 4.5, "vram_peak_gb": 70.0},
        artifacts={},
    )


class TestReportBaseline(unittest.TestCase):
    def test_default_policy_is_baseline_everywhere(self) -> None:
        default = Policy().canonical()
        for workload in ("short_chat", "agent_tool", "long_context"):
            with self.subTest(workload=workload):
                self.assertIn(default, _baseline_policies(workload))

    def test_workload_anchor_is_baseline(self) -> None:
        for workload in ("agent_tool", "long_context"):
            with self.subTest(workload=workload):
                anchor = anchors(workload)[0].canonical()
                self.assertIn(anchor, _baseline_policies(workload))

    def test_persist_marks_anchor_baseline(self) -> None:
        anchor_policy = anchors("agent_tool")[0]
        other = Policy.from_dict(anchor_policy.to_dict())
        other.max_num_seqs = 24
        other.gpu_memory_utilization = 0.88
        cands = [
            Candidate(id="c000", policy=anchor_policy, source="anchor", reason="baseline"),
            Candidate(id="c001", policy=other, source="anchor", reason="high conc"),
        ]
        results = [_result("c000"), _result("c001")]
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mvp.db"
            init_db(db)
            records = _persist(db, cands, results, workload="agent_tool")
        by_id = {r.run_id: r for r in records}
        self.assertIs(by_id["run_c000"].artifacts.get("baseline"), True)
        self.assertNotIn("baseline", by_id["run_c001"].artifacts)

    def test_persist_does_not_mark_short_chat_c004(self) -> None:
        c004 = Policy(block_size=64, max_num_seqs=128, max_num_batched_tokens=16384,
                      gpu_memory_utilization=0.85)
        cands = [Candidate(id="c004", policy=c004, source="mutation")]
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mvp.db"
            init_db(db)
            records = _persist(db, cands, [_result("c004")], workload="short_chat")
        self.assertNotIn("baseline", records[0].artifacts)

    def test_persist_writes_real_workload_name(self) -> None:
        cands = [Candidate(id="c001", policy=Policy(max_num_seqs=24), source="anchor")]
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mvp.db"
            init_db(db)
            records = _persist(db, cands, [_result("c001")], workload="agent_tool")
        self.assertEqual(records[0].workload["name"], "agent_tool")
        self.assertEqual(records[0].workload["mode"], "session")
        self.assertEqual(records[0].workload["concurrency"], 20)


if __name__ == "__main__":
    unittest.main()
