"""End-to-end test for the minimal runnable EvoInfra demo (`python3 -m evoinfra demo`)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from evoinfra.cli import main as cli_main
from evoinfra.demo.run_demo import run_minimal_demo


class TestMinimalDemo(unittest.TestCase):
    def test_minimal_demo_end_to_end_beats_baseline_and_large_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "demo_run"
            res = run_minimal_demo(out_dir=out_dir, include_vianet=True)

            full_arm = res["arms"]["full"]
            heur_arm = res["arms"]["heuristic_only"]
            lo_arm = res["arms"]["large_only"]
            base = res["baseline_metrics"]

            # EvoDeploy Full must strictly beat baseline, Large-Only, and Heuristic-Only while keeping 100% strict lossless
            self.assertGreater(full_arm["best_reward"], lo_arm["best_reward"])
            self.assertGreater(full_arm["best_reward"], heur_arm["best_reward"])
            self.assertEqual(full_arm["failed_runs"], 0)
            self.assertEqual(heur_arm["failed_runs"], 0)
            self.assertGreaterEqual(lo_arm["failed_runs"], 1)  # lossless fail on unsteered arm
            self.assertGreaterEqual(full_arm["critique_revisions_saved_gpu"], 1)
            self.assertLess(full_arm["best_metrics"]["e2e_p99"], base["e2e_p99"])
            self.assertLess(full_arm["best_metrics"]["ttft_p99"], base["ttft_p99"])

            # Outer-loop training files & executive summary must exist
            self.assertGreaterEqual(res["exports"]["sft_rows"], 1)
            self.assertGreaterEqual(res["exports"]["grpo_rows"], 1)
            self.assertTrue(Path(res["summary_md"]).exists())
            self.assertTrue((out_dir / "vianet_1m_dry" / "vianet_first_read_report.md").exists())

            # Companion Vianet 8xH20 1M S1 co-evolution mock must reach <= 5000ms SLA
            vn_s1 = res["vianet_1m_s1"]
            self.assertIsNotNone(vn_s1)
            vn_full = vn_s1["arms"]["full"]
            vn_heur = vn_s1["arms"]["heuristic_only"]
            vn_lo = vn_s1["arms"]["large_only"]
            self.assertLessEqual(vn_full["best_metrics"]["ttft_p95_ms"], 5000.0)
            self.assertEqual(vn_full["best_metrics"]["within_5s_valid_rate"], 1.0)
            self.assertGreater(vn_full["best_reward"], vn_heur["best_reward"])
            self.assertGreater(vn_heur["best_reward"], vn_lo["best_reward"])
            self.assertTrue(Path(vn_full["dashboard_html"]).exists())

    def test_cli_demo_subcommand(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rc = cli_main(["demo", "--out", str(Path(tmp) / "cli_demo"), "--no-vianet"])
            self.assertEqual(rc, 0)
            self.assertTrue((Path(tmp) / "cli_demo" / "DEMO_SUMMARY.md").exists())


if __name__ == "__main__":
    unittest.main()
