"""Tests for built-in EvoInfra HTML + SVG auto-visualization dashboards."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from evoinfra.cli import main as cli_main
from evoinfra.config import EvoInfraConfig, default_task_for_workload
from evoinfra.runner import EvoInfraRunner
from evoinfra.viz import render_comparison_dashboard, render_run_dashboard_from_dir


class TestEvoInfraViz(unittest.TestCase):
    def test_runner_auto_generates_dashboard_html(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = EvoInfraConfig(
                run_name="viz_unit_run",
                output_dir=str(Path(td) / "r1"),
                task=default_task_for_workload("agent_tool"),
            )
            cfg.loop.rounds = 2
            cfg.loop.candidates_per_round = 2
            summary = EvoInfraRunner(cfg).run()

            dash = Path(summary["dashboard"])
            self.assertTrue(dash.exists())
            html_text = dash.read_text(encoding="utf-8")
            self.assertIn("<svg", html_text)
            self.assertIn("Pareto Frontier", html_text)
            self.assertIn("Evolution Reward Trajectory", html_text)
            self.assertIn("viz_unit_run", html_text)

            # Re-render via standalone CLI `visualize --run-dir`
            out2 = Path(td) / "rerender.html"
            rc = cli_main(["visualize", "--run-dir", str(Path(td) / "r1"), "--out", str(out2)])
            self.assertEqual(rc, 0)
            self.assertTrue(out2.exists())

    def test_ablate_auto_generates_comparison_dashboard_and_cli_runs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "ab"
            rc = cli_main([
                "ablate",
                "--workload", "agent_tool",
                "--out", str(out_dir),
                "--rounds", "2",
                "--candidates", "1",
                "--arms", "full,large_only",
            ])
            self.assertEqual(rc, 0)
            ab_dash = out_dir / "ablation_dashboard.html"
            self.assertTrue(ab_dash.exists())
            text = ab_dash.read_text(encoding="utf-8")
            self.assertIn("Combined Pareto Frontier", text)
            self.assertIn("full", text)
            self.assertIn("large_only", text)

            # Multi-run CLI visualize
            cmp_out = Path(td) / "cmp.html"
            rc2 = cli_main([
                "visualize",
                "--runs",
                f"ArmFull={out_dir / 'full'}",
                f"ArmCodex={out_dir / 'large_only'}",
                "--out",
                str(cmp_out),
                "--title",
                "Unit Comparison",
            ])
            self.assertEqual(rc2, 0)
            self.assertTrue(cmp_out.exists())
            self.assertIn("Unit Comparison", cmp_out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
