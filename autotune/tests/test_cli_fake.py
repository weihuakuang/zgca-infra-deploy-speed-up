"""CLI 级离线验收：python -m autotune mvp --fake 必须一条命令跑通。"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from autotune import config


class TestCliFake(unittest.TestCase):
    def test_mvp_fake_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = tmp_path / "mvp.db"
            report = tmp_path / "report.md"
            cands = tmp_path / "candidates.json"
            cmd = [
                sys.executable, "-m", "autotune", "mvp",
                "--workload", "short_chat",
                "--fake",
                "--seed", "42",
                "--n", "12",
                "--top", "3",
                "--db", str(db),
                "--out", str(report),
                "--candidates-out", str(cands),
            ]
            proc = subprocess.run(cmd, cwd=str(config.ROOT), capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + "\n" + proc.stderr)
            self.assertTrue(db.exists())
            self.assertTrue(report.exists())
            self.assertTrue(cands.exists())
            text = report.read_text(encoding="utf-8")
            self.assertIn("Pareto", text)
            self.assertIn("short_chat", text)
            self.assertIn("fake", text.lower())


if __name__ == "__main__":
    unittest.main()
