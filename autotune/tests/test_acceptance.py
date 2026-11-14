"""MVP 验收测试：边界、guard、offload 参数、冻结区。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from autotune import config
from autotune.contracts import Policy
from autotune.runtime_guard import (
    verify_freeze,
    verify_submission,
    write_policy_config,
)


class TestAcceptance(unittest.TestCase):
    def test_offload_config_adds_native_backend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mvp_x.json"
            write_policy_config(Policy(kv_offloading_size_gib=8.0), path)
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["kv_offloading_size_gib"], 8.0)
            self.assertIn("--kv-offloading-backend", payload["extra_args"])
            self.assertIn("native", payload["extra_args"])

    def test_whitelist_accepts_engine_config_and_rejects_bench(self) -> None:
        ok, _ = verify_submission(["configs/engine/mvp_c001.json"])
        self.assertTrue(ok)
        bad, msg = verify_submission(["bench/scripts/run_baseline.py"])
        self.assertFalse(bad)
        self.assertIn("越界", msg)

    def test_freeze_passes(self) -> None:
        ok, msg = verify_freeze(str(config.ROOT))
        self.assertTrue(ok, msg)


if __name__ == "__main__":
    unittest.main()
