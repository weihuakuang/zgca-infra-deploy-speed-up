"""Unit & integration tests for WorktreeS2Verifier (isolated git worktree two-stage funnel)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from evoinfra.config import VerifierConfig, default_task_for_workload
from evoinfra.contracts import (
    ARTIFACT_PARAM_S1,
    ARTIFACT_PATCH_S2,
    VERDICT_LOSSLESS_FAIL,
    VERDICT_OK,
    VERDICT_OOM,
    VERDICT_SKIPPED,
    VERDICT_SMOKE_FAIL,
    VERDICT_STATIC_FAIL,
    VERDICT_TIMEOUT,
    CandidateArtifact,
    HardwareProfile,
)
from evoinfra.verifiers import WorktreeS2Verifier, make_verifier


def _init_temp_git_repo(tmp: Path) -> Path:
    repo = tmp / "sample_repo"
    (repo / "engine" / "middleware").mkdir(parents=True)
    (repo / "engine" / "middleware" / "scheduler.py").write_text(
        "def pick_batch_limit() -> int:\n    return 8192\n",
        encoding="utf-8",
    )
    (repo / "bench").mkdir(parents=True)
    (repo / "bench" / "frozen.py").write_text("FROZEN = True\n", encoding="utf-8")

    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Tester"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)
    return repo


def _write_stage_scripts(tmp: Path) -> tuple[Path, Path]:
    scripts = tmp / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    stage1 = scripts / "stage1.py"
    stage2 = scripts / "stage2.py"

    stage1.write_text(
        """
import importlib.util, json, os, sys
from pathlib import Path

wt = Path(os.environ["EVOINFRA_WORKTREE"])
spec = importlib.util.spec_from_file_location("sched", wt / "engine/middleware/scheduler.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
val = mod.pick_batch_limit()

mode = os.environ.get("TEST_MODE", "ok")
if mode == "oom":
    sys.stderr.write("RuntimeError: CUDA out of memory while allocating KV cache\\n")
    sys.exit(1)
if mode == "timeout":
    import time
    time.sleep(5)
if mode == "smoke_fail":
    print(json.dumps({"passed": False, "error": "smoke assertion failed"}))
    sys.exit(0)
if mode == "smoke_regress":
    print(json.dumps({"passed": True, "metrics": {"e2e_p99": 5000.0}}))
    sys.exit(0)

out = {
    "passed": True,
    "metrics": {"e2e_p99": 2500.0 if val >= 10000 else 3405.0},
    "lossless": {"status": "pass", "exact_match": 16, "total": 16},
}
Path(os.environ["EVOINFRA_RESULT_JSON"]).write_text(json.dumps(out), encoding="utf-8")
""",
        encoding="utf-8",
    )

    stage2.write_text(
        """
import importlib.util, json, os, sys
from pathlib import Path

wt = Path(os.environ["EVOINFRA_WORKTREE"])
spec = importlib.util.spec_from_file_location("sched", wt / "engine/middleware/scheduler.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
val = mod.pick_batch_limit()

mode = os.environ.get("TEST_MODE", "ok")
if mode == "lossless_fail":
    out = {
        "passed": True,
        "metrics": {"e2e_p99": 2100.0, "ttft_p99": 400.0, "throughput_rps": 4.5, "vram_peak_gb": 68.1},
        "lossless": {"status": "fail", "exact_match": 58, "total": 60},
    }
elif mode == "missing_lossless":
    out = {
        "passed": True,
        "metrics": {"e2e_p99": 2100.0},
    }
else:
    out = {
        "passed": True,
        "metrics": {
            "e2e_p99": 2100.0 if val >= 10000 else 3405.0,
            "ttft_p99": 380.0,
            "throughput_rps": 4.55,
            "vram_peak_gb": 68.1,
        },
        "lossless": {"status": "pass", "exact_match": 60, "total": 60},
    }
Path(os.environ["EVOINFRA_RESULT_JSON"]).write_text(json.dumps(out), encoding="utf-8")
""",
        encoding="utf-8",
    )
    return stage1, stage2


class TestWorktreeS2Verifier(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.repo = _init_temp_git_repo(self.tmp)
        self.stage1, self.stage2 = _write_stage_scripts(self.tmp)
        self.hw = HardwareProfile(gpu_count=1)
        self.task = default_task_for_workload("agent_tool", artifact_kind=ARTIFACT_PATCH_S2)
        self.task.whitelist_paths = ["engine/middleware/*.py"]

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_verifier(self, extra_env_mode: str = "ok", **overrides) -> WorktreeS2Verifier:
        py = sys.executable
        env_prefix = f"env TEST_MODE={extra_env_mode}"
        cfg = VerifierConfig(
            backend="worktree_s2",
            repo_dir=str(self.repo),
            cuda_visible_devices="2,3",
            stage1_cmd=f"{env_prefix} {py} {self.stage1}",
            stage2_cmd=f"{env_prefix} {py} {self.stage2}",
            stage1_timeout_s=overrides.pop("stage1_timeout_s", 15.0),
            stage2_timeout_s=overrides.pop("stage2_timeout_s", 15.0),
            **overrides,
        )
        v = make_verifier(cfg)
        self.assertIsInstance(v, WorktreeS2Verifier)
        return v

    def test_full_file_patch_two_stage_pass_and_clean_rollback(self) -> None:
        v = self._make_verifier("ok")
        cand = CandidateArtifact(
            candidate_id="c_ok",
            round_id="r000",
            parent_id="baseline",
            kind=ARTIFACT_PATCH_S2,
            executor_name="fake",
            payload={
                "files": {
                    "engine/middleware/scheduler.py": "def pick_batch_limit() -> int:\n    return 12288\n"
                }
            },
        )
        res, cost = v.verify(cand, self.task, self.hw)
        self.assertEqual(res.verdict, VERDICT_OK)
        self.assertTrue(res.stage1_passed)
        self.assertTrue(res.stage2_executed)
        self.assertGreater(res.reward, 0.2)
        self.assertIn("12288", res.artifacts.get("applied_diff", ""))
        self.assertGreater(cost.gpu_seconds, 0.0)

        # Original repo must be completely untouched and have no lingering worktrees
        orig = (self.repo / "engine/middleware/scheduler.py").read_text(encoding="utf-8")
        self.assertIn("8192", orig)
        wt_list = subprocess.run(
            ["git", "-C", str(self.repo), "worktree", "list"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip().splitlines()
        self.assertEqual(len(wt_list), 1)

    def test_unified_diff_patch_apply(self) -> None:
        v = self._make_verifier("ok")
        diff_text = (
            "--- a/engine/middleware/scheduler.py\n"
            "+++ b/engine/middleware/scheduler.py\n"
            "@@ -1,2 +1,2 @@\n"
            " def pick_batch_limit() -> int:\n"
            "-    return 8192\n"
            "+    return 16384\n"
        )
        cand = CandidateArtifact(
            candidate_id="c_diff",
            round_id="r000",
            parent_id="baseline",
            kind=ARTIFACT_PATCH_S2,
            executor_name="fake",
            payload={"diff": diff_text},
        )
        res, _ = v.verify(cand, self.task, self.hw)
        self.assertEqual(res.verdict, VERDICT_OK)
        self.assertEqual(res.metrics["e2e_p99"], 2100.0)

    def test_static_whitelist_and_traversal_rejected_at_zero_gpu_cost(self) -> None:
        v = self._make_verifier("ok")
        bad = CandidateArtifact(
            candidate_id="c_bad_path",
            round_id="r000",
            parent_id="baseline",
            kind=ARTIFACT_PATCH_S2,
            executor_name="fake",
            payload={"files": {"bench/frozen.py": "FROZEN = False\n"}},
        )
        res, cost = v.verify(bad, self.task, self.hw)
        self.assertEqual(res.verdict, VERDICT_STATIC_FAIL)
        self.assertEqual(cost.gpu_seconds, 0.0)
        self.assertFalse(res.stage2_executed)

    def test_stage1_early_pruning_modes(self) -> None:
        cand = CandidateArtifact(
            candidate_id="c_probe",
            round_id="r000",
            parent_id="baseline",
            kind=ARTIFACT_PATCH_S2,
            executor_name="fake",
            payload={
                "files": {
                    "engine/middleware/scheduler.py": "def pick_batch_limit() -> int:\n    return 12288\n"
                }
            },
        )
        # OOM
        res_oom, _ = self._make_verifier("oom").verify(cand, self.task, self.hw)
        self.assertEqual(res_oom.verdict, VERDICT_OOM)
        self.assertFalse(res_oom.stage2_executed)

        # Smoke fail
        res_sf, _ = self._make_verifier("smoke_fail").verify(cand, self.task, self.hw)
        self.assertEqual(res_sf.verdict, VERDICT_SMOKE_FAIL)
        self.assertFalse(res_sf.stage2_executed)

        # Smoke severe regression pruned before Stage 2
        res_reg, _ = self._make_verifier("smoke_regress").verify(cand, self.task, self.hw)
        self.assertEqual(res_reg.verdict, VERDICT_SMOKE_FAIL)
        self.assertIn("regression", res_reg.error)
        self.assertFalse(res_reg.stage2_executed)

        # Timeout
        res_to, _ = self._make_verifier("timeout", stage1_timeout_s=0.3).verify(cand, self.task, self.hw)
        self.assertEqual(res_to.verdict, VERDICT_TIMEOUT)
        self.assertFalse(res_to.stage2_executed)

    def test_stage2_lossless_fail_and_fail_closed(self) -> None:
        cand = CandidateArtifact(
            candidate_id="c_ll",
            round_id="r000",
            parent_id="baseline",
            kind=ARTIFACT_PATCH_S2,
            executor_name="fake",
            payload={
                "files": {
                    "engine/middleware/scheduler.py": "def pick_batch_limit() -> int:\n    return 12288\n"
                }
            },
        )
        res_fail, _ = self._make_verifier("lossless_fail").verify(cand, self.task, self.hw)
        self.assertEqual(res_fail.verdict, VERDICT_LOSSLESS_FAIL)
        self.assertEqual(res_fail.reward, -1.0)
        self.assertTrue(res_fail.stage2_executed)

        # Missing lossless report must fail closed under require_strict_lossless=True
        res_miss, _ = self._make_verifier("missing_lossless").verify(cand, self.task, self.hw)
        self.assertEqual(res_miss.verdict, VERDICT_LOSSLESS_FAIL)
        self.assertEqual(res_miss.reward, -1.0)

    def test_non_s2_candidate_skipped(self) -> None:
        v = self._make_verifier("ok")
        cand = CandidateArtifact(
            candidate_id="c_s1",
            round_id="r000",
            parent_id="baseline",
            kind=ARTIFACT_PARAM_S1,
            executor_name="fake",
            payload={"block_size": 16},
        )
        res, _ = v.verify(cand, self.task, self.hw)
        self.assertEqual(res.verdict, VERDICT_SKIPPED)


if __name__ == "__main__":
    unittest.main()
