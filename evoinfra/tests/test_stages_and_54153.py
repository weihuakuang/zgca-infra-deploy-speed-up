"""Tests for 3-stage lifecycle (training_free / sft / rl), 54153 configs, and RemoteSSHVerifier."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evoinfra.cli import main as cli_main
from evoinfra.config import EvoInfraConfig, VerifierConfig, default_server_54153, default_task_for_workload
from evoinfra.contracts import ARTIFACT_PARAM_S1, VERDICT_OK, CandidateArtifact, HardwareProfile
from evoinfra.memory import ExperimentStore
from evoinfra.runner import EvoInfraRunner
from evoinfra.stages import STAGE_RL, STAGE_SFT, STAGE_TRAINING_FREE, evaluate_stage_readiness
from evoinfra.verifiers.remote_ssh import RemoteSSHVerifier, parse_framed_result
from evoinfra.verifiers.remote_worker import RESULT_BEGIN, RESULT_END


class TestStagesAnd54153Config(unittest.TestCase):
    def test_stage_configs_load_cleanly(self) -> None:
        cfg_dir = Path("evoinfra/configs")
        for fname, expected_stage in [
            ("stage0_training_free_54153.json", STAGE_TRAINING_FREE),
            ("stage1_sft_54153.json", STAGE_SFT),
            ("stage2_rl_54153.json", STAGE_RL),
        ]:
            cfg = EvoInfraConfig.from_json_file(cfg_dir / fname)
            self.assertEqual(cfg.stage, expected_stage)
            self.assertEqual(cfg.server.ssh_host, "115.190.90.101")
            self.assertEqual(cfg.server.ssh_port, 54153)
            self.assertEqual(cfg.server.slm_gpu, 0)
            self.assertEqual(cfg.server.verifier_gpu, 1)
            self.assertEqual(cfg.verifier.backend, "remote_ssh")

    def test_remote_ssh_verifier_command_and_framed_parse(self) -> None:
        srv = default_server_54153()
        ver = RemoteSSHVerifier(VerifierConfig(backend="remote_ssh", gpu=1, port=8011), server=srv)
        cmd = ver.build_ssh_command()
        self.assertEqual(cmd[:3], ["ssh", "-p", "54153"])
        self.assertIn("root@115.190.90.101", cmd)
        self.assertIn("PYTHONDONTWRITEBYTECODE=1", cmd[-1])
        self.assertIn("evoinfra.verifiers.remote_worker", cmd[-1])

        framed = (
            "INFO vllm starting...\n"
            f"{RESULT_BEGIN}\n"
            + json.dumps(
                {
                    "verify_result": {
                        "run_id": "r_remote_1",
                        "candidate_id": "r000_c00",
                        "verdict": VERDICT_OK,
                        "stage1_passed": True,
                        "stage2_executed": True,
                        "metrics": {"e2e_p99": 2100.0, "vram_peak_gb": 68.1},
                        "delta_vs_baseline": {"e2e_p99_pct": -38.3},
                        "reward": 0.36,
                    },
                    "cost": {
                        "round_id": "r000",
                        "candidate_id": "r000_c00",
                        "role": "verifier",
                        "backend": "remote_ssh",
                        "model": "54153:gpu1",
                        "gpu_seconds": 95.0,
                    },
                }
            )
            + f"\n{RESULT_END}\n"
        )
        parsed = parse_framed_result(framed)
        self.assertIsNotNone(parsed)

        class _FakeProc:
            returncode = 0
            stdout = framed
            stderr = ""

        cand = CandidateArtifact(
            candidate_id="r000_c00",
            round_id="r000",
            parent_id="baseline",
            kind=ARTIFACT_PARAM_S1,
            executor_name="codex",
            payload={"max_num_seqs": 24},
        )
        with patch("subprocess.run", return_value=_FakeProc()):
            res, cost = ver.verify(cand, default_task_for_workload("agent_tool"), HardwareProfile())
        self.assertEqual(res.verdict, VERDICT_OK)
        self.assertAlmostEqual(res.reward, 0.36)
        self.assertEqual(cost.gpu_seconds, 95.0)

    def test_stage_readiness_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = EvoInfraConfig(
                run_name="stage0_test",
                stage=STAGE_TRAINING_FREE,
                output_dir=str(Path(td) / "s0"),
                task=default_task_for_workload("agent_tool"),
            )
            cfg.loop.rounds = 2
            cfg.loop.candidates_per_round = 2
            summary = EvoInfraRunner(cfg).run()
            self.assertEqual(summary["stage"], STAGE_TRAINING_FREE)

            store = ExperimentStore(summary["db_path"])
            status = evaluate_stage_readiness(store, STAGE_TRAINING_FREE, workload="agent_tool")
            self.assertEqual(status["next_stage"], STAGE_SFT)
            self.assertGreaterEqual(status["counts"]["strict_ok"], 1)

            self.assertEqual(cli_main(["stage-status", "--stage", "training_free", "--db", summary["db_path"]]), 0)
            self.assertEqual(cli_main(["stage-status"]), 0)

    def test_case2_s2_worktree_evaluator_dry_run(self) -> None:
        import sys
        from evoinfra.contracts import ARTIFACT_PATCH_S2
        from evoinfra.verifiers.worktree_s2 import WorktreeS2Verifier

        cfg = EvoInfraConfig.from_json_file("evoinfra/configs/case2_s2_patch_54153.json")
        self.assertEqual(cfg.task.artifact_kind, ARTIFACT_PATCH_S2)
        self.assertEqual(cfg.verifier.backend, "remote_ssh")

        # Run WorktreeS2Verifier locally in dry-run mode against our real S2 target evaluator
        with tempfile.TemporaryDirectory() as td:
            mock_repo = Path(td) / "repo"
            (mock_repo / "evoinfra" / "s2_targets").mkdir(parents=True)
            (mock_repo / "evoinfra" / "__init__.py").write_text("", encoding="utf-8")
            (mock_repo / "evoinfra" / "s2_targets" / "__init__.py").write_text("", encoding="utf-8")
            for fname in ("vllm_agent_scheduler_policy.py", "eval_vllm_s2.py"):
                src = Path("evoinfra/s2_targets") / fname
                (mock_repo / "evoinfra" / "s2_targets" / fname).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

            vcfg = VerifierConfig(
                backend="worktree_s2",
                gpu=1,
                port=8011,
                repo_dir=str(mock_repo),
                worktree_root=str(Path(td) / "wt"),
                stage1_cmd=f"{sys.executable} -m evoinfra.s2_targets.eval_vllm_s2 --stage smoke --worktree {{worktree}} --result-json {{result_json}} --workload {{workload}}",
                stage2_cmd=f"{sys.executable} -m evoinfra.s2_targets.eval_vllm_s2 --stage full --dry-run --worktree {{worktree}} --result-json {{result_json}} --workload {{workload}}",
            )
            evolved_code = (
                "TARGET_SESSION_SLOTS = 24\n"
                "BLOCK_SIZE = 16\n"
                "BATCHED_TOKEN_CAP = 8192\n"
                "VRAM_UTIL = 0.85\n"
                "def build_runtime_policy(workload_stats, hw_profile):\n"
                "    return {\n"
                "        'block_size': BLOCK_SIZE,\n"
                "        'max_num_seqs': max(TARGET_SESSION_SLOTS, int(workload_stats.get('concurrency', 20)) + 4),\n"
                "        'max_num_batched_tokens': BATCHED_TOKEN_CAP,\n"
                "        'gpu_memory_utilization': VRAM_UTIL,\n"
                "        'enable_prefix_caching': True,\n"
                "        'kv_offloading_size_gib': 0.0,\n"
                "        'max_model_len': 32768,\n"
                "        'scheduling_policy': 'fcfs',\n"
                "        'kv_cache_dtype': 'auto',\n"
                "    }\n"
            )
            cand = CandidateArtifact(
                candidate_id="s2_test_c0",
                round_id="r000",
                parent_id="baseline",
                kind=ARTIFACT_PATCH_S2,
                executor_name="codex",
                payload={"files": {"evoinfra/s2_targets/vllm_agent_scheduler_policy.py": evolved_code}},
            )
            res, _ = WorktreeS2Verifier(vcfg).verify(cand, cfg.task, cfg.hardware)
            self.assertEqual(res.verdict, VERDICT_OK)
            self.assertLess(res.metrics["e2e_p99"], 2200.0)
            self.assertGreater(res.reward, 0.30)


if __name__ == "__main__":
    unittest.main()
