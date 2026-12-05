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
        self.assertIn("CUDA_VISIBLE_DEVICES=1", cmd[-1])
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


if __name__ == "__main__":
    unittest.main()
