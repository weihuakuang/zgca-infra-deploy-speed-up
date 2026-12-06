"""Unit and end-to-end tests for EvoInfra."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from evoinfra.adapters.prompts import extract_json_object
from evoinfra.artifacts import ParamS1Adapter, PatchS2Adapter
from evoinfra.cli import main as cli_main
from evoinfra.config import (
    EvoInfraConfig,
    LargeExecutorConfig,
    apply_ablation_preset,
    default_task_for_workload,
)
from evoinfra.contracts import (
    ARTIFACT_PARAM_S1,
    ARTIFACT_PATCH_S2,
    VERDICT_OK,
    CandidateArtifact,
    HardwareProfile,
    TaskSpec,
)
from evoinfra.evolution import export_dpo_jsonl, export_grpo_jsonl, export_sft_jsonl
from evoinfra.executors import AGYCLIExecutor, CodexCLIExecutor
from evoinfra.executors.codex_cli import (
    _extract_codex_error,
    _extract_codex_jsonl_message,
    _parse_codex_jsonl_usage,
)
from evoinfra.memory import ExperimentStore
from evoinfra.runner import EvoInfraRunner


class TestContractsAndPrompts(unittest.TestCase):
    def test_extract_json_strips_think_and_fences(self) -> None:
        raw = '<think>Let me analyze kv bytes per token.</think>\n```json\n{"verdict": "pass", "win_prob": 0.88}\n```'
        parsed = extract_json_object(raw)
        self.assertEqual(parsed["verdict"], "pass")
        self.assertAlmostEqual(parsed["win_prob"], 0.88)

    def test_config_roundtrip_and_ablation(self) -> None:
        cfg = EvoInfraConfig(task=default_task_for_workload("agent_tool"))
        reloaded = EvoInfraConfig.from_dict(cfg.to_dict())
        self.assertEqual(reloaded.task.workload, "agent_tool")
        large_only = apply_ablation_preset(cfg, "large_only")
        self.assertEqual(large_only.small_model.backend, "null")
        self.assertFalse(large_only.loop.include_memory_in_state)
        small_only = apply_ablation_preset(cfg, "small_only")
        self.assertEqual(small_only.large_executor.backend, "noop")


class TestArtifactsAndStaticGates(unittest.TestCase):
    def test_s1_gate_blocks_lossy_and_tiny_kv_pool(self) -> None:
        adapter = ParamS1Adapter()
        task = default_task_for_workload("short_chat")
        hw = HardwareProfile()

        good = CandidateArtifact(
            candidate_id="c0",
            round_id="r000",
            parent_id="baseline",
            kind=ARTIFACT_PARAM_S1,
            executor_name="fake",
            payload=adapter.baseline_payload(task),
        )
        res_good = adapter.static_gate(good, task, hw)
        self.assertTrue(res_good.passed)
        self.assertGreater(res_good.estimated_budget["kv_pool_gib"], 40.0)

        bad_payload = adapter.baseline_payload(task)
        bad_payload["kv_cache_dtype"] = "fp8"
        bad_payload["block_size"] = 24
        bad = CandidateArtifact(
            candidate_id="c1",
            round_id="r000",
            parent_id="baseline",
            kind=ARTIFACT_PARAM_S1,
            executor_name="fake",
            payload=bad_payload,
        )
        res_bad = adapter.static_gate(bad, task, hw)
        self.assertFalse(res_bad.passed)
        self.assertTrue(any("block_size" in e for e in res_bad.errors))

    def test_s2_gate_enforces_whitelist_and_ast(self) -> None:
        adapter = PatchS2Adapter()
        hw = HardwareProfile()
        task = TaskSpec(
            task_id="t2_s2",
            workload="agent_tool",
            artifact_kind=ARTIFACT_PATCH_S2,
            whitelist_paths=["engine/middleware/*.py"],
        )

        # Valid whitelisted Python patch
        good = CandidateArtifact(
            candidate_id="p0",
            round_id="r000",
            parent_id="baseline",
            kind=ARTIFACT_PATCH_S2,
            executor_name="codex",
            payload={"files": {"engine/middleware/scheduler_hook.py": "def f(x):\n    return x + 1\n"}},
        )
        self.assertTrue(adapter.static_gate(good, task, hw).passed)

        # Forbidden frozen bench/ path
        bad_path = CandidateArtifact(
            candidate_id="p1",
            round_id="r000",
            parent_id="baseline",
            kind=ARTIFACT_PATCH_S2,
            executor_name="codex",
            payload={"files": {"bench/entry/replay.py": "x = 1\n"}},
        )
        self.assertFalse(adapter.static_gate(bad_path, task, hw).passed)

        # Unsafe subprocess call caught by AST gate
        bad_ast = CandidateArtifact(
            candidate_id="p2",
            round_id="r000",
            parent_id="baseline",
            kind=ARTIFACT_PATCH_S2,
            executor_name="codex",
            payload={"files": {"engine/middleware/scheduler_hook.py": "import os\nos.system('rm -rf /')\n"}},
        )
        res_ast = adapter.static_gate(bad_ast, task, hw)
        self.assertFalse(res_ast.passed)
        self.assertTrue(any("Forbidden call" in e for e in res_ast.errors))


class TestCLIExecutorBuilders(unittest.TestCase):
    def test_codex_and_agy_command_shapes(self) -> None:
        codex = CodexCLIExecutor(LargeExecutorConfig(backend="codex", model="o3", use_worktree=True))
        cmd = codex.build_command(Path("/tmp/s.json"), Path("/tmp/o.json"))
        self.assertIn("exec", cmd)
        self.assertIn("--output-schema", cmd)
        self.assertIn("--worktree", cmd)
        self.assertIn("--json", cmd)

        jsonl = '{"type":"turn.completed","usage":{"input_tokens":1200,"output_tokens":300}}\n'
        self.assertEqual(_parse_codex_jsonl_usage(jsonl), (1200, 300))

        noisy_stderr = (
            "2026-12-05T13:02:55Z  WARN codex_skills::interface: icon noise\n" * 10
            + "ERROR: upstream 503 service unavailable\n"
        )
        err = _extract_codex_error("", noisy_stderr, 1)
        self.assertIn("503 service unavailable", err)
        self.assertNotIn("WARN codex_skills", err)

        err_jsonl = '{"type":"turn.failed","error":"rate limit exceeded"}\n'
        self.assertIn("rate limit exceeded", _extract_codex_error(err_jsonl, noisy_stderr, 1))

        msg_jsonl = '{"type":"item.completed","item":{"type":"agent_message","text":"{\\"rationale\\":\\"ok\\",\\"payload\\":{}}"}}\n'
        self.assertIn('"rationale":"ok"', _extract_codex_jsonl_message(msg_jsonl))

        agy = AGYCLIExecutor(LargeExecutorConfig(backend="agy", model="gemini", effort="high", sandbox="plan"))
        acmd = agy.build_command("hello", Path("/tmp/s.json"))
        self.assertIn("-p", acmd)
        self.assertIn("--json-schema", acmd)
        self.assertIn("--output-format", acmd)
        self.assertIn("--effort", acmd)


class TestSLMHttpAdapter(unittest.TestCase):
    def test_slm_http_steer_critique_distill_with_mocked_urlopen(self) -> None:
        from unittest.mock import patch

        from evoinfra.adapters.slm_http import SLMHttpAdapter
        from evoinfra.config import SmallModelConfig
        from evoinfra.contracts import GateResult, StatePacket, VerifyResult

        class _FakeResp:
            def __init__(self, body: dict) -> None:
                self._raw = json.dumps(body).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        responses = [
            {
                "choices": [{"message": {"content": '<think>check roofline</think>{"bottleneck_diagnosis":"seqs cap","residual_hypothesis":"raise seqs to 24","proposed_delta":{"max_num_seqs":24},"hard_guardrails":["batch<=8192"],"edit_scope":["max_num_seqs"],"expected_delta":{"e2e_p99_pct":-35.0},"confidence":0.9}'}}],
                "usage": {"prompt_tokens": 300, "completion_tokens": 80},
            },
            {
                "choices": [{"message": {"content": '{"verdict":"pass","win_prob":0.85,"predicted_delta":{"e2e_p99_pct":-35.0},"risk_flags":[],"feedback":"looks solid"}'}}],
                "usage": {"prompt_tokens": 250, "completion_tokens": 40},
            },
            {
                "choices": [{"message": {"content": '{"kind":"confirmed_gain","condition":"agent_tool","rule":"seqs=24 cuts E2E by 38%","confidence":0.95}'}}],
                "usage": {"prompt_tokens": 260, "completion_tokens": 45},
            },
        ]
        adapter = SLMHttpAdapter(SmallModelConfig(backend="slm_http", model="qwen3.5-4b", base_url="http://127.0.0.1:8000/v1"))
        state = StatePacket(
            round_idx=0,
            generation=1,
            task=default_task_for_workload("agent_tool").to_dict(),
            hardware=HardwareProfile().to_dict(),
            anchor_id="baseline",
            anchor_payload=default_task_for_workload("agent_tool").baseline_payload,
        )
        with patch("urllib.request.urlopen", side_effect=[_FakeResp(r) for r in responses]):
            pkt, c1 = adapter.steer(state)
            self.assertEqual(pkt.proposed_delta, {"max_num_seqs": 24})
            self.assertEqual(c1.prompt_tokens, 300)

            cand = CandidateArtifact(
                candidate_id="r000_c00",
                round_id="r000",
                parent_id="baseline",
                kind=ARTIFACT_PARAM_S1,
                executor_name="codex",
                payload={"max_num_seqs": 24},
            )
            dec, c2 = adapter.critique(state, pkt, cand, GateResult(passed=True))
            self.assertEqual(dec.verdict, "pass")
            self.assertAlmostEqual(dec.win_prob, 0.85)
            self.assertEqual(c2.completion_tokens, 40)

            les, c3 = adapter.distill(state, pkt, cand, dec, VerifyResult(run_id="run_1", candidate_id="r000_c00", verdict=VERDICT_OK, reward=0.36))
            self.assertIsNotNone(les)
            assert les is not None
            self.assertEqual(les.kind, "confirmed_gain")
            self.assertEqual(c3.prompt_tokens, 260)


class TestEndToEndCoEvolutionLoop(unittest.TestCase):
    def test_s1_full_loop_critique_retry_and_exports(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = EvoInfraConfig(
                run_name="test_s1_agent",
                output_dir=str(Path(td) / "run_s1"),
                task=default_task_for_workload("agent_tool", ARTIFACT_PARAM_S1),
            )
            cfg.loop.rounds = 3
            cfg.loop.candidates_per_round = 2
            cfg.loop.archive_strategy = "hero"

            summary = EvoInfraRunner(cfg).run()
            self.assertGreater(summary["best_reward"], 0.20)
            self.assertGreaterEqual(summary["stats"]["strict_ok"], 1)
            # Round 1 c01 intentionally probes batch=16384 -> Hook 2 Critique catches and revises at 0 GPU cost!
            self.assertGreaterEqual(summary["stats"]["critique_revisions"], 1)
            self.assertTrue((Path(cfg.output_dir) / "report.md").exists())
            self.assertTrue((Path(cfg.output_dir) / "summary.json").exists())

            # Export outer-loop SFT / DPO / GRPO datasets
            store = ExperimentStore(summary["db_path"])
            exp_dir = Path(td) / "exports"
            n_sft = export_sft_jsonl(store, exp_dir / "sft.jsonl", min_reward=0.05)
            n_grpo = export_grpo_jsonl(store, exp_dir / "grpo.jsonl")
            n_dpo = export_dpo_jsonl(store, exp_dir / "dpo.jsonl", min_margin=0.01)
            self.assertGreaterEqual(n_sft, 1)
            self.assertGreaterEqual(n_grpo, 2)
            self.assertGreaterEqual(n_dpo, 0)

    def test_s2_patch_loop_with_island_archive(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            task = default_task_for_workload("agent_tool", ARTIFACT_PATCH_S2)
            task.whitelist_paths = ["engine/middleware/*.py"]
            cfg = EvoInfraConfig(
                run_name="test_s2_patch",
                output_dir=str(Path(td) / "run_s2"),
                task=task,
            )
            cfg.loop.rounds = 2
            cfg.loop.candidates_per_round = 2
            cfg.loop.archive_strategy = "island"

            summary = EvoInfraRunner(cfg).run()
            self.assertGreater(summary["best_reward"], 0.10)
            self.assertGreaterEqual(summary["stats"]["strict_ok"], 1)
            self.assertEqual(summary["artifact_kind"], ARTIFACT_PATCH_S2)

    def test_cli_ablate_and_inspect(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "ablation"
            rc = cli_main([
                "ablate",
                "--workload", "agent_tool",
                "--out", str(out_dir),
                "--rounds", "2",
                "--candidates", "2",
                "--arms", "full,large_only,small_only",
            ])
            self.assertEqual(rc, 0)
            ab_json = json.loads((out_dir / "ablation_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(ab_json), 3)
            # Full dual-model loop should beat unsteered or achieve valid strict_ok runs
            by_arm = {x["arm"]: x for x in ab_json}
            self.assertGreater(by_arm["full"]["best_reward"], 0.20)
            self.assertGreater(by_arm["small_only"]["best_reward"], 0.20)

            rc_ins = cli_main(["inspect", "--db", str(out_dir / "full" / "memory.db")])
            self.assertEqual(rc_ins, 0)


if __name__ == "__main__":
    unittest.main()
