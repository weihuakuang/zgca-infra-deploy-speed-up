"""Tests for Paper 1 parity controls: EVOLVE-BLOCK gate, Roofline+UCB1, UniformSubEdit, 3D Pareto HV."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from evoinfra.adapters import RooflineUCB1Adapter, make_infra_adapter
from evoinfra.artifacts.patch_s2 import PatchS2Adapter, check_evolve_block_integrity
from evoinfra.config import (
    EvoInfraConfig,
    SmallModelConfig,
    apply_ablation_preset,
    default_task_for_workload,
)
from evoinfra.contracts import (
    ARTIFACT_PARAM_S1,
    ARTIFACT_PATCH_S2,
    CandidateArtifact,
    HardwareProfile,
    StatePacket,
    TaskSpec,
)
from evoinfra.metrics_pareto import (
    ParetoScalingSpec,
    compute_c_metric,
    compute_full_stack_usd,
    compute_pareto_hv,
    hypervolume_3d,
)
from evoinfra.runner import EvoInfraRunner


class TestEvolveBlockStaticGate(unittest.TestCase):
    def test_blocks_outside_edit_and_allows_inside_edit(self) -> None:
        base = (
            "HEADER = 1\n"
            "# EVOLVE-BLOCK-START\n"
            "def policy(x):\n"
            "    return x + 1\n"
            "# EVOLVE-BLOCK-END\n"
            "FOOTER = 2\n"
        )
        good_cand = base.replace("return x + 1", "return x * 2")
        self.assertEqual(check_evolve_block_integrity(base, good_cand, "p.py"), [])

        bad_outside = good_cand.replace("HEADER = 1", "HEADER = 999")
        errs = check_evolve_block_integrity(base, bad_outside, "p.py")
        self.assertTrue(any("outside EVOLVE-BLOCK" in e for e in errs))

        bad_removed = "HEADER = 1\ndef policy(x): return x\nFOOTER = 2\n"
        errs2 = check_evolve_block_integrity(base, bad_removed, "p.py")
        self.assertTrue(any("removed required EVOLVE-BLOCK" in e for e in errs2))

    def test_patch_s2_adapter_enforces_evolve_block_on_real_target(self) -> None:
        target = Path("evoinfra/s2_targets/agent_gateway_policy.py")
        base_src = target.read_text(encoding="utf-8")
        adapter = PatchS2Adapter()
        task = TaskSpec(
            task_id="t_gw",
            workload="agent_tool",
            artifact_kind=ARTIFACT_PATCH_S2,
            whitelist_paths=["evoinfra/s2_targets/agent_gateway_policy.py"],
            baseline_payload={"files": {str(target): base_src}},
        )
        hw = HardwareProfile()

        # Inside block edit -> PASS
        inside_src = base_src.replace(
            "if len(self.admitted_last_ts) >= self.cfg.max_active_programs + 4:",
            "if len(self.admitted_last_ts) >= self.cfg.max_active_programs + 6:",
        )
        cand_ok = CandidateArtifact(
            candidate_id="c_ok",
            round_id="r000",
            parent_id="baseline",
            kind=ARTIFACT_PATCH_S2,
            executor_name="codex",
            payload={"files": {str(target): inside_src}},
        )
        self.assertTrue(adapter.static_gate(cand_ok, task, hw).passed)

        # Outside block edit (tampering run_stage1_smoke) -> FAIL at 0-GPU Stage 0
        outside_src = base_src.replace(
            "if cfg.max_active_programs < 1",
            "if cfg.max_active_programs < 0",
        )
        cand_bad = CandidateArtifact(
            candidate_id="c_bad",
            round_id="r000",
            parent_id="baseline",
            kind=ARTIFACT_PATCH_S2,
            executor_name="codex",
            payload={"files": {str(target): outside_src}},
        )
        gate = adapter.static_gate(cand_bad, task, hw)
        self.assertFalse(gate.passed)
        self.assertTrue(any("outside EVOLVE-BLOCK" in e for e in gate.errors))


class TestRooflineUCB1AndParityPresets(unittest.TestCase):
    def test_roofline_ucb1_bandit_exploits_high_reward_arm(self) -> None:
        adapter = make_infra_adapter(SmallModelConfig(backend="roofline_ucb1"))
        self.assertIsInstance(adapter, RooflineUCB1Adapter)
        task = default_task_for_workload("agent_tool", ARTIFACT_PARAM_S1)
        state = StatePacket(
            round_idx=0,
            generation=0,
            task=task.to_dict(),
            hardware=HardwareProfile().to_dict(),
            anchor_id="baseline",
            anchor_payload=task.baseline_payload,
            anchor_metrics=task.baseline_metrics,
            recent_runs=[],
        )
        pkt, cost = adapter.steer(state)
        self.assertEqual(cost.gpu_seconds, 0.0)
        self.assertEqual(cost.usd_estimate, 0.0)
        self.assertTrue(pkt.proposed_delta)
        self.assertTrue(set(pkt.proposed_delta.keys()).issubset(set(task.allowed_knobs)))

    def test_parity_presets_run_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for preset in ("heuristic_ucb1", "openevolve_matched", "uniform_subedit"):
                base_cfg = EvoInfraConfig(
                    run_name=f"test_{preset}",
                    output_dir=str(Path(td) / preset),
                    task=default_task_for_workload("agent_tool", ARTIFACT_PARAM_S1),
                )
                base_cfg.loop.rounds = 2
                base_cfg.loop.candidates_per_round = 2
                cfg = apply_ablation_preset(base_cfg, preset)
                summary = EvoInfraRunner(cfg).run()
                self.assertGreaterEqual(summary["stats"]["verified_candidates"], 1)


class TestParetoHVAndCostLedger(unittest.TestCase):
    def test_3d_hypervolume_and_strict_gating(self) -> None:
        self.assertAlmostEqual(hypervolume_3d([(0.5, 0.5, 0.5)]), 0.125, places=6)
        # Union of (1, 0.5, 1) and (0.5, 1, 1) = 0.75
        self.assertAlmostEqual(hypervolume_3d([(1.0, 0.5, 1.0), (0.5, 1.0, 1.0)]), 0.75, places=6)

        scaling = ParetoScalingSpec.from_baseline(
            {"throughput_rps": 4.16, "e2e_p99": 3405.0, "vram_peak_gb": 68.1}
        )
        # Infeasible strict_ok=False yields 0 HV
        hv_bad = compute_pareto_hv(
            [{"throughput_rps": 8.0, "e2e_p99": 1200.0, "vram_peak_gb": 40.0, "strict_ok": False}],
            scaling,
        )
        self.assertEqual(hv_bad, 0.0)

        hv_base = compute_pareto_hv(
            [{"throughput_rps": 4.16, "e2e_p99": 3405.0, "vram_peak_gb": 68.1, "strict_ok": True}],
            scaling,
        )
        hv_better = compute_pareto_hv(
            [
                {"throughput_rps": 4.16, "e2e_p99": 3405.0, "vram_peak_gb": 68.1, "strict_ok": True},
                {"throughput_rps": 4.55, "e2e_p99": 2103.0, "vram_peak_gb": 59.3, "strict_ok": True},
            ],
            scaling,
        )
        self.assertGreater(hv_better, hv_base)
        self.assertEqual(compute_c_metric([(0.8, 0.8, 0.8)], [(0.4, 0.4, 0.4)]), 1.0)

    def test_full_stack_cost_bills_gpu0_for_slm_only(self) -> None:
        slm_ledger = compute_full_stack_usd(
            api_usd=0.05,
            gpu1_verify_seconds=90.0,
            run_wall_seconds=180.0,
            uses_gpu0_slm=True,
        )
        no_slm_ledger = compute_full_stack_usd(
            api_usd=0.05,
            gpu1_verify_seconds=90.0,
            run_wall_seconds=180.0,
            uses_gpu0_slm=False,
        )
        self.assertGreater(slm_ledger["total_usd"], no_slm_ledger["total_usd"])
        self.assertEqual(no_slm_ledger["gpu0_slm_seconds"], 0.0)
        self.assertEqual(slm_ledger["gpu0_slm_seconds"], 180.0)


class TestExperienceParetoGapsAndGatewaySmoke(unittest.TestCase):
    def test_experience_surfaces_pareto_gaps_and_already_tried_deltas(self) -> None:
        from evoinfra.contracts import TrajectoryRecord, VERDICT_OK
        from evoinfra.memory.experience import build_contrastive_experience

        task = default_task_for_workload("agent_tool", ARTIFACT_PARAM_S1)
        cand_payload = dict(task.baseline_payload)
        cand_payload["max_num_seqs"] = 32
        traj = TrajectoryRecord(
            trajectory_id="t1",
            round_id="r000",
            generation=0,
            workload="agent_tool",
            artifact_kind=ARTIFACT_PARAM_S1,
            state_packet={},
            adapter_packet={},
            candidate={"candidate_id": "r000_c00", "payload": cand_payload},
            gate_result={"passed": True},
            critique={"verdict": "pass"},
            verify_result={
                "metrics": {
                    "e2e_p99": 2100.0,
                    "ttft_p99": 380.0,
                    "throughput_rps": 4.55,
                    "vram_peak_gb": 67.8,
                }
            },
            reward=0.35,
            verdict=VERDICT_OK,
        )
        exp = build_contrastive_experience([traj], task)
        self.assertEqual(len(exp["already_tried_deltas"]), 1)
        self.assertEqual(exp["already_tried_deltas"][0]["delta"], {"max_num_seqs": 32})
        gap_metrics = [g["metric"] for g in exp["pareto_axis_gaps"]]
        self.assertIn("vram_peak_gb", gap_metrics)

    def test_gateway_stage1_smoke_and_transparency_ast_guard(self) -> None:
        from evoinfra.s2_targets.eval_agent_gateway_s2 import run_stage1_smoke

        res_ok = run_stage1_smoke(Path("."))
        self.assertNotIn("error", res_ok)
        self.assertEqual(res_ok["metrics"]["smoke_served"], 36)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "evoinfra" / "s2_targets" / "agent_gateway_policy.py"
            p.parent.mkdir(parents=True)
            src = Path("evoinfra/s2_targets/agent_gateway_policy.py").read_text(encoding="utf-8")
            p.write_text("import urllib.request\n" + src, encoding="utf-8")
            res_bad = run_stage1_smoke(Path(td))
            self.assertIn("Transparency violation", res_bad.get("error", ""))

    def test_hybrid_steering_transitions_from_warm_start_to_open_algorithmic(self) -> None:
        from evoinfra.adapters import HybridRooflineOpenAdapter

        adapter = make_infra_adapter(SmallModelConfig(backend="hybrid_roofline_open"))
        self.assertIsInstance(adapter, HybridRooflineOpenAdapter)
        task = TaskSpec(
            task_id="gw_test",
            workload="agent_gateway",
            artifact_kind=ARTIFACT_PATCH_S2,
            whitelist_paths=["evoinfra/s2_targets/agent_gateway_policy.py"],
        )
        s0 = StatePacket(round_idx=0, generation=0, task=task.to_dict(), hardware=HardwareProfile().to_dict(), anchor_id="baseline", anchor_payload={})
        p0, c0 = adapter.steer(s0)
        self.assertTrue(p0.proposed_delta)  # Round 0: Roofline+UCB1 warm-start
        self.assertEqual(c0.gpu_seconds, 0.0)

        s1 = StatePacket(round_idx=1, generation=0, task=task.to_dict(), hardware=HardwareProfile().to_dict(), anchor_id="r000_c00", anchor_payload={})
        p1, c1 = adapter.steer(s1)
        self.assertEqual(p1.proposed_delta, {})  # Round 1+: Open #EVOLVE-BLOCK algorithmic freedom!
        self.assertIn("FULL algorithmic freedom", p1.roofline_note)
        self.assertEqual(c1.gpu_seconds, 0.0)

    def test_sglang_prometheus_parser_and_block_bootstrap_ci(self) -> None:
        from evoinfra.metrics_pareto import block_bootstrap_ci, parse_prometheus_metrics_text

        sglang_txt = (
            "# HELP sglang:cache_hit_rate Cache hit rate\n"
            "sglang:cache_hit_rate{model=\"qwen3\"} 0.742\n"
            "sglang:cached_tokens_total{model=\"qwen3\"} 150000\n"
            "sglang:prompt_tokens_total{model=\"qwen3\"} 200000\n"
            "sglang:num_retracted_reqs{model=\"qwen3\"} 0\n"
        )
        parsed = parse_prometheus_metrics_text(sglang_txt)
        self.assertAlmostEqual(parsed["prefix_hits"], 150000.0)
        self.assertAlmostEqual(parsed["prefix_queries"], 200000.0)
        self.assertAlmostEqual(parsed["sglang_cache_hit_rate"], 0.742)
        self.assertEqual(parsed["preemptions"], 0.0)

        ci = block_bootstrap_ci([100.0, 102.0, 98.0, 105.0, 99.0, 101.0, 103.0, 97.0] * 4, block_size=4, n_resamples=500)
        self.assertLessEqual(ci["ci_low"], ci["mean"])
        self.assertLessEqual(ci["mean"], ci["ci_high"])
        self.assertEqual(ci["n"], 32)


if __name__ == "__main__":
    unittest.main()
