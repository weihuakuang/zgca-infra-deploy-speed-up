"""Unit tests for Training-Free EvoInfra (AST profiler, contrastive memory, HERO pair, archive fix)."""
from __future__ import annotations

import unittest

from evoinfra.contracts import ARTIFACT_PATCH_S2, VERDICT_OK, TaskSpec, TrajectoryRecord
from evoinfra.memory import (
    ParetoArchive,
    build_contrastive_experience,
    diff_tunables,
    extract_python_tunables,
)


class TestTrainingFreeExperience(unittest.TestCase):
    def test_extract_and_diff_python_tunables(self) -> None:
        base_code = "MAX_CONCURRENT_SESSIONS = 16\nPREFETCH_OVERLAP_RATIO = 0.0\nALLOW_LOSSY_APPROX = False\ndef decide(x):\n    return x\n"
        cand_code = "MAX_CONCURRENT_SESSIONS = 16\nPREFETCH_OVERLAP_RATIO = 0.85\nALLOW_LOSSY_APPROX = False\ndef decide(x):\n    return x\n"

        prof = extract_python_tunables(base_code)
        self.assertEqual(prof["constants"]["MAX_CONCURRENT_SESSIONS"], 16)
        self.assertEqual(prof["functions"], ["decide(x)"])

        diff = diff_tunables(
            {"files": {"kv_wait_policy.py": cand_code}},
            {"files": {"kv_wait_policy.py": base_code}},
            ARTIFACT_PATCH_S2,
        )
        self.assertIn("kv_wait_policy.py:PREFETCH_OVERLAP_RATIO", diff["changed_tunables"])
        self.assertIn("kv_wait_policy.py:MAX_CONCURRENT_SESSIONS", diff["unchanged_baseline_tunables"])

    def test_pareto_archive_never_regresses_anchor_to_baseline_when_elites_exist(self) -> None:
        task = TaskSpec(
            task_id="t",
            workload="w",
            artifact_kind=ARTIFACT_PATCH_S2,
            primary_metric="e2e_p99",
            primary_direction="min",
            secondary_metrics={"vram_peak_gb": "min"},
            baseline_metrics={"e2e_p99": 3000.0, "vram_peak_gb": 22.8},
            baseline_payload={"files": {"a.py": "X = 1\n"}},
        )
        arch = ParetoArchive(task, task.baseline_payload)
        traj = TrajectoryRecord(
            trajectory_id="tr1",
            round_id="r000",
            generation=0,
            workload="w",
            artifact_kind=ARTIFACT_PATCH_S2,
            state_packet={},
            adapter_packet={},
            candidate={"candidate_id": "r000_c00", "payload": {"files": {"a.py": "X = 2\n"}}},
            gate_result={},
            critique={},
            verify_result={"metrics": {"e2e_p99": 2000.0, "vram_peak_gb": 29.0}},
            reward=0.25,
            verdict=VERDICT_OK,
        )
        arch.add(traj)
        # Even though baseline has lower VRAM (22.8 < 29.0) and stays on frontier,
        # select_anchor(1) must pick evolved elite r000_c00 instead of regressing to baseline!
        aid, _, _ = arch.select_anchor(1)
        self.assertEqual(aid, "r000_c00")

    def test_contrastive_experience_builds_hero_recombination_pair(self) -> None:
        task = TaskSpec(
            task_id="t",
            workload="w",
            artifact_kind=ARTIFACT_PATCH_S2,
            primary_metric="e2e_p99",
            primary_direction="min",
            secondary_metrics={"vram_peak_gb": "min"},
            baseline_metrics={"e2e_p99": 3000.0, "vram_peak_gb": 23.0},
            baseline_payload={"files": {"p.py": "MAX_CONCURRENT_SESSIONS = 16\nPREFETCH_OVERLAP_RATIO = 0.0\n"}},
        )
        t_fast_heavy = TrajectoryRecord(
            trajectory_id="t_fast",
            round_id="r000",
            generation=0,
            workload="w",
            artifact_kind=ARTIFACT_PATCH_S2,
            state_packet={},
            adapter_packet={},
            candidate={"candidate_id": "c_fast", "payload": {"files": {"p.py": "MAX_CONCURRENT_SESSIONS = 24\nPREFETCH_OVERLAP_RATIO = 0.0\n"}}},
            gate_result={},
            critique={},
            verify_result={"metrics": {"e2e_p99": 1995.0, "vram_peak_gb": 53.5}},
            reward=0.22,
            verdict=VERDICT_OK,
        )
        t_slow_light = TrajectoryRecord(
            trajectory_id="t_light",
            round_id="r000",
            generation=0,
            workload="w",
            artifact_kind=ARTIFACT_PATCH_S2,
            state_packet={},
            adapter_packet={},
            candidate={"candidate_id": "c_light", "payload": {"files": {"p.py": "MAX_CONCURRENT_SESSIONS = 16\nPREFETCH_OVERLAP_RATIO = 0.85\n"}}},
            gate_result={},
            critique={},
            verify_result={"metrics": {"e2e_p99": 2316.0, "vram_peak_gb": 25.8}},
            reward=0.19,
            verdict=VERDICT_OK,
        )
        exp = build_contrastive_experience([t_fast_heavy, t_slow_light], task)
        self.assertIsNotNone(exp["hero_recombination_pair"])
        pair = exp["hero_recombination_pair"]
        self.assertEqual(pair["parent_A"]["candidate_id"], "c_fast")
        self.assertEqual(pair["parent_B"]["candidate_id"], "c_light")


if __name__ == "__main__":
    unittest.main()
