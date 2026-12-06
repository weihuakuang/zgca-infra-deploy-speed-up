"""Unit tests for evolvable S2 AgentGatewayPolicy."""
from __future__ import annotations

import unittest

from evoinfra.s2_targets.agent_gateway_policy import (
    AgentGatewayPolicy,
    PolicyConfig,
    WaitingRequest,
    run_stage1_smoke,
)


class TestAgentGatewayPolicy(unittest.TestCase):
    def test_stage1_smoke_passes_valid_modes(self) -> None:
        for mode in ("direct", "program_aware", "kv_budget_aware"):
            res = run_stage1_smoke(PolicyConfig(mode=mode, max_active_programs=8, max_inflight_requests=8))
            self.assertTrue(res["ok"], f"mode={mode} failed: {res}")

    def test_deepest_turn_first_prefers_admitted_finishing_session(self) -> None:
        pol = AgentGatewayPolicy(
            PolicyConfig(
                mode="program_aware",
                max_active_programs=2,
                max_inflight_requests=2,
                priority_rule="deepest_turn_first",
            )
        )
        # Admit r1 and r2
        w0 = [
            WaitingRequest(req_id=1, run_id="r1", arrival_ts=0.0, prompt_bytes=10_000, turn_index=0),
            WaitingRequest(req_id=2, run_id="r2", arrival_ts=0.1, prompt_bytes=10_000, turn_index=0),
        ]
        p1 = pol.select_next(w0, now=1.0)
        self.assertEqual(p1.run_id, "r1")
        w0.remove(p1)
        p2 = pol.select_next(w0, now=1.0)
        self.assertEqual(p2.run_id, "r2")
        pol.on_request_done("r1", now=2.0)
        pol.on_request_done("r2", now=2.0)

        # Now r3 (new), r1 (turn 1), r2 (turn 3) arrive: r2 must go first!
        w1 = [
            WaitingRequest(req_id=3, run_id="r3", arrival_ts=2.0, prompt_bytes=5_000, turn_index=0),
            WaitingRequest(req_id=4, run_id="r1", arrival_ts=2.1, prompt_bytes=10_000, turn_index=1),
            WaitingRequest(req_id=5, run_id="r2", arrival_ts=2.2, prompt_bytes=10_000, turn_index=3),
        ]
        pick = pol.select_next(w1, now=2.5)
        self.assertIsNotNone(pick)
        self.assertEqual(pick.run_id, "r2")

    def test_kv_budget_aware_blocks_oversize_admission(self) -> None:
        pol = AgentGatewayPolicy(
            PolicyConfig(
                mode="kv_budget_aware",
                max_active_programs=10,
                max_inflight_requests=10,
                kv_budget_bytes=25_000,
            )
        )
        w = [
            WaitingRequest(req_id=1, run_id="a", arrival_ts=0.0, prompt_bytes=20_000, turn_index=0),
            WaitingRequest(req_id=2, run_id="b", arrival_ts=0.1, prompt_bytes=15_000, turn_index=0),
        ]
        p1 = pol.select_next(w, now=1.0)
        self.assertEqual(p1.run_id, "a")
        w.remove(p1)
        # Adding b (15K) would exceed 25K budget -> must block until a releases!
        self.assertIsNone(pol.select_next(w, now=1.1))
        pol.on_request_done("a", now=2.0)
        pol.release_program("a")
        p2 = pol.select_next(w, now=2.1)
        self.assertIsNotNone(p2)
        self.assertEqual(p2.run_id, "b")


if __name__ == "__main__":
    unittest.main()
