"""agent_tool workload-specific space tests (no GPU)."""
from __future__ import annotations

import random
import unittest

from autotune.contracts import Lesson
from autotune.propose import Proposer
from autotune.space import Space


class TestAgentToolSpace(unittest.TestCase):
    def test_anchors_use_32k_and_low_concurrency(self) -> None:
        space = Space("agent_tool")
        anchors = space.anchors()
        self.assertEqual(len(anchors), 3)
        for p in anchors:
            self.assertEqual(p.max_model_len, 32768)
            self.assertIn(p.max_num_seqs, (8, 16, 24, 32, 48, 64, 96, 128))
        self.assertEqual([p.max_num_seqs for p in anchors], [16, 24, 8])

    def test_validate_accepts_16_seqs_and_32k(self) -> None:
        space = Space("agent_tool")
        ok, why = space.validate(space.anchors()[0])
        self.assertTrue(ok, why)

    def test_mutate_preserves_32k(self) -> None:
        space = Space("agent_tool")
        p = space.anchors()[0]
        rng = random.Random(42)
        for _ in range(20):
            q = space.mutate(p, rng)
            self.assertEqual(q.max_model_len, 32768)
            ok, why = space.validate(q)
            self.assertTrue(ok, why)

    def test_proposer_candidates_all_32k(self) -> None:
        space = Space("agent_tool")
        proposer = Proposer(space, None, "agent_tool")
        cands = proposer.build(space, None, [], n=24, seed=42)
        self.assertEqual(len(cands), 24)
        for c in cands:
            self.assertEqual(c.policy.max_model_len, 32768, c.id)
            self.assertTrue(space.validate(c.policy)[0], c.id)

    def test_update_preserves_32k(self) -> None:
        space = Space("agent_tool")
        lesson = Lesson(
            lesson_id="L1", round_id="r1", kind="low_throughput_family",
            condition="max_num_seqs<=8", action="force high concurrency",
            expected_effect="+10%", confidence=0.8, evidence=["x"],
        )
        snap = space.update([lesson])
        self.assertIsNotNone(snap.version)
        for p in space.anchors():
            self.assertEqual(p.max_model_len, 32768)


if __name__ == "__main__":
    unittest.main()
