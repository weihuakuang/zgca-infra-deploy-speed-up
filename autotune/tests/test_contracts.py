"""contracts.py 的往返/校验测试（不依赖 A/B/C 模块）。"""
from __future__ import annotations

import json
import unittest

from autotune.contracts import (
    Candidate,
    EvalResult,
    Policy,
    RunRecord,
    VERDICT_OK,
)


class TestPolicy(unittest.TestCase):
    def test_roundtrip(self) -> None:
        p = Policy(block_size=32, max_num_seqs=96, max_num_batched_tokens=16384,
                   gpu_memory_utilization=0.88, enable_prefix_caching=False,
                   kv_offloading_size_gib=8.0)
        q = Policy.from_dict(p.to_dict())
        self.assertEqual(p, q)
        self.assertEqual(p.canonical(), q.canonical())

    def test_canonical_stable(self) -> None:
        p = Policy()
        self.assertEqual(p.canonical(), Policy().canonical())
        self.assertEqual(json.loads(p.canonical())["block_size"], 16)

    def test_to_cli_args_contains_fields(self) -> None:
        args = Policy(block_size=64, max_num_seqs=48).to_cli_args()
        self.assertIn("--block-size", args)
        self.assertIn("64", args)
        self.assertIn("--max-num-seqs", args)
        self.assertIn("48", args)
        self.assertIn("--enable-prefix-caching", args)

    def test_validate_rejects_bad_block(self) -> None:
        with self.assertRaises(ValueError):
            Policy(block_size=7).validate()

    def test_validate_rejects_small_batch(self) -> None:
        with self.assertRaises(ValueError):
            Policy(max_num_seqs=128, max_num_batched_tokens=64).validate()

    def test_validate_rejects_negative_offload(self) -> None:
        with self.assertRaises(ValueError):
            Policy(kv_offloading_size_gib=-1.0).validate()


class TestRoundtrips(unittest.TestCase):
    def test_candidate(self) -> None:
        c = Candidate(id="c001", policy=Policy(block_size=32),
                      source="mutation", predicted={"e2e_p99": 5.1}, reason="test")
        d = c.to_dict()
        self.assertEqual(d["policy"]["block_size"], 32)
        self.assertEqual(Candidate.from_dict(d).to_dict(), d)

    def test_eval_result(self) -> None:
        r = EvalResult(run_id="r1", candidate_id="c1", verdict=VERDICT_OK,
                       metrics={"e2e_p99": 5.0}, artifacts={"log": "x"},
                       budget={"wall_s": 1.0}, argv=["vllm", "serve"])
        d = r.to_dict()
        self.assertEqual(EvalResult.from_dict(d).to_dict(), d)

    def test_run_record(self) -> None:
        rec = RunRecord(
            run_id="r1", ts="2026-11-14T00:00:00Z",
            machine={"id": "54153"}, workload={"name": "short_chat"},
            policy=Policy().to_dict(), argv=["vllm"], metrics={"e2e_p99": 5.0},
            verdict=VERDICT_OK, artifacts={}, budget={},
        )
        d = rec.to_dict()
        self.assertEqual(RunRecord.from_dict(d).to_dict(), d)


if __name__ == "__main__":
    unittest.main()
