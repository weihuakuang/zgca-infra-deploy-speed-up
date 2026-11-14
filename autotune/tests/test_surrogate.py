"""surrogate.py 单测：fit/predict、kNN 行为、持久化、退化路径。

不依赖 GPU / 网络；临时文件只用 ``tempfile.TemporaryDirectory``。
"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from autotune.contracts import VERDICT_OOM, Candidate, Policy
from autotune.surrogate import (
    METRIC_KEYS,
    Surrogate,
    heuristic_predict,
    policy_features,
)
from autotune.tests.fakes import make_candidate, synthetic_record, synthetic_records

REQUIRED_KEYS = (
    "e2e_p99",
    "ttft_p99",
    "vram_peak_gb",
    "throughput_rps",
    "uncertainty",
    "score",
)


def _finite(value: float) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


class TestFeatureAndHeuristic(unittest.TestCase):
    def test_features_bounded(self) -> None:
        feats = policy_features(Policy(block_size=128, max_num_seqs=128,
                                       max_num_batched_tokens=16384))
        self.assertEqual(len(feats), 6)
        for key, value in feats.items():
            self.assertGreaterEqual(value, 0.0, key)
            self.assertLessEqual(value, 1.0, key)

    def test_heuristic_finite_positive(self) -> None:
        for policy in (
            Policy(),
            Policy(block_size=128, max_num_seqs=128, max_num_batched_tokens=16384,
                   gpu_memory_utilization=0.9, kv_offloading_size_gib=16.0),
            Policy(enable_prefix_caching=False, max_num_seqs=32),
        ):
            pred = heuristic_predict(policy)
            for key in METRIC_KEYS:
                self.assertTrue(_finite(pred[key]), (key, pred))
                self.assertGreater(pred[key], 0.0, key)


class TestSurrogate(unittest.TestCase):
    def setUp(self) -> None:
        self.records = synthetic_records(6)
        self.candidates = [
            make_candidate("c000", Policy()),
            make_candidate("c001", Policy(max_num_seqs=128,
                                          max_num_batched_tokens=16384)),
            make_candidate("c002", Policy(block_size=64, max_num_seqs=48,
                                          gpu_memory_utilization=0.80)),
            make_candidate("c003", Policy(kv_offloading_size_gib=8.0)),
        ]

    # -- fit / predict ------------------------------------------------------
    def test_predict_contract_keys(self) -> None:
        model = Surrogate()
        model.fit(self.records)
        self.assertTrue(model.fitted)
        self.assertEqual(model.n_rows, len(self.records))

        predictions = model.predict(self.candidates)
        self.assertEqual(len(predictions), len(self.candidates))
        for predicted in predictions:
            for key in REQUIRED_KEYS:
                self.assertIn(key, predicted)
                self.assertTrue(_finite(predicted[key]), (key, predicted))
            for key in METRIC_KEYS:
                self.assertGreater(predicted[key], 0.0, key)
            self.assertGreaterEqual(predicted["uncertainty"], 0.0)
            self.assertLessEqual(predicted["uncertainty"], 1.0)
            self.assertIn("method", predicted)

    def test_knn_recovers_known_point(self) -> None:
        records = [
            synthetic_record(
                f"r{index}",
                Policy(max_num_seqs=seqs, max_num_batched_tokens=batch),
                e2e_p99=e2e,
                throughput_rps=throughput,
            )
            for index, (seqs, batch, e2e, throughput) in enumerate(
                [(32, 4096, 9000.0, 8.0), (64, 8192, 7000.0, 11.0), (128, 16384, 5000.0, 14.0)]
            )
        ]
        model = Surrogate(k=1)
        model.fit(records)

        low = make_candidate("low", Policy(max_num_seqs=32, max_num_batched_tokens=4096))
        high = make_candidate("high", Policy(max_num_seqs=128, max_num_batched_tokens=16384))
        pred_low, pred_high = model.predict([low, high])

        # k=1 且候选与历史点重合 → 直接命中该点
        self.assertAlmostEqual(pred_low["e2e_p99"], 9000.0, places=3)
        self.assertAlmostEqual(pred_high["e2e_p99"], 5000.0, places=3)
        self.assertAlmostEqual(pred_high["throughput_rps"], 14.0, places=3)
        self.assertLess(pred_high["e2e_p99"], pred_low["e2e_p99"])
        self.assertGreater(pred_high["throughput_rps"], pred_low["throughput_rps"])
        self.assertGreater(pred_high["score"], pred_low["score"])

    def test_default_k_keeps_ordering(self) -> None:
        records = [
            synthetic_record(f"r{i}", Policy(max_num_seqs=seqs, max_num_batched_tokens=batch),
                             e2e_p99=e2e, throughput_rps=tp)
            for i, (seqs, batch, e2e, tp) in enumerate(
                [(32, 4096, 9000.0, 8.0), (64, 8192, 7000.0, 11.0), (128, 16384, 5000.0, 14.0)]
            )
        ]
        model = Surrogate()
        model.fit(records)
        low, high = model.predict(
            [
                make_candidate("low", Policy(max_num_seqs=32, max_num_batched_tokens=4096)),
                make_candidate("high", Policy(max_num_seqs=128, max_num_batched_tokens=16384)),
            ]
        )
        self.assertLess(high["e2e_p99"], low["e2e_p99"])
        self.assertGreater(high["throughput_rps"], low["throughput_rps"])

    def test_empty_fit_falls_back_to_heuristic(self) -> None:
        model = Surrogate()
        model.fit([])
        self.assertEqual(model.n_rows, 0)
        predicted = model.predict([make_candidate("c000", Policy())])[0]
        self.assertEqual(predicted["method"], "heuristic")
        self.assertEqual(predicted["n_neighbors"], 0)
        self.assertGreaterEqual(predicted["uncertainty"], 0.6)
        for key in METRIC_KEYS:
            self.assertTrue(_finite(predicted[key]))

    def test_predict_empty_list(self) -> None:
        model = Surrogate()
        self.assertEqual(model.predict([]), [])
        model.fit(self.records)
        self.assertEqual(model.predict([]), [])

    def test_predict_is_deterministic(self) -> None:
        model = Surrogate()
        model.fit(self.records)
        first = model.predict(self.candidates)
        second = model.predict(self.candidates)
        self.assertEqual(first, second)

    def test_missing_metric_uses_heuristic_fill(self) -> None:
        records = [synthetic_record("r0", Policy(), e2e_p99=6000.0)]
        model = Surrogate()
        model.fit(records)
        predicted = model.predict([make_candidate("c000", Policy())])[0]
        for key in METRIC_KEYS:
            self.assertTrue(_finite(predicted[key]), key)
        # 只有 1 条历史且缺 ttft/throughput/vram 时不确定性必须明显抬高
        self.assertGreater(predicted["uncertainty"], 0.3)

    def test_non_finite_metrics_are_ignored(self) -> None:
        bad = synthetic_record("r0", Policy(), e2e_p99=float("nan"))
        bad.metrics = {"e2e_p99": float("nan")}
        records = [
            bad,
            synthetic_record("r1", Policy(max_num_seqs=64), e2e_p99=7000.0),
        ]
        model = Surrogate()
        model.fit(records)
        predicted = model.predict([make_candidate("c000", Policy())])[0]
        self.assertTrue(_finite(predicted["e2e_p99"]))
        self.assertEqual(model.summary()["n_metric_rows"], 1)

    def test_string_metrics_are_parsed(self) -> None:
        record = synthetic_record("r0", Policy(), e2e_p99=6000.0)
        record.metrics = {"e2e_p99": "6,100.5", "throughput_rps": "13.2 rps"}
        model = Surrogate(k=1)
        model.fit([record])
        predicted = model.predict([make_candidate("c000", Policy())])[0]
        self.assertAlmostEqual(predicted["e2e_p99"], 6100.5, places=3)
        self.assertAlmostEqual(predicted["throughput_rps"], 13.2, places=3)

    def test_fit_replaces_previous_state(self) -> None:
        model = Surrogate()
        model.fit(synthetic_records(6))
        self.assertEqual(model.n_rows, 6)
        model.fit(synthetic_records(3))
        self.assertEqual(model.n_rows, 3)

    def test_accepts_dict_records(self) -> None:
        model = Surrogate()
        model.fit([record.to_dict() for record in self.records])
        self.assertEqual(model.n_rows, len(self.records))
        self.assertTrue(_finite(model.predict([self.candidates[0]])[0]["score"]))

    # -- 失败风险 / 非法候选 -------------------------------------------------
    def test_oom_neighbor_raises_fail_risk(self) -> None:
        oom_policy = Policy(block_size=128, max_num_seqs=128, max_num_batched_tokens=16384,
                            gpu_memory_utilization=0.92)
        records = [
            synthetic_record("ok", Policy(), e2e_p99=6000.0),
            synthetic_record("oom", oom_policy, verdict=VERDICT_OOM),
        ]
        model = Surrogate()
        model.fit(records)
        oom_pred, ok_pred = model.predict(
            [make_candidate("oom", oom_policy), make_candidate("ok", Policy())]
        )
        self.assertGreater(oom_pred["fail_risk"], 0.5)
        self.assertLess(ok_pred["fail_risk"], 0.5)
        self.assertGreater(oom_pred["fail_risk"], ok_pred["fail_risk"])

    def test_invalid_candidate_is_penalised(self) -> None:
        model = Surrogate()
        model.fit(self.records)
        good = make_candidate("good", Policy())
        bad = Candidate(id="bad", policy=Policy(), source="mutation", valid=False)
        good_pred, bad_pred = model.predict([good, bad])
        self.assertLess(bad_pred["score"], good_pred["score"])

    # -- 持久化 -------------------------------------------------------------
    def test_save_load_roundtrip(self) -> None:
        model = Surrogate()
        model.fit(self.records)
        expected = model.predict(self.candidates)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "surrogate.json"
            model.save(path)
            self.assertTrue(path.exists())
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(raw["schema"], "autotune.surrogate/1")
            self.assertEqual(raw["workload"], model.workload)

            restored = Surrogate.load(path)
            self.assertEqual(restored.n_rows, model.n_rows)
            self.assertEqual(restored.workload, model.workload)
            self.assertEqual(restored.predict(self.candidates), expected)

    def test_load_rejects_bad_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                Surrogate.load(path)
            path.write_text('{"schema": "other", "rows": []}', encoding="utf-8")
            with self.assertRaises(ValueError):
                Surrogate.load(path)

    def test_summary_counts(self) -> None:
        model = Surrogate()
        model.fit(self.records)
        summary = model.summary()
        self.assertEqual(summary["n_rows"], len(self.records))
        self.assertEqual(summary["n_metric_rows"], len(self.records))
        self.assertEqual(summary["n_fail_rows"], 0)
        self.assertEqual(summary["method"], "knn")


if __name__ == "__main__":
    unittest.main()
