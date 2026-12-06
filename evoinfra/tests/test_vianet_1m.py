"""Tests for 8-GPU 1M-context param_s1 gates and Vianet dual-scenario acceptance runner."""
from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

from evoinfra.artifacts.param_s1 import ParamS1Adapter, estimate_kv_budget
from evoinfra.cli import main as cli_main
from evoinfra.config import default_hardware_for_profile, default_task_for_workload
from evoinfra.contracts import ARTIFACT_PARAM_S1, CandidateArtifact
from evoinfra.vianet.acceptance import (
    VianetAcceptanceSpec,
    VianetRequestResult,
    aggregate_vianet_results,
    build_ladder_samples,
    make_remote_token_counter,
    render_acceptance_markdown,
    scrape_prefix_cache_hits,
    stream_chat_request,
    verify_evidence_answer,
)


class TestVianetParamS1MultiGPU(unittest.TestCase):
    def test_vianet_8xh20_1m_baseline_passes_gate(self) -> None:
        hw = default_hardware_for_profile("vianet_8xh20")
        task = default_task_for_workload("vianet_1m")
        adapter = ParamS1Adapter()
        cand = CandidateArtifact(
            candidate_id="vn_base",
            round_id="r000",
            parent_id="baseline",
            kind=ARTIFACT_PARAM_S1,
            executor_name="fake",
            payload=adapter.baseline_payload(task),
        )
        gate = adapter.static_gate(cand, task, hw)
        self.assertTrue(gate.passed, gate.errors)
        self.assertGreaterEqual(gate.estimated_budget["max_full_len_concurrent_seqs"], 1.0)
        self.assertEqual(gate.estimated_budget["min_prefill_tok_per_s_for_5s"], 200000.0)

    def test_vianet_rejects_bad_parallelism_and_undersized_1m_kv(self) -> None:
        hw = default_hardware_for_profile("vianet_8xh100")
        task = default_task_for_workload("vianet_1m")
        adapter = ParamS1Adapter()

        # Non-power-of-two TP / under-allocated GPUs
        bad_tp = dict(task.baseline_payload)
        bad_tp["tensor_parallel_size"] = 3
        g1 = adapter.static_gate(
            CandidateArtifact("c1", "r0", "b", ARTIFACT_PARAM_S1, "fake", payload=bad_tp),
            task,
            hw,
        )
        self.assertFalse(g1.passed)

        # Low memory util on 8xH100 cannot fit even 1 full 1M sequence with 306 GiB weights
        tiny_mem = dict(task.baseline_payload)
        tiny_mem["gpu_memory_utilization"] = 0.65
        g2 = adapter.static_gate(
            CandidateArtifact("c2", "r0", "b", ARTIFACT_PARAM_S1, "fake", payload=tiny_mem),
            task,
            hw,
        )
        self.assertFalse(g2.passed)
        self.assertTrue(any("1M context cannot fit" in e or "KV pool too small" in e for e in g2.errors))

    def test_vianet_followup_requires_prefix_caching(self) -> None:
        hw = default_hardware_for_profile("vianet_8xh20")
        task = default_task_for_workload("vianet_1m_followup")
        adapter = ParamS1Adapter()
        bad = dict(task.baseline_payload)
        bad["enable_prefix_caching"] = False
        g = adapter.static_gate(
            CandidateArtifact("c3", "r0", "b", ARTIFACT_PARAM_S1, "fake", payload=bad),
            task,
            hw,
        )
        self.assertFalse(g.passed)
        self.assertTrue(any("enable_prefix_caching" in e for e in g.errors))

    def test_dp_replicas_accounted_in_budget(self) -> None:
        hw = default_hardware_for_profile("vianet_8xh20")
        budget = estimate_kv_budget(
            {
                "tensor_parallel_size": 4,
                "pipeline_parallel_size": 1,
                "data_parallel_size": 2,
                "gpu_memory_utilization": 0.90,
                "max_model_len": 131072,
            },
            hw,
        )
        self.assertEqual(budget["gpus_per_replica"], 4)
        self.assertEqual(budget["replicas"], 2)
        self.assertGreater(budget["kv_pool_per_replica_gib"], 0)


class TestVianetStreamingAndAcceptance(unittest.TestCase):
    def test_ladder_samples_have_unique_first_read_and_all_positions(self) -> None:
        samples = build_ladder_samples(rungs=(256, 512), docs_per_rung=4, scenario="first_read")
        self.assertEqual(len(samples), 8)
        positions = {s.evidence_position for s in samples}
        self.assertEqual(positions, {"front", "middle", "back", "cross_segment"})
        # Each first_read doc has unique sha256
        self.assertEqual(len({s.doc_sha256 for s in samples}), 8)

        fu = build_ladder_samples(rungs=(256,), docs_per_rung=1, scenario="follow_up")
        self.assertEqual(len(fu), 4)
        # All 4 follow-up questions share the exact same document hash
        self.assertEqual(len({s.doc_sha256 for s in fu}), 1)

    def test_streaming_sse_ignores_heartbeat_and_reasoning_and_detects_truncation(self) -> None:
        server_behavior: Dict[str, Any] = {"mode": "normal"}

        class FakeSSEHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                req_data = json.loads(self.rfile.read(length).decode("utf-8"))
                user_msg = req_data["messages"][-1]["content"]
                # Extract expected code(s) directly from document for realistic answer
                import re
                codes = re.findall(r"EV-(?:FRONT|MID|BACK)-\d+-\d+-[A-Z0-9]+", user_msg)
                answer_text = "Verified codes: " + ", ".join(codes)

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()

                def send_raw(s: str) -> None:
                    self.wfile.write(s.encode("utf-8"))
                    self.wfile.flush()

                # 1. Heartbeat comment + role-only delta (must be ignored by TTFT timer)
                send_raw(": keep-alive\n\n")
                send_raw('data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n')
                time.sleep(0.03)

                # 2. Reasoning token arrives before visible answer token
                send_raw('data: {"choices":[{"delta":{"reasoning_content":"checking document..."}}]}\n\n')
                time.sleep(0.04)

                # 3. Visible answer content arrives
                send_raw(f'data: {json.dumps({"choices": [{"delta": {"content": answer_text}}]})}\n\n')

                mode = server_behavior["mode"]
                prompt_toks = 120 if mode == "truncate" else 300
                cached_toks = 250 if mode == "contaminated" else 0
                usage_evt = {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": 12,
                        "prompt_tokens_details": {"cached_tokens": cached_toks},
                    },
                }
                send_raw(f"data: {json.dumps(usage_evt)}\n\n")
                send_raw("data: [DONE]\n\n")

        srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeSSEHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            base_url = f"http://127.0.0.1:{port}/v1"
            smp = build_ladder_samples(rungs=(256,), docs_per_rung=1, scenario="first_read")[0]
            spec = VianetAcceptanceSpec(
                model_name="GLM-5.3-Flash",
                target_input_tokens=256,
                scenario="first_read",
                ttft_sla_ms=5000.0,
                count_reasoning_as_first_token=False,
            )

            # Normal pass: visible answer TTFT must be strictly greater than first reasoning TTFT
            r_ok = stream_chat_request(base_url, smp, spec)
            self.assertEqual(r_ok.status, "ok")
            self.assertTrue(r_ok.qa_passed)
            self.assertTrue(r_ok.within_sla)
            self.assertIsNotNone(r_ok.ttft_first_token_ms)
            self.assertIsNotNone(r_ok.ttft_first_answer_ms)
            self.assertGreater(r_ok.ttft_first_answer_ms, r_ok.ttft_first_token_ms)
            self.assertEqual(r_ok.effective_ttft_ms, r_ok.ttft_first_answer_ms)

            # Silent truncation must be caught
            server_behavior["mode"] = "truncate"
            r_trunc = stream_chat_request(base_url, smp, spec)
            self.assertEqual(r_trunc.status, "silent_truncation")
            self.assertFalse(r_trunc.within_sla)

            # First-read cache contamination must be caught
            server_behavior["mode"] = "contaminated"
            r_cont = stream_chat_request(base_url, smp, spec)
            self.assertEqual(r_cont.status, "cache_contamination")
            self.assertFalse(r_cont.within_sla)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_section6_full_denominator_and_markdown_report(self) -> None:
        spec = VianetAcceptanceSpec(ttft_sla_ms=5000.0, sla_mode="p95", min_success_rate=0.95)
        rows = [
            VianetRequestResult("s1", "f1", 0, "first_read", "authorized_customer", 1_000_000, "front", "ok", 1_000_000, 1_000_000, 32, 0, 3200.0, 3200.0, 3200.0, 3600.0, 312500.0, True, ["A"], [], True),
            VianetRequestResult("s2", "f2", 0, "first_read", "authorized_customer", 1_000_000, "middle", "ok", 1_000_000, 1_000_000, 32, 0, 4100.0, 4100.0, 4100.0, 4500.0, 243902.4, True, ["B"], [], True),
            VianetRequestResult("s3", "f3", 0, "first_read", "authorized_customer", 1_000_000, "back", "timeout", 1_000_000, 0, 0, 0, None, None, None, 180000.0, None, False, [], ["C"], False, error="timed out"),
        ]
        summary = aggregate_vianet_results(rows, spec, total_gpu_hours=0.4)
        # Quantiles over successful (2 rows): p95 <= 4100ms
        self.assertLessEqual(summary["ttft_p95_ms"], 4100.0)
        # Full denominator (2 / 3 = 0.6667), MUST reject!
        self.assertAlmostEqual(summary["within_5s_valid_rate"], 2 / 3, places=3)
        self.assertFalse(summary["accepted"])
        self.assertEqual(summary["verdict"], "FAIL")

        md = render_acceptance_markdown(summary)
        self.assertIn("## 1. 硬件与模型", md)
        self.assertIn("## 4. 首词元结果", md)
        self.assertIn("200,000", md)

    def test_cli_vianet_bench_dual_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "vianet_out"
            rc = cli_main([
                "vianet-bench",
                "--mode", "dual",
                "--rungs", "32768,131072",
                "--docs-per-rung", "2",
                "--rounds", "2",
                "--dry-run",
                "--out", str(out_dir),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "vianet_index.json").exists())
            self.assertTrue((out_dir / "vianet_first_read_report.md").exists())
            self.assertTrue((out_dir / "vianet_follow_up_report.md").exists())

    def test_verify_evidence_answer(self) -> None:
        ok, matched, missing = verify_evidence_answer("The code is ev-front-1-a7 and EV-BACK-1-C9.", ["EV-FRONT-1-A7", "EV-BACK-1-C9"])
        self.assertTrue(ok)
        self.assertEqual(len(matched), 2)
        self.assertEqual(missing, [])

    def test_remote_tokenize_and_prometheus_prefix_hits_fallback(self) -> None:
        state = {"hits": 1000.0}

        class MockVLLMHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/metrics":
                    body = (
                        '# TYPE vllm:prefix_cache_hits_total counter\n'
                        f'vllm:prefix_cache_hits_total{{engine="0",model_name="qwen3-8b"}} {state["hits"]}\n'
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                req_data = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path == "/tokenize":
                    # Simulate BPE expansion (~2x whitespace words)
                    cnt = max(1, len(req_data.get("prompt", "").split()) * 2)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"count": cnt}).encode("utf-8"))
                    return

                import re
                user_msg = req_data["messages"][-1]["content"]
                codes = re.findall(r"EV-(?:FRONT|MID|BACK)-\d+-\d+-[A-Z0-9]+", user_msg)
                # Increment Prometheus prefix cache hits without returning cached_tokens in SSE usage
                state["hits"] += 480.0
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(
                    f'data: {json.dumps({"choices": [{"delta": {"content": ", ".join(codes)}}]})}\n\n'.encode("utf-8")
                )
                self.wfile.write(
                    f'data: {json.dumps({"choices": [], "usage": {"prompt_tokens": 512, "completion_tokens": 8}})}\n\n'.encode("utf-8")
                )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), MockVLLMHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base_url = f"http://127.0.0.1:{port}/v1"
            counter = make_remote_token_counter(base_url, "qwen3-8b")
            samples = build_ladder_samples(rungs=(512,), docs_per_rung=1, scenario="follow_up", token_counter=counter)
            # With remote 2x BPE counter, estimated_input_tokens stays closely calibrated around 512 (not 2x overshoot!)
            self.assertLessEqual(samples[0].estimated_input_tokens, 620)
            self.assertGreaterEqual(samples[0].estimated_input_tokens, 420)
            self.assertEqual(scrape_prefix_cache_hits(base_url), 1000.0)

            spec = VianetAcceptanceSpec(model_name="qwen3-8b", scenario="follow_up", ttft_sla_ms=5000.0)
            res = stream_chat_request(base_url, samples[0], spec)
            self.assertEqual(res.status, "ok")
            self.assertEqual(res.prefix_hit_tokens, 480)
            self.assertTrue(res.qa_passed)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
