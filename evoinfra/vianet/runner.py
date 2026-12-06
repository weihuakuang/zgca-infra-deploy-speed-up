"""Executable CLI runner for Vianet 8-GPU 1M-context ladder & dual-scenario acceptance.

Usage:
  # Dry-run offline validation + Roofline report (no live server required)
  python3 -m evoinfra.vianet.runner --mode ladder --dry-run --out /tmp/vianet_dry

  # Week 1 live 32K/128K/512K/1M ladder baseline (C=1, 3 docs/rung)
  python3 -m evoinfra.vianet.runner --mode ladder --base-url http://127.0.0.1:8000/v1 \
    --model GLM-5.3-Flash --out results/vianet_w1

  # Dual-scenario acceptance (first_read + follow_up, 3 independent rounds)
  python3 -m evoinfra.vianet.runner --mode dual --base-url http://127.0.0.1:8000/v1 \
    --model GLM-5.3-Flash --rungs 1000000 --rounds 3 --out results/vianet_accept
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from evoinfra.artifacts.param_s1 import estimate_kv_budget
from evoinfra.config import default_hardware_for_profile, default_task_for_workload
from evoinfra.vianet.acceptance import (
    DEFAULT_LADDER_RUNGS,
    VianetAcceptanceSpec,
    VianetRequestResult,
    aggregate_vianet_results,
    build_ladder_samples,
    make_remote_token_counter,
    render_acceptance_markdown,
    stream_chat_request,
)


def _try_reset_prefix_cache(reset_url: str, timeout_s: float = 10.0) -> bool:
    if not reset_url:
        return False
    try:
        req = urllib.request.Request(reset_url, data=b"", method="POST")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def run_vianet_benchmark(
    mode: str,
    spec: VianetAcceptanceSpec,
    rungs: Sequence[int],
    docs_per_rung: int,
    out_dir: Path,
    base_url: str = "",
    reset_cache_url: str = "",
    api_key: str = "",
    hardware_profile: str = "vianet_8xh20",
    dry_run: bool = False,
    stop_on_rung_oom: bool = True,
) -> Dict[str, Any]:
    """Run ladder or dual-scenario Vianet acceptance suite and write JSONL + JSON + Markdown."""
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = default_hardware_for_profile(hardware_profile)
    task = default_task_for_workload("vianet_1m")
    budget = estimate_kv_budget(task.baseline_payload, hw)

    scenarios = [spec.scenario] if mode == "ladder" else ["first_read", "follow_up"]
    all_summaries: Dict[str, Any] = {"mode": mode, "hardware_profile": hardware_profile, "roofline_budget": budget, "scenarios": {}}

    token_counter = (
        make_remote_token_counter(base_url, spec.model_name, api_key=api_key)
        if (not dry_run and base_url)
        else None
    )

    for sc in scenarios:
        sc_spec = VianetAcceptanceSpec(**{**spec.to_dict(), "scenario": sc})
        samples = build_ladder_samples(
            rungs=rungs,
            docs_per_rung=docs_per_rung,
            scenario=sc,
            split="accept" if mode == "dual" else "tune",
            token_counter=token_counter,
        )
        records: List[VianetRequestResult] = []
        t_start = time.monotonic()

        if dry_run:
            for r_idx in range(sc_spec.rounds):
                for smp in samples:
                    sim_ttft = 1800.0 if sc == "follow_up" else round(smp.rung_tokens / 250.0, 2)
                    sim_ok = sim_ttft <= sc_spec.ttft_sla_ms
                    records.append(
                        VianetRequestResult(
                            sample_id=smp.sample_id,
                            doc_family_id=smp.doc_family_id,
                            round_idx=r_idx,
                            scenario=sc,
                            source_type=smp.source_type,
                            rung_tokens=smp.rung_tokens,
                            evidence_position=smp.evidence_position,
                            status="ok",
                            expected_input_tokens=smp.estimated_input_tokens,
                            actual_input_tokens=smp.estimated_input_tokens,
                            output_tokens=32,
                            prefix_hit_tokens=0 if sc == "first_read" else int(smp.estimated_input_tokens * 0.98),
                            ttft_first_token_ms=sim_ttft,
                            ttft_first_answer_ms=sim_ttft,
                            effective_ttft_ms=sim_ttft,
                            e2e_ms=round(sim_ttft + 400.0, 2),
                            effective_prefill_tok_per_s=round(smp.estimated_input_tokens / (sim_ttft / 1000.0), 1),
                            qa_passed=True,
                            matched_answers=list(smp.expected_answers),
                            missing_answers=[],
                            within_sla=sim_ok,
                            answer_preview=" ".join(smp.expected_answers),
                        )
                    )
        else:
            if not base_url:
                raise ValueError("--base-url is required unless --dry-run is set")
            for r_idx in range(sc_spec.rounds):
                oom_stopped = False
                for smp in samples:
                    if oom_stopped:
                        break
                    if sc == "first_read" and reset_cache_url:
                        _try_reset_prefix_cache(reset_cache_url)
                    res = stream_chat_request(base_url, smp, sc_spec, round_idx=r_idx, api_key=api_key)
                    records.append(res)
                    if stop_on_rung_oom and res.status == "oom":
                        oom_stopped = True

        elapsed_s = time.monotonic() - t_start
        gpu_hours = (elapsed_s / 3600.0) * sc_spec.gpu_count
        summary = aggregate_vianet_results(records, sc_spec, total_gpu_hours=gpu_hours)

        # Write per-request JSONL, summary JSON, and Section-6 Markdown report
        jsonl_path = out_dir / f"vianet_{sc}_requests.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")

        summary_path = out_dir / f"vianet_{sc}_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

        md_path = out_dir / f"vianet_{sc}_report.md"
        md_path.write_text(render_acceptance_markdown(summary, engine_config=task.baseline_payload), encoding="utf-8")

        all_summaries["scenarios"][sc] = {
            "verdict": summary["verdict"],
            "ttft_p50_ms": summary["ttft_p50_ms"],
            "ttft_p95_ms": summary["ttft_p95_ms"],
            "within_5s_valid_rate": summary["within_5s_valid_rate"],
            "qa_accuracy": summary["qa_accuracy"],
            "longest_stable_rung_tokens": summary["longest_stable_rung_tokens"],
            "requests_jsonl": str(jsonl_path),
            "summary_json": str(summary_path),
            "report_md": str(md_path),
        }

    index_path = out_dir / "vianet_index.json"
    index_path.write_text(json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    return all_summaries


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="evoinfra.vianet.runner", description="Vianet 8-GPU 1M-context ladder & acceptance runner")
    p.add_argument("--mode", choices=["ladder", "dual"], default="ladder")
    p.add_argument("--scenario", choices=["first_read", "follow_up"], default="first_read")
    p.add_argument("--base-url", default="", help="OpenAI-compatible vLLM/SGLang base URL, e.g. http://127.0.0.1:8000/v1")
    p.add_argument("--reset-cache-url", default="", help="Optional POST endpoint to reset prefix cache before each first_read")
    p.add_argument("--api-key", default="")
    p.add_argument("--model", default="GLM-5.3-Flash")
    p.add_argument("--hardware-profile", choices=["vianet_8xh20", "vianet_8xh100"], default="vianet_8xh20")
    p.add_argument("--rungs", default="32768,131072,524288,1000000", help="Comma-separated input token rungs")
    p.add_argument("--docs-per-rung", type=int, default=3)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--sla-ms", type=float, default=5000.0)
    p.add_argument("--sla-mode", choices=["p95", "per_request"], default="p95")
    p.add_argument("--out", default="evoinfra/runs/vianet_1m")
    p.add_argument("--dry-run", action="store_true", help="Run offline simulation + Roofline budget report")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    rungs = [int(x.strip()) for x in args.rungs.split(",") if x.strip()] or list(DEFAULT_LADDER_RUNGS)
    hw = default_hardware_for_profile(args.hardware_profile)
    spec = VianetAcceptanceSpec(
        model_name=args.model,
        gpu_model=hw.gpu_model,
        gpu_count=hw.gpu_count,
        target_input_tokens=max(rungs),
        scenario=args.scenario,
        rounds=args.rounds,
        ttft_sla_ms=args.sla_ms,
        sla_mode=args.sla_mode,
    )
    res = run_vianet_benchmark(
        mode=args.mode,
        spec=spec,
        rungs=rungs,
        docs_per_rung=args.docs_per_rung,
        out_dir=Path(args.out),
        base_url=args.base_url,
        reset_cache_url=args.reset_cache_url,
        api_key=args.api_key,
        hardware_profile=args.hardware_profile,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
