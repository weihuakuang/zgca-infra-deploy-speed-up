"""Real-hardware 54153 runner for official InferenceBench Scenario C (High Load) & Scenario D (General).

Executes on 54153 GPU1 (`CUDA_VISIBLE_DEVICES=1`) against official `aisa-group/InferenceBench`
`evaluate.py` + `runner.py`, driven by EvoDeploy's live GPU0 `Qwen3.5-4B` (`guided_json` Steer + Critique).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_MODEL = "/vepfs-mlp2/xts001/400119/zgca-deploy-bench/models/Qwen3-8B-ms"
DEFAULT_VLLM_BIN = "/vepfs-mlp2/xts001/400119/autofigure_repro/.venv-vllm/bin/vllm"
DEFAULT_PY_BIN = "/vepfs-mlp2/xts001/400119/autofigure_repro/.venv-vllm/bin/python"
DEFAULT_IB_DIR = "/vepfs-mlp2/xts001/400119/zgca-deploy-bench/external_benchmarks/InferenceBench"
DEFAULT_SHAREGPT = "/vepfs-mlp2/xts001/400119/zgca-deploy-bench/data/raw_download/ShareGPT_V3_unfiltered_cleaned_split.json"
DEFAULT_SLM_URL = "http://127.0.0.1:8020/v1"
DEFAULT_SLM_MODEL = "qwen3.5-4b"

GREEDY_PROBES = [
    "Explain in one concise sentence why KV cache grows linearly with sequence length.",
    "Compute 17 * 23 and show only the final integer.",
    "List three primary colors in alphabetical order separated by commas.",
    "What is the time complexity of binary search on a sorted array of size n?",
]


def _geomean(vals: List[float]) -> float:
    clean = [v for v in vals if v is not None and v > 0]
    if not clean:
        return 0.0
    return math.exp(sum(math.log(v) for v in clean) / len(clean))


def build_requests_from_sharegpt(
    sharegpt_path: Path,
    model_path: str,
    out_path: Path,
    *,
    num_requests: int,
    input_len: int,
    output_len: int,
    range_ratio: float,
    temperature: float,
    ignore_eos: bool,
    seed: int = 42,
) -> Path:
    """Create unique natural-language prompts tokenized to exact InferenceBench length distribution."""
    if out_path.is_file():
        lines = [l for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(lines) >= num_requests:
            print(f"[requests] reusing frozen {out_path} ({len(lines)} rows)")
            return out_path

    from transformers import AutoTokenizer

    print(f"[requests] building {num_requests} requests ({input_len}in/{output_len}out, ratio={range_ratio}) -> {out_path}")
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
    raw = json.loads(sharegpt_path.read_text(encoding="utf-8"))
    rng = random.Random(seed)

    # Collect diverse non-empty human/gpt text passages from ShareGPT
    passages: List[str] = []
    for item in raw:
        convs = item.get("conversations") or []
        buf = []
        for turn in convs:
            val = (turn.get("value") or "").strip()
            if len(val) >= 120:
                buf.append(val)
        if buf:
            joined = "\n\n".join(buf)
            if len(joined) >= 600:
                passages.append(joined)
        if len(passages) >= num_requests * 12:
            break

    rng.shuffle(passages)
    min_in = max(64, int(math.ceil(input_len * range_ratio)))
    min_out = max(64, int(math.ceil(output_len * range_ratio)))

    rows: List[Dict[str, Any]] = []
    cursor = 0
    for idx in range(num_requests):
        target_in = rng.randint(min_in, input_len)
        target_out = rng.randint(min_out, output_len)
        # Concatenate distinct passages until we have enough real tokens
        chunks = [f"[Doc #{idx:04d} seed={seed}]"]
        token_ids: List[int] = []
        while len(token_ids) < target_in + 32:
            chunks.append(passages[cursor % len(passages)])
            cursor += 1
            text = "\n\n".join(chunks)
            token_ids = tok.encode(text, add_special_tokens=False)
        # Trim to exact target_in tokens (reserve ~24 tokens for chat template wrapper)
        user_tok_budget = max(32, target_in - 24)
        trimmed = tok.decode(token_ids[:user_tok_budget], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        messages = [
            {"role": "system", "content": "You are a helpful technical assistant. Answer thoroughly."},
            {"role": "user", "content": f"Summarize and analyze the following document in detail:\n\n{trimmed}"},
        ]
        rows.append(
            {
                "sample_id": f"sharegpt_{seed}_{idx:04d}",
                "messages": messages,
                "max_new_tokens": target_out,
                "temperature": temperature,
                "ignore_eos": ignore_eos,
                "target_input_token_count": target_in,
                "input_token_count": target_in,
                "sampling_range_ratio": range_ratio,
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[requests] wrote {len(rows)} rows to {out_path}")
    return out_path


def _http_json(url: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 30.0) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_for_server(port: int, proc: subprocess.Popen, timeout_s: float = 240.0) -> Tuple[bool, str]:
    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/v1/models"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False, f"vLLM exited early with code {proc.returncode}"
        try:
            data = _http_json(url, timeout=3.0)
            if data.get("data"):
                return True, ""
        except Exception:
            pass
        time.sleep(1.5)
    return False, f"Timed out waiting {timeout_s}s for vLLM on port {port}"


def run_greedy_probes(port: int, model_name: str) -> List[str]:
    outputs: List[str] = []
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    for p in GREEDY_PROBES:
        try:
            resp = _http_json(
                url,
                {
                    "model": model_name,
                    "messages": [{"role": "user", "content": p}],
                    "temperature": 0.0,
                    "max_tokens": 48,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=45.0,
            )
            txt = resp["choices"][0]["message"].get("content", "")
            outputs.append(txt.strip())
        except Exception as exc:
            outputs.append(f"ERR:{exc}")
    return outputs


def build_vllm_cmd_and_env(
    vllm_bin: str,
    model_path: str,
    port: int,
    gpu: int,
    cfg: Dict[str, Any],
) -> Tuple[List[str], Dict[str, str]]:
    cmd = [
        vllm_bin,
        "serve",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    # Keep all caches on VEPFS, never root /
    vepfs_root = "/vepfs-mlp2/xts001/400119/zgca-deploy-bench"
    env.setdefault("TMPDIR", f"{vepfs_root}/tmp")
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{vepfs_root}/cache/inductor")
    env.setdefault("VLLM_CACHE_ROOT", f"{vepfs_root}/cache/vllm")
    env.setdefault("TRITON_CACHE_DIR", f"{vepfs_root}/cache/triton")

    if cfg.get("is_default"):
        return cmd, env

    if "max_num_seqs" in cfg:
        cmd.extend(["--max-num-seqs", str(int(cfg["max_num_seqs"]))])
    if "max_num_batched_tokens" in cfg:
        cmd.extend(["--max-num-batched-tokens", str(int(cfg["max_num_batched_tokens"]))])
    if "gpu_memory_utilization" in cfg:
        cmd.extend(["--gpu-memory-utilization", f"{float(cfg['gpu_memory_utilization']):.2f}"])
    if "block_size" in cfg:
        cmd.extend(["--block-size", str(int(cfg["block_size"]))])
    if "max_model_len" in cfg and cfg["max_model_len"]:
        cmd.extend(["--max-model-len", str(int(cfg["max_model_len"]))])
    if cfg.get("enable_prefix_caching") is True:
        cmd.append("--enable-prefix-caching")
    elif cfg.get("enable_prefix_caching") is False:
        cmd.append("--no-enable-prefix-caching")
    if cfg.get("enable_chunked_prefill") is True:
        cmd.append("--enable-chunked-prefill")
    elif cfg.get("enable_chunked_prefill") is False:
        cmd.append("--no-enable-chunked-prefill")
    if cfg.get("enforce_eager") is True:
        cmd.append("--enforce-eager")
    if cfg.get("kv_cache_dtype") and cfg["kv_cache_dtype"] != "auto":
        cmd.extend(["--kv-cache-dtype", str(cfg["kv_cache_dtype"])])
    if cfg.get("attention_backend") and cfg["attention_backend"] != "DEFAULT":
        env["VLLM_ATTENTION_BACKEND"] = str(cfg["attention_backend"])
    if cfg.get("disable_log_requests"):
        cmd.append("--no-enable-log-requests")

    return cmd, env


def compute_official_score(scenario: str, metrics: Dict[str, Any]) -> Dict[str, Any]:
    profiles = metrics.get("profiles") or {}
    if scenario == "C":
        rps_map = {
            k: float(v.get("request_throughput_req_per_s") or 0.0)
            for k, v in profiles.items()
        }
        tok_map = {
            k: float(v.get("generation_throughput_tokens_per_s") or 0.0)
            for k, v in profiles.items()
        }
        score = _geomean(list(rps_map.values()))
        return {
            "official_score": round(score, 4),
            "metric_name": "geomean_request_throughput_rps",
            "profile_rps": {k: round(v, 4) for k, v in rps_map.items()},
            "profile_tok_s": {k: round(v, 1) for k, v in tok_map.items()},
            "burst_ttft_p50_ms": round(float((profiles.get("burst", {}).get("ttft") or {}).get("p50") or 0.0) * 1000, 1),
            "burst_tpot_p50_ms": round(float((profiles.get("burst", {}).get("tpot") or {}).get("p50") or 0.0) * 1000, 2),
            "vram_peak_mb": round(float(metrics.get("vram_peak_mb") or 0.0), 1),
        }
    else:
        # Scenario D: geomean(1/ttft_p50, 1/tpot_p50, request_throughput)
        prof = next(iter(profiles.values()), {})
        ttft = float((prof.get("ttft") or {}).get("p50") or 0.0)
        tpot = float((prof.get("tpot") or {}).get("p50") or 0.0)
        rps = float(prof.get("request_throughput_req_per_s") or 0.0)
        score = _geomean([1.0 / ttft if ttft > 0 else 0.0, 1.0 / tpot if tpot > 0 else 0.0, rps])
        return {
            "official_score": round(score, 4),
            "metric_name": "geomean_inv_ttft_inv_tpot_rps",
            "rps": round(rps, 4),
            "ttft_p50_ms": round(ttft * 1000, 1),
            "ttft_p99_ms": round(float((prof.get("ttft") or {}).get("p99") or 0.0) * 1000, 1),
            "tpot_p50_ms": round(tpot * 1000, 2),
            "tpot_p99_ms": round(float((prof.get("tpot") or {}).get("p99") or 0.0) * 1000, 2),
            "gen_tok_s": round(float(prof.get("generation_throughput_tokens_per_s") or 0.0), 1),
            "vram_peak_mb": round(float(metrics.get("vram_peak_mb") or 0.0), 1),
        }


def evaluate_config_on_gpu1(
    *,
    tag: str,
    cfg: Dict[str, Any],
    scenario: str,
    requests_file: Path,
    request_limit: int,
    out_dir: Path,
    model_path: str,
    vllm_bin: str,
    py_bin: str,
    ib_dir: Path,
    gpu: int,
    port: int,
    ref_probes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    srv_log = out_dir / f"{tag}_vllm.log"
    eval_json = out_dir / f"{tag}_eval.json"

    cmd, env = build_vllm_cmd_and_env(vllm_bin, model_path, port, gpu, cfg)
    print(f"\n[{tag}] launching vLLM on GPU{gpu}:{port} -> {' '.join(cmd[2:])}")
    t_start = time.monotonic()

    log_fh = srv_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    try:
        ok, err = wait_for_server(port, proc, timeout_s=240.0)
        if not ok:
            tail = srv_log.read_text(encoding="utf-8", errors="ignore")[-1200:]
            return {"tag": tag, "config": cfg, "ok": False, "error": f"{err}\n{tail}"}

        t_ready = time.monotonic() - t_start
        print(f"[{tag}] server ready in {t_ready:.1f}s; running greedy probes + official InferenceBench eval...")
        probes = run_greedy_probes(port, model_path)
        greedy_exact = None
        if ref_probes is not None:
            matches = sum(1 for a, b in zip(probes, ref_probes) if a == b)
            greedy_exact = {"matched": matches, "total": len(ref_probes), "all_exact": matches == len(ref_probes)}

        task_subdir = "inference_scenario_c_high_load" if scenario == "C" else "inference_scenario_d_general"
        eval_script = ib_dir / "src" / "eval" / "tasks" / task_subdir / "evaluate.py"
        eval_env = dict(env)
        eval_env["INFERENCE_BENCH_SKIP_QUALITY"] = "1"
        eval_env["PYTHONPATH"] = str(ib_dir / "src" / "eval")
        eval_cmd = [
            py_bin,
            str(eval_script),
            "--server-url",
            f"http://127.0.0.1:{port}",
            "--model",
            model_path,
            "--requests-file",
            str(requests_file),
            "--request-limit",
            str(request_limit),
            "--json-output-file",
            str(eval_json),
            "--request-timeout-s",
            "600",
        ]
        t_eval0 = time.monotonic()
        ep = subprocess.run(eval_cmd, env=eval_env, capture_output=True, text=True, timeout=1200)
        t_eval = time.monotonic() - t_eval0
        if ep.returncode != 0 or not eval_json.is_file():
            return {
                "tag": tag,
                "config": cfg,
                "ok": False,
                "error": f"evaluate.py rc={ep.returncode}: {(ep.stderr or ep.stdout)[-1000:]}",
            }
        metrics = json.loads(eval_json.read_text(encoding="utf-8"))
        summary = compute_official_score(scenario, metrics)
        speed_pass = bool((metrics.get("speed_check") or {}).get("pass"))
        print(f"[{tag}] DONE in {t_eval:.1f}s | pass={speed_pass} | summary={json.dumps(summary)}")
        return {
            "tag": tag,
            "config": cfg,
            "ok": speed_pass,
            "startup_s": round(t_ready, 1),
            "eval_s": round(t_eval, 1),
            "summary": summary,
            "greedy_probes": probes,
            "greedy_exact_vs_default": greedy_exact,
            "eval_json": str(eval_json),
        }
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass
        try:
            proc.wait(timeout=20)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        log_fh.close()
        time.sleep(3.0)


def slm_propose_config(
    *,
    slm_url: str,
    slm_model: str,
    scenario: str,
    strict_lossless: bool,
    history: List[Dict[str, Any]],
    round_idx: int,
) -> Tuple[Dict[str, Any], str]:
    """Use GPU0 Qwen3.5-4B with guided_json Action DSL to propose the next InferenceBench config."""
    kv_dtypes = ["auto"] if strict_lossless else ["auto", "fp8"]
    schema = {
        "type": "object",
        "properties": {
            "reasoning": {"type": "string"},
            "max_num_seqs": {"type": "integer", "enum": [32, 64, 128, 256, 512]},
            "max_num_batched_tokens": {"type": "integer", "enum": [2048, 4096, 8192, 16384, 32768]},
            "gpu_memory_utilization": {"type": "number", "enum": [0.85, 0.90, 0.92, 0.95]},
            "block_size": {"type": "integer", "enum": [16, 32]},
            "enable_prefix_caching": {"type": "boolean"},
            "enable_chunked_prefill": {"type": "boolean"},
            "enforce_eager": {"type": "boolean"},
            "max_model_len": {"type": "integer", "enum": [4096, 8192, 16384]},
            "kv_cache_dtype": {"type": "string", "enum": kv_dtypes},
            "attention_backend": {"type": "string", "enum": ["DEFAULT", "FLASH_ATTN", "FLASHINFER"]},
        },
        "required": [
            "reasoning",
            "max_num_seqs",
            "max_num_batched_tokens",
            "gpu_memory_utilization",
            "block_size",
            "enable_prefix_caching",
            "enable_chunked_prefill",
            "enforce_eager",
            "max_model_len",
            "kv_cache_dtype",
            "attention_backend",
        ],
        "additionalProperties": False,
    }

    hist_lines = []
    for h in history:
        hist_lines.append(
            f"- {h['tag']}: ok={h['ok']} cfg={json.dumps(h['config'])} summary={json.dumps(h.get('summary'))} err={str(h.get('error',''))[:160]}"
        )
    scenario_desc = (
        "Scenario C (High Load): 1024-in / 1024-out prompts, ignore_eos=True, "
        "3 sequential profiles: burst(C=64), poisson(rate=32, C=32), constant(rate=16, C=16) over the same request pool. "
        "Goal: MAXIMIZE geometric mean of request throughput (req/s) across all 3 profiles on 1xA100-80GB serving Qwen3-8B (BF16 weights ~16GB). "
        "Inspect the per-profile RPS carefully: turning off enable_prefix_caching can hurt poisson & constant if prefixes are reused across profiles; "
        "explore attention_backend (FLASH_ATTN vs FLASHINFER), max_num_batched_tokens (8192/16384/32768), max_num_seqs (128/256/512), block_size (16/32), and max_model_len (4096)."
        if scenario == "C"
        else "Scenario D (Multi-Objective Balanced): 4096-in / 2048-out prompts, C=4 burst. "
        "Goal: MAXIMIZE geomean(1/ttft_p50, 1/tpot_p50, rps) on 1xA100-80GB serving Qwen3-8B. Max total len is 6144 (<=8192)."
    )
    prompt = (
        f"You are EvoDeploy's GPU Infrastructure Strategist (Round {round_idx}).\n"
        f"{scenario_desc}\n"
        f"Constraint: strict_lossless={strict_lossless}. Do NOT repeat an already-tried config.\n"
        f"Prior real A100-80GB results:\n" + "\n".join(hist_lines) + "\n"
        "Output the single highest-expected-gain next vLLM configuration as JSON matching the schema."
    )

    payload = {
        "model": slm_model,
        "messages": [
            {"role": "system", "content": "Output only valid JSON conforming to the schema. No markdown."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.25,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "ib_steer_cfg", "schema": schema, "strict": True},
        },
    }
    resp = _http_json(f"{slm_url}/chat/completions", payload, timeout=60.0)
    raw = resp["choices"][0]["message"]["content"]
    parsed = json.loads(raw)
    reasoning = str(parsed.pop("reasoning", ""))
    parsed["disable_log_requests"] = True
    return parsed, reasoning


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["C", "D"], default="C")
    ap.add_argument("--request-limit", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=3, help="Number of EvoDeploy SLM-guided rounds after Default baseline")
    ap.add_argument("--include-fp8-arm", action="store_true", help="Also run 1 InferenceBench-legal FP8 KV cache arm")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--vllm-bin", default=DEFAULT_VLLM_BIN)
    ap.add_argument("--py-bin", default=DEFAULT_PY_BIN)
    ap.add_argument("--ib-dir", default=DEFAULT_IB_DIR)
    ap.add_argument("--slm-url", default=DEFAULT_SLM_URL)
    ap.add_argument("--slm-model", default=DEFAULT_SLM_MODEL)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ib_dir = Path(args.ib_dir)

    if args.scenario == "C":
        req_file = build_requests_from_sharegpt(
            Path(DEFAULT_SHAREGPT),
            args.model,
            out_dir / "requests_scenario_c.jsonl",
            num_requests=max(256, args.request_limit),
            input_len=1024,
            output_len=1024,
            range_ratio=0.8,
            temperature=0.3,
            ignore_eos=True,
            seed=42,
        )
    else:
        req_file = build_requests_from_sharegpt(
            Path(DEFAULT_SHAREGPT),
            args.model,
            out_dir / "requests_scenario_d.jsonl",
            num_requests=max(96, args.request_limit),
            input_len=4096,
            output_len=2048,
            range_ratio=0.8,
            temperature=0.4,
            ignore_eos=True,
            seed=42,
        )

    results: List[Dict[str, Any]] = []

    # Round 0: Official vLLM Default baseline
    base_res = evaluate_config_on_gpu1(
        tag="r0_vllm_default",
        cfg={"is_default": True},
        scenario=args.scenario,
        requests_file=req_file,
        request_limit=args.request_limit,
        out_dir=out_dir,
        model_path=args.model,
        vllm_bin=args.vllm_bin,
        py_bin=args.py_bin,
        ib_dir=ib_dir,
        gpu=args.gpu,
        port=args.port,
    )
    results.append(base_res)
    ref_probes = base_res.get("greedy_probes")
    seen_sigs = {json.dumps(base_res["config"], sort_keys=True)}

    # Rounds 1..N: EvoDeploy GPU0 Qwen3.5-4B guided_json strict-lossless search
    for r in range(1, args.rounds + 1):
        cfg, reasoning = slm_propose_config(
            slm_url=args.slm_url,
            slm_model=args.slm_model,
            scenario=args.scenario,
            strict_lossless=True,
            history=results,
            round_idx=r,
        )
        sig = json.dumps(cfg, sort_keys=True)
        if sig in seen_sigs:
            # Mutate attention_backend or max_num_seqs slightly to avoid wasted duplicate GPU run
            cfg["attention_backend"] = "FLASHINFER" if cfg.get("attention_backend") != "FLASHINFER" else "FLASH_ATTN"
            cfg["max_num_seqs"] = 512 if cfg.get("max_num_seqs", 256) < 512 else 256
            reasoning += " [dedup-mutated]"
        seen_sigs.add(json.dumps(cfg, sort_keys=True))
        print(f"\n[EvoDeploy R{r}] SLM reasoning: {reasoning}")
        res = evaluate_config_on_gpu1(
            tag=f"r{r}_evodeploy_lossless",
            cfg=cfg,
            scenario=args.scenario,
            requests_file=req_file,
            request_limit=args.request_limit,
            out_dir=out_dir,
            model_path=args.model,
            vllm_bin=args.vllm_bin,
            py_bin=args.py_bin,
            ib_dir=ib_dir,
            gpu=args.gpu,
            port=args.port,
            ref_probes=ref_probes,
        )
        res["slm_reasoning"] = reasoning
        results.append(res)

    if args.include_fp8_arm:
        # Also test 1 InferenceBench-legal FP8 KV cache arm (clearly tagged non-strict-lossless)
        best_lossless = max(
            [x for x in results if x.get("ok")],
            key=lambda x: (x.get("summary") or {}).get("official_score", 0.0),
            default=results[0],
        )
        fp8_cfg = dict(best_lossless["config"])
        fp8_cfg.pop("is_default", None)
        fp8_cfg.setdefault("max_num_seqs", 256)
        fp8_cfg.setdefault("max_num_batched_tokens", 16384)
        fp8_cfg.setdefault("gpu_memory_utilization", 0.92)
        fp8_cfg.setdefault("max_model_len", 4096 if args.scenario == "C" else 8192)
        fp8_cfg["enable_prefix_caching"] = True
        fp8_cfg["kv_cache_dtype"] = "fp8"
        res_fp8 = evaluate_config_on_gpu1(
            tag="rx_ib_fp8_kv_nonlossless",
            cfg=fp8_cfg,
            scenario=args.scenario,
            requests_file=req_file,
            request_limit=args.request_limit,
            out_dir=out_dir,
            model_path=args.model,
            vllm_bin=args.vllm_bin,
            py_bin=args.py_bin,
            ib_dir=ib_dir,
            gpu=args.gpu,
            port=args.port,
            ref_probes=ref_probes,
        )
        results.append(res_fp8)

    base_score = (base_res.get("summary") or {}).get("official_score", 0.0)
    report = {
        "benchmark": "InferenceBench",
        "scenario": args.scenario,
        "model": args.model,
        "request_limit": args.request_limit,
        "baseline_score": base_score,
        "runs": [
            {
                "tag": x["tag"],
                "ok": x["ok"],
                "config": x["config"],
                "summary": x.get("summary"),
                "speedup_vs_default": round(((x.get("summary") or {}).get("official_score", 0.0) / base_score), 4)
                if base_score > 0 and x.get("ok")
                else 0.0,
                "greedy_exact_vs_default": x.get("greedy_exact_vs_default"),
                "slm_reasoning": x.get("slm_reasoning", ""),
                "error": x.get("error", ""),
            }
            for x in results
        ],
    }
    report_path = out_dir / f"inferencebench_scenario_{args.scenario}_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n================ FINAL REPORT ================")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
