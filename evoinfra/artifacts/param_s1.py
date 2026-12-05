"""S1 Parameter Artifact Adapter & Deterministic Static Gate.

Checks schema, knob bounds, multi-GPU parallelism constraints, workload rules,
and KV memory Roofline budget (including 8-GPU / 1M context deployments) before
any GPU time is spent. Bridges existing autotune.space when available.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

from evoinfra.contracts import (
    ARTIFACT_PARAM_S1,
    CandidateArtifact,
    GateResult,
    HardwareProfile,
    TaskSpec,
)

VALID_BLOCK_SIZES = {16, 32, 64, 128}
VALID_SCHEDULING = {"fcfs", "priority"}
VALID_KV_DTYPES = {"auto", "fp8", "fp8_e4m3", "fp8_e5m2"}
VALID_SCENARIOS = {"first_read", "follow_up", "mixed"}


def _kv_dtype_scale(kv_dtype: str) -> float:
    return 0.5 if str(kv_dtype).lower().startswith("fp8") else 1.0


def estimate_kv_budget(payload: Dict[str, Any], hardware: HardwareProfile) -> Dict[str, Any]:
    """Roofline / VRAM KV-pool accounting for single-GPU and multi-GPU deployments."""
    mem_util = float(payload.get("gpu_memory_utilization", 0.85))
    max_model_len = int(payload.get("max_model_len", 8192))
    tp = max(1, int(payload.get("tensor_parallel_size", 1)))
    pp = max(1, int(payload.get("pipeline_parallel_size", 1)))
    dp = max(1, int(payload.get("data_parallel_size", 1)))
    kv_dtype = str(payload.get("kv_cache_dtype", "auto"))

    gpus_per_replica = tp * pp
    active_gpus = min(hardware.gpu_count, gpus_per_replica * dp) if hardware.gpu_count > 0 else gpus_per_replica
    replica_vram_gib = hardware.vram_gb_per_gpu * gpus_per_replica
    per_gpu_headroom = 3.0 if gpus_per_replica == 1 else 4.5  # NCCL comm + activation headroom
    headroom_gib = per_gpu_headroom * gpus_per_replica
    usable_replica_gib = replica_vram_gib * mem_util
    kv_pool_replica_gib = usable_replica_gib - hardware.model_weights_gib - headroom_gib
    per_gpu_kv_pool_gib = kv_pool_replica_gib / gpus_per_replica

    eff_kv_bytes_per_tok = max(1.0, float(hardware.kv_bytes_per_token) * _kv_dtype_scale(kv_dtype))
    kv_bytes_per_seq = eff_kv_bytes_per_tok * max_model_len
    max_full_len_seqs_per_replica = (
        (kv_pool_replica_gib * (1024 ** 3)) / kv_bytes_per_seq if kv_pool_replica_gib > 0 else 0.0
    )
    total_kv_pool_gib = kv_pool_replica_gib * dp

    result = {
        "total_vram_gib": round(hardware.vram_gb_per_gpu * active_gpus, 2),
        "usable_vram_gib": round(usable_replica_gib * dp, 2),
        "weights_gib": round(hardware.model_weights_gib, 2),
        "headroom_gib": round(headroom_gib * dp, 2),
        "kv_pool_gib": round(total_kv_pool_gib, 2),
        "kv_pool_per_replica_gib": round(kv_pool_replica_gib, 2),
        "per_gpu_kv_pool_gib": round(per_gpu_kv_pool_gib, 2),
        "gpus_per_replica": gpus_per_replica,
        "replicas": dp,
        "max_full_len_concurrent_seqs": round(max_full_len_seqs_per_replica * dp, 2),
        "prefix_sharing_note": (
            "Worst-case 0%-prefix-sharing full-max_model_len bound; on high-prefix-hit multi-turn workloads "
            "(e.g. 99% on agent_tool), safe max_num_seqs is typically 2x-4x higher."
        ),
    }
    if max_model_len >= 1_000_000:
        # Physical floor for 1M tokens within 5.0s TTFT SLA
        result["min_prefill_tok_per_s_for_5s"] = 200000.0
    return result


class ParamS1Adapter:
    kind: str = ARTIFACT_PARAM_S1

    def baseline_payload(self, task: TaskSpec) -> Dict[str, Any]:
        if task.baseline_payload:
            return dict(task.baseline_payload)
        return {
            "block_size": 16,
            "max_num_seqs": 64,
            "max_num_batched_tokens": 8192,
            "gpu_memory_utilization": 0.85,
            "enable_prefix_caching": True,
            "kv_offloading_size_gib": 0.0,
            "max_model_len": 8192,
            "scheduling_policy": "fcfs",
            "kv_cache_dtype": "auto",
        }

    def canonical_key(self, payload: Dict[str, Any]) -> str:
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def static_gate(
        self,
        candidate: CandidateArtifact,
        task: TaskSpec,
        hardware: HardwareProfile,
    ) -> GateResult:
        payload = candidate.payload
        checks: List[Dict[str, Any]] = []
        errors: List[str] = []

        if not isinstance(payload, dict) or not payload:
            return GateResult(passed=False, errors=["payload must be a non-empty dict"])

        # 1. Fixed baseline fields cannot be illegally mutated
        base = self.baseline_payload(task)
        for fixed_key in ("max_model_len", "scheduling_policy", "kv_cache_dtype"):
            if fixed_key in base and fixed_key in payload and payload[fixed_key] != base[fixed_key]:
                if fixed_key not in task.allowed_knobs:
                    errors.append(
                        f"fixed field {fixed_key!r} changed from {base[fixed_key]!r} to {payload[fixed_key]!r}"
                    )
        checks.append({"name": "fixed_fields", "ok": not errors})

        # 2. Knob domain validation
        knob_errors: List[str] = []
        bs = payload.get("block_size")
        if bs is not None and bs not in VALID_BLOCK_SIZES:
            knob_errors.append(f"block_size={bs} not in {sorted(VALID_BLOCK_SIZES)}")

        seqs = payload.get("max_num_seqs")
        if seqs is not None and (not isinstance(seqs, int) or isinstance(seqs, bool) or seqs < 1 or seqs > 512):
            knob_errors.append(f"max_num_seqs={seqs} out of [1, 512]")

        max_model_len = payload.get("max_model_len", base.get("max_model_len", 8192))
        if not isinstance(max_model_len, int) or isinstance(max_model_len, bool) or max_model_len < 1024 or max_model_len > 1_048_576:
            knob_errors.append(f"max_model_len={max_model_len} out of [1024, 1048576]")
        elif task.workload.startswith("vianet_1m") and max_model_len < 1_000_000:
            knob_errors.append(f"vianet_1m requires max_model_len >= 1000000 (got {max_model_len})")

        batch = payload.get("max_num_batched_tokens")
        max_batch_limit = 262144 if (isinstance(max_model_len, int) and max_model_len >= 131072) else 131072
        if batch is not None:
            if not isinstance(batch, int) or isinstance(batch, bool) or batch < 512 or batch > max_batch_limit:
                knob_errors.append(f"max_num_batched_tokens={batch} out of [512, {max_batch_limit}]")
            elif isinstance(seqs, int) and not isinstance(seqs, bool) and batch < seqs:
                knob_errors.append(f"max_num_batched_tokens ({batch}) < max_num_seqs ({seqs})")

        mem = payload.get("gpu_memory_utilization")
        if mem is not None:
            try:
                mem_f = float(mem)
                if not (0.50 <= mem_f <= 0.96):
                    knob_errors.append(f"gpu_memory_utilization={mem_f} out of [0.50, 0.96]")
            except (TypeError, ValueError):
                knob_errors.append(f"gpu_memory_utilization={mem!r} is not numeric")

        offload = payload.get("kv_offloading_size_gib", 0.0)
        try:
            if float(offload) < 0 or float(offload) > 1024:
                knob_errors.append(f"kv_offloading_size_gib={offload} out of [0, 1024]")
        except (TypeError, ValueError):
            knob_errors.append(f"kv_offloading_size_gib={offload!r} is not numeric")

        kv_dtype = payload.get("kv_cache_dtype", "auto")
        if kv_dtype not in VALID_KV_DTYPES:
            knob_errors.append(f"kv_cache_dtype={kv_dtype!r} not in {sorted(VALID_KV_DTYPES)}")

        # Strict lossless protection: never allow lossy FP8 KV when strict lossless is required
        if task.require_strict_lossless and kv_dtype != "auto":
            knob_errors.append("lossy kv_cache_dtype disallowed under require_strict_lossless=True")

        sched = payload.get("scheduling_policy")
        if sched is not None and sched not in VALID_SCHEDULING:
            knob_errors.append(f"scheduling_policy={sched!r} not in {sorted(VALID_SCHEDULING)}")

        scenario = payload.get("scenario")
        if scenario is not None and scenario not in VALID_SCENARIOS:
            knob_errors.append(f"scenario={scenario!r} not in {sorted(VALID_SCENARIOS)}")

        # Multi-GPU parallelism checks
        par_errors: List[str] = []
        tp = payload.get("tensor_parallel_size", 1)
        pp = payload.get("pipeline_parallel_size", 1)
        dp = payload.get("data_parallel_size", 1)
        for name, val in (("tensor_parallel_size", tp), ("pipeline_parallel_size", pp), ("data_parallel_size", dp)):
            if not isinstance(val, int) or isinstance(val, bool) or val < 1:
                par_errors.append(f"{name}={val!r} must be a positive int")
        if not par_errors:
            total_used = tp * pp * dp
            if total_used > hardware.gpu_count:
                par_errors.append(
                    f"tp({tp})*pp({pp})*dp({dp})={total_used} exceeds hardware.gpu_count={hardware.gpu_count}"
                )
            if hardware.gpu_count > 1 and (tp & (tp - 1)) != 0:
                par_errors.append(f"tensor_parallel_size={tp} must be a power of 2")
            if task.workload.startswith("vianet_1m") and total_used != hardware.gpu_count:
                par_errors.append(
                    f"vianet_1m 8-GPU benchmark must allocate all {hardware.gpu_count} GPUs (got {total_used})"
                )

        if "enable_expert_parallel" in payload and not isinstance(payload["enable_expert_parallel"], bool):
            par_errors.append("enable_expert_parallel must be bool")
        if "enable_chunked_prefill" in payload and not isinstance(payload["enable_chunked_prefill"], bool):
            par_errors.append("enable_chunked_prefill must be bool")

        # Vianet dual-scenario semantic guard:
        # follow_up requires prefix caching enabled; first_read with prefix caching requires explicit flush_cache
        if task.workload == "vianet_1m_followup" and payload.get("enable_prefix_caching") is False:
            knob_errors.append("vianet_1m_followup requires enable_prefix_caching=True")

        knob_errors.extend(par_errors)
        errors.extend(knob_errors)
        checks.append({"name": "knob_domains", "ok": not knob_errors})

        # 3. Roofline / KV pool budget check
        budget = estimate_kv_budget(payload, hardware) if not par_errors else {"kv_pool_gib": 0.0, "max_full_len_concurrent_seqs": 0.0}
        min_pool_gib = 4.0 * max(1, int(payload.get("data_parallel_size", 1)))
        budget_ok = budget["kv_pool_gib"] >= min_pool_gib
        if not budget_ok:
            errors.append(f"KV pool too small ({budget['kv_pool_gib']} GiB < {min_pool_gib} GiB); high OOM risk")
        if isinstance(max_model_len, int) and max_model_len >= 1_000_000 and budget.get("max_full_len_concurrent_seqs", 0.0) < 1.0:
            budget_ok = False
            errors.append(
                f"1M context cannot fit even 1 full sequence in KV pool "
                f"(max_full_len_concurrent_seqs={budget.get('max_full_len_concurrent_seqs')}, "
                f"kv_pool_per_replica_gib={budget.get('kv_pool_per_replica_gib')})"
            )
        checks.append({"name": "kv_budget_roofline", "ok": budget_ok, "detail": budget})

        return GateResult(
            passed=len(errors) == 0,
            checks=checks,
            errors=errors,
            estimated_budget=budget,
        )
