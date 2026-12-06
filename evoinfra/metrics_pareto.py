"""Frozen 3-Objective Pareto Hypervolume, C-Metric & Full-Stack Cost Accounting (D3/D10/D13).

Objectives (strictly locked to Paper 1 `harness.json -> story.problem_formulation`):
  1. SLA-compliant goodput (completed output tok/s within steady-state window [t_warm, t_arr_end]) — MAXIMIZE
  2. Queueing-inclusive E2E p99 latency (ms) — MINIMIZE
  3. Synchronized NVML peak VRAM (GB) — MINIMIZE

Feasibility Gate:
  - Any configuration with `strict_ok == False` or worse than nadir `r_ref` contributes 0 HV.
  - Empty feasible frontier yields HV = 0.0.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence, Tuple

# Pre-published cloud $/hr rate for 1x A100-SXM4-80GB (locked across all arms)
DEFAULT_A100_USD_PER_HOUR = 1.64


@dataclass(frozen=True)
class ParetoScalingSpec:
    """Frozen pre-registered normalization bounds and strict nadir reference point."""

    goodput_nadir: float  # strictly worse (lower) than default_engine
    goodput_utopia: float
    e2e_p99_nadir: float  # strictly worse (higher) than default_engine
    e2e_p99_utopia: float
    vram_nadir: float  # strictly worse (higher) than default_engine
    vram_utopia: float

    @classmethod
    def from_baseline(cls, baseline_metrics: Dict[str, float]) -> "ParetoScalingSpec":
        """Derive deterministic scaling anchored on frozen baseline with strict nadir margin."""
        base_gp = max(1.0, float(baseline_metrics.get("sla_goodput_tok_s", baseline_metrics.get("throughput_rps", 4.16) * 128.0)))
        base_e2e = max(10.0, float(baseline_metrics.get("e2e_p99", 3405.0)))
        base_vram = max(1.0, float(baseline_metrics.get("vram_peak_gb", 68.1)))
        return cls(
            goodput_nadir=base_gp * 0.50,
            goodput_utopia=base_gp * 2.50,
            e2e_p99_nadir=base_e2e * 1.25,
            e2e_p99_utopia=base_e2e * 0.35,
            vram_nadir=min(80.0, base_vram * 1.15),
            vram_utopia=max(16.4, base_vram * 0.65),
        )

    def normalize(self, point: Dict[str, Any]) -> Tuple[float, float, float] | None:
        """Map raw metrics into [0, 1]^3 where higher is better; return None if infeasible or outside nadir."""
        if point.get("strict_ok") is False:
            return None
        gp = float(point.get("sla_goodput_tok_s", point.get("output_tps", point.get("throughput_rps", 0.0) * 128.0)) or 0.0)
        e2e = float(point.get("e2e_p99", 0.0) or 0.0)
        vram = float(point.get("vram_peak_gb", 0.0) or 0.0)
        if gp <= self.goodput_nadir or e2e <= 0.0 or e2e >= self.e2e_p99_nadir or vram <= 0.0 or vram >= self.vram_nadir:
            return None

        x = min(1.0, (gp - self.goodput_nadir) / max(1e-9, self.goodput_utopia - self.goodput_nadir))
        y = min(1.0, (self.e2e_p99_nadir - e2e) / max(1e-9, self.e2e_p99_nadir - self.e2e_p99_utopia))
        z = min(1.0, (self.vram_nadir - vram) / max(1e-9, self.vram_nadir - self.vram_utopia))
        if x <= 0.0 or y <= 0.0 or z <= 0.0:
            return None
        return (x, y, z)


def _dominates_3d(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> bool:
    return a[0] >= b[0] and a[1] >= b[1] and a[2] >= b[2] and a != b


def pareto_nondominated_3d(points: Sequence[Tuple[float, float, float]]) -> List[Tuple[float, float, float]]:
    unique = list(dict.fromkeys(points))
    nd: List[Tuple[float, float, float]] = []
    for i, p in enumerate(unique):
        if not any(i != j and _dominates_3d(q, p) for j, q in enumerate(unique)):
            nd.append(p)
    return nd


def hypervolume_3d(points: Iterable[Tuple[float, float, float]]) -> float:
    """Exact 3D hypervolume dominated by `points` above origin (0, 0, 0) via Z-slice sweep."""
    pts = pareto_nondominated_3d([p for p in points if p[0] > 0.0 and p[1] > 0.0 and p[2] > 0.0])
    if not pts:
        return 0.0
    zs = sorted({p[2] for p in pts})
    prev_z = 0.0
    vol = 0.0
    for z in zs:
        dz = z - prev_z
        if dz > 0.0:
            # 2D dominated area in (x, y) among all points with p_z >= z
            active = sorted([(p[0], p[1]) for p in pts if p[2] >= z], key=lambda t: t[0], reverse=True)
            area_2d = 0.0
            max_y = 0.0
            for x, y in active:
                if y > max_y:
                    area_2d += x * (y - max_y)
                    max_y = y
            vol += dz * area_2d
        prev_z = z
    return round(vol, 6)


def compute_pareto_hv(
    records: Sequence[Dict[str, Any]],
    scaling: ParetoScalingSpec,
) -> float:
    """Compute exact 3D normalized Pareto HV in [0, 1] with strict feasibility gating."""
    norm_pts: List[Tuple[float, float, float]] = []
    for rec in records:
        pt = scaling.normalize(rec)
        if pt is not None:
            norm_pts.append(pt)
    return hypervolume_3d(norm_pts)


def compute_c_metric(
    frontier_a: Sequence[Tuple[float, float, float]],
    frontier_b: Sequence[Tuple[float, float, float]],
) -> float:
    """Pairwise coverage C(A, B): fraction of points in B dominated by at least one point in A."""
    if not frontier_b:
        return 0.0
    covered = sum(1 for b in frontier_b if any(_dominates_3d(a, b) for a in frontier_a))
    return round(covered / len(frontier_b), 6)


def compute_full_stack_usd(
    *,
    api_usd: float,
    gpu1_verify_seconds: float,
    run_wall_seconds: float,
    uses_gpu0_slm: bool,
    gpu_usd_per_hour: float = DEFAULT_A100_USD_PER_HOUR,
) -> Dict[str, float]:
    """D3/D10 Resource Parity Ledger: bill GPU0 full wall-clock for SLM arms + GPU1 verifier + API $."""
    gpu0_s = float(run_wall_seconds) if uses_gpu0_slm else 0.0
    gpu1_s = float(gpu1_verify_seconds)
    gpu0_usd = (gpu0_s / 3600.0) * gpu_usd_per_hour
    gpu1_usd = (gpu1_s / 3600.0) * gpu_usd_per_hour
    total_usd = float(api_usd) + gpu0_usd + gpu1_usd
    return {
        "api_usd": round(float(api_usd), 6),
        "gpu0_slm_seconds": round(gpu0_s, 3),
        "gpu0_slm_usd": round(gpu0_usd, 6),
        "gpu1_verifier_seconds": round(gpu1_s, 3),
        "gpu1_verifier_usd": round(gpu1_usd, 6),
        "total_gpu_seconds": round(gpu0_s + gpu1_s, 3),
        "total_usd": round(total_usd, 6),
    }


def block_bootstrap_ci(
    values: Sequence[float],
    *,
    block_size: int = 8,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """Contiguous time-block bootstrap 95% CI respecting shared-queue batching correlation (D14)."""
    import random

    arr = [float(v) for v in values]
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}
    mean_val = sum(arr) / n
    if n == 1:
        return {"mean": round(mean_val, 4), "ci_low": round(mean_val, 4), "ci_high": round(mean_val, 4), "n": 1}

    b = max(1, min(int(block_size), n))
    n_starts = max(1, n - b + 1)
    n_blocks = (n + b - 1) // b
    rng = random.Random(seed)
    boot_means: List[float] = []
    for _ in range(max(100, int(n_resamples))):
        sample: List[float] = []
        for _ in range(n_blocks):
            start = rng.randrange(n_starts)
            sample.extend(arr[start : start + b])
        sample = sample[:n]
        boot_means.append(sum(sample) / n)
    boot_means.sort()
    lo_idx = max(0, int((alpha / 2.0) * len(boot_means)))
    hi_idx = min(len(boot_means) - 1, int((1.0 - alpha / 2.0) * len(boot_means)))
    return {
        "mean": round(mean_val, 4),
        "ci_low": round(boot_means[lo_idx], 4),
        "ci_high": round(boot_means[hi_idx], 4),
        "n": n,
    }


def parse_prometheus_metrics_text(text: str) -> Dict[str, float]:
    """Mechanical multi-engine Prometheus parser supporting both vLLM and SGLang (D5/D14)."""
    out = {
        "prefix_hits": 0.0,
        "prefix_queries": 0.0,
        "preemptions": 0.0,
        "sglang_cache_hit_rate": -1.0,
    }
    for line in (text or "").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        k, v_str = parts
        try:
            v = float(v_str)
        except ValueError:
            continue
        if k.startswith("vllm:prefix_cache_hits_total") or k.startswith("sglang:cached_tokens_total"):
            out["prefix_hits"] += v
        elif k.startswith("vllm:prefix_cache_queries_total") or k.startswith("sglang:prompt_tokens_total"):
            out["prefix_queries"] += v
        elif k.startswith("vllm:num_preemptions_total") or k.startswith("sglang:num_retracted_reqs"):
            out["preemptions"] += v
        elif k.startswith("sglang:cache_hit_rate"):
            out["sglang_cache_hit_rate"] = v
    return out
