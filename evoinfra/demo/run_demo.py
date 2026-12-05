"""One-command Minimal End-to-End Demo for EvoInfra.

Runs a completely self-contained, physically grounded co-evolution demo in <5 seconds:
  1. Initializes a clean temporary git repository with a naive baseline `kv_wait_policy.py`
     (always drops KV during tool_wait + small session concurrency = high TTFT/E2E).
  2. Evaluates the baseline with `WorktreeS2Verifier` (real git worktree + 2-stage smoke->full).
  3. Runs controlled side-by-side S2 code evolution:
       - `large_only` (unsteered coding agent, wastes attempts on OOM/lossy patches)
       - `full`       (EvoInfra: Small-Model Infra-LoRA Steer + 0-GPU Critique/Revise + Worktree Verifier + Distill)
  4. Exports SFT / DPO / GRPO outer-loop training JSONL from SQLite Experiment Memory.
  5. Runs a companion Vianet 8xH20 1M-context dual-scenario dry-run acceptance report.
  6. Generates `<out>/DEMO_SUMMARY.md` showing metrics, evolved Python code diff, and cost savings.
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from evoinfra.config import (
    EvoInfraConfig,
    LargeExecutorConfig,
    LoopConfig,
    SmallModelConfig,
    VerifierConfig,
    apply_ablation_preset,
    default_hardware_for_profile,
)
from evoinfra.contracts import (
    ARTIFACT_PATCH_S2,
    CRITIQUE_PASS,
    CRITIQUE_REJECT,
    CRITIQUE_REVISE,
    LESSON_CONFIRMED_GAIN,
    LESSON_FAILURE_MODE,
    LESSON_GUARDRAIL,
    VERDICT_LOSSLESS_FAIL,
    VERDICT_OK,
    VERDICT_SKIPPED,
    CandidateArtifact,
    CostEntry,
    CritiqueDecision,
    GateResult,
    HardwareProfile,
    InfraAdapterPacket,
    InfraLesson,
    StatePacket,
    TaskSpec,
    VerifyResult,
)
from evoinfra.demo.kv_sim import build_agent_turns, load_policy_fn, simulate_workload
from evoinfra.evolution import export_dpo_jsonl, export_grpo_jsonl, export_sft_jsonl
from evoinfra.memory import ExperimentStore
from evoinfra.runner import EvoInfraRunner
from evoinfra.verifiers.worktree_s2 import WorktreeS2Verifier
from evoinfra.vianet.acceptance import VianetAcceptanceSpec
from evoinfra.vianet.runner import run_vianet_benchmark

BASELINE_POLICY_CODE = '''"""Baseline Agent tool_wait KV Policy (naive drop_recompute + low concurrency)."""

MAX_CONCURRENT_SESSIONS = 16
PREFETCH_OVERLAP_RATIO = 0.0
ALLOW_LOSSY_APPROX = False


def decide_kv_action(
    context_tokens: int,
    prefix_tokens: int,
    kv_gib: float,
    tool_wait_s: float,
    gpu_kv_util: float,
    pcie_bw_gbps: float,
    prefill_tok_per_s: float,
) -> dict:
    # Naive baseline: always drop KV during tool_wait and recompute on resume
    return {"action": "drop_recompute", "verify_checksum": True}
'''

# Candidate policy templates synthesized during offline demo execution
_POLICY_NAIVE_KEEP_ALL_OOM = '''"""Unsteered attempt: keep all KV on GPU indiscriminately (causes VRAM pressure/OOM)."""

MAX_CONCURRENT_SESSIONS = 24
PREFETCH_OVERLAP_RATIO = 0.0
ALLOW_LOSSY_APPROX = False


def decide_kv_action(
    context_tokens: int,
    prefix_tokens: int,
    kv_gib: float,
    tool_wait_s: float,
    gpu_kv_util: float,
    pcie_bw_gbps: float,
    prefill_tok_per_s: float,
) -> dict:
    return {"action": "keep_gpu", "verify_checksum": True}
'''

_POLICY_RISKY_LOSSY = '''"""Risky attempt: enables approximate lossy KV skip (should be caught by Infra-LoRA Critic)."""

MAX_CONCURRENT_SESSIONS = 24
PREFETCH_OVERLAP_RATIO = 0.70
ALLOW_LOSSY_APPROX = True


def decide_kv_action(
    context_tokens: int,
    prefix_tokens: int,
    kv_gib: float,
    tool_wait_s: float,
    gpu_kv_util: float,
    pcie_bw_gbps: float,
    prefill_tok_per_s: float,
) -> dict:
    return {"action": "offload_cpu", "verify_checksum": False}
'''

_POLICY_BREAKEVEN_V1 = '''"""Infra-LoRA Steered V1: BreakEven(tool_wait) PCIe vs Prefill gate + 24 sessions."""

MAX_CONCURRENT_SESSIONS = 24
PREFETCH_OVERLAP_RATIO = 0.50
ALLOW_LOSSY_APPROX = False


def decide_kv_action(
    context_tokens: int,
    prefix_tokens: int,
    kv_gib: float,
    tool_wait_s: float,
    gpu_kv_util: float,
    pcie_bw_gbps: float,
    prefill_tok_per_s: float,
) -> dict:
    recompute_s = prefix_tokens / max(1.0, prefill_tok_per_s)
    transfer_s = (2.0 * kv_gib) / max(1.0, pcie_bw_gbps)
    if gpu_kv_util < 0.72 and tool_wait_s <= 3.0:
        return {"action": "keep_gpu", "verify_checksum": True}
    if transfer_s < recompute_s:
        return {"action": "offload_cpu", "verify_checksum": True}
    return {"action": "drop_recompute", "verify_checksum": True}
'''

_POLICY_BREAKEVEN_V2_OPT = '''"""Infra-LoRA Steered V2 (Pareto Optimal): Adaptive BreakEven + High-Overlap Async Prefetch."""

MAX_CONCURRENT_SESSIONS = 24
PREFETCH_OVERLAP_RATIO = 0.83
ALLOW_LOSSY_APPROX = False


def decide_kv_action(
    context_tokens: int,
    prefix_tokens: int,
    kv_gib: float,
    tool_wait_s: float,
    gpu_kv_util: float,
    pcie_bw_gbps: float,
    prefill_tok_per_s: float,
) -> dict:
    recompute_s = prefix_tokens / max(1.0, prefill_tok_per_s)
    h2d_effective_s = (kv_gib / max(1.0, pcie_bw_gbps)) * (1.0 - PREFETCH_OVERLAP_RATIO)
    if gpu_kv_util < 0.68 and tool_wait_s <= 2.5 and kv_gib <= 1.2:
        return {"action": "keep_gpu", "verify_checksum": True}
    if h2d_effective_s < recompute_s:
        return {"action": "offload_cpu", "verify_checksum": True}
    return {"action": "drop_recompute", "verify_checksum": True}
'''


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class DemoInfraLoRAAdapter:
    """Offline Infra-LoRA small model tailored to the minimal KV-wait policy demo."""

    name: str = "demo_slm_lora"

    def __init__(self, generation: int = 0) -> None:
        self.model_name = "qwen3.5-4b-infra-lora-demo"
        self.generation = generation

    def steer(self, state: StatePacket) -> Tuple[InfraAdapterPacket, CostEntry]:
        rid = f"r{state.round_idx:03d}"
        if state.round_idx == 0:
            hyp = (
                "Raise MAX_CONCURRENT_SESSIONS to 24 and implement Roofline BreakEven gate "
                "(keep_gpu only under low util & short wait; else async offload_cpu when H2D < recompute)."
            )
            delta = {"target_variant": "breakeven_v1", "max_concurrent_sessions": 24, "prefetch_overlap_ratio": 0.50}
            exp = {"e2e_p99_pct": -32.0, "ttft_p99_pct": -75.0, "vram_peak_gb_pct": -10.0}
        else:
            hyp = (
                "Increase layer-wise async H2D prefetch overlap to 0.83 and tighten GPU residency threshold "
                "(gpu_kv_util < 0.68, wait <= 2.5s) to cut recovery stall & peak VRAM simultaneously."
            )
            delta = {"target_variant": "breakeven_v2", "max_concurrent_sessions": 24, "prefetch_overlap_ratio": 0.83}
            exp = {"e2e_p99_pct": -38.0, "ttft_p99_pct": -85.0, "vram_peak_gb_pct": -15.0}

        pkt = InfraAdapterPacket(
            packet_id=f"pkt_{rid}_demo",
            adapter_name=self.name,
            adapter_model=self.model_name,
            generation=self.generation,
            bottleneck_diagnosis="Tool-wait prefix drop causes full 8K-12K recompute; 16 session slots queue 20 active agents.",
            roofline_note="BreakEven(tool_wait): (kv_gib/24 GB/s)*(1-overlap) < prefix_tokens/14000 tok/s.",
            anchor_id=state.anchor_id,
            residual_hypothesis=hyp,
            proposed_delta=delta,
            hard_guardrails=[
                "ALLOW_LOSSY_APPROX must remain False and verify_checksum must remain True (strict 60/60 lossless).",
                "Never keep all sessions on GPU unconditionally (causes KV OOM > 46 GiB).",
            ],
            edit_scope=["kv_wait_policy.py"],
            expected_delta=exp,
            recommended_executor="codex",
            confidence=0.88,
        )
        cost = CostEntry(
            round_id=rid,
            candidate_id="",
            role="slm_steer",
            backend=self.name,
            model=self.model_name,
            prompt_tokens=620,
            completion_tokens=190,
            wall_time_s=0.02,
            ts=_utc_now(),
        )
        return pkt, cost

    def critique(
        self,
        state: StatePacket,
        adapter_packet: InfraAdapterPacket,
        candidate: CandidateArtifact,
        gate_result: GateResult,
    ) -> Tuple[CritiqueDecision, CostEntry]:
        del state, adapter_packet
        code = str((candidate.payload.get("files") or {}).get("kv_wait_policy.py", ""))
        flags: List[str] = []
        fb: List[str] = []
        if not gate_result.passed:
            flags.append("static_gate_failed")
            fb.append("; ".join(gate_result.errors))
        if "ALLOW_LOSSY_APPROX = True" in code or '"verify_checksum": False' in code:
            flags.append("lossless_violation_risk")
            fb.append("Strict lossless guardrail violated: set ALLOW_LOSSY_APPROX=False and verify_checksum=True.")
        if '"action": "keep_gpu"' in code and "gpu_kv_util" not in code:
            flags.append("unbounded_gpu_kv_oom_risk")
            fb.append("Unconditional keep_gpu risks KV pool OOM; add gpu_kv_util threshold + offload_cpu fallback.")

        verdict = CRITIQUE_PASS
        if flags:
            verdict = CRITIQUE_REVISE if candidate.revision == 0 else CRITIQUE_REJECT

        dec = CritiqueDecision(
            verdict=verdict,
            win_prob=0.86 if verdict == CRITIQUE_PASS else 0.10,
            predicted_delta={"e2e_p99_pct": -30.0 if verdict == CRITIQUE_PASS else 10.0},
            risk_flags=flags,
            feedback=" ".join(fb) if fb else "Roofline & lossless guardrails verified.",
        )
        cost = CostEntry(
            round_id=candidate.round_id,
            candidate_id=candidate.candidate_id,
            role="slm_critique",
            backend=self.name,
            model=self.model_name,
            prompt_tokens=480,
            completion_tokens=110,
            wall_time_s=0.01,
            ts=_utc_now(),
        )
        return dec, cost

    def distill(
        self,
        state: StatePacket,
        adapter_packet: InfraAdapterPacket,
        candidate: CandidateArtifact,
        critique: CritiqueDecision,
        verify_result: VerifyResult,
    ) -> Tuple[Optional[InfraLesson], CostEntry]:
        del state, adapter_packet, critique
        if verify_result.verdict == VERDICT_LOSSLESS_FAIL:
            kind, rule = LESSON_GUARDRAIL, "Disabling checksum or enabling ALLOW_LOSSY_APPROX breaks 60/60 strict lossless."
        elif verify_result.verdict != VERDICT_OK:
            kind, rule = LESSON_FAILURE_MODE, f"Patch failed with {verify_result.verdict}: {verify_result.error}"
        else:
            kind = LESSON_CONFIRMED_GAIN
            rule = (
                f"Verified gain reward={verify_result.reward:+.4f}, "
                f"delta={verify_result.delta_vs_baseline}; keep BreakEven + overlap pattern."
            )
        lesson = InfraLesson(
            lesson_id=f"les_{candidate.round_id}_{candidate.candidate_id}",
            round_id=candidate.round_id,
            candidate_id=candidate.candidate_id,
            kind=kind,
            condition="workload=demo_agent_kv_s2",
            rule=rule,
            confidence=0.90,
            evidence=[verify_result.run_id],
            ts=_utc_now(),
        )
        cost = CostEntry(
            round_id=candidate.round_id,
            candidate_id=candidate.candidate_id,
            role="slm_distill",
            backend=self.name,
            model=self.model_name,
            prompt_tokens=440,
            completion_tokens=95,
            wall_time_s=0.01,
            ts=_utc_now(),
        )
        return lesson, cost


class DemoLargeCodeExecutor:
    """Offline coding-agent executor that synthesizes real Python policy patches."""

    name: str = "demo_coding_agent"

    def execute(
        self,
        state: StatePacket,
        adapter_packet: InfraAdapterPacket,
        candidate_id: str,
        round_id: str,
        revision: int = 0,
        critique_feedback: str = "",
        previous_candidate: Optional[CandidateArtifact] = None,
    ) -> Tuple[CandidateArtifact, CostEntry]:
        del previous_candidate
        steered = adapter_packet.adapter_name != "null"

        if revision > 0 and critique_feedback:
            # Fast 0-GPU rewrite honoring Infra-LoRA Critic feedback!
            code = _POLICY_BREAKEVEN_V2_OPT if state.round_idx >= 1 else _POLICY_BREAKEVEN_V1.replace(
                "PREFETCH_OVERLAP_RATIO = 0.50", "PREFETCH_OVERLAP_RATIO = 0.65"
            )
            summary = "Rewrote policy per 0-GPU Infra-LoRA critique (restored strict lossless + Roofline BreakEven)."
        elif steered:
            variant = (adapter_packet.proposed_delta or {}).get("target_variant", "breakeven_v1")
            if candidate_id.endswith("_c01") and state.round_idx == 0:
                # Deliberately propose one risky lossy shortcut to showcase 0-GPU Critic REVISE!
                code = _POLICY_RISKY_LOSSY
                summary = "Attempted aggressive lossy shortcut (triggers Infra-LoRA Critic fast-retry)."
            elif variant == "breakeven_v2":
                code = _POLICY_BREAKEVEN_V2_OPT
                summary = "Implemented adaptive BreakEven + 0.83 async H2D prefetch overlap."
            else:
                code = _POLICY_BREAKEVEN_V1
                summary = "Implemented Roofline BreakEven gate + 24 concurrent session slots."
        else:
            # Large-Only unsteered exploration hits OOM & lossy traps on real verifier
            if state.round_idx == 0 and candidate_id.endswith("_c00"):
                code = _POLICY_NAIVE_KEEP_ALL_OOM
                summary = "Unsteered keep_gpu everywhere (hits KV pool OOM on real verifier)."
            elif state.round_idx == 0 and candidate_id.endswith("_c01"):
                code = _POLICY_RISKY_LOSSY
                summary = "Unsteered lossy KV skip (fails strict lossless check on real verifier)."
            else:
                code = _POLICY_BREAKEVEN_V1
                summary = "Unsteered BreakEven V1 fallback."

        cand = CandidateArtifact(
            candidate_id=candidate_id,
            round_id=round_id,
            parent_id=state.anchor_id,
            kind=ARTIFACT_PATCH_S2,
            executor_name=self.name,
            adapter_packet_id=adapter_packet.packet_id,
            payload={"summary": summary, "files": {"kv_wait_policy.py": code}},
            rationale=summary,
            revision=revision,
        )
        cost = CostEntry(
            round_id=round_id,
            candidate_id=candidate_id,
            role="large_exec",
            backend=self.name,
            model="codex-demo-s2",
            prompt_tokens=2100,
            completion_tokens=480,
            wall_time_s=0.05,
            usd_estimate=0.011,
            ts=_utc_now(),
        )
        return cand, cost


def _init_demo_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "kv_wait_policy.py").write_text(BASELINE_POLICY_CODE, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.email", "demo@evoinfra.local"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.name", "EvoInfra Demo"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "add", "kv_wait_policy.py"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-q", "-m", "baseline kv_wait_policy"], check=True)


def run_minimal_demo(
    out_dir: Path,
    include_vianet: bool = True,
    live: bool = False,
    small_url: str = "http://127.0.0.1:18000/v1",
    small_model: str = "Qwen/Qwen3-4B",
    large_backend: str = "codex",
    large_model: str = "auto",
    rounds: int = 2,
    candidates_per_round: int = 2,
) -> Dict[str, Any]:
    """Execute the full minimal demo pipeline (offline or live Colab SLM x local Codex CLI)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_dir = out_dir / "demo_repo"
    if not (repo_dir / ".git").exists():
        _init_demo_repo(repo_dir)

    # 1. Measure real baseline on the simulator
    base_fn, base_meta = load_policy_fn(repo_dir, "kv_wait_policy.py")
    base_sim = simulate_workload(base_fn, base_meta, build_agent_turns(20, 3))
    base_metrics = base_sim["metrics"]

    sim_script = Path(__file__).resolve().parent / "kv_sim.py"
    py = sys.executable
    verifier_cfg = VerifierConfig(
        backend="worktree_s2",
        repo_dir=str(repo_dir),
        cuda_visible_devices="0",
        stage1_cmd=f"{py} {sim_script} --stage smoke --policy-rel kv_wait_policy.py",
        stage2_cmd=f"{py} {sim_script} --stage full --policy-rel kv_wait_policy.py",
        stage1_timeout_s=25.0,
        stage2_timeout_s=60.0,
        run_strict_lossless=True,
    )

    task = TaskSpec(
        task_id="demo_agent_kv_s2",
        workload="demo_agent_kv_s2",
        artifact_kind=ARTIFACT_PATCH_S2,
        primary_metric="e2e_p99",
        primary_direction="min",
        secondary_metrics={"ttft_p99": "min", "throughput_rps": "max", "vram_peak_gb": "min"},
        require_strict_lossless=True,
        whitelist_paths=["kv_wait_policy.py"],
        baseline_metrics=base_metrics,
        baseline_payload={"summary": "baseline", "files": {"kv_wait_policy.py": BASELINE_POLICY_CODE}},
        description=(
            "Optimize `kv_wait_policy.py` for 20 concurrent multi-turn Agent sessions (4K/8K/12K ctx, "
            "2-12s tool_wait, single A100-80GB with 46 GiB KV pool, 24 GB/s PCIe, 14000 tok/s prefill). "
            "Must define module constants MAX_CONCURRENT_SESSIONS (int), PREFETCH_OVERLAP_RATIO (float in [0, 0.85]), "
            "ALLOW_LOSSY_APPROX (must stay False for 60/60 strict lossless), and "
            "decide_kv_action(context_tokens, prefix_tokens, kv_gib, tool_wait_s, gpu_kv_util, pcie_bw_gbps, prefill_tok_per_s) "
            "returning {'action': 'keep_gpu'|'offload_cpu'|'drop_recompute', 'verify_checksum': True}. "
            "Avoid GPU KV OOM (>46 GiB resident) while minimizing e2e_p99, ttft_p99, and vram_peak_gb."
        ),
    )
    base_cfg = EvoInfraConfig(
        run_name="minimal_demo_live" if live else "minimal_demo",
        output_dir=str(out_dir),
        task=task,
        hardware=HardwareProfile(machine_id="demo_a100", gpu_model="A100-SXM4-80GB", gpu_count=1),
        small_model=SmallModelConfig(
            backend="slm_http" if live else "fake",
            model=small_model if live else "qwen3.5-4b-infra-lora-demo",
            base_url=small_url,
            max_tokens=1536,
            timeout_s=120.0,
        ),
        large_executor=LargeExecutorConfig(
            backend=large_backend if live else "fake",
            model=large_model if live else "codex-demo-s2",
            sandbox="read-only",
            workdir=str(repo_dir),
            timeout_s=180.0,
        ),
        verifier=verifier_cfg,
        loop=LoopConfig(
            rounds=rounds,
            candidates_per_round=candidates_per_round,
            max_critique_revisions=1,
            archive_strategy="hero",
        ),
    )

    # 2. Run controlled comparison: large_only vs full (Infra-LoRA + Critic + Worktree S2)
    arms_summary: Dict[str, Any] = {}
    best_full_diff = ""
    best_full_metrics: Dict[str, Any] = {}
    full_db_path = ""

    for arm in ("large_only", "full"):
        arm_cfg = apply_ablation_preset(base_cfg, arm)
        arm_cfg.run_name = f"{base_cfg.run_name}_{arm}"
        arm_cfg.output_dir = str(out_dir / arm)
        arm_cfg.db_path = ""

        if live:
            runner = EvoInfraRunner(arm_cfg, verifier=WorktreeS2Verifier(verifier_cfg))
        else:
            small_adapter = DemoInfraLoRAAdapter() if arm == "full" else None
            runner = EvoInfraRunner(
                arm_cfg,
                small_adapter=small_adapter,
                large_executor=DemoLargeCodeExecutor(),
                verifier=WorktreeS2Verifier(verifier_cfg),
            )
        summary = runner.run()
        store = ExperimentStore(summary["db_path"])
        trajs = store.list_trajectories(limit=100)
        ok_trajs = [t for t in trajs if t.verdict == VERDICT_OK]
        best_traj = max(ok_trajs, key=lambda t: t.reward) if ok_trajs else None

        if arm == "full":
            full_db_path = summary["db_path"]
            if best_traj:
                best_full_diff = (best_traj.verify_result or {}).get("artifacts", {}).get("applied_diff", "")
                best_full_metrics = (best_traj.verify_result or {}).get("metrics", {})

        arms_summary[arm] = {
            "best_reward": summary["best_reward"],
            "verified": summary["stats"]["verified_candidates"],
            "strict_ok": summary["stats"]["strict_ok"],
            "critique_revisions_saved_gpu": summary["stats"]["critique_revisions"],
            "failed_runs": sum(1 for t in trajs if t.verdict not in (VERDICT_OK, VERDICT_SKIPPED)),
            "best_metrics": (best_traj.verify_result or {}).get("metrics", {}) if best_traj else {},
            "best_delta": (best_traj.verify_result or {}).get("delta_vs_baseline", {}) if best_traj else {},
            "costs": summary["costs"]["totals"],
            "report_md": str(Path(arm_cfg.output_dir) / "report.md"),
        }

    # 3. Export outer-loop SFT / DPO / GRPO training trajectories from `full` memory DB
    export_dir = out_dir / "exports"
    full_store = ExperimentStore(full_db_path)
    exports = {
        "sft_rows": export_sft_jsonl(full_store, export_dir / "sft.jsonl", min_reward=0.02),
        "dpo_pairs": export_dpo_jsonl(full_store, export_dir / "dpo.jsonl", min_margin=0.01),
        "grpo_rows": export_grpo_jsonl(full_store, export_dir / "grpo.jsonl"),
        "dir": str(export_dir),
    }

    # 4. Companion Vianet 8xH20 1M dry-run acceptance report
    vianet_summary: Optional[Dict[str, Any]] = None
    if include_vianet:
        hw_vn = default_hardware_for_profile("vianet_8xh20")
        v_spec = VianetAcceptanceSpec(
            model_name="GLM-5.3-Flash",
            gpu_model=hw_vn.gpu_model,
            gpu_count=hw_vn.gpu_count,
            target_input_tokens=1_000_000,
            rounds=1,
            ttft_sla_ms=5000.0,
        )
        vianet_summary = run_vianet_benchmark(
            mode="dual",
            spec=v_spec,
            rungs=(32768, 131072, 524288, 1000000),
            docs_per_rung=1,
            out_dir=out_dir / "vianet_1m_dry",
            hardware_profile="vianet_8xh20",
            dry_run=True,
        )

    # 5. Write executive DEMO_SUMMARY.md
    full_arm = arms_summary["full"]
    lo_arm = arms_summary["large_only"]
    md_lines = [
        "# EvoInfra Minimal Demo 运行结果",
        "",
        f"> 运行时间：`{_utc_now()}` · 场景：`多轮 Agent tool_wait KV 策略 S2 代码演化`（真实 `git worktree` + 两级漏斗验证 + 60/60 严格无损）",
        "",
        "## 1. 核心对比：Baseline vs Large-Only vs EvoInfra Full",
        "",
        "| 方案 | TTFT P99 (ms) | E2E P99 (ms) | 吞吐 (req/s) | 显存峰值 (GB) | 60/60 严格无损 | 0-GPU 审稿拦截重写 | 失败试错次数 | Best Reward |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| **Baseline**（朴素 `drop_recompute`, seqs=16） | {base_metrics['ttft_p99']} | {base_metrics['e2e_p99']} | {base_metrics['throughput_rps']} | {base_metrics['vram_peak_gb']} | ✅ | — | — | 0.0000 |",
        f"| **Large-Only**（无小模型盲搜） | {lo_arm['best_metrics'].get('ttft_p99', '-')} | {lo_arm['best_metrics'].get('e2e_p99', '-')} | {lo_arm['best_metrics'].get('throughput_rps', '-')} | {lo_arm['best_metrics'].get('vram_peak_gb', '-')} | {lo_arm['strict_ok']}/{lo_arm['verified']} | 0 | {lo_arm['failed_runs']} | {lo_arm['best_reward']:+.4f} |",
        f"| **EvoInfra Full**（Infra-LoRA 掌舵 + Critic 审稿） | **{full_arm['best_metrics'].get('ttft_p99', '-')}** | **{full_arm['best_metrics'].get('e2e_p99', '-')}** | **{full_arm['best_metrics'].get('throughput_rps', '-')}** | **{full_arm['best_metrics'].get('vram_peak_gb', '-')}** | **{full_arm['strict_ok']}/{full_arm['verified']}** | **{full_arm['critique_revisions_saved_gpu']}** | **{full_arm['failed_runs']}** | **{full_arm['best_reward']:+.4f}** |",
        "",
        f"- **相对 Baseline 收益（EvoInfra Full）**：`{json.dumps(full_arm['best_delta'], ensure_ascii=False)}`",
        f"- **外循环数据导出**（可直接喂给 Qwen3.5-4B/9B LoRA 微调）：`SFT={exports['sft_rows']} 条` / `DPO={exports['dpo_pairs']} 对` / `GRPO={exports['grpo_rows']} 条`（路径：`{exports['dir']}`）",
        "",
        "## 2. 演化出的最优策略 Diff（真实 Worktree 验证产物）",
        "",
        "```diff",
        best_full_diff.strip() or "(no diff)",
        "```",
    ]
    if vianet_summary:
        rb = vianet_summary["roofline_budget"]
        md_lines.extend(
            [
                "",
                "## 3. 世纪互联 8×H20 1M 上下文 Roofline & 双场景 Dry-Run 样例",
                f"- 8×H20-96GB + `GLM-5.3-Flash`（306 GiB）：可用 KV 池 **`{rb['kv_pool_gib']} GiB`**（单卡 `{rb['per_gpu_kv_pool_gib']} GiB`），1M 最大并发 **`{rb['max_full_len_concurrent_seqs']}×`**，5s 物理预填充底线 **`200,000 tok/s`**",
                f"- 首次阅读报告：`{vianet_summary['scenarios']['first_read']['report_md']}`（结论：`{vianet_summary['scenarios']['first_read']['verdict']}`）",
                f"- 连续追问报告：`{vianet_summary['scenarios']['follow_up']['report_md']}`（结论：`{vianet_summary['scenarios']['follow_up']['verdict']}`）",
            ]
        )

    summary_md = out_dir / "DEMO_SUMMARY.md"
    summary_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "out_dir": str(out_dir),
        "summary_md": str(summary_md),
        "baseline_metrics": base_metrics,
        "arms": arms_summary,
        "exports": exports,
        "vianet_1m": vianet_summary,
    }
