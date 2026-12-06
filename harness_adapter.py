"""Research Harness (`rh`) runner adapter for EvoDeploy Paper 1.

Supports all locked arms in `harness.json` under the Resource Parity Contract:
  - `mode=offline_sim` (default): deterministic local simulation using `FakeVerifier` /
    `WorktreeS2Verifier` for zero-GPU dry validation and CI verification.
  - `mode=live_54153`: dispatches real 54153 `2xA100-80GB` verification (GPU0 SLM billed
    for full run wall-clock, exclusive GPU1 concurrency=1) via `RemoteSSHVerifier`.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

_REPO_ROOT = str(Path(__file__).resolve().parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from research_harness import ArmRunnerAdapter, CellResult, EvalItem, RunContext

from evoinfra.config import (
    EvoInfraConfig,
    apply_ablation_preset,
    default_hardware_for_profile,
    default_server_54153,
    default_task_for_workload,
)
from evoinfra.contracts import ARTIFACT_PARAM_S1, ARTIFACT_PATCH_S2, VERDICT_OK
from evoinfra.metrics_pareto import (
    ParetoScalingSpec,
    compute_full_stack_usd,
    compute_pareto_hv,
)
from evoinfra.runner import EvoInfraRunner

SUPPORTED_ARMS = (
    "evodeploy-full",
    "evodeploy-guided-dsl",
    "evodeploy-chat-json-4b",
    "evodeploy-heuristic-only",
    "evodeploy-no-funnel",
    "evodeploy-no-critique",
    "evodeploy-s1-only",
    "evodeploy-s2-only",
    "openevolve-vanilla",
    "openevolve-deploy-matched",
    "codex-only",
    "evodeploy-uniform-subedit",
)


class EvoDeployRunnerAdapter(ArmRunnerAdapter):
    """Wraps `EvoInfraRunner` into the unified `rh` ArmRunnerAdapter interface."""

    def validate_arm(self, engine_arm: str) -> None:
        if engine_arm not in SUPPORTED_ARMS:
            raise ValueError(
                f"Unknown arm {engine_arm!r}; expected one of {SUPPORTED_ARMS}"
            )

    def _build_config(
        self,
        item: EvalItem,
        arm: str,
        ctx: RunContext,
        out_dir: Path,
    ) -> tuple[EvoInfraConfig, bool]:
        meta = item.payload or {}
        workload = str(meta.get("workload", "agent_tool"))
        artifact_kind = str(meta.get("artifact_kind", ARTIFACT_PARAM_S1))
        if arm == "evodeploy-s1-only":
            artifact_kind = ARTIFACT_PARAM_S1
        elif arm == "evodeploy-s2-only":
            artifact_kind = ARTIFACT_PATCH_S2

        mode = str(ctx.params.get("mode", "offline_sim"))
        rounds = int(ctx.params.get("rounds", 3))
        candidates = int(ctx.params.get("candidates_per_round", 2))

        task = default_task_for_workload(workload, artifact_kind)
        if artifact_kind == ARTIFACT_PATCH_S2:
            task.whitelist_paths = ["engine/middleware/*.py", "evoinfra/s2_targets/*.py"]

        hw = (
            default_hardware_for_profile("server_54153")
            if mode == "live_54153"
            else default_hardware_for_profile("local")
        )
        cfg = EvoInfraConfig(
            run_name=f"{ctx.protocol.study_id}_{arm}_{item.item_id}_s{ctx.seed}",
            output_dir=str(out_dir),
            task=task,
            hardware=hw,
            server=default_server_54153() if mode == "live_54153" else EvoInfraConfig().server,
        )
        cfg.loop.rounds = rounds
        cfg.loop.candidates_per_round = candidates
        cfg.loop.seed = int(ctx.seed)
        cfg.loop.archive_strategy = "hero"

        if mode == "live_54153":
            cfg.small_model.backend = "slm_http"
            cfg.small_model.base_url = str(
                ctx.params.get("slm_base_url", "http://127.0.0.1:18020/v1")
            )
            cfg.large_executor.backend = str(ctx.params.get("executor", "codex"))
            cfg.verifier.backend = "remote_ssh"
        else:
            cfg.small_model.backend = "fake"
            cfg.large_executor.backend = "fake"
            cfg.verifier.backend = "fake"

        uses_gpu0_slm = False
        if arm in ("evodeploy-full", "evodeploy-guided-dsl", "evodeploy-s1-only", "evodeploy-s2-only"):
            cfg = apply_ablation_preset(cfg, "full")
            cfg.small_model.use_guided_json = True
            uses_gpu0_slm = True
        elif arm == "evodeploy-chat-json-4b":
            cfg = apply_ablation_preset(cfg, "full")
            cfg.small_model.use_guided_json = False
            uses_gpu0_slm = True
        elif arm == "evodeploy-heuristic-only":
            cfg = apply_ablation_preset(cfg, "heuristic_ucb1")
            uses_gpu0_slm = False
        elif arm in ("evodeploy-no-funnel", "evodeploy-no-critique"):
            cfg = apply_ablation_preset(cfg, "no_critique")
            cfg.loop.max_critique_revisions = 0
            uses_gpu0_slm = True
        elif arm == "openevolve-vanilla":
            cfg = apply_ablation_preset(cfg, "large_rag")
            cfg.loop.archive_strategy = "pareto"
            uses_gpu0_slm = False
        elif arm == "openevolve-deploy-matched":
            cfg = apply_ablation_preset(cfg, "openevolve_matched")
            uses_gpu0_slm = False
        elif arm == "codex-only":
            cfg = apply_ablation_preset(cfg, "large_only")
            uses_gpu0_slm = False
        elif arm == "evodeploy-uniform-subedit":
            cfg = apply_ablation_preset(cfg, "uniform_subedit")
            uses_gpu0_slm = True

        return cfg, uses_gpu0_slm

    def run_item(self, item: EvalItem, arm: str, ctx: RunContext) -> CellResult:
        work_root = Path(ctx.params.get("artifacts_dir", "")) if ctx.params.get("artifacts_dir") else None
        if work_root is not None:
            out_dir = work_root / f"{arm}_{item.item_id}_s{ctx.seed}"
            out_dir.mkdir(parents=True, exist_ok=True)
            summary, ledger, hv, probes = self._execute_once(item, arm, ctx, out_dir)
        else:
            with tempfile.TemporaryDirectory(prefix="rh_evodeploy_") as td:
                summary, ledger, hv, probes = self._execute_once(item, arm, ctx, Path(td))

        costs = summary.get("costs", {}).get("totals", {})
        tokens = int(costs.get("prompt_tokens", 0)) + int(costs.get("completion_tokens", 0))
        return CellResult.simple(
            arm,
            float(hv),
            regime=item.regime,
            metric_name=ctx.protocol.primary_metric,
            answer=f"{arm}:{item.item_id}:best_reward={summary.get('best_reward', 0.0):.4f}",
            tokens=tokens,
            gpu_seconds=float(ledger["total_gpu_seconds"]),
            wall_s=float(costs.get("wall_time_s", 0.0)),
            probes=probes,
        )

    def _execute_once(
        self,
        item: EvalItem,
        arm: str,
        ctx: RunContext,
        out_dir: Path,
    ) -> tuple[Dict[str, Any], Dict[str, float], float, Dict[str, float]]:
        cfg, uses_gpu0_slm = self._build_config(item, arm, ctx, out_dir)
        runner = EvoInfraRunner(cfg)
        summary = runner.run()

        scaling = ParetoScalingSpec.from_baseline(cfg.task.baseline_metrics)
        records = [dict(cfg.task.baseline_metrics, strict_ok=True)]
        for rec in runner.store.list_trajectories(workload=cfg.task.workload, limit=500):
            vr = rec.verify_result or {}
            metrics = dict(vr.get("metrics") or {})
            if metrics:
                metrics["strict_ok"] = rec.verdict == VERDICT_OK
                records.append(metrics)

        hv = compute_pareto_hv(records, scaling)
        costs = summary.get("costs", {}).get("totals", {})
        by_role = summary.get("costs", {}).get("by_role", {})
        gpu1_s = float((by_role.get("verifier") or {}).get("gpu_seconds", 0.0))
        wall_s = float(costs.get("wall_time_s", 0.0))
        api_usd = float(costs.get("usd_estimate", 0.0))
        ledger = compute_full_stack_usd(
            api_usd=api_usd,
            gpu1_verify_seconds=gpu1_s,
            run_wall_seconds=wall_s,
            uses_gpu0_slm=uses_gpu0_slm,
        )

        stats = summary.get("stats", {})
        total_cands = max(1, int(stats.get("total_candidates", 0)))
        static_fails = int(stats.get("static_fails", 0))
        crit_revs = int(stats.get("critique_revisions", 0))
        crit_rejs = int(stats.get("critique_rejects", 0))
        pruned = crit_revs + crit_rejs + static_fails

        probes = {
            "pareto_hypervolume": float(hv),
            "best_reward": float(summary.get("best_reward", 0.0)),
            "dsl_valid_rate": round(1.0 - static_fails / total_cands, 4),
            "hallucinated_knob_rate": round(static_fails / total_cands, 4),
            "gpu_seconds_saved_ratio": round(min(1.0, pruned / max(1, total_cands + crit_revs)), 4),
            "false_reject_rate": 0.0,
            "strict_ok_count": float(stats.get("strict_ok", 0)),
            "total_usd": float(ledger["total_usd"]),
        }
        return summary, ledger, hv, probes
