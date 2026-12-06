"""Core EvoInfra co-evolution loop runner (Steer -> Exec -> Gate/Critique/Revise -> Verify -> Distill)."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from evoinfra.adapters import make_infra_adapter
from evoinfra.artifacts import make_artifact_adapter
from evoinfra.config import EvoInfraConfig
from evoinfra.contracts import (
    CRITIQUE_PASS,
    CRITIQUE_REJECT,
    CRITIQUE_REVISE,
    VERDICT_CRITIQUE_REJECT,
    VERDICT_EXEC_FAIL,
    VERDICT_OK,
    VERDICT_SKIPPED,
    VERDICT_STATIC_FAIL,
    ArchiveProtocol,
    ArtifactAdapterProtocol,
    CandidateArtifact,
    CritiqueDecision,
    InfraAdapterPacket,
    InfraAdapterProtocol,
    LargeExecutorProtocol,
    StatePacket,
    TrajectoryRecord,
    VerifierProtocol,
    VerifyResult,
)
from evoinfra.executors import make_large_executor
from evoinfra.memory import ExperimentStore, make_archive
from evoinfra.memory.experience import build_contrastive_experience, diff_tunables, profile_payload
from evoinfra.verifiers import make_verifier
from evoinfra.viz import render_run_dashboard


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class EvoInfraRunner:
    """Executes the Small-Model Infra-LoRA x Large Coding Agent co-evolution loop."""

    def __init__(
        self,
        cfg: EvoInfraConfig,
        artifact_adapter: Optional[ArtifactAdapterProtocol] = None,
        small_adapter: Optional[InfraAdapterProtocol] = None,
        large_executor: Optional[LargeExecutorProtocol] = None,
        verifier: Optional[VerifierProtocol] = None,
        store: Optional[ExperimentStore] = None,
        archive: Optional[ArchiveProtocol] = None,
    ) -> None:
        self.cfg = cfg
        self.out_dir = Path(cfg.output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.store = store or ExperimentStore(cfg.resolve_db_path())
        self.artifact_adapter = artifact_adapter or make_artifact_adapter(cfg.task.artifact_kind)
        self.small_adapter = small_adapter or make_infra_adapter(cfg.small_model)
        self.large_executor = large_executor or make_large_executor(cfg.large_executor)
        self.verifier = verifier or make_verifier(cfg.verifier, server=cfg.server)
        base_payload = self.artifact_adapter.baseline_payload(cfg.task)
        self.archive = archive or make_archive(cfg.loop.archive_strategy, cfg.task, base_payload)

        # Hydrate archive from existing DB for resume support
        for rec in self.store.list_trajectories(workload=cfg.task.workload, limit=10000):
            self.archive.add(rec)

    def _build_state(
        self,
        round_idx: int,
        elapsed_s: float,
        slot_idx: int = 0,
    ) -> StatePacket:
        anchor_id, anchor_payload, anchor_metrics = self.archive.select_anchor(round_idx)
        costs = self.store.cost_summary()["totals"]
        recent_runs: List[Dict[str, Any]] = []
        lessons: List[Dict[str, Any]] = []
        guardrails: List[str] = []
        experience: Dict[str, Any] = {}

        base_payload = self.artifact_adapter.baseline_payload(self.cfg.task)
        anchor_profile = profile_payload(anchor_payload, self.cfg.task.artifact_kind)
        anchor_diff = diff_tunables(anchor_payload, base_payload, self.cfg.task.artifact_kind)

        if self.cfg.loop.include_memory_in_state:
            all_trajs = self.store.list_trajectories(workload=self.cfg.task.workload, limit=200)
            for rec in all_trajs[-8:]:
                recent_runs.append(
                    {
                        "candidate_id": rec.candidate.get("candidate_id"),
                        "payload": rec.candidate.get("payload"),
                        "verdict": rec.verdict,
                        "reward": rec.reward,
                        "delta_vs_baseline": (rec.verify_result or {}).get("delta_vs_baseline", {}),
                    }
                )
            lessons = [l.to_dict() for l in self.store.list_lessons(limit=10)]
            guardrails = self.store.hard_guardrails()
            experience = build_contrastive_experience(all_trajs, self.cfg.task)
            experience["anchor_profile"] = anchor_profile
            experience["anchor_diff_vs_baseline"] = anchor_diff
            if slot_idx == 0:
                experience["candidate_slot_directive"] = (
                    "Slot 0 (Exploit / Primary Bottleneck Fix): Attack the highest-weight primary-metric bottleneck "
                    "and check all unchanged_baseline_tunables while keeping VRAM controlled."
                )
            else:
                experience["candidate_slot_directive"] = (
                    f"Slot {slot_idx} (Explore / Pareto Recombine): Explore a genuinely DIFFERENT mechanism or "
                    "recombine the best latency and best VRAM traits seen so far; do NOT duplicate Slot 0."
                )

        return StatePacket(
            round_idx=round_idx,
            generation=self.cfg.small_model.generation,
            task=self.cfg.task.to_dict(),
            hardware=self.cfg.hardware.to_dict(),
            anchor_id=anchor_id,
            anchor_payload=anchor_payload,
            stage=self.cfg.stage,
            anchor_metrics=anchor_metrics,
            recent_runs=recent_runs,
            pareto_frontier=self.archive.frontier(limit=5) if self.cfg.loop.include_memory_in_state else [],
            active_lessons=lessons,
            hard_guardrails=guardrails,
            remaining_budget={
                "wall_min_left": round(max(0.0, self.cfg.loop.max_wall_minutes - elapsed_s / 60.0), 2),
                "gpu_min_left": round(max(0.0, self.cfg.loop.max_gpu_minutes - costs["gpu_seconds"] / 60.0), 2),
                "usd_left": round(max(0.0, self.cfg.loop.max_usd - costs["usd_estimate"]), 4),
            },
            experience=experience,
        )

    def _budget_exceeded(self, elapsed_s: float) -> Optional[str]:
        costs = self.store.cost_summary()["totals"]
        if elapsed_s / 60.0 >= self.cfg.loop.max_wall_minutes:
            return "wall_budget_exceeded"
        if costs["gpu_seconds"] / 60.0 >= self.cfg.loop.max_gpu_minutes:
            return "gpu_budget_exceeded"
        if costs["usd_estimate"] >= self.cfg.loop.max_usd:
            return "usd_budget_exceeded"
        return None

    def run(self) -> Dict[str, Any]:
        """Run the full inner co-evolution loop and emit summary.json + report.md."""
        self.cfg.save_json(self.out_dir / "config.json")
        t_start = time.monotonic()
        best_reward = 0.0
        stagnant_rounds = 0
        stop_reason = "completed_rounds"
        round_summaries: List[Dict[str, Any]] = []
        stats = {
            "total_candidates": 0,
            "verified_candidates": 0,
            "critique_revisions": 0,
            "critique_rejects": 0,
            "static_fails": 0,
            "duplicates_skipped": 0,
            "strict_ok": 0,
            "lessons_added": 0,
        }

        for r_idx in range(self.cfg.loop.rounds):
            elapsed = time.monotonic() - t_start
            budget_hit = self._budget_exceeded(elapsed)
            if budget_hit:
                stop_reason = budget_hit
                break

            round_id = f"r{r_idx:03d}"
            state = self._build_state(r_idx, elapsed, slot_idx=0)
            adapter_packet = InfraAdapterPacket(
                packet_id=f"pkt_{round_id}_disabled",
                adapter_name="null",
                adapter_model="none",
                generation=self.cfg.small_model.generation,
                anchor_id=state.anchor_id,
            )

            round_best = float("-inf")
            round_cands: List[Dict[str, Any]] = []

            for c_idx in range(self.cfg.loop.candidates_per_round):
                cand_id = f"{round_id}_c{c_idx:02d}"
                stats["total_candidates"] += 1

                # Refresh state per slot so later slots see earlier verified telemetry & lessons
                if c_idx > 0:
                    state = self._build_state(r_idx, time.monotonic() - t_start, slot_idx=c_idx)

                # Hook 1: Small Model STEER (per-slot diversified when steering is enabled)
                if self.cfg.small_model.enable_steer:
                    if c_idx == 0 or self.cfg.small_model.backend == "slm_http":
                        adapter_packet, steer_cost = self.small_adapter.steer(state)
                        self.store.insert_cost(steer_cost)
                else:
                    adapter_packet = InfraAdapterPacket(
                        packet_id=f"pkt_{round_id}_c{c_idx:02d}_disabled",
                        adapter_name="null",
                        adapter_model="none",
                        generation=self.cfg.small_model.generation,
                        anchor_id=state.anchor_id,
                    )

                # Large Executor synthesis + Hook 2 Critique 0-GPU fast-retry loop
                candidate: Optional[CandidateArtifact] = None
                gate_res = None
                critique = CritiqueDecision(verdict=CRITIQUE_PASS, win_prob=1.0)
                critique_feedback = ""

                for rev in range(self.cfg.loop.max_critique_revisions + 1):
                    candidate, exec_cost = self.large_executor.execute(
                        state=state,
                        adapter_packet=adapter_packet,
                        candidate_id=cand_id,
                        round_id=round_id,
                        revision=rev,
                        critique_feedback=critique_feedback,
                        previous_candidate=candidate,
                    )
                    candidate.canonical_key = self.artifact_adapter.canonical_key(candidate.payload)
                    self.store.insert_cost(exec_cost)

                    gate_res = self.artifact_adapter.static_gate(candidate, self.cfg.task, self.cfg.hardware)
                    if not candidate.payload and candidate.rationale.startswith(("codex_error:", "agy_error:")):
                        critique = CritiqueDecision(
                            verdict=CRITIQUE_REJECT,
                            win_prob=0.0,
                            risk_flags=["executor_transport_error"],
                            feedback=candidate.rationale,
                        )
                        break

                    if self.cfg.small_model.enable_critique:
                        critique, crit_cost = self.small_adapter.critique(state, adapter_packet, candidate, gate_res)
                        self.store.insert_cost(crit_cost)
                    else:
                        critique = CritiqueDecision(
                            verdict=CRITIQUE_PASS if gate_res.passed else CRITIQUE_REJECT,
                            win_prob=1.0 if gate_res.passed else 0.0,
                            feedback="" if gate_res.passed else "; ".join(gate_res.errors),
                        )

                    if critique.verdict == CRITIQUE_REVISE and rev < self.cfg.loop.max_critique_revisions:
                        stats["critique_revisions"] += 1
                        critique_feedback = critique.feedback
                        continue
                    break

                assert candidate is not None and gate_res is not None

                # Decide whether candidate reaches GPU verification
                exec_transport_error = (
                    not candidate.payload
                    and candidate.rationale.startswith(("codex_error:", "agy_error:"))
                )
                if exec_transport_error:
                    verify_res = VerifyResult(
                        run_id=f"exec_err_{cand_id}",
                        candidate_id=cand_id,
                        verdict=VERDICT_EXEC_FAIL,
                        reward=0.0,
                        error=candidate.rationale,
                    )
                elif not gate_res.passed:
                    stats["static_fails"] += 1
                    verify_res = VerifyResult(
                        run_id=f"skip_{cand_id}",
                        candidate_id=cand_id,
                        verdict=VERDICT_STATIC_FAIL,
                        reward=-0.5,
                        error="; ".join(gate_res.errors),
                    )
                elif critique.verdict == CRITIQUE_REJECT or (
                    critique.verdict == CRITIQUE_REVISE
                    and critique.win_prob < self.cfg.small_model.critique_min_win_prob
                ):
                    stats["critique_rejects"] += 1
                    verify_res = VerifyResult(
                        run_id=f"rej_{cand_id}",
                        candidate_id=cand_id,
                        verdict=VERDICT_CRITIQUE_REJECT,
                        reward=-0.25,
                        error=critique.feedback,
                    )
                elif self.cfg.loop.deduplicate_candidates and self.store.has_canonical_key(
                    self.cfg.task.workload, candidate.canonical_key
                ):
                    stats["duplicates_skipped"] += 1
                    verify_res = VerifyResult(
                        run_id=f"dup_{cand_id}",
                        candidate_id=cand_id,
                        verdict=VERDICT_SKIPPED,
                        reward=0.0,
                        error="duplicate_canonical_candidate",
                    )
                else:
                    verify_res, ver_cost = self.verifier.verify(candidate, self.cfg.task, self.cfg.hardware)
                    self.store.insert_cost(ver_cost)
                    stats["verified_candidates"] += 1
                    if verify_res.verdict == VERDICT_OK:
                        stats["strict_ok"] += 1

                # Hook 3: Small Model DISTILL (skip skipped duplicates and transient executor CLI errors)
                lesson = None
                if (
                    self.cfg.small_model.enable_distill
                    and verify_res.verdict not in (VERDICT_SKIPPED,)
                    and not exec_transport_error
                ):
                    lesson, dist_cost = self.small_adapter.distill(
                        state, adapter_packet, candidate, critique, verify_res
                    )
                    self.store.insert_cost(dist_cost)
                    if lesson is not None:
                        self.store.insert_lesson(lesson)
                        stats["lessons_added"] += 1

                traj = TrajectoryRecord(
                    trajectory_id=f"traj_{self.cfg.run_name}_{cand_id}",
                    round_id=round_id,
                    generation=self.cfg.small_model.generation,
                    workload=self.cfg.task.workload,
                    artifact_kind=self.cfg.task.artifact_kind,
                    state_packet=state.to_dict(),
                    adapter_packet=adapter_packet.to_dict(),
                    candidate=candidate.to_dict(),
                    gate_result=gate_res.to_dict(),
                    critique=critique.to_dict(),
                    verify_result=verify_res.to_dict(),
                    stage=self.cfg.stage,
                    lesson=lesson.to_dict() if lesson else None,
                    reward=verify_res.reward,
                    verdict=verify_res.verdict,
                    ts=_utc_now(),
                )
                self.store.insert_trajectory(traj)
                self.archive.add(traj)

                if verify_res.verdict == VERDICT_OK:
                    round_best = max(round_best, verify_res.reward)
                round_cands.append(
                    {
                        "candidate_id": cand_id,
                        "revision": candidate.revision,
                        "verdict": verify_res.verdict,
                        "reward": verify_res.reward,
                        "delta": verify_res.delta_vs_baseline,
                    }
                )

            if round_best > best_reward + 0.005:
                stagnant_rounds = 0
            else:
                stagnant_rounds += 1
            if round_best > best_reward:
                best_reward = round_best

            round_summaries.append(
                {
                    "round_id": round_id,
                    "anchor_id": state.anchor_id,
                    "hypothesis": adapter_packet.residual_hypothesis,
                    "candidates": round_cands,
                }
            )
            if stagnant_rounds >= self.cfg.loop.patience_rounds:
                stop_reason = f"patience_reached_{self.cfg.loop.patience_rounds}"
                break

        frontier = self.archive.frontier(limit=5)
        costs = self.store.cost_summary()
        summary = {
            "run_name": self.cfg.run_name,
            "stage": self.cfg.stage,
            "workload": self.cfg.task.workload,
            "artifact_kind": self.cfg.task.artifact_kind,
            "server": self.cfg.server.name,
            "small_model": f"{self.cfg.small_model.backend}:{self.cfg.small_model.model}@gen{self.cfg.small_model.generation}",
            "large_executor": f"{self.cfg.large_executor.backend}:{self.cfg.large_executor.model}",
            "verifier": self.cfg.verifier.backend,
            "archive_strategy": self.cfg.loop.archive_strategy,
            "stop_reason": stop_reason,
            "best_reward": round(best_reward, 4),
            "stats": stats,
            "frontier": frontier,
            "costs": costs,
            "rounds": round_summaries,
            "db_path": str(self.store.db_path),
        }
        summary["dashboard"] = str(self.out_dir / "dashboard.html")
        (self.out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        self._render_markdown_report(summary)
        render_run_dashboard(summary, self.store, self.out_dir / "dashboard.html")
        return summary

    def _render_markdown_report(self, summary: Dict[str, Any]) -> None:
        lines = [
            f"# EvoInfra Run Report: `{summary['run_name']}`",
            "",
            f"- **Stage**: `{summary.get('stage', 'training_free')}` · **Server**: `{summary.get('server', 'local')}`",
            f"- **Workload**: `{summary['workload']}` (`{summary['artifact_kind']}`)",
            f"- **Small Model (Infra-LoRA)**: `{summary['small_model']}`",
            f"- **Large Executor**: `{summary['large_executor']}`",
            f"- **Verifier**: `{summary['verifier']}` · **Archive**: `{summary['archive_strategy']}`",
            f"- **Stop Reason**: `{summary['stop_reason']}` · **Best Reward**: `{summary['best_reward']}`",
            "",
            "## Funnel & Efficiency Stats",
            "",
            f"- Total proposed: **{summary['stats']['total_candidates']}**",
            f"- Critique 0-GPU fast retries: **{summary['stats']['critique_revisions']}**",
            f"- Pruned before GPU (critique reject / static fail / dup): "
            f"**{summary['stats']['critique_rejects']} / {summary['stats']['static_fails']} / {summary['stats']['duplicates_skipped']}**",
            f"- Hardware verified: **{summary['stats']['verified_candidates']}** (strict OK: **{summary['stats']['strict_ok']}**)",
            f"- Distilled InfraLessons: **{summary['stats']['lessons_added']}**",
            "",
            "## Cost Ledger",
            "",
            f"- Total tokens (in / out): `{summary['costs']['totals']['prompt_tokens']} / {summary['costs']['totals']['completion_tokens']}`",
            f"- Total GPU seconds: `{summary['costs']['totals']['gpu_seconds']} s` · Est. API USD: `${summary['costs']['totals']['usd_estimate']}`",
            "",
            "## Pareto Frontier",
            "",
            "| Candidate | Reward | Metrics |",
            "|---|---:|---|",
        ]
        for item in summary["frontier"]:
            lines.append(
                f"| `{item['id']}` | `{item.get('reward', 0.0):.4f}` | `{json.dumps(item.get('metrics', {}), ensure_ascii=False)}` |"
            )
        lines.append("")
        (self.out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
