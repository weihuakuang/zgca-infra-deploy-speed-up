"""Training-Free In-Context Infra-LoRA: AST/Knob Profiler & Contrastive Experience Retriever.

Provides zero-training, zero-GPU structural intelligence for Steer / Critique / Distill:
  1. Static AST constant & function profiler for S2 Python patches (and knob diff for S1)
     so the small model immediately sees which tunable constants changed vs stayed at baseline.
  2. Contrastive trajectory retrieval (best verified vs worst/failing trajectories + lessons),
     acting as Training-Free In-Context DPO.
  3. HERO cross-objective parent pair selection (best primary-metric parent x best secondary
     e.g. VRAM parent) to guide explicit Pareto recombination without weight fine-tuning.
"""
from __future__ import annotations

import ast
from typing import Any, Dict, List, Optional, Tuple

from evoinfra.contracts import ARTIFACT_PARAM_S1, VERDICT_OK, TaskSpec, TrajectoryRecord


def extract_python_tunables(source: str) -> Dict[str, Any]:
    """Parse top-level scalar constants and function signatures from a Python file."""
    constants: Dict[str, Any] = {}
    functions: List[str] = []
    if not source.strip():
        return {"constants": constants, "functions": functions}
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {"constants": constants, "functions": functions, "syntax_error": True}

    def _collect_assigns(nodes: List[ast.stmt], prefix: str = "") -> None:
        for node in nodes:
            if isinstance(node, ast.Assign):
                val = _safe_literal(node.value)
                if val is not None:
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and not tgt.id.startswith("_"):
                            constants[f"{prefix}{tgt.id}"] = val
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
                val = _safe_literal(node.value)
                if val is not None and not node.target.id.startswith("_"):
                    constants[f"{prefix}{node.target.id}"] = val
            elif isinstance(node, ast.FunctionDef):
                args = [a.arg for a in node.args.args]
                functions.append(f"{prefix}{node.name}({', '.join(args)})")
            elif isinstance(node, ast.ClassDef) and not prefix:
                _collect_assigns(node.body, prefix=f"{node.name}.")

    _collect_assigns(tree.body)
    return {"constants": constants, "functions": functions}


def _safe_literal(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, bool, str)):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        if isinstance(node.operand.value, (int, float)):
            return -node.operand.value
    return None


def profile_payload(payload: Dict[str, Any], artifact_kind: str) -> Dict[str, Any]:
    """Extract compact, interpretable structure from an S1 config or S2 Python patch."""
    if artifact_kind == ARTIFACT_PARAM_S1:
        return {"knobs": dict(payload or {})}

    files = (payload or {}).get("files") or {}
    file_profiles: Dict[str, Any] = {}
    all_constants: Dict[str, Any] = {}
    for path, content in files.items():
        if str(path).endswith(".py"):
            prof = extract_python_tunables(str(content))
            file_profiles[path] = prof
            for k, v in (prof.get("constants") or {}).items():
                all_constants[f"{path}:{k}"] = v
    return {
        "summary": str((payload or {}).get("summary", "")),
        "files": file_profiles,
        "tunable_constants": all_constants,
    }


def diff_tunables(
    candidate_payload: Dict[str, Any],
    baseline_payload: Dict[str, Any],
    artifact_kind: str,
) -> Dict[str, Any]:
    """Highlight which tunable knobs/constants changed vs stayed untouched at baseline."""
    base_prof = profile_payload(baseline_payload, artifact_kind)
    cand_prof = profile_payload(candidate_payload, artifact_kind)

    key = "knobs" if artifact_kind == ARTIFACT_PARAM_S1 else "tunable_constants"
    bmap = base_prof.get(key) or {}
    cmap = cand_prof.get(key) or {}

    changed: Dict[str, Dict[str, Any]] = {}
    unchanged: Dict[str, Any] = {}
    added: Dict[str, Any] = {}

    for k, bv in bmap.items():
        if k in cmap and cmap[k] != bv:
            changed[k] = {"baseline": bv, "candidate": cmap[k]}
        elif k in cmap:
            unchanged[k] = bv
    for k, cv in cmap.items():
        if k not in bmap:
            added[k] = cv

    return {
        "changed_tunables": changed,
        "unchanged_baseline_tunables": unchanged,
        "added_tunables": added,
    }


def build_contrastive_experience(
    trajectories: List[TrajectoryRecord],
    task: TaskSpec,
    max_best: int = 2,
    max_contrast: int = 2,
) -> Dict[str, Any]:
    """Assemble training-free contrastive experience & HERO cross-objective parent pair."""
    verified = [t for t in trajectories if t.verdict == VERDICT_OK and (t.verify_result or {}).get("metrics")]
    failed = [t for t in trajectories if t.verdict not in (VERDICT_OK, "skipped")]

    def _compact(t: TrajectoryRecord) -> Dict[str, Any]:
        payload = (t.candidate or {}).get("payload") or {}
        diff_info = diff_tunables(payload, task.baseline_payload, task.artifact_kind)
        vr = t.verify_result or {}
        return {
            "candidate_id": (t.candidate or {}).get("candidate_id", t.trajectory_id),
            "verdict": t.verdict,
            "reward": round(float(t.reward), 4),
            "metrics": vr.get("metrics", {}),
            "delta_vs_baseline": vr.get("delta_vs_baseline", {}),
            "changed_tunables": diff_info["changed_tunables"],
            "unchanged_baseline_tunables": diff_info["unchanged_baseline_tunables"],
            "rationale": str((t.candidate or {}).get("rationale", ""))[:180],
            "error": str(vr.get("error", ""))[:160],
        }

    verified_sorted = sorted(verified, key=lambda t: t.reward, reverse=True)
    best_examples = [_compact(t) for t in verified_sorted[:max_best]]

    contrast_pool: List[TrajectoryRecord] = []
    if failed:
        contrast_pool.extend(failed[-max_contrast:])
    if len(verified_sorted) > max_best:
        contrast_pool.extend(verified_sorted[-max_contrast:])
    seen_ids = {x["candidate_id"] for x in best_examples}
    contrast_examples: List[Dict[str, Any]] = []
    for t in contrast_pool:
        cid = (t.candidate or {}).get("candidate_id", t.trajectory_id)
        if cid not in seen_ids:
            seen_ids.add(cid)
            contrast_examples.append(_compact(t))
        if len(contrast_examples) >= max_contrast:
            break

    # HERO cross-objective recombination pair: best on primary metric vs best on lowest-VRAM / secondary metric
    recombination_pair: Optional[Dict[str, Any]] = None
    if len(verified_sorted) >= 2 and task.secondary_metrics:
        p_metric, p_dir = task.primary_metric, task.primary_direction
        best_primary = min(
            verified_sorted,
            key=lambda t: float((t.verify_result or {}).get("metrics", {}).get(p_metric, 1e18))
            if p_dir == "min"
            else -float((t.verify_result or {}).get("metrics", {}).get(p_metric, -1e18)),
        )
        # Prefer VRAM secondary metric if present, else first secondary metric
        s_metric = "vram_peak_gb" if "vram_peak_gb" in task.secondary_metrics else next(iter(task.secondary_metrics))
        s_dir = task.secondary_metrics[s_metric]
        best_secondary = min(
            verified_sorted,
            key=lambda t: float((t.verify_result or {}).get("metrics", {}).get(s_metric, 1e18))
            if s_dir == "min"
            else -float((t.verify_result or {}).get("metrics", {}).get(s_metric, -1e18)),
        )
        if best_primary.trajectory_id != best_secondary.trajectory_id:
            recombination_pair = {
                "objective_A": f"{p_metric} ({p_dir})",
                "parent_A": _compact(best_primary),
                "objective_B": f"{s_metric} ({s_dir})",
                "parent_B": _compact(best_secondary),
                "goal": (
                    f"Combine parent_A's winning {p_metric} mechanism with parent_B's winning {s_metric} "
                    f"mechanism so the child strictly dominates both."
                ),
            }

    sec = task.secondary_metrics or {}
    sec_w = round(0.30 / len(sec), 3) if sec else 0.0
    reward_formula = {
        "primary": {task.primary_metric: {"direction": task.primary_direction, "weight": 0.70}},
        "secondary": {m: {"direction": d, "weight": sec_w} for m, d in sec.items()},
        "strict_lossless_penalty": -1.0 if task.require_strict_lossless else 0.0,
    }

    # Surface already-tried deltas to prevent duplicate proposals across rounds
    already_tried_deltas: List[Dict[str, Any]] = []
    seen_delta_sigs = set()
    for t in trajectories[-12:]:
        payload = (t.candidate or {}).get("payload") or {}
        d_info = diff_tunables(payload, task.baseline_payload, task.artifact_kind)
        changed = d_info.get("changed_tunables") or {}
        compact_delta = {k: v["candidate"] for k, v in changed.items()}
        sig = tuple(sorted((k, repr(v)) for k, v in compact_delta.items()))
        if compact_delta and sig not in seen_delta_sigs:
            seen_delta_sigs.add(sig)
            already_tried_deltas.append(
                {
                    "candidate_id": (t.candidate or {}).get("candidate_id", t.trajectory_id),
                    "delta": compact_delta,
                    "verdict": t.verdict,
                    "reward": round(float(t.reward), 4),
                }
            )

    # Identify untouched Pareto objective axes with remaining improvement headroom
    pareto_axis_gaps: List[Dict[str, Any]] = []
    base_metrics = task.baseline_metrics or {}
    if verified_sorted and base_metrics:
        top_metrics = (verified_sorted[0].verify_result or {}).get("metrics") or {}
        all_axes = [(task.primary_metric, task.primary_direction)] + list(sec.items())
        for m_name, m_dir in all_axes:
            bv = base_metrics.get(m_name)
            tv = top_metrics.get(m_name)
            if bv is None or tv is None:
                continue
            bv_f, tv_f = float(bv), float(tv)
            if abs(bv_f) < 1e-9:
                continue
            gain_pct = ((bv_f - tv_f) / abs(bv_f) * 100.0) if m_dir == "min" else ((tv_f - bv_f) / abs(bv_f) * 100.0)
            if gain_pct < 3.0:
                pareto_axis_gaps.append(
                    {
                        "metric": m_name,
                        "direction": m_dir,
                        "baseline": round(bv_f, 4),
                        "current_best": round(tv_f, 4),
                        "gain_pct": round(gain_pct, 2),
                        "note": (
                            f"Untapped Pareto axis: {m_name} ({m_dir}) improved only {gain_pct:+.1f}% vs baseline; "
                            f"target this axis alongside preserving primary-metric wins."
                        ),
                    }
                )

    return {
        "reward_formula": reward_formula,
        "best_verified": best_examples,
        "contrast_lower_or_failed": contrast_examples,
        "hero_recombination_pair": recombination_pair,
        "already_tried_deltas": already_tried_deltas,
        "pareto_axis_gaps": pareto_axis_gaps,
    }
