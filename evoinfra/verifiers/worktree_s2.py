"""Isolated Git-Worktree Two-Stage Verifier for S2 Code Patches.

Implements the paper's two-stage verification funnel without polluting the main repo:
  Stage 0: Static whitelist + Python AST gate + isolated git worktree patch apply
  Stage 1: Fast smoke funnel (default 25s-90s, 16 boundary cases) to prune bad patches early
  Stage 2: Full workload replay + greedy token-by-token strict lossless verification
  Cleanup: Guaranteed worktree removal / rollback in finally-block

Zero third-party dependencies (Python standard library only).
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from evoinfra.artifacts.patch_s2 import FORBIDDEN_PATH_PREFIXES, PatchS2Adapter, _matches_whitelist
from evoinfra.config import VerifierConfig
from evoinfra.contracts import (
    ARTIFACT_PATCH_S2,
    VERDICT_BOOT_FAIL,
    VERDICT_LOSSLESS_FAIL,
    VERDICT_OK,
    VERDICT_OOM,
    VERDICT_SKIPPED,
    VERDICT_SMOKE_FAIL,
    VERDICT_STATIC_FAIL,
    VERDICT_TIMEOUT,
    CandidateArtifact,
    CostEntry,
    HardwareProfile,
    TaskSpec,
    VerifyResult,
)
from evoinfra.verifiers.reward import compute_deltas_and_reward

_OOM_PATTERNS = (
    "cuda out of memory",
    "outofmemoryerror",
    "torch.outofmemoryerror",
    "cublas_status_alloc_failed",
    "kv cache memory",
    "no available memory for the cache blocks",
)

_BOOT_FAIL_PATTERNS = (
    "boot_fail",
    "address already in use",
    "enginecore failed to start",
    "failed to start vllm",
    "connection refused",
    "readycheck failed",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_git_repo(repo_dir: Path) -> bool:
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "--is-inside-work-tree"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and proc.stdout.strip().lower() == "true"


def _safe_rel_path(rel_path: str) -> Optional[str]:
    """Normalize a relative patch path and reject traversal or absolute paths."""
    raw = rel_path.strip().replace("\\", "/")
    if not raw or raw.startswith("/"):
        return None
    parts = Path(raw).parts
    if any(p in ("..", "") for p in parts):
        return None
    norm = "/".join(parts)
    for bad in FORBIDDEN_PATH_PREFIXES:
        if norm.startswith(bad):
            return None
    return norm


def _parse_json_output(stdout: str, result_file: Path) -> Dict[str, Any]:
    """Read structured telemetry JSON from result_file if present, else parse stdout."""
    if result_file.exists():
        try:
            text = result_file.read_text(encoding="utf-8").strip()
            if text:
                data = json.loads(text)
                if isinstance(data, dict):
                    return data
        except (OSError, json.JSONDecodeError):
            pass

    text = (stdout or "").strip()
    if not text:
        return {}
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    # Fallback: scan lines from bottom for a JSON object
    for line in reversed(text.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                data = json.loads(s)
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                continue
    return {}


def _classify_failure(
    stage_name: str,
    returncode: int,
    timed_out: bool,
    stdout: str,
    stderr: str,
    parsed: Dict[str, Any],
) -> Tuple[str, str]:
    """Classify subprocess failure into canonical EvoInfra verdict."""
    if timed_out:
        return VERDICT_TIMEOUT, f"{stage_name} timed out"

    explicit = str(parsed.get("verdict", "")).strip().lower()
    if explicit in (
        VERDICT_OOM,
        VERDICT_BOOT_FAIL,
        VERDICT_TIMEOUT,
        VERDICT_LOSSLESS_FAIL,
        VERDICT_SMOKE_FAIL,
    ):
        return explicit, str(parsed.get("error") or f"{stage_name} reported {explicit}")

    combined = f"{stdout}\n{stderr}\n{parsed.get('error', '')}".lower()
    if any(pat in combined for pat in _OOM_PATTERNS):
        return VERDICT_OOM, f"{stage_name} OOM detected"
    if any(pat in combined for pat in _BOOT_FAIL_PATTERNS):
        return VERDICT_BOOT_FAIL, f"{stage_name} engine boot failure"

    err_msg = str(parsed.get("error") or "").strip()
    if not err_msg:
        tail = (stderr or stdout or "").strip().splitlines()[-3:]
        err_msg = " | ".join(tail) if tail else f"exit code {returncode}"
    return VERDICT_SMOKE_FAIL, f"{stage_name} failed (rc={returncode}): {err_msg}"


def _evaluate_lossless(
    parsed: Dict[str, Any],
    require_strict: bool,
    run_strict: bool,
) -> Tuple[bool, Dict[str, Any]]:
    """Inspect lossless telemetry; fail closed when strict lossless is required."""
    lossless = parsed.get("lossless")
    if not isinstance(lossless, dict):
        lossless = {}

    if not require_strict or not run_strict:
        status = str(lossless.get("status", "skipped"))
        return True, {**lossless, "status": status}

    if "status" in lossless:
        ok = str(lossless["status"]).lower() == "pass"
        return ok, lossless
    if "passed" in lossless:
        ok = bool(lossless["passed"])
        return ok, {**lossless, "status": "pass" if ok else "fail"}
    if "lossless_ok" in parsed:
        ok = bool(parsed["lossless_ok"])
        return ok, {**lossless, "status": "pass" if ok else "fail"}
    if "exact_match" in lossless and "total" in lossless:
        total = int(lossless["total"])
        ok = total > 0 and int(lossless["exact_match"]) == total
        return ok, {**lossless, "status": "pass" if ok else "fail"}
    if "token_match_rate" in lossless:
        ok = float(lossless["token_match_rate"]) >= 1.0
        return ok, {**lossless, "status": "pass" if ok else "fail"}

    # Fail closed: strict lossless required, but command omitted lossless proof.
    return False, {"status": "fail", "reason": "missing_lossless_report"}


def _smoke_regressed(
    metrics: Dict[str, Any],
    task: TaskSpec,
    max_regression_pct: float,
) -> Optional[str]:
    """Check if Stage-1 smoke primary metric severely regressed vs baseline."""
    if max_regression_pct <= 0:
        return None
    base_val = (task.baseline_metrics or {}).get(task.primary_metric)
    cur_val = metrics.get(task.primary_metric)
    if base_val is None or cur_val is None or float(base_val) == 0.0:
        return None
    pct = ((float(cur_val) - float(base_val)) / float(base_val)) * 100.0
    bad_delta = pct if task.primary_direction == "min" else -pct
    if bad_delta > max_regression_pct:
        return (
            f"Stage 1 smoke regression on {task.primary_metric}: "
            f"{cur_val} vs baseline {base_val} ({bad_delta:+.2f}% > {max_regression_pct:.1f}%)"
        )
    return None


@contextmanager
def isolated_worktree(
    repo_dir: Path,
    base_ref: str = "HEAD",
    worktree_root: Optional[Path] = None,
) -> Iterator[Tuple[Path, bool]]:
    """Create an isolated git worktree (or copied sandbox) and guarantee cleanup."""
    parent = worktree_root if worktree_root else None
    if parent:
        parent.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix="evoinfra_wt_", dir=str(parent) if parent else None))
    wt_dir = tmp_root / "ws"
    used_git = False
    try:
        if _is_git_repo(repo_dir):
            proc = subprocess.run(
                ["git", "-C", str(repo_dir), "worktree", "add", "--detach", str(wt_dir), base_ref],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"git worktree add failed: {proc.stderr.strip() or proc.stdout.strip()}")
            used_git = True
        else:
            shutil.copytree(
                repo_dir,
                wt_dir,
                ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", ".venv"),
            )
        yield wt_dir, used_git
    finally:
        if used_git:
            subprocess.run(
                ["git", "-C", str(repo_dir), "worktree", "remove", "--force", str(wt_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            subprocess.run(
                ["git", "-C", str(repo_dir), "worktree", "prune"],
                capture_output=True,
                text=True,
                check=False,
            )
        shutil.rmtree(tmp_root, ignore_errors=True)


def apply_s2_patch(
    wt_dir: Path,
    candidate: CandidateArtifact,
    task: TaskSpec,
    used_git: bool,
) -> Tuple[bool, List[str], str]:
    """Apply full-file replacements and/or unified diffs inside the isolated worktree.

    Returns (ok, errors, applied_diff_summary).
    """
    payload = candidate.payload or {}
    files: Dict[str, str] = payload.get("files") or {}
    diff_text: str = payload.get("diff") or ""
    errors: List[str] = []

    # 1. Apply explicit file replacements
    for raw_path, content in files.items():
        norm = _safe_rel_path(raw_path)
        if not norm:
            errors.append(f"unsafe patch path rejected: {raw_path!r}")
            continue
        if not _matches_whitelist(norm, task.whitelist_paths):
            errors.append(f"path {norm!r} violates whitelist {task.whitelist_paths!r}")
            continue
        target = (wt_dir / norm).resolve()
        try:
            target.relative_to(wt_dir.resolve())
        except ValueError:
            errors.append(f"path escapes worktree: {raw_path!r}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(content), encoding="utf-8")

    if errors:
        return False, errors, ""

    # 2. Apply unified diff if provided
    if diff_text.strip():
        patch_file = wt_dir / ".evoinfra_candidate.patch"
        patch_file.write_text(diff_text, encoding="utf-8")
        try:
            if used_git:
                proc = subprocess.run(
                    ["git", "-C", str(wt_dir), "apply", "--whitespace=nowarn", str(patch_file)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
            else:
                proc = subprocess.run(
                    ["patch", "-p1", "-i", str(patch_file)],
                    cwd=str(wt_dir),
                    capture_output=True,
                    text=True,
                    check=False,
                )
            if proc.returncode != 0:
                return False, [f"patch apply failed: {(proc.stderr or proc.stdout).strip()}"], ""
        finally:
            patch_file.unlink(missing_ok=True)

    # 3. Post-apply whitelist audit via git status when in git worktree
    applied_diff = ""
    if used_git:
        st = subprocess.run(
            ["git", "-C", str(wt_dir), "status", "--porcelain", "-uall"],
            capture_output=True,
            text=True,
            check=False,
        )
        touched: List[str] = []
        for line in st.stdout.splitlines():
            if len(line) >= 4:
                path_part = line[3:].strip()
                if " -> " in path_part:
                    path_part = path_part.split(" -> ", 1)[1].strip()
                touched.append(path_part)
        for rel in touched:
            if not _matches_whitelist(rel, task.whitelist_paths):
                errors.append(f"post-apply audit rejected non-whitelisted path: {rel!r}")
        if errors:
            return False, errors, ""
        diff_proc = subprocess.run(
            ["git", "-C", str(wt_dir), "diff"],
            capture_output=True,
            text=True,
            check=False,
        )
        applied_diff = diff_proc.stdout[:16384]

    return True, [], applied_diff


class WorktreeS2Verifier:
    """Two-stage hardware verifier for S2 code patches with git-worktree isolation."""

    name: str = "worktree_s2"

    def __init__(self, cfg: VerifierConfig) -> None:
        self.cfg = cfg
        self._patch_adapter = PatchS2Adapter()

    def _effective_gpu_count(self, hardware: HardwareProfile) -> int:
        if self.cfg.cuda_visible_devices:
            devs = [d.strip() for d in self.cfg.cuda_visible_devices.split(",") if d.strip()]
            if devs:
                return len(devs)
        return max(1, int(self.cfg.gpu_count or hardware.gpu_count or 1))

    def _build_env(
        self,
        wt_dir: Path,
        result_file: Path,
        stage_name: str,
        candidate: CandidateArtifact,
        task: TaskSpec,
    ) -> Dict[str, str]:
        env = dict(os.environ)
        cuda_devs = self.cfg.cuda_visible_devices or str(self.cfg.gpu)
        env.update(
            {
                "CUDA_VISIBLE_DEVICES": cuda_devs,
                "EVOINFRA_WORKTREE": str(wt_dir),
                "EVOINFRA_RESULT_JSON": str(result_file),
                "EVOINFRA_STAGE": stage_name,
                "EVOINFRA_CANDIDATE_ID": candidate.candidate_id,
                "EVOINFRA_ROUND_ID": candidate.round_id,
                "EVOINFRA_WORKLOAD": task.workload,
                "EVOINFRA_PORT": str(self.cfg.port),
                "EVOINFRA_GPU": str(self.cfg.gpu),
                "EVOINFRA_SMOKE_LIMIT": str(self.cfg.stage1_smoke_limit),
                "EVOINFRA_FULL_LIMIT": str(self.cfg.stage2_full_limit),
                "EVOINFRA_STRICT_LOSSLESS": "1" if (task.require_strict_lossless and self.cfg.run_strict_lossless) else "0",
                "EVOINFRA_MODEL_PATH": self.cfg.model_path,
                "EVOINFRA_VLLM_BIN": self.cfg.vllm_bin,
                "PYTHONPATH": f"{wt_dir}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep),
            }
        )
        return env

    def _format_cmd(
        self,
        template: str,
        wt_dir: Path,
        result_file: Path,
        task: TaskSpec,
    ) -> List[str]:
        rendered = template.format(
            worktree=str(wt_dir),
            result_json=str(result_file),
            port=self.cfg.port,
            gpu=self.cfg.gpu,
            smoke_limit=self.cfg.stage1_smoke_limit,
            full_limit=self.cfg.stage2_full_limit,
            workload=task.workload,
            model_path=self.cfg.model_path,
            vllm_bin=self.cfg.vllm_bin,
            root_dir=self.cfg.root_dir,
        )
        argv = shlex.split(rendered)
        if self.cfg.numa_node is not None and shutil.which("numactl"):
            argv = [
                "numactl",
                f"--cpunodebind={self.cfg.numa_node}",
                f"--membind={self.cfg.numa_node}",
                *argv,
            ]
        return argv

    def _run_stage(
        self,
        cmd_template: str,
        stage_name: str,
        timeout_s: float,
        wt_dir: Path,
        candidate: CandidateArtifact,
        task: TaskSpec,
    ) -> Tuple[int, bool, float, str, str, Dict[str, Any]]:
        res_file = wt_dir / f".evoinfra_{stage_name}_result.json"
        res_file.unlink(missing_ok=True)
        argv = self._format_cmd(cmd_template, wt_dir, res_file, task)
        env = self._build_env(wt_dir, res_file, stage_name, candidate, task)
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                argv,
                cwd=str(wt_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            dt = time.monotonic() - t0
            parsed = _parse_json_output(proc.stdout, res_file)
            return proc.returncode, False, dt, proc.stdout, proc.stderr, parsed
        except subprocess.TimeoutExpired as exc:
            dt = time.monotonic() - t0
            out = exc.stdout.decode("utf-8", errors="ignore") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = exc.stderr.decode("utf-8", errors="ignore") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            parsed = _parse_json_output(out, res_file)
            return -1, True, dt, out, err, parsed
        finally:
            res_file.unlink(missing_ok=True)

    def verify(
        self,
        candidate: CandidateArtifact,
        task: TaskSpec,
        hardware: HardwareProfile,
    ) -> Tuple[VerifyResult, CostEntry]:
        run_id = f"run_s2_{candidate.round_id}_{candidate.candidate_id}"
        gpu_count = self._effective_gpu_count(hardware)

        def _make_cost(wall_s: float, gpu_s: float) -> CostEntry:
            return CostEntry(
                round_id=candidate.round_id,
                candidate_id=candidate.candidate_id,
                role="verifier",
                backend=self.name,
                model=f"gpu:{self.cfg.cuda_visible_devices or self.cfg.gpu}",
                wall_time_s=round(wall_s, 3),
                gpu_seconds=round(gpu_s, 3),
                ts=_utc_now(),
            )

        if candidate.kind != ARTIFACT_PATCH_S2:
            return (
                VerifyResult(
                    run_id=run_id,
                    candidate_id=candidate.candidate_id,
                    verdict=VERDICT_SKIPPED,
                    error=f"WorktreeS2Verifier only supports {ARTIFACT_PATCH_S2}, got {candidate.kind!r}",
                ),
                _make_cost(0.0, 0.0),
            )

        if not self.cfg.stage1_cmd or not self.cfg.stage2_cmd:
            return (
                VerifyResult(
                    run_id=run_id,
                    candidate_id=candidate.candidate_id,
                    verdict=VERDICT_SKIPPED,
                    error="WorktreeS2Verifier requires both verifier.stage1_cmd and verifier.stage2_cmd",
                ),
                _make_cost(0.0, 0.0),
            )

        # Stage 0: defense-in-depth static gate before touching filesystem / GPU
        gate = self._patch_adapter.static_gate(candidate, task, hardware)
        if not gate.passed:
            return (
                VerifyResult(
                    run_id=run_id,
                    candidate_id=candidate.candidate_id,
                    verdict=VERDICT_STATIC_FAIL,
                    error="; ".join(gate.errors),
                ),
                _make_cost(0.0, 0.0),
            )

        repo_dir = Path(self.cfg.repo_dir or self.cfg.root_dir or ".").resolve()
        wt_root = Path(self.cfg.worktree_root).resolve() if self.cfg.worktree_root else None
        t_total = time.monotonic()
        gpu_wall = 0.0

        try:
            with isolated_worktree(repo_dir, base_ref=self.cfg.base_ref, worktree_root=wt_root) as (wt_dir, used_git):
                ok_apply, apply_errs, applied_diff = apply_s2_patch(wt_dir, candidate, task, used_git)
                if not ok_apply:
                    return (
                        VerifyResult(
                            run_id=run_id,
                            candidate_id=candidate.candidate_id,
                            verdict=VERDICT_STATIC_FAIL,
                            error="; ".join(apply_errs),
                        ),
                        _make_cost(time.monotonic() - t_total, 0.0),
                    )

                # Stage 1: Fast smoke funnel (default 25s-90s, 16 cases)
                rc1, to1, dt1, out1, err1, p1 = self._run_stage(
                    self.cfg.stage1_cmd,
                    "stage1_smoke",
                    self.cfg.stage1_timeout_s,
                    wt_dir,
                    candidate,
                    task,
                )
                gpu_wall += dt1

                s1_metrics = p1.get("metrics") if isinstance(p1.get("metrics"), dict) else {}
                s1_passed_flag = p1.get("passed", True)
                if to1 or rc1 != 0 or s1_passed_flag is False:
                    verdict, msg = _classify_failure("stage1_smoke", rc1, to1, out1, err1, p1)
                    deltas, reward = compute_deltas_and_reward(s1_metrics, task, strict_passed=False)
                    return (
                        VerifyResult(
                            run_id=run_id,
                            candidate_id=candidate.candidate_id,
                            verdict=verdict,
                            stage1_passed=False,
                            stage1_duration_s=round(dt1, 3),
                            stage1_detail=msg,
                            stage2_executed=False,
                            metrics=s1_metrics,
                            delta_vs_baseline=deltas,
                            reward=-1.0 if verdict == VERDICT_LOSSLESS_FAIL else min(reward, -0.5),
                            artifacts={"applied_diff": applied_diff},
                            error=msg,
                        ),
                        _make_cost(time.monotonic() - t_total, gpu_wall * gpu_count),
                    )

                # Optional strict lossless check already failing in Stage 1
                if p1.get("lossless") is not None or "lossless_ok" in p1:
                    s1_ll_ok, s1_ll = _evaluate_lossless(
                        p1,
                        require_strict=task.require_strict_lossless,
                        run_strict=self.cfg.run_strict_lossless,
                    )
                    if not s1_ll_ok:
                        deltas, _ = compute_deltas_and_reward(s1_metrics, task, strict_passed=False)
                        return (
                            VerifyResult(
                                run_id=run_id,
                                candidate_id=candidate.candidate_id,
                                verdict=VERDICT_LOSSLESS_FAIL,
                                stage1_passed=False,
                                stage1_duration_s=round(dt1, 3),
                                stage1_detail="Stage 1 lossless check failed",
                                stage2_executed=False,
                                metrics=s1_metrics,
                                lossless=s1_ll,
                                delta_vs_baseline=deltas,
                                reward=-1.0,
                                artifacts={"applied_diff": applied_diff},
                                error="Stage 1 greedy token-by-token lossless check failed",
                            ),
                            _make_cost(time.monotonic() - t_total, gpu_wall * gpu_count),
                        )

                # Early-prune severely regressed smoke candidates before burning Stage 2 GPU time
                reg_msg = _smoke_regressed(s1_metrics, task, self.cfg.smoke_max_regression_pct)
                if reg_msg:
                    deltas, _ = compute_deltas_and_reward(s1_metrics, task, strict_passed=True)
                    return (
                        VerifyResult(
                            run_id=run_id,
                            candidate_id=candidate.candidate_id,
                            verdict=VERDICT_SMOKE_FAIL,
                            stage1_passed=False,
                            stage1_duration_s=round(dt1, 3),
                            stage1_detail=reg_msg,
                            stage2_executed=False,
                            metrics=s1_metrics,
                            delta_vs_baseline=deltas,
                            reward=-0.5,
                            artifacts={"applied_diff": applied_diff},
                            error=reg_msg,
                        ),
                        _make_cost(time.monotonic() - t_total, gpu_wall * gpu_count),
                    )

                # Stage 2: Full workload replay + strict lossless check
                rc2, to2, dt2, out2, err2, p2 = self._run_stage(
                    self.cfg.stage2_cmd,
                    "stage2_full",
                    self.cfg.stage2_timeout_s,
                    wt_dir,
                    candidate,
                    task,
                )
                gpu_wall += dt2

                s2_metrics = p2.get("metrics") if isinstance(p2.get("metrics"), dict) else {}
                s2_passed_flag = p2.get("passed", True)
                if to2 or rc2 != 0 or s2_passed_flag is False:
                    verdict, msg = _classify_failure("stage2_full", rc2, to2, out2, err2, p2)
                    deltas, _ = compute_deltas_and_reward(s2_metrics, task, strict_passed=False)
                    return (
                        VerifyResult(
                            run_id=run_id,
                            candidate_id=candidate.candidate_id,
                            verdict=verdict,
                            stage1_passed=True,
                            stage1_duration_s=round(dt1, 3),
                            stage1_detail="Stage 1 passed",
                            stage2_executed=True,
                            stage2_duration_s=round(dt2, 3),
                            metrics=s2_metrics,
                            lossless=p2.get("lossless", {}) if isinstance(p2.get("lossless"), dict) else {},
                            delta_vs_baseline=deltas,
                            reward=-1.0 if verdict == VERDICT_LOSSLESS_FAIL else -0.5,
                            artifacts={"applied_diff": applied_diff, **(p2.get("artifacts") or {})},
                            error=msg,
                        ),
                        _make_cost(time.monotonic() - t_total, gpu_wall * gpu_count),
                    )

                strict_ok, lossless_info = _evaluate_lossless(
                    p2,
                    require_strict=task.require_strict_lossless,
                    run_strict=self.cfg.run_strict_lossless,
                )
                deltas, reward = compute_deltas_and_reward(s2_metrics, task, strict_passed=strict_ok)
                verdict = VERDICT_OK if strict_ok else VERDICT_LOSSLESS_FAIL
                err_text = "" if strict_ok else f"Stage 2 strict lossless check failed: {lossless_info}"

                return (
                    VerifyResult(
                        run_id=run_id,
                        candidate_id=candidate.candidate_id,
                        verdict=verdict,
                        stage1_passed=True,
                        stage1_duration_s=round(dt1, 3),
                        stage1_detail="Stage 1 passed",
                        stage2_executed=True,
                        stage2_duration_s=round(dt2, 3),
                        metrics=s2_metrics,
                        lossless=lossless_info,
                        delta_vs_baseline=deltas,
                        reward=reward,
                        artifacts={"applied_diff": applied_diff, **(p2.get("artifacts") or {})},
                        error=err_text,
                    ),
                    _make_cost(time.monotonic() - t_total, gpu_wall * gpu_count),
                )
        except Exception as exc:
            return (
                VerifyResult(
                    run_id=run_id,
                    candidate_id=candidate.candidate_id,
                    verdict=VERDICT_BOOT_FAIL,
                    error=f"worktree verifier error: {exc}",
                ),
                _make_cost(time.monotonic() - t_total, gpu_wall * gpu_count),
            )
