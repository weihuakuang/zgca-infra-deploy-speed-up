"""S2 Code Patch Artifact Adapter & AST/Whitelist Static Gate.

Supports whitelisted Python/Triton patches (full-file replacements or unified diffs)
for code-level middleware evolution (e.g., vLLM V1 scheduler, block_pool, kv_connector).
"""
from __future__ import annotations

import ast
import fnmatch
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from evoinfra.contracts import (
    ARTIFACT_PATCH_S2,
    CandidateArtifact,
    GateResult,
    HardwareProfile,
    TaskSpec,
)

EVOLVE_BLOCK_START = "# EVOLVE-BLOCK-START"
EVOLVE_BLOCK_END = "# EVOLVE-BLOCK-END"

FORBIDDEN_PATH_PREFIXES = (
    "bench/",
    "data/",
    "configs/taskspec/",
    "engine/runtime/",
    ".git/",
)

FORBIDDEN_CALLS = {
    "os.system",
    "subprocess.Popen",
    "subprocess.run",
    "subprocess.call",
    "eval",
    "exec",
}


def _extract_call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _extract_call_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def check_python_ast(source: str, filename: str = "<patch>") -> List[str]:
    """Parse Python source and reject syntax errors or unsafe calls."""
    errs: List[str] = []
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        return [f"SyntaxError in {filename}:{exc.lineno}: {exc.msg}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _extract_call_name(node.func)
            if name in FORBIDDEN_CALLS:
                errs.append(f"Forbidden call {name!r} in {filename}:{getattr(node, 'lineno', 0)}")
    return errs


def _extract_non_evolve_segments(source: str) -> Optional[List[str]]:
    """Return list of immutable code segments outside EVOLVE-BLOCK-START/END pairs, or None if no markers."""
    lines = source.splitlines()
    if not any(EVOLVE_BLOCK_START in ln for ln in lines):
        return None
    segments: List[str] = []
    cur: List[str] = []
    in_block = False
    for ln in lines:
        if EVOLVE_BLOCK_START in ln:
            if in_block:
                return []  # malformed nested start
            cur.append(ln.rstrip())
            segments.append("\n".join(cur))
            cur = []
            in_block = True
        elif EVOLVE_BLOCK_END in ln:
            if not in_block:
                return []  # malformed unmatched end
            in_block = False
            cur.append(ln.rstrip())
        elif not in_block:
            cur.append(ln.rstrip())
    if in_block:
        return []  # unclosed block
    segments.append("\n".join(cur))
    return segments


def check_evolve_block_integrity(
    baseline_source: str,
    candidate_source: str,
    filename: str = "<patch>",
) -> List[str]:
    """Enforce OE-01: if baseline defines EVOLVE-BLOCK markers, all lines outside blocks must stay identical."""
    base_segs = _extract_non_evolve_segments(baseline_source)
    if base_segs is None:
        return []
    if not base_segs:
        return [f"Baseline {filename} has malformed EVOLVE-BLOCK markers"]
    cand_segs = _extract_non_evolve_segments(candidate_source)
    if cand_segs is None:
        return [f"Candidate {filename} removed required EVOLVE-BLOCK-START/END markers"]
    if not cand_segs:
        return [f"Candidate {filename} has malformed/unclosed EVOLVE-BLOCK markers"]
    if len(cand_segs) != len(base_segs):
        return [
            f"Candidate {filename} changed EVOLVE-BLOCK count "
            f"(expected {len(base_segs) - 1}, got {len(cand_segs) - 1})"
        ]
    for idx, (b_seg, c_seg) in enumerate(zip(base_segs, cand_segs)):
        if b_seg != c_seg:
            return [
                f"Candidate {filename} modified immutable code outside EVOLVE-BLOCK (segment {idx})"
            ]
    return []


def _matches_whitelist(path: str, whitelist: List[str]) -> bool:
    norm = path.lstrip("./")
    for bad in FORBIDDEN_PATH_PREFIXES:
        if norm.startswith(bad):
            return False
    if not whitelist:
        return True
    return any(fnmatch.fnmatch(norm, pat.lstrip("./")) for pat in whitelist)


class PatchS2Adapter:
    kind: str = ARTIFACT_PATCH_S2

    def baseline_payload(self, task: TaskSpec) -> Dict[str, Any]:
        if task.baseline_payload:
            return dict(task.baseline_payload)
        return {
            "files": {},
            "diff": "",
            "summary": "baseline_unmodified",
        }

    def canonical_key(self, payload: Dict[str, Any]) -> str:
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return "patch:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def static_gate(
        self,
        candidate: CandidateArtifact,
        task: TaskSpec,
        hardware: HardwareProfile,
    ) -> GateResult:
        del hardware
        payload = candidate.payload
        checks: List[Dict[str, Any]] = []
        errors: List[str] = []

        if not isinstance(payload, dict):
            return GateResult(passed=False, errors=["patch payload must be a dict"])

        files: Dict[str, str] = payload.get("files", {}) or {}
        diff_text: str = payload.get("diff", "") or ""
        touched_paths: List[str] = list(files.keys())

        if not touched_paths and diff_text:
            for line in diff_text.splitlines():
                if line.startswith("+++ b/"):
                    touched_paths.append(line[6:].strip())

        if not touched_paths:
            errors.append("patch payload touches zero files (both 'files' and 'diff' empty)")
        checks.append({"name": "non_empty_patch", "ok": bool(touched_paths)})

        # 1. Whitelist & frozen-path guard
        wl_errors: List[str] = []
        for path in touched_paths:
            if not _matches_whitelist(path, task.whitelist_paths):
                wl_errors.append(f"path {path!r} violates whitelist {task.whitelist_paths!r}")
        errors.extend(wl_errors)
        checks.append({"name": "whitelist_guard", "ok": not wl_errors, "paths": touched_paths})

        # 2. AST syntax & safety check on full Python file contents if supplied
        ast_errors: List[str] = []
        for path, content in files.items():
            if path.endswith(".py"):
                ast_errors.extend(check_python_ast(content, filename=path))
        errors.extend(ast_errors)
        checks.append({"name": "python_ast_gate", "ok": not ast_errors})

        # 3. OE-01: EVOLVE-BLOCK immutable-outside-block boundary enforcement
        block_errors: List[str] = []
        base_files = (task.baseline_payload or {}).get("files") or {}
        for path, content in files.items():
            base_src = base_files.get(path)
            if base_src is None:
                disk_path = Path(path)
                if disk_path.is_file():
                    try:
                        base_src = disk_path.read_text(encoding="utf-8")
                    except OSError:
                        base_src = None
            if isinstance(base_src, str) and EVOLVE_BLOCK_START in base_src:
                block_errors.extend(check_evolve_block_integrity(base_src, content, filename=path))
        errors.extend(block_errors)
        checks.append({"name": "evolve_block_gate", "ok": not block_errors})

        return GateResult(passed=len(errors) == 0, checks=checks, errors=errors)
