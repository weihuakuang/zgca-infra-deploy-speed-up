"""S2 Code Patch Artifact Adapter & AST/Whitelist Static Gate.

Supports whitelisted Python/Triton patches (full-file replacements or unified diffs)
for code-level middleware evolution (e.g., vLLM V1 scheduler, block_pool, kv_connector).
"""
from __future__ import annotations

import ast
import fnmatch
import hashlib
import json
from typing import Any, Dict, List

from evoinfra.contracts import (
    ARTIFACT_PATCH_S2,
    CandidateArtifact,
    GateResult,
    HardwareProfile,
    TaskSpec,
)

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

        return GateResult(passed=len(errors) == 0, checks=checks, errors=errors)
