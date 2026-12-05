"""Remote GPU worker invoked over SSH on 54153 (`python -m evoinfra.verifiers.remote_worker`).

Reads a single JSON job from stdin, runs AutotuneVerifierBridge (S1) or WorktreeS2Verifier (S2)
on the dedicated verifier GPU (e.g., GPU1), and prints framed JSON result to stdout.
"""
from __future__ import annotations

import json
import sys
from typing import Any, Dict

from evoinfra.config import VerifierConfig
from evoinfra.contracts import (
    ARTIFACT_PARAM_S1,
    CandidateArtifact,
    HardwareProfile,
    TaskSpec,
)
from evoinfra.verifiers.autotune_bridge import AutotuneVerifierBridge
from evoinfra.verifiers.worktree_s2 import WorktreeS2Verifier

RESULT_BEGIN = "EVOINFRA_RESULT_BEGIN"
RESULT_END = "EVOINFRA_RESULT_END"


def execute_remote_job(job: Dict[str, Any]) -> Dict[str, Any]:
    cand = CandidateArtifact.from_dict(job["candidate"])
    task = TaskSpec.from_dict(job["task"])
    hw = HardwareProfile.from_dict(job["hardware"])
    vcfg_dict = job.get("verifier_config") or {}
    vcfg = VerifierConfig(**{k: v for k, v in vcfg_dict.items() if k in VerifierConfig.__dataclass_fields__})

    if cand.kind == ARTIFACT_PARAM_S1 and vcfg.backend != "worktree_s2":
        verifier = AutotuneVerifierBridge(vcfg)
    else:
        verifier = WorktreeS2Verifier(vcfg)

    verify_res, cost = verifier.verify(cand, task, hw)
    return {
        "verify_result": verify_res.to_dict(),
        "cost": cost.to_dict(),
    }


def main() -> int:
    raw = sys.stdin.read()
    job = json.loads(raw)
    out = execute_remote_job(job)
    sys.stdout.write(f"\n{RESULT_BEGIN}\n{json.dumps(out, ensure_ascii=False)}\n{RESULT_END}\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
