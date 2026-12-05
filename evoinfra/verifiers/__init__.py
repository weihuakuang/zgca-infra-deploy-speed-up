"""Two-stage hardware verifiers (Fake + Autotune/Bench bridge + Worktree S2 + Remote SSH)."""
from __future__ import annotations

from typing import Optional

from evoinfra.config import ServerConfig, VerifierConfig
from evoinfra.contracts import VerifierProtocol
from evoinfra.verifiers.autotune_bridge import AutotuneVerifierBridge
from evoinfra.verifiers.fake import FakeTwoStageVerifier
from evoinfra.verifiers.remote_ssh import RemoteSSHVerifier
from evoinfra.verifiers.worktree_s2 import WorktreeS2Verifier


def make_verifier(cfg: VerifierConfig, server: Optional[ServerConfig] = None) -> VerifierProtocol:
    if cfg.backend == "fake":
        return FakeTwoStageVerifier(cfg)
    if cfg.backend == "autotune_bridge":
        return AutotuneVerifierBridge(cfg)
    if cfg.backend == "worktree_s2":
        return WorktreeS2Verifier(cfg)
    if cfg.backend == "remote_ssh":
        return RemoteSSHVerifier(cfg, server=server)
    raise ValueError(f"Unsupported verifier backend: {cfg.backend!r}")


__all__ = [
    "FakeTwoStageVerifier",
    "AutotuneVerifierBridge",
    "WorktreeS2Verifier",
    "RemoteSSHVerifier",
    "make_verifier",
]
