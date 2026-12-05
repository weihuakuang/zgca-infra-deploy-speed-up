"""Large coding agent executors (Codex CLI, AGY CLI, NoOp for Small-Only ablation, Fake)."""
from __future__ import annotations

from evoinfra.config import LargeExecutorConfig
from evoinfra.contracts import LargeExecutorProtocol
from evoinfra.executors.agy_cli import AGYCLIExecutor
from evoinfra.executors.codex_cli import CodexCLIExecutor
from evoinfra.executors.fake import FakeLargeExecutor
from evoinfra.executors.noop import NoOpExecutor


def make_large_executor(cfg: LargeExecutorConfig) -> LargeExecutorProtocol:
    if cfg.backend == "codex":
        return CodexCLIExecutor(cfg)
    if cfg.backend == "agy":
        return AGYCLIExecutor(cfg)
    if cfg.backend == "noop":
        return NoOpExecutor(cfg)
    if cfg.backend == "fake":
        return FakeLargeExecutor(cfg)
    raise ValueError(f"Unsupported large_executor backend: {cfg.backend!r}")


__all__ = [
    "CodexCLIExecutor",
    "AGYCLIExecutor",
    "NoOpExecutor",
    "FakeLargeExecutor",
    "make_large_executor",
]
