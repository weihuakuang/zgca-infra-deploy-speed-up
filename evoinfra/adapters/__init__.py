"""Small-model Infra-LoRA adapters (Hook 1: steer, Hook 2: critique, Hook 3: distill)."""
from __future__ import annotations

from evoinfra.adapters.fake import FakeSLMAdapter
from evoinfra.adapters.heuristic import HeuristicInfraAdapter
from evoinfra.adapters.hybrid_roofline_open import HybridRooflineOpenAdapter
from evoinfra.adapters.null import NullInfraAdapter
from evoinfra.adapters.roofline_ucb1 import RooflineUCB1Adapter
from evoinfra.adapters.slm_http import SLMHttpAdapter
from evoinfra.config import SmallModelConfig
from evoinfra.contracts import InfraAdapterProtocol


def make_infra_adapter(cfg: SmallModelConfig) -> InfraAdapterProtocol:
    if cfg.backend == "slm_http":
        return SLMHttpAdapter(cfg)
    if cfg.backend == "heuristic":
        return HeuristicInfraAdapter(cfg)
    if cfg.backend == "roofline_ucb1":
        return RooflineUCB1Adapter(cfg)
    if cfg.backend == "hybrid_roofline_open":
        return HybridRooflineOpenAdapter(cfg)
    if cfg.backend == "null":
        return NullInfraAdapter(cfg)
    if cfg.backend == "fake":
        return FakeSLMAdapter(cfg)
    raise ValueError(f"Unsupported small_model backend: {cfg.backend!r}")


__all__ = [
    "SLMHttpAdapter",
    "HeuristicInfraAdapter",
    "RooflineUCB1Adapter",
    "HybridRooflineOpenAdapter",
    "NullInfraAdapter",
    "FakeSLMAdapter",
    "make_infra_adapter",
]
