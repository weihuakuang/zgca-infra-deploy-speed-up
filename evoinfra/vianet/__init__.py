"""Vianet (世纪互联) 8-GPU / 1M-context ladder benchmark & dual-scenario acceptance toolkit."""
from evoinfra.vianet.acceptance import (
    DEFAULT_LADDER_RUNGS,
    EVIDENCE_POSITIONS,
    VianetAcceptanceSpec,
    VianetRequestResult,
    VianetSample,
    aggregate_vianet_results,
    build_ladder_samples,
    render_acceptance_markdown,
    stream_chat_request,
    verify_evidence_answer,
)

__all__ = [
    "DEFAULT_LADDER_RUNGS",
    "EVIDENCE_POSITIONS",
    "VianetAcceptanceSpec",
    "VianetRequestResult",
    "VianetSample",
    "aggregate_vianet_results",
    "build_ladder_samples",
    "render_acceptance_markdown",
    "stream_chat_request",
    "verify_evidence_answer",
]
