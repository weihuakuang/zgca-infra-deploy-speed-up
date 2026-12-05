"""Unified S1 (parameter) and S2 (code patch) artifact adapters and static gates."""
from __future__ import annotations

from evoinfra.artifacts.param_s1 import ParamS1Adapter
from evoinfra.artifacts.patch_s2 import PatchS2Adapter
from evoinfra.contracts import ARTIFACT_PARAM_S1, ARTIFACT_PATCH_S2, ArtifactAdapterProtocol


def make_artifact_adapter(kind: str) -> ArtifactAdapterProtocol:
    if kind == ARTIFACT_PARAM_S1:
        return ParamS1Adapter()
    if kind == ARTIFACT_PATCH_S2:
        return PatchS2Adapter()
    raise ValueError(f"Unsupported artifact kind: {kind!r}")


__all__ = ["ParamS1Adapter", "PatchS2Adapter", "make_artifact_adapter"]
