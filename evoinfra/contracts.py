"""Core JSON data contracts and runtime protocols for EvoInfra.

Design rules:
- Pure dataclasses + typing.Protocol; zero heavy third-party dependencies.
- Every contract round-trips cleanly via to_dict() / from_dict().
- Uniformly supports S1 (config/parameter tuning) and S2 (whitelisted code patches).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Tuple, runtime_checkable

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ARTIFACT_PARAM_S1 = "param_s1"
ARTIFACT_PATCH_S2 = "patch_s2"

CRITIQUE_PASS = "pass"
CRITIQUE_REVISE = "revise"
CRITIQUE_REJECT = "reject"

VERDICT_OK = "ok"
VERDICT_SMOKE_FAIL = "smoke_fail"
VERDICT_BOOT_FAIL = "boot_fail"
VERDICT_OOM = "oom"
VERDICT_TIMEOUT = "timeout"
VERDICT_LOSSLESS_FAIL = "lossless_fail"
VERDICT_STATIC_FAIL = "static_fail"
VERDICT_CRITIQUE_REJECT = "critique_reject"
VERDICT_EXEC_FAIL = "exec_fail"
VERDICT_SKIPPED = "skipped"

LESSON_CONFIRMED_GAIN = "confirmed_gain"
LESSON_REFUTED = "refuted_hypothesis"
LESSON_GUARDRAIL = "hard_guardrail"
LESSON_PREDICTION_ERROR = "prediction_error"
LESSON_FAILURE_MODE = "failure_mode"


class Serializable:
    """Base mixin providing deterministic JSON dict round-trips."""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]):
        names = cls.__dataclass_fields__
        return cls(**{k: v for k, v in data.items() if k in names})


# ---------------------------------------------------------------------------
# Task & Hardware specs
# ---------------------------------------------------------------------------
@dataclass
class HardwareProfile(Serializable):
    machine_id: str = "local"
    gpu_model: str = "A100-SXM4-80GB"
    gpu_count: int = 1
    vram_gb_per_gpu: float = 80.0
    interconnect: str = "NVLink"
    pcie_bw_gbps: float = 32.0
    engine: str = "vllm"
    engine_version: str = "0.30.0"
    model_name: str = "Qwen3-8B"
    model_weights_gib: float = 16.4
    kv_bytes_per_token: int = 147456  # 144 KiB for Qwen3-8B BF16


@dataclass
class TaskSpec(Serializable):
    task_id: str = "agent_tool_s1"
    workload: str = "agent_tool"
    artifact_kind: str = ARTIFACT_PARAM_S1
    primary_metric: str = "e2e_p99"
    primary_direction: str = "min"  # "min" or "max"
    secondary_metrics: Dict[str, str] = field(
        default_factory=lambda: {"throughput_rps": "max", "vram_peak_gb": "min"}
    )
    require_strict_lossless: bool = True
    whitelist_paths: List[str] = field(default_factory=list)
    allowed_knobs: List[str] = field(
        default_factory=lambda: [
            "block_size",
            "max_num_seqs",
            "max_num_batched_tokens",
            "gpu_memory_utilization",
            "enable_prefix_caching",
            "kv_offloading_size_gib",
        ]
    )
    baseline_metrics: Dict[str, float] = field(default_factory=dict)
    baseline_payload: Dict[str, Any] = field(default_factory=dict)
    description: str = ""


# ---------------------------------------------------------------------------
# Inner-loop packets
# ---------------------------------------------------------------------------
@dataclass
class StatePacket(Serializable):
    """Input to Small Model Hook 1 (steer) and Memory/Archive context."""

    round_idx: int
    generation: int
    task: Dict[str, Any]
    hardware: Dict[str, Any]
    anchor_id: str
    anchor_payload: Dict[str, Any]
    stage: str = "training_free"
    anchor_metrics: Dict[str, Any] = field(default_factory=dict)
    recent_runs: List[Dict[str, Any]] = field(default_factory=list)
    pareto_frontier: List[Dict[str, Any]] = field(default_factory=list)
    active_lessons: List[Dict[str, Any]] = field(default_factory=list)
    hard_guardrails: List[str] = field(default_factory=list)
    remaining_budget: Dict[str, Any] = field(default_factory=dict)
    experience: Dict[str, Any] = field(default_factory=dict)


@dataclass
class InfraAdapterPacket(Serializable):
    """Output of Small Model Hook 1 (steer): the 'LoRA of Infra Knowledge' delta."""

    packet_id: str
    adapter_name: str
    adapter_model: str
    generation: int = 0
    bottleneck_diagnosis: str = ""
    roofline_note: str = ""
    anchor_id: str = ""
    residual_hypothesis: str = ""
    proposed_delta: Dict[str, Any] = field(default_factory=dict)
    hard_guardrails: List[str] = field(default_factory=list)
    edit_scope: List[str] = field(default_factory=list)
    expected_delta: Dict[str, float] = field(default_factory=dict)
    recommended_executor: str = "auto"
    confidence: float = 0.5
    raw_response: str = ""


@dataclass
class CandidateArtifact(Serializable):
    """Concrete optimization proposal produced by Large Executor (Codex/AGY) or direct SLM."""

    candidate_id: str
    round_id: str
    parent_id: str
    kind: str  # ARTIFACT_PARAM_S1 | ARTIFACT_PATCH_S2
    executor_name: str
    adapter_packet_id: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)
    rationale: str = ""
    revision: int = 0
    canonical_key: str = ""
    raw_output_ref: str = ""


@dataclass
class GateResult(Serializable):
    """Deterministic static gate result (zero GPU cost)."""

    passed: bool
    checks: List[Dict[str, Any]] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    estimated_budget: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CritiqueDecision(Serializable):
    """Output of Small Model Hook 2 (critique) before burning GPU time."""

    verdict: str = CRITIQUE_PASS  # pass | revise | reject
    win_prob: float = 0.5
    predicted_delta: Dict[str, float] = field(default_factory=dict)
    risk_flags: List[str] = field(default_factory=list)
    feedback: str = ""
    raw_response: str = ""


@dataclass
class VerifyResult(Serializable):
    """Output of TwoStageVerifier (Stage 1 smoke + Stage 2 full + strict lossless)."""

    run_id: str
    candidate_id: str
    verdict: str
    stage1_passed: bool = False
    stage1_duration_s: float = 0.0
    stage1_detail: str = ""
    stage2_executed: bool = False
    stage2_duration_s: float = 0.0
    metrics: Dict[str, Any] = field(default_factory=dict)
    lossless: Dict[str, Any] = field(default_factory=dict)
    delta_vs_baseline: Dict[str, float] = field(default_factory=dict)
    reward: float = 0.0
    artifacts: Dict[str, Any] = field(default_factory=dict)
    error: str = ""


@dataclass
class InfraLesson(Serializable):
    """Output of Small Model Hook 3 (distill): structured retrospective infra knowledge."""

    lesson_id: str
    round_id: str
    candidate_id: str
    kind: str
    condition: str
    rule: str
    confidence: float = 0.5
    evidence: List[str] = field(default_factory=list)
    ts: str = ""


@dataclass
class CostEntry(Serializable):
    """Unified cost ledger entry across SLM, Large Agent, and GPU Verifier."""

    round_id: str
    candidate_id: str
    role: str  # "slm_steer" | "slm_critique" | "slm_distill" | "large_exec" | "verifier"
    backend: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_time_s: float = 0.0
    gpu_seconds: float = 0.0
    usd_estimate: float = 0.0
    ts: str = ""


@dataclass
class TrajectoryRecord(Serializable):
    """Complete self-evolution record for Experiment Memory and SFT/DPO/GRPO export."""

    trajectory_id: str
    round_id: str
    generation: int
    workload: str
    artifact_kind: str
    state_packet: Dict[str, Any]
    adapter_packet: Dict[str, Any]
    candidate: Dict[str, Any]
    gate_result: Dict[str, Any]
    critique: Dict[str, Any]
    verify_result: Dict[str, Any]
    stage: str = "training_free"
    lesson: Optional[Dict[str, Any]] = None
    reward: float = 0.0
    verdict: str = VERDICT_OK
    ts: str = ""


# ---------------------------------------------------------------------------
# Runtime Protocols (Pluggable Framework Interfaces)
# ---------------------------------------------------------------------------
@runtime_checkable
class ArtifactAdapterProtocol(Protocol):
    kind: str

    def baseline_payload(self, task: TaskSpec) -> Dict[str, Any]:
        ...

    def canonical_key(self, payload: Dict[str, Any]) -> str:
        ...

    def static_gate(
        self,
        candidate: CandidateArtifact,
        task: TaskSpec,
        hardware: HardwareProfile,
    ) -> GateResult:
        ...


@runtime_checkable
class InfraAdapterProtocol(Protocol):
    """Small model interface acting as the 'LoRA of Infra Knowledge'."""

    name: str
    model_name: str
    generation: int

    def steer(self, state: StatePacket) -> Tuple[InfraAdapterPacket, CostEntry]:
        ...

    def critique(
        self,
        state: StatePacket,
        adapter_packet: InfraAdapterPacket,
        candidate: CandidateArtifact,
        gate_result: GateResult,
    ) -> Tuple[CritiqueDecision, CostEntry]:
        ...

    def distill(
        self,
        state: StatePacket,
        adapter_packet: InfraAdapterPacket,
        candidate: CandidateArtifact,
        critique: CritiqueDecision,
        verify_result: VerifyResult,
    ) -> Tuple[Optional[InfraLesson], CostEntry]:
        ...


@runtime_checkable
class LargeExecutorProtocol(Protocol):
    """Large coding agent interface (Codex CLI / AGY CLI / NoOp / Fake)."""

    name: str
    model_name: str

    def execute(
        self,
        state: StatePacket,
        adapter_packet: InfraAdapterPacket,
        candidate_id: str,
        round_id: str,
        revision: int = 0,
        critique_feedback: str = "",
        previous_candidate: Optional[CandidateArtifact] = None,
    ) -> Tuple[CandidateArtifact, CostEntry]:
        ...


@runtime_checkable
class VerifierProtocol(Protocol):
    """Two-stage hardware verifier (fast smoke + full replay + lossless gate)."""

    name: str

    def verify(
        self,
        candidate: CandidateArtifact,
        task: TaskSpec,
        hardware: HardwareProfile,
    ) -> Tuple[VerifyResult, CostEntry]:
        ...


@runtime_checkable
class ArchiveProtocol(Protocol):
    """Evolutionary archive (Pareto / MAP-Elites Island / HERO Recombiner)."""

    name: str

    def add(self, trajectory: TrajectoryRecord) -> None:
        ...

    def select_anchor(self, round_idx: int) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
        ...

    def frontier(self, limit: int = 5) -> List[Dict[str, Any]]:
        ...
