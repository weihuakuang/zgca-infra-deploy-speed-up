"""MVP 数据契约与接口协议（只读，所有 Agent 按此实现）。

设计原则：
- 只放数据结构与 Protocol，不放实现；
- 所有模块返回 Python dict/dataclass，不返回裸 tuple；
- 写盘一律 JSON，字段名用英文（autotune 内部），不碰 bench 的中文键 schema。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Tuple, runtime_checkable

# ---------------------------------------------------------------------------
# verdict 常量（EvalResult.verdict / RunRecord.verdict）
# ---------------------------------------------------------------------------
VERDICT_OK = "ok"
VERDICT_BOOT_FAIL = "boot_fail"
VERDICT_OOM = "oom"
VERDICT_TIMEOUT = "timeout"
VERDICT_LOSSLESS_FAIL = "lossless_fail"
VERDICT_INVALID = "invalid"
VERDICT_SKIPPED = "skipped"

ALL_VERDICTS = (
    VERDICT_OK,
    VERDICT_BOOT_FAIL,
    VERDICT_OOM,
    VERDICT_TIMEOUT,
    VERDICT_LOSSLESS_FAIL,
    VERDICT_INVALID,
    VERDICT_SKIPPED,
)

# Candidate.source
SOURCE_ANCHOR = "anchor"
SOURCE_MUTATION = "mutation"
SOURCE_DIVERSE = "diverse"
SOURCE_RANDOM = "random"
SOURCE_BASELINE = "baseline"
SOURCE_PRESET = "preset"


# ---------------------------------------------------------------------------
# Policy：MVP 搜索空间（S1）
# ---------------------------------------------------------------------------
@dataclass
class Policy:
    """可提交的中间层配置。

    只有下面 6 个字段会被 Agent 搜索；max_model_len / scheduling_policy /
    kv_cache_dtype 由负载与口径固定，不由搜索器改动。
    """

    block_size: int = 16
    max_num_seqs: int = 64
    max_num_batched_tokens: int = 8192
    gpu_memory_utilization: float = 0.85
    enable_prefix_caching: bool = True
    kv_offloading_size_gib: float = 0.0
    # fixed-by-workload / fixed-by-baseline
    max_model_len: int = 8192
    scheduling_policy: str = "fcfs"
    kv_cache_dtype: str = "auto"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Policy":
        names = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in names})

    def canonical(self) -> str:
        """用于去重/复现的稳定字符串。"""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def to_middleware(self):
        """转成 engine.middleware.policy.MiddlewarePolicy（只读复用）。"""
        from engine.middleware.policy import MiddlewarePolicy

        return MiddlewarePolicy(**self.to_dict())

    def to_cli_args(self) -> List[str]:
        return self.to_middleware().to_cli_args()

    def validate(self) -> None:
        self.to_middleware().validate()
        if self.max_model_len <= 0:
            raise ValueError("max_model_len 必须为正")
        if self.kv_offloading_size_gib < 0:
            raise ValueError("kv_offloading_size_gib 不能为负")


# ---------------------------------------------------------------------------
# Candidate：提议器输出
# ---------------------------------------------------------------------------
@dataclass
class Candidate:
    id: str
    policy: Policy
    source: str = SOURCE_MUTATION
    predicted: Dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    valid: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "policy": self.policy.to_dict(),
            "source": self.source,
            "predicted": dict(self.predicted),
            "reason": self.reason,
            "valid": bool(self.valid),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Candidate":
        return cls(
            id=d["id"],
            policy=Policy.from_dict(d.get("policy", {})),
            source=d.get("source", SOURCE_MUTATION),
            predicted=dict(d.get("predicted", {})),
            reason=d.get("reason", ""),
            valid=bool(d.get("valid", True)),
        )


# ---------------------------------------------------------------------------
# EvalResult：一次候选评估的结论
# ---------------------------------------------------------------------------
@dataclass
class EvalResult:
    run_id: str
    candidate_id: str
    verdict: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    artifacts: Dict[str, Any] = field(default_factory=dict)
    budget: Dict[str, Any] = field(default_factory=dict)
    argv: List[str] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "EvalResult":
        names = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in names})


# ---------------------------------------------------------------------------
# RunRecord：进入记忆库的一行
# ---------------------------------------------------------------------------
@dataclass
class RunRecord:
    run_id: str
    ts: str
    machine: Dict[str, Any]
    workload: Dict[str, Any]
    policy: Dict[str, Any]
    argv: List[str]
    metrics: Dict[str, Any]
    verdict: str
    artifacts: Dict[str, Any]
    budget: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RunRecord":
        names = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in names})


# ---------------------------------------------------------------------------
# v0.5 自迭代契约
# ---------------------------------------------------------------------------
LESSON_KINDS = (
    "low_throughput_family",
    "no_effect_dimension",
    "boot_fail_condition",
    "oom_condition",
    "winner_family",
    "predictor_bias",
    "budget_burn",
    "lossless_risk",
)

LOSSLESS_PASS = "pass"
LOSSLESS_FAIL = "fail"
LOSSLESS_TOLERANCE = "tolerance"
LOSSLESS_SKIPPED = "skipped"


class _Serializable:
    """dataclass 的通用 JSON 往返；只取本类声明的字段。"""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]):
        names = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in names})


@dataclass
class Lesson(_Serializable):
    lesson_id: str
    round_id: str
    kind: str
    condition: str
    action: str
    expected_effect: str
    confidence: float = 0.5
    evidence: List[str] = field(default_factory=list)
    applied: bool = False
    ts: str = ""


@dataclass
class SpaceSnapshot(_Serializable):
    version: str
    parent: str
    space: Dict[str, Any]
    change_reason: str = ""
    created_at: str = ""


@dataclass
class Plan(_Serializable):
    workload: str
    direction: str
    explore_ratio: float = 0.2
    forced: List[Dict[str, Any]] = field(default_factory=list)
    reason: str = ""


@dataclass
class RoundRecord(_Serializable):
    round_id: str
    workload: str
    plan: Dict[str, Any]
    space_version: str
    candidates: List[str] = field(default_factory=list)
    evaluated: List[str] = field(default_factory=list)
    lessons: List[str] = field(default_factory=list)
    stop_reason: Optional[str] = None
    budget: Dict[str, Any] = field(default_factory=dict)
    started_at: str = ""
    finished_at: str = ""


@dataclass
class LoopReport(_Serializable):
    rounds: List[RoundRecord] = field(default_factory=list)
    best_run_id: Optional[str] = None
    pareto: List[str] = field(default_factory=list)
    stop_reason: str = ""
    lessons: List[Lesson] = field(default_factory=list)


@dataclass
class LosslessResult(_Serializable):
    status: str = LOSSLESS_SKIPPED
    reference_id: str = ""
    diffs: List[int] = field(default_factory=list)
    detail: str = ""


@dataclass
class WorkloadProfile(_Serializable):
    name: str
    max_model_len: int
    trace: str
    mode: str = "closed"
    concurrency: int = 64
    limit: int = 120
    metrics: List[str] = field(default_factory=list)


@dataclass
class Job(_Serializable):
    job_id: str
    gpu: int
    port: int
    workload: str
    rounds: int = 3
    budget_min: int = 90
    db: str = ""
    output_dir: str = ""
    fake: bool = False
    no_sanity: bool = True


@dataclass
class JobResult(_Serializable):
    job_id: str
    exit_code: int
    report_path: str = ""
    started_at: str = ""
    finished_at: str = ""
    error: str = ""


# ---------------------------------------------------------------------------
# Protocols（实现类名固定：Space / Memory / Proposer / Evaluator / Reporter）
# ---------------------------------------------------------------------------
@runtime_checkable
class SpaceProtocol(Protocol):
    def anchors(self) -> List[Policy]:
        ...

    def validate(self, policy: Policy) -> Tuple[bool, str]:
        ...

    def kv_budget(self, policy: Policy, profile: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        ...

    def mutate(self, policy: Policy, rng: Any) -> Policy:
        ...

    def canonical(self, policy: Policy) -> str:
        ...


@runtime_checkable
class MemoryProtocol(Protocol):
    def insert(self, record: RunRecord) -> None:
        ...

    def query(self, workload: str, machine: str = "", k: int = 8) -> List[RunRecord]:
        ...

    def add_lesson(self, run_id: str, kind: str, text: str) -> None:
        ...

    def list_runs(self, prefix: str = "") -> List[RunRecord]:
        ...


@runtime_checkable
class ProposerProtocol(Protocol):
    def build(self, n: int, seed: int) -> List[Candidate]:
        ...

    def rank(self, candidates: List[Candidate], top_k: int = 5) -> List[Candidate]:
        ...


@runtime_checkable
class EvaluatorProtocol(Protocol):
    def evaluate(self, candidate: Candidate) -> EvalResult:
        ...


@runtime_checkable
class ReporterProtocol(Protocol):
    def render(
        self,
        records: List[RunRecord],
        out_path: str,
        meta: Optional[Dict[str, Any]] = None,
    ) -> str:
        ...
