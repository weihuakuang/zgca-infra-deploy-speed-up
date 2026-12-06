"""Configuration dataclasses and built-in ablation presets for EvoInfra."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from evoinfra.contracts import ARTIFACT_PARAM_S1, HardwareProfile, TaskSpec


@dataclass
class SmallModelConfig:
    """Configuration for the local Infra-LoRA small model (e.g., Qwen3.5-4B / 9B)."""

    backend: str = "fake"  # "slm_http" | "heuristic" | "null" | "fake"
    model: str = "qwen3.5-4b"
    base_url: str = "http://127.0.0.1:8000/v1"
    api_key_env: str = "EVOINFRA_SLM_API_KEY"
    generation: int = 0
    lora_path: str = ""
    temperature: float = 0.2
    max_tokens: int = 1024
    timeout_s: float = 60.0
    enable_steer: bool = True
    enable_critique: bool = True
    enable_distill: bool = True
    critique_min_win_prob: float = 0.35
    disable_thinking: bool = True
    use_guided_json: bool = True


@dataclass
class LargeExecutorConfig:
    """Configuration for the large coding agent (Codex CLI / AGY CLI / NoOp / Fake)."""

    backend: str = "fake"  # "codex" | "agy" | "noop" | "fake"
    model: str = "auto"
    binary: str = ""  # defaults to "codex" or "agy"
    sandbox: str = "workspace-write"  # codex: read-only | workspace-write; agy: plan | accept-edits
    effort: str = "medium"
    timeout_s: float = 300.0
    workdir: str = "."
    use_worktree: bool = False
    extra_args: List[str] = field(default_factory=list)


@dataclass
class ServerConfig:
    """Remote GPU server configuration (e.g., 54153 2xA100-80GB) for dual-GPU debugging."""

    name: str = "local"
    ssh_host: str = ""
    ssh_port: int = 22
    ssh_user: str = "root"
    ssh_key: str = ""
    remote_root: str = ""
    remote_code_dir: str = ""
    remote_vllm_bin: str = ""
    remote_vllm_py: str = ""
    remote_env_script: str = ""
    slm_gpu: int = 0
    slm_port: int = 8020
    slm_local_forward_port: int = 18020
    slm_model_path: str = ""
    verifier_gpu: int = 1
    verifier_port: int = 8011
    target_model_path: str = ""


@dataclass
class VerifierConfig:
    """Configuration for the two-stage hardware verifier."""

    backend: str = "fake"  # "fake" | "autotune_bridge" | "worktree_s2" | "remote_ssh"
    gpu: int = 1
    gpu_count: int = 1
    cuda_visible_devices: str = ""
    numa_node: Optional[int] = None
    port: int = 8011
    model_path: str = ""
    vllm_bin: str = "vllm"
    root_dir: str = "."
    repo_dir: str = "."
    base_ref: str = "HEAD"
    worktree_root: str = ""
    stage1_cmd: str = ""
    stage2_cmd: str = ""
    stage1_smoke_limit: int = 16
    stage2_full_limit: int = 120
    run_strict_lossless: bool = True
    stage1_timeout_s: float = 90.0
    stage2_timeout_s: float = 600.0
    smoke_max_regression_pct: float = 15.0
    ssh_timeout_s: float = 900.0


@dataclass
class LoopConfig:
    """Orchestrator loop controls, archive strategy, and budget guards."""

    rounds: int = 4
    candidates_per_round: int = 2
    max_critique_revisions: int = 1
    archive_strategy: str = "pareto"  # "pareto" | "island" | "hero"
    seed: int = 42
    max_wall_minutes: float = 120.0
    max_gpu_minutes: float = 120.0
    max_usd: float = 25.0
    patience_rounds: int = 3
    include_memory_in_state: bool = True
    deduplicate_candidates: bool = True


@dataclass
class EvoInfraConfig:
    """Top-level configuration object for an EvoInfra experiment."""

    run_name: str = "evoinfra_demo"
    stage: str = "training_free"  # "training_free" | "sft" | "rl"
    output_dir: str = "evoinfra/runs/demo"
    db_path: str = ""  # defaults to <output_dir>/memory.db
    task: TaskSpec = field(default_factory=TaskSpec)
    hardware: HardwareProfile = field(default_factory=HardwareProfile)
    server: ServerConfig = field(default_factory=ServerConfig)
    small_model: SmallModelConfig = field(default_factory=SmallModelConfig)
    large_executor: LargeExecutorConfig = field(default_factory=LargeExecutorConfig)
    verifier: VerifierConfig = field(default_factory=VerifierConfig)
    loop: LoopConfig = field(default_factory=LoopConfig)

    def resolve_db_path(self) -> Path:
        if self.db_path:
            return Path(self.db_path)
        return Path(self.output_dir) / "memory.db"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvoInfraConfig":
        cfg = cls(
            run_name=data.get("run_name", "evoinfra_run"),
            stage=data.get("stage", "training_free"),
            output_dir=data.get("output_dir", "evoinfra/runs/run"),
            db_path=data.get("db_path", ""),
        )
        if "task" in data:
            cfg.task = TaskSpec.from_dict(data["task"])
        if "hardware" in data:
            cfg.hardware = HardwareProfile.from_dict(data["hardware"])
        if "server" in data:
            cfg.server = ServerConfig(
                **{k: v for k, v in data["server"].items() if k in ServerConfig.__dataclass_fields__}
            )
        if "small_model" in data:
            cfg.small_model = SmallModelConfig(
                **{k: v for k, v in data["small_model"].items() if k in SmallModelConfig.__dataclass_fields__}
            )
        if "large_executor" in data:
            cfg.large_executor = LargeExecutorConfig(
                **{k: v for k, v in data["large_executor"].items() if k in LargeExecutorConfig.__dataclass_fields__}
            )
        if "verifier" in data:
            cfg.verifier = VerifierConfig(
                **{k: v for k, v in data["verifier"].items() if k in VerifierConfig.__dataclass_fields__}
            )
        if "loop" in data:
            cfg.loop = LoopConfig(
                **{k: v for k, v in data["loop"].items() if k in LoopConfig.__dataclass_fields__}
            )
        return cfg

    @classmethod
    def from_json_file(cls, path: str | Path) -> "EvoInfraConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# Built-in Ablation Matrix Presets (Zero Code Changes)
# ---------------------------------------------------------------------------
ABLATION_PRESETS = (
    "full",
    "large_only",
    "large_rag",
    "small_only",
    "no_critique",
    "heuristic",
    "heuristic_ucb1",
    "hybrid_s2",
    "openevolve_matched",
    "uniform_subedit",
)


def apply_ablation_preset(cfg: EvoInfraConfig, preset: str) -> EvoInfraConfig:
    """Mutate a copy of config to match a standard paper ablation arm."""
    out = EvoInfraConfig.from_dict(cfg.to_dict())
    if preset == "full":
        out.small_model.enable_steer = True
        out.small_model.enable_critique = True
        out.small_model.enable_distill = True
        out.loop.include_memory_in_state = True
    elif preset == "large_only":
        out.small_model.backend = "null"
        out.small_model.enable_steer = False
        out.small_model.enable_critique = False
        out.small_model.enable_distill = False
        out.loop.include_memory_in_state = False
    elif preset == "large_rag":
        out.small_model.backend = "null"
        out.small_model.enable_steer = False
        out.small_model.enable_critique = False
        out.small_model.enable_distill = False
        out.loop.include_memory_in_state = True
    elif preset == "small_only":
        out.large_executor.backend = "noop"
        out.small_model.enable_steer = True
        out.small_model.enable_critique = True
        out.small_model.enable_distill = True
    elif preset == "no_critique":
        out.small_model.enable_steer = True
        out.small_model.enable_critique = False
        out.small_model.enable_distill = True
    elif preset == "heuristic":
        out.small_model.backend = "heuristic"
        out.small_model.enable_steer = True
        out.small_model.enable_critique = True
        out.small_model.enable_distill = True
    elif preset == "heuristic_ucb1":
        # Kill Criterion 1 / D1 & D9: Roofline router + UCB1 over identical Typed Action DSL (0 SLM)
        out.small_model.backend = "roofline_ucb1"
        out.small_model.enable_steer = True
        out.small_model.enable_critique = True
        out.small_model.enable_distill = True
        out.loop.include_memory_in_state = True
    elif preset == "hybrid_s2":
        # Two-stage hybrid: Round 0 Roofline+UCB1 warm-start -> Round 1+ open #EVOLVE-BLOCK algorithmic synthesis (0 SLM)
        out.small_model.backend = "hybrid_roofline_open"
        out.small_model.enable_steer = True
        out.small_model.enable_critique = True
        out.small_model.enable_distill = True
        out.loop.include_memory_in_state = True
        out.loop.archive_strategy = "hero"
    elif preset == "openevolve_matched":
        # D2 & D8: Parity-locked deployment-aware OpenEvolve (same Codex, EVOLVE-BLOCK, StaticGate, 25s smoke, budget)
        out.small_model.backend = "null"
        out.small_model.enable_steer = False
        out.small_model.enable_critique = False
        out.small_model.enable_distill = False
        out.loop.include_memory_in_state = True
        out.loop.archive_strategy = "island"
    elif preset == "uniform_subedit":
        # D8 2x2 factorial: Memory On + ordinary uniform sub-edit crossover (vs HERO)
        out.small_model.enable_steer = True
        out.small_model.enable_critique = True
        out.small_model.enable_distill = True
        out.loop.include_memory_in_state = True
        out.loop.archive_strategy = "uniform_subedit"
    else:
        raise ValueError(f"Unknown ablation preset {preset!r}; choose from {ABLATION_PRESETS}")
    return out


def default_server_54153() -> ServerConfig:
    """Verified 2xA100-SXM4-80GB server profile (`ssh -p 54153 root@115.190.90.101`)."""
    root = "/vepfs-mlp2/xts001/400119/zgca-deploy-bench"
    vllm_bin = "/vepfs-mlp2/xts001/400119/autofigure_repro/.venv-vllm/bin"
    return ServerConfig(
        name="server_54153",
        ssh_host="115.190.90.101",
        ssh_port=54153,
        ssh_user="root",
        remote_root=root,
        remote_code_dir=f"{root}/code",
        remote_vllm_bin=vllm_bin,
        remote_vllm_py=f"{vllm_bin}/python",
        remote_env_script=f"{root}/code/bench/scripts/env_54153.sh",
        slm_gpu=0,
        slm_port=8020,
        slm_local_forward_port=18020,
        slm_model_path=f"{root}/models/Qwen3.5-4B",
        verifier_gpu=1,
        verifier_port=8011,
        target_model_path=f"{root}/models/Qwen3-8B-ms",
    )


def default_hardware_for_profile(profile: str) -> HardwareProfile:
    """Return pre-configured HardwareProfile for single-GPU, 54153 2xA100, or 8-GPU Vianet clusters."""
    if profile == "server_54153":
        return HardwareProfile(
            machine_id="54153_2xA100",
            gpu_model="A100-SXM4-80GB",
            gpu_count=1,  # GPU0 reserved for SLM/training, GPU1 dedicated to target verifier
            vram_gb_per_gpu=80.0,
            interconnect="NVLink (NV12)",
            pcie_bw_gbps=32.0,
            engine="vllm",
            engine_version="0.30.0+cu129",
            model_name="Qwen3-8B",
            model_weights_gib=16.4,
            kv_bytes_per_token=147456,
        )
    if profile == "vianet_8xh20":
        return HardwareProfile(
            machine_id="vianet_8xh20",
            gpu_model="H20-96GB",
            gpu_count=8,
            vram_gb_per_gpu=96.0,
            interconnect="NVLink",
            pcie_bw_gbps=64.0,
            engine="vllm",
            engine_version="0.30.0",
            model_name="GLM-5.3-Flash",
            model_weights_gib=306.0,
            kv_bytes_per_token=131072,  # 128 KiB/token reference budget (~128 GiB per 1M seq)
        )
    if profile == "vianet_8xh100":
        return HardwareProfile(
            machine_id="vianet_8xh100",
            gpu_model="H100-SXM5-80GB",
            gpu_count=8,
            vram_gb_per_gpu=80.0,
            interconnect="NVLink",
            pcie_bw_gbps=64.0,
            engine="vllm",
            engine_version="0.30.0",
            model_name="GLM-5.3-Flash",
            model_weights_gib=306.0,
            kv_bytes_per_token=131072,
        )
    return HardwareProfile()


def default_task_for_workload(workload: str, artifact_kind: str = ARTIFACT_PARAM_S1) -> TaskSpec:
    """Return pre-calibrated TaskSpec grounded in existing Qwen3-8B / Vianet 1M targets."""
    if workload == "vianet_1m":
        return TaskSpec(
            task_id=f"vianet_1m_{artifact_kind}",
            workload="vianet_1m",
            artifact_kind=artifact_kind,
            primary_metric="ttft_p95_ms",
            primary_direction="min",
            secondary_metrics={
                "within_5s_valid_rate": "max",
                "qa_accuracy": "max",
                "vram_peak_gb": "min",
            },
            require_strict_lossless=True,
            allowed_knobs=[
                "tensor_parallel_size",
                "pipeline_parallel_size",
                "data_parallel_size",
                "enable_expert_parallel",
                "block_size",
                "max_num_seqs",
                "max_num_batched_tokens",
                "gpu_memory_utilization",
                "enable_chunked_prefill",
                "enable_prefix_caching",
                "kv_offloading_size_gib",
            ],
            baseline_metrics={
                "ttft_p95_ms": 12000.0,
                "within_5s_valid_rate": 0.0,
                "qa_accuracy": 1.0,
                "vram_peak_gb": 82.0,
            },
            baseline_payload={
                "tensor_parallel_size": 8,
                "pipeline_parallel_size": 1,
                "data_parallel_size": 1,
                "enable_expert_parallel": False,
                "block_size": 32,
                "max_num_seqs": 4,
                "max_num_batched_tokens": 32768,
                "gpu_memory_utilization": 0.90,
                "enable_chunked_prefill": True,
                "enable_prefix_caching": False,
                "kv_offloading_size_gib": 0.0,
                "max_model_len": 1_004_096,
                "scheduling_policy": "fcfs",
                "kv_cache_dtype": "auto",
                "scenario": "first_read",
            },
            description="Vianet 8xH20/H100 1M-context first-read inference tuning (target TTFT <= 5s, full 1M input).",
        )
    if workload == "vianet_1m_followup":
        spec = default_task_for_workload("vianet_1m", artifact_kind=artifact_kind)
        spec.task_id = f"vianet_1m_followup_{artifact_kind}"
        spec.workload = "vianet_1m_followup"
        spec.baseline_payload["enable_prefix_caching"] = True
        spec.baseline_payload["scenario"] = "follow_up"
        spec.baseline_metrics["ttft_p95_ms"] = 6000.0
        spec.description = "Vianet 8xH20/H100 1M-context continuous follow-up with exact prefix caching (target TTFT <= 5s)."
        return spec
    if workload == "short_chat":
        return TaskSpec(
            task_id=f"short_chat_{artifact_kind}",
            workload="short_chat",
            artifact_kind=artifact_kind,
            primary_metric="e2e_p99",
            primary_direction="min",
            require_strict_lossless=True,
            baseline_metrics={
                "throughput_rps": 12.97,
                "ttft_p99": 2920.0,
                "e2e_p99": 5989.5,
                "vram_peak_gb": 69.18,
            },
            baseline_payload={
                "block_size": 16,
                "max_num_seqs": 64,
                "max_num_batched_tokens": 8192,
                "gpu_memory_utilization": 0.85,
                "enable_prefix_caching": True,
                "kv_offloading_size_gib": 0.0,
                "max_model_len": 8192,
                "scheduling_policy": "fcfs",
                "kv_cache_dtype": "auto",
            },
            description="High-concurrency short dialogue (ShareGPT + BurstGPT, C=64, 8K).",
        )
    if workload == "long_context":
        return TaskSpec(
            task_id=f"long_context_{artifact_kind}",
            workload="long_context",
            artifact_kind=artifact_kind,
            primary_metric="vram_peak_gb",
            primary_direction="min",
            secondary_metrics={"e2e_p99": "min", "throughput_rps": "max"},
            require_strict_lossless=True,
            baseline_metrics={
                "throughput_rps": 2.40,
                "ttft_p99": 1250.0,
                "e2e_p99": 4191.0,
                "vram_peak_gb": 68.40,
            },
            baseline_payload={
                "block_size": 16,
                "max_num_seqs": 16,
                "max_num_batched_tokens": 8192,
                "gpu_memory_utilization": 0.85,
                "enable_prefix_caching": True,
                "kv_offloading_size_gib": 0.0,
                "max_model_len": 32768,
                "scheduling_policy": "fcfs",
                "kv_cache_dtype": "auto",
            },
            description="Long-context SWE-bench / 32K-128K KV pressure workload.",
        )
    # Default: agent_tool
    return TaskSpec(
        task_id=f"agent_tool_{artifact_kind}",
        workload="agent_tool",
        artifact_kind=artifact_kind,
        primary_metric="e2e_p99",
        primary_direction="min",
        secondary_metrics={"ttft_p99": "min", "throughput_rps": "max", "vram_peak_gb": "min"},
        require_strict_lossless=True,
        baseline_metrics={
            "throughput_rps": 4.16,
            "ttft_p99": 1976.0,
            "e2e_p99": 3405.0,
            "vram_peak_gb": 68.10,
            "prefix_hit_rate": 0.993,
        },
        baseline_payload={
            "block_size": 64,
            "max_num_seqs": 16,
            "max_num_batched_tokens": 8192,
            "gpu_memory_utilization": 0.85,
            "enable_prefix_caching": True,
            "kv_offloading_size_gib": 0.0,
            "max_model_len": 32768,
            "scheduling_policy": "fcfs",
            "kv_cache_dtype": "auto",
        },
        description="Multi-turn agent tool-calling with tool_wait pauses (20 sessions x 3 turns, C=20, 32K).",
    )
