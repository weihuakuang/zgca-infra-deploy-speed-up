"""中间层策略接口（**只读**，三类方法不得修改本文件）。

一个策略 = 一组引擎参数 + 可选的生命周期钩子。当前版本把 7 类中间层任务里
可由 vLLM 公开参数表达的 5 类落到 CLI；需要代码级改动的部分（多级缓存、拷贝重叠、
CPU 计算切换）留待 vLLM 分支接入，接口保持不变。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class MiddlewarePolicy:
    # --- 分页与内存块 ---
    block_size: int = 16
    # --- 请求调度 ---
    max_num_seqs: int = 64
    max_num_batched_tokens: int = 8192
    scheduling_policy: str = "fcfs"  # fcfs | priority
    # --- KV 缓存管理 ---
    enable_prefix_caching: bool = True
    prefix_caching_hash_algo: str = "sha256_cbor"
    # --- 压缩/精度（有损，不进无损基线） ---
    kv_cache_dtype: str = "auto"  # auto(bf16) | fp8 | fp8_e4m3 | fp8_e5m2
    # --- 计算切换/权重卸载（vLLM 0.30 参数；0 表示关闭） ---
    kv_offloading_size_gib: float = 0.0
    # --- 多级缓存/外部连接器（JSON 字符串，空表示不用） ---
    kv_transfer_config: str = ""
    # --- 资源 ---
    gpu_memory_utilization: float = 0.85
    max_model_len: int = 8192
    # --- 自由扩展（不改 policy.py 的前提下放实验性参数） ---
    extra_args: List[str] = field(default_factory=list)

    def to_cli_args(self) -> List[str]:
        """把策略翻译成 vLLM serve 的 CLI 参数（只读 runtime 使用）。"""
        args = [
            "--block-size", str(self.block_size),
            "--max-num-seqs", str(self.max_num_seqs),
            "--max-num-batched-tokens", str(self.max_num_batched_tokens),
            "--gpu-memory-utilization", f"{self.gpu_memory_utilization}",
            "--max-model-len", str(self.max_model_len),
            "--scheduling-policy", self.scheduling_policy,
            "--kv-cache-dtype", self.kv_cache_dtype,
        ]
        args += ["--enable-prefix-caching"] if self.enable_prefix_caching else ["--no-enable-prefix-caching"]
        if self.enable_prefix_caching:
            args += ["--prefix-caching-hash-algo", self.prefix_caching_hash_algo]
        if self.kv_offloading_size_gib and self.kv_offloading_size_gib > 0:
            args += ["--kv-offloading-size", f"{self.kv_offloading_size_gib}"]
        if self.kv_transfer_config:
            args += ["--kv-transfer-config", self.kv_transfer_config]
        args += list(self.extra_args)
        return args

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, d: Dict[str, Any]) -> "MiddlewarePolicy":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def validate(self) -> None:
        if self.block_size not in (8, 16, 32, 64, 128):
            raise ValueError(f"block_size 非法: {self.block_size}")
        if self.max_num_seqs <= 0 or self.max_num_batched_tokens <= 0:
            raise ValueError("max_num_seqs / max_num_batched_tokens 必须为正")
        if self.max_num_batched_tokens < self.max_num_seqs:
            raise ValueError("max_num_batched_tokens 必须 ≥ max_num_seqs")
        if not (0.0 < self.gpu_memory_utilization <= 1.0):
            raise ValueError("gpu_memory_utilization 必须在 (0,1]")
        if self.scheduling_policy not in ("fcfs", "priority"):
            raise ValueError(f"scheduling_policy 非法: {self.scheduling_policy}")
        if self.kv_cache_dtype not in ("auto", "fp8", "fp8_e4m3", "fp8_e5m2"):
            raise ValueError(f"kv_cache_dtype 非法: {self.kv_cache_dtype}")