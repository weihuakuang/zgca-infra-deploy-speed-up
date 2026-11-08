"""起点默认策略（可替换；三类方法从这里出发）。

当前 = 首周基线参数：8K 上下文、block 16、seqs 64、batched 8192、prefix caching 开。
"""
from __future__ import annotations

from engine.middleware.policy import MiddlewarePolicy


def baseline_short_chat() -> MiddlewarePolicy:
    return MiddlewarePolicy(
        block_size=16,
        max_num_seqs=64,
        max_num_batched_tokens=8192,
        enable_prefix_caching=True,
        gpu_memory_utilization=0.85,
        max_model_len=8192,
    )


def baseline_agent_tool() -> MiddlewarePolicy:
    return MiddlewarePolicy(
        block_size=64,
        max_num_seqs=16,
        max_num_batched_tokens=8192,
        enable_prefix_caching=True,
        gpu_memory_utilization=0.85,
        max_model_len=32768,
    )
