"""MVP 默认配置。所有路径都相对仓库根目录，避免依赖当前工作目录。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "autotune" / "runs"
DEFAULT_DB = RUNS_DIR / "mvp.db"
DEFAULT_CANDIDATES = RUNS_DIR / "candidates.json"

DEFAULT_WORKLOAD = "short_chat"
DEFAULT_TRACE = ROOT / "data" / "short_chat_1000.jsonl"
DEFAULT_TRACE_LIMIT = 120
DEFAULT_N = 24
DEFAULT_TOP_K = 5
DEFAULT_SEED = 42
DEFAULT_BUDGET_MIN = 90

DEFAULT_PORT = 8010
DEFAULT_GPU = 1
SERVER_HOST = "127.0.0.1"
MODEL_NAME = "qwen3-8b"
ENGINE = "vLLM 0.30.0+cu129"

# 54153 的公开事实（不联网也能写报告）
MACHINE: Dict[str, Any] = {
    "id": "54153",
    "gpu": "NVIDIA A100-SXM4-80GB",
    "gpu_count": 2,
    "vram_gb": 80,
    "cpu": "128 vCPU",
    "ram_gb": 456,
    "engine": ENGINE,
    "model": "Qwen3-8B",
    "note": "共享实例；实验前先 nvidia-smi，GPU 1 默认空闲",
}

WORKLOAD: Dict[str, Any] = {
    "name": DEFAULT_WORKLOAD,
    "mode": "closed",
    "concurrency": 64,
    "trace": str(DEFAULT_TRACE),
    "limit": DEFAULT_TRACE_LIMIT,
    "repeat": 1,
}

# 生成候选时允许的离散取值（Agent A 以此为准）
SEARCH_SPACE = {
    "block_size": [16, 32, 64, 128],
    "max_num_seqs": [8, 16, 24, 32, 48, 64, 96, 128],
    "max_num_batched_tokens": [4096, 8192, 16384],
    "gpu_memory_utilization": [0.78, 0.80, 0.82, 0.85, 0.88, 0.90],
    "enable_prefix_caching": [True, False],
    "kv_offloading_size_gib": [0.0, 8.0, 16.0],
}

# 固定口径（不允许搜索）
FIXED = {
    "model": "Qwen3-8B",
    "dtype": "bfloat16",
    "tensor_parallel_size": 1,
    "max_model_len": 8192,
    "scheduling_policy": "fcfs",
    "kv_cache_dtype": "auto",
    "temperature": 0,
    "greedy": True,
    "enable_thinking": False,
}


def ensure_runs_dir() -> Path:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    return RUNS_DIR
