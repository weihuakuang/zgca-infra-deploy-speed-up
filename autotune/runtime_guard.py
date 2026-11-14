"""运行时守卫：显存/端口/冻结区预检、白名单校验、GPU 互斥锁、策略落盘。

约束（见 CONTRACT.md §4.5）：
- 只读调用 `bench/scripts/guard_check.py` 与 `bench.guards.whitelist`，不修改 bench/**；
- 不启动 vLLM、不跑 GPU（启动由 evaluate.Evaluator 负责）；
- 所有外部命令都带 timeout，异常一律转成 `(False, reason)` 而不是抛出。
"""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Iterator, List, Optional, Tuple, Union

from autotune.config import ROOT
from autotune.contracts import Policy

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
GPU_MEM_LIMIT_MIB = 5 * 1024  # 5 GiB：超过视为卡上有别人的服务
NVIDIA_SMI_TIMEOUT_S = 10
FREEZE_TIMEOUT_S = 120
GUARD_SCRIPT = "bench/scripts/guard_check.py"
FREEZE_MANIFEST = "configs/freeze_manifest.json"

__all__ = [
    "GPU_MEM_LIMIT_MIB",
    "gpu_lock",
    "gpu_memory_used_mib",
    "no_bytecode_env",
    "port_free",
    "preflight",
    "verify_freeze",
    "verify_submission",
    "write_policy_config",
]


# ---------------------------------------------------------------------------
# 基础探测
# ---------------------------------------------------------------------------
def no_bytecode_env() -> dict:
    """返回禁写 .pyc 的环境；避免 bench/engine 的 __pycache__ 触发冻结误报。"""
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _nvidia_smi() -> Optional[str]:
    return shutil.which("nvidia-smi")


def gpu_memory_used_mib(gpu: int) -> Optional[int]:
    """返回指定 GPU 已用显存（MiB）；GPU 不存在 / nvidia-smi 不可用返回 None。"""
    exe = _nvidia_smi()
    if not exe:
        return None
    cmd = [exe, "--query-gpu=index,memory.used", "--format=csv,noheader"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=NVIDIA_SMI_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            index = int(parts[0])
        except ValueError:
            continue
        if index != gpu:
            continue
        raw = parts[1].split()[0] if parts[1].split() else parts[1]
        try:
            return int(float(raw))
        except ValueError:
            return None
    return None


def port_free(port: int) -> bool:
    """端口是否可绑定且无人监听。"""
    if not (0 < int(port) < 65536):
        return False
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", int(port)))
    except OSError:
        return False
    finally:
        sock.close()
    # 双保险：已有服务可能只 bind 在 0.0.0.0，用 connect 再确认一次
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.settimeout(0.5)
        if probe.connect_ex(("127.0.0.1", int(port))) == 0:
            return False
    except OSError:
        return False
    finally:
        probe.close()
    return True


# ---------------------------------------------------------------------------
# 冻结区 / 白名单
# ---------------------------------------------------------------------------
def verify_freeze(root: str = ".") -> Tuple[bool, str]:
    """调 guard_check.py 校验只读区 sha256 清单；返回码 0 视为通过。"""
    base = Path(root).expanduser().resolve()
    script = base / GUARD_SCRIPT
    manifest = base / FREEZE_MANIFEST
    if not script.is_file():
        return False, f"缺少冻结校验脚本: {script}"
    if not manifest.is_file():
        return False, f"缺少冻结清单: {manifest}"
    python = shutil.which("python3") or os.environ.get("PYTHON", "") or "python3"
    cmd = [python, GUARD_SCRIPT, "verify", "--manifest", FREEZE_MANIFEST,
           "--root", str(base)]
    try:
        proc = subprocess.run(cmd, cwd=str(base), capture_output=True, text=True,
                              timeout=FREEZE_TIMEOUT_S, env=no_bytecode_env())
    except FileNotFoundError:
        return False, "找不到 python3，无法执行冻结校验"
    except subprocess.TimeoutExpired:
        return False, f"冻结校验超时（>{FREEZE_TIMEOUT_S}s）"
    except OSError as exc:
        return False, f"冻结校验无法执行: {exc}"
    if proc.returncode == 0:
        lines = [l for l in (proc.stdout or "").strip().splitlines() if l.strip()]
        return True, lines[-1] if lines else "冻结校验通过"
    tail = "\n".join((proc.stdout or "").strip().splitlines()[-8:])
    if (proc.stderr or "").strip():
        tail = (tail + "\n" + (proc.stderr or "").strip())[-1200:]
    return False, tail or f"guard_check 返回 {proc.returncode}"


def verify_submission(paths: List[str]) -> Tuple[bool, str]:
    """用 bench.guards.whitelist 检查提交路径；返回越界列表。"""
    from bench.guards import whitelist

    wanted = [str(p) for p in (paths or []) if p]
    violations = whitelist.check_paths(wanted)
    if violations:
        return False, "越界路径: " + ", ".join(violations)
    return True, "白名单校验通过"


# ---------------------------------------------------------------------------
# 预检
# ---------------------------------------------------------------------------
def preflight(gpu: int = 1, port: int = 8010) -> Tuple[bool, str]:
    """GPU 空闲 + 端口空闲 + 只读区未被改动。"""
    used = gpu_memory_used_mib(gpu)
    if used is None:
        return False, f"GPU {gpu} 不存在，或 nvidia-smi 不可用"
    if used > GPU_MEM_LIMIT_MIB:
        return False, (f"GPU {gpu} 已用 {used} MiB > {GPU_MEM_LIMIT_MIB} MiB（5 GiB），"
                       "请换一张空闲卡")
    if not port_free(port):
        return False, f"端口 {port} 已被占用，请换端口或先停掉旧服务"
    ok, msg = verify_freeze(str(ROOT))
    if not ok:
        return False, f"冻结校验失败: {msg}"
    return True, f"GPU {gpu} 已用 {used} MiB，端口 {port} 空闲，冻结校验通过"


# ---------------------------------------------------------------------------
# GPU 互斥锁
# ---------------------------------------------------------------------------
@contextmanager
def gpu_lock(path: Union[str, Path], timeout_s: int = 60) -> Iterator[IO[str]]:
    """fcntl.flock 排他锁；超时抛 TimeoutError。"""
    lock_path = Path(path).expanduser()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(lock_path, "a+", encoding="utf-8")
    deadline = time.monotonic() + max(0, int(timeout_s))
    acquired = False
    try:
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"等待 GPU 锁超时（{timeout_s}s）: {lock_path}"
                    )
                time.sleep(0.2)
        try:
            handle.seek(0)
            handle.truncate()
            handle.write(f"pid={os.getpid()} ts={time.time():.0f}\n")
            handle.flush()
        except OSError:
            pass
        yield handle
    finally:
        if acquired:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        handle.close()


# ---------------------------------------------------------------------------
# 策略落盘
# ---------------------------------------------------------------------------
def write_policy_config(policy: Policy, path: Union[str, Path]) -> None:
    """把 Policy.to_dict() 写为 JSON（configs/engine/mvp_<id>.json 的格式）。

    若启用 KV offload，自动补上 vLLM 0.3x 需要的 native backend 参数；
    该字段通过 MiddlewarePolicy.extra_args 透传，不改变 Policy 契约。
    """
    policy.validate()
    payload = policy.to_dict()
    if float(policy.kv_offloading_size_gib) > 0:
        extra = list(payload.get("extra_args") or [])
        if "--kv-offloading-backend" not in extra:
            extra += ["--kv-offloading-backend", "native"]
        payload["extra_args"] = extra
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
