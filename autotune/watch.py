"""等卡 watcher：GPU 空闲后自动跑 autotune MVP。

安全原则：
- 只读 nvidia-smi，不 kill 任何进程；
- 连续 N 次采样都空闲才算空闲（默认 3 次 × 60s）；
- 启动前再跑一次 runtime_guard.preflight（显存/端口/冻结）；
- 单实例锁，避免重复 watcher；
- 等待超时自动退出，不会无限挂机。

用法（在 54153 上）：
  source bench/scripts/env_54153.sh
  nohup setsid $ZGCA_VLLM_PY -m autotune.watch \
    --gpus 0,1 --timeout-hours 24 --interval-s 60 --stable-checks 3 \
    > autotune/runs/watch_console.log 2>&1 &

干跑（只观察，不启动）：
  python -m autotune.watch --once
  python -m autotune.watch --dry-run --interval-s 10
"""
from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from autotune import config, runtime_guard

LOG = logging.getLogger("autotune.watch")

DEFAULT_GPUS = "0,1"
DEFAULT_INTERVAL_S = 60
DEFAULT_STABLE_CHECKS = 3
DEFAULT_TIMEOUT_H = 24.0
DEFAULT_MAX_USED_MIB = 5 * 1024
DEFAULT_MAX_UTIL = 5
# 允许已知的 1–2 GB keep-alive 残留；真正的业务进程会先把 memory.used 顶上去。
DEFAULT_MAX_APP_MIB = 2 * 1024
DEFAULT_PORT_BASE = 8010


# ---------------------------------------------------------------------------
# nvidia-smi 解析
# ---------------------------------------------------------------------------
@dataclass
class GpuStatus:
    index: int
    uuid: str
    memory_used_mib: int
    utilization: int
    apps_mib: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "uuid": self.uuid,
            "memory_used_mib": self.memory_used_mib,
            "utilization": self.utilization,
            "apps_mib": self.apps_mib,
        }


def parse_gpu_query(text: str) -> List[GpuStatus]:
    """解析 `index,uuid,memory.used,utilization.gpu` 的 CSV 输出。"""
    out: List[GpuStatus] = []
    for line in (text or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            index = int(parts[0])
            memory = int(float(parts[2]))
            util = int(float(parts[3]))
        except ValueError:
            continue
        out.append(GpuStatus(index=index, uuid=parts[1], memory_used_mib=memory,
                             utilization=util))
    return out


def parse_compute_apps(text: str) -> Dict[str, int]:
    """解析 `gpu_uuid,pid,used_memory`，返回每个 GPU UUID 的应用显存合计。"""
    totals: Dict[str, int] = {}
    for line in (text or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        uuid = parts[0]
        try:
            used = int(float(parts[2]))
        except ValueError:
            continue
        totals[uuid] = totals.get(uuid, 0) + used
    return totals


def _run_nvidia_smi(args: Sequence[str], timeout: int = 10) -> str:
    try:
        proc = subprocess.run(
            ["nvidia-smi", *args], capture_output=True, text=True, timeout=timeout
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if proc.returncode != 0:
        return ""
    return proc.stdout or ""


def sample_gpus(gpus: Optional[Sequence[int]] = None) -> List[GpuStatus]:
    """采样一次 GPU 状态；nvidia-smi 不可用返回空列表。"""
    wanted = set(int(g) for g in (gpus or []))
    text = _run_nvidia_smi(
        ["--query-gpu=index,uuid,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"]
    )
    statuses = parse_gpu_query(text)
    apps_text = _run_nvidia_smi(
        ["--query-compute-apps=gpu_uuid,pid,used_memory",
         "--format=csv,noheader,nounits"]
    )
    apps = parse_compute_apps(apps_text)
    out: List[GpuStatus] = []
    for status in statuses:
        if wanted and status.index not in wanted:
            continue
        status.apps_mib = int(apps.get(status.uuid, 0))
        out.append(status)
    out.sort(key=lambda item: item.index)
    return out


def is_free(
    status: GpuStatus,
    max_used_mib: int = DEFAULT_MAX_USED_MIB,
    max_util: int = DEFAULT_MAX_UTIL,
    max_app_mib: int = DEFAULT_MAX_APP_MIB,
) -> bool:
    """显存、利用率、应用显存三个条件同时满足才算空闲。"""
    return (
        status.memory_used_mib <= max_used_mib
        and status.utilization <= max_util
        and status.apps_mib <= max_app_mib
    )


def select_free(
    statuses: Sequence[GpuStatus],
    max_used_mib: int = DEFAULT_MAX_USED_MIB,
    max_util: int = DEFAULT_MAX_UTIL,
    max_app_mib: int = DEFAULT_MAX_APP_MIB,
) -> Optional[GpuStatus]:
    """返回空闲 GPU 中显存占用最低的一张；没有则 None。"""
    candidates = [
        s for s in statuses
        if is_free(s, max_used_mib=max_used_mib, max_util=max_util, max_app_mib=max_app_mib)
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda item: (item.memory_used_mib, item.index))


# ---------------------------------------------------------------------------
# 命令构造 / 状态文件
# ---------------------------------------------------------------------------
def build_mvp_argv(
    python: str,
    gpu: int,
    port: int,
    out_dir: Path,
    *,
    workload: str = "short_chat",
    budget_min: int = 90,
    seed: int = 42,
    n: int = 24,
    top: int = 5,
    trace: str = "",
    limit: int = 120,
    no_sanity: bool = True,
    model: str = "",
    vllm_bin: str = "",
    root: str = "",
    fake: bool = False,
) -> List[str]:
    out_dir = Path(out_dir)
    cmd = [
        python, "-m", "autotune", "mvp",
        "--workload", workload,
        "--gpu", str(gpu),
        "--port", str(port),
        "--budget-min", str(budget_min),
        "--seed", str(seed),
        "--n", str(n),
        "--top", str(top),
        "--limit", str(limit),
        "--db", str(out_dir / "mvp.db"),
        "--out", str(out_dir / "report.md"),
        "--candidates-out", str(out_dir / "candidates.json"),
    ]
    if trace:
        cmd += ["--trace", trace]
    if no_sanity:
        cmd.append("--no-sanity")
    if model:
        cmd += ["--model", model]
    if vllm_bin:
        cmd += ["--vllm-bin", vllm_bin]
    if root:
        cmd += ["--root", root]
    if fake:
        cmd.append("--fake")
    return cmd


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def _acquire_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise RuntimeError(f"已有 watcher 在运行（锁文件 {path}）")
    handle.seek(0)
    handle.truncate()
    handle.write(f"pid={os.getpid()} ts={time.time():.0f}\n")
    handle.flush()
    return handle


def _setup_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    LOG.setLevel(logging.INFO)
    LOG.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    LOG.addHandler(fh)
    LOG.addHandler(sh)


def _close_logging() -> None:
    for handler in list(LOG.handlers):
        try:
            handler.close()
        except OSError:
            pass
    LOG.handlers.clear()


def _release_lock(handle) -> None:
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    handle.close()


def _format_status(statuses: Sequence[GpuStatus]) -> str:
    if not statuses:
        return "nvidia-smi 不可用或没有目标 GPU"
    return " | ".join(
        f"GPU{s.index} {s.memory_used_mib}MiB util={s.utilization}% apps={s.apps_mib}MiB"
        for s in statuses
    )


def _choose_port(port_base: int, gpu: int, attempts: int = 5) -> int:
    """优先 port_base+gpu，被占则向后找。"""
    for i in range(attempts):
        port = int(port_base) + int(gpu) + i * 10
        if runtime_guard.port_free(port):
            return port
    return int(port_base) + int(gpu)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="autotune.watch", description="等 GPU 空闲后自动跑 MVP")
    p.add_argument("--gpus", default=DEFAULT_GPUS, help="逗号分隔，例如 0,1")
    p.add_argument("--interval-s", type=int, default=DEFAULT_INTERVAL_S)
    p.add_argument("--stable-checks", type=int, default=DEFAULT_STABLE_CHECKS,
                   help="连续多少次空闲才算空闲")
    p.add_argument("--timeout-hours", type=float, default=DEFAULT_TIMEOUT_H)
    p.add_argument("--max-used-mib", type=int, default=DEFAULT_MAX_USED_MIB)
    p.add_argument("--max-util", type=int, default=DEFAULT_MAX_UTIL)
    p.add_argument("--max-app-mib", type=int, default=DEFAULT_MAX_APP_MIB)
    p.add_argument("--port-base", type=int, default=DEFAULT_PORT_BASE)
    p.add_argument("--once", action="store_true", help="只采样一次并退出")
    p.add_argument("--dry-run", action="store_true", help="检测到空闲后只打印命令，不启动")
    p.add_argument("--fake", action="store_true", help="用 fake evaluator 验证 watcher 流程")
    p.add_argument("--runs-root", default=str(config.RUNS_DIR))
    p.add_argument("--workload", default=config.DEFAULT_WORKLOAD)
    p.add_argument("--budget-min", type=int, default=config.DEFAULT_BUDGET_MIN)
    p.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    p.add_argument("--n", type=int, default=config.DEFAULT_N)
    p.add_argument("--top", type=int, default=config.DEFAULT_TOP_K)
    p.add_argument("--trace", default=str(config.DEFAULT_TRACE))
    p.add_argument("--limit", type=int, default=config.DEFAULT_TRACE_LIMIT)
    p.add_argument("--sanity", action="store_true", help="打开 4 条 sanity 检查（默认关闭）")
    p.add_argument("--model", default=os.environ.get("ZGCA_MODEL", ""))
    p.add_argument("--vllm-bin", default=os.environ.get("ZGCA_VLLM_BIN", ""))
    p.add_argument("--root", default=os.environ.get("ZGCA_ROOT", ""))
    p.add_argument("--python", default=sys.executable)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    runs_root = Path(args.runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = runs_root / f"watch_{stamp}.log"
    status_path = runs_root / "watch_status.json"

    try:
        lock = _acquire_lock(runs_root / ".watch.lock")
    except RuntimeError as exc:
        print(f"[watch] {exc}", file=sys.stderr)
        return 3
    _setup_logging(log_path)

    gpus = [int(x.strip()) for x in str(args.gpus).split(",") if x.strip()]
    LOG.info("watch start: gpus=%s interval=%ss stable=%s timeout=%.1fh",
             gpus, args.interval_s, args.stable_checks, args.timeout_hours)
    LOG.info("thresholds: used<=%sMiB util<=%s%% apps<=%sMiB",
             args.max_used_mib, args.max_util, args.max_app_mib)

    state: Dict[str, Any] = {
        "started_at": _utc_now(),
        "pid": os.getpid(),
        "log": str(log_path),
        "gpus": gpus,
        "state": "waiting",
        "samples": 0,
    }
    _write_json(status_path, state)

    if args.once:
        statuses = sample_gpus(gpus)
        LOG.info("sample: %s", _format_status(statuses))
        free = select_free(statuses, args.max_used_mib, args.max_util, args.max_app_mib)
        state.update({
            "state": "free" if free else "busy",
            "sample": [s.to_dict() for s in statuses],
            "free_gpu": free.index if free else None,
        })
        _write_json(status_path, state)
        _close_logging()
        _release_lock(lock)
        return 0 if free else 1

    started = time.monotonic()
    streak: Dict[int, int] = {g: 0 for g in gpus}
    last_statuses: List[GpuStatus] = []

    try:
        while True:
            elapsed = time.monotonic() - started
            if elapsed > args.timeout_hours * 3600:
                LOG.warning("等待超时（%.1fh），退出", args.timeout_hours)
                state.update({"state": "timeout", "elapsed_s": round(elapsed, 1)})
                _write_json(status_path, state)
                return 2

            statuses = sample_gpus(gpus)
            last_statuses = statuses
            if not statuses:
                LOG.warning("nvidia-smi 不可用或没有目标 GPU，继续等待")
            else:
                LOG.info("sample: %s", _format_status(statuses))

            for gpu in gpus:
                status = next((s for s in statuses if s.index == gpu), None)
                if status is not None and is_free(
                    status, args.max_used_mib, args.max_util, args.max_app_mib
                ):
                    streak[gpu] += 1
                else:
                    streak[gpu] = 0

            ready = [g for g, count in streak.items()
                     if count >= max(1, args.stable_checks)]
            state.update({
                "state": "waiting",
                "samples": state.get("samples", 0) + 1,
                "elapsed_s": round(elapsed, 1),
                "streak": dict(streak),
                "last_sample": [s.to_dict() for s in statuses],
            })
            _write_json(status_path, state)

            if ready:
                free = select_free(statuses, args.max_used_mib, args.max_util, args.max_app_mib)
                if free is None:
                    streak = {g: 0 for g in gpus}
                    continue
                port = _choose_port(args.port_base, free.index)
                ok, msg = runtime_guard.preflight(free.index, port)
                LOG.info("GPU%s 候选就绪，port=%s，preflight: %s", free.index, port, msg)
                if not ok:
                    if "冻结校验失败" in msg:
                        state.update({"state": "preflight_failed", "error": msg})
                        _write_json(status_path, state)
                        return 4
                    streak[free.index] = 0
                    time.sleep(max(1, args.interval_s))
                    continue

                out_dir = runs_root / f"watch_run_{stamp}_gpu{free.index}"
                cmd = build_mvp_argv(
                    args.python, free.index, port, out_dir,
                    workload=args.workload,
                    budget_min=args.budget_min,
                    seed=args.seed,
                    n=args.n,
                    top=args.top,
                    trace=args.trace,
                    limit=args.limit,
                    no_sanity=not args.sanity,
                    model=args.model,
                    vllm_bin=args.vllm_bin,
                    root=args.root,
                    fake=args.fake,
                )
                LOG.info("启动: %s", " ".join(cmd))
                state.update({
                    "state": "starting",
                    "gpu": free.index,
                    "port": port,
                    "out_dir": str(out_dir),
                    "command": cmd,
                })
                _write_json(status_path, state)

                if args.dry_run:
                    LOG.info("--dry-run：不启动，退出")
                    state.update({"state": "dry_run", "command": cmd})
                    _write_json(status_path, state)
                    return 0

                out_dir.mkdir(parents=True, exist_ok=True)
                mvp_log = out_dir / "mvp_console.log"
                with open(mvp_log, "w", encoding="utf-8") as fh:
                    proc = subprocess.run(
                        cmd, cwd=str(config.ROOT), stdout=fh, stderr=subprocess.STDOUT
                    )
                LOG.info("MVP 退出码=%s，日志=%s", proc.returncode, mvp_log)
                state.update({
                    "state": "finished",
                    "exit_code": proc.returncode,
                    "mvp_log": str(mvp_log),
                    "finished_at": _utc_now(),
                })
                _write_json(status_path, state)
                return int(proc.returncode)

            time.sleep(max(1, args.interval_s))
    except KeyboardInterrupt:
        LOG.warning("收到中断，退出")
        state.update({"state": "interrupted", "last_sample": [s.to_dict() for s in last_statuses]})
        _write_json(status_path, state)
        return 130
    finally:
        _close_logging()
        _release_lock(lock)


if __name__ == "__main__":
    raise SystemExit(main())
