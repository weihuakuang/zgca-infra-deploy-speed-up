"""候选评估器：fake 离线闭环 + 真机 vLLM 评估。

真实路径（CONTRACT.md §4.6）：
preflight → gpu_lock → 写 configs/engine/mvp_<id>.json → 白名单校验 →
启动 engine.runtime.launch（解析 stdout 的 pid=）→ 轮询 /v1/models（240s）→
可选 sanity（4 条固定 prompt，greedy）→ bench.scripts.run_baseline →
解析 <label>_summary.json → finally killpg（SIGTERM → 10s → SIGKILL）。

失败分类：boot_fail / oom / timeout / lossless_fail / invalid；预算耗尽后 skipped。
外部命令全部带 timeout；任何异常都会 teardown 引擎进程组。
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from autotune import config, runtime_guard
from autotune.contracts import (
    SOURCE_BASELINE,
    VERDICT_BOOT_FAIL,
    VERDICT_INVALID,
    VERDICT_LOSSLESS_FAIL,
    VERDICT_OK,
    VERDICT_OOM,
    VERDICT_SKIPPED,
    VERDICT_TIMEOUT,
    Candidate,
    EvalResult,
    Policy,
)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
REQUIRED_METRICS = (
    "ttft_p50",
    "ttft_p99",
    "e2e_p50",
    "e2e_p99",
    "throughput_rps",
    "output_tps",
    "itl_mean",
    "vram_peak_gb",
    "failures",
    "boot_s",
    "sanity_lossless",
)

VRAM_GB = 80.0                 # A100-80GB（config.MACHINE）
READY_TIMEOUT_S = 240.0        # /v1/models 就绪上限
LAUNCH_TIMEOUT_S = 120.0       # engine.runtime.launch 自身（只 fork 不等待）
MIN_RUN_S = 30.0               # 剩余预算低于此值不再开新候选
TEARDOWN_GRACE_S = 10.0        # SIGTERM 后等待秒数
GPU_RELEASE_WAIT_S = 30.0      # 等显存回落，避免下一个 preflight 误判
SANITY_TIMEOUT_S = 60.0
SANITY_MAX_TOKENS = 8
DEFAULT_CONCURRENCY = 64
DEFAULT_WARMUP = 8
DEFAULT_REPEAT = 1

OOM_MARKERS = (
    "out of memory",
    "cuda out of memory",
    "cuda error: out of memory",
    "torch.cuda.outofmemoryerror",
    "oom-kill",
)

# 4 条固定 prompt：greedy + ignore_eos，输出长度固定，便于逐字比对
SANITY_PROMPTS: Tuple[str, ...] = (
    "Hello, who are you?",
    "The capital of France is",
    "def add(a, b):\n    return",
    "Q: 1+1=? A:",
)

__all__ = [
    "Evaluator",
    "REQUIRED_METRICS",
    "SANITY_PROMPTS",
    "fake_evaluate",
    "is_baseline_candidate",
    "run_candidates",
]


# ---------------------------------------------------------------------------
# 内部异常：带 verdict 的分类中断
# ---------------------------------------------------------------------------
class _EvalFailure(Exception):
    def __init__(self, verdict: str, message: str) -> None:
        super().__init__(message)
        self.verdict = verdict


def _safe_id(text: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_.-]+", "_", str(text or "")).strip("._-")
    return (cleaned or "cand")[:48]


def _num(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value
    return None


def _read_tail(path: Path, max_chars: int = 4000) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return text[-max_chars:]


def _has_oom(text: str) -> bool:
    low = (text or "").lower()
    return any(marker in low for marker in OOM_MARKERS)


def classify_boot_failure(log_text: str, reason: str = "") -> str:
    """启动/就绪失败 → oom（日志含显存不足）或 boot_fail。"""
    if _has_oom(log_text or ""):
        return VERDICT_OOM
    return VERDICT_BOOT_FAIL


def _resolve_model(model: Optional[str]) -> str:
    """launch 需要模型路径；__main__ 默认传 served name，这里优先环境变量。"""
    env_model = os.environ.get("ZGCA_MODEL", "")
    if not model:
        return env_model or config.MODEL_NAME
    if model == config.MODEL_NAME and env_model:
        return env_model
    return model


def _resolve_vllm_bin(vllm_bin: Optional[str]) -> str:
    if vllm_bin:
        return vllm_bin
    return os.environ.get("ZGCA_VLLM_BIN", "") or "vllm"


def _resolve_root(root: Optional[str]) -> str:
    return root if root else os.environ.get("ZGCA_ROOT", "")


_DEFAULT_POLICY = Policy()


def is_baseline_candidate(candidate: Candidate) -> bool:
    """baseline 判定：显式 source=baseline，或 policy 就是契约里的基线 anchor。

    Agent B 的 anchor 可能标成 `anchor` 而不是 `baseline`，所以这里不能只看 source。
    """
    if candidate.source == SOURCE_BASELINE:
        return True
    try:
        return candidate.policy.to_dict() == _DEFAULT_POLICY.to_dict()
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 汇总解析
# ---------------------------------------------------------------------------
def metrics_from_summary(summary: Dict[str, Any], boot_s: Optional[float],
                         sanity_lossless: Optional[bool]) -> Dict[str, Any]:
    """把 bench 的中文键 summary 归一化成 RunRecord 的英文指标键。"""
    summary = summary or {}
    ttft = summary.get("首token_ms") or {}
    e2e = summary.get("完成_ms") or {}
    failures = summary.get("失败数")
    if failures is None:
        break_down = summary.get("失败归因") or {}
        failures = int(sum(break_down.values())) if isinstance(break_down, dict) else 0
    return {
        "ttft_p50": _num(ttft.get("p50")),
        "ttft_p99": _num(ttft.get("p99")),
        "e2e_p50": _num(e2e.get("p50")),
        "e2e_p99": _num(e2e.get("p99")),
        "throughput_rps": _num(summary.get("请求吞吐_rps")),
        "output_tps": _num(summary.get("输出token吞吐_tps")),
        "itl_mean": _num(summary.get("ITL均值_中位", summary.get("ITL均值"))),
        "vram_peak_gb": _num(summary.get("显存峰值_GB")),
        "failures": int(failures or 0),
        "boot_s": round(float(boot_s), 1) if boot_s is not None else None,
        "sanity_lossless": sanity_lossless,
    }


# ---------------------------------------------------------------------------
# fake 评估：确定性公式，Day 1 离线闭环用
# ---------------------------------------------------------------------------
def _fake_metrics(policy: Policy) -> Dict[str, Any]:
    seqs = float(policy.max_num_seqs)
    batch = float(policy.max_num_batched_tokens)
    block = float(policy.block_size)
    util = float(policy.gpu_memory_utilization)
    offload = float(policy.kv_offloading_size_gib)

    conc_gain = (max(seqs, 1.0) / 64.0) ** 0.55
    batch_gain = (max(batch, 1.0) / 8192.0) ** 0.15
    mem_gain = (max(util, 0.01) / 0.85) ** 0.25
    block_penalty = 1.0 + 0.02 * (block - 16.0) / 16.0
    prefix_gain = 0.88 if policy.enable_prefix_caching else 1.0
    offload_penalty = 1.0 + 0.05 * (offload / 8.0)

    e2e_p99 = (4200.0 * block_penalty * prefix_gain * offload_penalty
               / (conc_gain * batch_gain * mem_gain))
    e2e_p50 = e2e_p99 * 0.55
    ttft_p50 = e2e_p99 * 0.10
    ttft_p99 = e2e_p99 * 0.22
    itl_mean = max(2.0, e2e_p50 / 180.0)
    throughput_rps = 64.0 / max(e2e_p50 / 1000.0, 1e-6)
    output_tps = throughput_rps * 180.0
    vram_peak_gb = min(VRAM_GB - 0.5, VRAM_GB * util + 1.2)
    boot_s = 38.0 + 6.0 * (util - 0.85) / 0.07 + 0.4 * offload / 8.0

    return {
        "ttft_p50": round(ttft_p50, 1),
        "ttft_p99": round(ttft_p99, 1),
        "e2e_p50": round(e2e_p50, 1),
        "e2e_p99": round(e2e_p99, 1),
        "throughput_rps": round(throughput_rps, 3),
        "output_tps": round(output_tps, 1),
        "itl_mean": round(itl_mean, 2),
        "vram_peak_gb": round(vram_peak_gb, 2),
        "failures": 0,
        "boot_s": round(boot_s, 1),
        "sanity_lossless": True,
    }


def fake_evaluate(candidate: Candidate, out_dir: Optional[str] = None) -> EvalResult:
    """确定性 fake 评估：只看 policy，不碰 GPU/网络。

    - 同一 policy 永远得到同一 metrics；
    - artifacts = {"fake": True}；
    - verdict = ok。
    """
    metrics = _fake_metrics(candidate.policy)
    run_id = f"fake_{_safe_id(candidate.id)}"
    artifacts: Dict[str, Any] = {"fake": True}
    if out_dir:
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        path = target / f"{_safe_id(candidate.id)}_fake_result.json"
        path.write_text(
            json.dumps(
                {"run_id": run_id, "candidate_id": candidate.id,
                 "policy": candidate.policy.to_dict(), "metrics": metrics},
                ensure_ascii=False, indent=2, sort_keys=True,
            ) + "\n",
            encoding="utf-8",
        )
        artifacts["result_path"] = str(path)
    return EvalResult(
        run_id=run_id,
        candidate_id=candidate.id,
        verdict=VERDICT_OK,
        metrics=metrics,
        artifacts=artifacts,
        budget={"fake": True, "wall_s": 0.0, "budget_min": 0},
        argv=[],
        error="",
    )


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------
class Evaluator:
    """一次 mvp run 的评估器；预算按 Evaluator 实例的创建时间计算。"""

    def __init__(
        self,
        db_path: Any = "",
        workload: str = "short_chat",
        gpu: int = 1,
        port: int = 8010,
        budget_min: int = 90,
        trace: Optional[str] = None,
        limit: Optional[int] = None,
        mode: str = "",
        fake: bool = False,
        model: str = "",
        vllm_bin: str = "",
        root: str = "",
        *,
        config_dir: Optional[str] = None,
        runs_dir: Optional[str] = None,
        lock_path: Optional[str] = None,
        repo_root: Optional[str] = None,
        concurrency: Optional[int] = None,
        repeat: int = DEFAULT_REPEAT,
        warmup: int = DEFAULT_WARMUP,
        engine: Optional[str] = None,
        served_model: Optional[str] = None,
        sanity: bool = True,
        ready_timeout_s: float = READY_TIMEOUT_S,
        launch_timeout_s: float = LAUNCH_TIMEOUT_S,
        min_run_s: float = MIN_RUN_S,
        lock_timeout_s: float = 60.0,
        teardown_grace_s: float = TEARDOWN_GRACE_S,
        gpu_release_wait_s: float = GPU_RELEASE_WAIT_S,
    ) -> None:
        self.db_path = str(db_path) if db_path is not None else ""
        self.workload = workload
        self.gpu = int(gpu)
        self.port = int(port)
        self.budget_min = int(budget_min)
        # workload profile 提供 trace/mode/concurrency/limit；显式参数优先。
        try:
            from autotune.workloads import load_workload
            profile = load_workload(workload)
        except Exception:  # noqa: BLE001 - 未知 workload 时退回 short_chat 默认
            profile = None
        self.trace = str(trace) if trace else (
            profile.trace if profile is not None else str(config.DEFAULT_TRACE)
        )
        self.limit = int(limit) if limit is not None and int(limit) > 0 else (
            profile.limit if profile is not None else int(config.DEFAULT_TRACE_LIMIT)
        )
        self.mode = str(mode) if mode else (
            profile.mode if profile is not None else "closed"
        )
        self.fake = bool(fake)
        self.model = _resolve_model(model)
        self.vllm_bin = _resolve_vllm_bin(vllm_bin)
        self.root = _resolve_root(root)

        self.repo_root = Path(repo_root).expanduser().resolve() if repo_root else Path(config.ROOT)
        self.config_dir = (Path(config_dir) if config_dir
                           else self.repo_root / "configs" / "engine")
        self.runs_dir = (Path(runs_dir) if runs_dir
                         else self.repo_root / "autotune" / "runs")
        self.lock_path = (Path(lock_path) if lock_path
                          else self.runs_dir / f".gpu_{self.gpu}.lock")
        self.concurrency = int(concurrency) if concurrency is not None and int(concurrency) > 0 else (
            profile.concurrency if profile is not None else DEFAULT_CONCURRENCY
        )
        self.repeat = int(repeat)
        self.warmup = int(warmup)
        self.engine = engine or config.ENGINE
        self.served_model = served_model or config.MODEL_NAME
        self.sanity = bool(sanity)
        self.ready_timeout_s = float(ready_timeout_s)
        self.launch_timeout_s = float(launch_timeout_s)
        self.min_run_s = float(min_run_s)
        self.lock_timeout_s = float(lock_timeout_s)
        self.teardown_grace_s = float(teardown_grace_s)
        self.gpu_release_wait_s = float(gpu_release_wait_s)

        self._budget_s = max(0.0, self.budget_min * 60.0)
        self._started = time.monotonic()

    # -- 公共 -------------------------------------------------------------
    @property
    def base_url(self) -> str:
        return f"http://{config.SERVER_HOST}:{self.port}"

    def remaining_budget_s(self) -> float:
        return max(0.0, self._budget_s - (time.monotonic() - self._started))

    def label(self, candidate: Candidate) -> str:
        return f"mvp_{_safe_id(candidate.id)}"

    def run(self, candidates: Sequence[Candidate]) -> List[EvalResult]:
        """逐个评估；返回 list 与输入候选一一对应（顺序一致）。"""
        results: List[EvalResult] = []
        for candidate in candidates:
            try:
                if not self.fake and self.remaining_budget_s() <= self.min_run_s:
                    results.append(self._make_result(
                        candidate, VERDICT_SKIPPED, error="预算耗尽，未执行"))
                    continue
                results.append(self.evaluate(candidate))
            except Exception as exc:  # 保证 1:1，不因单个候选炸掉整轮
                results.append(self._make_result(
                    candidate, VERDICT_INVALID,
                    error=f"{type(exc).__name__}: {exc}"))
        return results

    def evaluate(self, candidate: Candidate) -> EvalResult:
        if candidate is None:
            raise ValueError("candidate 不能为空")
        if self.fake:
            return self._evaluate_fake(candidate)

        try:
            candidate.policy.validate()
        except Exception as exc:
            return self._make_result(
                candidate, VERDICT_INVALID, error=f"配置非法: {exc}")
        if not candidate.valid:
            return self._make_result(
                candidate, VERDICT_INVALID,
                error=f"候选被标记非法: {candidate.reason or 'unknown'}")

        if self.remaining_budget_s() <= self.min_run_s:
            return self._make_result(
                candidate, VERDICT_SKIPPED, error="预算耗尽，未执行")

        ok, msg = self._preflight()
        if not ok:
            return self._make_result(
                candidate, VERDICT_INVALID, error=f"preflight 失败: {msg}")

        try:
            with runtime_guard.gpu_lock(self.lock_path, timeout_s=self.lock_timeout_s):
                return self._evaluate_locked(candidate)
        except TimeoutError as exc:
            return self._make_result(
                candidate, VERDICT_TIMEOUT, error=f"GPU 锁超时: {exc}")
        except _EvalFailure as exc:
            return self._make_result(candidate, exc.verdict, error=str(exc))
        except Exception as exc:
            return self._make_result(
                candidate, VERDICT_INVALID,
                error=f"{type(exc).__name__}: {exc}")

    # -- fake -------------------------------------------------------------
    def _evaluate_fake(self, candidate: Candidate) -> EvalResult:
        out_dir = Path(self.runs_dir) / f"fake_{_safe_id(candidate.id)}"
        return fake_evaluate(candidate, out_dir=str(out_dir))

    # -- 结果构造 ---------------------------------------------------------
    def _budget_info(self) -> Dict[str, Any]:
        elapsed = max(0.0, time.monotonic() - self._started)
        remaining = max(0.0, self._budget_s - elapsed)
        return {
            "budget_min": self.budget_min,
            "budget_s": round(self._budget_s, 1),
            "wall_s": round(elapsed, 1),
            "used_min": round(elapsed / 60.0, 2),
            "remaining_min": round(remaining / 60.0, 2),
            "exhausted": remaining <= self.min_run_s,
        }

    def _make_result(
        self,
        candidate: Candidate,
        verdict: str,
        metrics: Optional[Dict[str, Any]] = None,
        artifacts: Optional[Dict[str, Any]] = None,
        argv: Optional[List[str]] = None,
        error: str = "",
    ) -> EvalResult:
        prefix = "skip" if verdict == VERDICT_SKIPPED else "mvp"
        return EvalResult(
            run_id=f"{prefix}_{_safe_id(candidate.id)}",
            candidate_id=candidate.id,
            verdict=verdict,
            metrics=dict(metrics or {}),
            artifacts=dict(artifacts or {}),
            budget=self._budget_info(),
            argv=list(argv or []),
            error=error,
        )

    # -- 真实路径 ---------------------------------------------------------
    def _preflight(self) -> Tuple[bool, str]:
        return runtime_guard.preflight(gpu=self.gpu, port=self.port)

    def _engine_log_path(self) -> Path:
        """与 engine/runtime/launch.py 的日志路径保持一致。"""
        if self.root:
            return Path(self.root) / "results" / f"engine_{self.port}.log"
        return Path("/tmp") / f"engine_{self.port}.log"

    def _verify_config(self, config_path: Path) -> Tuple[bool, str]:
        try:
            rel = str(config_path.resolve().relative_to(self.repo_root))
        except ValueError:
            rel = str(config_path)
        return runtime_guard.verify_submission([rel])

    def _start_engine(
        self, config_path: Path, run_dir: Path
    ) -> Tuple[Optional[int], List[str], int, str]:
        """调 engine.runtime.launch（只 fork 不等待），从 stdout 解析 pid=。"""
        cmd = [
            sys.executable, "-m", "engine.runtime.launch",
            "--config", str(config_path),
            "--port", str(self.port),
            "--gpu", str(self.gpu),
            "--model", self.model,
            "--vllm-bin", self.vllm_bin,
            "--root", self.root,
        ]
        try:
            proc = subprocess.run(
                cmd, cwd=str(self.repo_root), capture_output=True, text=True,
                timeout=self.launch_timeout_s,
                env=runtime_guard.no_bytecode_env(),
            )
        except subprocess.TimeoutExpired:
            return None, cmd, 124, f"engine.runtime.launch 超时（>{self.launch_timeout_s:.0f}s）"
        except OSError as exc:
            return None, cmd, 127, f"engine.runtime.launch 无法执行: {exc}"
        output = (proc.stdout or "") + (proc.stderr or "")
        match = re.search(r"pid=(\d+)", output)
        pid = int(match.group(1)) if match else None
        if pid is None and proc.returncode == 0:
            output += "\n[fail] launch 输出里没有 pid="
        return pid, cmd, proc.returncode, output

    def _pid_alive(self, pid: int) -> bool:
        if pid <= 0:
            return False
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False
        return True

    def _signal_group(self, pid: int, sig: int) -> None:
        try:
            os.killpg(pid, sig)
            return
        except (ProcessLookupError, PermissionError):
            pass
        except OSError:
            pass
        try:
            os.kill(pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            pass

    def _stop_engine(self, pid: int) -> None:
        """finally 阶段：SIGTERM → 等 10s → SIGKILL，再等显存回落。"""
        if self._pid_alive(pid):
            self._signal_group(pid, signal.SIGTERM)
            deadline = time.monotonic() + self.teardown_grace_s
            while time.monotonic() < deadline:
                if not self._pid_alive(pid):
                    break
                time.sleep(0.5)
            if self._pid_alive(pid):
                self._signal_group(pid, signal.SIGKILL)
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and self._pid_alive(pid):
                    time.sleep(0.2)
        self._wait_gpu_release()

    def _wait_gpu_release(self) -> None:
        if self.gpu_release_wait_s <= 0:
            return
        deadline = time.monotonic() + self.gpu_release_wait_s
        while time.monotonic() < deadline:
            used = runtime_guard.gpu_memory_used_mib(self.gpu)
            if used is None or used <= runtime_guard.GPU_MEM_LIMIT_MIB:
                return
            time.sleep(1.0)

    def _url_ready(self) -> bool:
        """就绪判定：HTTP 200 且 /v1/models 里出现本次的 served-model-name。"""
        try:
            with urllib.request.urlopen(f"{self.base_url}/v1/models", timeout=3) as resp:
                if resp.status != 200:
                    return False
                body = json.loads(resp.read().decode("utf-8"))
            models = body.get("data") if isinstance(body, dict) else None
            if not isinstance(models, list):
                return False
            return any(
                isinstance(item, dict) and str(item.get("id")) == self.served_model
                for item in models
            )
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def _wait_ready(self, pid: int, timeout_s: float) -> Tuple[bool, float, str]:
        """轮询 /v1/models；返回 (ready, boot_s, 失败时的日志尾部)。"""
        started = time.monotonic()
        deadline = started + max(1.0, float(timeout_s))
        log_path = self._engine_log_path()
        while True:
            if self._url_ready():
                return True, time.monotonic() - started, ""
            log_text = _read_tail(log_path)
            if _has_oom(log_text):
                return False, time.monotonic() - started, log_text
            if not self._pid_alive(pid):
                return False, time.monotonic() - started, log_text or "引擎进程已退出"
            if time.monotonic() >= deadline:
                return False, time.monotonic() - started, log_text or "就绪超时"
            time.sleep(2.0)

    def _complete(self, prompt: str) -> str:
        payload = json.dumps({
            "model": self.served_model,
            "prompt": prompt,
            "max_tokens": SANITY_MAX_TOKENS,
            "temperature": 0,
            "ignore_eos": True,
        }).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/v1/completions", data=payload,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        timeout = min(SANITY_TIMEOUT_S, max(10.0, self.remaining_budget_s()))
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        choices = body.get("choices") or []
        if not choices:
            return ""
        return str(choices[0].get("text", ""))

    def _check_sanity(self, candidate: Candidate) -> Tuple[Optional[bool], str]:
        """baseline 首次写参考，后续候选逐字比对；网络异常时返回 (None, reason)。"""
        ref_path = Path(self.runs_dir) / "sanity_reference.json"
        try:
            outputs = [self._complete(p) for p in SANITY_PROMPTS]
        except Exception as exc:
            return None, f"sanity 跳过: {type(exc).__name__}: {exc}"

        if not ref_path.is_file():
            if not is_baseline_candidate(candidate):
                return None, "无 sanity 参考（等 baseline 写入），本次不判定"
            payload = {
                "candidate_id": candidate.id,
                "source": candidate.source,
                "policy": candidate.policy.to_dict(),
                "prompts": list(SANITY_PROMPTS),
                "outputs": outputs,
            }
            ref_path.parent.mkdir(parents=True, exist_ok=True)
            ref_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            return None, f"sanity 参考已写入 {ref_path}"
        try:
            ref = json.loads(ref_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return None, f"sanity 参考不可读，跳过: {exc}"
        expected = ref.get("outputs") or []
        if len(expected) != len(outputs):
            return None, "sanity 参考条数不符，跳过"
        diffs = [i for i, (a, b) in enumerate(zip(expected, outputs))
                 if str(a or "").strip() != str(b or "").strip()]
        if diffs:
            return False, f"sanity 输出与参考不一致（prompt 序号 {diffs[:4]}）"
        return True, "sanity 一致"

    def _write_subset(self, run_dir: Path) -> Path:
        if self.limit <= 0:
            raise _EvalFailure(VERDICT_INVALID, f"limit 必须为正: {self.limit}")
        trace_path = Path(self.trace)
        if not trace_path.is_file():
            raise _EvalFailure(VERDICT_INVALID, f"trace 不存在: {trace_path}")
        lines = [l for l in trace_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not lines:
            raise _EvalFailure(VERDICT_INVALID, f"trace 为空: {trace_path}")
        subset = run_dir / "trace_subset.jsonl"
        subset.write_text("\n".join(lines[: self.limit]) + "\n", encoding="utf-8")
        return subset

    def _bench_argv(self, subset: Path, label: str, run_dir: Path,
                    timeout_s: float) -> List[str]:
        request_timeout = max(30.0, min(180.0, float(timeout_s)))
        return [
            sys.executable, "-m", "bench.scripts.run_baseline",
            "--trace", str(subset),
            "--mode", self.mode,
            "--concurrency", str(self.concurrency),
            "--repeat", str(self.repeat),
            "--label", label,
            "--out-dir", str(run_dir),
            "--no-warmup-trace",
            "--warmup", str(self.warmup),
            "--url", self.base_url,
            "--engine", self.engine,
            "--model", self.served_model,
            "--device", str(self.gpu),
            "--timeout", f"{request_timeout:.1f}",
        ]

    def _run_baseline(
        self, subset: Path, label: str, run_dir: Path, timeout_s: float
    ) -> Tuple[Optional[int], str, str, bool]:
        cmd = self._bench_argv(subset, label, run_dir, timeout_s)
        try:
            proc = subprocess.run(
                cmd, cwd=str(self.repo_root), capture_output=True, text=True,
                timeout=max(1.0, float(timeout_s)),
                env=runtime_guard.no_bytecode_env(),
            )
        except subprocess.TimeoutExpired:
            return None, "", f"run_baseline 超时（>{timeout_s:.0f}s）", True
        except OSError as exc:
            return 127, "", f"run_baseline 无法执行: {exc}", False
        return proc.returncode, proc.stdout or "", proc.stderr or "", False

    def _evaluate_locked(self, candidate: Candidate) -> EvalResult:
        run_id = f"mvp_{_safe_id(candidate.id)}"
        label = self.label(candidate)
        run_dir = Path(self.runs_dir) / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        config_path = Path(self.config_dir) / f"mvp_{_safe_id(candidate.id)}.json"

        artifacts: Dict[str, Any] = {
            "fake": False,
            "workload": self.workload,
            "config": str(config_path),
            "run_dir": str(run_dir),
        }
        try:
            runtime_guard.write_policy_config(candidate.policy, config_path)
        except Exception as exc:
            return self._make_result(
                candidate, VERDICT_INVALID, error=f"写策略配置失败: {exc}")

        ok, msg = self._verify_config(config_path)
        if not ok:
            return self._make_result(
                candidate, VERDICT_INVALID,
                artifacts=artifacts, error=f"白名单校验失败: {msg}")

        verdict = VERDICT_OK
        error = ""
        metrics: Dict[str, Any] = {}
        launch_argv: List[str] = []
        bench_argv: List[str] = []
        boot_s: Optional[float] = None
        sanity_lossless: Optional[bool] = None
        pid: Optional[int] = None

        try:
            pid, launch_argv, rc, launch_out = self._start_engine(config_path, run_dir)
            artifacts["launch_argv"] = list(launch_argv)
            if rc != 0 or pid is None:
                raise _EvalFailure(
                    classify_boot_failure(launch_out),
                    f"启动失败（launch 返回 {rc}）: {launch_out.strip()[-800:]}",
                )

            ready_timeout = max(10.0, min(self.ready_timeout_s, self.remaining_budget_s()))
            ready, boot_s, log_text = self._wait_ready(pid, ready_timeout)
            if not ready:
                raise _EvalFailure(
                    classify_boot_failure(log_text),
                    f"服务在 {boot_s:.0f}s 内未就绪: {log_text.strip()[-800:]}",
                )

            if self.sanity:
                sanity_lossless, sanity_msg = self._check_sanity(candidate)
                artifacts["sanity"] = sanity_msg
                if sanity_lossless is False:
                    raise _EvalFailure(VERDICT_LOSSLESS_FAIL, sanity_msg)

            subset = self._write_subset(run_dir)
            artifacts["trace_subset"] = str(subset)
            bench_timeout = max(self.min_run_s, self.remaining_budget_s())
            bench_argv = self._bench_argv(subset, label, run_dir, bench_timeout)
            artifacts["bench_argv"] = list(bench_argv)
            code, out, err, timed_out = self._run_baseline(
                subset, label, run_dir, bench_timeout)
            if timed_out:
                raise _EvalFailure(
                    VERDICT_TIMEOUT, f"回放超时（>{bench_timeout:.0f}s）")
            if code != 0:
                raise _EvalFailure(
                    VERDICT_INVALID,
                    f"run_baseline 退出码 {code}: {(err or out).strip()[-800:]}",
                )

            summary_path = run_dir / f"{label}_summary.json"
            artifacts["summary"] = str(summary_path)
            if not summary_path.is_file():
                raise _EvalFailure(
                    VERDICT_INVALID, f"缺少汇总文件: {summary_path}")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            metrics = metrics_from_summary(summary, boot_s, sanity_lossless)
        except _EvalFailure as exc:
            verdict, error = exc.verdict, str(exc)
        except subprocess.TimeoutExpired as exc:
            verdict, error = VERDICT_TIMEOUT, f"子命令超时: {exc}"
        except Exception as exc:
            verdict, error = VERDICT_INVALID, f"{type(exc).__name__}: {exc}"
        finally:
            if pid is not None:
                try:
                    self._stop_engine(pid)
                except Exception as exc:  # teardown 绝不能吞掉结果
                    artifacts["teardown_error"] = f"{type(exc).__name__}: {exc}"
                artifacts["teardown_pid"] = pid

        log_path = self._engine_log_path()
        if log_path.is_file():
            artifacts["engine_log"] = str(log_path)
        return self._make_result(
            candidate, verdict, metrics=metrics, artifacts=artifacts,
            argv=launch_argv or bench_argv, error=error)


# ---------------------------------------------------------------------------
# 模块级入口（__main__ 用）
# ---------------------------------------------------------------------------
def run_candidates(
    db_path: Any,
    candidates: Sequence[Candidate],
    workload: str = "short_chat",
    gpu: int = 1,
    port: int = 8010,
    budget_min: int = 90,
    trace: Optional[str] = None,
    limit: Optional[int] = None,
    mode: str = "",
    concurrency: Optional[int] = None,
    fake: bool = False,
    **kwargs: Any,
) -> List[EvalResult]:
    """评估候选列表；返回的 list 与输入候选一一对应（含 skipped）。"""
    evaluator = Evaluator(
        db_path=db_path,
        workload=workload,
        gpu=gpu,
        port=port,
        budget_min=budget_min,
        trace=trace,
        limit=limit,
        mode=mode,
        concurrency=concurrency,
        fake=fake,
        **kwargs,
    )
    return evaluator.run(list(candidates))
