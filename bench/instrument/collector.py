"""只读插桩：GPU/RSS 采样 + 服务端指标抓取 + ResultRecord 唯一构造入口。

约束（docs/eval_harness_design.md §5）：
- 计时/统计只由本模块产生；适配器只能返回原始事件。
- 采样线程与调度线程分离；采样频率 GPU 20Hz、RSS 20Hz。
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import psutil

from bench.records.schema import ResultRecord

INSTRUMENT_VERSION = "instr/1.0"


@dataclass
class Sample:
    t_ns: int
    gpu_used_mib: Dict[int, float]
    rss_mib: float


class GpuSampler:
    """按固定间隔采样 GPU 显存（pynvml），失败时静默降级为空采样。"""

    def __init__(self, interval_s: float = 0.05, device_index: Optional[List[int]] = None):
        self.interval_s = interval_s
        self.device_index = device_index
        self.samples: List[Sample] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._nvml = None
        self._handles: Dict[int, object] = {}
        self._proc = psutil.Process()
        self._engine_pids = self._find_engine_pids()

    @staticmethod
    def _find_engine_pids() -> List[int]:
        """找 vLLM 服务进程（API server + EngineCore），用于统计引擎 RSS。"""
        pids: List[int] = []
        for proc in psutil.process_iter(["pid", "cmdline"]):
            try:
                cmd = " ".join(proc.info.get("cmdline") or [])
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            if "vllm serve" in cmd or "VLLM::EngineCore" in cmd or "/vllm/entrypoints" in cmd:
                pids.append(proc.info["pid"])
        return pids

    def _rss_mib(self) -> float:
        total = 0.0
        for pid in self._engine_pids:
            try:
                total += psutil.Process(pid).memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        if total:
            return total / (1024**2)
        return self._proc.memory_info().rss / (1024**2)

    def _init_nvml(self) -> bool:
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            count = pynvml.nvmlDeviceGetCount()
            idxs = self.device_index if self.device_index is not None else list(range(count))
            for i in idxs:
                self._handles[i] = pynvml.nvmlDeviceGetHandleByIndex(i)
            return bool(self._handles)
        except Exception:
            self._nvml = None
            return False

    def start(self) -> None:
        self.samples = []
        self._stop.clear()
        self._init_nvml()
        self._thread = threading.Thread(target=self._loop, name="gpu-sampler", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            used: Dict[int, float] = {}
            if self._nvml is not None:
                for i, h in self._handles.items():
                    try:
                        used[i] = self._nvml.nvmlDeviceGetMemoryInfo(h).used / (1024**2)
                    except Exception:
                        pass
            try:
                rss = self._rss_mib()
            except Exception:
                rss = 0.0
            self.samples.append(Sample(time.monotonic_ns(), used, rss))
            self._stop.wait(self.interval_s)

    def stop(self) -> Dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
        if not self.samples:
            return {"显存峰值": None, "显存均值": None, "CPU峰值": None}
        per_gpu_peak = {}
        for s in self.samples:
            for i, v in s.gpu_used_mib.items():
                per_gpu_peak[i] = max(per_gpu_peak.get(i, 0.0), v)
        all_vals = [v for s in self.samples for v in s.gpu_used_mib.values()]
        return {
            "显存峰值": round(max(per_gpu_peak.values()) / 1024, 2) if per_gpu_peak else None,
            "显存均值": round(sum(all_vals) / len(all_vals) / 1024, 2) if all_vals else None,
            "CPU峰值": round(max(s.rss_mib for s in self.samples) / 1024, 2),
        }


class ResultBuilder:
    """ResultRecord 的唯一构造入口；适配器/调度器不得直接 new。"""

    def __init__(self, run_id: str):
        self.run_id = run_id
        self.instrument_run_id = f"{INSTRUMENT_VERSION}/{run_id}"

    def build(
        self,
        *,
        request_id: str,
        status: str,
        failure_reason: Optional[str],
        ttft_ms: Optional[float],
        tool_wait_ms: float,
        resume_ms: float,
        e2e_ms: float,
        mem: Dict[str, Optional[float]],
        prefix_tokens: int,
        extra: Dict,
    ) -> ResultRecord:
        result = ResultRecord(
            request_id=request_id,
            status=status,
            verify="未检",
            timing_ms={
                "首token": None if ttft_ms is None else round(ttft_ms, 2),
                "工具等待": round(tool_wait_ms, 2),
                "恢复": round(resume_ms, 2),
                "完成": round(e2e_ms, 2),
            },
            memory_gb={
                "显存峰值": mem.get("显存峰值"),
                "CPU峰值": mem.get("CPU峰值"),
            },
            cache={"精确命中token": prefix_tokens},
            transfer={"下沉_GB": 0.0, "取回_GB": 0.0, "重叠比例": 0.0},
            failure_reason=failure_reason,
            extra={
                "运行": self.instrument_run_id,
                "重复序号": extra.get("repeat"),
                "负载": extra.get("load_type"),
                "并发": extra.get("concurrency"),
                "输出token": extra.get("output_tokens"),
                "ITL_P50": extra.get("itl_p50"),
                "ITL_P99": extra.get("itl_p99"),
                "ITL均值": extra.get("itl_mean"),
                "显存均值_GB": mem.get("显存均值"),
                "引擎": extra.get("engine"),
                "输出sha256": extra.get("output_sha256"),
                "备注": extra.get("note", ""),
            },
            instrument_run_id=self.instrument_run_id,
        )
        result.validate()
        return result


def scrape_metrics(base_url: str, timeout: float = 5.0) -> Dict[str, float]:
    """抓 vLLM /metrics 里的前缀缓存计数（用于交叉校验）。"""
    import urllib.request

    out: Dict[str, float] = {}
    try:
        with urllib.request.urlopen(f"{base_url}/metrics", timeout=timeout) as r:
            text = r.read().decode("utf-8", "ignore")
    except Exception:
        return out
    for line in text.splitlines():
        if line.startswith("vllm:prefix_cache_hits_total"):
            out["hits"] = out.get("hits", 0.0) + float(line.rsplit(" ", 1)[-1])
        elif line.startswith("vllm:prefix_cache_queries_total"):
            out["queries"] = out.get("queries", 0.0) + float(line.rsplit(" ", 1)[-1])
    return out