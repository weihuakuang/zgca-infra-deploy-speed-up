"""性能代理模型（CONTRACT.md §5.5 C）。

目标：在 GPU 之外，用历史 ``RunRecord`` 预测候选策略的性能，供
``Proposer.rank`` / ``loop`` 做低成本排序。

设计取舍：
- 第一版实现是 **参数空间加权 kNN 回归**：6 个搜索字段归一化后算欧氏距离，
  按 ``1/(eps + d)`` 加权，历史 ``ts`` 新旧做轻微衰减；每个指标单独回归，
  因此某条记录缺 ``ttft_p99`` 不会污染其它指标。
- 没有任何可用数据（或某指标完全无邻居）时退回解析启发式
  ``heuristic_predict``，并把 ``uncertainty`` 抬高到 >= 0.6，避免“假精确”。
- 接口只有 ``fit / predict / save / load``，实现内部不暴露 numpy 依赖，
  后续换成 GBDT / GP 时只要保持这三个方法即可（见 ``SurrogateModel``）。
- 预测是纯函数：不读 GPU、不读网络、不写盘；同一模型状态 + 同一候选
  永远得到同一结果，方便复现与单测。

单位约定（和 ``contracts`` / fake 数据一致）：
- ``e2e_p99`` / ``ttft_p99``：毫秒
- ``throughput_rps``：请求/秒
- ``vram_peak_gb``：GiB
- ``uncertainty`` / ``fail_risk`` / ``score``：无量纲
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

from autotune import config
from autotune.contracts import VERDICT_OK, Candidate, Policy, RunRecord

SCHEMA = "autotune.surrogate/1"
DEFAULT_K = 5
FAIL_K = 8
WORKLOAD_PENALTY = 1.35
EPS = 1e-6

METRIC_KEYS = ("e2e_p99", "ttft_p99", "vram_peak_gb", "throughput_rps")
LOWER_IS_BETTER = ("e2e_p99", "ttft_p99", "vram_peak_gb")

# 和 propose.py §4.3 的 kNN 权重保持一致：调度/吞吐维度权重高，开关权重低。
DEFAULT_FEATURE_WEIGHTS: Tuple[Tuple[str, float], ...] = (
    ("max_num_seqs", 1.0),
    ("gpu_memory_utilization", 0.8),
    ("max_num_batched_tokens", 0.7),
    ("block_size", 0.5),
    ("enable_prefix_caching", 0.35),
    ("kv_offloading_size_gib", 0.35),
)

_NUM_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _log2(value: float) -> float:
    return math.log(value, 2.0) if value > 0 else 0.0


def _num(value: Any) -> Optional[float]:
    """把指标值转成有限 float；无法识别返回 None（绝不抛异常）。"""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        out = float(value)
        return out if math.isfinite(out) else None
    if isinstance(value, str):
        match = _NUM_RE.search(value.replace(",", "").replace("_", ""))
        if not match:
            return None
        try:
            out = float(match.group(0))
        except ValueError:
            return None
        return out if math.isfinite(out) else None
    return None


def _as_record(item: Any) -> Optional[RunRecord]:
    """接受 RunRecord 或它的 dict 形式；其它类型返回 None。"""
    if isinstance(item, RunRecord):
        return item
    if isinstance(item, dict):
        try:
            return RunRecord.from_dict(item)
        except Exception:  # noqa: BLE001 - 历史 schema 不完整时跳过该行
            return None
    return None


def _as_candidate(item: Any) -> Candidate:
    if isinstance(item, Candidate):
        return item
    if isinstance(item, dict):
        return Candidate.from_dict(item)
    raise TypeError(f"predict 只接受 Candidate/dict，收到 {type(item).__name__}")


def _record_workload(record: RunRecord) -> str:
    workload = record.workload if isinstance(record.workload, dict) else {}
    for key in ("name", "workload", "id"):
        value = workload.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _dominant_workload(rows: Sequence[Dict[str, Any]]) -> str:
    counts: Dict[str, int] = {}
    for row in rows:
        name = row.get("workload") or ""
        if name:
            counts[name] = counts.get(name, 0) + 1
    if not counts:
        return ""
    # 平票时取字典序最小，保证确定性
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def policy_features(policy: Policy) -> Dict[str, float]:
    """把 6 个搜索字段归一化到 [0, 1]，公式与 propose.py 的 kNN 特征一致。"""
    return {
        "block_size": _clamp(_log2(float(policy.block_size) / 16.0) / 3.0),
        "max_num_seqs": _clamp((float(policy.max_num_seqs) - 32.0) / 96.0),
        "max_num_batched_tokens": _clamp(
            _log2(float(policy.max_num_batched_tokens) / 4096.0) / 2.0
        ),
        "gpu_memory_utilization": _clamp(
            (float(policy.gpu_memory_utilization) - 0.75) / 0.17
        ),
        "enable_prefix_caching": 1.0 if policy.enable_prefix_caching else 0.0,
        "kv_offloading_size_gib": _clamp(float(policy.kv_offloading_size_gib) / 16.0),
    }


def _distance(
    feat_a: Dict[str, float],
    feat_b: Dict[str, float],
    weights: Sequence[Tuple[str, float]],
) -> float:
    total = 0.0
    weight_sum = 0.0
    for name, weight in weights:
        total += weight * (feat_a.get(name, 0.0) - feat_b.get(name, 0.0)) ** 2
        weight_sum += weight
    return math.sqrt(total / weight_sum) if weight_sum else 0.0


# ---------------------------------------------------------------------------
# 无数据时的解析启发式（只用于排序/补洞，不是性能承诺）
# ---------------------------------------------------------------------------
def heuristic_predict(policy: Policy, vram_gb: float = 80.0) -> Dict[str, float]:
    """粗略的解析式估计；缺数据或某指标没有邻居时用它补洞。"""
    vram_gb = float(vram_gb or 80.0)
    util = float(policy.gpu_memory_utilization)
    kv_pool_gib = max(0.1, vram_gb * util - 16.4 - 3.0)
    cap = kv_pool_gib * (1024.0 ** 3) / (147456.0 * 8192.0)

    seqs = float(policy.max_num_seqs)
    effective = max(1.0, min(seqs, cap))
    seq_ratio = effective / 64.0
    prefix = 1.06 if policy.enable_prefix_caching else 1.0
    offload = float(policy.kv_offloading_size_gib)
    offload_thr = 0.94 if offload > 0 else 1.0
    batch_eff = (8192.0 / max(4096.0, float(policy.max_num_batched_tokens))) ** 0.12
    thrash = 0.85 if cap < seqs else 1.0

    throughput = 22.0 * (0.45 + 0.55 * seq_ratio) * prefix * offload_thr * batch_eff * thrash
    throughput = max(0.5, throughput)

    ttft_ms = (0.38 + 0.011 * effective) * 1000.0
    ttft_ms *= 0.88 if policy.enable_prefix_caching else 1.06
    ttft_ms += 100.0 * offload / 8.0
    ttft_ms = max(20.0, ttft_ms)

    out_per_stream = max(1.0, throughput * 256.0 / max(1.0, effective))
    e2e_ms = ttft_ms + 1250.0 * 256.0 / out_per_stream
    if offload > 0:
        e2e_ms *= 1.04
    e2e_ms = max(ttft_ms, e2e_ms)

    vram = vram_gb * util + 0.8 * offload
    return {
        "e2e_p99": e2e_ms,
        "ttft_p99": ttft_ms,
        "throughput_rps": throughput,
        "vram_peak_gb": vram,
    }


# ---------------------------------------------------------------------------
# 批内归一化打分（越小越好 vs 越大越好混合）
# ---------------------------------------------------------------------------
def _reference(predicted: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    ref: Dict[str, float] = {}
    for metric in LOWER_IS_BETTER:
        values = [
            float(p[metric])
            for p in predicted
            if _num(p.get(metric)) is not None and float(p[metric]) > 0
        ]
        ref[metric] = min(values) if values else 1.0
    tps = [
        float(p["throughput_rps"])
        for p in predicted
        if _num(p.get("throughput_rps")) is not None and float(p["throughput_rps"]) > 0
    ]
    ref["throughput_rps"] = max(tps) if tps else 1.0
    return ref


def _score(predicted: Dict[str, Any], ref: Dict[str, float]) -> float:
    tp = float(_num(predicted.get("throughput_rps")) or 0.0)
    e2e = float(_num(predicted.get("e2e_p99")) or ref["e2e_p99"])
    ttft = float(_num(predicted.get("ttft_p99")) or ref["ttft_p99"])
    vram = float(_num(predicted.get("vram_peak_gb")) or ref["vram_peak_gb"])
    uncertainty = _clamp(float(_num(predicted.get("uncertainty")) or 0.5))
    fail_risk = _clamp(float(_num(predicted.get("fail_risk")) or 0.0))

    score = (
        1.00 * (tp / max(ref["throughput_rps"], 1e-9))
        - 0.55 * (e2e / max(ref["e2e_p99"], 1e-9))
        - 0.25 * (ttft / max(ref["ttft_p99"], 1e-9))
        - 0.25 * (vram / max(ref["vram_peak_gb"], 1e-9))
        - 0.20 * uncertainty
        - 0.30 * fail_risk
    )
    if not math.isfinite(score):
        return -1e9
    return score


# ---------------------------------------------------------------------------
# Surrogate
# ---------------------------------------------------------------------------
class Surrogate:
    """加权 kNN 性能代理；接口保持可替换（GBDT/GP 只需实现同样 4 个方法）。"""

    def __init__(
        self,
        k: int = DEFAULT_K,
        workload: Optional[str] = None,
        vram_gb: Optional[float] = None,
        epsilon: float = 0.05,
        recency_decay: float = 0.97,
        feature_weights: Optional[Sequence[Tuple[str, float]]] = None,
    ) -> None:
        self.k = max(1, int(k))
        self.epsilon = max(EPS, float(epsilon))
        self.recency_decay = _clamp(float(recency_decay), 0.5, 1.0)
        machine = getattr(config, "MACHINE", {}) or {}
        self.vram_gb = float(vram_gb if vram_gb is not None else machine.get("vram_gb", 80.0))
        self.feature_weights: Tuple[Tuple[str, float], ...] = (
            tuple(feature_weights) if feature_weights else DEFAULT_FEATURE_WEIGHTS
        )
        self._workload_pinned = workload is not None
        self.workload = workload or getattr(config, "DEFAULT_WORKLOAD", "short_chat")
        self.rows: List[Dict[str, Any]] = []
        self.fitted = False

    # -- 训练 ---------------------------------------------------------------
    def fit(self, records: List[RunRecord]) -> None:
        """用历史记录重建模型（幂等：重复 fit 会丢弃旧状态）。"""
        rows: List[Dict[str, Any]] = []
        for item in records or []:
            record = _as_record(item)
            if record is None:
                continue
            try:
                policy = Policy.from_dict(record.policy or {})
            except Exception:  # noqa: BLE001 - 坏 policy 直接跳过，不拖垮整次 fit
                continue
            raw_metrics = record.metrics if isinstance(record.metrics, dict) else {}
            metrics: Dict[str, float] = {}
            for key in METRIC_KEYS:
                value = _num(raw_metrics.get(key))
                # 非正值（0/负数）对回归没有意义，按缺失处理
                if value is not None and value > 0:
                    metrics[key] = value
            rows.append(
                {
                    "run_id": str(record.run_id),
                    "ts": str(record.ts or ""),
                    "verdict": str(record.verdict or ""),
                    "workload": _record_workload(record),
                    "features": policy_features(policy),
                    "metrics": metrics,
                    "weight": 1.0,
                }
            )

        # 有多个不同时间戳时才做时间衰减；全相同（如 fake 数据）时保持等权。
        stamps = {row["ts"] for row in rows if row["ts"]}
        if len(stamps) > 1 and all(row["ts"] for row in rows):
            rows.sort(key=lambda row: row["ts"])  # stable sort
            total = len(rows)
            for index, row in enumerate(rows):
                row["weight"] = self.recency_decay ** (total - 1 - index)

        self.rows = rows
        if not self._workload_pinned:
            dominant = _dominant_workload([row for row in rows if row["metrics"]])
            if dominant:
                self.workload = dominant
        self.fitted = True

    # -- 内部查询 -----------------------------------------------------------
    @property
    def n_rows(self) -> int:
        return len(self.rows)

    def _regression_rows(self) -> List[Dict[str, Any]]:
        ok_rows = [row for row in self.rows if row["metrics"] and row["verdict"] == VERDICT_OK]
        if ok_rows:
            return ok_rows
        # 没有一条 verdict=ok 时退一步：任何带指标的记录都可当弱标签
        return [row for row in self.rows if row["metrics"]]

    def _scored_rows(self, feat: Dict[str, float]) -> List[Tuple[float, Dict[str, Any]]]:
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for row in self.rows:
            dist = _distance(feat, row["features"], self.feature_weights)
            if row["workload"] and self.workload and row["workload"] != self.workload:
                dist *= WORKLOAD_PENALTY
            scored.append((dist, row))
        scored.sort(key=lambda item: item[0])
        return scored

    def _fail_risk_from(self, scored: Sequence[Tuple[float, Dict[str, Any]]]) -> float:
        if not scored:
            return 0.0
        near = list(scored)[: min(FAIL_K, len(scored))]
        total = 0.0
        bad = 0.0
        for dist, row in near:
            weight = float(row["weight"]) / (self.epsilon + dist)
            total += weight
            if row["verdict"] != VERDICT_OK:
                bad += weight
        if total <= 0:
            return 0.0
        return _clamp(bad / total)

    def _fail_risk(self, feat: Dict[str, float]) -> float:
        """最近邻居里非 ok 记录的加权占比；无失败样本时自然为 0。"""
        return self._fail_risk_from(self._scored_rows(feat))

    def _predict_one(self, candidate: Candidate) -> Dict[str, Any]:
        policy = candidate.policy
        feat = policy_features(policy)
        heuristic = heuristic_predict(policy, self.vram_gb)

        rows = self._regression_rows()
        if not rows:
            risk = self._fail_risk(feat)
            pred: Dict[str, Any] = {
                metric: round(float(value), 4) for metric, value in heuristic.items()
            }
            pred["uncertainty"] = 0.75
            pred["fail_risk"] = round(risk, 4)
            pred["n_neighbors"] = 0
            pred["method"] = "heuristic"
            return pred

        scored = self._scored_rows(feat)
        risk = self._fail_risk_from(scored)
        metric_ids = {id(row) for row in rows}
        metric_rows = [(dist, row) for dist, row in scored if id(row) in metric_ids]
        k = min(self.k, len(metric_rows))
        neighbors = metric_rows[:k]
        weight_pairs = [
            (float(row["weight"]) / (self.epsilon + dist), row) for dist, row in neighbors
        ]

        pred = {}
        dispersions: List[float] = []
        missing: List[str] = []
        for metric in METRIC_KEYS:
            pairs = [
                (weight, float(row["metrics"][metric]))
                for weight, row in weight_pairs
                if metric in row["metrics"]
            ]
            if not pairs:
                pred[metric] = float(heuristic[metric])
                missing.append(metric)
                continue
            weight_sum = sum(weight for weight, _ in pairs)
            if weight_sum <= 0:
                pred[metric] = float(heuristic[metric])
                missing.append(metric)
                continue
            mean = sum(weight * value for weight, value in pairs) / weight_sum
            mad = (
                sum(weight * abs(value - mean) for weight, value in pairs) / weight_sum
            )
            pred[metric] = mean
            dispersions.append(mad / max(abs(mean), 1e-6))

        nearest = neighbors[0][0] if neighbors else 1.0
        base = max(dispersions) if dispersions else 0.35
        uncertainty = base
        if len(neighbors) < 3:
            uncertainty = max(uncertainty, 0.35)
        # 离最近样本越远越不确定；缺指标再额外加一点
        uncertainty += 0.12 * (1.0 - math.exp(-max(0.0, nearest) / 0.5))
        if missing:
            uncertainty += 0.10 * len(missing) / len(METRIC_KEYS)
        pred = {metric: round(float(value), 4) for metric, value in pred.items()}
        pred["uncertainty"] = round(_clamp(uncertainty, 0.02, 1.0), 4)
        pred["fail_risk"] = round(risk, 4)
        pred["n_neighbors"] = len(neighbors)
        pred["method"] = f"knn:{len(neighbors)}"
        return pred

    # -- 预测 ---------------------------------------------------------------
    def predict(self, candidates: List[Candidate]) -> List[Dict[str, Any]]:
        """返回与输入等长的预测列表；score 是批内相对分。"""
        prepared = [_as_candidate(item) for item in (candidates or [])]
        if not prepared:
            return []
        predictions = [self._predict_one(candidate) for candidate in prepared]
        ref = _reference(predictions)
        for candidate, predicted in zip(prepared, predictions):
            score = _score(predicted, ref)
            if not candidate.valid:
                score -= 10.0
            predicted["score"] = round(score, 6)
        return predictions

    # -- 持久化 -------------------------------------------------------------
    def save(self, path: Any) -> None:
        path = Path(path)
        if str(path.parent) not in ("", "."):
            path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": SCHEMA,
            "k": self.k,
            "epsilon": self.epsilon,
            "recency_decay": self.recency_decay,
            "vram_gb": self.vram_gb,
            "workload": self.workload,
            "workload_pinned": self._workload_pinned,
            "feature_weights": [[name, weight] for name, weight in self.feature_weights],
            "fitted": self.fitted,
            "rows": [
                {
                    "run_id": row["run_id"],
                    "ts": row["ts"],
                    "verdict": row["verdict"],
                    "workload": row["workload"],
                    "features": dict(row["features"]),
                    "metrics": dict(row["metrics"]),
                    "weight": float(row["weight"]),
                }
                for row in self.rows
            ],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Any) -> "Surrogate":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("rows"), list):
            raise ValueError(f"不是合法的 surrogate 文件: {path}")
        if raw.get("schema") and raw["schema"] != SCHEMA:
            raise ValueError(f"surrogate schema 不匹配: {raw.get('schema')} != {SCHEMA}")

        weights = raw.get("feature_weights")
        parsed_weights: Optional[Sequence[Tuple[str, float]]] = None
        if isinstance(weights, list):
            pairs: List[Tuple[str, float]] = []
            for item in weights:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    name, weight = item
                    value = _num(weight)
                    if isinstance(name, str) and value is not None:
                        pairs.append((name, float(value)))
            if pairs:
                parsed_weights = pairs

        kwargs: Dict[str, Any] = {"k": raw.get("k", DEFAULT_K)}
        if parsed_weights:
            kwargs["feature_weights"] = parsed_weights
        for key in ("epsilon", "recency_decay", "vram_gb"):
            value = _num(raw.get(key))
            if value is not None:
                kwargs[key] = float(value)
        obj = cls(**kwargs)
        obj._workload_pinned = bool(raw.get("workload_pinned", False))
        obj.workload = str(raw.get("workload") or obj.workload)

        rows: List[Dict[str, Any]] = []
        for item in raw["rows"]:
            if not isinstance(item, dict):
                continue
            features = item.get("features")
            if not isinstance(features, dict):
                continue
            clean_features = {
                str(key): float(value)
                for key, value in features.items()
                if _num(value) is not None
            }
            metrics_raw = item.get("metrics")
            metrics: Dict[str, float] = {}
            if isinstance(metrics_raw, dict):
                for key in METRIC_KEYS:
                    value = _num(metrics_raw.get(key))
                    if value is not None and value > 0:
                        metrics[key] = value
            weight = _num(item.get("weight"))
            rows.append(
                {
                    "run_id": str(item.get("run_id", "")),
                    "ts": str(item.get("ts", "")),
                    "verdict": str(item.get("verdict", "")),
                    "workload": str(item.get("workload", "")),
                    "features": clean_features,
                    "metrics": metrics,
                    "weight": float(weight) if weight is not None and weight > 0 else 1.0,
                }
            )
        obj.rows = rows
        obj.fitted = bool(raw.get("fitted", True))
        return obj

    # -- 可观测性 -----------------------------------------------------------
    def summary(self) -> Dict[str, Any]:
        return {
            "schema": SCHEMA,
            "k": self.k,
            "workload": self.workload,
            "vram_gb": self.vram_gb,
            "n_rows": len(self.rows),
            "n_metric_rows": len(self._regression_rows()),
            "n_fail_rows": sum(1 for row in self.rows if row["verdict"] != VERDICT_OK),
            "fitted": self.fitted,
            "method": "knn",
        }


# ---------------------------------------------------------------------------
# 可替换实现的最小协议（GBDT/GP 对齐用）
# ---------------------------------------------------------------------------
@runtime_checkable
class SurrogateModel(Protocol):
    """``Proposer.rank`` / ``loop`` 只依赖这三个方法。"""

    def fit(self, records: List[RunRecord]) -> None:
        ...

    def predict(self, candidates: List[Candidate]) -> List[Dict[str, Any]]:
        ...

    def save(self, path: Any) -> None:
        ...


__all__ = [
    "Surrogate",
    "SurrogateModel",
    "heuristic_predict",
    "policy_features",
    "METRIC_KEYS",
    "DEFAULT_K",
]
