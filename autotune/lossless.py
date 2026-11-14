"""输出一致性（lossless）门禁：只比较已有输出，不启动 GPU。

MVP 四态（``contracts`` 里的 LOSSLESS_* 常量）：
- ``skipped``：没有参考输出（或候选没有携带输出），不下结论；
- ``pass``：与参考完全相同；
- ``tolerance``：有差异，但差异条数占比在容差内；
- ``fail``：有差异且超出容差（strict 模式下任何差异都 fail）。

真跑参考轨迹 / token 级严格门禁不在本模块内实现；调用方把参考输出以
``{"outputs": ..., "reference_id": ...}`` 形式喂进来即可，见 :meth:`LosslessGate.make_reference`。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from autotune.contracts import (
    LOSSLESS_FAIL,
    LOSSLESS_PASS,
    LOSSLESS_SKIPPED,
    LOSSLESS_TOLERANCE,
    LosslessResult,
    VERDICT_LOSSLESS_FAIL,
    VERDICT_OK,
    VERDICT_SKIPPED,
)

__all__ = [
    "LosslessGate",
    "compare_outputs",
    "lossless_verdict",
]

Outputs = Union[Sequence[Any], Dict[str, Any], str]


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------
def _validate_tolerance(tolerance: Any) -> float:
    """容差是“允许不同的条数占比”，取值 [0, 1]。"""
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
        raise ValueError(f"tolerance 必须是 [0, 1] 内的数字: {tolerance!r}")
    value = float(tolerance)
    if value < 0.0 or value > 1.0:
        raise ValueError(f"tolerance 必须在 [0, 1] 内: {tolerance!r}")
    return value


def _normalize_outputs(value: Any) -> Optional[Union[List[Any], Dict[str, Any]]]:
    """把各种输出容器归一成 list 或 dict；None 表示“没有输出”。"""
    if value is None:
        return None
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _extract_candidate_outputs(candidate: Any) -> Optional[Any]:
    """从候选/评测载荷里取输出；取不到返回 None（交给 skipped）。"""
    if candidate is None:
        return None
    if isinstance(candidate, dict):
        if "outputs" in candidate:
            return candidate["outputs"]
        if "output" in candidate:
            return candidate["output"]
        # 允许直接传 {请求ID: 输出} 映射。
        return dict(candidate)
    if isinstance(candidate, (list, tuple, str)):
        return candidate
    outputs = getattr(candidate, "outputs", None)
    if outputs is not None:
        return outputs
    return None


def _unpack_reference(reference: Any) -> Tuple[Optional[Any], str]:
    """返回 (参考输出, reference_id)。

    - ``{"outputs": ..., "reference_id": ...}`` → 取 outputs 与 id；
    - 普通 dict → 视为 {请求ID: 输出} 映射；
    - list/tuple/str → 直接当输出序列。
    """
    if isinstance(reference, dict):
        if "outputs" in reference:
            ref_id = reference.get("reference_id") or reference.get("run_id") or ""
            return reference["outputs"], str(ref_id)
        if "output" in reference:
            ref_id = reference.get("reference_id") or reference.get("run_id") or ""
            return reference["output"], str(ref_id)
        return dict(reference), ""
    return reference, ""


def _diff_detail(
    status: str,
    diffs: List[int],
    n: int,
    tolerance: float,
    first_label: str = "index",
    first_key: Any = None,
) -> str:
    ratio = (len(diffs) / n) if n else 0.0
    if status == LOSSLESS_PASS:
        return f"{n} 条输出完全一致"
    first = first_key if first_label == "key" else diffs[0] if diffs else ""
    head = f"{len(diffs)}/{n} 条不同（ratio={ratio:.4f}，tolerance={tolerance:g}）"
    if status == LOSSLESS_TOLERANCE:
        return f"{head}，在容差内接受；首个差异 {first_label}={first!r}"
    return f"{head}，超出门禁；首个差异 {first_label}={first!r}"


# ---------------------------------------------------------------------------
# 纯比较函数
# ---------------------------------------------------------------------------
def compare_outputs(a: Any, b: Any, tolerance: float = 0.0) -> Dict[str, Any]:
    """逐条比较两份输出，返回不依赖门禁实例的纯结果 dict。

    返回键：
    - ``status``：pass / tolerance / fail / skipped
    - ``diffs``：差异位置（序列用下标；映射按排序后的 key 位置）
    - ``detail``：人类可读说明
    - ``n`` / ``mismatches`` / ``ratio``：统计量

    ``tolerance`` 是“允许不同的条数占比”，0 表示必须完全一致。
    """
    tol = _validate_tolerance(tolerance)
    left = _normalize_outputs(a)
    right = _normalize_outputs(b)
    if left is None or right is None:
        return {
            "status": LOSSLESS_SKIPPED,
            "diffs": [],
            "detail": "输出缺失，无法比较",
            "n": 0,
            "mismatches": 0,
            "ratio": 0.0,
        }

    first_key: Any = None
    first_label = "index"

    if isinstance(left, dict) and isinstance(right, dict):
        keys = sorted(set(left) | set(right), key=str)
        diffs = [
            i
            for i, key in enumerate(keys)
            if key not in left or key not in right or left[key] != right[key]
        ]
        n = len(keys)
        first_label = "key"
        if diffs:
            first_key = keys[diffs[0]]
    elif isinstance(left, dict) or isinstance(right, dict):
        # 一边是映射、一边是序列，类型不一致必然 fail。
        n = max(len(left), len(right))
        diffs = [0] if n else []
        return {
            "status": LOSSLESS_FAIL,
            "diffs": diffs,
            "detail": "输出类型不一致（mapping vs sequence），无法按条对齐",
            "n": n,
            "mismatches": len(diffs),
            "ratio": 1.0 if n else 0.0,
        }
    else:
        n = max(len(left), len(right))
        diffs = [
            i
            for i in range(n)
            if i >= len(left) or i >= len(right) or left[i] != right[i]
        ]

    if not diffs:
        status = LOSSLESS_PASS
    else:
        ratio = len(diffs) / n if n else 0.0
        status = LOSSLESS_TOLERANCE if tol > 0.0 and ratio <= tol + 1e-12 else LOSSLESS_FAIL

    return {
        "status": status,
        "diffs": diffs,
        "detail": _diff_detail(
            status, diffs, n, tol, first_label=first_label, first_key=first_key
        ),
        "n": n,
        "mismatches": len(diffs),
        "ratio": (len(diffs) / n) if n else 0.0,
    }


# ---------------------------------------------------------------------------
# 门禁
# ---------------------------------------------------------------------------
class LosslessGate:
    """离线 lossless 门禁。

    ``tolerance``
        允许不同的条数占比（[0, 1]，默认 0 = 完全一致）。
    ``strict``
        严格参考接口：忽略 tolerance，任何差异都 fail。等价于
        ``LosslessGate(tolerance=0.0, strict=True)``。
    ``reference_id``
        参考来源标识；参考 dict 里带 ``reference_id`` / ``run_id`` 时优先用它的。
    """

    def __init__(
        self,
        tolerance: float = 0.0,
        reference_id: str = "",
        strict: bool = False,
    ) -> None:
        self.tolerance = _validate_tolerance(tolerance)
        self.reference_id = str(reference_id or "")
        self.strict = bool(strict)

    # -- 参考构造：给真实评估流程留的接口 --------------------------------
    def make_reference(self, outputs: Any, reference_id: str = "") -> Dict[str, Any]:
        """把 outputs 包成 check() 可直接消费的参考 dict。"""
        return {"reference_id": str(reference_id or self.reference_id), "outputs": outputs}

    # -- 主入口 -----------------------------------------------------------
    def check(self, candidate: Any, reference: Any = None) -> LosslessResult:
        """比较候选输出与参考输出。

        - ``reference is None`` → skipped（没有参考就不宣称无损）；
        - 参考存在但候选没带 outputs → skipped（配置缺失，不冒充 pass）；
        - 否则 pass / tolerance / fail 三选一。
        """
        if reference is None:
            return LosslessResult(
                status=LOSSLESS_SKIPPED,
                reference_id=self.reference_id,
                diffs=[],
                detail="未提供参考输出（strict 参考门禁未启用）",
            )

        ref_outputs, ref_id = _unpack_reference(reference)
        if ref_outputs is None:
            return LosslessResult(
                status=LOSSLESS_SKIPPED,
                reference_id=ref_id or self.reference_id,
                diffs=[],
                detail="参考缺少 outputs 字段",
            )

        cand_outputs = _extract_candidate_outputs(candidate)
        if cand_outputs is None:
            return LosslessResult(
                status=LOSSLESS_SKIPPED,
                reference_id=ref_id or self.reference_id,
                diffs=[],
                detail="候选未携带 outputs，无法比较",
            )

        tol = 0.0 if self.strict else self.tolerance
        verdict = compare_outputs(cand_outputs, ref_outputs, tolerance=tol)
        return LosslessResult(
            status=verdict["status"],
            reference_id=ref_id or self.reference_id,
            diffs=list(verdict["diffs"]),
            detail=str(verdict["detail"]),
        )

    def check_strict(self, candidate: Any, reference: Any = None) -> LosslessResult:
        """strict 便捷入口：忽略本实例 tolerance，等价于严格参考门禁。"""
        return LosslessGate(
            tolerance=0.0,
            reference_id=self.reference_id,
            strict=True,
        ).check(candidate, reference)

    def __repr__(self) -> str:  # pragma: no cover - 仅调试用
        return (
            f"LosslessGate(tolerance={self.tolerance!r}, "
            f"strict={self.strict!r}, reference_id={self.reference_id!r})"
        )


def lossless_verdict(result: LosslessResult) -> str:
    """把 LosslessResult.status 映射成 EvalResult.verdict 常量。"""
    if result.status == LOSSLESS_FAIL:
        return VERDICT_LOSSLESS_FAIL
    if result.status in (LOSSLESS_PASS, LOSSLESS_TOLERANCE):
        return VERDICT_OK
    return VERDICT_SKIPPED
