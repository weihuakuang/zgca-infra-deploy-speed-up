"""统一请求/结果 schema（中文键 canonical，内部英文 dataclass）。

规则（与 docs/eval_harness_design.md 对齐）：
- 请求与结果写盘都用中文键；内部字段用英文属性，显式映射，不做启发式转换。
- 结果 JSON 是研究计划第 5 节示例的严格超集：示例 7 个根键的类型与单位不变。
- 本模块只定义结构 + 校验；结果只能由 instrument.ResultBuilder 构造。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

LOAD_TYPES = {"short_chat", "agent_tool", "long_context", "shared_prefix"}
FAILURE_REASONS = {
    "OOM": "显存不足",
    "TIMEOUT": "超过截止时间或工具等待上限",
    "QUALITY_REGRESSION": "质量参考指标低于阈值",
    "RESUME_CHECKSUM_MISMATCH": "恢复后校验和不符",
    "DEPENDENCY_VIOLATION": "前置未完成或会话链断裂",
    "CRASH": "引擎/适配器异常退出",
    "WHITELIST_VIOLATION": "提交 diff 触碰只读区",
    "UNKNOWN": "兜底，需带备注",
}


def sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class InputSegment:
    modality: str  # text | image | video | state
    role: str
    content: str
    token_count: int
    byte_hash: str = ""

    def __post_init__(self) -> None:
        if not self.byte_hash:
            self.byte_hash = sha256_text(self.content)

    def to_json(self) -> Dict[str, Any]:
        return {
            "模态": self.modality,
            "角色": self.role,
            "内容": self.content,
            "字节哈希": self.byte_hash,
            "token数": self.token_count,
        }

    @classmethod
    def from_json(cls, d: Dict[str, Any]) -> "InputSegment":
        return cls(
            modality=d["模态"],
            role=d.get("角色", "prompt"),
            content=d["内容"],
            token_count=int(d.get("token数", 0)),
            byte_hash=d.get("字节哈希", ""),
        )


@dataclass
class Arrival:
    ms: Optional[int] = None
    control_step: Optional[int] = None
    session: str = ""
    turn: int = 1
    parent: Optional[str] = None

    def to_json(self) -> Dict[str, Any]:
        return {
            "毫秒": self.ms,
            "控制步": self.control_step,
            "会话": self.session,
            "轮次": self.turn,
            "父请求": self.parent,
        }

    @classmethod
    def from_json(cls, d: Dict[str, Any]) -> "Arrival":
        return cls(
            ms=d.get("毫秒"),
            control_step=d.get("控制步"),
            session=d.get("会话", ""),
            turn=int(d.get("轮次", 1)),
            parent=d.get("父请求"),
        )


@dataclass
class RequestRecord:
    request_id: str
    source: Dict[str, str]  # 数据集/版本/原始ID/划分/负载类型
    inputs: List[InputSegment]
    arrival: Arrival
    output_limit: Dict[str, Any]  # 最大新token/停止串/温度/贪心/截止毫秒
    dependency: Dict[str, Any] = field(default_factory=lambda: {"前置": [], "工具等待毫秒": 0})
    quality_ref: Optional[Dict[str, Any]] = None
    cache_hint: Dict[str, Any] = field(default_factory=lambda: {"前缀token数": 0, "复用": "none"})

    @property
    def load_type(self) -> str:
        return self.source["负载类型"]

    @property
    def prompt(self) -> str:
        return "".join(seg.content for seg in self.inputs)

    @property
    def prompt_tokens(self) -> int:
        return sum(seg.token_count for seg in self.inputs)

    def to_json(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "请求": self.request_id,
            "来源": self.source,
            "输入": [s.to_json() for s in self.inputs],
            "到达": self.arrival.to_json(),
            "依赖": self.dependency,
            "输出限制": self.output_limit,
        }
        if self.quality_ref:
            d["质量参考"] = self.quality_ref
        d["缓存提示"] = self.cache_hint
        return d

    @classmethod
    def from_json(cls, d: Dict[str, Any]) -> "RequestRecord":
        return cls(
            request_id=d["请求"],
            source=d["来源"],
            inputs=[InputSegment.from_json(x) for x in d["输入"]],
            arrival=Arrival.from_json(d["到达"]),
            output_limit=d["输出限制"],
            dependency=d.get("依赖", {"前置": [], "工具等待毫秒": 0}),
            quality_ref=d.get("质量参考"),
            cache_hint=d.get("缓存提示", {"前缀token数": 0, "复用": "none"}),
        )

    def validate(self) -> None:
        if not self.request_id:
            raise ValueError("缺少 请求")
        if self.source.get("负载类型") not in LOAD_TYPES:
            raise ValueError(f"未知负载类型: {self.source.get('负载类型')}")
        if self.source.get("划分") not in {"dev", "test"}:
            raise ValueError("划分必须是 dev 或 test")
        if not self.inputs:
            raise ValueError("输入不能为空")
        missing = [i for i, s in enumerate(self.inputs) if not s.content]
        if missing:
            raise ValueError(f"输入片段 {missing} 内容为空")
        ol = self.output_limit
        if not ol.get("贪心"):
            raise ValueError("基线必须是贪心解码（贪心=true）")
        if float(ol.get("温度", 0)) != 0:
            raise ValueError("基线温度必须为 0")
        if int(ol.get("截止毫秒", 0)) <= 0:
            raise ValueError("截止毫秒必须为正")
        for pre in self.dependency.get("前置", []):
            if pre == self.request_id:
                raise ValueError("前置不能是自身")
        # 令牌数一致性：前缀 ≤ 总令牌
        prefix = int(self.cache_hint.get("前缀token数", 0))
        if prefix < 0 or prefix > self.prompt_tokens:
            raise ValueError(f"前缀token数({prefix}) 超出总令牌({self.prompt_tokens})")


@dataclass
class ResultRecord:
    """结果记录；只能由 instrument.ResultBuilder.build() 构造。"""

    request_id: str
    status: str  # 完成 | 失败
    verify: str  # 通过 | 不通过 | 未检
    timing_ms: Dict[str, Optional[float]]
    memory_gb: Dict[str, Optional[float]]
    cache: Dict[str, int]
    transfer: Dict[str, float]
    failure_reason: Optional[str]
    extra: Dict[str, Any]
    instrument_run_id: str

    def to_json(self) -> Dict[str, Any]:
        return {
            "请求": self.request_id,
            "状态": self.status,
            "校验": self.verify,
            "时间_毫秒": self.timing_ms,
            "内存_GB": self.memory_gb,
            "缓存": self.cache,
            "搬运": self.transfer,
            "失败原因": self.failure_reason,
            "扩展": self.extra,
        }

    def validate(self) -> None:
        if self.status not in {"完成", "失败"}:
            raise ValueError(f"状态非法: {self.status}")
        if self.verify not in {"通过", "不通过", "未检"}:
            raise ValueError(f"校验非法: {self.verify}")
        if self.status == "失败" and not self.failure_reason:
            raise ValueError("失败必须有 失败原因")
        if self.status == "完成" and self.failure_reason is not None:
            raise ValueError("完成的请求 失败原因 必须为 null")
        if self.failure_reason and self.failure_reason not in FAILURE_REASONS:
            raise ValueError(f"未知失败原因: {self.failure_reason}")
        for key in ("首token", "工具等待", "恢复", "完成"):
            if key not in self.timing_ms:
                raise ValueError(f"时间_毫秒 缺少 {key}")
        for key in ("显存峰值", "CPU峰值"):
            if key not in self.memory_gb:
                raise ValueError(f"内存_GB 缺少 {key}")
        for key in ("精确命中token",):
            if key not in self.cache:
                raise ValueError(f"缓存 缺少 {key}")
        for key in ("下沉_GB", "取回_GB", "重叠比例"):
            if key not in self.transfer:
                raise ValueError(f"搬运 缺少 {key}")
        if not self.instrument_run_id.startswith("instr/"):
            raise ValueError("缺少插桩版本戳")


def dump_jsonl(path: str, records: List[RequestRecord]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r.to_json(), ensure_ascii=False) + "\n")


def load_jsonl(path: str) -> List[RequestRecord]:
    out: List[RequestRecord] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(RequestRecord.from_json(json.loads(line)))
    return out