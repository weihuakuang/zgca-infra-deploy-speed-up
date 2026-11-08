"""HTTP 流式适配器：把统一请求翻译成 vLLM /v1/completions 的 SSE 调用。

约定：
- 只返回 RawOutcome（原始时刻与 token 计数），不构造 ResultRecord（那是 instrument 的事）。
- 非阻塞：所有等待都在 asyncio 里；超时由调用方给。
- 基线固定：greedy、temperature=0、ignore_eos=True（固定输出长度 128，便于跨配置比较）。
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx

from bench.records.schema import RequestRecord


@dataclass
class RawOutcome:
    request_id: str
    ok: bool
    start_ns: int
    first_token_ns: Optional[int]
    end_ns: int
    chunk_ns: List[int] = field(default_factory=list)  # 每个流式 chunk 到达时刻
    n_tokens: int = 0
    text: str = ""
    error: str = ""
    error_kind: str = ""  # timeout | oom | http | crash

    @property
    def ttft_ms(self) -> Optional[float]:
        if self.first_token_ns is None:
            return None
        return (self.first_token_ns - self.start_ns) / 1e6

    @property
    def e2e_ms(self) -> float:
        return (self.end_ns - self.start_ns) / 1e6

    @property
    def output_sha256(self) -> str:
        return "sha256:" + hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    def itl_ms(self) -> List[float]:
        out = []
        for a, b in zip(self.chunk_ns, self.chunk_ns[1:]):
            out.append((b - a) / 1e6)
        return out


class HttpStreamAdapter:
    def __init__(self, base_url: str, model: str = "qwen3-8b", timeout_s: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s

    def payload(self, req: RequestRecord) -> Dict[str, Any]:
        ol = req.output_limit
        return {
            "model": self.model,
            "prompt": req.prompt,
            "max_tokens": int(ol["最大新token"]),
            "temperature": float(ol.get("温度", 0.0)),
            "stop": ol.get("停止串") or None,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

    async def generate(self, client: httpx.AsyncClient, req: RequestRecord) -> RawOutcome:
        start_ns = time.monotonic_ns()
        first_ns: Optional[int] = None
        chunk_ns: List[int] = []
        n_tokens = 0
        text_parts: List[str] = []
        ok = False
        error = ""
        error_kind = ""
        try:
            async with client.stream(
                "POST", f"{self.base_url}/v1/completions", json=self.payload(req)
            ) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", "ignore")[:400]
                    detail = f"HTTP {resp.status_code}: {body}"
                    kind = "oom" if ("out of memory" in body.lower() or "oom" in body.lower()) else "http"
                    return RawOutcome(req.request_id, False, start_ns, None, time.monotonic_ns(),
                                      chunk_ns, n_tokens, detail, kind)
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    now = time.monotonic_ns()
                    if obj.get("usage"):
                        n_tokens = int(obj["usage"].get("completion_tokens") or n_tokens)
                        continue
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("text") or ""
                    if delta:
                        if first_ns is None:
                            first_ns = now
                        chunk_ns.append(now)
                        text_parts.append(delta)
                        if not n_tokens:
                            n_tokens += 1
                ok = True
        except httpx.TimeoutException as e:  # noqa: F841
            error, error_kind = "timeout", "timeout"
        except Exception as e:  # noqa: BLE001
            error, error_kind = f"{type(e).__name__}: {e}"[:400], "crash"
        end_ns = time.monotonic_ns()
        if not n_tokens and chunk_ns:
            n_tokens = len(chunk_ns)
        return RawOutcome(req.request_id, ok, start_ns, first_ns, end_ns, chunk_ns, n_tokens,
                          "".join(text_parts), error, error_kind)


def make_client(timeout_s: float = 120.0, max_connections: int = 512) -> httpx.AsyncClient:
    limits = httpx.Limits(max_connections=max_connections, max_keepalive_connections=max_connections)
    return httpx.AsyncClient(timeout=httpx.Timeout(timeout_s), limits=limits)