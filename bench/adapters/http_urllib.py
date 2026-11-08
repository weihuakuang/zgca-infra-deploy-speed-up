"""第二个真实适配器：stdlib urllib 流式（与 http_stream.py 的 httpx 实现语义一致）。

用途：
- 验证 Adapter 抽象可以承载不同传输实现（跨适配器可复现性自测 #3 的传输层部分）；
- 在不能装新依赖的环境里也有一个可用实现。

注意：与 httpx 适配器同源同引擎时，贪心输出应逐字节一致（同一服务、同一 prompt、同一采样）。
"""
from __future__ import annotations

import asyncio
import json
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from bench.adapters.http_stream import RawOutcome
from bench.records.schema import RequestRecord


class UrllibStreamAdapter:
    name = "vllm_urllib"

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

    def _generate_sync(self, req: RequestRecord) -> RawOutcome:
        body = json.dumps(self.payload(req)).encode()
        start_ns = time.monotonic_ns()
        first_ns: Optional[int] = None
        chunk_ns: List[int] = []
        text_parts: List[str] = []
        n_tokens = 0
        ok = False
        error = ""
        error_kind = ""
        try:
            request = urllib.request.Request(
                f"{self.base_url}/v1/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=self.timeout_s) as resp:
                if resp.status >= 400:
                    raw = resp.read().decode("utf-8", "ignore")[:400]
                    kind = "oom" if "out of memory" in raw.lower() else "http"
                    return RawOutcome(req.request_id, False, start_ns, None, time.monotonic_ns(),
                                      chunk_ns, n_tokens, "", f"HTTP {resp.status}: {raw}", kind)
                for raw_line in resp:
                    line = raw_line.decode("utf-8", "ignore").strip()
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
        except urllib.error.HTTPError as e:  # 4xx/5xx
            body_txt = ""
            try:
                body_txt = e.read().decode("utf-8", "ignore")[:400]
            except Exception:
                pass
            error_kind = "oom" if "out of memory" in body_txt.lower() else "http"
            error = f"HTTP {e.code}: {body_txt}"
        except TimeoutError as e:  # noqa: F841
            error_kind, error = "timeout", "timeout"
        except Exception as e:  # noqa: BLE001
            error_kind, error = "crash", f"{type(e).__name__}: {e}"[:400]
        end_ns = time.monotonic_ns()
        if not n_tokens and chunk_ns:
            n_tokens = len(chunk_ns)
        return RawOutcome(req.request_id, ok, start_ns, first_ns, end_ns, chunk_ns, n_tokens,
                          "".join(text_parts), error, error_kind)

    async def generate(self, client, req: RequestRecord) -> RawOutcome:
        return await asyncio.to_thread(self._generate_sync, req)