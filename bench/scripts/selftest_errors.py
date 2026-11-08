#!/usr/bin/env python3
"""接口自测 #4：错误检测与归因（故障注入）。

注入三类故障，检查统一结果里的 失败原因 是否正确：
  1) OOM：服务端 500 + "CUDA out of memory"
  2) TIMEOUT：服务端挂起，客户端超时
  3) DROP：服务端直接断连（无响应）
另测依赖违例：前置不在 trace 中 → 调度器必须显式报错（不静默排队）。

用法：python3 bench/scripts/selftest_errors.py
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from bench.adapters.http_stream import HttpStreamAdapter  # noqa: E402
from bench.entry.replay import ReplayConfig, ReplayScheduler  # noqa: E402
from bench.instrument.collector import ResultBuilder  # noqa: E402
from bench.entry.tool_gate import sha256_text  # noqa: E402
from bench.guards.kv_checksum import KVBlockGuard  # noqa: E402
from bench.records.schema import Arrival, InputSegment, RequestRecord  # noqa: E402


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # 静音
        pass

    def do_GET(self):
        if self.path == "/v1/models":
            body = json.dumps({"object": "list", "data": [{"id": "qwen3-8b"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(n) or b"{}")
        prompt = payload.get("prompt", "")

        if "TRIGGER_OOM" in prompt:
            body = json.dumps({"error": "CUDA out of memory. Tried to allocate 2 GiB"}).encode()
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if "TRIGGER_TIMEOUT" in prompt:
            time.sleep(6)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            return

        if "TRIGGER_DROP" in prompt:
            self.close_connection = True
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            for tok in ["Hello", " world", "!"]:
                chunk = json.dumps({"choices": [{"text": tok, "index": 0, "finish_reason": None}]})
                self.wfile.write(f"data: {chunk}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(f'data: {json.dumps({"choices": [], "usage": {"completion_tokens": 3}})}\n\n'.encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except BrokenPipeError:
            pass
        self.close_connection = True


def req(rid: str, marker: str) -> RequestRecord:
    prompt = f"[{marker}] explain retry logic. " * 20
    r = RequestRecord(
        request_id=rid,
        source={"数据集": "selftest", "版本": "v1", "原始ID": rid, "划分": "dev", "负载类型": "short_chat"},
        inputs=[InputSegment("text", "prompt", prompt, 60)],
        arrival=Arrival(ms=0, session=rid, turn=1),
        output_limit={"最大新token": 8, "停止串": [], "温度": 0, "贪心": True, "截止毫秒": 30000},
    )
    r.validate()
    return r


async def run_injections(url: str) -> dict:
    reqs = [req("ok", "OK"), req("oom", "TRIGGER_OOM"),
            req("timeout", "TRIGGER_TIMEOUT"), req("drop", "TRIGGER_DROP")]
    builder = ResultBuilder(run_id="selftest-errors")
    adapter = HttpStreamAdapter(url, timeout_s=2.0)
    sched = ReplayScheduler(adapter, builder,
                            ReplayConfig(mode="closed", concurrency=4, timeout_s=2.0))
    outcomes, _ = await sched.run(reqs)
    results = sched.build_results(reqs, {"显存峰值": None, "CPU峰值": None},
                                  engine="fake", output_tokens=0)
    return {r.request_id: r.to_json() for r in results}


def two_turn(tool_result_text: str = "expected-tool-result", reversed_order: bool = False):
    t1 = req("t1", "OK")
    t2 = req("t2", "OK")
    t1.arrival.session = "sess"
    t2.arrival.session = "sess"
    t1.arrival.turn = 2 if reversed_order else 1
    t2.arrival.turn = 1 if reversed_order else 2
    t2.dependency = {
        "前置": [t1.request_id],
        "工具等待毫秒": 0,
        "工具结果哈希": sha256_text(tool_result_text),
        "工具结果token数": 5,
    }
    return t1, t2


async def run_session_case(url: str, turns, tool_results=None) -> dict:
    builder = ResultBuilder(run_id="selftest-checksum")
    adapter = HttpStreamAdapter(url, timeout_s=2.0)
    cfg = ReplayConfig(mode="session", concurrency=2, timeout_s=2.0, tool_results=tool_results)
    sched = ReplayScheduler(adapter, builder, cfg)
    await sched.run(turns)
    results = sched.build_results(turns, {"显存峰值": None, "CPU峰值": None}, engine="fake", output_tokens=0)
    return {r.request_id: r.to_json() for r in results}


def kv_tamper_check() -> bool:
    guard = KVBlockGuard()
    guard.put("blk-0", b"kv-block-content")
    ok = guard.get("blk-0") == b"kv-block-content"
    guard.tamper("blk-0", b"corrupted-content")
    try:
        guard.get("blk-0")
        return False
    except ValueError:
        return ok and guard.tamper_detected


def dep_violation_check() -> bool:
    """前置不在 trace 中：调度器必须抛错（显式失败而非静默排队）。"""
    r = req("child", "OK")
    r.dependency = {"前置": ["missing-parent"], "工具等待毫秒": 0}
    builder = ResultBuilder(run_id="selftest-dep")
    adapter = HttpStreamAdapter("http://127.0.0.1:1", timeout_s=1.0)
    sched = ReplayScheduler(adapter, builder, ReplayConfig(mode="closed", concurrency=1))
    try:
        asyncio.run(sched.run([r]))
    except ValueError:
        return True
    return False


def main() -> int:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}"
    print(f"== 故障注入自测（fake server :{port}）==")
    try:
        results = asyncio.run(run_injections(url))
    finally:
        server.shutdown()

    expectations = {
        "ok": ("完成", None),
        "oom": ("失败", "OOM"),
        "timeout": ("失败", "TIMEOUT"),
        "drop": ("失败", "CRASH"),
    }
    failed = False
    for rid, (status, reason) in expectations.items():
        r = results[rid]
        ok = r["状态"] == status and r["失败原因"] == reason
        failed |= not ok
        print(f"  {'PASS' if ok else 'FAIL'} {rid}: 状态={r['状态']} 原因={r['失败原因']} "
              f"(期望 {status}/{reason})")

    dep_ok = dep_violation_check()
    print(f"  {'PASS' if dep_ok else 'FAIL'} 依赖违例：前置缺失时调度器显式报错")
    failed |= not dep_ok

    # 乱序/篡改工具结果：哈希不符必须归因为 RESUME_CHECKSUM_MISMATCH
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url2 = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        t1, t2 = two_turn(tool_result_text="expected-tool-result")
        res = asyncio.run(run_session_case(url2, [t1, t2],
                                            tool_results={"t2": "tampered-tool-result"}))
        r = res["t2"]
        ok = r["状态"] == "失败" and r["失败原因"] == "RESUME_CHECKSUM_MISMATCH"
        print(f"  {'PASS' if ok else 'FAIL'} 篡改工具结果：状态={r['状态']} 原因={r['失败原因']} "
              f"(期望 失败/RESUME_CHECKSUM_MISMATCH)")
        failed |= not ok

        t1, t2 = two_turn(reversed_order=True)
        res = asyncio.run(run_session_case(url2, [t1, t2]))
        r = res["t2"]
        ok = r["状态"] == "失败" and r["失败原因"] == "DEPENDENCY_VIOLATION"
        print(f"  {'PASS' if ok else 'FAIL'} 乱序依赖：状态={r['状态']} 原因={r['失败原因']} "
              f"(期望 失败/DEPENDENCY_VIOLATION)")
        failed |= not ok
    finally:
        server.shutdown()

    kv_ok = kv_tamper_check()
    print(f"  {'PASS' if kv_ok else 'FAIL'} KV 块篡改：校验和可检出")
    failed |= not kv_ok
    print(f"== {'全部通过' if not failed else '有失败项'} ==")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())