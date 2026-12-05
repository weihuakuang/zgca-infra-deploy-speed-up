"""Local OpenAI-compatible HTTP bridge forwarding 127.0.0.1:<port> to Colab via `colab exec`.

Avoids needing SSH port-forwarding or public ngrok/cloudflared tunnels: every request
to http://127.0.0.1:18000/v1/* is forwarded over `colab exec -s <session>` to the hot
Qwen3-4B server listening on 127.0.0.1:8000 inside the Colab VM.
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict

_MARKER_START = "__EVOINFRA_BRIDGE_BEGIN__"
_MARKER_END = "__EVOINFRA_BRIDGE_END__"


def _forward_via_colab(session: str, method: str, path: str, body: bytes, remote_port: int, timeout_s: float) -> tuple[int, bytes]:
    b64 = base64.b64encode(body).decode("ascii")
    remote_code = f"""
import base64, urllib.request, urllib.error, json
url = "http://127.0.0.1:{remote_port}{path}"
data = base64.b64decode({b64!r}) if {method!r} == "POST" else None
headers = {{"Content-Type": "application/json"}} if data is not None else {{}}
req = urllib.request.Request(url, data=data, headers=headers, method={method!r})
try:
    with urllib.request.urlopen(req, timeout={int(timeout_s)}) as resp:
        code = resp.status
        raw = resp.read()
except urllib.error.HTTPError as e:
    code = e.code
    raw = e.read()
except Exception as e:
    code = 502
    raw = json.dumps({{"error": str(e)}}).encode("utf-8")
print("{_MARKER_START}" + json.dumps({{"code": code, "b64": base64.b64encode(raw).decode("ascii")}}) + "{_MARKER_END}")
"""
    last_err = "colab exec bridge failed"
    for attempt in range(2):
        proc = subprocess.run(
            ["colab", "exec", "-s", session],
            input=remote_code,
            capture_output=True,
            text=True,
            timeout=timeout_s + 20,
            check=False,
        )
        out = proc.stdout or ""
        if _MARKER_START in out and _MARKER_END in out:
            seg = out.split(_MARKER_START, 1)[1].split(_MARKER_END, 1)[0].replace("\n", "").strip()
            obj = json.loads(seg)
            return int(obj["code"]), base64.b64decode(obj["b64"])
        last_err = (proc.stderr or out or "colab exec bridge failed")[-600:]
    return 502, json.dumps({"error": last_err}).encode("utf-8")


def serve_bridge(session: str, local_port: int, remote_port: int, timeout_s: float) -> None:
    exec_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _handle(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            with exec_lock:
                code, raw = _forward_via_colab(session, method, self.path, body, remote_port, timeout_s)
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

    srv = ThreadingHTTPServer(("127.0.0.1", local_port), Handler)
    print(f"[colab_bridge] http://127.0.0.1:{local_port}/v1 -> colab:{session}:127.0.0.1:{remote_port}", flush=True)
    srv.serve_forever()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("-s", "--session", default="evoinfra-slm")
    p.add_argument("--local-port", type=int, default=18000)
    p.add_argument("--remote-port", type=int, default=8000)
    p.add_argument("--timeout", type=float, default=120.0)
    args = p.parse_args()
    serve_bridge(args.session, args.local_port, args.remote_port, args.timeout)


if __name__ == "__main__":
    main()
