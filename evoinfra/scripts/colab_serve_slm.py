"""Lightweight OpenAI-compatible HTTP server for Qwen3-4B on Colab GPU (L4 / A100 / T4).

Uses only Python stdlib HTTPServer + Colab's preinstalled torch/transformers, avoiding
CUDA/vLLM wheel conflicts and starting in ~30-60s on Colab.

Run on Colab VM (backgrounded):
  python3 /content/colab_serve_slm.py --model Qwen/Qwen3-4B --port 8000
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(model_id: str) -> tuple[Any, Any, str]:
    has_cuda = torch.cuda.is_available()
    if has_cuda:
        major, _ = torch.cuda.get_device_capability(0)
        dtype = torch.bfloat16 if major >= 8 else torch.float16
        gpu_name = torch.cuda.get_device_name(0)
    else:
        dtype = torch.float32
        gpu_name = "CPU"

    print(f"[colab_slm] Loading {model_id} on {gpu_name} (dtype={dtype})...", flush=True)
    t0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto" if has_cuda else None,
        trust_remote_code=True,
    )
    model.eval()
    print(f"[colab_slm] Model ready in {time.monotonic() - t0:.1f}s on {gpu_name}", flush=True)
    return tok, model, gpu_name


def serve(model_id: str, host: str, port: int, enable_thinking: bool = False) -> None:
    tok, model, gpu_name = load_model(model_id)
    gen_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.rstrip("/") in ("/health", "/v1/health"):
                self._send_json(200, {"status": "ok", "model": model_id, "gpu": gpu_name})
                return
            if self.path.rstrip("/") == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": model_id, "object": "model", "owned_by": "colab-evoinfra"}],
                    },
                )
                return
            self._send_json(404, {"error": f"unknown path {self.path}"})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send_json(404, {"error": f"unknown path {self.path}"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            messages: List[Dict[str, str]] = body.get("messages") or []
            max_new = int(body.get("max_tokens", 1024) or 1024)
            temp = float(body.get("temperature", 0.2) or 0.0)

            try:
                prompt_text = tok.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                prompt_text = tok.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )

            with gen_lock:
                t0 = time.monotonic()
                inputs = tok(prompt_text, return_tensors="pt")
                if torch.cuda.is_available():
                    inputs = {k: v.to(model.device) for k, v in inputs.items()}
                prompt_tokens = int(inputs["input_ids"].shape[1])

                gen_kwargs: Dict[str, Any] = {
                    "max_new_tokens": max_new,
                    "pad_token_id": tok.eos_token_id,
                }
                if temp > 0.01:
                    gen_kwargs.update({"do_sample": True, "temperature": temp, "top_p": 0.9})
                else:
                    gen_kwargs["do_sample"] = False

                with torch.inference_mode():
                    out_ids = model.generate(**inputs, **gen_kwargs)
                new_ids = out_ids[0][prompt_tokens:]
                comp_tokens = int(new_ids.shape[0])
                text = tok.decode(new_ids, skip_special_tokens=True)
                dt = time.monotonic() - t0
                print(
                    f"[colab_slm] chat in={prompt_tokens} out={comp_tokens} dt={dt:.2f}s ({comp_tokens/max(dt,0.01):.1f} tok/s)",
                    flush=True,
                )

            self._send_json(
                200,
                {
                    "id": f"chatcmpl-{int(time.time() * 1000)}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": body.get("model") or model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": comp_tokens,
                        "total_tokens": prompt_tokens + comp_tokens,
                    },
                },
            )

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"[colab_slm] Listening on http://{host}:{port}/v1 (model={model_id})", flush=True)
    server.serve_forever()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--enable-thinking", action="store_true")
    args = p.parse_args()
    serve(args.model, args.host, args.port, enable_thinking=args.enable_thinking)


if __name__ == "__main__":
    main()
