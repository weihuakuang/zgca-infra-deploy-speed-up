#!/usr/bin/env bash
# 就绪/一致性检查：/v1/models 的 id 与 max_model_len 必须与启动 argv 一致
set -uo pipefail
PORT="${1:-8000}"
BASE="http://127.0.0.1:${PORT}"

fail=0
echo "== 1) /v1/models =="
if models=$(curl -sS -m 5 "$BASE/v1/models"); then
  echo "$models" | head -c 400; echo
  echo "$models" | grep -q '"id": *"qwen3-8b"' || { echo "[FAIL] model id 不是 qwen3-8b"; fail=1; }
  echo "$models" | grep -q '"max_model_len": *8192' || echo "[warn] max_model_len 不是 8192（确认是否换了配置）"
else
  echo "[FAIL] /v1/models 不可达"; fail=1
fi

echo "== 2) completions 探针 =="
if curl -sS -m 60 "$BASE/v1/completions" -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-8b","prompt":"The capital of France is","max_tokens":4,"temperature":0,"ignore_eos":true}' \
  | grep -q '"text"'; then echo "[ok] completions"; else echo "[FAIL] completions"; fail=1; fi

echo "== 3) chat 探针（固定 enable_thinking=false） =="
if curl -sS -m 60 "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-8b","messages":[{"role":"user","content":"Say OK"}],"max_tokens":4,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' \
  | grep -q '"content"'; then echo "[ok] chat"; else echo "[FAIL] chat"; fail=1; fi

echo "== 4) GPU =="
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader

echo "== 5) 根盘剩余（应基本不变） =="
df -h / | tail -1

echo "== 6) KV 池与冷启动 =="
LOG="${ZGCA_ROOT:-/vepfs-mlp2/xts001/400119/zgca-deploy-bench}/results/serve_short_chat_${PORT}.log"
grep -hE "GPU KV cache size|Maximum concurrency|Model loading took" "$LOG" 2>/dev/null | tail -3 || true

exit "$fail"