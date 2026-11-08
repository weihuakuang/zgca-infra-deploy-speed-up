#!/usr/bin/env bash
# 启动 Qwen3-8B short_chat 基线服务（54153 卡 0，端口 8000）
# 用法：bash bench/scripts/serve_short_chat.sh [port] [gpu]
set -euo pipefail
source "$(dirname "$0")/env_54153.sh"

PORT="${1:-8000}"
GPU="${2:-0}"
shift 2 2>/dev/null || true
EXTRA=("$@")  # 例如 "--no-enable-prefix-caching"
LOG="$ZGCA_ROOT/results/serve_short_chat_${PORT}.log"

if curl -sS -m 2 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
  echo "[warn] 端口 ${PORT} 已有服务在监听，先确认是不是自己的进程："
  curl -sS "http://127.0.0.1:${PORT}/v1/models" | head -c 300; echo
  exit 1
fi

CUDA_VISIBLE_DEVICES="$GPU" nohup setsid "$ZGCA_VLLM_BIN/vllm" serve "$ZGCA_MODEL" \
  --served-model-name qwen3-8b --host 127.0.0.1 --port "$PORT" \
  --dtype bfloat16 --tensor-parallel-size 1 \
  --max-model-len 8192 --max-num-seqs 64 --max-num-batched-tokens 8192 \
  --block-size 16 --gpu-memory-utilization 0.85 \
  --enable-prefix-caching --enable-chunked-prefill \
  "${EXTRA[@]}" > "$LOG" 2>&1 &

echo "[info] vLLM 启动中 pid=$! log=$LOG"
echo "[info] 就绪检查：bash bench/scripts/readycheck.sh ${PORT}"