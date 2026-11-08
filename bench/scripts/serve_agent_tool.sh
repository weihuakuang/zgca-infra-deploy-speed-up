#!/usr/bin/env bash
# 启动 Qwen3-8B agent_tool 基线服务（54153 卡 1，端口 8001，32K 上下文）
set -euo pipefail
source "$(dirname "$0")/env_54153.sh"

PORT="${1:-8001}"
GPU="${2:-1}"
shift 2 2>/dev/null || true
EXTRA=("$@")  # 例如 "--no-enable-prefix-caching"
LOG="$ZGCA_ROOT/results/serve_agent_tool_${PORT}.log"

if curl -sS -m 2 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
  echo "[warn] 端口 ${PORT} 已有服务，先确认是不是自己的进程"; exit 1
fi

CUDA_VISIBLE_DEVICES="$GPU" nohup setsid "$ZGCA_VLLM_BIN/vllm" serve "$ZGCA_MODEL" \
  --served-model-name qwen3-8b --host 127.0.0.1 --port "$PORT" \
  --dtype bfloat16 --tensor-parallel-size 1 \
  --max-model-len 32768 --max-num-seqs 16 --max-num-batched-tokens 8192 \
  --block-size 64 --gpu-memory-utilization 0.85 \
  --enable-prefix-caching --enable-chunked-prefill \
  "${EXTRA[@]}" > "$LOG" 2>&1 &

echo "[info] vLLM(agent_tool) 启动中 pid=$! log=$LOG"