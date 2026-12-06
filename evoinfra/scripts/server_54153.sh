#!/usr/bin/env bash
# EvoInfra 2xA100-80GB server helper for 54153 (`ssh -p 54153 root@115.190.90.101`)
# GPU0 (:8020) -> Local Qwen3.5-4B/9B Infra-LoRA server (+ off-peak SFT/RL training)
# GPU1 (:8011) -> Isolated Target Verifier (Qwen3-8B / Llama-3.1-8B / Qwen3.6-35B-A3B)
set -euo pipefail

SSH_HOST="${EVOINFRA_SSH_HOST:-115.190.90.101}"
SSH_PORT="${EVOINFRA_SSH_PORT:-54153}"
SSH_USER="${EVOINFRA_SSH_USER:-root}"
SSH_OPTS=(-p "$SSH_PORT" -o BatchMode=yes -o ConnectTimeout=12)
REMOTE="${SSH_USER}@${SSH_HOST}"

REMOTE_ROOT="/vepfs-mlp2/xts001/400119/zgca-deploy-bench"
REMOTE_CODE="${REMOTE_ROOT}/code"
REMOTE_VLLM_BIN="/vepfs-mlp2/xts001/400119/autofigure_repro/.venv-vllm/bin"
SLM_GPU="${EVOINFRA_SLM_GPU:-0}"
SLM_PORT="${EVOINFRA_SLM_PORT:-8020}"
LOCAL_FWD_PORT="${EVOINFRA_SLM_LOCAL_PORT:-18020}"

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

usage() {
  cat <<EOF
Usage: $(basename "$0") <command> [args...]

Commands:
  status                          Read-only check of 54153 GPUs, disk, models, and ports 8020/8011
  sync                            Rsync evoinfra/ bench/ engine/ autotune/ configs/ to 54153:\$REMOTE_CODE
  download-slm [repo_id] [dir]    Download Qwen3.5-4B/9B via ModelScope into VEPFS (default: Qwen/Qwen3.5-4B)
  serve-slm [model_dir] [name] [lora_spec]
                                  Start vLLM SLM server on GPU0 (:8020). Optional lora_spec: "infralora-sft-gen0=/path"
  stop-slm                        Stop ONLY the EvoInfra SLM server recorded in slm_gpu0.pid
  tunnel                          Open SSH local port forward 127.0.0.1:${LOCAL_FWD_PORT} -> 54153:127.0.0.1:${SLM_PORT}
  check-train-env                 Check isolated VEPFS training venv (\$REMOTE_ROOT/venv-train) for Stage 1 SFT & Stage 2 RL
EOF
}

cmd_status() {
  ssh "${SSH_OPTS[@]}" "$REMOTE" "
    echo '=== 54153 GPU STATUS ==='
    nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv
    echo '=== COMPUTE APPS ==='
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
    echo '=== DISK (/ vs VEPFS) ==='
    df -h / /vepfs-mlp2 | sed 's/^/  /'
    echo '=== MODELS ON VEPFS ==='
    ls -1 '${REMOTE_ROOT}/models' 2>/dev/null || true
    echo '=== EVOINFRA PORTS (8020 SLM / 8011 Verifier) ==='
    ss -tlnp 2>/dev/null | grep -E ':(${SLM_PORT}|8011)\b' || echo '  (none listening)'
    if [ -f '${REMOTE_ROOT}/logs/slm_gpu0.pid' ]; then
      echo \"=== SLM PID ===\"
      cat '${REMOTE_ROOT}/logs/slm_gpu0.pid'
    fi
  "
}

cmd_sync() {
  echo "[sync] ${REPO_ROOT} -> ${REMOTE}:${REMOTE_CODE}/"
  ssh "${SSH_OPTS[@]}" "$REMOTE" "mkdir -p '${REMOTE_CODE}' '${REMOTE_ROOT}/logs' '${REMOTE_ROOT}/checkpoints'"
  rsync -az --checksum \
    --exclude '__pycache__' --exclude '*.pyc' --exclude '.git' --exclude 'evoinfra/runs' --exclude 'autotune/runs' \
    -e "ssh -p ${SSH_PORT}" \
    "${REPO_ROOT}/evoinfra" "${REPO_ROOT}/bench" "${REPO_ROOT}/engine" "${REPO_ROOT}/autotune" "${REPO_ROOT}/configs" \
    "${REMOTE}:${REMOTE_CODE}/"
  echo "[sync] done."
}

cmd_download_slm() {
  local repo_id="${1:-Qwen/Qwen3.5-4B}"
  local local_name="${2:-$(basename "$repo_id")}"
  local dst="${REMOTE_ROOT}/models/${local_name}"
  echo "[download-slm] ${repo_id} -> 54153:${dst} (VEPFS)"
  ssh "${SSH_OPTS[@]}" "$REMOTE" "
    set -euo pipefail
    source '${REMOTE_CODE}/bench/scripts/env_54153.sh' 2>/dev/null || true
    export MODELSCOPE_CACHE='${REMOTE_ROOT}/cache/ms'
    export TMPDIR='${REMOTE_ROOT}/tmp'
    mkdir -p '${dst}' '${REMOTE_ROOT}/cache/ms' '${REMOTE_ROOT}/tmp'
    '${REMOTE_ROOT}/venv/bin/python' -c \"
from modelscope.hub.snapshot_download import snapshot_download
path = snapshot_download('${repo_id}', local_dir='${dst}')
print('Downloaded to:', path)
\"
  "
}

cmd_serve_slm() {
  local model_dir="${1:-${REMOTE_ROOT}/models/Qwen3.5-4B}"
  local served_name="${2:-qwen3.5-4b}"
  local lora_spec="${3:-}"
  echo "[serve-slm] GPU=${SLM_GPU} port=${SLM_PORT} model=${model_dir} served=${served_name} lora=${lora_spec:-none}"
  ssh "${SSH_OPTS[@]}" "$REMOTE" "
    set -euo pipefail
    source '${REMOTE_CODE}/bench/scripts/env_54153.sh'
    mkdir -p '${REMOTE_ROOT}/logs'
    if [ ! -d '${model_dir}' ]; then
      echo 'ERROR: model dir not found: ${model_dir}' >&2
      echo 'Run: evoinfra/scripts/server_54153.sh download-slm Qwen/Qwen3.5-4B' >&2
      exit 1
    fi
    LORA_FLAGS=''
    if [ -n '${lora_spec}' ]; then
      LORA_FLAGS='--enable-lora --max-lora-rank 64 --lora-modules ${lora_spec}'
    fi
    nohup env CUDA_VISIBLE_DEVICES=${SLM_GPU} '${REMOTE_VLLM_BIN}/vllm' serve '${model_dir}' \
      --served-model-name '${served_name}' \
      --host 127.0.0.1 --port ${SLM_PORT} \
      --gpu-memory-utilization 0.35 \
      --max-model-len 16384 \
      \$LORA_FLAGS \
      > '${REMOTE_ROOT}/logs/slm_gpu0.log' 2>&1 < /dev/null &
    echo \$! > '${REMOTE_ROOT}/logs/slm_gpu0.pid'
    echo \"Started SLM PID=\$(cat '${REMOTE_ROOT}/logs/slm_gpu0.pid'), log=${REMOTE_ROOT}/logs/slm_gpu0.log\"
  "
}

cmd_stop_slm() {
  ssh "${SSH_OPTS[@]}" "$REMOTE" "
    PID_FILE='${REMOTE_ROOT}/logs/slm_gpu0.pid'
    if [ ! -f \"\$PID_FILE\" ]; then
      echo 'No slm_gpu0.pid recorded.'
      exit 0
    fi
    PID=\$(cat \"\$PID_FILE\")
    if kill -0 \"\$PID\" 2>/dev/null; then
      kill \"\$PID\"
      echo \"Sent SIGTERM to SLM PID=\$PID\"
    else
      echo \"SLM PID=\$PID already stopped\"
    fi
    rm -f \"\$PID_FILE\"
  "
}

cmd_tunnel() {
  echo "[tunnel] Forwarding local http://127.0.0.1:${LOCAL_FWD_PORT}/v1 -> 54153:127.0.0.1:${SLM_PORT}"
  echo "[tunnel] Press Ctrl-C to close."
  exec ssh -N -o ServerAliveInterval=30 -o ServerAliveCountMax=6 -L "127.0.0.1:${LOCAL_FWD_PORT}:127.0.0.1:${SLM_PORT}" -p "$SSH_PORT" "$REMOTE"
}

cmd_check_train_env() {
  ssh "${SSH_OPTS[@]}" "$REMOTE" "
    VENV='${REMOTE_ROOT}/venv-train'
    if [ -x \"\$VENV/bin/python\" ]; then
      echo \"[ok] Found isolated training venv: \$VENV\"
      \"\$VENV/bin/python\" -c '
for p in [\"torch\", \"transformers\", \"peft\", \"trl\", \"datasets\", \"accelerate\"]:
    try:
        m = __import__(p); print(\" \", p, getattr(m, \"__version__\", \"ok\"))
    except Exception:
        print(\" \", p, \"MISSING\")
'
    else
      echo \"[info] Isolated training venv not yet created at \$VENV (do NOT pip install into read-only .venv-vllm!).\"
      echo \"To create it on VEPFS for Stage 1 SFT & Stage 2 RL:\"
      echo \"  python3 -m venv \$VENV && TMPDIR=${REMOTE_ROOT}/tmp PIP_CACHE_DIR=${REMOTE_ROOT}/cache/pip \$VENV/bin/pip install torch transformers peft trl datasets accelerate\"
    fi
  "
}

case "${1:-}" in
  status) shift; cmd_status "$@" ;;
  sync) shift; cmd_sync "$@" ;;
  download-slm) shift; cmd_download_slm "$@" ;;
  serve-slm) shift; cmd_serve_slm "$@" ;;
  stop-slm) shift; cmd_stop_slm "$@" ;;
  tunnel) shift; cmd_tunnel "$@" ;;
  check-train-env) shift; cmd_check_train_env "$@" ;;
  *) usage; exit 1 ;;
esac
