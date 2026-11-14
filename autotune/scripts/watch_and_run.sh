#!/usr/bin/env bash
# 等卡 watcher 的启动包装：加载 54153 环境后运行 python -m autotune.watch。
#
# 用法：
#   bash autotune/scripts/watch_and_run.sh --once
#   bash autotune/scripts/watch_and_run.sh --dry-run
#   nohup setsid bash autotune/scripts/watch_and_run.sh \
#       --gpus 0,1 --timeout-hours 24 --interval-s 60 --stable-checks 3 \
#       > "$ZGCA_ROOT/results/watch_console.log" 2>&1 &
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"

if [[ -f "$ROOT/bench/scripts/env_54153.sh" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/bench/scripts/env_54153.sh"
fi

cd "$ROOT"
# 防止 bench/、engine/ 下生成 __pycache__ 被冻结校验误判为新增文件
export PYTHONDONTWRITEBYTECODE=1
exec "${ZGCA_VLLM_PY:-python3}" -m autotune.watch "$@"
