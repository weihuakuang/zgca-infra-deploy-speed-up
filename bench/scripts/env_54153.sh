#!/usr/bin/env bash
# 54153 基线工作环境（每次新 shell source 一次）
# 用途：把所有权重/缓存/临时文件固定在 VEPFS，避免写满 30G 根盘（仅剩 5.4G）
set -u

export ZGCA_ROOT=/vepfs-mlp2/xts001/400119/zgca-deploy-bench
# 推理引擎：原 autofigure 项目的 venv（vLLM 0.30.0+cu129），只读复用，禁止 pip install
export ZGCA_VLLM_BIN=/vepfs-mlp2/xts001/400119/autofigure_repro/.venv-vllm/bin
export ZGCA_VLLM_PY=$ZGCA_VLLM_BIN/python
# 模型（ModelScope 下载）与自建 venv（数据/脚本用，不含 vLLM）
export ZGCA_MODEL=$ZGCA_ROOT/models/Qwen3-8B-ms
export ZGCA_VENV=$ZGCA_ROOT/venv

# 编译/下载缓存全部指向共享盘
export VLLM_CACHE_ROOT=$ZGCA_ROOT/cache/vllm
export TRITON_CACHE_DIR=$ZGCA_ROOT/cache/triton
export TORCHINDUCTOR_CACHE_DIR=$ZGCA_ROOT/cache/inductor
export TMPDIR=$ZGCA_ROOT/tmp
export HF_HOME=$ZGCA_ROOT/cache/hf
export MODELSCOPE_CACHE=$ZGCA_ROOT/cache/ms
export HF_HUB_OFFLINE=1

# 基线口径：固定贪心、关闭 thinking（写进请求侧，不依赖默认值）
export ZGCA_ENABLE_THINKING=false
# 注意：VLLM_BATCH_INVARIANT=1 只用于「生成参考输出」的那一次运行！
# 开启后 vLLM 会走 persistent matmul（确定性 kernel），解码实测慢约 2–3×，
# 因此绝对不能带进时延/吞吐基线。需要时显式：
#   VLLM_BATCH_INVARIANT=1 vllm serve ...   (只跑参考输出，不计量)

mkdir -p "$ZGCA_ROOT"/{code,data,results,logs,cache/{vllm,triton,inductor,hf,ms},tmp}