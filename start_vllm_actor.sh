#!/bin/bash
# ====================================================================
# Start the Actor vLLM service for Phase 2.
# ====================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${SCRIPT_DIR}"

export CUDA_VISIBLE_DEVICES="${ACTOR_GPU_ID:-5}"

MODEL_PATH="${ACTOR_MODEL:-${REPO_ROOT}/models/Qwen3-VL-8B-Thinking}"
SERVED_MODEL_NAME="${RL_RIG_ACTOR_VLLM_MODEL_NAME:-Qwen3-VL-8B-Thinking}"
ACTOR_LORA_PATH="${ACTOR_LORA_PATH:-}"
PORT="${ACTOR_VLLM_PORT:-8200}"
MAX_MODEL_LEN="${ACTOR_MAX_MODEL_LEN:-8192}"
GPU_MEMORY_UTILIZATION="${ACTOR_GPU_MEMORY_UTILIZATION:-0.90}"
MAX_NUM_SEQS="${ACTOR_MAX_NUM_SEQS:-8}"

echo "======================================================================"
echo "Starting vLLM Actor Server"
echo "======================================================================"
echo "Model: ${MODEL_PATH}"
echo "Served model name: ${SERVED_MODEL_NAME}"
echo "Port: ${PORT}"
echo "GPU: ${CUDA_VISIBLE_DEVICES}"
if [ -n "${ACTOR_LORA_PATH}" ]; then
    echo "LoRA: ${ACTOR_LORA_PATH}"
fi
echo "======================================================================"

if [ ! -e "${MODEL_PATH}" ]; then
    echo "ERROR: Actor model path not found: ${MODEL_PATH}"
    exit 1
fi

if [ -n "${ACTOR_LORA_PATH}" ] && [ ! -e "${ACTOR_LORA_PATH}" ]; then
    echo "ERROR: Actor LoRA path not found: ${ACTOR_LORA_PATH}"
    exit 1
fi

CONDA_ENV_NAME="${CONDA_ENV_NAME:-wty}"
if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate "${CONDA_ENV_NAME}"
fi

CMD=(
    python -m vllm.entrypoints.openai.api_server
    --model "${MODEL_PATH}"
    --served-model-name "${SERVED_MODEL_NAME}"
    --port "${PORT}"
    --host 0.0.0.0
    --max-model-len "${MAX_MODEL_LEN}"
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
    --max-num-seqs "${MAX_NUM_SEQS}"
    --trust-remote-code
    --dtype bfloat16
    --disable-log-requests
)

if [ -n "${ACTOR_LORA_PATH}" ]; then
    CMD+=(--enable-lora --lora-modules "actor=${ACTOR_LORA_PATH}" --max-lora-rank 64)
fi

"${CMD[@]}"
