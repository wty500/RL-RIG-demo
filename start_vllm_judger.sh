#!/bin/bash
# ====================================================================
# Start the vLLM Judger service (standalone on GPU 6 by default)
# ====================================================================
#
# Usage:
#   bash start_vllm_judger.sh
#
# Service URL: http://localhost:8100
#
# ====================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${SCRIPT_DIR}"

export CUDA_VISIBLE_DEVICES="${JUDGER_GPU_ID:-6}"

MODEL_PATH="${JUDGER_MODEL:-${REPO_ROOT}/models/Qwen3-VL-8B-Thinking}"
SERVED_MODEL_NAME="${RL_RIG_JUDGER_VLLM_MODEL_NAME:-Qwen3-VL-8B-Thinking}"
PORT="${JUDGER_VLLM_PORT:-8100}"
MAX_MODEL_LEN="${JUDGER_MAX_MODEL_LEN:-16384}"
GPU_MEMORY_UTILIZATION="${JUDGER_GPU_MEMORY_UTILIZATION:-0.85}"

echo "======================================================================"
echo "Starting vLLM Judger Server"
echo "======================================================================"
echo "Model: ${MODEL_PATH}"
echo "Port: ${PORT}"
echo "GPU: ${CUDA_VISIBLE_DEVICES}"
echo "Max model len: ${MAX_MODEL_LEN}"
echo "GPU memory utilization: ${GPU_MEMORY_UTILIZATION}"
echo "======================================================================"

if [ ! -e "${MODEL_PATH}" ]; then
    echo "ERROR: Judger model path not found: ${MODEL_PATH}"
    exit 1
fi

CONDA_ENV_NAME="${CONDA_ENV_NAME:-wty}"
if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate "${CONDA_ENV_NAME}"
fi

# Start the OpenAI-compatible vLLM service
python -m vllm.entrypoints.openai.api_server \
    --model "${MODEL_PATH}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --port ${PORT} \
    --host 0.0.0.0 \
    --max-model-len ${MAX_MODEL_LEN} \
    --gpu-memory-utilization ${GPU_MEMORY_UTILIZATION} \
    --trust-remote-code \
    --dtype bfloat16 \
    --disable-log-requests
