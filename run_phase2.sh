#!/bin/bash
# ====================================================================
# RL-RIG Phase 2: Train Image Editor DiT
# ====================================================================
#
# GPU layout:
#   GPU 0-3: Image Editor DiT (4-way FSDP training, Rank 0-3)
#   GPU 4: sampling + reference transformer (dedicated Rank 4)
#   GPU 5: Actor VLM (accessed by Rank 0)
#   GPU 6: vLLM Judger service (standalone process)
#   GPU 7: idle
#
# Prerequisites:
#   1. Phase 1 training is finished and LoRA weights are available
#   2. The vLLM Judger service is already running (shared with Phase 1)
#
# Launch steps:
#   1. Make sure the vLLM Judger service is already running:
#      nohup bash start_vllm_judger.sh > logs/vllm_judger.log 2>&1 &
#   2. Run training:
#      bash run_phase2.sh
#
# ====================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${SCRIPT_DIR}"
cd "${REPO_ROOT}"

CONDA_ENV_NAME="${CONDA_ENV_NAME:-wty}"
if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate "${CONDA_ENV_NAME}"
fi

# ==================== Environment ====================
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# Python path: include the project root and VLM-R1.
export VLM_R1_SRC="${VLM_R1_SRC:-${REPO_ROOT}/VLM-R1/src/open-r1-multimodal/src}"
export PYTHONPATH="${REPO_ROOT}:${VLM_R1_SRC}:${PYTHONPATH}"

# Distributed training config
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29501  # Use a different port to avoid collisions.
export NCCL_DEBUG=WARN
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# Increase NCCL timeout because actor inference can take a long time.
export NCCL_TIMEOUT=3600  # 1 hour

# ==================== Model Paths ====================
IMAGE_EDITOR="${IMAGE_EDITOR:-${REPO_ROOT}/models/Qwen-Image-Edit-2509}"
# Use the 8B model, consistent with Phase 1, to save memory.
ACTOR_BASE="${ACTOR_BASE:-${REPO_ROOT}/models/Qwen3-VL-8B-Thinking}"
JUDGER_MODEL="${JUDGER_MODEL:-${REPO_ROOT}/models/Qwen3-VL-8B-Thinking}"

# Phase 1 LoRA weights (use the best evaluated checkpoint).
# Based on Phase 1 evaluation, Checkpoint-20260117-192802-step31 performed best.
ACTOR_LORA_PATH="${ACTOR_LORA_PATH:-${REPO_ROOT}/outputs/phase1/checkpoint-31}"

if [ ! -f "${ACTOR_LORA_PATH}/adapter_config.json" ]; then
    echo "ERROR: Best Actor checkpoint not found at ${ACTOR_LORA_PATH}"
    echo "Please check the path."
    exit 1
fi

# ==================== Data Paths ====================
# Use imperfect Flux-generated images, consistent with Phase 1.
DATA_FILE="${DATA_FILE:-${REPO_ROOT}/data/train_generated_imperfect.json}"
IMAGE_FOLDER="${IMAGE_FOLDER:-${REPO_ROOT}/generated_images}"

# ==================== Training Config ====================
RUN_NAME="RL-RIG-Phase2-ImageEditor-$(date +%Y%m%d-%H%M%S)"
OUTPUT_DIR="./outputs/${RUN_NAME}"

mkdir -p "${OUTPUT_DIR}"
mkdir -p ./logs

for required_path in "${IMAGE_EDITOR}" "${ACTOR_BASE}" "${JUDGER_MODEL}" "${ACTOR_LORA_PATH}" "${DATA_FILE}" "${IMAGE_FOLDER}" "${VLM_R1_SRC}"; do
    if [ ! -e "${required_path}" ]; then
        echo "ERROR: Required path not found: ${required_path}"
        echo "Please export the corresponding environment variable before running."
        exit 1
    fi
done

if [ -z "${WANDB_API_KEY:-}" ]; then
    echo "WARN: WANDB_API_KEY is not set. wandb logging may fail unless disabled."
fi

echo "======================================================================"
echo "RL-RIG Phase 2: Train Image Editor DiT"
echo "======================================================================"
echo "Run name: ${RUN_NAME}"
echo "Output dir: ${OUTPUT_DIR}"
echo ""
echo "GPU layout:"
echo "  GPU 0-3: Image Editor DiT (4-way FSDP, Rank 0-3)"
echo "  GPU 4: sampling + reference transformer (Rank 4)"
echo "  GPU 5: Actor VLM (accessed by Rank 0)"
echo "  GPU 6: vLLM Judger service"
echo "  GPU 7: idle"
echo ""
echo "Models:"
echo "  Image Editor: ${IMAGE_EDITOR}"
echo "  Actor base: ${ACTOR_BASE}"
echo "  Actor LoRA: ${ACTOR_LORA_PATH:-None}"
echo "  Judger: ${JUDGER_MODEL}"
echo ""
echo "Data: ${DATA_FILE}"
echo "======================================================================"

# Check whether the vLLM services are running
echo "Checking vLLM services..."
if curl -s http://localhost:8100/health > /dev/null 2>&1; then
    echo "✓ Judger vLLM service is running (port 8100)"
else
    echo "ERROR: Judger vLLM service is not running!"
    echo "Please start it first with:"
    echo "  nohup bash start_vllm_judger.sh > logs/vllm_judger.log 2>&1 &"
    exit 1
fi

if curl -s http://localhost:8200/health > /dev/null 2>&1; then
    echo "✓ Actor vLLM service is running (port 8200)"
else
    echo "ERROR: Actor vLLM service is not running!"
    echo "Please start it first with:"
    echo "  nohup bash start_vllm_actor.sh > logs/vllm_actor.log 2>&1 &"
    exit 1
fi

# ==================== Launch Training ====================
# Use 5 processes:
#   Rank 0-3 (GPU 0-3): FSDP training
#   Rank 4 (GPU 4): sampling + reference transformer

torchrun --nproc_per_node=5 \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    grpo_phase2.py \
    --image_editor_path "${IMAGE_EDITOR}" \
    --actor_base_path "${ACTOR_BASE}" \
    --actor_lora_path "${ACTOR_LORA_PATH}" \
    --judger_path "${JUDGER_MODEL}" \
    --data_file "${DATA_FILE}" \
    --image_folder "${IMAGE_FOLDER}" \
    --output_dir "${OUTPUT_DIR}" \
    --ref_device 4 \
    --actor_device 5 \
    --use_vllm_api true \
    --vllm_api_url "http://localhost:8100" \
    --actor_vllm_url "http://localhost:8200" \
    --num_train_epochs 1 \
    --learning_rate 1e-6 \
    --per_device_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --num_generations 4 \
    --num_inference_steps 20 \
    --num_train_timesteps 5 \
    --logging_steps 1 \
    --save_steps 1

echo "======================================================================"
echo "Phase 2 training completed!"
echo "Model saved to: ${OUTPUT_DIR}"
echo "======================================================================"
