#!/bin/bash
# ====================================================================
# RL-RIG Phase 1: Train VLM Actor
# ====================================================================
#
# GPU layout (vLLM API mode):
#   GPU 0-3: Actor VLM (4-way Data Parallel + DeepSpeed ZeRO-3)
#   GPU 4-5: Image Editor x 2 (parallel inference)
#   GPU 6: vLLM Judger service (standalone process, must be started first)
#   GPU 7: idle (available for other tasks)
#
# Launch steps:
#   1. Start the vLLM Judger service first:
#      nohup bash start_vllm_judger.sh > logs/vllm_judger.log 2>&1 &
#   2. Wait for the vLLM service to finish initialization (about 1-2 minutes)
#   3. Run training:
#      bash run_phase1.sh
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
export MASTER_PORT=29500
export NCCL_DEBUG=WARN
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

# Debug mode
export DEBUG_MODE="true"
export LOG_PATH="./logs/phase1_debug.txt"

# Wandb config
export WANDB_PROJECT="${WANDB_PROJECT:-RL-RIG}"

# ==================== Model Paths ====================
# The actor uses the 8B-Instruct model for training.
# The judger uses the 8B-Thinking model through a vLLM service.
ACTOR_MODEL="${ACTOR_MODEL:-${REPO_ROOT}/models/Qwen3-VL-8B-Instruct}"
IMAGE_EDITOR="${IMAGE_EDITOR:-${REPO_ROOT}/models/Qwen-Image-Edit-2509}"
JUDGER_MODEL="${JUDGER_MODEL:-${REPO_ROOT}/models/Qwen3-VL-8B-Thinking}"

# ==================== Data Paths ====================
# Train on imperfect Flux-generated images (score < 1.0).
DATA_FILE="${DATA_FILE:-${REPO_ROOT}/data/train_generated_imperfect.json}"
IMAGE_FOLDER="${IMAGE_FOLDER:-${REPO_ROOT}/generated_images}"

# ==================== Training Config ====================
RUN_NAME="RL-RIG-Phase1-Actor-$(date +%Y%m%d-%H%M%S)"
OUTPUT_DIR="./outputs/${RUN_NAME}"

mkdir -p "${OUTPUT_DIR}"
mkdir -p ./logs

for required_path in "${ACTOR_MODEL}" "${IMAGE_EDITOR}" "${JUDGER_MODEL}" "${DATA_FILE}" "${IMAGE_FOLDER}" "${VLM_R1_SRC}"; do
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
echo "RL-RIG Phase 1: Train VLM Actor"
echo "======================================================================"
echo "Run name: ${RUN_NAME}"
echo "Output dir: ${OUTPUT_DIR}"
echo ""
echo "GPU layout:"
echo "  GPU 0-3: Actor VLM (4-way ZeRO-3)"
echo "  GPU 4-5: Image Editor x 2 (parallel inference)"
echo "  GPU 6: vLLM Judger service (standalone process)"
echo "  GPU 7: idle"
echo ""
echo "GRPO config:"
echo "  Model: Qwen3-VL-8B-Instruct"
echo "  num_generations: 4 (group size)"
echo "  temperature: 1.0 (high diversity)"
echo "  per_device_batch_size: 1"
echo "  gradient_accumulation_steps: 4"
echo "  effective_batch_size: 4 x 1 x 4 = 16"
echo "  max_completion_length: 4096"
echo "  lora_r: 16, lora_alpha: 32"
echo ""
echo "Memory optimization:"
echo "  ZeRO-3 (no offload)"
echo "  LoRA rank: 16 (reduced trainable parameter count)"
echo "======================================================================"

# Check whether the vLLM service is running
echo "Checking vLLM Judger service..."
if curl -s http://localhost:8100/health > /dev/null 2>&1; then
    echo "vLLM Judger service is running"
else
    echo "ERROR: vLLM Judger service is not running!"
    echo "Please start it first with:"
    echo "  nohup bash start_vllm_judger.sh > logs/vllm_judger.log 2>&1 &"
    echo "Then wait 1-2 minutes for it to initialize."
    exit 1
fi

# ==================== Launch Training ====================
# Use GPU 0-3 for actor training (data parallel).
# GPU 4-5 are reserved for the Image Editor and GPU 6 is reserved for the vLLM Judger.

torchrun --nproc_per_node=4 \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    grpo_rl_rig.py \
    --deepspeed_config_path config/zero3.json \
    --output_dir "${OUTPUT_DIR}" \
    --model_name_or_path "${ACTOR_MODEL}" \
    --data_file_paths "${DATA_FILE}" \
    --image_folders "${IMAGE_FOLDER}" \
    --image_editor_path "${IMAGE_EDITOR}" \
    --judger_path "${JUDGER_MODEL}" \
    --image_editor_devices "4,5" \
    --judger_devices "7" \
    --use_vllm_api true \
    --vllm_api_url "http://localhost:8100" \
    --reward_funcs image_edit format \
    --max_pixels 12845056 \
    --min_pixels 3136 \
    --max_prompt_length 1024 \
    --max_completion_length 4096 \
    --num_generations 4 \
    --temperature 1.0 \
    --top_p 0.95 \
    --top_k 50 \
    --beta 0.04 \
    --epsilon 0.2 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --logging_steps 1 \
    --bf16 \
    --torch_dtype bfloat16 \
    --data_seed 42 \
    --report_to wandb \
    --gradient_checkpointing false \
    --attn_implementation flash_attention_2 \
    --num_train_epochs 1 \
    --run_name "${RUN_NAME}" \
    --save_steps 1 \
    --save_only_model false \
    --save_total_limit 10 \
    --learning_rate 1e-5 \
    --use_peft true \
    --lora_r 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --lora_task_type CAUSAL_LM \
    --freeze_vision_modules true

echo "======================================================================"
echo "Phase 1 training completed!"
echo "Model saved to: ${OUTPUT_DIR}"
echo "======================================================================"
