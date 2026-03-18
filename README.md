# RL-RIG Demo

This repository contains the formal training code for the two-stage RL-RIG post-training pipeline:

- `Phase 1`: train the VLM actor to produce better edit instructions.
- `Phase 2`: freeze the actor and train the image editor transformer with GRPO-style updates.

The code here is a cleaned public demo extracted from the original research workspace. It excludes checkpoints, evaluation outputs, generated images, API keys, and machine-specific paths.

## Repository Layout

```text
grpo_rl_rig.py            # Phase 1 training entry
grpo_phase2.py            # Phase 2 training entry
reward_funcs.py           # Reward and judger pipeline
async_reward.py           # Async reward helpers
pipeline_reward.py        # Pipeline reward helpers
qwen3_moe_module.py       # Qwen3-VL MoE adapter for open-r1
run_phase1.sh             # Phase 1 launcher
run_phase2.sh             # Phase 2 launcher
start_vllm_judger.sh      # Judger vLLM server launcher
start_vllm_actor.sh       # Actor vLLM server launcher
config/
  zero3.json
  zero3_offload.json
  zero3_offload_aggressive.json
```

## External Dependencies

This demo expects the following local assets that are not stored in git:

- Model weights for the actor, judger, and image editor
- Training data such as `train_generated_imperfect.json`
- The `VLM-R1` / `open-r1-multimodal` codebase checked out under:

```text
<repo-root>/VLM-R1/src/open-r1-multimodal/src
```

## Environment

Recommended stack:

- Python 3.10+
- PyTorch with CUDA
- `transformers >= 4.57`
- `diffusers >= 0.36`
- `trl`
- `peft`
- `vllm`
- `deepspeed`

The original codebase also relied on `open-r1`.

## Configuration

All launch scripts are parameterized through environment variables. The most important ones are:

```bash
export CONDA_ENV_NAME=wty
export ACTOR_MODEL=/path/to/Qwen3-VL-8B-Instruct
export IMAGE_EDITOR=/path/to/Qwen-Image-Edit-2509
export JUDGER_MODEL=/path/to/Qwen3-VL-8B-Thinking
export DATA_FILE=/path/to/train_generated_imperfect.json
export IMAGE_FOLDER=/path/to/generated_images
export ACTOR_LORA_PATH=/path/to/phase1/checkpoint-31
export WANDB_API_KEY=...
```

Optional vLLM model names:

```bash
export RL_RIG_JUDGER_VLLM_MODEL_NAME=Qwen3-VL-8B-Thinking
export RL_RIG_ACTOR_VLLM_MODEL_NAME=Qwen3-VL-8B-Thinking
```

## Running

Start the judger service:

```bash
bash start_vllm_judger.sh
```

Start the actor service for Phase 2 if needed:

```bash
bash start_vllm_actor.sh
```

Run Phase 1:

```bash
bash run_phase1.sh
```

Run Phase 2:

```bash
bash run_phase2.sh
```

## Notes

- The training logic is preserved from the original workspace.
- Public release cleanup focused on secrets, path portability, and missing launch helpers.
- You will likely want to adapt GPU allocation and model names to your cluster before running.
