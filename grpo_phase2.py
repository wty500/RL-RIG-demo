#!/usr/bin/env python3
"""
RL-RIG GRPO Phase 2: train the Image Editor DiT

Architecture:
- GPU 0-5: Image Editor DiT (6-way Data Parallel)
- GPU 6: Actor VLM (Qwen3-VL-8B, frozen, initialized with Phase 1 LoRA weights)
- GPU 7: Judger VLM (Qwen3-VL-8B, inference mode)

Training flow:
1. Load the trained Phase 1 actor LoRA weights and keep the actor frozen.
2. Launch 6 Image Editor training processes with `torchrun --nproc_per_node=6`.
3. The actor proposes edit instructions, the trainable Image Editor applies them, and the Judger provides rewards.

Dataset:
- Imperfect Flux-generated images (`train_generated_imperfect.json`)

Note: Phase 2 requires a custom trainer because TRL's `GRPOTrainer` is designed for LLMs,
while the Image Editor follows a DiT architecture. This file implements a simplified GRPO trainer for that case.

Usage:
    cd <repo-root>
    bash run_phase2.sh
"""

import os
import re
import sys
import json
import math
import time
import random
import functools
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Callable
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.distributed.fsdp import ShardingStrategy, BackwardPrefetch, MixedPrecision

from PIL import Image
import pandas as pd
from tqdm import tqdm

from transformers import AutoProcessor
from diffusers import QwenImageEditPipeline, QwenImageTransformer2DModel
from diffusers.pipelines.stable_diffusion_3.pipeline_stable_diffusion_3 import retrieve_timesteps
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit import calculate_shift, calculate_dimensions
from diffusers.utils.torch_utils import randn_tensor
from peft import PeftModel
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
DEBUG_LOG_DIR = PROJECT_ROOT / "logs"
DEBUG_LOG_DIR.mkdir(parents=True, exist_ok=True)

# DeepSpeed
try:
    import deepspeed
    from deepspeed import DeepSpeedEngine
    HAS_DEEPSPEED = True
except ImportError:
    HAS_DEEPSPEED = False
    print("[Warning] DeepSpeed not available, using vanilla PyTorch")


# ============================================================================
# SDE step with log probability (from flow_grpo)
# ============================================================================

def sde_step_with_logprob(
    scheduler,
    model_output: torch.FloatTensor,
    timestep: torch.FloatTensor,
    sample: torch.FloatTensor,
    noise_level: float = 1.0,
    prev_sample: Optional[torch.FloatTensor] = None,
    generator: Optional[torch.Generator] = None,
    next_timestep: Optional[torch.FloatTensor] = None,
):
    """
    SDE step with log probability calculation for Flow Matching.

    This function propagates the flow process and computes the log probability
    of the transition, which is essential for GRPO training.

    Args:
        scheduler: The flow matching scheduler
        model_output: The direct output from learned flow model (velocity)
        timestep: The current discrete timestep in the diffusion chain
        sample: Current latent sample
        noise_level: Noise level for SDE (controls exploration)
        prev_sample: If provided, compute log_prob for this sample instead of sampling
        generator: Random number generator
        next_timestep: The next timestep (for computing sigma_prev). If None, estimated from uniform step size.

    Returns:
        prev_sample: The next latent sample
        log_prob: Log probability of the transition
        prev_sample_mean: Mean of the transition distribution
        std_dev_t: Standard deviation of the transition
    """
    # Convert to float32 to avoid overflow in bf16
    model_output = model_output.float()
    sample = sample.float()
    if prev_sample is not None:
        prev_sample = prev_sample.float()

    # Ensure timestep is on the same device as sample
    if isinstance(timestep, torch.Tensor):
        timestep = timestep.to(sample.device)
    else:
        timestep = torch.tensor(timestep, device=sample.device)

    # Compute sigma directly from timestep (sigma = timestep / num_train_timesteps)
    # This avoids the need to look up indices in scheduler.timesteps
    num_train_timesteps = scheduler.config.num_train_timesteps

    # Debug: print timestep values only the first time sigma reaches 1.
    if not hasattr(sde_step_with_logprob, '_debug_printed') and (timestep >= num_train_timesteps * 0.999).any():
        print(f"DEBUG: timestep = {timestep.cpu().numpy() if isinstance(timestep, torch.Tensor) else timestep}")
        print(f"       num_train_timesteps = {num_train_timesteps}")
        print(f"       sigma will be = {(timestep / num_train_timesteps).cpu().numpy() if isinstance(timestep, torch.Tensor) else timestep / num_train_timesteps}")
        sde_step_with_logprob._debug_printed = True

    sigma = (timestep / num_train_timesteps).view(-1, *([1] * (len(sample.shape) - 1)))

    # Compute sigma_prev from next_timestep
    if next_timestep is not None:
        if isinstance(next_timestep, torch.Tensor):
            next_timestep = next_timestep.to(sample.device)
        else:
            next_timestep = torch.tensor(next_timestep, device=sample.device)
        sigma_prev = (next_timestep / num_train_timesteps).view(-1, *([1] * (len(sample.shape) - 1)))
    else:
        # Estimate sigma_prev based on uniform step size
        step_size = 1.0 / scheduler.num_inference_steps
        sigma_prev = sigma - step_size
        sigma_prev = torch.clamp(sigma_prev, min=0.0)

    # `sigma_max` handles the sigma=1 edge case.
    # Following flow_grpo, we use sigma_prev as sigma_max to avoid dividing by zero.
    # When sigma=1, sigma_prev is about 0.95, so the denominator becomes 1 - 0.95 = 0.05.
    sigma_max = sigma_prev.squeeze()  # Use sigma_prev as sigma_max.
    dt = sigma_prev - sigma

    # Check whether sigma and dt contain invalid values.
    if torch.isnan(sigma).any() or torch.isinf(sigma).any():
        print(f"WARNING: sigma contains NaN or Inf! sigma range: [{sigma.min():.6f}, {sigma.max():.6f}]")
    if torch.isnan(dt).any() or torch.isinf(dt).any():
        print(f"WARNING: dt contains NaN or Inf! dt range: [{dt.min():.6f}, {dt.max():.6f}]")

    # Compute standard deviation for SDE
    # flow_grpo formula: std_dev_t = sqrt(sigma / (1 - where(sigma==1, sigma_max, sigma))) * noise_level
    # When sigma=1, use sigma_max (that is, sigma_prev) to avoid dividing by zero.
    std_dev_t = torch.sqrt(sigma / (1 - torch.where(sigma == 1, sigma_max, sigma))) * noise_level

    # Compute mean of the transition distribution (SDE formulation)
    # When sigma is close to 0, dividing by sigma can produce Inf, so clamp it.
    sigma_safe = torch.clamp(sigma, min=1e-8)  # Avoid division by zero.
    prev_sample_mean = (
        sample * (1 + std_dev_t**2 / (2 * sigma_safe) * dt) +
        model_output * (1 + std_dev_t**2 * (1 - sigma) / (2 * sigma_safe)) * dt
    )

    # Check `prev_sample_mean` for invalid values.
    if torch.isnan(prev_sample_mean).any() or torch.isinf(prev_sample_mean).any():
        print(f"WARNING: prev_sample_mean contains NaN or Inf!")
        print(f"  sample range: [{sample.min():.6f}, {sample.max():.6f}]")
        print(f"  model_output range: [{model_output.min():.6f}, {model_output.max():.6f}]")
        print(f"  std_dev_t range: [{std_dev_t.min():.6f}, {std_dev_t.max():.6f}]")
        print(f"  sigma range: [{sigma.min():.6f}, {sigma.max():.6f}]")
        print(f"  dt range: [{dt.min():.6f}, {dt.max():.6f}]")
        # Replace NaN/Inf values with safe fallbacks.
        prev_sample_mean = torch.nan_to_num(prev_sample_mean, nan=0.0, posinf=1.0, neginf=-1.0)

    # Sample or use provided prev_sample
    if prev_sample is None:
        variance_noise = randn_tensor(
            model_output.shape,
            generator=generator,
            device=model_output.device,
            dtype=model_output.dtype,
        )
        prev_sample = prev_sample_mean + std_dev_t * torch.sqrt(-1 * dt) * variance_noise

    # Compute log probability (Gaussian distribution)
    # log p(x) = -0.5 * ((x - μ) / σ)² - log(σ) - 0.5 * log(2π)
    log_prob = (
        -((prev_sample.detach() - prev_sample_mean) ** 2) / (2 * ((std_dev_t * torch.sqrt(-1 * dt)) ** 2))
        - torch.log(std_dev_t * torch.sqrt(-1 * dt))
        - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi)))
    )

    # Mean along all but batch dimension
    log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))

    return prev_sample, log_prob, prev_sample_mean, std_dev_t


@dataclass
class Phase2Config:
    """Phase 2 training config."""
    # Model paths
    image_editor_path: str = os.environ.get("RL_RIG_IMAGE_EDITOR_PATH", str(PROJECT_ROOT / "models" / "Qwen-Image-Edit-2509"))
    actor_base_path: str = os.environ.get("RL_RIG_ACTOR_BASE_PATH", str(PROJECT_ROOT / "models" / "Qwen3-VL-8B-Thinking"))  # Use the 8B model.
    actor_lora_path: str = None  # Path to the Phase 1 actor LoRA weights.
    judger_path: str = os.environ.get("RL_RIG_JUDGER_PATH", str(PROJECT_ROOT / "models" / "Qwen3-VL-8B-Thinking"))  # Use the 8B model.

    # GPU placement (kept consistent with Phase 1).
    # GPU 0-3: Image Editor (4-way FSDP training)
    # GPU 4-5: Image Editor inference (used for sampling)
    # GPU 6: vLLM Judger service (standalone process)
    # GPU 7: idle
    # These values can be overridden from the command line for single-process tests.
    ref_device: int = 4  # Device used by the reference transformer for KL computation.
    actor_device: int = 5  # Device used for actor inference.
    judger_device: int = 6  # Judger device (for vLLM API or local fallback).
    skip_ref_model: bool = False  # Skip loading the reference model (useful for quick tests).

    # vLLM API config
    use_vllm_api: bool = True  # Use the vLLM API service.
    vllm_api_url: str = os.environ.get("RL_RIG_VLLM_API_URL", "http://localhost:8100")  # Judger vLLM service URL.
    actor_vllm_url: str = os.environ.get("RL_RIG_ACTOR_VLLM_URL", "http://localhost:8200")  # Actor vLLM service URL.

    # Data: imperfect Flux-generated images
    data_file: str = os.environ.get("RL_RIG_DATA_FILE", str(PROJECT_ROOT / "data" / "train_generated_imperfect.json"))
    image_folder: str = os.environ.get("RL_RIG_IMAGE_FOLDER", str(PROJECT_ROOT / "generated_images"))

    # Training parameters
    output_dir: str = "./outputs/phase2"
    num_train_epochs: int = 1
    per_device_batch_size: int = 1  # Process one image at a time on each device.
    gradient_accumulation_steps: int = 1  # Update every step by default.
    learning_rate: float = 1e-6
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.001  # Very small warmup so the target learning rate is reached quickly.

    # GRPO parameters
    # Training flow:
    # 1. Each mini-batch uses the same image across GPUs and generates 4 candidates.
    # 2. Gradients are accumulated across 4 mini-batches (4 images x 4 candidates = 16 samples).
    # 3. `optimizer.step()` updates the trainable parameters.
    num_generations: int = 4  # Generate 4 candidates per image for group-wise GRPO comparison.
    beta: float = 0.04  # KL penalty coefficient, aligned with VLM-R1.
    epsilon: float = 0.2  # PPO clipping range.

    # Flow-GRPO parameters
    noise_std: float = 1.0  # Standard deviation used by the Gaussian log-probability.
    num_inference_steps: int = 20  # Number of diffusion inference steps.
    num_train_timesteps: int = 2  # Number of training timesteps used by the SDE window.

    # Logging
    logging_steps: int = 1
    save_steps: int = 1  # Save every step.
    save_total_limit: int = None  # Keep all checkpoints (LoRA is small, so no limit is needed).
    save_images: bool = False  # Whether to save images generated during training.

    # Checkpoints and resume training.
    resume_from_checkpoint: str = None  # Checkpoint path, or "auto" to locate the latest checkpoint automatically.

    # Wandb configuration.
    use_wandb: bool = True  # Whether to use wandb.
    wandb_project: str = "RL-RIG-Phase2"  # Wandb project name.
    wandb_run_name: str = None  # Wandb run name (`None` means auto-generate).
    wandb_entity: str = None  # Wandb entity (`None` uses the default).

    # Miscellaneous.
    seed: int = 42
    bf16: bool = True
    deepspeed_config: str = "config/zero3.json"
    max_steps: int = None  # Maximum number of training steps (overrides epochs).
    skip_training: bool = False  # Skip the training stage and run sampling only (for testing).


class ImageEditorDataset(torch.utils.data.Dataset):
    """Image Editor training dataset supporting both JSON and CSV formats."""

    def __init__(self, data_file: str, image_folder: str):
        self.image_folder = image_folder
        self.data = []
        
        if data_file.endswith('.json'):
            # JSON format (`train_generated_imperfect.json`).
            # Fields: `name` (image filename), `prompt` (target description).
            with open(data_file, 'r') as f:
                raw_data = json.load(f)
            
            for item in raw_data:
                # Support both field-name pairs: `name`/`image` and `prompt`/`problem`.
                img_name = item.get('name') or item.get('image')
                prompt = item.get('prompt') or item.get('problem')
                image_path = os.path.join(image_folder, img_name)
                if os.path.exists(image_path):
                    self.data.append({
                        'image_path': image_path,
                        'prompt': prompt,
                    })
        else:
            # CSV format (`trainmeta.csv`).
            # Support multiple field-name options: `filename`/`generated_image`, `sem_part`/`prompt`.
            df = pd.read_csv(data_file)
            for _, row in df.iterrows():
                # Try the available field names.
                if 'filename' in row:
                    img_name = row['filename']
                elif 'generated_image' in row:
                    img_name = row['generated_image']
                    # `generated_image` may include a path prefix, so keep only the basename.
                    if '/' in img_name:
                        img_name = os.path.basename(img_name)
                else:
                    continue

                prompt = row.get('sem_part') or row.get('prompt', '')
                image_path = os.path.join(image_folder, img_name)
                if os.path.exists(image_path):
                    self.data.append({
                        'image_path': image_path,
                        'prompt': prompt,
                    })
        
        print(f"[Dataset] Loaded {len(self.data)} samples from {data_file}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        return {
            'image_path': item['image_path'],
            'prompt': item['prompt'],
            'idx': idx,
        }


def compute_log_prob_gaussian(
    mean: torch.Tensor,
    sample: torch.Tensor,
    std: float = 1.0,
) -> torch.Tensor:
    """
    Compute the log probability under a Gaussian distribution.

    In DDPO / Flow-GRPO, each denoising step can be modeled as:
    - the policy predicts a mean value (predicted noise or velocity)
    - the actual sample is drawn from `N(mean, std^2)`

    log p(sample | state) = -0.5 * ((sample - mean) / std)^2 - log(std) - 0.5 * log(2π)

    Args:
        mean: model-predicted mean (noise / velocity) `[B, C, H, W]`
        sample: sampled value `[B, C, H, W]`
        std: standard deviation (typically `1.0` in DDPO)

    Returns:
        log_prob: `[B]` log probability for each sample
    """
    # Compute the squared difference.
    diff = (sample - mean) / std
    # log prob = -0.5 * sum((x-mu)^2/sigma^2) - d*log(sigma) - d/2*log(2*pi)
    # Constant terms can be ignored because we only care about relative differences for ratio computation.
    log_prob = -0.5 * diff.pow(2).flatten(1).sum(1)
    return log_prob


class Phase2Trainer:
    """
    Phase 2 GRPO Trainer for Image Editor DiT

    Training flow:
    1. load `(image, prompt)` from the dataset
    2. let the frozen Actor generate an edit instruction
    3. let the trainable Image Editor produce multiple edits (`num_generations`)
    4. score each edited result with the Judger
    5. compute GRPO advantages and update the Image Editor

    GRPO formula (DeepSeekMath):
    - advantage: `A_i = (r_i - mean(r)) / (std(r) + eps)`
    - PPO Loss: L = -min(ratio * A, clip(ratio, 1-ε, 1+ε) * A)
    - KL penalty: `D_KL ≈ exp(log_ref - log_pi) - (log_ref - log_pi) - 1`
    """

    def __init__(self, config: Phase2Config):
        self.config = config
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.world_size = int(os.environ.get("WORLD_SIZE", 1))
        self.global_step = 0

        # Set the device.
        torch.cuda.set_device(self.local_rank)
        self.device = torch.device(f"cuda:{self.local_rank}")

        # Initialize distributed training.
        if not dist.is_initialized() and self.world_size > 1:
            dist.init_process_group(backend='nccl')

        # Create the training process group (contains all training ranks for FSDP).
        if self.world_size > 1:
            # All ranks participate in training.
            training_ranks = list(range(self.world_size))
            self.training_pg = dist.new_group(ranks=training_ranks)
            if self.training_pg is not None:
                print(f"[Rank {self.local_rank}] Joined training process group")
        else:
            self.training_pg = None

        # Set the random seed.
        self._set_seed(config.seed)

        # Initialize models.
        self._init_models()

        # Initialize the dataloader.
        self._init_dataloader()

        # Initialize the optimizer.
        self._init_optimizer()

        # Initialize wandb (rank 0 only).
        if self.config.use_wandb and self.local_rank == 0:
            self._init_wandb()

        # Load a checkpoint if one is specified.
        if self.config.resume_from_checkpoint:
            self._load_checkpoint(self.config.resume_from_checkpoint)

        # Checkpoint bookkeeping.
        self.checkpoints = []  # [(step, path), ...]
        self.best_checkpoints = []  # [(reward, path), ...]
        self.best_checkpoint_limit = 3

    def _set_seed(self, seed: int):
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    def _init_models(self):
        """Initialize all models."""
        print(f"[Rank {self.local_rank}] Initializing models...")

        # Get the transformer block class for FSDP auto-wrap.
        from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformerBlock
        from diffusers import QwenImageEditPipeline  # Imported here because every rank needs it.

        def get_transformer_layer_cls():
            return (QwenImageTransformerBlock,)

        # All ranks: initialize the training transformer with LoRA.
        print(f"[Rank {self.local_rank}] Loading Image Editor transformer...")
        transformer = QwenImageTransformer2DModel.from_pretrained(
            self.config.image_editor_path,
            subfolder="transformer",
            torch_dtype=torch.bfloat16 if self.config.bf16 else torch.float32,
        )

        # Freeze the base model.
        for param in transformer.parameters():
            param.requires_grad = False
        print(f"[Rank {self.local_rank}] Base transformer frozen")

        # Manually inject LoRA into the attention layers.
        from peft import LoraConfig, inject_adapter_in_model
        lora_config = LoraConfig(
            r=64,  # LoRA rank
            lora_alpha=128,  # LoRA alpha
            target_modules=["to_q", "to_k", "to_v", "to_out.0"],  # Target modules.
            lora_dropout=0.0,
            bias="none",
            task_type=None,  # Do not set `task_type`; avoid adding extra parameters.
            inference_mode=False,
        )

        # Use `inject_adapter_in_model` instead of `get_peft_model`.
        transformer = inject_adapter_in_model(lora_config, transformer)

        # Count trainable parameters.
        trainable_params = sum(p.numel() for p in transformer.parameters() if p.requires_grad)
        all_params = sum(p.numel() for p in transformer.parameters())
        print(f"[Rank {self.local_rank}] LoRA added: trainable params: {trainable_params:,} || all params: {all_params:,} || trainable%: {100 * trainable_params / all_params:.4f}")

        # Enable training mode.
        transformer.train()

        # Enable gradient checkpointing.
        if hasattr(transformer, 'gradient_checkpointing_enable'):
            transformer.gradient_checkpointing_enable()
            print(f"[Rank {self.local_rank}] Gradient checkpointing enabled")

        # Wrap the transformer with FSDP (training ranks only).
        print(f"[Rank {self.local_rank}] Wrapping transformer with FSDP...")
        transformer = transformer.cpu().to(dtype=torch.float32)  # FSDP expects the module to start on CPU.

        # CPU-offload configuration to save GPU memory.
        from torch.distributed.fsdp import CPUOffload
        cpu_offload = CPUOffload(offload_params=False)  # Keep parameters on-device; offload optimizer state only.

        self.transformer = FSDP(
            transformer,
            process_group=self.training_pg,  # Use the training process group.
            auto_wrap_policy=functools.partial(
                transformer_auto_wrap_policy,
                transformer_layer_cls=get_transformer_layer_cls(),
            ),
            mixed_precision=MixedPrecision(
                param_dtype=torch.bfloat16 if self.config.bf16 else torch.float32,
                reduce_dtype=torch.bfloat16 if self.config.bf16 else torch.float32,
                buffer_dtype=torch.bfloat16 if self.config.bf16 else torch.float32,
            ),
            device_id=self.local_rank,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
            cpu_offload=cpu_offload,  # Enable CPU offload.
            use_orig_params=True,
            limit_all_gathers=True,  # Limit concurrent all-gathers to reduce peak memory.
        )

        # Apply FSDP activation checkpointing. This is critical for reducing activation memory.
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
            CheckpointImpl,
            apply_activation_checkpointing,
            checkpoint_wrapper,
        )

        def grad_checkpoint_check_fn(module):
            """Check function to determine which modules to checkpoint"""
            return isinstance(module, tuple(get_transformer_layer_cls()))

        apply_activation_checkpointing(
            self.transformer,
            checkpoint_wrapper_fn=functools.partial(
                checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT
            ),
            check_fn=grad_checkpoint_check_fn
        )
        print(f"[Rank {self.local_rank}] FSDP activation checkpointing applied")

        print(f"[Rank {self.local_rank}] Transformer wrapped with FSDP (LoRA + activation checkpointing enabled)")

        # Scheduler used during training.
        print(f"[Rank {self.local_rank}] Loading training scheduler...")
        from diffusers import FlowMatchEulerDiscreteScheduler
        self.training_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            self.config.image_editor_path,
            subfolder="scheduler",
        )
        # Disable dynamic shifting to avoid requiring `mu`.
        self.training_scheduler.config.use_dynamic_shifting = False
        # Initialize timesteps before first use.
        self.training_scheduler.set_timesteps(self.config.num_inference_steps, device=self.device)

        # Training ranks also need a sampling pipeline.
        # Create a pipeline that uses the FSDP-trained transformer.
        print(f"[Rank {self.local_rank}] Creating sampling pipeline for trained transformer...")

        # Load the remaining pipeline components (`text_encoder`, `vae`, `scheduler`, etc.).
        self.sampling_pipeline = QwenImageEditPipeline.from_pretrained(
            self.config.image_editor_path,
            torch_dtype=torch.bfloat16,
        ).to(self.device)

        # Replace the pipeline transformer with the FSDP-trained transformer.
        # Note: this should be put in eval mode during sampling.
        self.sampling_pipeline.transformer = self.transformer

        # Set the other components to eval mode.
        self.sampling_pipeline.text_encoder.eval()
        if hasattr(self.sampling_pipeline, 'vae'):
            self.sampling_pipeline.vae.eval()

        # Load `ref_transformer` for KL computation, shard it with FSDP across ranks, and keep it frozen.
        print(f"[Rank {self.local_rank}] Loading ref_transformer for KL calculation...")

        # Load the full model only on rank 0; other ranks create an empty shell.
        if self.local_rank == 0:
            ref_transformer = QwenImageTransformer2DModel.from_pretrained(
                self.config.image_editor_path,
                subfolder="transformer",
                torch_dtype=torch.bfloat16 if self.config.bf16 else torch.float32,
            )
        else:
            # Other ranks create an empty model; FSDP will synchronize weights through `sync_module_states`.
            config_ref = QwenImageTransformer2DModel.load_config(
                self.config.image_editor_path,
                subfolder="transformer"
            )
            ref_transformer = QwenImageTransformer2DModel.from_config(config_ref)
            ref_transformer = ref_transformer.to(
                dtype=torch.bfloat16 if self.config.bf16 else torch.float32
            )

        # Freeze `ref_transformer`.
        for param in ref_transformer.parameters():
            param.requires_grad = False
        ref_transformer.eval()

        # Wrap `ref_transformer` with FSDP and shard it across all ranks.
        print(f"[Rank {self.local_rank}] Wrapping ref_transformer with FSDP...")

        self.ref_transformer = FSDP(
            ref_transformer,
            process_group=self.training_pg,
            auto_wrap_policy=functools.partial(
                transformer_auto_wrap_policy,
                transformer_layer_cls=get_transformer_layer_cls(),
            ),
            mixed_precision=MixedPrecision(
                param_dtype=torch.bfloat16 if self.config.bf16 else torch.float32,
                reduce_dtype=torch.bfloat16 if self.config.bf16 else torch.float32,
                buffer_dtype=torch.bfloat16 if self.config.bf16 else torch.float32,
            ),
            device_id=self.local_rank,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
            use_orig_params=True,
            limit_all_gathers=True,
            sync_module_states=True,  # Synchronize weights from rank 0 to the other ranks.
        )
        print(f"[Rank {self.local_rank}] ref_transformer wrapped with FSDP")

        # 3. Initialize the frozen Actor on rank 0.
        if self.local_rank == 0:
            print(f"[Rank 0] Loading Actor on GPU {self.config.actor_device}...")
            self._init_actor()

            # 4. Initialize the frozen Judger.
            print(f"[Rank 0] Loading Judger on GPU {self.config.judger_device}...")
            self._init_judger()

        # Synchronize all processes.
        if dist.is_initialized():
            dist.barrier()

    def _init_actor(self):
        """Initialize the Actor VLM through the vLLM HTTP API."""
        print(f"[Rank 0] Using Actor vLLM API at {self.config.actor_vllm_url}...")

        # Do not initialize vLLM inside the training process; call it through HTTP instead.
        # The Actor vLLM service should already be running on its dedicated GPU.
        self.actor_model = None
        self.actor_processor = None

        # Load the processor for image preprocessing only.
        from transformers import AutoProcessor
        self.actor_processor = AutoProcessor.from_pretrained(
        self.config.actor_base_path,
            trust_remote_code=True
        )

        print(f"[Rank 0] Actor API configured")

    def _init_judger(self):
        """Initialize the Judger VLM, either through the vLLM API or as a local model."""
        if self.config.use_vllm_api:
            # Use the vLLM API service.
            print(f"[Rank 0] Using vLLM API at {self.config.vllm_api_url}")
            self.judger_model = None
            self.judger_processor = None
            # Check whether the vLLM service is reachable.
            import requests
            try:
                resp = requests.get(f"{self.config.vllm_api_url}/health", timeout=5)
                if resp.status_code == 200:
                    print(f"[Rank 0] vLLM API is healthy")
                else:
                    print(f"[Rank 0] Warning: vLLM API returned status {resp.status_code}")
            except Exception as e:
                print(f"[Rank 0] Warning: Cannot connect to vLLM API: {e}")
        else:
            # Load the model locally.
            from transformers import AutoModelForImageTextToText

            judger_device = f"cuda:{self.config.judger_device}"

            self.judger_processor = AutoProcessor.from_pretrained(
                self.config.judger_path,
                trust_remote_code=True
            )

            # Use `AutoModel` to detect the model class automatically.
            self.judger_model = AutoModelForImageTextToText.from_pretrained(
                self.config.judger_path,
                torch_dtype=torch.bfloat16 if self.config.bf16 else torch.float32,
                device_map={"": judger_device},
                trust_remote_code=True,
            )

            self.judger_model.eval()
            self.judger_model.requires_grad_(False)

    def _init_dataloader(self):
        """Initialize the dataloader."""
        dataset = ImageEditorDataset(
            self.config.data_file,
            self.config.image_folder
        )

        # All GPUs see the same data, so do not use `DistributedSampler`.
        # Each GPU is responsible for a different candidate from the same sample.
        self.dataloader = DataLoader(
            dataset,
            batch_size=self.config.per_device_batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
        )

        self.num_training_steps = (
            len(self.dataloader) // self.config.gradient_accumulation_steps
            * self.config.num_train_epochs
        )

        print(f"[Rank {self.local_rank}] Dataset size: {len(dataset)}")
        print(f"[Rank {self.local_rank}] Training steps: {self.num_training_steps}")

    def _init_optimizer(self):
        """Initialize the optimizer."""
        # Only the training ranks need an optimizer; the sampler rank does not.
        if self.local_rank == 4:
            self.optimizer = None
            self.lr_scheduler = None
            return

        # Optimize only the transformer parameters.
        trainable_params = [p for p in self.transformer.parameters() if p.requires_grad]

        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        # Learning-rate scheduler.
        warmup_steps = int(self.num_training_steps * self.config.warmup_ratio)

        def lr_lambda(step):
            if step < warmup_steps:
                return step / max(1, warmup_steps)
            else:
                progress = (step - warmup_steps) / max(1, self.num_training_steps - warmup_steps)
                return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    def generate_edit_instruction(self, image_path: str, target_prompt: str) -> str:
        """
        Generate an edit instruction with the Actor (accelerated by vLLM).

        **New design:**
        - all GPUs process the same sample
        - only rank 0 generates the instruction and broadcasts it to the other GPUs
        """
        print(f"[Rank {self.local_rank}] Entering generate_edit_instruction", flush=True)

        if self.local_rank == 0:
            from PIL import Image
            from vllm import SamplingParams

            image = Image.open(image_path).convert("RGB")

            # Log the image metadata sent to vLLM (verbose only on rank 0).
            if self.local_rank == 0:
                print(f"\n{'='*80}")
                print(f"[Actor Input] Step {self.global_step}")
                print(f"{'='*80}")
                print(f"Image path: {image_path}")
                print(f"Image size: {image.size}")
                print(f"Image mode: {image.mode}")
                print(f"Target prompt: {target_prompt[:200]}{'...' if len(target_prompt) > 200 else ''}")
                print(f"{'='*80}\n")

            query = f"""Given this image, generate an editing instruction to make it satisfy the following description:

Target description: {target_prompt}

Think step by step about what changes are needed. Then put your final, concise editing instruction inside \\boxed{{}}.
Example format: \\boxed{{Add a red car on the left side}}"""

            # vLLM expects a different input format.
            # Convert the image into a format supported by vLLM.
            try:
                # Build the prompt in the text format expected by vLLM.
                # For VLMs, vLLM supports passing images directly.
                from vllm.inputs import TextPrompt

                # Apply the chat template.
                messages = [{
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": query},
                    ],
                }]

                # Call the Actor vLLM service over HTTP.
                import requests
                import base64
                from io import BytesIO

                # Convert the image to base64.
                buffered = BytesIO()
                image.save(buffered, format="PNG")
                img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')

                # Log base64-encoding statistics.
                print(f"[Actor] Base64 encoded image size: {len(img_base64)} characters")
                print(f"[Actor] Sending request to {self.config.actor_vllm_url}")

                # Optionally save a debug copy of the image during the first few steps.
                if self.global_step < 3:
                    # Use the image filename as the identifier so multiple samples do not overwrite each other.
                    img_basename = os.path.basename(image_path).replace('.png', '')
                    debug_img_path = DEBUG_LOG_DIR / f"debug_actor_input_step{self.global_step}_{img_basename}.png"
                    image.save(debug_img_path)
                    print(f"[Actor] Debug image saved to: {debug_img_path}")

                # Build the API request.
                # The vLLM service uses the full loaded model path as the model name.
                payload = {
                    "model": os.environ.get("RL_RIG_ACTOR_VLLM_MODEL_NAME", "Qwen3-VL-8B-Thinking"),
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_base64}"}},
                                {"type": "text", "text": query}
                            ]
                        }
                    ],
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "max_tokens": 8192,  # Increased to 8192 to reduce truncation risk.
                }

                # Call the API.
                response_data = requests.post(
                    f"{self.config.actor_vllm_url}/v1/chat/completions",
                    json=payload,
                    timeout=300
                ).json()

                # Debug: print the returned payload.
                if 'choices' not in response_data:
                    print(f"[Actor] API Response Error: {response_data}")
                    raise KeyError(f"'choices' not in response. Got: {response_data}")

                response = response_data['choices'][0]['message']['content']

                # Log the raw output.
                print(f"\n{'='*80}")
                print(f"[Actor Raw Output] Step {self.global_step}")
                print(f"{'='*80}")
                print(response)
                print(f"{'='*80}\n")

                # Parse the edit instruction using the `\boxed{}` format.
                if "\\boxed{" in response:
                    edit_instruction = response.split("\\boxed{")[-1].split("}")[0].strip()
                elif "boxed{" in response:
                    edit_instruction = response.split("boxed{")[-1].split("}")[0].strip()
                else:
                    # Fallback: take the last non-empty line.
                    lines = [l.strip() for l in response.strip().split('\n') if l.strip()]
                    edit_instruction = lines[-1] if lines else response.strip()

                print(f"[Actor Extracted Instruction] {edit_instruction}")

            except Exception as e:
                print(f"[Actor] Error: {e}")
                edit_instruction = f"Make the image match: {target_prompt}"

            # Create a fixed-length tensor (512) for broadcast.
            instruction_chars = [ord(c) for c in edit_instruction[:512]]
            # Pad it to length 512.
            instruction_chars = instruction_chars + [0] * (512 - len(instruction_chars))
            instruction_tensor = torch.tensor(
                instruction_chars,
                dtype=torch.long,
                device=self.device
            )
        else:
            instruction_tensor = torch.zeros(512, dtype=torch.long, device=self.device)

        # Broadcast the instruction.
        # CRITICAL: the sampler rank must also synchronize even though it does not join the `training_pg` broadcast.
        # Otherwise a deadlock appears: training ranks wait for the instruction broadcast while the sampler rank has already moved on.
        print(f"[Rank {self.local_rank}] Before instruction broadcast/barrier", flush=True)
        if dist.is_initialized():
            if self.training_pg is not None:
                # Training ranks: broadcast through `training_pg`.
                print(f"[Rank {self.local_rank}] Broadcasting instruction...", flush=True)
                dist.broadcast(instruction_tensor, src=0, group=self.training_pg)
                print(f"[Rank {self.local_rank}] Instruction broadcast complete", flush=True)

            # All ranks, including the sampler rank, synchronize here.
            print(f"[Rank {self.local_rank}] Entering barrier...", flush=True)
            dist.barrier()  # Use the default process group, which includes all ranks.
            print(f"[Rank {self.local_rank}] Barrier complete", flush=True)

        if self.local_rank != 0 and self.training_pg is not None:
            # Non-source ranks decode the broadcast result.
            edit_instruction = ''.join([chr(c) for c in instruction_tensor.tolist() if 0 < c < 0x110000])
        elif self.local_rank == 4:
            # The sampler rank does not participate in the `training_pg` broadcast, but still needs a local variable.
            # Decode from the tensor anyway to avoid `UnboundLocalError`, even if it is all zeros.
            edit_instruction = ''.join([chr(c) for c in instruction_tensor.tolist() if 0 < c < 0x110000]).strip()
            # If decoding yields an empty string, fall back to a harmless default.
            if not edit_instruction:
                edit_instruction = ""  # The sampler rank does not use this value; it only avoids an error.

        return edit_instruction

    def edit_image_with_logprob(
        self,
        image_path: str,
        edit_instruction: str,
        num_samples: int = 4,
        num_inference_steps: int = 20,
        sde_window_size: int = 2,
    ) -> List[Dict[str, Any]]:
        """
        Run image editing while recording log probabilities.

        **Refactored design:**
        - each training rank samples one image with the FSDP-trained transformer
        - gather the four sampling results with `all_gather`
        - the sampler rank does not participate in training and is only used for the KL-side logic

        Args:
            image_path: input image path
            edit_instruction: edit instruction
            num_samples: total number of generated samples (should match the number of training GPUs)
            num_inference_steps: number of inference steps
            sde_window_size: SDE window size

        Returns:
            List of dicts with sampling data for training
        """
        print(f"[Rank {self.local_rank}] Entering edit_image_with_logprob", flush=True)

        if self.training_pg is not None:
            # Each training rank samples one image.
            print(f"[Rank {self.local_rank}] Sampling with trained transformer...", flush=True)

            # Switch to eval mode.
            self.transformer.eval()

            with torch.no_grad():
                # Give each rank a different seed.
                my_sample = self._sample_one_image(
                    image_path,
                    edit_instruction,
                    num_inference_steps=num_inference_steps,
                    sde_window_size=sde_window_size,
                    seed=42 + self.global_step * 100 + self.local_rank
                )

            print(f"[Rank {self.local_rank}] Sampling complete", flush=True)

            # Gather all samples with `all_gather`.
            all_samples = [None] * self.world_size
            if dist.is_initialized():
                print(f"[Rank {self.local_rank}] All-gathering samples...", flush=True)
                dist.all_gather_object(all_samples, my_sample, group=self.training_pg)
                print(f"[Rank {self.local_rank}] All-gather complete", flush=True)
            else:
                all_samples[self.local_rank] = my_sample

            return all_samples


    def _sample_one_image(
        self,
        image_path: str,
        edit_instruction: str,
        num_inference_steps: int = 28,
        sde_window_size: int = 2,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Sample a single image with the FSDP-trained transformer.

        Args:
            image_path: input image path
            edit_instruction: edit instruction
            num_inference_steps: number of inference steps
            sde_window_size: SDE window size
            seed: random seed

        Returns:
            Dict containing `image`, `latents`, `log_probs`, and `timesteps`.
        """
        from PIL import Image
        import random
        import numpy as np

        # Load the image.
        image = Image.open(image_path).convert("RGB")

        # Random SDE window (following Flow-GRPO)
        # Use `global_step` and `local_rank` in the RNG seed so each rank and step differs.
        window_rng = random.Random(42 + self.global_step * 1000 + self.local_rank)
        sde_window_range = (0, min(8, num_inference_steps - sde_window_size))
        if sde_window_size > 0 and sde_window_range[1] > sde_window_range[0]:
            start = window_rng.randint(sde_window_range[0], sde_window_range[1])
            end = start + sde_window_size
            sde_window = (start, end)
        else:
            sde_window = (0, num_inference_steps - 1)

        # Random CFG scale
        cfg_scale = window_rng.uniform(4.0, 6.0)
        noise_level = 0.7

        # Sample with the FSDP transformer.
        # Note: this path needs the full denoising loop.
        # For now, call `_sample_with_logprob_fsdp` to keep the implementation manageable.
        result = self._sample_with_logprob_fsdp(
            image=image,
            prompt=edit_instruction,
            num_inference_steps=num_inference_steps,
            sde_window=sde_window,
            cfg_scale=cfg_scale,
            noise_level=noise_level,
            seed=seed,
        )

        return result

    def _sample_with_logprob_fsdp(
        self,
        image,
        prompt,
        num_inference_steps,
        sde_window,
        cfg_scale,
        noise_level,
        seed,
    ):
        """
        Sample with the FSDP transformer and compute `log_probs`.

        Reuse the logic from `_sample_with_logprob`, but run it through `self.sampling_pipeline`.
        (its transformer has already been replaced with the FSDP-trained transformer).
        """
        # Sample with `sampling_pipeline`.
        # `sampling_pipeline.transformer` has already been replaced by the FSDP-trained transformer.
        pipe = self.sampling_pipeline
        device = self.device

        # Call `_sample_with_logprob` for the actual sampling pass.
        result = self._sample_with_logprob(
            pipe=pipe,
            image=image,
            prompt=prompt,
            generator=torch.Generator(device=device).manual_seed(seed),
            num_inference_steps=num_inference_steps,
            sde_window_size=sde_window[1] - sde_window[0],
            device=device,
        )

        # Convert key names to the format expected by the training code.
        # `_sample_with_logprob` returns `all_latents`, `all_log_probs`, `all_timesteps`, and `all_next_timesteps` as lists.
        # The training code expects `latents`, `next_latents`, `log_probs`, `timesteps`, and `next_timesteps` as tensors.

        # Convert lists to tensors.
        # all_latents: list of [B, ...] -> [B, num_timesteps, ...]
        # all_log_probs: list of [B] -> [B, num_timesteps]
        # all_timesteps: list of scalar -> [num_timesteps]
        # all_next_timesteps: list of scalar -> [num_timesteps]

        if len(result['all_latents']) > 0:
            # `all_latents` contains `[latents_0, latents_1, ..., latents_T]`.
            # `latents_0` is the latent state at the start of the SDE window.
            # `latents_1, ..., latents_T` are the latent states after each SDE step.

            # For training, we need:
            # - `latents`: `[latents_0, ..., latents_{T-1}]` (current state)
            # - `next_latents`: `[latents_1, ..., latents_T]` (next state)

            all_latents_list = result['all_latents']

            # `latents`: first `T` states, excluding the last one.
            latents_list = all_latents_list[:-1]
            # `next_latents`: last `T` states, excluding the first one.
            next_latents_list = all_latents_list[1:]

            if len(latents_list) > 0:
                latents_tensor = torch.stack(latents_list, dim=1)  # [B, T, ...]
                next_latents_tensor = torch.stack(next_latents_list, dim=1)  # [B, T, ...]
                log_probs_tensor = torch.stack(result['all_log_probs'], dim=1)  # [B, T]
                timesteps_tensor = torch.stack(result['all_timesteps'], dim=0)  # [T]
                next_timesteps_tensor = torch.stack(result['all_next_timesteps'], dim=0)  # [T]
            else:
                # If only one latent was collected, training cannot proceed.
                latents_tensor = None
                next_latents_tensor = None
                log_probs_tensor = None
                timesteps_tensor = None
                next_timesteps_tensor = None
        else:
            # If no data was collected because the SDE window is empty, return `None`.
            latents_tensor = None
            next_latents_tensor = None
            log_probs_tensor = None
            timesteps_tensor = None
            next_timesteps_tensor = None

        converted_result = {
            'image': result['image'],
            'latents': latents_tensor,
            'next_latents': next_latents_tensor,
            'log_probs': log_probs_tensor,
            'timesteps': timesteps_tensor,
            'next_timesteps': next_timesteps_tensor,
            'image_latents': result['image_latents'],
            'prompt_embeds': result['prompt_embeds'],
            'prompt_embeds_mask': result['prompt_embeds_mask'],
            'negative_prompt_embeds': result['negative_prompt_embeds'],
            'negative_prompt_embeds_mask': result['negative_prompt_embeds_mask'],
        }

        return converted_result

    def _sample_on_rank4(
        self,
        image_path: str,
        edit_instruction: str,
        num_samples: int,
        num_inference_steps: int,
        sde_window_size: int,
    ) -> List[Dict[str, Any]]:
        """
        Run sampling on the sampler GPU and compute `log_probs`.
        Follows the `flow_grpo` implementation.

        This path now uses the full denoising loop to compute `log_probs`.
        """
        print(f"[Rank {self.local_rank}] Using _sample_on_rank4_old for log_probs calculation...")
        return self._sample_on_rank4_old(
            image_path=image_path,
            edit_instruction=edit_instruction,
            num_samples=num_samples,
            num_inference_steps=num_inference_steps,
            sde_window_size=sde_window_size,
        )

    def _sde_step_with_logprob(
        self,
        model_output,
        timestep,
        sample,
        noise_level=1.0,
        generator=None,
    ):
        """
        SDE step with log_prob calculation
        Reference: `flow_grpo/diffusers_patch/sd3_sde_with_logprob.py`.
        """
        import math
        import torch
        from diffusers.utils.torch_utils import randn_tensor

        # Convert to `float32`.
        model_output = model_output.float()
        sample = sample.float()

        # Get sigma values.
        scheduler = self.sampling_pipeline.scheduler
        step_index = scheduler.index_for_timestep(timestep)
        prev_step_index = step_index + 1

        sigma = scheduler.sigmas[step_index]
        sigma_prev = scheduler.sigmas[prev_step_index] if prev_step_index < len(scheduler.sigmas) else torch.tensor(0.0)
        sigma_max = scheduler.sigmas[1].item()

        dt = sigma_prev - sigma

        # Compute `std_dev_t`.
        std_dev_t = torch.sqrt(sigma / (1 - torch.where(sigma == 1, torch.tensor(sigma_max), sigma))) * noise_level

        # Compute `prev_sample_mean`.
        prev_sample_mean = sample * (1 + std_dev_t**2 / (2 * sigma) * dt) + model_output * (1 + std_dev_t**2 * (1 - sigma) / (2 * sigma)) * dt

        # Sample the next latent.
        variance_noise = randn_tensor(
            model_output.shape,
            generator=generator,
            device=model_output.device,
            dtype=model_output.dtype,
        )
        prev_sample = prev_sample_mean + std_dev_t * torch.sqrt(-1 * dt) * variance_noise

        # Compute `log_prob`.
        log_prob = (
            -((prev_sample.detach() - prev_sample_mean) ** 2) / (2 * ((std_dev_t * torch.sqrt(-1 * dt))**2))
            - torch.log(std_dev_t * torch.sqrt(-1 * dt))
            - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi)))
        )

        # mean along all but batch dimension
        log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))

        return prev_sample, log_prob, prev_sample_mean, std_dev_t

    def _sample_with_logprob(
        self,
        pipe,
        image,
        prompt,
        generator,
        num_inference_steps,
        sde_window_size,
        device,
    ):
        """
        Run sampling with log-probability tracking.
        Reference: `flow_grpo/diffusers_patch/qwenimage_edit_pipeline_with_logprob.py`.
        """
        import torch
        import numpy as np
        import random
        import math
        from diffusers.utils.torch_utils import randn_tensor

        # Prepare inputs.
        true_cfg_scale = 4.0
        negative_prompt = " "
        noise_level = 1.0

        # Compute the correct image size, following the standard pipeline.
        import math
        def calculate_dimensions(target_area, ratio):
            width = math.sqrt(target_area * ratio)
            height = width / ratio
            width = round(width / 32) * 32
            height = round(height / 32) * 32
            return width, height, None

        image_size = image.size  # (width, height)
        calculated_width, calculated_height, _ = calculate_dimensions(1024 * 1024, image_size[0] / image_size[1])

        # Encode the prompt.
        # Resize the image before `encode_prompt`, following the standard pipeline.
        prompt_image = pipe.image_processor.resize(image, calculated_height, calculated_width)
        prompt_image_for_encode = pipe.image_processor.preprocess(prompt_image, calculated_height, calculated_width)

        # Positive prompt.
        prompt_embeds, prompt_embeds_mask = pipe.encode_prompt(
            image=prompt_image,  # Use a PIL image here.
            prompt=prompt,
            device=device,
            num_images_per_prompt=1,
            max_sequence_length=512,
        )

        # Negative prompt.
        negative_prompt_embeds, negative_prompt_embeds_mask = pipe.encode_prompt(
            image=prompt_image,  # Use a PIL image here.
            prompt=negative_prompt,
            device=device,
            num_images_per_prompt=1,
            max_sequence_length=512,
        )

        # Pad masks to the same length before concatenation.
        max_seq_len = max(prompt_embeds_mask.shape[1], negative_prompt_embeds_mask.shape[1])
        if prompt_embeds_mask.shape[1] < max_seq_len:
            pad_len = max_seq_len - prompt_embeds_mask.shape[1]
            prompt_embeds_mask = torch.nn.functional.pad(prompt_embeds_mask, (0, pad_len), value=0)
            prompt_embeds = torch.nn.functional.pad(prompt_embeds, (0, 0, 0, pad_len), value=0)
        if negative_prompt_embeds_mask.shape[1] < max_seq_len:
            pad_len = max_seq_len - negative_prompt_embeds_mask.shape[1]
            negative_prompt_embeds_mask = torch.nn.functional.pad(negative_prompt_embeds_mask, (0, pad_len), value=0)
            negative_prompt_embeds = torch.nn.functional.pad(negative_prompt_embeds, (0, 0, 0, pad_len), value=0)

        # Prepare inputs.
        batch_size = 1
        height = calculated_height
        width = calculated_width

        # Prepare the image tensor for `prepare_latents`.
        # Use the already resized image.
        image_for_latents = pipe.image_processor.preprocess(prompt_image, calculated_height, calculated_width).unsqueeze(2)

        # Initialize `latents` and `image_latents` through `prepare_latents`.
        num_channels_latents = pipe.transformer.config.in_channels // 4
        latents, image_latents = pipe.prepare_latents(
            image_for_latents,
            batch_size,
            num_channels_latents,
            height,
            width,
            prompt_embeds.dtype,
            device,
            generator,
            None,
        )

        # Prepare timesteps.
        # Compute `mu` (shift) for dynamic shifting.
        image_seq_len = latents.shape[1]
        mu = 0.5  # Default value; adjust it if the scheduler config requires that.
        if hasattr(pipe.scheduler.config, 'base_shift'):
            # Use `calculate_shift` when it is available.
            try:
                from diffusers.pipelines.flux.pipeline_flux import calculate_shift
                mu = calculate_shift(
                    image_seq_len,
                    pipe.scheduler.config.get("base_image_seq_len", 256),
                    pipe.scheduler.config.get("max_image_seq_len", 4096),
                    pipe.scheduler.config.get("base_shift", 0.5),
                    pipe.scheduler.config.get("max_shift", 1.15),
                )
            except:
                mu = 0.5

        pipe.scheduler.set_timesteps(num_inference_steps, device=device, mu=mu)
        timesteps = pipe.scheduler.timesteps

        # Compute the SDE window.
        # `sde_window_size` is passed in and determines how many timesteps to collect.
        # Convert it into a `(start, end)` interval.
        # Following Flow-GRPO, place the SDE window in the early timesteps (first 8 steps).
        # Use `global_step` and `local_rank` in the RNG seed so each rank and step differs.
        window_rng = random.Random(42 + self.global_step * 1000 + self.local_rank)
        sde_window_range = (0, min(8, num_inference_steps - sde_window_size))
        if sde_window_size > 0 and sde_window_range[1] > sde_window_range[0]:
            start = window_rng.randint(sde_window_range[0], sde_window_range[1])
            end = start + sde_window_size
            sde_window = (start, end)
            noise_level = 0.7
        else:
            # If `sde_window_size` is invalid, use the full inference trajectory.
            sde_window = (0, num_inference_steps)
            noise_level = 0.0

        print(f'[SDE] window: {sde_window}, noise_level: {noise_level:.2f}, total steps: {len(timesteps)}')

        # Collect trajectory data.
        all_latents = []
        all_log_probs = []
        all_timesteps = []
        all_next_timesteps = []

        # Denoising loop
        for i, t in enumerate(timesteps):
            # Determine the current noise level.
            if i < sde_window[0]:
                cur_noise_level = 0
            elif i == sde_window[0]:
                cur_noise_level = noise_level
                all_latents.append(latents.clone())
            elif i > sde_window[0] and i < sde_window[1]:
                cur_noise_level = noise_level
            else:
                cur_noise_level = 0

            # Transformer forward
            timestep = t.expand(latents.shape[0]).to(latents.dtype)
            latent_model_input = torch.cat([latents, image_latents], dim=1)

            # CFG
            noise_pred = pipe.transformer(
                hidden_states=torch.cat([latent_model_input, latent_model_input], dim=0),
                timestep=torch.cat([timestep, timestep], dim=0) / 1000,
                guidance=None,
                encoder_hidden_states_mask=torch.cat([prompt_embeds_mask, negative_prompt_embeds_mask], dim=0),
                encoder_hidden_states=torch.cat([prompt_embeds, negative_prompt_embeds], dim=0),
                img_shapes=[[(1, height // 16, width // 16), (1, height // 16, width // 16)]] * 2,
                txt_seq_lens=[prompt_embeds_mask.sum().item(), negative_prompt_embeds_mask.sum().item()],
            )[0]

            noise_pred, neg_noise_pred = noise_pred.chunk(2, dim=0)
            noise_pred = noise_pred[:, :latents.size(1)]
            neg_noise_pred = neg_noise_pred[:, :latents.size(1)]

            # CFG combination
            comb_pred = neg_noise_pred + true_cfg_scale * (noise_pred - neg_noise_pred)
            cond_norm = torch.norm(noise_pred, dim=-1, keepdim=True)
            noise_norm = torch.norm(comb_pred, dim=-1, keepdim=True)
            noise_pred = comb_pred * (cond_norm / noise_norm)

            # SDE step with log_prob
            latents_dtype = latents.dtype
            latents, log_prob, prev_latents_mean, std_dev_t = self._sde_step_with_logprob(
                noise_pred.float(),
                t,
                latents.float(),
                noise_level=cur_noise_level,
                generator=generator,
            )

            if latents.dtype != latents_dtype:
                latents = latents.to(latents_dtype)

            # Collect training data.
            if i >= sde_window[0] and i < sde_window[1]:
                all_latents.append(latents.clone())
                all_log_probs.append(log_prob)
                all_timesteps.append(t)
                # Collect `next_timestep`.
                if i + 1 < len(timesteps):
                    all_next_timesteps.append(timesteps[i + 1])
                else:
                    all_next_timesteps.append(torch.tensor(0.0, device=device))

        # Decode
        latents = pipe._unpack_latents(latents, height, width, pipe.vae_scale_factor)
        latents = latents.to(pipe.vae.dtype)
        latents_mean = torch.tensor(pipe.vae.config.latents_mean).view(1, pipe.vae.config.z_dim, 1, 1, 1).to(latents.device, latents.dtype)
        latents_std = 1.0 / torch.tensor(pipe.vae.config.latents_std).view(1, pipe.vae.config.z_dim, 1, 1, 1).to(latents.device, latents.dtype)
        latents = latents / latents_std + latents_mean
        image_output = pipe.vae.decode(latents, return_dict=False)[0][:, :, 0]
        image_output = pipe.image_processor.postprocess(image_output, output_type="pil")[0]

        return {
            'image': image_output,
            'all_latents': all_latents,
            'all_log_probs': all_log_probs,
            'all_timesteps': all_timesteps,
            'all_next_timesteps': all_next_timesteps,
            'image_latents': image_latents,
            'prompt_embeds': prompt_embeds,
            'prompt_embeds_mask': prompt_embeds_mask,
            'negative_prompt_embeds': negative_prompt_embeds,
            'negative_prompt_embeds_mask': negative_prompt_embeds_mask,
        }

    def _sample_on_rank4_old(
        self,
        image_path: str,
        edit_instruction: str,
        num_samples: int,
        num_inference_steps: int,
        sde_window_size: int,
    ) -> List[Dict[str, Any]]:
        """
        Legacy manual sampling implementation kept for reference.
        """
        image = Image.open(image_path).convert("RGB")
        all_results = []

        # Use `sampling_pipeline` on the sampler GPU.
        pipe = self.sampling_pipeline
        device = self.device  # This is the sampler device.

        # Important: handle one sample at a time so each sample gets its own generator.
        # This preserves output diversity.
        batch_size = 1
        num_batches = num_samples

        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, num_samples)
            current_batch_size = end_idx - start_idx

            # Prepare generators for the current batch.
            generators = [
                torch.Generator(device=device).manual_seed(42 + start_idx + i + self.global_step * 100)
                for i in range(current_batch_size)
            ]

            # Prepare the image.
            image_size = image.size
            calculated_width, calculated_height, _ = calculate_dimensions(1024 * 1024, image_size[0] / image_size[1])
            height = calculated_height
            width = calculated_width
            multiple_of = pipe.vae_scale_factor * 2
            width = width // multiple_of * multiple_of
            height = height // multiple_of * multiple_of

            # Preprocess the image and replicate it `current_batch_size` times.
            prompt_image = pipe.image_processor.resize(image, calculated_height, calculated_width)
            prompt_image = pipe.image_processor.preprocess(prompt_image, calculated_height, calculated_width)
            # Replicate into a batch.
            prompt_images = prompt_image.repeat(current_batch_size, 1, 1, 1)
            image_input = prompt_images.unsqueeze(2)

            # Encode the prompt for the current batch.
            prompt_embeds, prompt_embeds_mask = pipe.encode_prompt(
                image=torch.cat([prompt_images, prompt_images], dim=0),
                prompt=[edit_instruction] * current_batch_size + [" "] * current_batch_size,
                device=device,
                num_images_per_prompt=1,
                max_sequence_length=512,
            )
            pos_prompt_embeds, neg_prompt_embeds = prompt_embeds.chunk(2, dim=0)
            pos_prompt_embeds_mask, neg_prompt_embeds_mask = prompt_embeds_mask.chunk(2, dim=0)

            # Prepare latents（batch）
            num_channels_latents = pipe.transformer.config.in_channels // 4
            latents, image_latents = pipe.prepare_latents(
                image_input,
                current_batch_size,  # batch_size
                num_channels_latents,
                height,
                width,
                pos_prompt_embeds.dtype,
                device,
                generators[0] if current_batch_size == 1 else None,  # Do not pass a single generator in true batch mode.
                None,
            )

            # Prepare timesteps
            sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
            image_seq_len = latents.shape[1]
            mu = calculate_shift(
                image_seq_len,
                pipe.scheduler.config.get("base_image_seq_len", 256),
                pipe.scheduler.config.get("max_image_seq_len", 4096),
                pipe.scheduler.config.get("base_shift", 0.5),
                pipe.scheduler.config.get("max_shift", 1.15),
            )
            timesteps, num_inference_steps = retrieve_timesteps(
                pipe.scheduler,
                num_inference_steps,
                device,
                sigmas=sigmas,
                mu=mu,
            )

            # Use a random SDE window, following Flow-GRPO.
            # `sde_window_size` controls the window length, while `sde_window_range` controls where the window may start.
            # Example: `sde_window_size=3, range=(0, 8)` may yield `(0, 3)`, `(2, 5)`, `(5, 8)`, and so on.
            # Seed the RNG with `global_step`, `batch_idx`, and `local_rank` so each rank-step pair differs.
            window_rng = random.Random(42 + self.global_step * 1000 + batch_idx * 10 + self.local_rank)
            sde_window_range = (0, min(8, num_inference_steps - sde_window_size))
            if sde_window_size > 0 and sde_window_range[1] > sde_window_range[0]:
                start = window_rng.randint(sde_window_range[0], sde_window_range[1])
                end = start + sde_window_size
                sde_window = (start, end)
            else:
                # If `sde_window_size=0`, train on all steps except the last one.
                sde_window = (0, num_inference_steps - 1)

            # Randomize CFG scale in `[4.0, 6.0]` to improve instruction following while preserving diversity.
            cfg_scale = window_rng.uniform(4.0, 6.0)

            # `noise_level` is used by the SDE path, following Flow-GRPO.
            noise_level = 0.7

            # Prepare for denoising loop（batch）
            img_shapes = [
                [
                    (current_batch_size, height // pipe.vae_scale_factor // 2, width // pipe.vae_scale_factor // 2),
                    (current_batch_size, calculated_height // pipe.vae_scale_factor // 2, calculated_width // pipe.vae_scale_factor // 2),
                ]
            ]
            txt_seq_lens = pos_prompt_embeds_mask.sum(dim=1).tolist()
            neg_txt_seq_lens = neg_prompt_embeds_mask.sum(dim=1).tolist()
            # CFG concatenates inputs, so `txt_seq_lens` must include both positive and negative branches.
            combined_txt_seq_lens = txt_seq_lens + neg_txt_seq_lens

            # Containers for collected data
            all_latents = []
            all_log_probs = []
            all_timesteps = []
            all_next_timesteps = []  # Store the next timestep.

            # DEBUG: print SDE-window information.
            if self.global_step < 3:
                print(f"[SDE] window: {sde_window}, noise_level: {noise_level:.2f}, total steps: {num_inference_steps}")
                print(f"[Debug Rank{self.local_rank}] Denoising loop starting:")
                print(f"  num_inference_steps: {num_inference_steps}")
                print(f"  sde_window: {sde_window}")
                print(f"  cfg_scale: {cfg_scale:.2f}")
                print(f"  timesteps length: {len(timesteps)}")

            # Denoising loop with SDE
            pipe.scheduler.set_begin_index(0)

            # Create a generator for the current sample for SDE noise.
            sample_generator = generators[0]  # `current_batch_size=1`, so use `generators[0]`.

            for i, t in enumerate(timesteps):
                # Determine the noise level from the SDE window, using the randomized `noise_level`.
                if i < sde_window[0]:
                    cur_noise_level = 0
                elif i == sde_window[0]:
                    cur_noise_level = noise_level  # Use the randomized `noise_level`.
                    all_latents.append(latents.clone())
                elif i > sde_window[0] and i < sde_window[1]:
                    cur_noise_level = noise_level  # Use the randomized `noise_level`.
                else:
                    cur_noise_level = 0

                timestep = t.expand(latents.shape[0]).to(latents.dtype)
                latent_model_input = latents
                if image_latents is not None:
                    latent_model_input = torch.cat([latents, image_latents], dim=1)

                # Forward pass through transformer (with CFG)
                with torch.no_grad():
                    noise_pred = pipe.transformer(
                        hidden_states=torch.cat([latent_model_input, latent_model_input], dim=0),
                        timestep=torch.cat([timestep, timestep], dim=0) / 1000,
                        guidance=None,
                        encoder_hidden_states_mask=torch.cat([pos_prompt_embeds_mask, neg_prompt_embeds_mask], dim=0),
                        encoder_hidden_states=torch.cat([pos_prompt_embeds, neg_prompt_embeds], dim=0),
                        img_shapes=img_shapes * 2,
                        txt_seq_lens=combined_txt_seq_lens,
                    )[0]

                noise_pred_pos, noise_pred_neg = noise_pred.chunk(2, dim=0)
                noise_pred_pos = noise_pred_pos[:, :latents.size(1)]
                noise_pred_neg = noise_pred_neg[:, :latents.size(1)]

                # Apply CFG with the randomized `cfg_scale`.
                comb_pred = noise_pred_neg + cfg_scale * (noise_pred_pos - noise_pred_neg)

                # Normalize
                cond_norm = torch.norm(noise_pred_pos, dim=-1, keepdim=True)
                noise_norm = torch.norm(comb_pred, dim=-1, keepdim=True)
                noise_pred_final = comb_pred * (cond_norm / noise_norm)

                # Get next timestep for sigma_prev calculation
                next_t = timesteps[i + 1] if i + 1 < len(timesteps) else torch.tensor(0.0, device=t.device)

                # SDE step with log probability
                latents, log_prob, prev_sample_mean, std_dev_t = sde_step_with_logprob(
                    pipe.scheduler,
                    noise_pred_final.float(),
                    t.unsqueeze(0).repeat(latents.shape[0]),
                    latents.float(),
                    noise_level=cur_noise_level,
                    next_timestep=next_t.unsqueeze(0).repeat(latents.shape[0]),
                    generator=sample_generator,  # Pass the generator through so sampling stays diverse.
                )
                latents = latents.to(pos_prompt_embeds.dtype)

                # Collect data within SDE window
                if i >= sde_window[0] and i < sde_window[1]:
                    all_latents.append(latents.clone())
                    all_log_probs.append(log_prob)
                    all_timesteps.append(t)
                    all_next_timesteps.append(next_t)

            # DEBUG: print the collected data.
            if self.global_step < 3:
                print(f"[Debug Rank4] Denoising loop completed:")
                print(f"  Collected {len(all_latents)} latents")
                print(f"  Collected {len(all_log_probs)} log_probs")
                if len(all_log_probs) > 0:
                    print(f"  First log_prob: {all_log_probs[0].mean().item():.4f}")

            # Decode latents to images（batch）
            latents_for_decode = pipe._unpack_latents(latents, height, width, pipe.vae_scale_factor)
            latents_for_decode = latents_for_decode.to(pipe.vae.dtype)
            latents_mean = (
                torch.tensor(pipe.vae.config.latents_mean)
                .view(1, pipe.vae.config.z_dim, 1, 1, 1)
                .to(latents_for_decode.device, latents_for_decode.dtype)
            )
            latents_std = 1.0 / torch.tensor(pipe.vae.config.latents_std).view(1, pipe.vae.config.z_dim, 1, 1, 1).to(
                latents_for_decode.device, latents_for_decode.dtype
            )
            latents_for_decode = latents_for_decode / latents_std + latents_mean

            # Check whether `latents` contains NaN or Inf.
            if torch.isnan(latents_for_decode).any() or torch.isinf(latents_for_decode).any():
                print(f"[Rank {self.local_rank}] WARNING: latents_for_decode contains NaN or Inf!")
                print(f"  NaN count: {torch.isnan(latents_for_decode).sum().item()}")
                print(f"  Inf count: {torch.isinf(latents_for_decode).sum().item()}")
                # Replace NaN / Inf with safe numeric values.
                latents_for_decode = torch.nan_to_num(latents_for_decode, nan=0.0, posinf=1.0, neginf=-1.0)

            decoded = pipe.vae.decode(latents_for_decode, return_dict=False)[0][:, :, 0]

            # Check whether the decoded image contains NaN or Inf.
            if torch.isnan(decoded).any() or torch.isinf(decoded).any():
                print(f"[Rank {self.local_rank}] WARNING: decoded image contains NaN or Inf!")
                print(f"  NaN count: {torch.isnan(decoded).sum().item()}")
                print(f"  Inf count: {torch.isinf(decoded).sum().item()}")
                # Replace NaN / Inf with safe numeric values.
                decoded = torch.nan_to_num(decoded, nan=0.0, posinf=1.0, neginf=0.0)

            edited_images = pipe.image_processor.postprocess(decoded, output_type="pil")

            # Stack collected data
            if all_latents and all_log_probs:
                latents_stack = torch.stack(all_latents, dim=1)  # [B, T+1, ...]
                log_probs_stack = torch.stack(all_log_probs, dim=1)  # [B, T]
                timesteps_stack = torch.stack(all_timesteps).unsqueeze(0).repeat(current_batch_size, 1)  # [B, T]
                next_timesteps_stack = torch.stack(all_next_timesteps).unsqueeze(0).repeat(current_batch_size, 1)  # [B, T]
            else:
                latents_stack = None
                log_probs_stack = None
                timesteps_stack = None
                next_timesteps_stack = None

            # Add each sample from the batch to the results list.
            # Important: move tensors to CPU to save GPU memory.
            for i in range(current_batch_size):
                # DEBUG: save each generated image during the first three steps.
                if self.global_step < 3:
                    import os
                    img_basename = os.path.basename(image_path).replace('.png', '')
                    debug_path = DEBUG_LOG_DIR / f"debug_generated_step{self.global_step}_sample{start_idx + i}_{img_basename}.png"
                    edited_images[i].save(debug_path)
                    print(f"[Debug Rank4] Generated image {start_idx + i} saved: {debug_path}")

                all_results.append({
                    'image': edited_images[i],
                    'latents': latents_stack[i:i+1].cpu() if latents_stack is not None else None,
                    'next_latents': latents_stack[i:i+1, 1:].cpu() if latents_stack is not None else None,
                    'log_probs': log_probs_stack[i:i+1].cpu() if log_probs_stack is not None else None,
                    'timesteps': timesteps_stack[i:i+1].cpu() if timesteps_stack is not None else None,
                    'next_timesteps': next_timesteps_stack[i:i+1].cpu() if next_timesteps_stack is not None else None,
                    'prompt_embeds': pos_prompt_embeds[i:i+1].cpu(),
                    'prompt_embeds_mask': pos_prompt_embeds_mask[i:i+1].cpu(),
                    'negative_prompt_embeds': neg_prompt_embeds[i:i+1].cpu(),
                    'negative_prompt_embeds_mask': neg_prompt_embeds_mask[i:i+1].cpu(),
                    'image_latents': image_latents[i:i+1].cpu() if image_latents is not None else None,
                    'sde_window': sde_window,
                })

        return all_results

    def edit_image(self, image_path: str, edit_instruction: str, num_samples: int = 1) -> List[Image.Image]:
        """Run image editing in a simplified inference-only path.

        Note: the arguments must stay aligned with `_sample_on_rank4`.
        """
        image = Image.open(image_path).convert("RGB")

        # The sampler rank uses `sampling_pipeline`; other ranks should not call this path.
        if self.local_rank == 4:
            pipe = self.sampling_pipeline
        else:
            # Other ranks should not call this function, but keep the guard for safety.
            raise RuntimeError(f"edit_image should only be called on Rank 4, but called on Rank {self.local_rank}")

        edited_images = []
        for i in range(num_samples):
            with torch.no_grad():
                output = pipe(
                    image=image,
                    prompt=edit_instruction,
                    generator=torch.Generator(device=self.device).manual_seed(42 + i),
                    true_cfg_scale=4.0,
                    num_inference_steps=20,
                    # Do not pass `negative_prompt` or `guidance_scale`; keep this aligned with `_sample_on_rank4`.
                )
                edited_images.append(output.images[0])

        return edited_images

    def compute_log_prob_for_training(
        self,
        sample: Dict[str, torch.Tensor],
        timestep_idx: int,
        use_ref_model: bool = False,
    ) -> tuple:
        """
        Recompute log probability during training, with gradients enabled.

        This is a key Flow-GRPO detail: run the transformer forward again during training,
        and compute the current policy log-probability from the stored `latents` and `next_latents`.

        Args:
            sample: dictionary containing sampling data
            timestep_idx: timestep index used for the current training update
            use_ref_model: whether to use the reference model

        Returns:
            log_prob: current-policy log probability, with gradients
            prev_sample_mean: predicted mean
            std_dev_t: standard deviation
        """
        pipe = None  # The pipeline is not needed here; use the transformer directly.

        # Move the current-timestep tensors from CPU back to GPU.
        device = self.device if not use_ref_model else self.device  # Same device handle for both policy and reference paths.
        latents = sample['latents'][:, timestep_idx].to(device)  # [B, ...]
        next_latents = sample['next_latents'][:, timestep_idx].to(device)  # [B, ...]
        # `timesteps` has shape `[T]`, not `[B, T]`, so index it directly.
        timestep = sample['timesteps'][timestep_idx].to(device)  # scalar
        next_timestep = sample['next_timesteps'][timestep_idx].to(device)  # scalar

        # Prepare transformer inputs.
        latent_model_input = latents
        if sample['image_latents'] is not None:
            image_latents = sample['image_latents'].to(device)
            latent_model_input = torch.cat([latents, image_latents], dim=1)

        # Move prompt embeddings from CPU back to GPU.
        prompt_embeds = sample['prompt_embeds'].to(device)
        prompt_embeds_mask = sample['prompt_embeds_mask'].to(device)
        neg_prompt_embeds = sample['negative_prompt_embeds'].to(device)
        neg_prompt_embeds_mask = sample['negative_prompt_embeds_mask'].to(device)

        txt_seq_lens = prompt_embeds_mask.sum(dim=1).tolist()
        neg_txt_seq_lens = neg_prompt_embeds_mask.sum(dim=1).tolist()

        # Compute `img_shapes` with a simplified 1024x1024 assumption.
        batch_size = latents.shape[0]
        # Infer the shape from the latent tensor.
        # latents shape: [B, seq_len, dim]
        seq_len = latents.shape[1]
        # Assume height equals width and infer both from `seq_len`.
        hw = int(math.sqrt(seq_len))
        img_shapes = [
            [
                (1, hw, hw),
                (1, hw, hw),
            ]
        ] * batch_size

        # Forward pass through transformer
        timestep_input = timestep.expand(batch_size).to(latents.dtype)

        if use_ref_model and self.ref_transformer is not None:
            # Reference model forward (no gradient)
            # `ref_transformer` lives on the sampler GPU.
            # Tensors are already on the correct device here.
            with torch.no_grad():
                noise_pred = self.ref_transformer(
                    hidden_states=torch.cat([latent_model_input, latent_model_input], dim=0),
                    timestep=torch.cat([timestep_input, timestep_input], dim=0) / 1000,
                    guidance=None,
                    encoder_hidden_states_mask=torch.cat([prompt_embeds_mask, neg_prompt_embeds_mask], dim=0),
                    encoder_hidden_states=torch.cat([prompt_embeds, neg_prompt_embeds], dim=0),
                    img_shapes=img_shapes * 2,
                    txt_seq_lens=txt_seq_lens + neg_txt_seq_lens,
                )[0]
        else:
            # Policy model forward (with gradient)
            # Use the FSDP-wrapped policy transformer on the training ranks.
            noise_pred = self.transformer(
                hidden_states=torch.cat([latent_model_input, latent_model_input], dim=0),
                timestep=torch.cat([timestep_input, timestep_input], dim=0) / 1000,
                guidance=None,
                encoder_hidden_states_mask=torch.cat([prompt_embeds_mask, neg_prompt_embeds_mask], dim=0),
                encoder_hidden_states=torch.cat([prompt_embeds, neg_prompt_embeds], dim=0),
                img_shapes=img_shapes * 2,
                txt_seq_lens=txt_seq_lens + neg_txt_seq_lens,
            )[0]

        # Split positive and negative predictions
        noise_pred_pos, noise_pred_neg = noise_pred.chunk(2, dim=0)
        noise_pred_pos = noise_pred_pos[:, :latents.size(1)]
        noise_pred_neg = noise_pred_neg[:, :latents.size(1)]

        # Apply CFG
        comb_pred = noise_pred_neg + 4.0 * (noise_pred_pos - noise_pred_neg)

        # Normalize
        cond_norm = torch.norm(noise_pred_pos, dim=-1, keepdim=True)
        noise_norm = torch.norm(comb_pred, dim=-1, keepdim=True)
        noise_pred_final = comb_pred * (cond_norm / noise_norm)

        # Compute log probability using sde_step_with_logprob
        # Pick the correct scheduler.
        if use_ref_model:
            # The sampler rank uses `sampling_pipeline.scheduler`.
            scheduler = self.sampling_pipeline.scheduler
        else:
            # Training ranks use `training_scheduler`.
            scheduler = self.training_scheduler

        _, log_prob, prev_sample_mean, std_dev_t = sde_step_with_logprob(
            scheduler,
            noise_pred_final.float(),
            timestep,
            latents.float(),
            prev_sample=next_latents.float(),  # Reuse the stored `next_latents`.
            noise_level=self.config.noise_std,
            next_timestep=next_timestep,  # Pass the next timestep through.
        )

        return log_prob, prev_sample_mean, std_dev_t

    def compute_reward(self, edited_image: Image.Image, target_prompt: str, image_path: str = None, sample_idx: int = 0) -> float:
        """
        Compute reward with the Judger, using either the vLLM API or a local model.
        Run this only on rank 0, then broadcast the result.
        """
        if self.local_rank == 0:
            image = edited_image.convert("RGB")

            # Save the edited image for debugging during the first three steps.
            if self.global_step < 3:
                # Use the image filename as the identifier so multiple samples do not overwrite each other.
                if image_path:
                    img_basename = os.path.basename(image_path).replace('.png', '')
                    debug_path = DEBUG_LOG_DIR / f"debug_edited_step{self.global_step}_sample{sample_idx}_{img_basename}.png"
                else:
                    debug_path = DEBUG_LOG_DIR / f"debug_edited_step{self.global_step}_sample{sample_idx}.png"
                image.save(debug_path)
                print(f"[Debug] Edited image saved to: {debug_path}")

            # Parse the prompt using the same logic as Phase 1 evaluation.
            prompt_parts = target_prompt.split('; ')
            prompt_parts = [p.strip() for p in prompt_parts if p.strip()]
            if prompt_parts and prompt_parts[-1].lower() in ['description', 'desc']:
                prompt_parts = prompt_parts[:-1]

            length = len(prompt_parts)
            if length == 0:
                reward_tensor = torch.tensor([0.0], device=self.device)
            else:
                new_prompt = '; '.join(prompt_parts)
                query = f"""How many of the following {length} descriptions does this image satisfy?
-----
{new_prompt}
-----
Please analyze step by step, and finally give the NUMBER of satisfied descriptions (an integer from 0 to {length}) in \\boxed{{}} format.

Example output format: \\boxed{{4}}"""

                # Print the query sent to the Judger.
                print(f"\n{'='*80}")
                print(f"[Judger Query] Step {self.global_step}")
                print(f"{'='*80}")
                print(f"Length: {length}")
                print(f"Prompt parts: {prompt_parts}")
                print(f"\nQuery:\n{query}")
                print(f"{'='*80}\n")

                try:
                    if self.config.use_vllm_api:
                        # Use the vLLM API.
                        score = self._compute_reward_vllm_api(image, query, length, image_path=image_path, sample_idx=sample_idx)
                    else:
                        # Use the local model.
                        score = self._compute_reward_local(image, query, length)

                except Exception as e:
                    print(f"[Judger] Error: {e}")
                    score = 0.0

                reward_tensor = torch.tensor([score], device=self.device)
        else:
            reward_tensor = torch.zeros(1, device=self.device)

        # Broadcast the reward.
        if dist.is_initialized():
            dist.broadcast(reward_tensor, src=0)

        return reward_tensor.item()

    def _compute_reward_vllm_api(self, image: Image.Image, query: str, length: int, image_path: str = None, sample_idx: int = 0) -> float:
        """Compute reward through the vLLM API."""
        import requests
        import base64
        from io import BytesIO

        # Save the image sent to the Judger during the first three steps.
        if self.global_step < 3:
            # Use the image filename as the identifier so multiple samples do not overwrite each other.
            if image_path:
                img_basename = os.path.basename(image_path).replace('.png', '')
                judger_img_path = DEBUG_LOG_DIR / f"debug_judger_input_step{self.global_step}_sample{sample_idx}_{img_basename}.png"
            else:
                judger_img_path = DEBUG_LOG_DIR / f"debug_judger_input_step{self.global_step}_sample{sample_idx}.png"
            image.save(judger_img_path)
            print(f"[Debug] Judger input image saved to: {judger_img_path}")

        # Convert the image to base64.
        buffered = BytesIO()
        image.save(buffered, format="PNG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

        # Build the request.
        payload = {
            "model": self.config.judger_path,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_base64}"}},
                    {"type": "text", "text": query},
                ],
            }],
            "max_tokens": 8192,
            "temperature": 0.6,
            "top_p": 0.95,
        }

        # Send the request, with retries.
        max_retries = 3
        for attempt in range(max_retries):
            try:
                resp = requests.post(
                    f"{self.config.vllm_api_url}/v1/chat/completions",
                    json=payload,
                    timeout=1200,  # 20-minute timeout.
                )
                if resp.status_code == 200:
                    result = resp.json()
                    response = result["choices"][0]["message"]["content"]

                    # Log the full Judger response.
                    if self.local_rank == 0:
                        print(f"\n{'='*80}")
                        print(f"[Judger Response]")
                        print(f"{'='*80}")
                        print(response[:500] + "..." if len(response) > 500 else response)
                        print(f"{'='*80}\n")

                    return self._extract_score_from_response(response, length)
                else:
                    print(f"[vLLM API] Retry {attempt+1}/{max_retries}: HTTP {resp.status_code}")
            except Exception as e:
                print(f"[vLLM API] Retry {attempt+1}/{max_retries}: {e}")

        return 0.0

    def _compute_reward_local(self, image: Image.Image, query: str, length: int) -> float:
        """Compute reward with the local Judger model."""
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": query},
            ],
        }]

        inputs = self.judger_processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )

        device = f"cuda:{self.config.judger_device}"
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.inference_mode():
            generated_ids = self.judger_model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.6,
                top_p=0.95,
                do_sample=True,
            )

        generated_ids_trimmed = generated_ids[0][inputs['input_ids'].shape[1]:]
        response = self.judger_processor.decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
        )

        return self._extract_score_from_response(response, length)

    def _extract_score_from_response(self, response: str, length: int) -> float:
        """Extract the satisfied-condition count from the Judger response and normalize it into a score."""
        extracted_count = None
        extraction_method = None

        try:
            # Method 1: extract from `\boxed{}` (preferred format).
            if "boxed{" in response:
                # Match integers.
                boxed_match = re.findall(r'\\{0,2}boxed\{(\d+)\}', response)
                if boxed_match:
                    extracted_count = int(boxed_match[-1])  # Use the last match.
                    extraction_method = "boxed"

            # Method 2: look for the last integer as a fallback.
            if extracted_count is None:
                tail_text = response[-200:] if len(response) > 200 else response
                # Match integers.
                numbers = re.findall(r'\b(\d+)\b', tail_text)
                if numbers:
                    # Filter out obviously invalid numbers greater than `length`.
                    valid_numbers = [int(n) for n in numbers if int(n) <= length]
                    if valid_numbers:
                        extracted_count = valid_numbers[-1]
                        extraction_method = "tail_integer"

            # Validate the extracted count.
            if extracted_count is None:
                print(f"[ScoreExtract] Failed: no count extracted from response")
                return 0.0

            # Check whether the count lies in the valid range `[0, length]`.
            if extracted_count < 0:
                print(f"[ScoreExtract] Failed: extracted count {extracted_count} < 0 (method: {extraction_method})")
                return 0.0

            if extracted_count > length:
                print(f"[ScoreExtract] Failed: extracted count {extracted_count} > {length} (method: {extraction_method})")
                return 0.0

            # Convert the count to a normalized score.
            score = extracted_count / max(1, length)
            print(f"[ScoreExtract] Success: count={extracted_count}/{length}, score={score:.4f} (method: {extraction_method})")
            return score

        except Exception as e:
            print(f"[ScoreExtract] Error: {e}")
            return 0.0

    def compute_grpo_loss(
        self,
        log_probs: List[torch.Tensor],
        rewards: List[float],
        ref_log_probs: List[torch.Tensor] = None,
        old_log_probs: List[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute the full GRPO / DDPO loss in a form consistent with VLM-R1.

        GRPO formula:
        1. compute group-normalized advantage: `A_i = (r_i - mean(r)) / (std(r) + 1e-4)`
        2. PPO clipped loss: L = -min(ratio * A, clip(ratio, 1-ε, 1+ε) * A)
        3. KL penalty term: `L_kl = beta * (exp(log_ref - log_pi) - (log_ref - log_pi) - 1)`
        4. final loss: `L = L_clip + L_kl`

        Args:
            log_probs: log probability for each sample `[num_samples]`
            rewards: reward for each sample `[num_samples]`
            ref_log_probs: reference-model log probs used for the KL penalty
            old_log_probs: old log probs used for the PPO ratio

        Returns:
            Dict with 'loss', 'policy_loss', 'kl_loss', 'mean_kl', 'clip_ratio'
        """
        rewards_tensor = torch.tensor(rewards, device=self.device, dtype=torch.float32)
        num_samples = len(rewards)

        # GRPO: group-normalized advantages, consistent with the VLM-R1 formula.
        mean_reward = rewards_tensor.mean()
        std_reward = rewards_tensor.std()
        advantages = (rewards_tensor - mean_reward) / (std_reward + 1e-4)

        # Stack log probs
        log_probs_tensor = torch.stack(log_probs).squeeze()  # [num_samples]
        if log_probs_tensor.dim() == 0:
            log_probs_tensor = log_probs_tensor.unsqueeze(0)

        # Use `old_log_probs` for the PPO ratio; if missing, fall back to the detached current values.
        if old_log_probs is not None:
            old_log_probs_tensor = torch.stack(old_log_probs).squeeze().detach()
        else:
            old_log_probs_tensor = log_probs_tensor.detach()

        if old_log_probs_tensor.dim() == 0:
            old_log_probs_tensor = old_log_probs_tensor.unsqueeze(0)

        # PPO ratio
        ratio = torch.exp(log_probs_tensor - old_log_probs_tensor)

        # PPO clipped surrogate loss
        # When `advantage > 0`, we want the ratio to grow and clipping limits the upper bound.
        # When `advantage < 0`, we want the ratio to shrink and clipping limits the lower bound.
        surr1 = ratio * advantages.detach()
        surr2 = torch.clamp(ratio, 1.0 - self.config.epsilon, 1.0 + self.config.epsilon) * advantages.detach()
        policy_loss = -torch.min(surr1, surr2).mean()

        # Clip-ratio statistic: choosing `surr2` means clipping occurred.
        # This happens when `surr1 > surr2` for positive advantages, or `surr1 < surr2` for negative advantages with `ratio < 1-ε`.
        is_clipped = (surr1 != torch.min(surr1, surr2)).float()
        clip_ratio = is_clipped.mean()

        # KL penalty term, used when `beta > 0` and `ref_log_probs` is available.
        kl_loss = torch.tensor(0.0, device=self.device)
        mean_kl = torch.tensor(0.0, device=self.device)

        if self.config.beta > 0 and ref_log_probs is not None:
            ref_log_probs_tensor = torch.stack(ref_log_probs).squeeze().detach()
            if ref_log_probs_tensor.dim() == 0:
                ref_log_probs_tensor = ref_log_probs_tensor.unsqueeze(0)

            # KL divergence: D_KL(ref || pi) ≈ exp(log_ref - log_pi) - (log_ref - log_pi) - 1
            # This is the approximation used by VLM-R1.
            log_ratio = ref_log_probs_tensor - log_probs_tensor
            per_sample_kl = torch.exp(log_ratio) - log_ratio - 1
            mean_kl = per_sample_kl.mean()
            kl_loss = self.config.beta * mean_kl

        # Total loss.
        total_loss = policy_loss + kl_loss

        return {
            'loss': total_loss,
            'policy_loss': policy_loss,
            'kl_loss': kl_loss,
            'mean_kl': mean_kl,
            'clip_ratio': clip_ratio,
            'mean_reward': mean_reward,
            'std_reward': std_reward,
            'advantages': advantages,
        }

    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """
        Single training step using Flow-GRPO, following the `flow_grpo` implementation.

        Flow:
        1. the Actor generates an edit instruction
        2. the Image Editor samples without gradients and collects `latents`, `log_probs`, and `timesteps`
        3. the Judger scores the samples
        4. in the training stage, re-run forward passes for each timestep and compute the GRPO loss
        5. backpropagate

        Key improvements:
        - sampling and training are decoupled
        - log probabilities are recomputed with gradients during training
        - sampling follows the SDE path
        """
        # The sampler rank only handles sampling and does not participate in optimization.
        # It still needs to participate in the sampling stage, so it cannot return early.
        # It will be skipped during the optimization stage.

        image_path = batch['image_path'][0]
        target_prompt = batch['prompt'][0]

        # CRITICAL: Broadcast image_path and target_prompt from Rank 0 to all ranks
        # Because the dataloader uses `shuffle=True` without `DistributedSampler`,
        # each rank would otherwise receive a different batch, so synchronization is required.
        # The sampler rank must also receive the broadcast so that every rank processes the same image.
        if dist.is_initialized():
            # Broadcast image_path
            if self.local_rank == 0:
                path_bytes = image_path.encode('utf-8')
                path_len = torch.tensor([len(path_bytes)], dtype=torch.long, device=self.device)
            else:
                path_len = torch.tensor([0], dtype=torch.long, device=self.device)

            dist.broadcast(path_len, src=0)

            if self.local_rank == 0:
                path_tensor = torch.tensor(list(path_bytes), dtype=torch.uint8, device=self.device)
            else:
                path_tensor = torch.zeros(path_len.item(), dtype=torch.uint8, device=self.device)

            dist.broadcast(path_tensor, src=0)

            if self.local_rank != 0:
                image_path = bytes(path_tensor.cpu().numpy()).decode('utf-8')

            # Broadcast target_prompt
            if self.local_rank == 0:
                prompt_bytes = target_prompt.encode('utf-8')
                prompt_len = torch.tensor([len(prompt_bytes)], dtype=torch.long, device=self.device)
            else:
                prompt_len = torch.tensor([0], dtype=torch.long, device=self.device)

            dist.broadcast(prompt_len, src=0)

            if self.local_rank == 0:
                prompt_tensor = torch.tensor(list(prompt_bytes), dtype=torch.uint8, device=self.device)
            else:
                prompt_tensor = torch.zeros(prompt_len.item(), dtype=torch.uint8, device=self.device)

            dist.broadcast(prompt_tensor, src=0)

            if self.local_rank != 0:
                target_prompt = bytes(prompt_tensor.cpu().numpy()).decode('utf-8')

        # DEBUG: print the actual image and prompt used.
        if self.local_rank == 0:
            print(f"\n{'='*80}")
            print(f"[DEBUG] Step {self.global_step} - Batch Info")
            print(f"{'='*80}")
            print(f"Image path: {image_path}")
            print(f"Target prompt: {target_prompt[:200]}...")
            print(f"{'='*80}\n")

        # DEBUG: the sampler rank also prints them to verify broadcast correctness.
        if self.local_rank == 4 and self.global_step < 3:
            print(f"\n{'='*80}")
            print(f"[DEBUG Rank 4] Step {self.global_step} - Received Data")
            print(f"{'='*80}")
            print(f"Image path: {image_path}")
            print(f"Target prompt: {target_prompt[:200]}...")
            print(f"{'='*80}\n")

        # ==================== Sampling stage (no gradients) ====================
        # The sampler pipeline transformer is already in eval mode.
        # Training ranks do not need to change modes here because sampling happens on the sampler rank.

        # 1. the Actor generates an edit instruction
        edit_instruction = self.generate_edit_instruction(image_path, target_prompt)

        # Print the edit instruction during the first three steps.
        if self.local_rank == 0 and self.global_step < 3:
            print(f"\n{'='*80}")
            print(f"[Edit Instruction] Step {self.global_step}")
            print(f"{'='*80}")
            print(f"Instruction: {edit_instruction}")
            print(f"{'='*80}\n")

        # 2. Sample with the Image Editor and collect training data.
        # Note: the FSDP-wrapped transformer means all GPUs join the sampling-side communication path.
        try:
            samples = self.edit_image_with_logprob(
                image_path,
                edit_instruction,
                num_samples=self.config.num_generations,
                num_inference_steps=self.config.num_inference_steps,
                sde_window_size=self.config.num_train_timesteps,
            )
        except Exception as e:
            print(f"[Warning] edit_image_with_logprob failed: {e}")
            import traceback
            traceback.print_exc()
            # Fall back to the simple editing path.
            edited_images = self.edit_image(
                image_path,
                edit_instruction,
                num_samples=self.config.num_generations
            )
            # Return simplified metrics.
            rewards = [self.compute_reward(img, target_prompt, image_path=image_path, sample_idx=i) for i, img in enumerate(edited_images)]
            return {
                'loss': 0.0,
                'policy_loss': 0.0,
                'kl_loss': 0.0,
                'mean_kl': 0.0,
                'clip_ratio': 0.0,
                'mean_reward': sum(rewards) / len(rewards),
                'std_reward': 0.0,
                'max_reward': max(rewards),
                'min_reward': min(rewards),
            }

        # 3. the Judger scores the samples
        # All ranks participate in scoring and training-side synchronization.
        rewards = []
        for i, sample in enumerate(samples):
            # Convert the numpy array back to a PIL image.
            from PIL import Image
            import numpy as np
            if isinstance(sample['image'], np.ndarray):
                image_pil = Image.fromarray(sample['image'])
            else:
                image_pil = sample['image']

            # DEBUG: save the image extracted from `samples` for the first sample during the first three steps.
            if i == 0 and self.global_step < 3 and self.local_rank == 0:
                import os
                img_basename = os.path.basename(image_path).replace('.png', '')
                sample_debug_path = DEBUG_LOG_DIR / f"debug_sample_extracted_step{self.global_step}_{img_basename}.png"
                image_pil.save(sample_debug_path)
                print(f"[Debug] Sample extracted image saved to: {sample_debug_path}")

            reward = self.compute_reward(image_pil, target_prompt, image_path=image_path)
            rewards.append(reward)

            # Save generated images if enabled.
            if self.config.save_images and self.local_rank == 0 and hasattr(self, 'images_dir'):
                # Use `sample_counter` instead of `global_step` to avoid overwriting files.
                img_filename = f"sample{self.sample_counter}_gen{i}_reward{reward:.3f}.png"
                img_path = os.path.join(self.images_dir, img_filename)
                image_pil.save(img_path)
                if i == 0:
                    print(f"[SaveImage] Saved to {img_path}")

        # Increment `sample_counter`.
        if self.local_rank == 0:
            self.sample_counter += 1

        # Compute advantages with GRPO group normalization.
        rewards_tensor = torch.tensor(rewards, device=self.device, dtype=torch.float32)
        mean_reward = rewards_tensor.mean()
        std_reward = rewards_tensor.std() + 1e-4
        advantages = (rewards_tensor - mean_reward) / std_reward

        # Clip advantages
        advantages = torch.clamp(advantages, -5.0, 5.0)
        max_reward = rewards_tensor.max().item()
        min_reward = rewards_tensor.min().item()

        # ==================== Training stage (with gradients) ====================
        # The sampler rank handles sampling and reference-side KL work, but not optimization.
        # It must still participate in the training-loop communication and cannot return early.

        # Only the training ranks perform optimization.
        if self.local_rank != 4:
            self.transformer.train()

        # Compute the effective `gradient_accumulation_steps`, following `flow_grpo`.
        # flow_grpo: gradient_accumulation_steps = config.train.gradient_accumulation_steps * num_train_timesteps
        num_train_timesteps = self.config.num_train_timesteps
        total_grad_accum_steps = self.config.gradient_accumulation_steps * num_train_timesteps * len(samples)

        total_loss = 0.0
        total_policy_loss = 0.0
        total_kl_loss = 0.0
        total_clip_ratio = 0.0
        num_train_steps = 0

        # Train on each timestep of each sample.
        # Following `flow_grpo`, backpropagate each timestep separately and divide the loss by `gradient_accumulation_steps`.

        # DEBUG: print sample information.
        if self.local_rank == 0 and self.global_step < 3:
            print(f"\n{'='*80}")
            print(f"[DEBUG] Samples info:")
            print(f"  Number of samples: {len(samples)}")
            for i, sample in enumerate(samples):
                print(f"  Sample {i}:")
                print(f"    image type: {type(sample['image'])}")
                print(f"    latents: {sample['latents'].shape if sample['latents'] is not None else None}")
                print(f"    log_probs: {sample['log_probs'].shape if sample['log_probs'] is not None else None}")
            print(f"{'='*80}\n")

        # Check whether training can proceed; `log_probs` are required.
        can_train = all(sample['log_probs'] is not None for sample in samples)
        if not can_train and self.local_rank == 0:
            print(f"\n{'='*80}")
            print(f"[WARNING] Testing mode: No log_probs available, skipping training")
            print(f"Only performing sampling and reward calculation")
            print(f"{'='*80}\n")

        for sample_idx, sample in enumerate(samples):
            if sample['latents'] is None or sample['log_probs'] is None:
                if self.global_step < 3:
                    print(f"[Rank {self.local_rank}] Skipping sample {sample_idx} (latents or log_probs is None)", flush=True)
                continue

            num_timesteps = sample['log_probs'].shape[1]
            sample_advantage = advantages[sample_idx]

            # Clip advantages, following `flow_grpo` (`config.train.adv_clip_max`).
            sample_advantage = torch.clamp(sample_advantage, -5.0, 5.0)

            if self.global_step < 3:
                print(f"[Rank {self.local_rank}] Processing sample {sample_idx}, num_timesteps={num_timesteps}", flush=True)

            for t_idx in range(num_timesteps):
                if self.global_step < 3:
                    print(f"[Rank {self.local_rank}] Sample {sample_idx}, timestep {t_idx}", flush=True)


                # Move the sampled `old_log_prob` from CPU back to GPU.
                old_log_prob = sample['log_probs'][:, t_idx].to(self.device)  # [B]

                # Re-run forward to compute the current-policy log probability with gradients.
                log_prob, prev_sample_mean, std_dev_t = self.compute_log_prob_for_training(
                    sample, t_idx, use_ref_model=False
                )

                # Compute the PPO ratio, following `flow_grpo` line 862.
                ratio = torch.exp(log_prob - old_log_prob.detach())

                # Compute the PPO clipped loss, following `flow_grpo` lines 864-870.
                unclipped_loss = -sample_advantage * ratio
                clipped_loss = -sample_advantage * torch.clamp(
                    ratio,
                    1.0 - self.config.epsilon,
                    1.0 + self.config.epsilon,
                )
                policy_loss = torch.mean(torch.maximum(unclipped_loss, clipped_loss))

                # Scale the loss, following `flow_grpo` line 871.
                policy_loss = policy_loss / total_grad_accum_steps

                # KL penalty, following `flow_grpo` lines 872-876.
                kl_loss = torch.tensor(0.0, device=self.device)
                if self.config.beta > 0:
                    # Each rank computes its own `ref_transformer` output locally; no broadcast is required.
                    with torch.no_grad():
                        _, prev_sample_mean_ref, _ = self.compute_log_prob_for_training(
                            sample, t_idx, use_ref_model=True
                        )

                    # KL penalty, following `flow_grpo` lines 873-874.
                    kl_loss = ((prev_sample_mean - prev_sample_mean_ref.detach()) ** 2).mean() / (2 * std_dev_t.mean() ** 2 + 1e-8)
                    kl_loss = kl_loss / total_grad_accum_steps

                # Total loss, following `flow_grpo` lines 876-878.
                step_loss = policy_loss + self.config.beta * kl_loss

                # Backpropagation, following `flow_grpo` line 912.
                if step_loss.requires_grad:
                    step_loss.backward()

                # Record unscaled statistics for logging.
                total_loss += step_loss.item() * total_grad_accum_steps
                total_policy_loss += policy_loss.item() * total_grad_accum_steps
                if isinstance(kl_loss, torch.Tensor):
                    total_kl_loss += kl_loss.item() * total_grad_accum_steps

                # Clip-ratio statistics, following `flow_grpo` lines 884-889.
                clip_ratio = (torch.abs(ratio - 1.0) > self.config.epsilon).float().mean().item()
                total_clip_ratio += clip_ratio
                num_train_steps += 1

                # Clear intermediate tensors to save memory.
                del log_prob, prev_sample_mean, std_dev_t, ratio, policy_loss, step_loss
                torch.cuda.empty_cache()

        # Average loss.
        if num_train_steps > 0:
            total_loss = total_loss / num_train_steps
            total_policy_loss = total_policy_loss / num_train_steps
            total_kl_loss = total_kl_loss / num_train_steps
            total_clip_ratio = total_clip_ratio / num_train_steps

        # CRITICAL: add a barrier before returning so all training ranks finish the step together.
        # Synchronize only within `training_pg`; the sampler rank is excluded.
        # The sampler rank would otherwise race ahead because it has no optimizer loop.
        if dist.is_initialized() and self.training_pg is not None:
            dist.barrier(group=self.training_pg)

        # Gradient clipping and `optimizer.step()` are handled in `train()` according to `gradient_accumulation_steps`.
        # Do not call `optimizer.step()` here; just return metrics.

        return {
            'loss': total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss,
            'policy_loss': total_policy_loss.item() if isinstance(total_policy_loss, torch.Tensor) else total_policy_loss,
            'kl_loss': total_kl_loss.item() if isinstance(total_kl_loss, torch.Tensor) else total_kl_loss,
            'mean_kl': total_kl_loss.item() if isinstance(total_kl_loss, torch.Tensor) else total_kl_loss,
            'clip_ratio': total_clip_ratio,
            'mean_reward': mean_reward.item() if isinstance(mean_reward, torch.Tensor) else mean_reward,
            'std_reward': std_reward.item() if isinstance(std_reward, torch.Tensor) else std_reward,
            'max_reward': max_reward if isinstance(max_reward, float) else max(rewards),
            'min_reward': min_reward if isinstance(min_reward, float) else min(rewards),
        }

    def _init_wandb(self):
        """Initialize wandb."""
        try:
            import wandb
            
            # Generate the run name.
            run_name = self.config.wandb_run_name
            if run_name is None:
                from datetime import datetime
                run_name = f"phase2-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
            
            # Initialize wandb.
            wandb.init(
                project=self.config.wandb_project,
                entity=self.config.wandb_entity,
                name=run_name,
                config=vars(self.config),
                resume="allow",  # Allow resuming runs.
            )
            
            print(f"[Rank 0] Wandb initialized: {wandb.run.url}")
            self.wandb = wandb
        except ImportError:
            print("[Rank 0] Warning: wandb not installed, logging disabled")
            self.wandb = None
        except Exception as e:
            print(f"[Rank 0] Warning: Failed to initialize wandb: {e}")
            self.wandb = None

    def _load_checkpoint(self, checkpoint_path: str):
        """Load a checkpoint and resume training from it."""
        import glob
        
        # If the value is `"auto"`, locate the latest checkpoint automatically.
        if checkpoint_path == "auto":
            checkpoints = glob.glob(os.path.join(self.config.output_dir, "checkpoint-*"))
            if not checkpoints:
                print(f"[Rank {self.local_rank}] No checkpoint found for auto resume")
                return
            
            # Pick the most recently modified checkpoint.
            checkpoint_path = max(checkpoints, key=os.path.getmtime)
            print(f"[Rank {self.local_rank}] Auto resume from: {checkpoint_path}")
        
        if not os.path.exists(checkpoint_path):
            print(f"[Rank {self.local_rank}] Warning: Checkpoint not found: {checkpoint_path}")
            return
        
        print(f"[Rank {self.local_rank}] Loading checkpoint from {checkpoint_path}")

        # Only the training ranks need to load the transformer.
        if self.local_rank != 4:
            # Load the transformer weights.
            transformer_path = os.path.join(checkpoint_path, "transformer.pt")
            if os.path.exists(transformer_path):
                state_dict = torch.load(transformer_path, map_location=self.device)
                self.transformer.load_state_dict(state_dict)
                print(f"[Rank {self.local_rank}] Loaded transformer weights")

            # Load training state (`optimizer`, `lr_scheduler`, `global_step`).
            training_state_path = os.path.join(checkpoint_path, "training_state.pt")
            if os.path.exists(training_state_path):
                training_state = torch.load(training_state_path, map_location=self.device)
                self.optimizer.load_state_dict(training_state['optimizer'])
                self.lr_scheduler.load_state_dict(training_state['lr_scheduler'])
                self.global_step = training_state['global_step']
                print(f"[Rank {self.local_rank}] Loaded training state (global_step={self.global_step})")

        print(f"[Rank {self.local_rank}] Checkpoint loaded successfully")


    def train(self):
        """Main training loop."""
        print(f"[Rank {self.local_rank}] Starting Phase 2 training...")

        os.makedirs(self.config.output_dir, exist_ok=True)

        # Create the image-save directory.
        if self.config.save_images and self.local_rank == 0:
            self.images_dir = os.path.join(self.config.output_dir, "generated_images")
            os.makedirs(self.images_dir, exist_ok=True)

        # Best reward tracking
        self.best_reward = float('-inf')
        self.best_checkpoints = []  # [(reward, path), ...]
        self.best_checkpoint_limit = 3

        # Sample counter used for saved images, separate from `global_step`.
        self.sample_counter = 0

        # Support `max_steps`.
        max_steps = self.config.max_steps
        should_stop = False

        for epoch in range(self.config.num_train_epochs):
            if should_stop:
                break

            # Do not use `DistributedSampler`; all GPUs should see the same data.
            # if self.world_size > 1 and hasattr(self.dataloader, 'sampler'):
            #     self.dataloader.sampler.set_epoch(epoch)

            epoch_loss = 0.0
            epoch_reward = 0.0

            pbar = tqdm(
                self.dataloader,
                desc=f"Epoch {epoch + 1}/{self.config.num_train_epochs}",
                disable=self.local_rank != 0
            )

            for step, batch in enumerate(pbar):
                # CRITICAL: add a barrier at the start of each step so all ranks enter the next step together.
                # Otherwise the sampler rank may advance to the next step too early.
                if dist.is_initialized():
                    dist.barrier()

                # Check whether `max_steps` has been reached.
                if max_steps is not None and self.global_step >= max_steps:
                    print(f"[Rank {self.local_rank}] Reached max_steps ({max_steps}), stopping...")
                    should_stop = True
                    break

                # Training step.
                metrics = self.train_step(batch)

                epoch_loss += metrics['loss']
                epoch_reward += metrics['mean_reward']

                # Gradient accumulation, following `flow_grpo` lines 913-917.
                if (step + 1) % self.config.gradient_accumulation_steps == 0:
                    # Gradient clipping, following `flow_grpo` line 915.
                    # Only the training ranks have an optimizer.
                    if self.local_rank != 4:
                        torch.nn.utils.clip_grad_norm_(
                            self.transformer.parameters(),
                            self.config.max_grad_norm
                        )
                        self.optimizer.step()
                        self.lr_scheduler.step()
                        self.optimizer.zero_grad()

                    # CRITICAL: every rank, including the sampler rank, must increment `global_step`.
                    # Otherwise the loop will desynchronize.
                    self.global_step += 1

                    # Logging
                    if self.global_step % self.config.logging_steps == 0 and self.local_rank == 0:
                        avg_loss = epoch_loss / (step + 1)
                        avg_reward = epoch_reward / (step + 1)
                        lr = self.optimizer.param_groups[0]['lr']

                        pbar.set_postfix({
                            'loss': f'{avg_loss:.4f}',
                            'reward': f'{avg_reward:.4f}',
                            'lr': f'{lr:.2e}'
                        })

                        # Wandb logging.
                        if hasattr(self, 'wandb') and self.wandb is not None:
                            log_dict = {
                                'train/loss': avg_loss,
                                'train/policy_loss': metrics.get('policy_loss', 0),
                                'train/kl_loss': metrics.get('kl_loss', 0),
                                'train/mean_kl': metrics.get('mean_kl', 0),
                                'train/clip_ratio': metrics.get('clip_ratio', 0),
                                'train/mean_reward': avg_reward,
                                'train/std_reward': metrics.get('std_reward', 0),
                                'train/max_reward': metrics.get('max_reward', 0),
                                'train/min_reward': metrics.get('min_reward', 0),
                                'train/learning_rate': lr,
                                'train/epoch': epoch,
                                'train/global_step': self.global_step,
                            }
                            self.wandb.log(log_dict, step=self.global_step)

                        # Check whether this is a new best reward.
                        if avg_reward > self.best_reward:
                            self.best_reward = avg_reward

                    # Best-checkpoint saving is temporarily disabled to avoid stalls.
                    # if self.global_step % self.config.logging_steps == 0:
                    #     # Compute `avg_reward` on every rank.
                    #     avg_reward = epoch_reward / (step + 1)
                    #     if avg_reward > self.best_reward:
                    #         self.best_reward = avg_reward
                    #         self._save_best_checkpoint(avg_reward)

                    # Save checkpoints periodically; all ranks participate because FSDP requires synchronization.
                    if self.global_step % self.config.save_steps == 0:
                        self._save_checkpoint(self.global_step)

                    # CRITICAL: synchronize all ranks after saving a checkpoint.
                    # Make sure every rank finishes checkpoint saving before the next step starts.
                    if dist.is_initialized():
                        dist.barrier()

        # Save the final model with participation from all synchronized ranks.
        self._save_checkpoint('final')

        # Print best checkpoints on rank 0 only.
        if self.local_rank == 0 and self.best_checkpoints:
            print(f"\n{'='*60}")
            print("[BestReward] Training completed. Best checkpoints:")
            for reward, path in self.best_checkpoints:
                print(f"  - Reward {reward:.4f}: {path}")
            print(f"{'='*60}\n")

        print(f"[Rank {self.local_rank}] Phase 2 training completed!")

    def _save_checkpoint(self, step):
        """Save a checkpoint. All training processes participate in the FSDP state-dict collection, but only rank 0 writes files."""
        # Synchronize all training processes with `training_pg`.
        if dist.is_initialized() and self.training_pg is not None:
            dist.barrier(group=self.training_pg)

        # Clear cached GPU memory before collecting the state dict.
        torch.cuda.empty_cache()

        # Collect the state dict with CPU offload to reduce GPU OOM risk.
        from torch.distributed.fsdp import StateDictType, FullStateDictConfig

        try:
            with FSDP.state_dict_type(
                self.transformer,
                StateDictType.FULL_STATE_DICT,
                FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            ):
                transformer_state = self.transformer.state_dict()
        except Exception as e:
            print(f"[Rank {self.local_rank}] Error getting state_dict: {e}")
            # If that fails, try again without offload.
            try:
                with FSDP.state_dict_type(
                    self.transformer,
                    StateDictType.FULL_STATE_DICT,
                    FullStateDictConfig(offload_to_cpu=False, rank0_only=True)
                ):
                    transformer_state = self.transformer.state_dict()
            except Exception as e2:
                print(f"[Rank {self.local_rank}] Error getting state_dict (no offload): {e2}")
                transformer_state = self.transformer.state_dict() if self.local_rank == 0 else {}

        # Synchronize once more with `training_pg`.
        if dist.is_initialized() and self.training_pg is not None:
            dist.barrier(group=self.training_pg)

        # Only rank 0 writes files.
        if self.local_rank == 0:
            checkpoint_dir = os.path.join(self.config.output_dir, f"checkpoint-{step}")
            os.makedirs(checkpoint_dir, exist_ok=True)

            # Save only LoRA weights to reduce storage.
            lora_state_dict = {k: v for k, v in transformer_state.items() if 'lora' in k.lower()}

            if lora_state_dict:
                torch.save(
                    lora_state_dict,
                    os.path.join(checkpoint_dir, "lora_weights.pt")
                )
                print(f"[Rank 0] LoRA checkpoint saved to {checkpoint_dir}")
                print(f"[Rank 0] LoRA parameters: {len(lora_state_dict)}")
            else:
                # If no LoRA weights exist, save the full model.
                torch.save(
                    transformer_state,
                    os.path.join(checkpoint_dir, "transformer.pt")
                )
                print(f"[Rank 0] Full checkpoint saved to {checkpoint_dir}")

            # Save optimizer state.
            torch.save({
                'optimizer': self.optimizer.state_dict(),
                'lr_scheduler': self.lr_scheduler.state_dict(),
                'global_step': self.global_step,
            }, os.path.join(checkpoint_dir, "training_state.pt"))

            # Save the config.
            import dataclasses
            config_dict = dataclasses.asdict(self.config)
            with open(os.path.join(checkpoint_dir, "config.json"), 'w') as f:
                json.dump(config_dict, f, indent=2)

            # Keep only the most recent `N` checkpoints.
            if step != 'final':  # Never delete the final checkpoint.
                self.checkpoints.append((step, checkpoint_dir))
                self.checkpoints.sort(key=lambda x: x[0], reverse=True)  # Sort by step in descending order.

                # Delete extra checkpoints if a limit is set.
                if self.config.save_total_limit is not None:
                    import shutil
                    while len(self.checkpoints) > self.config.save_total_limit:
                        old_step, old_path = self.checkpoints.pop()
                        if os.path.exists(old_path) and 'best-reward' not in old_path:  # Never delete best-reward checkpoints.
                            print(f"[Rank 0] Removing old checkpoint: {old_path}")
                            shutil.rmtree(old_path)
    
    def _save_best_checkpoint(self, reward: float):
        """Save a best-reward checkpoint. All training processes participate in the FSDP state-dict collection, but only rank 0 writes files."""
        import shutil

        # Synchronize all training processes through `training_pg` so state stays consistent.
        if dist.is_initialized() and self.training_pg is not None:
            dist.barrier(group=self.training_pg)

        # Clear cached GPU memory before collecting the state dict.
        torch.cuda.empty_cache()

        # Collect the state dict with CPU offload to reduce GPU OOM risk.
        from torch.distributed.fsdp import StateDictType, FullStateDictConfig

        # Preserve the current `state_dict_type` configuration if one is active.
        # It will be restored automatically when the `with` block exits.
        try:
            with FSDP.state_dict_type(
                self.transformer,
                StateDictType.FULL_STATE_DICT,
                FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            ):
                transformer_state = self.transformer.state_dict()
        except Exception as e:
            print(f"[Rank {self.local_rank}] Error getting state_dict: {e}")
            # If that fails, try again without offload.
            try:
                with FSDP.state_dict_type(
                    self.transformer,
                    StateDictType.FULL_STATE_DICT,
                    FullStateDictConfig(offload_to_cpu=False, rank0_only=True)
                ):
                    transformer_state = self.transformer.state_dict()
            except Exception as e2:
                print(f"[Rank {self.local_rank}] Error getting state_dict (no offload): {e2}")
                # As a last resort, fetch the state dict directly.
                transformer_state = self.transformer.state_dict() if self.local_rank == 0 else {}

        # Synchronize again to ensure all processes finish collecting the state dict.
        if dist.is_initialized() and self.training_pg is not None:
            dist.barrier(group=self.training_pg)

        # Only rank 0 writes files and prints status.
        if self.local_rank == 0:
            checkpoint_dir = os.path.join(
                self.config.output_dir,
                f"checkpoint-best-reward-{reward:.4f}-step-{self.global_step}"
            )

            print(f"\n{'='*60}")
            print(f"[BestReward] New best reward: {reward:.4f} at step {self.global_step}")
            print(f"[BestReward] Saving to: {checkpoint_dir}")
            print(f"{'='*60}\n")

            os.makedirs(checkpoint_dir, exist_ok=True)

            # Save only LoRA weights to reduce storage.
            lora_state_dict = {k: v for k, v in transformer_state.items() if 'lora' in k.lower()}

            if lora_state_dict:
                torch.save(
                    lora_state_dict,
                    os.path.join(checkpoint_dir, "lora_weights.pt")
                )
                print(f"[Rank 0] LoRA checkpoint saved to {checkpoint_dir}")
                print(f"[Rank 0] LoRA parameters: {len(lora_state_dict)}")
            else:
                # If no LoRA weights exist, save the full model.
                torch.save(
                    transformer_state,
                    os.path.join(checkpoint_dir, "transformer.pt")
                )
                print(f"[Rank 0] Full checkpoint saved (no LoRA found)")

            # Save config and training state.
            config_dict = {
                'step': self.global_step,
                'reward': reward,
                'learning_rate': self.config.learning_rate,
            }
            torch.save(config_dict, os.path.join(checkpoint_dir, "config.json"))

            training_state = {
                'global_step': self.global_step,
                'best_reward': reward,
            }
            torch.save(training_state, os.path.join(checkpoint_dir, "training_state.pt"))

            # Save reward metadata.
            with open(os.path.join(checkpoint_dir, "best_reward_info.txt"), 'w') as f:
                f.write(f"reward: {reward}\n")
                f.write(f"step: {self.global_step}\n")

            # Add it to the tracking list.
            self.best_checkpoints.append((reward, checkpoint_dir))
            self.best_checkpoints.sort(key=lambda x: x[0], reverse=True)

            # Delete extra checkpoints.
            while len(self.best_checkpoints) > self.best_checkpoint_limit:
                _, old_path = self.best_checkpoints.pop()
                if os.path.exists(old_path):
                    print(f"[BestReward] Removing old checkpoint: {old_path}")
                    shutil.rmtree(old_path)


def main():
    """Main function."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None, help="Config file path")
    parser.add_argument("--image_editor_path", type=str, default=None)
    parser.add_argument("--actor_base_path", type=str, default=None)
    parser.add_argument("--actor_lora_path", type=str, default=None)
    parser.add_argument("--judger_path", type=str, default=None)
    parser.add_argument("--data_file", type=str, default=None)
    parser.add_argument("--image_folder", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--num_train_epochs", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--beta", type=float, default=None, help="KL penalty coefficient")
    parser.add_argument("--epsilon", type=float, default=None, help="PPO clip range")
    # Additional arguments needed by test scripts.
    parser.add_argument("--max_steps", type=int, default=None, help="Max training steps (overrides epochs)")
    parser.add_argument("--num_generations", type=int, default=None, help="Number of generations per sample")
    parser.add_argument("--num_inference_steps", type=int, default=None, help="Diffusion inference steps")
    parser.add_argument("--num_train_timesteps", type=int, default=None, help="Timesteps to train on (Flow-GRPO, also used as SDE window size)")
    parser.add_argument("--sde_window_size", type=int, default=None, help="SDE window size (alias for num_train_timesteps)")
    parser.add_argument("--per_device_batch_size", type=int, default=None, help="Batch size per device")
    parser.add_argument("--save_images", action="store_true", help="Save generated images during training")
    # GPU placement arguments.
    parser.add_argument("--ref_device", type=int, default=None, help="GPU for reference model")
    parser.add_argument("--actor_device", type=int, default=None, help="GPU for Actor VLM")
    parser.add_argument("--judger_device", type=int, default=None, help="GPU for Judger VLM")
    parser.add_argument("--skip_ref_model", action="store_true", help="Skip loading reference model")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None, help="Gradient accumulation steps")
    parser.add_argument("--logging_steps", type=int, default=None, help="Logging frequency")
    parser.add_argument("--save_steps", type=int, default=None, help="Save checkpoint every N steps")
    # vLLM API arguments.
    parser.add_argument("--use_vllm_api", type=str, default=None, help="Use vLLM API for Judger (true/false)")
    parser.add_argument("--vllm_api_url", type=str, default=None, help="Judger vLLM API URL")
    parser.add_argument("--actor_vllm_url", type=str, default=None, help="Actor vLLM API URL")

    # Checkpoints and resume training.
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="Resume from checkpoint (path or 'auto')")
    parser.add_argument("--save_total_limit", type=int, default=None, help="Max number of checkpoints to keep")

    # Wandb arguments.
    parser.add_argument("--use_wandb", type=str, default=None, help="Use wandb for logging (true/false)")
    parser.add_argument("--wandb_project", type=str, default=None, help="Wandb project name")
    parser.add_argument("--wandb_run_name", type=str, default=None, help="Wandb run name")
    parser.add_argument("--wandb_entity", type=str, default=None, help="Wandb entity")

    args = parser.parse_args()

    # Create the config object.
    config = Phase2Config()

    # Load the config file if one is provided.
    if args.config and os.path.exists(args.config):
        import yaml
        with open(args.config, 'r') as f:
            config_dict = yaml.safe_load(f)
            for k, v in config_dict.items():
                if hasattr(config, k):
                    setattr(config, k, v)

    # Override config values with command-line arguments.
    for k, v in vars(args).items():
        if v is not None and hasattr(config, k):
            # Normalize boolean string values.
            if k in ['use_vllm_api', 'use_wandb'] and isinstance(v, str):
                v = v.lower() == 'true'
            setattr(config, k, v)

    # Handle the `sde_window_size` alias.
    if args.sde_window_size is not None:
        config.num_train_timesteps = args.sde_window_size

    # Create the trainer and start training.
    trainer = Phase2Trainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
