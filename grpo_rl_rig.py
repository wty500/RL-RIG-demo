#!/usr/bin/env python3
"""
RL-RIG GRPO training entrypoint (Phase 1: train the VLM actor)

Architecture:
- GPU 0-5: Actor VLM (6-way Data Parallel + DeepSpeed ZeRO-3)
- GPU 6: Image Editor (Qwen-Image-Edit-2509, inference mode)
- GPU 7: Judger (Qwen3-VL-30B-A3B, inference mode)

Training flow:
1. Initialize the Image Editor and Judger on rank 0 (GPU 6-7).
2. Launch 6 actor processes with `torchrun --nproc_per_node=6`.
3. Pass reward functions as callables to `GRPOTrainer`.
4. During training, the actor proposes edit instructions, the Image Editor applies them, and the Judger scores the result.

Usage:
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --nproc_per_node=6 \
        grpo_rl_rig.py --deepspeed config/zero3.json ...
"""

import os
import re
import sys
import pathlib
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import torch
from datasets import Dataset
from transformers import TrainerCallback

from trl import ModelConfig, ScriptArguments, TrlParser, get_peft_config

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent
VLM_R1_SRC = os.environ.get(
    "VLM_R1_SRC",
    str(PROJECT_ROOT / "VLM-R1" / "src" / "open-r1-multimodal" / "src"),
)

# Add the VLM-R1 source path.
sys.path.insert(0, VLM_R1_SRC)

from open_r1.trainer import VLMGRPOTrainer, GRPOConfig
from open_r1.vlm_modules import Qwen2VLModule

# Import the Qwen3 MoE module from the repository root.
from qwen3_moe_module import Qwen3VLMoeModule

# Register reward functions from the repository root.
from reward_funcs import (
    REWARD_FUNCS_REGISTRY,
    init_reward_models,
    image_edit_reward,
    format_reward,
)


class BestRewardCallback(TrainerCallback):
    """
    Automatically save the checkpoint with the highest reward.

    Monitor `train/reward_mean` and save a checkpoint whenever a new best value appears.
    """
    
    def __init__(self, output_dir: str, save_total_limit: int = 3):
        self.output_dir = output_dir
        self.save_total_limit = save_total_limit
        self.best_reward = float('-inf')
        self.best_checkpoints = []  # [(reward, path), ...]
        
    def on_log(self, args, state, control, logs=None, **kwargs):
        """Check the reward value on each logging event."""
        if logs is None:
            return

        # Check several possible reward metric keys.
        reward = None
        for key in ['reward', 'reward_mean', 'train/reward', 'train/reward_mean', 'rewards/mean']:
            if key in logs:
                reward = logs[key]
                break

        if reward is None:
            return

        # Check whether this is a new best reward.
        if reward > self.best_reward:
            self.best_reward = reward

            # Save only on rank 0.
            if state.is_world_process_zero:
                # Retrieve the trainer object.
                trainer = kwargs.get('trainer')
                self._save_best_checkpoint(args, state, trainer, reward)
    
    def _save_best_checkpoint(self, args, state, trainer, reward):
        """Save the best checkpoint."""
        # Create the checkpoint directory.
        checkpoint_dir = os.path.join(
            self.output_dir,
            f"checkpoint-best-reward-{reward:.4f}-step-{state.global_step}"
        )

        print(f"\n{'='*60}")
        print(f"[BestRewardCallback] New best reward: {reward:.4f} at step {state.global_step}")
        print(f"[BestRewardCallback] Saving to: {checkpoint_dir}")
        print(f"{'='*60}\n")

        try:
            os.makedirs(checkpoint_dir, exist_ok=True)

            # Use Trainer.save_model(), which supports DeepSpeed ZeRO-3.
            if trainer is not None and hasattr(trainer, 'save_model'):
                # Temporarily switch the output directory.
                original_output_dir = args.output_dir
                args.output_dir = checkpoint_dir
                trainer.save_model(checkpoint_dir)
                args.output_dir = original_output_dir
                print(f"[BestRewardCallback] Model saved successfully")
            else:
                print(f"[BestRewardCallback] Warning: trainer is None or has no save_model method")

            # Save reward metadata.
            with open(os.path.join(checkpoint_dir, 'best_reward_info.txt'), 'w') as f:
                f.write(f"reward: {reward}\n")
                f.write(f"step: {state.global_step}\n")
                f.write(f"epoch: {state.epoch}\n")

            # Add the checkpoint to the tracked list.
            self.best_checkpoints.append((reward, checkpoint_dir))

            # Sort by reward and keep the top N checkpoints.
            self.best_checkpoints.sort(key=lambda x: x[0], reverse=True)

            # Remove extra checkpoints beyond the configured limit.
            while len(self.best_checkpoints) > self.save_total_limit:
                _, old_path = self.best_checkpoints.pop()
                if os.path.exists(old_path):
                    print(f"[BestRewardCallback] Removing old checkpoint: {old_path}")
                    shutil.rmtree(old_path)

        except Exception as e:
            print(f"[BestRewardCallback] Error saving checkpoint: {e}")
            import traceback
            traceback.print_exc()
    
    def on_train_end(self, args, state, control, **kwargs):
        """Print best-checkpoint information at the end of training."""
        if state.is_world_process_zero and self.best_checkpoints:
            print(f"\n{'='*60}")
            print("[BestRewardCallback] Training completed. Best checkpoints:")
            for reward, path in self.best_checkpoints:
                print(f"  - Reward {reward:.4f}: {path}")
            print(f"{'='*60}\n")


@dataclass
class RLRIGScriptArguments(ScriptArguments):
    """
    RL-RIG GRPO training arguments.
    """
    # Override the parent `dataset_name` default because this project loads custom files through `data_file_paths`.
    dataset_name: str = field(
        default="custom",
        metadata={"help": "Dataset name (custom data is loaded through `data_file_paths`)."},
    )
    data_file_paths: str = field(
        default=None,
        metadata={"help": "Data file paths, separated by ':' when multiple files are used."},
    )
    image_folders: str = field(
        default=None,
        metadata={"help": "Image folder paths, separated by ':' when multiple folders are used."},
    )
    reward_funcs: list[str] = field(
        default_factory=lambda: ["image_edit", "format"],
        metadata={"help": "Reward function list, e.g. `image_edit` and `format`."},
    )
    max_pixels: Optional[int] = field(
        default=12845056,
        metadata={"help": "Maximum number of pixels for QwenVL inputs."},
    )
    min_pixels: Optional[int] = field(
        default=3136,
        metadata={"help": "Minimum number of pixels for QwenVL inputs."},
    )
    # Model paths
    image_editor_path: str = field(
        default=os.environ.get("RL_RIG_IMAGE_EDITOR_PATH", str(PROJECT_ROOT / "models" / "Qwen-Image-Edit-2509")),
        metadata={"help": "Path to the Image Editor model."},
    )
    judger_path: str = field(
        default=os.environ.get("RL_RIG_JUDGER_PATH", str(PROJECT_ROOT / "models" / "Qwen3-VL-8B-Thinking")),
        metadata={"help": "Path to the Judger VLM model."},
    )
    # GPU placement (new layout: 4 VLM + 2 Editor + 2 Judger)
    image_editor_devices: str = field(
        default="4,5",
        metadata={"help": "GPU IDs for the Image Editor, comma-separated (default: 4,5)."},
    )
    judger_devices: str = field(
        default="7",
        metadata={"help": "GPU ID for the Judger (used only in transformers mode)."},
    )
    # vLLM API config
    use_vllm_api: bool = field(
        default=True,
        metadata={"help": "Whether to use the vLLM API service (default: True, and the service must be started in advance)."},
    )
    vllm_api_url: str = field(
        default=os.environ.get("RL_RIG_VLLM_API_URL", "http://localhost:8100"),
        metadata={"help": "vLLM API service URL (default: http://localhost:8100)."},
    )
    # DeepSpeed config path, passed through our own argument to avoid TRL parser issues.
    deepspeed_config_path: str = field(
        default=None,
        metadata={"help": "Path to the DeepSpeed config file (JSON)."},
    )


@dataclass
class RLRIGModelConfig(ModelConfig):
    freeze_vision_modules: bool = True


# System prompt used to guide the actor toward concise edit instructions.
SYSTEM_PROMPT = (
    "You are an image editing assistant. Given an image and a target description, "
    "generate a concise editing instruction to transform the image to match the description. "
    "Think step by step, then put your final editing instruction inside \\boxed{}."
)

# Question template. `\\boxed{}` is used to separate reasoning from the final edit instruction.
QUESTION_TEMPLATE = """Given this image, generate an editing instruction to make it satisfy the following description:

Target description: {Question}

Think step by step about what changes are needed. Then put your final, concise editing instruction inside \\boxed{{}}.
Example format: \\boxed{{Add a red car on the left side}}"""


def make_conversation(example):
    """
    Convert a data sample into chat format.

    Expected input format:
    {
        "image_path": ["path/to/image.png"],
        "problem": "red outfit; sword; dark background; traditional clothing",
        "solution": "the target description"
    }
    """
    if 'image_path' in example and example['image_path'] is not None:
        return {
            'image_path': example['image_path'],
            'problem': example['problem'],
            'solution': example.get('solution', example['problem']),
            'original_prompt': example['problem'],  # Used for reward computation.
            'prompt': [
                {
                    'role': 'system',
                    'content': [
                        {'type': 'text', 'text': SYSTEM_PROMPT}
                    ]
                },
                {
                    'role': 'user',
                    'content': [
                        {'type': 'image', 'text': None},
                        {'type': 'text', 'text': QUESTION_TEMPLATE.format(Question=example['problem'])}
                    ]
                }
            ]
        }
    else:
        raise ValueError("RL-RIG requires image input")


def load_dataset_from_jsonl(data_file_paths: str, image_folders: str):
    """
    Load a dataset from JSONL files.

    Supported format:
    {"id": 1, "image": "path.png", "conversations": [{"from": "human", ...}, {"from": "gpt", ...}]}
    """
    import json

    data_files = data_file_paths.split(":")
    image_folder_list = image_folders.split(":")

    if len(data_files) != len(image_folder_list):
        raise ValueError("The number of data files must match the number of image folders")

    all_data = []
    for data_file, image_folder in zip(data_files, image_folder_list):
        with open(data_file, 'r') as f:
            for line in f:
                item = json.loads(line)

                # Normalize image paths.
                if 'image' in item:
                    if isinstance(item['image'], str):
                        item['image_path'] = [os.path.join(image_folder, item['image'])]
                    elif isinstance(item['image'], list):
                        item['image_path'] = [os.path.join(image_folder, img) for img in item['image']]
                    del item['image']

                # Normalize conversation format.
                if 'conversations' in item:
                    # Extract the question and answer.
                    item['problem'] = item['conversations'][0]['value'].replace('<image>', '').strip()
                    if len(item['conversations']) > 1:
                        solution = item['conversations'][1]['value']
                        if isinstance(solution, str):
                            item['solution'] = solution.replace('<answer>', '').replace('</answer>', '').strip()
                        else:
                            item['solution'] = str(solution)
                    else:
                        item['solution'] = item['problem']  # Fall back to the problem if `solution` is missing.
                    del item['conversations']

                all_data.append(item)

    dataset = Dataset.from_list(all_data)
    dataset = dataset.map(make_conversation, num_proc=4)

    return dataset


def load_dataset_from_csv(csv_path: str, image_folder: str):
    """
    Load a dataset from CSV (LAION-SG format).

    CSV columns in `trainmeta.csv`:
    - `sample_id`: sample ID
    - `prompt`: description text (semicolon-separated clauses)
    - `real_image`: real-image path (for example `real_images/272461.png`)
    - `generated_image`: generated-image path
    - `all_triples`: list of triples
    - `score`: score
    """
    import pandas as pd

    df = pd.read_csv(csv_path)

    all_data = []
    for _, row in df.iterrows():
        # Build the image path, preferring `real_image`.
        if 'real_image' in row:
            img_path = row['real_image']
        elif 'filename' in row:
            img_path = row['filename']
        else:
            continue
            
        # Build the description, preferring `prompt`.
        if 'prompt' in row:
            prompt_text = row['prompt']
        elif 'sem_part' in row:
            prompt_text = row['sem_part']
        else:
            continue
        
        # Split semicolon-separated clauses and remove the trailing title block.
        # Format: `"desc1; desc2; desc3; Title - Author"`
        prompt_parts = prompt_text.split(';')
        # Drop the final segment if it looks like a title.
        if len(prompt_parts) > 1:
            last_part = prompt_parts[-1].strip()
            if ' - ' in last_part or len(last_part) > 50:
                prompt_parts = prompt_parts[:-1]
        clean_prompt = '; '.join(p.strip() for p in prompt_parts if p.strip())
            
        item = {
            'image_path': [os.path.join(image_folder, img_path)],
            'problem': clean_prompt,
            'solution': clean_prompt,
        }
        all_data.append(item)

    print(f"Loaded {len(all_data)} samples from CSV")
    
    dataset = Dataset.from_list(all_data)
    dataset = dataset.map(make_conversation, num_proc=4)

    return dataset


def load_dataset_from_json(json_path: str, image_folder: str):
    """
    Load a dataset from a JSON file.

    Supports two formats:

    1. `train_generated_imperfect.json` (generated from `trainmeta.csv`):
    [
        {
            "img_id": "272461",
            "name": "272461.png",
            "prompt": "blue small boat floating on...",  # Use this directly.
            "score": 0.6,
        },
        ...
    ]

    2. `train_all.json` (original format):
    [
        {
            "img_id": "55115",
            "name": "minus777135693920926088.jpg",
            "items": [...],
            "relations": [...]
        },
        ...
    ]
    """
    import json

    with open(json_path, 'r') as f:
        data = json.load(f)

    all_data = []
    for item in data:
        img_name = item.get('name', '')
        if not img_name:
            continue
            
        img_path = os.path.join(image_folder, img_name)
        
        # Skip samples whose image file is missing.
        if not os.path.exists(img_path):
            continue
        
        # Prefer the `prompt` field when it exists (from `trainmeta.csv`).
        if 'prompt' in item:
            prompt_text = item['prompt']
            # Remove a trailing title block if present.
            prompt_parts = prompt_text.split(';')
            if len(prompt_parts) > 1:
                last_part = prompt_parts[-1].strip()
                # Drop the last chunk if it looks like a title.
                if ' - ' in last_part or last_part.lower().startswith('by ') or len(last_part) > 60:
                    prompt_parts = prompt_parts[:-1]
            prompt_text = '; '.join(p.strip() for p in prompt_parts if p.strip())
        else:
            # Reconstruct the description from `items` and `relations`.
            items_list = item.get('items', [])
            descriptions = []
            for it in items_list:
                label = it.get('label', '')
                attrs = it.get('attributes', [])
                if label:
                    if attrs:
                        desc = f"{' '.join(attrs)} {label}"
                    else:
                        desc = label
                    descriptions.append(desc)
            
            # Add relation descriptions.
            relations = item.get('relations', [])
            item_map = {it['item_id']: it for it in items_list}
            for rel in relations:
                item1_id = rel.get('item1')
                item2_id = rel.get('item2')
                relation = rel.get('relation', '')
                
                if item1_id in item_map and item2_id in item_map and relation:
                    it1 = item_map[item1_id]
                    it2 = item_map[item2_id]
                    
                    it1_desc = ' '.join(it1.get('attributes', [])) + ' ' + it1.get('label', '')
                    it2_desc = ' '.join(it2.get('attributes', [])) + ' ' + it2.get('label', '')
                    
                    rel_desc = f"{it1_desc.strip()} {relation} {it2_desc.strip()}"
                    descriptions.append(rel_desc)
            
            if not descriptions:
                continue
                
            prompt_text = '; '.join(descriptions[:15])  # Cap the number of clauses.
        
        all_data.append({
            'image_path': [img_path],
            'problem': prompt_text,
            'solution': prompt_text,
            'score': item.get('score', 1.0),  # Preserve the original score for analysis.
        })

    print(f"Loaded {len(all_data)} samples from JSON")
    
    dataset = Dataset.from_list(all_data)
    dataset = dataset.map(make_conversation, num_proc=4)

    return dataset


def main(script_args, training_args, model_args):
    """Main training entrypoint."""

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    print(f"[Rank {local_rank}] Starting RL-RIG GRPO training (Phase 1: Train VLM Actor)")
    print(f"[Rank {local_rank}] World size: {world_size}")

    # Initialize the distributed process group if needed.
    if world_size > 1 and not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend='nccl')
        print(f"[Rank {local_rank}] Distributed process group initialized")

    # Initialize reward models.
    # `init_reward_models` checks `local_rank` internally and only loads models on rank 0.
    # Other ranks keep `_image_editors = []` and receive results through distributed synchronization.

    # Parse `image_editor_devices` (comma-separated string -> integer list).
    editor_devices = [int(d.strip()) for d in script_args.image_editor_devices.split(',')]
    # `judger_device` is only used in transformers mode.
    judger_device = int(script_args.judger_devices.split(',')[0].strip())

    print(f"[Rank {local_rank}] Initializing reward models...")
    if local_rank == 0:
        print(f"[Rank 0] Image Editors: {script_args.image_editor_path} -> GPUs {editor_devices}")
        print(f"[Rank 0] Use vLLM API: {script_args.use_vllm_api}")
        if script_args.use_vllm_api:
            print(f"[Rank 0] vLLM API URL: {script_args.vllm_api_url}")
        else:
            print(f"[Rank 0] Judger: {script_args.judger_path} -> GPU {judger_device}")

    init_reward_models(
        image_editor_path=script_args.image_editor_path,
        judger_path=script_args.judger_path,
        image_editor_devices=editor_devices,
        judger_device=judger_device,
        dtype=torch.bfloat16,
        use_vllm_api=script_args.use_vllm_api,
        vllm_api_url=script_args.vllm_api_url,
    )

    if local_rank == 0:
        print(f"[Rank 0] Reward models initialized successfully")

    # Synchronize all processes. `init_reward_models` already has a barrier, but keep this explicit.
    if torch.distributed.is_initialized():
        torch.distributed.barrier()

    # Load the VLM module based on the model name.
    model_name = model_args.model_name_or_path.lower()
    # Qwen3-VL-MoE (30B-A3B) uses the MoE module; standard Qwen3-VL uses the fallback path.
    is_moe = "moe" in model_name or "a3b" in model_name
    if is_moe:
        vlm_module_cls = Qwen3VLMoeModule
        print(f"[Rank {local_rank}] Using Qwen3 MoE module for: {model_args.model_name_or_path}")
    elif "qwen3" in model_name:
        # Non-MoE Qwen3-VL also uses `Qwen3VLMoeModule` because it falls back through `AutoModel`.
        vlm_module_cls = Qwen3VLMoeModule
        print(f"[Rank {local_rank}] Using Qwen3 VL module for: {model_args.model_name_or_path}")
    else:
        vlm_module_cls = Qwen2VLModule
        print(f"[Rank {local_rank}] Using Qwen2 VL module for: {model_args.model_name_or_path}")

    # Build the reward function list.
    reward_funcs = [REWARD_FUNCS_REGISTRY[func] for func in script_args.reward_funcs]
    print(f"[Rank {local_rank}] Reward functions: {script_args.reward_funcs}")

    # Load the training dataset.
    data_file = script_args.data_file_paths
    if data_file.endswith('.csv'):
        # CSV format (`LAION-SG trainmeta.csv`).
        dataset = load_dataset_from_csv(
            data_file,
            script_args.image_folders
        )
    elif data_file.endswith('.json'):
        # JSON format (`LAION-SG train_all.json`).
        dataset = load_dataset_from_json(
            data_file,
            script_args.image_folders
        )
    else:
        # JSONL format (VLM-R1 style).
        dataset = load_dataset_from_jsonl(
            data_file,
            script_args.image_folders
        )

    print(f"[Rank {local_rank}] Dataset loaded: {len(dataset)} samples")

    # Create the best-reward checkpoint callback.
    best_reward_callback = BestRewardCallback(
        output_dir=training_args.output_dir,
        save_total_limit=3,  # Keep the top-3 best-reward checkpoints.
    )

    # Create the trainer.
    trainer = VLMGRPOTrainer(
        model=model_args.model_name_or_path,
        reward_funcs=reward_funcs,
        args=training_args,
        vlm_module=vlm_module_cls(),
        train_dataset=dataset,
        peft_config=get_peft_config(model_args),
        freeze_vision_modules=model_args.freeze_vision_modules,
        attn_implementation=model_args.attn_implementation,
        max_pixels=script_args.max_pixels,
        min_pixels=script_args.min_pixels,
        callbacks=[best_reward_callback],
    )

    # Train.
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        print(f"[Rank {local_rank}] Resuming from checkpoint...")
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    # Save the final model.
    trainer.save_model(training_args.output_dir)
    print(f"[Rank {local_rank}] Model saved to {training_args.output_dir}")


if __name__ == "__main__":
    import json
    
    parser = TrlParser((RLRIGScriptArguments, GRPOConfig, RLRIGModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()

    # Handle DeepSpeed config by loading `deepspeed_config_path` ourselves.
    # This is needed because `transformers==4.57.3` cannot parse `--deepspeed` correctly via `HfArgumentParser`.
    if script_args.deepspeed_config_path and not training_args.deepspeed:
        print(f"[Main] Loading DeepSpeed config from: {script_args.deepspeed_config_path}")
        with open(script_args.deepspeed_config_path, 'r') as f:
            ds_config = json.load(f)
        training_args.deepspeed = ds_config
        print(f"[Main] DeepSpeed config loaded: ZeRO stage {ds_config.get('zero_optimization', {}).get('stage', 'N/A')}")

    # ZeRO-3 may require monkey patches.
    # The Qwen2.5-VL patch does not apply to Qwen3-VL-MoE, so skip it there.
    deepspeed_config = training_args.deepspeed
    is_zero3 = False
    if deepspeed_config:
        if isinstance(deepspeed_config, dict):
            is_zero3 = deepspeed_config.get('zero_optimization', {}).get('stage', 0) == 3
        elif isinstance(deepspeed_config, str) and "zero3" in deepspeed_config:
            is_zero3 = True
    
    # Monkey-patch `Qwen3-VL-MoE.get_rope_index` to fix generation-time shape issues.
    # Only apply this patch to the MoE variant (30B-A3B); standard Qwen3-VL does not need it.
    model_name = model_args.model_name_or_path.lower()
    is_moe = "moe" in model_name or "a3b" in model_name
    if is_moe:
        print("[Main] Qwen3-VL-MoE detected, applying get_rope_index monkey patch...")
        try:
            from transformers.models.qwen3_vl_moe import modeling_qwen3_vl_moe
            
            _original_get_rope_index = modeling_qwen3_vl_moe.Qwen3VLMoeModel.get_rope_index
            
            def _patched_get_rope_index(self, input_ids=None, image_grid_thw=None, 
                                        video_grid_thw=None, attention_mask=None):
                """
                Patched get_rope_index that handles incremental decoding where
                input_ids is [batch, 1] but attention_mask is [batch, seq_len]
                """
                if input_ids is not None and attention_mask is not None:
                    # Handle incremental decoding where `input_ids` is shorter than `attention_mask`.
                    if input_ids.shape[1] < attention_mask.shape[1]:
                        # Truncate `attention_mask` to match `input_ids`.
                        # For incremental decoding, reuse the cached `rope_deltas`.
                        if self.rope_deltas is not None:
                            batch_size = input_ids.shape[0]
                            seq_length = input_ids.shape[1]
                            position_ids = torch.arange(seq_length, device=input_ids.device)
                            position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                            # Reuse the cached `rope_deltas`.
                            delta = self.rope_deltas
                            if delta.shape[0] != batch_size:
                                delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
                            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1) + delta.unsqueeze(2)
                            return position_ids, self.rope_deltas
                
                # Fall back to the original implementation.
                return _original_get_rope_index(self, input_ids, image_grid_thw, 
                                                video_grid_thw, attention_mask)
            
            modeling_qwen3_vl_moe.Qwen3VLMoeModel.get_rope_index = _patched_get_rope_index
            print("[Main] Qwen3-VL-MoE get_rope_index patched successfully")
        except Exception as e:
            print(f"[Main] Warning: Failed to patch Qwen3-VL-MoE: {e}")
    
    if is_zero3:
        if "qwen3" not in model_name and "moe" not in model_name:
            print("[Main] ZeRO-3 detected, applying Qwen2.5-VL monkey patches...")
            from open_r1.qwen2_5vl_monkey_patch import monkey_patch_qwen2_5vl_forward
            monkey_patch_qwen2_5vl_forward()

    main(script_args, training_args, model_args)
