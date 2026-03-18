"""
Qwen3-VL MoE module for VLMGRPOTrainer

Supports Qwen3-VL-30B-A3B-Thinking (MoE architecture).

Architecture details:
- model_type: qwen3_vl_moe
- architectures: Qwen3VLMoeForConditionalGeneration
- 128 experts, top-8 routing (3B active / 30B total)

Note: requires `transformers >= 4.57.0` or an install from source:
    pip install git+https://github.com/huggingface/transformers.git
"""

from typing import Dict, Any, Union
import torch
from copy import deepcopy
from PIL import Image
from pathlib import Path

# Try importing the Qwen3 MoE model class.
Qwen3VLMoeForConditionalGeneration = None
try:
    from transformers import Qwen3VLMoeForConditionalGeneration
    print("[Qwen3VLMoeModule] Found Qwen3VLMoeForConditionalGeneration in transformers")
except ImportError:
    pass

# Fall back to dynamic loading if the standard import fails.
if Qwen3VLMoeForConditionalGeneration is None:
    try:
        from transformers import AutoModelForVision2Seq, AutoConfig
        print("[Qwen3VLMoeModule] Qwen3VLMoeForConditionalGeneration not found, will use AutoModelForVision2Seq with trust_remote_code=True")
    except ImportError:
        print("[Warning] Could not import AutoModelForVision2Seq")

from transformers import AutoProcessor

from trl.data_utils import maybe_apply_chat_template

# Try importing `VLMBaseModule`.
import sys
import os
PROJECT_ROOT = Path(__file__).resolve().parent
VLM_R1_SRC = os.environ.get(
    "VLM_R1_SRC",
    str(PROJECT_ROOT / "VLM-R1" / "src" / "open-r1-multimodal" / "src"),
)
sys.path.insert(0, VLM_R1_SRC)

try:
    from open_r1.vlm_modules.vlm_module import VLMBaseModule
except ImportError:
    # Define a minimal base class if the import fails.
    class VLMBaseModule:
        def __init__(self):
            pass


class Qwen3VLMoeModule(VLMBaseModule):
    """
    Qwen3-VL MoE module.

    Similar to `Qwen2VLModule`, but supports Qwen3-VL models with an MoE architecture.
    """
    
    def __init__(self):
        super().__init__()

    def get_vlm_key(self):
        return "qwen3_moe"

    def get_model_class(self, model_id: str, model_init_kwargs: dict):
        """
        Return the model class.

        `AutoModelForImageTextToText` automatically picks the correct model class
        and supports both standard Qwen3-VL and Qwen3-VL-MoE architectures.

        Note: `use_cache` must be handled explicitly.
        """
        from transformers import AutoModelForImageTextToText
        
        # Wrap the loader so `trust_remote_code=True` is always enabled and `use_cache` is handled.
        class AutoModelWrapper:
            @staticmethod
            def from_pretrained(model_id, **kwargs):
                kwargs['trust_remote_code'] = True
                use_cache = kwargs.pop('use_cache', None)
                model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
                if use_cache is not None:
                    model.config.use_cache = use_cache
                return model
        
        return AutoModelWrapper
    
    def post_model_init(self, model, processing_class):
        """Post-initialization hook."""
        pass
    
    def get_processing_class(self):
        """Return the processor class."""
        return AutoProcessor
    
    # Alias for compatibility
    def get_processor_class(self):
        """Return the processor class (alias)."""
        return self.get_processing_class()
    
    def get_vision_modules_keywords(self):
        """Return vision-module keywords used to freeze the vision tower."""
        return ['visual', 'vision_model']
    
    def get_custom_multimodal_keywords(self):
        """Return custom multimodal input keywords."""
        return ['pixel_values', 'image_grid_thw']

    def get_non_generate_params(self):
        """Return parameters that are not used during generation."""
        return []
    
    def get_custom_processing_keywords(self):
        """Return custom processing keywords."""
        return [('image_processor', 'max_pixels'), ('image_processor', 'min_pixels')]
    
    def prepare_prompt(self, processing_class, inputs: dict[str, Union[torch.Tensor, Any]]):
        """Prepare prompt text."""
        prompts_text = [maybe_apply_chat_template(example, processing_class)["prompt"] for example in inputs]
        return prompts_text
    
    def prepare_model_inputs(
        self, 
        processing_class, 
        prompts_text, 
        images, 
        return_tensors="pt", 
        padding=True, 
        padding_side="left", 
        add_special_tokens=False
    ):
        """
        Prepare model inputs.

        Args:
            processing_class: processor instance
            prompts_text: list of prompt strings
            images: list of input images
            return_tensors: tensor return type
            padding: whether to pad inputs
            padding_side: padding direction
            add_special_tokens: whether to add special tokens

        Returns:
            `(prompt_inputs, additional_output)`
        """
        additional_output = None
        if len(images) > 0:
            prompt_inputs = processing_class(
                text=prompts_text,
                images=images,
                return_tensors=return_tensors,
                padding=padding,
                padding_side=padding_side,
                add_special_tokens=add_special_tokens
            )
            # Extract `image_grid_thw` as an auxiliary output.
            if 'image_grid_thw' in prompt_inputs:
                additional_output = [{'image_grid_thw': image_grid_thw} for image_grid_thw in prompt_inputs['image_grid_thw']]
        else:
            prompt_inputs = processing_class(
                text=prompts_text,
                return_tensors=return_tensors,
                padding=padding,
                padding_side=padding_side,
                add_special_tokens=add_special_tokens
            )
        return prompt_inputs, additional_output
    
    @staticmethod
    def get_question_template(task_type: str):
        """
        Return the question template.

        For image-editing tasks, the final edit instruction is wrapped in `\\boxed{}`
        so the reasoning trace is separated from the actionable answer.
        """
        match task_type:
            case "image_edit":
                return (
                    "Given this image, generate an editing instruction to make it satisfy the following description:\n\n"
                    "Target description: {Question}\n\n"
                    "Please think step by step about what changes are needed, then provide a clear, concise editing instruction.\n"
                    "Put your final editing instruction inside \\boxed{}, for example: \\boxed{Add a red car to the left side of the image}"
                )
            case "rec":
                return "{Question} First output the thinking process in <think> </think> tags and then output the final answer in <answer> </answer> tags. Output the final answer in JSON format."
            case _:
                return "{Question} First output the thinking process in <think> </think> tags and then output the final answer in <answer> </answer> tags."
            
    @staticmethod
    def format_reward_image_edit(completions, **kwargs):
        """
        Check the output format for image-editing tasks.

        Expected format: contains `\\boxed{editing instruction}`.
        """
        import re
        import os
        from datetime import datetime
        
        # Match the `\boxed{...}` pattern.
        pattern = r"\\boxed\{.+?\}"
        completion_contents = [completion[0]["content"] for completion in completions]
        matches = [re.search(pattern, content, re.DOTALL) is not None for content in completion_contents]

        current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH", "/tmp/rl_rig_format.log")
            with open(log_path.replace(".txt", "_format.txt"), "a", encoding='utf-8') as f:
                f.write(f"------------- {current_time} Format reward -------------\n")
                for content, match in zip(completion_contents, matches):
                    f.write(f"Content: {content[:200]}...\n")
                    f.write(f"Has format: {bool(match)}\n")
                    
        return [1.0 if match else 0.0 for match in matches]

    @staticmethod
    def select_reward_func(func: str, task_type: str):
        """Select the reward function."""
        if func == "format":
            match task_type:
                case "image_edit":
                    return Qwen3VLMoeModule.format_reward_image_edit
                case _:
                    return Qwen3VLMoeModule.format_reward_image_edit
        else:
            raise ValueError(f"Unsupported reward function: {func}")


# Register the module to VLM-R1 if needed.
def register_qwen3_module():
    """Register `Qwen3VLMoeModule` in the VLM-R1 module registry."""
    try:
        import open_r1.vlm_modules as vlm_modules
        vlm_modules.Qwen3VLMoeModule = Qwen3VLMoeModule
        print("[Qwen3VLMoeModule] Registered to open_r1.vlm_modules")
    except Exception as e:
        print(f"[Qwen3VLMoeModule] Failed to register: {e}")


if __name__ == "__main__":
    # Smoke-test the module.
    module = Qwen3VLMoeModule()
    print(f"VLM Key: {module.get_vlm_key()}")
    print(f"Vision Keywords: {module.get_vision_modules_keywords()}")
    print(f"Multimodal Keywords: {module.get_custom_multimodal_keywords()}")
    print(f"Question Template (image_edit): {module.get_question_template('image_edit')}")
