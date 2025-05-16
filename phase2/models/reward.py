import torch
import threading
import time
import numpy as np
import queue
from typing import List, Dict, Any, Optional
from PIL import Image
import os
from vllm import LLM, EngineArgs, SamplingParams
from dataclasses import dataclass
from config import Config

@dataclass
class RewardBatchRequest:
    """Data structure for batched reward computation"""
    images: List[Image.Image]
    prompts: List[str]
    callback: callable

class VLLMRewardModel:
    """Reward model using vLLM for evaluating edited images"""
    
    def __init__(self, model_id, device="cuda:0"):
        """
        Args:
            model_id: ID of the vLLM model to use for evaluation
            device: Device to place the model on
        """
        self.device = device
        self.model_id = model_id
        self.lock = threading.Lock()
        
        # Clear distributed env variables to avoid conflicts with vLLM
        temp_master_addr = os.environ.get("MASTER_ADDR", None)
        temp_master_port = os.environ.get("MASTER_PORT", None)
        temp_rank = os.environ.get("RANK", None)
        temp_world_size = os.environ.get("WORLD_SIZE", None)
        
        if "MASTER_ADDR" in os.environ:
            del os.environ["MASTER_ADDR"]
        if "MASTER_PORT" in os.environ:
            del os.environ["MASTER_PORT"]
        if "RANK" in os.environ:
            del os.environ["RANK"]
        if "WORLD_SIZE" in os.environ:
            del os.environ["WORLD_SIZE"]
        
        # Initialize vLLM engine
        print(f"Loading vLLM reward model on device {device}...")
        self.engine_args = EngineArgs(
            model=model_id,
            dtype="float16",
            gpu_memory_utilization=0.85,
            tensor_parallel_size=1,  # Force single GPU mode
            max_model_len=4096,
            trust_remote_code=True,
            device=device,
            enforce_eager=True,
            disable_custom_all_reduce=True,  # Disable distributed operations
            mm_processor_kwargs={
                "min_pixels": 28 * 28,
                "max_pixels": 1280 * 28 * 28,
            },
            limit_mm_per_prompt={"image": 1},
            # Explicitly disable any distributed features
        )
        
        # Initialize vLLM engine
        try:
            with torch.cuda.device(self.engine_args.device):
                self.llm = LLM(**vars(self.engine_args))
            
            print("VLM Reward model loaded successfully")
        except Exception as e:
            print(f"Error loading VLM Reward model: {e}")
            self.llm = None
            raise
        finally:
            # Restore distributed env variables
            if temp_master_addr is not None:
                os.environ["MASTER_ADDR"] = temp_master_addr
            if temp_master_port is not None:
                os.environ["MASTER_PORT"] = temp_master_port
            if temp_rank is not None:
                os.environ["RANK"] = temp_rank
            if temp_world_size is not None:
                os.environ["WORLD_SIZE"] = temp_world_size
        
        # Create batch queue for processing
        self.batch_queue = queue.Queue()
        self.batch_size = 8  # Maximum batch size for vLLM
        
        # Start batch processor thread
        self.processor_thread = threading.Thread(target=self._batch_processor, daemon=True)
        self.processor_thread.start()
    
    def _batch_processor(self):
        """Background thread that processes batched reward requests"""
        current_batch = []
        
        while True:
            try:
                # Try to get a request
                timeout = 0.1 if current_batch else None  # Wait indefinitely if batch is empty
                try:
                    request = self.batch_queue.get(timeout=timeout)
                    current_batch.append(request)
                except queue.Empty:
                    if not current_batch:
                        continue
                
                # Process batch if full or timeout occurred
                if len(current_batch) >= self.batch_size or timeout:
                    self._process_batch(current_batch)
                    current_batch = []
            
            except Exception as e:
                print(f"Error in batch processor: {e}")
                # Return default rewards on error
                for req in current_batch:
                    try:
                        req.callback([0.0] * len(req.images))
                    except:
                        pass
                current_batch = []
    
    def _process_batch(self, batch_requests: List[RewardBatchRequest]):
        """Process a batch of reward requests"""
        if not batch_requests:
            return
        
        # Collect all images and prompts
        all_images = []
        all_prompts = []
        request_indices = []
        
        for i, req in enumerate(batch_requests):
            for img, prompt in zip(req.images, req.prompts):
                all_images.append(img)
                all_prompts.append(prompt)
                request_indices.append(i)
        
        # Prepare batch inputs for vLLM
        batch_inputs = []
        for img, prompt in zip(all_images, all_prompts):
            # Resize image for evaluation
            if img.mode != "RGB":
                img = img.convert("RGB")
            eval_size = (224, 224)
            image_for_eval = img.resize(eval_size)
            
            # Parse the prompt to extract requirements
            prompt_parts = prompt.split('; ')
            if len(prompt_parts) > 1:
                prompt_parts = prompt_parts[:-1]  # Remove the last part (often contains metadata)
            
            new_prompt = '; '.join(prompt_parts)
            length = len(prompt_parts)
            
            # Format query for vLLM
            query = (
                f"How many of the following {length} descriptions does this image satisfy?\n"
                f"-----\n{new_prompt}\n-----\n"
                f"Please analyze step by step, and finally give the number of satisfied descriptions, "
                f"ranging from 0 to {length}, in \\boxed{{}} format."
            )
            
            # Format prompt for vLLM model
            formatted_prompt = (
                "<|im_start|>system\nA conversation between User and Assistant. The user asks a question, and the "
                "Assistant solves it. The assistant first thinks about the reasoning process in the mind and then "
                "provides the user with the answer. The reasoning process and answer are enclosed within <think> "
                "</think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think>"
                "<answer> \\boxed{answer here} </answer> <|im_end|>\n"
                "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
                f"{query}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
            
            # Add to batch inputs
            batch_inputs.append({
                "prompt": formatted_prompt,
                "multi_modal_data": {
                    "image": image_for_eval
                }
            })
        
        # Set sampling parameters
        sampling_params = SamplingParams(
            max_tokens=1024,
            temperature=0.6,
            top_p=0.95,
            top_k=50
        )
        
        try:
            # Generate responses with vLLM
            with self.lock:
                outputs = self.llm.generate(batch_inputs, sampling_params)
            
            # Process results
            rewards = [0.0] * len(all_images)
            
            for i, output in enumerate(outputs):
                try:
                    response_text = output.outputs[0].text
                    
                    # Extract score from boxed{} format
                    number = 0
                    if "boxed{" in response_text:
                        number_str = response_text.rsplit("boxed{", 1)[-1].split("}")[0]
                        number = int(number_str)
                    elif "<answer>" in response_text and "</answer>" in response_text:
                        answer_content = response_text.rsplit("<answer>", 1)[-1].split("</answer>")[0]
                        import re
                        numbers = re.findall(r'\d+', answer_content)
                        if numbers:
                            number = int(numbers[-1])
                    
                    # Calculate reward as proportion of satisfied requirements
                    prompt = all_prompts[i]
                    prompt_parts = prompt.split('; ')
                    if len(prompt_parts) > 1:
                        prompt_parts = prompt_parts[:-1]
                    total_requirements = len(prompt_parts)
                    reward = number / total_requirements if total_requirements > 0 else 0.0
                    
                    rewards[i] = reward
                
                except Exception as e:
                    print(f"Error processing result {i}: {e}")
                    rewards[i] = 0.0
            
            # Group rewards by request and call callbacks
            for i, req in enumerate(batch_requests):
                # Find indices corresponding to this request
                indices = [j for j, idx in enumerate(request_indices) if idx == i]
                request_rewards = [rewards[j] for j in indices]
                
                # Call callback with rewards
                req.callback(request_rewards)
        
        except Exception as e:
            print(f"Error in vLLM batch processing: {e}")
            # Return default rewards on error
            for req in batch_requests:
                req.callback([0.0] * len(req.images))
    
    def compute_rewards(self, images, prompts, callback=None):
        """
        Compute rewards for a batch of images and prompts
        
        Args:
            images: List of images
            prompts: List of prompts
            callback: Optional callback function to receive results asynchronously
        
        Returns:
            List of rewards if callback is None, otherwise None
        """
        if callback:
            # Asynchronous mode - use batch queue
            request = RewardBatchRequest(images=images, prompts=prompts, callback=callback)
            self.batch_queue.put(request)
            return None
        else:
            # Synchronous mode - wait for results
            result = []
            event = threading.Event()
            
            def callback_fn(rewards):
                nonlocal result
                result = rewards
                event.set()
            
            request = RewardBatchRequest(images=images, prompts=prompts, callback=callback_fn)
            self.batch_queue.put(request)
            
            # Wait for results
            event.wait()
            return result


def create_reward_model(config):
    """Create reward model for GRPO training"""
    # Initialize vLLM reward model on the specified device
    model_id = config.VLM_REWARD_PATH
    device = f"cuda:{config.VLLM_REWARD_DEVICE}"
    reward_model = VLLMRewardModel(model_id, device=device)
    return reward_model