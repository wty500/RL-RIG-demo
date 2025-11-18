import torch
import threading
import time
import queue
from typing import List, Dict, Any, Optional
from PIL import Image
import os
from vllm import LLM, EngineArgs, SamplingParams
from dataclasses import dataclass

@dataclass
class VLMRequest:
    """Data structure for VLM request"""
    image: Image.Image
    prompt: str
    callback: callable

class VLMActor:
    """Frozen vLLM actor for generating image editing prompts"""
    
    def __init__(self, model_id, device="cuda:0"):
        """
        Args:
            model_id: ID of the vLLM model to use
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
        
        # Initialize vLLM engine with tensor_parallel_size=1 to disable distributed functionality
        print(f"Loading vLLM actor model on device {device}...")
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
            
            print("VLM Actor model loaded successfully")
        except Exception as e:
            print(f"Error loading VLM Actor model: {e}")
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
        """Background thread that processes batched VLM requests"""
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
                # Return default prompts on error
                for req in current_batch:
                    try:
                        req.callback(None)
                    except:
                        pass
                current_batch = []
    
    def _process_batch(self, batch_requests: List[VLMRequest]):
        """Process a batch of VLM requests"""
        if not batch_requests:
            return
        
        # Collect all images and prompts
        batch_inputs = []
        
        for req in batch_requests:
            # Resize image for evaluation
            image = req.image
            if image.mode != "RGB":
                image = image.convert("RGB")
            eval_size = (224, 224)
            image_for_eval = image.resize(eval_size)
            
            # Format query for vLLM
            query = (
                f"Please analyze the image and provide a prompt to edit it "
                f"in order to satisfy all the required descriptions. Put the prompt "
                f"in \\boxed{{}} format. The descriptions are:\n-----\n{req.prompt}\n-----\n"
                f"Please analyze one by one and provide a clear editing prompt."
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
            for i, (req, output) in enumerate(zip(batch_requests, outputs)):
                try:
                    response_text = output.outputs[0].text
                    
                    # Extract editing prompt from boxed{} format
                    edit_prompt = None
                    if "boxed{" in response_text:
                        edit_prompt = response_text.rsplit("boxed{", 1)[-1].split("}")[0].strip()
                    elif "\\boxed{" in response_text:
                        edit_prompt = response_text.rsplit("\\boxed{", 1)[-1].split("}")[0].strip()
                    
                    # Call the callback with the result
                    req.callback(edit_prompt)
                    
                except Exception as e:
                    print(f"Error processing VLM result {i}: {e}")
                    req.callback(None)  # Return None on error
        
        except Exception as e:
            print(f"Error in vLLM batch processing: {e}")
            # Return default prompts on error
            for req in batch_requests:
                req.callback(None)
    
    def generate_edit_prompt(self, image, prompt, callback=None):
        """
        Generate an edit prompt for an image
        
        Args:
            image: Input image
            prompt: Requirements for the edited image
            callback: Optional callback function to receive results asynchronously
        
        Returns:
            Edit prompt if callback is None, otherwise None
        """
        if callback:
            # Asynchronous mode - use batch queue
            request = VLMRequest(image=image, prompt=prompt, callback=callback)
            self.batch_queue.put(request)
            return None
        else:
            # Synchronous mode - wait for results
            result = [None]
            event = threading.Event()
            
            def callback_fn(edit_prompt):
                nonlocal result
                result = edit_prompt
                event.set()
            
            request = VLMRequest(image=image, prompt=prompt, callback=callback_fn)
            self.batch_queue.put(request)
            
            # Wait for results
            event.wait()
            return result
        
    # Add this new method to the VLMActor class

    def generate_edit_prompts_batch(self, images, prompts):
        """
        Generate edit prompts for a batch of images directly using vLLM
        
        Args:
            images: List of input images
            prompts: List of requirements for the edited images
        
        Returns:
            List of edit prompts
        """
        batch_size = len(images)
        
        # Collect all images and format prompts for vLLM directly
        batch_inputs = []
        
        for i, (image, prompt) in enumerate(zip(images, prompts)):
            # Preprocess image
            if image.mode != "RGB":
                image = image.convert("RGB")
            eval_size = (224, 224)
            image_for_eval = image.resize(eval_size)
            
            # Format query
            query = (
                f"Please analyze the image and provide a prompt to edit it "
                f"in order to satisfy all the required descriptions. Put the prompt "
                f"in \\boxed{{}} format. The descriptions are:\n-----\n{prompt}\n-----\n"
                f"Please analyze one by one and provide a clear editing prompt."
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
        
        # Process batch with vLLM directly
        with self.lock:
            outputs = self.llm.generate(batch_inputs, sampling_params)
        
        # Process results
        results = [None] * batch_size
        print(f"Processing {batch_size} images with vLLM...")
        
        for i, output in enumerate(outputs):
            try:
                response_text = output.outputs[0].text
                
                # Extract editing prompt from boxed{} format
                edit_prompt = None
                if "boxed{" in response_text:
                    edit_prompt = response_text.rsplit("boxed{", 1)[-1].split("}")[0].strip()
                elif "\\boxed{" in response_text:
                    edit_prompt = response_text.rsplit("\\boxed{", 1)[-1].split("}")[0].strip()
                elif "<answer>" in response_text and "</answer>" in response_text:
                    # Extract content between <answer> tags as fallback
                    answer_content = response_text.split("<answer>", 1)[-1].split("</answer>", 1)[0].strip()
                    edit_prompt = answer_content
                
                results[i] = edit_prompt
                
            except Exception as e:
                print(f"Error processing VLM result {i}: {e}")
                results[i] = None  # Return None on error
        
        print("Batch processing completed")
        return results

def create_vlm_actor(config):
    """Create vLLM actor model for GRPO training"""
    # Initialize vLLM actor model on the specified device
    model_id = "/home/bingxing2/home/scx7ky6/xxx/models/Qwen2.5-VL-7B-Instruct-rec-lora-force-merged"
    actor_model = VLMActor(model_id, device=f"cuda:{config.VLLM_ACTOR_DEVICE}")
    return actor_model