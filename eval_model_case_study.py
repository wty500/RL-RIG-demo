import torch
from diffusers import FluxPipeline
import PIL
from PIL import Image
import os
import threading
import time
import queue
import uuid
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
import re
import pandas as pd
from transformers import AutoProcessor
from vllm import LLM, EngineArgs, SamplingParams
import shutil
import sys
import gc
import traceback
import argparse
import json
import datetime

# Add command line argument parsing
parser = argparse.ArgumentParser(description='Image editing with VLM.')
parser.add_argument('--sample_id', type=str, required=True, help='Specific sample ID to process')
parser.add_argument('--log_dir', type=str, default='logs', help='Directory to save logs')
args = parser.parse_args()

# Constants
MAX_EDIT_ATTEMPTS = 10
MAX_RESTART_ATTEMPTS = 1  # New constant for tracking restart attempts
OUTPUT_DIR = "edited_image"
TEMP_DIR = "temp_images"
LOG_DIR = args.log_dir

# Create log directory
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

# Log file
log_file = os.path.join(LOG_DIR, f"sample_{args.sample_id}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
log_data = {
    "sample_id": args.sample_id,
    "attempts": []
}

# Function to record logs
def log_attempt(attempt_type, attempt_num, restart_num, input_data=None, output_data=None, image_path=None, success=None):
    """Record detailed information for each attempt"""
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    attempt_log = {
        "timestamp": timestamp,
        "type": attempt_type,  # vlm, checker, or edit
        "attempt_num": attempt_num,
        "restart_num": restart_num
    }
    
    if input_data is not None:
        attempt_log["input"] = input_data
    
    if output_data is not None:
        attempt_log["output"] = output_data
    
    if image_path is not None:
        attempt_log["image_path"] = image_path
        # Save a copy of the image to the log directory
        if os.path.exists(image_path):
            image_filename = os.path.basename(image_path)
            log_image_path = os.path.join(LOG_DIR, f"{attempt_type}_{attempt_num}_restart{restart_num}_{image_filename}")
            try:
                shutil.copy(image_path, log_image_path)
                attempt_log["log_image_path"] = log_image_path
            except Exception as e:
                print(f"Error copying image for logging: {e}")
    
    if success is not None:
        attempt_log["success"] = success
    
    log_data["attempts"].append(attempt_log)
    
    # Save to file
    with open(log_file, 'w') as f:
        json.dump(log_data, f, indent=2)

# Load the metadata CSV file
df = pd.read_csv('metadata.csv')


# Filter for the specified sample_id
specific_sample = df[df['sample_id'] == int(args.sample_id)]
if specific_sample.empty:
    print(f"Error: Sample ID {args.sample_id} not found in metadata.csv!")
    sys.exit(1)

torch.manual_seed(42)

# Setup the VLM model
model_id = "/home/bingxing2/home/scx7ky6/xxx/models/Qwen2.5-VL-7B-Instruct-rec-lora-force-merged"
checker_model_id = "/home/bingxing2/home/scx7ky6/.cache/huggingface/hub/models--ZTE-AIM--7B-Curr-ReFT/snapshots/677a41c37a3e1e01a4e684ae3c22419990fa8dec"
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=False)

# Setup the FluxPipeline with parallel instances
FLUX_PARALLEL_SIZE = 1
pipe_list = []
for i in range(FLUX_PARALLEL_SIZE):
    pipe = FluxPipeline.from_pretrained(
        "black-forest-labs/FLUX___1-dev",
        torch_dtype=torch.float16,
        custom_pipeline="pipeline_flux_rf_inversion.py")
    pipe.to(f"cuda:{i+1}")  # Use cuda:1 and cuda:2
    pipe_list.append(pipe)

# Locks for parallel processing
pipe_locks = [threading.Lock() for _ in range(FLUX_PARALLEL_SIZE)]

# Ensure each device has enough memory, clear cache
torch.cuda.empty_cache()

# Dictionary to store original image paths for restart attempts
original_images = {}

# Model manager class for switching different models on a single GPU
class ModelManager:
    def __init__(self):
        self.lock = threading.Lock()
        self.current_model_id = None
        self.llm = None
        self.model_queues = {
            model_id: queue.Queue(),
            checker_model_id: queue.Queue()
        }
        self.model_configurations = {
            model_id: EngineArgs(
                model=model_id,
                dtype="float16",
                gpu_memory_utilization=0.85,
                tensor_parallel_size=1,  
                max_model_len=20480,
                trust_remote_code=True,
                device="cuda:0",
                enforce_eager=True,
                limit_mm_per_prompt={"image": 1},
            ),
            checker_model_id: EngineArgs(
                model=checker_model_id,
                dtype="float16",
                gpu_memory_utilization=0.85,
                tensor_parallel_size=1,  
                max_model_len=20480,
                trust_remote_code=True,
                device="cuda:0",
                enforce_eager=True,
                limit_mm_per_prompt={"image": 1},
            )
        }
        # Start processing thread
        self.thread = threading.Thread(target=self._process_requests, daemon=True)
        self.thread.start()
    
    def _load_model(self, model_id):
        """Load the specified model"""
        if self.current_model_id == model_id and self.llm is not None:
            return  # If the current model is already the requested model, do nothing
        
        # Unload current model
        if self.llm is not None:
            self.llm = None
        print(f"Loading model: {model_id}")
        # Load new model
        engine_args = self.model_configurations[model_id]
        self.llm = LLM(**vars(engine_args))
        self.current_model_id = model_id
    
    def _process_requests(self):
        """Thread for processing model requests"""
        while True:
            # Check main model queue
            try:
                if not self.model_queues[model_id].empty():
                    request = self.model_queues[model_id].get()
                    with self.lock:
                        self._load_model(model_id)
                        request()
                    continue
            except Exception as e:
                print(f"Error processing main model request: {e}")
            
            # Check checker model queue
            try:
                if not self.model_queues[checker_model_id].empty():
                    request = self.model_queues[checker_model_id].get()
                    with self.lock:
                        self._load_model(checker_model_id)
                        request()
                    continue
            except Exception as e:
                print(f"Error processing checker model request: {e}")
            
            # If both queues are empty, sleep for a while
            time.sleep(0.1)
    
    def execute(self, model_id, execution_function):
        """Add execution request to the queue of the corresponding model"""
        future = threading.Event()
        result = [None]
        exception = [None]
        
        def wrapped_execution():
            try:
                result[0] = execution_function(self.llm)
            except Exception as e:
                exception[0] = e
            finally:
                future.set()
        
        self.model_queues[model_id].put(wrapped_execution)
        future.wait()  # Wait for execution to complete
        
        if exception[0] is not None:
            raise exception[0]
        
        return result[0]

# Create model manager
model_manager = ModelManager()

# Data structures for batch requests
@dataclass
class VLMRequest:
    image_path: str
    prompt: str
    sample_id: str
    edit_attempt: int
    callback: callable
    checker_feedback: str = None  # Added field for checker feedback
    restart_attempt: int = 0  # New field to track restart attempts

@dataclass
class CheckerRequest:
    image_path: str
    prompt: str
    sample_id: str
    edit_attempt: int
    callback: callable
    restart_attempt: int = 0  # New field to track restart attempts

@dataclass
class EditRequest:
    image_path: str
    edit_prompt: str
    sample_id: str
    edit_attempt: int
    callback: callable
    restart_attempt: int = 0  # New field to track restart attempts

# Create batch queues for VLM and image editing
vlm_queue = queue.Queue()
checker_queue = queue.Queue() 
edit_queue = queue.Queue()
results_cache = {}  # Cache for results

# Image processing status tracking
image_processing = {}
processing_lock = threading.Lock()

# Function to get an available FluxPipeline
def get_available_pipe():
    while True:
        for idx, lock in enumerate(pipe_locks):
            if lock.acquire(blocking=False):
                return idx, pipe_list[idx], lock
        time.sleep(0.1)  # Wait a bit before retrying

# RF inversion function using an available pipe
def rf_inverse(path, prompt):
    idx, pipe, lock = get_available_pipe()
    try:
        # Load the image
        if isinstance(path, str):
            if not os.path.exists(path):
                raise "Path not found!"
            image = Image.open(path)
        else:
            image = path  # Assume path is already a PIL Image

        inverted_latents, image_latents, latent_image_ids = pipe.invert(
            image=image, 
            num_inversion_steps=50,
            gamma=0.7  # Increased from 0.4 to better preserve details
        )

        # prompt+=", watercolor"

        # Higher resolution settings
        edited_image = pipe(
            prompt=prompt,
            inverted_latents=inverted_latents,
            image_latents=image_latents,
            latent_image_ids=latent_image_ids,
            start_timestep=0,
            stop_timestep=10/28,  # Reduced from 14/28 to maintain more original details
            num_inference_steps=50,  # Increased for more detailed results
            eta=0.7,  # Reduced from 0.7 to decrease noise
            guidance_scale=10,  # Increased from 5.0 to improve adherence to the prompt
        ).images[0]
        
        # Ensure output is high quality
        edited_image = edited_image.resize((512, 512), resample=Image.LANCZOS)

        return edited_image
    except Exception:
        print(f"Path:{path}")
        traceback.print_exc()
    finally:
        lock.release()

# Function to process VLM batch requests
def process_vlm_batch(requests: List[VLMRequest]):
    if not requests:
        return
    
    # Prepare batch inputs
    batch_inputs = []
    
    for req in requests:
        image_path = req.image_path
        image = Image.open(image_path)
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        eval_size = (224, 224)
        image_for_eval = image.resize(eval_size)
        
        # Format the VLM prompt with checker feedback if available
        base_query = f"Please first analyze how many descriptions this image satisfies. Then, please provide a prompt to edit the image in order to satisfy all the spatial relationships not met, and put the prompt in \\boxed{{}}. e.g., \\boxed{{smiling face, long hair}}. The descriptions are:\n-----\n{req.prompt}\n-----\n"
        
        # Add checker feedback if available
        if req.checker_feedback:
            if "<think>" in req.checker_feedback:
                req.checker_feedback = req.checker_feedback.rsplit("<think>", 1)[-1].split("</think>")[0].strip()
            query = base_query + f"Previous checker analysis:\n-----\n{req.checker_feedback}\n-----\nPlease refer to this checker analysis to better understand which requirements are NOT met."
        else:
            query = base_query + "Please analyze one by one."
        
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
        
        # 记录VLM输入
        log_attempt(
            attempt_type="vlm",
            attempt_num=req.edit_attempt,
            restart_num=req.restart_attempt,
            input_data=query,
            image_path=image_path
        )
        
        # Prepare input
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
    
    def execute_batch(llm):
        outputs = llm.generate(batch_inputs, sampling_params)
        return outputs
    
    # 使用模型管理器执行批处理
    outputs = model_manager.execute(model_id, execute_batch)
    
    # Process results
    for i, req in enumerate(requests):
        try:
            response_text = outputs[i].outputs[0].text
            print(f"Sample ID: {req.sample_id}, Edit attempt: {req.edit_attempt}, Restart attempt: {req.restart_attempt}")
            print(f"VLM Response: {response_text}")
            
            # 记录VLM输出
            log_attempt(
                attempt_type="vlm",
                attempt_num=req.edit_attempt,
                restart_num=req.restart_attempt,
                output_data=response_text
            )
            
            # Extract editing prompt from boxed{}
            edit_prompt = None
            if "boxed{" in response_text:
                content_inside_boxed = response_text.rsplit("boxed{", 1)[-1].split("}")[0].strip()
                edit_prompt = content_inside_boxed
            elif "\\boxed{" in response_text:
                content_inside_boxed = response_text.rsplit("\\boxed{", 1)[-1].split("}")[0].strip()
                edit_prompt = content_inside_boxed
            
            # Call the callback with the result
            req.callback(edit_prompt)
            
        except Exception as e:
            print(f"Error processing VLM result for sample {req.sample_id}: {e}")
            
            # 记录错误
            log_attempt(
                attempt_type="vlm_error",
                attempt_num=req.edit_attempt,
                restart_num=req.restart_attempt,
                output_data=str(e),
                success=False
            )
            
            req.callback(None)  # Return None on error

# Function to process checker batch requests
def process_checker_batch(requests: List[CheckerRequest]):
    if not requests:
        return
    
    # Prepare batch inputs
    batch_inputs = []
    
    for req in requests:
        image_path = req.image_path
        image = Image.open(image_path)
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        eval_size = (224, 224)
        image_for_eval = image.resize(eval_size)
        
        prompt_parts = req.prompt.split('; ')
        prompt_parts = prompt_parts[:-1]  
        new_prompt = '; '.join(prompt_parts) 
        length = len(prompt_parts)
        
        # Format the checker prompt
        query = f"How many of the following {length} descriptions does this image satisfy?\n-----\n{new_prompt}\n-----\nPlease analyze step by step, and finally give the number of satisfied descriptions, ranging from 0 to {length}, in \\boxed{{}} format."
        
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
        
        # 记录Checker输入
        log_attempt(
            attempt_type="checker",
            attempt_num=req.edit_attempt,
            restart_num=req.restart_attempt,
            input_data=query,
            image_path=image_path
        )
        
        # Prepare input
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
    
    def execute_batch(llm):
        outputs = llm.generate(batch_inputs, sampling_params)
        return outputs
    
    # 使用模型管理器执行批处理，这次使用checker模型
    outputs = model_manager.execute(checker_model_id, execute_batch)
    
    # Process results
    for i, req in enumerate(requests):
        try:
            response_text = outputs[i].outputs[0].text
            print(f"[Checker] Sample ID: {req.sample_id}, Edit attempt: {req.edit_attempt}, Restart attempt: {req.restart_attempt}")
            print(f"[Checker] VLM Response: {response_text}")
            
            # 记录Checker输出
            log_attempt(
                attempt_type="checker",
                attempt_num=req.edit_attempt,
                restart_num=req.restart_attempt,
                output_data=response_text
            )
            
            content_inside_boxed = None
            if "boxed{" in response_text:
                content_inside_boxed = response_text.rsplit("boxed{", 1)[-1].split("}")[0].strip()
            elif "\\boxed{" in response_text:
                content_inside_boxed = response_text.rsplit("\\boxed{", 1)[-1].split("}")[0].strip()
            
            # Check if all requirements are met
            requirements_met = False
            prompt_parts = req.prompt.split('; ')
            prompt_parts = prompt_parts[:-1]
            length = len(prompt_parts)
            
            try:
                if content_inside_boxed and content_inside_boxed.isdigit():
                    # If the number of satisfied descriptions equals the total number
                    # of descriptions, then all requirements are met
                    if int(content_inside_boxed) == length:
                        requirements_met = True
            except:
                pass
            
            # 记录检查结果
            log_attempt(
                attempt_type="checker_result",
                attempt_num=req.edit_attempt,
                restart_num=req.restart_attempt,
                output_data={"requirements_met": requirements_met, "satisfied_count": content_inside_boxed, "total_count": length},
                success=requirements_met
            )
                
            # Call the callback with both the requirements_met status and the full response text
            req.callback(requirements_met, response_text)
            
        except Exception as e:
            print(f"Error processing checker VLM result for sample {req.sample_id}: {e}")
            
            # 记录错误
            log_attempt(
                attempt_type="checker_error",
                attempt_num=req.edit_attempt,
                restart_num=req.restart_attempt,
                output_data=str(e),
                success=False
            )
            
            req.callback(False, None)  # Assume requirements not met on error

# VLM batch processor thread
def vlm_batch_processor():
    current_batch = []
    
    while True:
        try:
            # Try to get a new request, wait at most 0.1 seconds
            ok = 0
            try:
                request = vlm_queue.get(timeout=0.1)
                current_batch.append(request)
            except queue.Empty:
                ok = 1
            
            # Process current batch if it's not empty
            if current_batch and ok == 1:
                print(f"Processing VLM batch of {len(current_batch)} requests")
                process_vlm_batch(current_batch)
                current_batch = []
                
        except Exception as e:
            print(f"Error in VLM batch processor: {e}")
            # Try to process current batch requests on error
            for req in current_batch:
                try:
                    req.callback(None)  # Return default value
                except:
                    pass
            current_batch = []

# Checker batch processor thread
def checker_batch_processor():
    current_batch = []
    
    while True:
        try:
            # Try to get a new request, wait at most 0.1 seconds
            ok = 0
            try:
                request = checker_queue.get(timeout=0.1)
                current_batch.append(request)
            except queue.Empty:
                ok = 1
            
            # Process current batch if it's not empty
            if current_batch and ok == 1:
                print(f"Processing Checker batch of {len(current_batch)} requests")
                process_checker_batch(current_batch)
                current_batch = []
                
        except Exception as e:
            print(f"Error in Checker batch processor: {e}")
            # Try to process current batch requests on error
            for req in current_batch:
                try:
                    req.callback(False, None)  # Return default values
                except:
                    pass
            current_batch = []

# Function to process image edit requests
def process_edit_request(req: EditRequest):
    max_retries = 3
    for attempt in range(max_retries):
        try:
            # Extract image path and edit prompt
            image_path = req.image_path
            edit_prompt = req.edit_prompt

            print(f"Editing image {req.sample_id}, attempt {req.edit_attempt} with prompt: {edit_prompt}, try {attempt+1}/{max_retries}, restart attempt: {req.restart_attempt}")
            
            # 记录编辑尝试
            log_attempt(
                attempt_type="edit",
                attempt_num=req.edit_attempt,
                restart_num=req.restart_attempt,
                input_data={"edit_prompt": edit_prompt, "retry_num": attempt+1},
                image_path=image_path
            )

            # Perform RF inversion to edit the image
            edited_image = rf_inverse(image_path, edit_prompt)

            # Save the edited image temporarily
            os.makedirs(TEMP_DIR, exist_ok=True)
            temp_path = os.path.join(TEMP_DIR, f"{req.sample_id}_{req.edit_attempt}_restart{req.restart_attempt}.png")
            edited_image.save(temp_path)
            
            # 记录编辑结果
            log_attempt(
                attempt_type="edit_result",
                attempt_num=req.edit_attempt,
                restart_num=req.restart_attempt,
                image_path=temp_path,
                success=True
            )

            # Call the callback with the path to the edited image
            req.callback(temp_path)
            return
        except Exception as e:
            print(f"Error editing image {req.sample_id} on attempt {attempt+1}: {e}")
            
            # 记录编辑失败
            log_attempt(
                attempt_type="edit_error",
                attempt_num=req.edit_attempt,
                restart_num=req.restart_attempt,
                output_data=str(e),
                success=False
            )
            
            if attempt == max_retries - 1:
                req.callback(None)  # Return None on final failure

# Image edit processor thread
def edit_processor():
    while True:
        try:
            # Get an edit request from the queue
            req = edit_queue.get()
            
            # Process the edit request
            process_edit_request(req)
            
        except Exception as e:
            print(f"Error in edit processor: {e}")
            # Try to return an error for the current request
            if 'req' in locals():
                try:
                    req.callback(None)
                except:
                    pass

# Function to continue processing an image after VLM evaluation
def continue_processing(sample_id, prompt, image_path, edit_attempt, edit_prompt, checker_feedback=None, restart_attempt=0):
    try:
        # If no edit is needed or we've reached max attempts, check with the checker first
        if edit_prompt is None or edit_prompt == "":
            # Run the checker to verify all requirements are met
            def on_checker_complete(requirements_met, checker_response):
                if requirements_met:
                    # All requirements are met, save the image and finish
                    output_path = os.path.join(OUTPUT_DIR, f"{sample_id}.png")
                    shutil.copy(image_path, output_path)
                    
                    # 记录最终结果
                    log_attempt(
                        attempt_type="final_result",
                        attempt_num=edit_attempt,
                        restart_num=restart_attempt,
                        image_path=output_path,
                        output_data={"status": "success", "message": f"Image processed successfully after {edit_attempt+1} attempts (all requirements met)"},
                        success=True
                    )
                    
                    # Clean up temporary files
                    if image_path.startswith(os.path.join(TEMP_DIR, "")):
                        os.remove(image_path)
                    
                    # Mark this image as done
                    with processing_lock:
                        image_processing[sample_id] = "done"
                        
                    print(f"Image {sample_id} processed successfully after {edit_attempt+1} attempts (all requirements met), restart attempt: {restart_attempt}.")
                else:
                    # Requirements not met, try again with VLM if we haven't reached max attempts
                    if edit_attempt >= MAX_EDIT_ATTEMPTS - 1:
                        # We're at max edit attempts, check if we can restart from original
                        if restart_attempt < MAX_RESTART_ATTEMPTS:
                            # Restart from the original image with increased restart_attempt counter
                            new_restart_attempt = restart_attempt + 1
                            print(f"Reached maximum edit attempts for image {sample_id}. Restarting from original image (restart attempt {new_restart_attempt}/{MAX_RESTART_ATTEMPTS})")
                            
                            # 记录重启
                            log_attempt(
                                attempt_type="restart",
                                attempt_num=edit_attempt,
                                restart_num=new_restart_attempt,
                                output_data={"status": "restart", "message": f"Reached maximum edit attempts. Restarting from original image."}
                            )
                            
                            # Get original image path
                            original_image_path = original_images.get(sample_id)
                            
                            # If we have an original image, restart the editing process
                            if original_image_path and os.path.exists(original_image_path):
                                # Get a new edit prompt from VLM for the original image
                                def on_restart_vlm_complete(new_edit_prompt):
                                    # Continue processing with the original image and new edit prompt
                                    continue_processing(sample_id, prompt, original_image_path, 0, new_edit_prompt, checker_response, new_restart_attempt)
                                
                                # Clean up the current temporary file
                                if image_path.startswith(os.path.join(TEMP_DIR, "")):
                                    os.remove(image_path)
                                
                                # Submit VLM request for the original image
                                vlm_req = VLMRequest(
                                    image_path=original_image_path,
                                    prompt=prompt,
                                    sample_id=sample_id,
                                    edit_attempt=0,
                                    callback=on_restart_vlm_complete,
                                    checker_feedback=checker_response,
                                    restart_attempt=new_restart_attempt
                                )
                                vlm_queue.put(vlm_req)
                                return
                        
                        # If we're out of restart attempts or don't have the original image, save the original and finish
                        original_image_path = original_images.get(sample_id)
                        if original_image_path and os.path.exists(original_image_path) and restart_attempt >= MAX_RESTART_ATTEMPTS:
                            print(f"Image {sample_id} reached maximum restart attempts. Saving original image.")
                            output_path = os.path.join(OUTPUT_DIR, f"{sample_id}.png")
                            shutil.copy(original_image_path, output_path)
                            
                            # 记录最终结果
                            log_attempt(
                                attempt_type="final_result",
                                attempt_num=edit_attempt,
                                restart_num=restart_attempt,
                                image_path=output_path,
                                output_data={"status": "failure", "message": "Reached maximum restart attempts. Saving original image."},
                                success=False
                            )
                        else:
                            # Fallback if we don't have the original image for some reason
                            print(f"Image {sample_id} reached maximum edit attempts. No original image found. Saving current image.")
                            output_path = os.path.join(OUTPUT_DIR, f"{sample_id}.png")
                            shutil.copy(image_path, output_path)
                            
                            # 记录最终结果
                            log_attempt(
                                attempt_type="final_result",
                                attempt_num=edit_attempt,
                                restart_num=restart_attempt,
                                image_path=output_path,
                                output_data={"status": "failure", "message": "Reached maximum edit attempts. No original image found. Saving current image."},
                                success=False
                            )
                        
                        # Clean up temporary files
                        if image_path.startswith(os.path.join(TEMP_DIR, "")):
                            os.remove(image_path)
                        
                        # Mark this image as done
                        with processing_lock:
                            image_processing[sample_id] = "done"
                    else:
                        # Get a new edit prompt from VLM
                        def on_vlm_complete(new_edit_prompt):
                            # Continue processing with the current image and new edit prompt
                            continue_processing(sample_id, prompt, image_path, edit_attempt, new_edit_prompt, checker_response, restart_attempt)
                        
                        # Submit VLM request for the current image with checker feedback
                        vlm_req = VLMRequest(
                            image_path=image_path,
                            prompt=prompt,
                            sample_id=sample_id,
                            edit_attempt=edit_attempt,
                            callback=on_vlm_complete,
                            checker_feedback=checker_response,
                            restart_attempt=restart_attempt
                        )
                        vlm_queue.put(vlm_req)
            
            # Submit checker request for the current image
            checker_req = CheckerRequest(
                image_path=image_path,
                prompt=prompt,
                sample_id=sample_id,
                edit_attempt=edit_attempt,
                callback=on_checker_complete,
                restart_attempt=restart_attempt
            )
            checker_queue.put(checker_req)
            
            return
        
        # Increment edit attempt counter
        edit_attempt += 1
        
        # If we're at the max attempts, check if we can restart
        if edit_attempt >= MAX_EDIT_ATTEMPTS:
            # Handle this later in the checker callback
            def on_checker_complete(requirements_met, checker_response):
                if requirements_met:
                    # All requirements are met, save the image and finish
                    output_path = os.path.join(OUTPUT_DIR, f"{sample_id}.png")
                    shutil.copy(image_path, output_path)
                    
                    # 记录最终结果
                    log_attempt(
                        attempt_type="final_result",
                        attempt_num=edit_attempt,
                        restart_num=restart_attempt,
                        image_path=output_path,
                        output_data={"status": "success", "message": f"Image processed successfully after max edit attempts (all requirements met)"},
                        success=True
                    )
                    
                    # Clean up temporary files
                    if image_path.startswith(os.path.join(TEMP_DIR, "")):
                        os.remove(image_path)
                    
                    # Mark this image as done
                    with processing_lock:
                        image_processing[sample_id] = "done"
                        
                    print(f"Image {sample_id} processed successfully after max edit attempts (all requirements met), restart attempt: {restart_attempt}.")
                else:
                    # Requirements not met, check if we can restart
                    if restart_attempt < MAX_RESTART_ATTEMPTS:
                        # Restart from the original image with increased restart_attempt counter
                        new_restart_attempt = restart_attempt + 1
                        print(f"Reached maximum edit attempts for image {sample_id}. Restarting from original image (restart attempt {new_restart_attempt}/{MAX_RESTART_ATTEMPTS})")
                        
                        # 记录重启
                        log_attempt(
                            attempt_type="restart",
                            attempt_num=edit_attempt,
                            restart_num=new_restart_attempt,
                            output_data={"status": "restart", "message": f"Reached maximum edit attempts. Restarting from original image."}
                        )
                        
                        # Get original image path
                        original_image_path = original_images.get(sample_id)
                        
                        # If we have an original image, restart the editing process
                        if original_image_path and os.path.exists(original_image_path):
                            # Get a new edit prompt from VLM for the original image
                            def on_restart_vlm_complete(new_edit_prompt):
                                # Continue processing with the original image and new edit prompt
                                continue_processing(sample_id, prompt, original_image_path, 0, new_edit_prompt, checker_response, new_restart_attempt)
                            
                            # Clean up the current temporary file
                            if image_path.startswith(os.path.join(TEMP_DIR, "")):
                                os.remove(image_path)
                            
                            # Submit VLM request for the original image
                            vlm_req = VLMRequest(
                                image_path=original_image_path,
                                prompt=prompt,
                                sample_id=sample_id,
                                edit_attempt=0,
                                callback=on_restart_vlm_complete,
                                checker_feedback=checker_response,
                                restart_attempt=new_restart_attempt
                            )
                            vlm_queue.put(vlm_req)
                            return
                    
                    # If we're out of restart attempts or don't have the original image, save the original and finish
                    original_image_path = original_images.get(sample_id)
                    if original_image_path and os.path.exists(original_image_path) and restart_attempt >= MAX_RESTART_ATTEMPTS:
                        print(f"Image {sample_id} reached maximum restart attempts. Saving original image.")
                        output_path = os.path.join(OUTPUT_DIR, f"{sample_id}.png")
                        shutil.copy(original_image_path, output_path)
                        
                        # 记录最终结果
                        log_attempt(
                            attempt_type="final_result",
                            attempt_num=edit_attempt,
                            restart_num=restart_attempt,
                            image_path=output_path,
                            output_data={"status": "failure", "message": "Reached maximum restart attempts. Saving original image."},
                            success=False
                        )
                    else:
                        # Fallback if we don't have the original image for some reason
                        print(f"Image {sample_id} reached maximum edit attempts. No original image found. Saving current image.")
                        output_path = os.path.join(OUTPUT_DIR, f"{sample_id}.png")
                        shutil.copy(image_path, output_path)
                        
                        # 记录最终结果
                        log_attempt(
                            attempt_type="final_result",
                            attempt_num=edit_attempt,
                            restart_num=restart_attempt,
                            image_path=output_path,
                            output_data={"status": "failure", "message": "Reached maximum edit attempts. No original image found. Saving current image."},
                            success=False
                        )
                    
                    # Clean up temporary files
                    if image_path.startswith(os.path.join(TEMP_DIR, "")):
                        os.remove(image_path)
                    
                    # Mark this image as done
                    with processing_lock:
                        image_processing[sample_id] = "done"
            
            # Submit checker request for the current image
            checker_req = CheckerRequest(
                image_path=image_path,
                prompt=prompt,
                sample_id=sample_id,
                edit_attempt=edit_attempt-1,  # Keep the original edit_attempt for logging
                callback=on_checker_complete,
                restart_attempt=restart_attempt
            )
            checker_queue.put(checker_req)
            return
        
        # Create callback for edit result
        def on_edit_complete(edited_image_path):
            if edited_image_path is None:
                # Edit failed
                if restart_attempt < MAX_RESTART_ATTEMPTS:
                    # Try to restart from the original image
                    new_restart_attempt = restart_attempt + 1
                    print(f"Edit failed for image {sample_id}. Restarting from original image (restart attempt {new_restart_attempt}/{MAX_RESTART_ATTEMPTS})")
                    
                    # 记录编辑失败和重启
                    log_attempt(
                        attempt_type="edit_failure_restart",
                        attempt_num=edit_attempt,
                        restart_num=new_restart_attempt,
                        output_data={"status": "failure", "message": f"Edit failed. Restarting from original image."}
                    )
                    
                    # Get original image path
                    original_image_path = original_images.get(sample_id)
                    
                    # If we have an original image, restart the editing process
                    if original_image_path and os.path.exists(original_image_path):
                        # Get a new edit prompt from VLM for the original image
                        def on_restart_vlm_complete(new_edit_prompt):
                            # Continue processing with the original image and new edit prompt
                            continue_processing(sample_id, prompt, original_image_path, 0, new_edit_prompt, None, new_restart_attempt)
                        
                        # Clean up the current temporary file if it exists
                        if image_path.startswith(os.path.join(TEMP_DIR, "")):
                            try:
                                os.remove(image_path)
                            except:
                                pass
                        
                        # Submit VLM request for the original image
                        vlm_req = VLMRequest(
                            image_path=original_image_path,
                            prompt=prompt,
                            sample_id=sample_id,
                            edit_attempt=0,
                            callback=on_restart_vlm_complete,
                            restart_attempt=new_restart_attempt
                        )
                        vlm_queue.put(vlm_req)
                        return
                
                # If we can't restart or are out of restart attempts, save the original image and finish
                original_image_path = original_images.get(sample_id)
                if original_image_path and os.path.exists(original_image_path) and restart_attempt >= MAX_RESTART_ATTEMPTS:
                    print(f"Image {sample_id} edit failed and reached maximum restart attempts. Saving original image.")
                    output_path = os.path.join(OUTPUT_DIR, f"{sample_id}.png")
                    shutil.copy(original_image_path, output_path)
                    
                    # 记录最终结果
                    log_attempt(
                        attempt_type="final_result",
                        attempt_num=edit_attempt,
                        restart_num=restart_attempt,
                        image_path=output_path,
                        output_data={"status": "failure", "message": "Edit failed and reached maximum restart attempts. Saving original image."},
                        success=False
                    )
                else:
                    # Fallback if we don't have the original image for some reason
                    print(f"Image {sample_id} edit failed. No original image found or path doesn't exist.")
                    if image_path and os.path.exists(image_path):
                        output_path = os.path.join(OUTPUT_DIR, f"{sample_id}.png")
                        shutil.copy(image_path, output_path)
                        
                        # 记录最终结果
                        log_attempt(
                            attempt_type="final_result",
                            attempt_num=edit_attempt,
                            restart_num=restart_attempt,
                            image_path=output_path,
                            output_data={"status": "failure", "message": "Edit failed. No original image found. Saving current image."},
                            success=False
                        )
                    
                # Clean up temporary files
                if image_path and image_path.startswith(os.path.join(TEMP_DIR, "")) and os.path.exists(image_path):
                    try:
                        os.remove(image_path)
                    except:
                        pass
                
                # Mark this image as done
                with processing_lock:
                    image_processing[sample_id] = "done"
                    
                print(f"Image {sample_id} edit failed at attempt {edit_attempt}, restart attempt: {restart_attempt}.")
                return
            
            # Edit succeeded, check if all requirements are met
            def on_checker_complete(requirements_met, checker_response):
                # Clean up the previous temporary file
                if image_path.startswith(os.path.join(TEMP_DIR, "")):
                    try:
                        os.remove(image_path)
                    except:
                        pass
                    
                if requirements_met:
                    # All requirements are met, save the image and finish
                    output_path = os.path.join(OUTPUT_DIR, f"{sample_id}.png")
                    shutil.copy(edited_image_path, output_path)
                    
                    # 记录最终结果
                    log_attempt(
                        attempt_type="final_result",
                        attempt_num=edit_attempt,
                        restart_num=restart_attempt,
                        image_path=output_path,
                        output_data={"status": "success", "message": f"Image processed successfully after {edit_attempt} attempts (all requirements met)"},
                        success=True
                    )
                    
                    # Clean up temporary files
                    if edited_image_path.startswith(os.path.join(TEMP_DIR, "")):
                        os.remove(edited_image_path)
                    
                    # Mark this image as done
                    with processing_lock:
                        image_processing[sample_id] = "done"
                        
                    print(f"Image {sample_id} processed successfully after {edit_attempt} attempts (all requirements met), restart attempt: {restart_attempt}.")
                else:
                    # Requirements not met, get a new edit prompt from VLM
                    def on_vlm_complete(next_edit_prompt):
                        # Continue processing with the edited image and new edit prompt
                        continue_processing(sample_id, prompt, edited_image_path, edit_attempt, next_edit_prompt, checker_response, restart_attempt)
                    
                    # Submit VLM request for the edited image with checker feedback
                    vlm_req = VLMRequest(
                        image_path=edited_image_path,
                        prompt=prompt,
                        sample_id=sample_id,
                        edit_attempt=edit_attempt,
                        callback=on_vlm_complete,
                        checker_feedback=checker_response,
                        restart_attempt=restart_attempt
                    )
                    vlm_queue.put(vlm_req)
            
            # Submit checker request for the edited image
            checker_req = CheckerRequest(
                image_path=edited_image_path,
                prompt=prompt,
                sample_id=sample_id,
                edit_attempt=edit_attempt,
                callback=on_checker_complete,
                restart_attempt=restart_attempt
            )
            checker_queue.put(checker_req)
        
        # Submit edit request
        edit_req = EditRequest(
            image_path=image_path,
            edit_prompt=edit_prompt,
            sample_id=sample_id,
            edit_attempt=edit_attempt,
            callback=on_edit_complete,
            restart_attempt=restart_attempt
        )
        edit_queue.put(edit_req)
        
    except Exception as e:
        print(f"Error continuing processing for image {sample_id}: {e}")
        traceback.print_exc()
        
        # 记录错误
        log_attempt(
            attempt_type="processing_error",
            attempt_num=edit_attempt,
            restart_num=restart_attempt,
            output_data={"error": str(e), "traceback": traceback.format_exc()},
            success=False
        )
        
        # Save the original image on error
        try:
            original_image_path = original_images.get(sample_id)
            if original_image_path and os.path.exists(original_image_path):
                print(f"Error processing {sample_id}. Saving original image.")
                output_path = os.path.join(OUTPUT_DIR, f"{sample_id}.png")
                shutil.copy(original_image_path, output_path)
                
                # 记录最终结果
                log_attempt(
                    attempt_type="final_result",
                    attempt_num=edit_attempt,
                    restart_num=restart_attempt,
                    image_path=output_path,
                    output_data={"status": "error", "message": f"Error processing image. Saving original image."},
                    success=False
                )
            else:
                # Fallback to current image if original not available
                if image_path and os.path.exists(image_path):
                    output_path = os.path.join(OUTPUT_DIR, f"{sample_id}.png")
                    shutil.copy(image_path, output_path)
                    
                    # 记录最终结果
                    log_attempt(
                        attempt_type="final_result",
                        attempt_num=edit_attempt,
                        restart_num=restart_attempt,
                        image_path=output_path,
                        output_data={"status": "error", "message": f"Error processing image. No original image found. Saving current image."},
                        success=False
                    )
            
            # Clean up temporary files
            if image_path and image_path.startswith(os.path.join(TEMP_DIR, "")) and os.path.exists(image_path):
                os.remove(image_path)
            
            # Mark this image as done
            with processing_lock:
                image_processing[sample_id] = "done"
        except Exception as inner_e:
            print(f"Error in error handler for {sample_id}: {inner_e}")
            with processing_lock:
                image_processing[sample_id] = "error"

# Function to start processing an image
def start_image_processing(sample_id, prompt, gen_image_path):
    # Skip processing if the image has already been processed
    output_path = os.path.join(OUTPUT_DIR, f"{sample_id}.png")
    if os.path.exists(output_path):
        print(f"Image {sample_id} already processed, skipping.")
        with processing_lock:
            image_processing[sample_id] = "done"
        return
    try:
        # Mark this image as in progress
        with processing_lock:
            image_processing[sample_id] = "in_progress"
        
        # Store the original image path for potential restart
        original_images[sample_id] = gen_image_path
        
        # 记录起始状态
        log_attempt(
            attempt_type="start",
            attempt_num=0,
            restart_num=0,
            image_path=gen_image_path,
            input_data={"prompt": prompt}
        )
        
        # Create callback for checker to evaluate initial image
        def on_checker_complete(requirements_met, checker_response):
            if requirements_met:
                # All requirements are already met in the initial image
                output_path = os.path.join(OUTPUT_DIR, f"{sample_id}.png")
                shutil.copy(gen_image_path, output_path)
                
                # 记录最终结果
                log_attempt(
                    attempt_type="final_result",
                    attempt_num=0,
                    restart_num=0,
                    image_path=output_path,
                    output_data={"status": "success", "message": "Initial image already meets all requirements - no editing needed."},
                    success=True
                )
                
                # Mark this image as done
                with processing_lock:
                    image_processing[sample_id] = "done"
                    
                print(f"Initial image {sample_id} already meets all requirements - no editing needed.")
            else:
                # Need edits, create callback for VLM result
                def on_vlm_complete(edit_prompt):
                    continue_processing(sample_id, prompt, gen_image_path, 0, edit_prompt, checker_response, 0)
                
                # Create VLM request with checker feedback
                vlm_req = VLMRequest(
                    image_path=gen_image_path,
                    prompt=prompt,
                    sample_id=sample_id,
                    edit_attempt=0,
                    callback=on_vlm_complete,
                    checker_feedback=checker_response,
                    restart_attempt=0
                )
                
                # Submit VLM request
                vlm_queue.put(vlm_req)
        
        # First check if the initial image already meets all requirements
        checker_req = CheckerRequest(
            image_path=gen_image_path,
            prompt=prompt,
            sample_id=sample_id,
            edit_attempt=0,
            callback=on_checker_complete,
            restart_attempt=0
        )
        
        # Submit checker request
        checker_queue.put(checker_req)
        
    except Exception as e:
        print(f"Error starting processing for image {sample_id}: {e}")
        
        # 记录错误
        log_attempt(
            attempt_type="start_error",
            attempt_num=0,
            restart_num=0,
            output_data={"error": str(e)},
            success=False
        )
        
        with processing_lock:
            image_processing[sample_id] = "error"

# 主函数，只处理特定ID的图像
def process_specific_image():
    # 创建必要的目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(TEMP_DIR, exist_ok=True)
    
    # 启动批处理线程
    vlm_thread = threading.Thread(target=vlm_batch_processor, daemon=True)
    vlm_thread.start()
    
    # 启动检查器线程
    checker_thread = threading.Thread(target=checker_batch_processor, daemon=True)
    checker_thread.start()
    
    # 启动多个编辑处理线程
    edit_threads = []
    for _ in range(FLUX_PARALLEL_SIZE):
        thread = threading.Thread(target=edit_processor, daemon=True)
        thread.start()
        edit_threads.append(thread)
    
    # 获取特定ID图像的信息
    row = specific_sample.iloc[0]
    sample_id = str(row['sample_id'])
    prompt = row['prompt']
    gen_image_path = row['generated_image']
    
    print(f"Starting processing for image {sample_id}")
    start_image_processing(sample_id, prompt, gen_image_path)
    
    # 等待图像处理完成
    while True:
        with processing_lock:
            is_done = image_processing.get(sample_id) == "done" or image_processing.get(sample_id) == "error"
        
        if is_done:
            break
        
        time.sleep(1)
    
    print(f"Image {sample_id} processing completed.")
    
    # 清理临时目录
    try:
        shutil.rmtree(TEMP_DIR)
    except:
        pass
    
    # 打印日志文件位置
    print(f"Log file saved to: {log_file}")

# 入口点
if __name__ == '__main__':
    process_specific_image()