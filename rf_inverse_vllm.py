import torch
from diffusers import FluxPipeline
import requests
import PIL
from io import BytesIO
import os
from PIL import Image
from flask import Flask, request, jsonify
import threading
import time
import json
from transformers import AutoProcessor
from vllm import LLM, EngineArgs, SamplingParams
import queue
import uuid
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
import re
import pandas as pd
import socket, netifaces

def get_local_ips():
    ips = []
    hostname = socket.gethostname()
    try:
        for ip in socket.gethostbyname_ex(hostname)[2]:
            if ip.startswith("172."):
                ips.append(ip)
    except Exception:
        pass
    # Can also iterate through all network interfaces
    try:
        for iface in netifaces.interfaces():
            addrs = netifaces.ifaddresses(iface)
            if netifaces.AF_INET in addrs:
                for addr in addrs[netifaces.AF_INET]:
                    ip = addr.get('addr')
                    if ip and ip.startswith("172."):
                        ips.append(ip)
    except ImportError:
        pass
    return list(set(ips))


local_ips = get_local_ips()
print(f"Local IPs: {local_ips}")
# Save IPs to a file for other processes to read
ip_file_path = 'rf_inverse_ips.json'
with open(ip_file_path, 'w') as f:
    json.dump({"ips": local_ips}, f)
print(f"IPs saved to {ip_file_path}")


df = pd.read_csv('LAION-SG/flux_dataset/trainmeta.csv')

torch.manual_seed(42)

model_id = "models--ZTE-AIM--7B-Curr-ReFT/snapshots/677a41c37a3e1e01a4e684ae3c22419990fa8dec"
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=False)

FLUX_PARALLEL_SIZE = 3
pipe_list = []
for i in range(FLUX_PARALLEL_SIZE):
    pipe = FluxPipeline.from_pretrained(
        "black-forest-labs/FLUX___1-dev",
        torch_dtype=torch.float16,
        custom_pipeline="pipeline_flux_rf_inversion.py")
    pipe.to(f"cuda:{i+1}") 
    pipe_list.append(pipe)

# Lock mechanism for Flux
pipe_locks = [threading.Lock() for _ in range(FLUX_PARALLEL_SIZE)]

# Create a single vLLM instance, using tensor_parallel_size=2
# Configure vLLM engine parameters, use tensor_parallel
engine_args = EngineArgs(
    model=model_id,
    dtype="float16",
    gpu_memory_utilization=0.85,
    tensor_parallel_size=1,  
    max_model_len=4096,
    trust_remote_code=True,
    device="cuda:0",  
    enforce_eager=True,  # Increase compatibility
    # Add multimodal support configuration
    mm_processor_kwargs={
        "min_pixels": 28 * 28,
        "max_pixels": 1280 * 28 * 28,
    },
    limit_mm_per_prompt={"image": 1}
)

llm = LLM(**vars(engine_args))
llm_lock = threading.Lock()  # Control access to vLLM

# Data structure for batch processing requests
@dataclass
class BatchRequest:
    image: Image.Image
    original_prompt: str
    request_id: str
    callback: callable  # Callback function to return results

# Create batch queue and processing thread
batch_queue = queue.Queue()
results_cache = {}  # Cache for storing results

def get_available_pipe():
    while True:
        for idx, lock in enumerate(pipe_locks):
            if lock.acquire(blocking=False):
                return idx, pipe_list[idx], lock
        time.sleep(0.1)  # Wait a bit and retry

# Modify rf_inverse to use an available pipe
def rf_inverse(path, prompt):
    idx, pipe, lock = get_available_pipe()
    try:
        # Load the image
        if isinstance(path, str):
            image = Image.open(path)
        else:
            image = path  # Assume path is already a PIL Image

        inverted_latents, image_latents, latent_image_ids = pipe.invert(
            image=image, 
            num_inversion_steps=28, 
            gamma=0.5
        )

        edited_image = pipe(
            prompt=prompt,
            inverted_latents=inverted_latents,
            image_latents=image_latents,
            latent_image_ids=latent_image_ids,
            start_timestep=0,
            stop_timestep=7/28,
            num_inference_steps=28,
            eta=0.9,    
        ).images[0]

        return edited_image
    finally:
        lock.release()

# Batch evaluation function
def batch_eval(requests: List[BatchRequest]):
    if not requests:
        return
    
    # Prepare batch inputs
    batch_inputs = []
    eval_sizes = []
    
    for req in requests:
        image = req.image
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        eval_size = (224, 224)
        image_for_eval = image.resize(eval_size)
        eval_sizes.append(eval_size)
        
        prompt_parts = req.original_prompt.split('; ')
        prompt_parts = prompt_parts[:-1]  # Remove the first element
        new_prompt = '; '.join(prompt_parts)  # Join the remaining elements
        length = len(prompt_parts)

        query = f"How many of the following {length} descriptions does this image satisfy?\n-----\n{new_prompt}\n-----\nPlease analyze step by step, and finally give the number of satisfied descriptions, ranging from 0 to {length}, in \\boxed{{}} format."
        
        # Format the prompt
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
    
    # Batch generation
    with llm_lock:  # Lock to ensure single access
        outputs = llm.generate(batch_inputs, sampling_params)
    
    # Process results
    for i, req in enumerate(requests):
        try:
            response_text = outputs[i].outputs[0].text
            print(f"{response_text}")
            
            # Parse response to extract score
            try:
                # Try to find the last set of boxed{}
                if "boxed{" in response_text:
                    number_str = response_text.rsplit("boxed{", 1)[-1].split("}")[0]
                elif "<answer>" in response_text and "</answer>" in response_text:
                    answer_content = response_text.rsplit("<answer>", 1)[-1].split("</answer>")[0]
                    numbers = re.findall(r'\d+', answer_content)
                    if numbers:
                        number_str = numbers[-1]
                    else:
                        raise ValueError("No number found in <answer> tags.")
                else:
                    raise ValueError("No boxed{} or <answer> tags found in response.")
                number = int(number_str)
                
                prompt_parts = req.original_prompt.split('; ')
                length = len(prompt_parts) - 1  # Subtract the first element
                score = number / length
            except (IndexError, ValueError):
                print(f"Error parsing score from response: {response_text}")
                score = 0.0
                
            # Call callback to handle result
            req.callback(score)
            
        except Exception as e:
            print(f"Error processing result for request {req.request_id}: {e}")
            req.callback(0.0)  # Return default score on error

# Batch processing thread function
def batch_processor():
    current_batch = []
    
    while True:
        try:
            ok = 0
            try:
                request_item = batch_queue.get(timeout=0.1) # Renamed 'request' to 'request_item' to avoid conflict
                current_batch.append(request_item)
            except queue.Empty:
                ok = 1
            
            if ok and current_batch:  
                print(f"Processing batch of {len(current_batch)} requests")
                batch_eval(current_batch)
                current_batch = []
                
        except Exception as e:
            print(f"Error in batch processor: {e}")
            # Try to process requests in the current batch on error
            for req in current_batch:
                try:
                    req.callback(0.0)  # Return default score
                except:
                    pass
            current_batch = []

# Start batch processing thread
batch_thread = threading.Thread(target=batch_processor, daemon=True)
batch_thread.start()

# Create Flask application
app = Flask(__name__)
cache = {}  # Cache system

@app.route('/process', methods=['POST'])
def process_image():
    try:
        data = request.get_json()
        if not data or 'image_path' not in data or 'prompt' not in data or 'original_prompt' not in data:
            print(f"Missing image_path or prompt in request data: {data}")
            return jsonify({'error': 'Missing image_path or prompt'}), 400
        
        if data['prompt'] == "":
            matched_df = df[df['generated_image'] == data['image_path'][0]]
            if not matched_df.empty:
                print(f"Using cached score for image: {data['image_path'][0]}")
                return jsonify({'score': matched_df.iloc[0]['score']})
        
        # Check if the request has been processed before
        cache_key = f"{data['image_path'][0]}_{data['prompt']}"
        if cache_key in cache:
            while cache[cache_key] is None:
                time.sleep(0.1)
            print(f"Using cached result for {cache_key}")
            return jsonify({'score': cache[cache_key]})
        
        cache[cache_key] = None
        image_path = data['image_path'][0]
        prompt = data['prompt'].strip()
        original_prompt = data['original_prompt']
        
        # Process image
        if prompt == "" or prompt.lower() == "[]" or prompt == "{}":
            edited_image = Image.open(image_path)
        else:
            print(f"Processing image: {image_path}, Prompt: {prompt}")
            edited_image = rf_inverse(image_path, prompt)
        
        # Create result event and request ID
        result_ready = threading.Event()
        request_id = str(uuid.uuid4())
        
        # Create callback function
        def on_result(score):
            cache[cache_key] = score
            results_cache[request_id] = score
            result_ready.set()
        
        # Create batch request and add to queue
        batch_req = BatchRequest(
            image=edited_image,
            original_prompt=original_prompt,
            request_id=request_id,
            callback=on_result
        )
        
        # Add request to batch queue
        batch_queue.put(batch_req)
        
        # Wait for result
        result_ready.wait()
        
        # Get result
        score = results_cache.pop(request_id)
        
        print(f"Data: {data}, Score: {score}")
        return jsonify({'score': score})
    
    except Exception as e:
        print(f"Error processing request: {e}")
        return jsonify({'error': str(e)}), 500


# Example: Use batch interface for single test
def test_single_image():
    # Create result event and request ID
    result_ready = threading.Event()
    request_id = str(uuid.uuid4())
    
    # Define callback function
    def on_result(score):
        results_cache[request_id] = score
        result_ready.set()
        print(f"Score: {score}")
    
    # Process image
    image_path = "generated_images/749.png"
    original_prompt = "quartier_latin Size 43x33, watercolor, 2012 year.jpg; black post aligned along tall building; female person walking towards tall building; rectangular sign attached to tall building; circular sign attached to tall building; male person walking towards tall building; metal lamp hanging from tall building; striped canopy above tall building"
    
    # Perform RF inversion first
    edited_image = rf_inverse(image_path, "watercolor")
    
    # Create batch request and add to queue
    batch_req = BatchRequest(
        image=edited_image,
        original_prompt=original_prompt,
        request_id=request_id,
        callback=on_result
    )
    
    # Submit request and wait for result
    batch_queue.put(batch_req)
    result_ready.wait()
    
    return results_cache.pop(request_id)

# Call in main function
if __name__ == '__main__':
    # test_single_image()  # Uncomment to test a single image
    app.run(host='0.0.0.0', port=5000, threaded=True)