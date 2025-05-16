import torch
import torch.nn as nn
import torch.multiprocessing as mp
import torch.distributed as dist
from PIL import Image
import os
import time
import threading
from typing import List, Optional, Tuple, Dict, Any, Union
from config import Config
import numpy as np
import queue
import copy
import gc
import socket
from training.utils import broadcast_tensor, all_gather_object, barrier

# Set the tokenizers parallelism environment variable to avoid warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"

class RFInversionModel(nn.Module):
    """Wrapper for RF-inversion Flux pipeline for GRPO training"""
    
    def __init__(self, config, device):
        """
        Args:
            config: Configuration object
            device: Device to place the model on
        """
        super().__init__()
        self.config = config
        self.device = device
        self.lock = threading.Lock()
        self.is_distributed = config.DISTRIBUTED
        self.node_rank = config.NODE_RANK if self.is_distributed else 0
        
        # Initialize the Flux pipeline
        from diffusers import DiffusionPipeline
        
        print(f"Loading RF-inversion model on device {device}...")
        self.pipe = DiffusionPipeline.from_pretrained(
            config.FLUX_PATH,
            torch_dtype=config.DTYPE,
            custom_pipeline="../pipeline_flux_rf_inversion.py")
        self.pipe.to(self.device)
        
        # For KL divergence in GRPO, we need to identify the transformer parameters
        # In RF-inversion, we'll focus on the transformer model in the Flux pipeline
        self.transformer_params = list(self.pipe.transformer.parameters())
        print(f"Transformer parameters: {len(self.transformer_params)}")
        
        # Find all trainable parameters
        self.trainable_params = [p for p in self.transformer_params if p.requires_grad]
        
        # For logging
        num_params = sum(p.numel() for p in self.trainable_params)
        print(f"Total trainable parameters: {num_params:,}")
    
    def get_trainable_parameters(self):
        """Return all trainable parameters"""
        return self.trainable_params
    
    def rf_invert(self, image):
        """Perform RF-inversion to get latents for reuse in generation"""
        with self.lock:  # Use lock to prevent concurrent access to the pipeline
            inverted_latents, image_latents, latent_image_ids = self.pipe.invert(
                image=image, 
                num_inversion_steps=self.config.NUM_INVERSION_STEPS, 
                gamma=self.config.GAMMA
            )
            return {
                'inverted_latents': inverted_latents,
                'image_latents': image_latents,
                'latent_image_ids': latent_image_ids
            }
    
    def generate(self, 
                 prompt: str, 
                 inverted_latents: torch.Tensor, 
                 image_latents: torch.Tensor, 
                 latent_image_ids: torch.Tensor) -> Image.Image:
        """Generate an edited image using RF-inversion pipeline"""
        with self.lock:  # Use lock to prevent concurrent access to the pipeline
            # Use a unique seed for each generation to ensure diversity
            unique_seed = int(time.time() * 1000) % (2**32)
            
            result = self.pipe(
                prompt=prompt,
                inverted_latents=inverted_latents,
                image_latents=image_latents,
                latent_image_ids=latent_image_ids,
                start_timestep=self.config.START_TIMESTEP,
                stop_timestep=self.config.STOP_TIMESTEP,
                num_inference_steps=self.config.NUM_INFERENCE_STEPS,
                eta=self.config.ETA,
                guidance_scale=self.config.GUIDANCE_SCALE,
                generator=torch.Generator(device=self.device).manual_seed(unique_seed),
            )
            return result.images[0]  # Return first (and only) image
    
    def forward(self, 
                images: List[Image.Image], 
                prompts: List[str]) -> List[Image.Image]:
        """Forward pass for a batch of images and prompts"""
        results = []
        
        # Process each image-prompt pair
        for image, prompt in zip(images, prompts):
            # First invert the image to get latents
            latents_info = self.rf_invert(image)
            
            # Then generate the edited image
            edited_image = self.generate(
                prompt=prompt,
                inverted_latents=latents_info['inverted_latents'],
                image_latents=latents_info['image_latents'],
                latent_image_ids=latents_info['latent_image_ids']
            )
            
            results.append(edited_image)
        
        return results
    
    # Inside MultiNodeRFInversion class in flux_model.py

    def generate_samples(self, images, prompts, num_samples=1):
        """
        Generate multiple samples for each image-prompt pair in parallel
        
        This is the most efficient method as it fully utilizes multiple GPUs
        """
        batch_size = len(images)
        # Pre-allocate list for edited images
        all_edited_images = [[None for _ in range(num_samples)] for _ in range(batch_size)]
        all_latents_cpu = [None] * batch_size  # Store latents on CPU, pre-allocate
        
        # In distributed mode, coordinate work across nodes
        if self.is_distributed and dist.is_initialized():
            # Synchronize before starting work
            barrier()
            
            # Make sure all nodes have the same prompts
            # Broadcast prompts from rank 0 to ensure consistency
            if self.node_rank == 0:
                prompts_to_share = prompts
            else:
                prompts_to_share = None
            
            prompts_list = all_gather_object(prompts)
            prompts = prompts_list[0]  # Use prompts from node 0
            
            # Determine which images/prompts this node will process
            # Split the work evenly between nodes
            images_per_node = (batch_size + self.world_size - 1) // self.world_size
            start_idx = self.node_rank * images_per_node
            end_idx = min(start_idx + images_per_node, batch_size)
            
            local_images = images[start_idx:end_idx]
            local_prompts = prompts[start_idx:end_idx]
            local_batch_size = len(local_images)
            
            # Process only the local subset
            local_edited_images = [[None for _ in range(num_samples)] for _ in range(local_batch_size)]
            local_latents_cpu = [None] * local_batch_size
            
            # Step 1: Invert all images in parallel
            inversion_tasks = []
            for i, image in enumerate(local_images):
                task_id = self._get_next_task_id()
                self.task_queue.put((task_id, "invert", image))
                inversion_tasks.append({'original_index': i, 'task_id': task_id})
            
            # Collect inversion results
            for task_info in inversion_tasks:
                latents_on_cpu = self._wait_for_result(task_info['task_id'])
                local_latents_cpu[task_info['original_index']] = latents_on_cpu
            
            # Step 2: Generate all samples in parallel
            generation_tasks = []
            for i in range(local_batch_size):
                if local_latents_cpu[i] is None:
                    print(f"Warning: Latents for image index {i} are missing.")
                    continue
                for j in range(num_samples):
                    task_id = self._get_next_task_id()
                    self.task_queue.put((
                        task_id,
                        "generate",
                        (
                            local_prompts[i],
                            local_latents_cpu[i]['inverted_latents'],
                            local_latents_cpu[i]['image_latents'],
                            local_latents_cpu[i]['latent_image_ids']
                        )
                    ))
                    generation_tasks.append({'original_image_index': i, 'sample_index': j, 'task_id': task_id})
            
            # Collect generation results
            for task_info in generation_tasks:
                edited_image = self._wait_for_result(task_info['task_id'])
                local_edited_images[task_info['original_image_index']][task_info['sample_index']] = edited_image
            
            # Gather results from all nodes
            all_local_results = {
                'edited_images': local_edited_images,
                'latents': local_latents_cpu,
                'start_idx': start_idx,
                'end_idx': end_idx
            }
            
            # Share results across nodes
            gathered_results = all_gather_object(all_local_results)
            
            # Combine results from all nodes - FIXED: removed conditional 
            # that was preventing results from being shared across nodes
            for node_result in gathered_results:
                node_start = node_result['start_idx']
                node_end = node_result['end_idx']
                
                # Only process nodes that actually generated images
                if node_start < node_end:
                    for i in range(node_start, node_end):
                        local_i = i - node_start
                        all_edited_images[i] = node_result['edited_images'][local_i]
                        all_latents_cpu[i] = node_result['latents'][local_i]
            
            # Ensure all nodes have the complete results
            barrier()
            
            return {
                'edited_images': all_edited_images,
                'latents': all_latents_cpu
            }
                
        else:
            # Non-distributed mode - process all images locally
            # Step 1: Invert all images in parallel
            inversion_tasks = []
            for i, image in enumerate(images):
                task_id = self._get_next_task_id()
                self.task_queue.put((task_id, "invert", image))
                inversion_tasks.append({'original_index': i, 'task_id': task_id})
            
            # Collect inversion results
            for task_info in inversion_tasks:
                latents_on_cpu = self._wait_for_result(task_info['task_id'])
                all_latents_cpu[task_info['original_index']] = latents_on_cpu
            
            # Step 2: Generate all samples in parallel
            generation_tasks = []
            for i in range(batch_size):
                if all_latents_cpu[i] is None:
                    print(f"Warning: Latents for image index {i} are missing.")
                    continue
                for j in range(num_samples):
                    task_id = self._get_next_task_id()
                    self.task_queue.put((
                        task_id,
                        "generate",
                        (
                            prompts[i],
                            all_latents_cpu[i]['inverted_latents'],
                            all_latents_cpu[i]['image_latents'],
                            all_latents_cpu[i]['latent_image_ids']
                        )
                    ))
                    generation_tasks.append({'original_image_index': i, 'sample_index': j, 'task_id': task_id})
            
            # Collect generation results
            for task_info in generation_tasks:
                edited_image = self._wait_for_result(task_info['task_id'])
                all_edited_images[task_info['original_image_index']][task_info['sample_index']] = edited_image
            
            return {
                'edited_images': all_edited_images,
                'latents': all_latents_cpu
            }
    
    def get_log_probs(self, transformer_states, latent_image_ids):
        """
        Calculate log probabilities for KL divergence in GRPO
        
        For RF-inversion, we need to extract log probabilities from the transformer
        to calculate KL divergence between policy and reference models.
        
        Args:
            transformer_states: The latent states from the transformer
            latent_image_ids: The latent image IDs from the inversion process
            
        Returns:
            Tensor of log probabilities
        """
        # Make sure inputs are tensors and on the correct device
        if isinstance(transformer_states, torch.Tensor):
            states = transformer_states.to(self.device)
        else:
            raise ValueError("transformer_states must be a torch.Tensor")
        
        # Ensure latent_image_ids is a tensor
        if isinstance(latent_image_ids, torch.Tensor):
            image_ids = latent_image_ids.to(self.device)
        else:
            raise ValueError("latent_image_ids must be a torch.Tensor")
        
        with torch.no_grad():
            # Get the transformer logits for the image tokens
            # This assumes the transformer has a method to compute logits
            # from the latent states and image IDs
            logits = self.pipe.transformer(states, image_ids)
            
            # Compute log probabilities from logits
            log_probs = F.log_softmax(logits, dim=-1)
            
            # In GRPO, we're interested in the log probabilities of the chosen tokens
            # We need to extract these from the full distribution
            # This implementation assumes we have the chosen tokens
            
            # For a proper implementation, gather the log probabilities
            # of the actual tokens that were generated
            chosen_log_probs = torch.gather(
                log_probs,
                dim=-1,
                index=image_ids.unsqueeze(-1)
            ).squeeze(-1)
            
        return chosen_log_probs
    
    def save_checkpoint(self, path):
        """Save model checkpoint"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        state_dict = {
            'transformer': self.pipe.transformer.state_dict(),
        }
        torch.save(state_dict, path)
        print(f"Model checkpoint saved to {path}")
    
    def load_checkpoint(self, path):
        """Load model checkpoint"""
        if not os.path.exists(path):
            print(f"Checkpoint {path} does not exist, skipping loading")
            return
        
        state_dict = torch.load(path, map_location=self.device)
        self.pipe.transformer.load_state_dict(state_dict['transformer'])
        print(f"Model checkpoint loaded from {path}")


class MultiNodeWorkerProcess:
    """Worker process for multi-node RF-inversion"""
    
    def __init__(self, rank, config, task_queue, result_queue):
        """
        Initialize the worker process
        
        Args:
            rank: GPU rank within the node
            config: Configuration object
            task_queue: Queue for receiving tasks
            result_queue: Queue for sending results
        """
        self.rank = rank
        self.config = config
        self.task_queue = task_queue
        self.result_queue = result_queue
        self.device = f"cuda:{rank}"
        self.is_distributed = config.DISTRIBUTED
        self.node_rank = config.NODE_RANK if self.is_distributed else 0
        
        # Initialize model
        self.model = RFInversionModel(config, self.device)
        print(f"Worker initialized on {self.device}")
        
        # Start processing thread
        self.process_thread = threading.Thread(target=self._process_tasks, daemon=True)
        self.process_thread.start()
    
    def _process_tasks(self):
        """Process tasks from the queue"""
        while True:
            try:
                # Get task from queue
                task = self.task_queue.get()
                
                # Check for shutdown signal
                if task is None:
                    print(f"Worker {self.rank} shutting down")
                    break
                
                # Unpack task
                task_id, task_type, data = task
                
                if task_type == "invert":
                    # Perform inversion
                    image = data  # image is a PIL Image
                    latents_info = self.model.rf_invert(image)
                    # Move results to CPU before putting them in the result queue
                    result = {
                        'inverted_latents': latents_info['inverted_latents'].cpu(),
                        'image_latents': latents_info['image_latents'].cpu(),
                        'latent_image_ids': latents_info['latent_image_ids'].cpu()
                    }
                
                elif task_type == "generate":
                    # Generate image
                    prompt, inverted_latents_cpu, image_latents_cpu, latent_image_ids_cpu = data
                    
                    # Move latents to the current worker's device
                    inverted_latents = inverted_latents_cpu.to(self.device)
                    image_latents = image_latents_cpu.to(self.device)
                    latent_image_ids = latent_image_ids_cpu.to(self.device)
                    
                    edited_image = self.model.generate(
                        prompt=prompt,
                        inverted_latents=inverted_latents,
                        image_latents=image_latents,
                        latent_image_ids=latent_image_ids
                    )
                    result = edited_image  # PIL Image, effectively on CPU
                
                else:
                    print(f"Unknown task type: {task_type}")
                    continue
                
                # Send result back
                self.result_queue.put((task_id, result))
            
            except Exception as e:
                print(f"Error in worker {self.rank}: {e}")
                # Send error result if possible
                if 'task_id' in locals():  # Ensure task_id is defined
                    self.result_queue.put((task_id, f"ERROR: {str(e)}"))


class MultiNodeRFInversion:
    """
    Multi-node implementation of RF-inversion
    """
    
    def __init__(self, config):
        """
        Args:
            config: Configuration object
        """
        self.config = config
        self.is_distributed = config.DISTRIBUTED
        self.node_rank = config.NODE_RANK if self.is_distributed else 0
        self.world_size = config.WORLD_SIZE if self.is_distributed else 1
        
        # Determine available GPUs based on node rank
        if self.is_distributed:
            if self.node_rank == 0:
                self.available_gpus = config.NODE_0_DEVICES['rf_inversion']
            else:
                self.available_gpus = config.NODE_1_DEVICES['rf_inversion']
        else:
            self.available_gpus = config.RF_INVERSION_DEVICES
        
        self.num_gpus = len(self.available_gpus)
        
        if self.num_gpus == 0:
            raise ValueError("No GPUs specified for RF-inversion")
        
        print(f"Initializing MultiNodeRFInversion on node {self.node_rank} with GPUs: {self.available_gpus}")
        
        # Create task and result queues
        self.task_queue = queue.Queue()
        self.result_queue = queue.Queue()
        
        # Start worker processes
        self.workers = []
        for gpu_id in self.available_gpus:
            worker = MultiNodeWorkerProcess(
                rank=gpu_id,
                config=config,
                task_queue=self.task_queue,
                result_queue=self.result_queue
            )
            self.workers.append(worker)
        
        # Initialize task counter and result cache
        self.task_counter = 0
        self.results = {}
        
        # Start result collector thread
        self.collector_thread = threading.Thread(
            target=self._collect_results,
            daemon=True
        )
        self.collector_thread.start()
        
        print(f"MultiNodeRFInversion initialized with {self.num_gpus} GPUs on node {self.node_rank}")
    
    def _collect_results(self):
        """Background thread to collect results from workers"""
        while True:
            try:
                # Get result from queue
                task_id, result = self.result_queue.get()
                
                # Store result
                self.results[task_id] = result
            except Exception as e:
                print(f"Error in result collector: {e}")
                time.sleep(0.1)
    
    def _get_next_task_id(self):
        """Get the next task ID"""
        task_id = f"task_{self.task_counter}"
        self.task_counter += 1
        return task_id
    
    def _wait_for_result(self, task_id, timeout=None):
        """Wait for a specific task result"""
        start_time = time.time()
        while task_id not in self.results:
            time.sleep(0.01)
            if timeout and time.time() - start_time > timeout:
                raise TimeoutError(f"Timeout waiting for task {task_id}")
        
        # Get and remove result
        result = self.results.pop(task_id)
        
        # Check for error
        if isinstance(result, str) and result.startswith("ERROR:"):
            raise RuntimeError(result)
        
        return result
    
    def rf_invert(self, image):
        """Perform RF-inversion to get latents"""
        task_id = self._get_next_task_id()
        self.task_queue.put((task_id, "invert", image))
        return self._wait_for_result(task_id)
    
    def generate(self, prompt, inverted_latents, image_latents, latent_image_ids):
        """Generate an edited image"""
        task_id = self._get_next_task_id()
        self.task_queue.put((
            task_id, 
            "generate", 
            (prompt, inverted_latents, image_latents, latent_image_ids)
        ))
        return self._wait_for_result(task_id)
    
    def generate_samples(self, images, prompts, num_samples=1):
        """
        Generate multiple samples for each image-prompt pair in parallel
        
        This is the most efficient method as it fully utilizes multiple GPUs
        """
        batch_size = len(images)
        # Pre-allocate list for edited images
        all_edited_images = [[None for _ in range(num_samples)] for _ in range(batch_size)]
        all_latents_cpu = [None] * batch_size  # Store latents on CPU, pre-allocate
        
        # In distributed mode, coordinate work across nodes
        if self.is_distributed and dist.is_initialized():
            # Synchronize before starting work
            barrier()
            
            # Make sure all nodes have the same prompts
            # Broadcast prompts from rank 0 to ensure consistency
            if self.node_rank == 0:
                prompts_to_share = prompts
            else:
                prompts_to_share = None
            
            prompts_list = all_gather_object(prompts)
            prompts = prompts_list[0]  # Use prompts from node 0
            
            # Determine which images/prompts this node will process
            # Split the work evenly between nodes
            images_per_node = (batch_size + self.world_size - 1) // self.world_size
            start_idx = self.node_rank * images_per_node
            end_idx = min(start_idx + images_per_node, batch_size)
            
            local_images = images[start_idx:end_idx]
            local_prompts = prompts[start_idx:end_idx]
            local_batch_size = len(local_images)
            
            # Process only the local subset
            local_edited_images = [[None for _ in range(num_samples)] for _ in range(local_batch_size)]
            local_latents_cpu = [None] * local_batch_size
            
            # Step 1: Invert all images in parallel
            inversion_tasks = []
            for i, image in enumerate(local_images):
                task_id = self._get_next_task_id()
                self.task_queue.put((task_id, "invert", image))
                inversion_tasks.append({'original_index': i, 'task_id': task_id})
            
            # Collect inversion results
            for task_info in inversion_tasks:
                latents_on_cpu = self._wait_for_result(task_info['task_id'])
                local_latents_cpu[task_info['original_index']] = latents_on_cpu
            
            # Step 2: Generate all samples in parallel
            generation_tasks = []
            for i in range(local_batch_size):
                if local_latents_cpu[i] is None:
                    print(f"Warning: Latents for image index {i} are missing.")
                    continue
                for j in range(num_samples):
                    task_id = self._get_next_task_id()
                    self.task_queue.put((
                        task_id,
                        "generate",
                        (
                            local_prompts[i],
                            local_latents_cpu[i]['inverted_latents'],
                            local_latents_cpu[i]['image_latents'],
                            local_latents_cpu[i]['latent_image_ids']
                        )
                    ))
                    generation_tasks.append({'original_image_index': i, 'sample_index': j, 'task_id': task_id})
            
            # Collect generation results
            for task_info in generation_tasks:
                edited_image = self._wait_for_result(task_info['task_id'])
                local_edited_images[task_info['original_image_index']][task_info['sample_index']] = edited_image
            
            # Gather results from all nodes
            all_local_results = {
                'edited_images': local_edited_images,
                'latents': local_latents_cpu,
                'start_idx': start_idx,
                'end_idx': end_idx
            }
            
            # Share results across nodes
            gathered_results = all_gather_object(all_local_results)
            
            # Combine results from all nodes
            for node_result in gathered_results:
                if node_result['start_idx'] != node_result['end_idx']:
                    node_start = node_result['start_idx']
                    node_end = node_result['end_idx']
                    for i in range(node_start, node_end):
                        local_i = i - node_start
                        all_edited_images[i] = node_result['edited_images'][local_i]
                        all_latents_cpu[i] = node_result['latents'][local_i]
            
            # Ensure all nodes have the complete results
            barrier()
            
            return {
                'edited_images': all_edited_images,
                'latents': all_latents_cpu
            }
            
        else:
            # Non-distributed mode - process all images locally
            # Step 1: Invert all images in parallel
            inversion_tasks = []
            for i, image in enumerate(images):
                task_id = self._get_next_task_id()
                self.task_queue.put((task_id, "invert", image))
                inversion_tasks.append({'original_index': i, 'task_id': task_id})
            
            # Collect inversion results
            for task_info in inversion_tasks:
                latents_on_cpu = self._wait_for_result(task_info['task_id'])
                all_latents_cpu[task_info['original_index']] = latents_on_cpu
            
            # Step 2: Generate all samples in parallel
            generation_tasks = []
            for i in range(batch_size):
                if all_latents_cpu[i] is None:
                    print(f"Warning: Latents for image index {i} are missing.")
                    continue
                for j in range(num_samples):
                    task_id = self._get_next_task_id()
                    self.task_queue.put((
                        task_id,
                        "generate",
                        (
                            prompts[i],
                            all_latents_cpu[i]['inverted_latents'],
                            all_latents_cpu[i]['image_latents'],
                            all_latents_cpu[i]['latent_image_ids']
                        )
                    ))
                    generation_tasks.append({'original_image_index': i, 'sample_index': j, 'task_id': task_id})
            
            # Collect generation results
            for task_info in generation_tasks:
                edited_image = self._wait_for_result(task_info['task_id'])
                all_edited_images[task_info['original_image_index']][task_info['sample_index']] = edited_image
            
            return {
                'edited_images': all_edited_images,
                'latents': all_latents_cpu
            }
    
    def cleanup(self):
        """Clean up resources and terminate worker processes"""
        # Send shutdown signal to all workers
        for _ in range(len(self.workers)):
            self.task_queue.put(None)
        
        # Wait for workers to terminate
        for worker in self.workers:
            if hasattr(worker, 'process') and worker.process.is_alive():
                worker.process.join(timeout=5)
                if worker.process.is_alive():
                    worker.process.terminate()