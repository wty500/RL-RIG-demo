import torch
import torch.distributed as dist
import os
import random
import numpy as np
import matplotlib.pyplot as plt
import json
from PIL import Image
import time
import socket
import pickle
from typing import List, Dict, Any, Optional
import datetime

def set_seed(seed):
    """Set all random seeds for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    
    # Set deterministic behavior for CuDNN
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def setup_distributed(rank, world_size, master_addr='localhost', master_port='12345'):
    """Initialize distributed training"""
    if dist.is_initialized():
        print(f"Distributed process group already initialized. Rank: {dist.get_rank()}, World Size: {dist.get_world_size()}. Skipping re-initialization.")
        # Check if existing configuration is compatible with expected parameters
        if dist.get_rank() != rank or dist.get_world_size() != world_size:
            print(f"WARNING: Existing distributed configuration (Rank: {dist.get_rank()}, World: {dist.get_world_size()}) "
                  f"differs from expected (Rank: {rank}, World: {world_size}). This may lead to issues.")
        return
    
    # Set environment variables
    os.environ['MASTER_ADDR'] = master_addr
    os.environ['MASTER_PORT'] = master_port
    
    print(f"Initializing distributed process group: rank={rank}, world_size={world_size}")
    print(f"MASTER_ADDR={master_addr}, MASTER_PORT={master_port}")
    
    # Initialize process group
    dist.init_process_group(
        backend='nccl',
        init_method=f'tcp://{master_addr}:{master_port}',
        world_size=world_size,
        rank=rank,
        timeout=datetime.timedelta(seconds=600)  # 增加到 10 分钟
    )
    
    # Set device
    # OLD: torch.cuda.set_device(rank % torch.cuda.device_count())
    # NEW for ntasks-per-node=1 (where each rank is on a new node):
    torch.cuda.set_device(0)
    
    print(f"Distributed setup complete. Local rank: {rank % torch.cuda.device_count()}")
    
    # Log hostname and network info for debugging
    hostname = socket.gethostname()
    ip = socket.gethostbyname(hostname)
    print(f"Hostname: {hostname}, IP: {ip}")

def cleanup_distributed():
    """Clean up distributed training"""
    if dist.is_initialized():
        dist.destroy_process_group()

def save_metrics(metrics, output_dir):
    """Save training metrics to JSON"""
    os.makedirs(output_dir, exist_ok=True)
    metrics_path = os.path.join(output_dir, 'metrics.json')
    
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"Metrics saved to {metrics_path}")

def plot_metrics(metrics, output_dir):
    """Plot training metrics"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Plot loss
    if 'loss' in metrics and 'iteration' in metrics:
        plt.figure(figsize=(10, 6))
        plt.plot(metrics['iteration'], metrics['loss'])
        plt.xlabel('Iteration')
        plt.ylabel('Loss')
        plt.title('Training Loss')
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, 'loss.png'))
        plt.close()
    
    # Plot rewards
    if 'rewards' in metrics and 'iteration' in metrics:
        plt.figure(figsize=(10, 6))
        plt.plot(metrics['iteration'], metrics['rewards'])
        plt.xlabel('Iteration')
        plt.ylabel('Reward')
        plt.title('Average Reward')
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, 'rewards.png'))
        plt.close()
    
    # Plot KL divergence
    if 'kl_div' in metrics and 'iteration' in metrics:
        plt.figure(figsize=(10, 6))
        plt.plot(metrics['iteration'], metrics['kl_div'])
        plt.xlabel('Iteration')
        plt.ylabel('KL Divergence')
        plt.title('KL Divergence')
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, 'kl_div.png'))
        plt.close()
    
    print(f"Plots saved to {output_dir}")

def save_sample_images(images, prompts, output_dir, prefix='sample'):
    """Save sample images with their prompts"""
    os.makedirs(output_dir, exist_ok=True)
    
    for i, (image, prompt) in enumerate(zip(images, prompts)):
        # Save image
        image_path = os.path.join(output_dir, f"{prefix}_{i:03d}.png")
        image.save(image_path)
        
        # Save prompt
        prompt_path = os.path.join(output_dir, f"{prefix}_{i:03d}.txt")
        with open(prompt_path, 'w') as f:
            f.write(prompt)
    
    print(f"Saved {len(images)} sample images to {output_dir}")

class Timer:
    """Simple timer for measuring elapsed time"""
    
    def __init__(self):
        self.start_time = None
        self.end_time = None
    
    def start(self):
        """Start the timer"""
        self.start_time = time.time()
        return self
    
    def stop(self):
        """Stop the timer"""
        self.end_time = time.time()
        return self
    
    def elapsed(self):
        """Get elapsed time in seconds"""
        if self.start_time is None:
            return 0
        
        end_time = self.end_time or time.time()
        return end_time - self.start_time
    
    def __enter__(self):
        """Context manager entry"""
        self.start()
        return self
    
    def __exit__(self, *args):
        """Context manager exit"""
        self.stop()

def log_gpu_memory_usage():
    """Log GPU memory usage for all devices"""
    if not torch.cuda.is_available():
        print("CUDA is not available")
        return
    
    num_devices = torch.cuda.device_count()
    print(f"GPU memory usage for {num_devices} devices:")
    
    for i in range(num_devices):
        memory_allocated = torch.cuda.memory_allocated(i) / (1024 ** 3)  # GB
        memory_cached = torch.cuda.memory_reserved(i) / (1024 ** 3)  # GB
        print(f"  Device {i}: {memory_allocated:.2f} GB allocated, {memory_cached:.2f} GB cached")
        
def barrier():
    """Synchronize all processes if in distributed mode"""
    if dist.is_available() and dist.is_initialized():
        dist.barrier()

def broadcast_tensor(tensor, src_rank=0):
    """Broadcast tensor from source rank to all processes"""
    if dist.is_available() and dist.is_initialized():
        dist.broadcast(tensor, src=src_rank)
    return tensor

def all_reduce_tensor(tensor, op=dist.ReduceOp.SUM):
    """Perform all-reduce operation on tensor"""
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(tensor, op=op)
    return tensor

def all_gather_tensors(tensor):
    """Gather tensors from all processes"""
    if not dist.is_available() or not dist.is_initialized():
        return [tensor]
    
    world_size = dist.get_world_size()
    gathered_tensors = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered_tensors, tensor)
    return gathered_tensors

def all_gather_object(obj):
    """Gather objects from all processes using pickle serialization"""
    if not dist.is_available() or not dist.is_initialized():
        return [obj]
    
    world_size = dist.get_world_size()
    
    # Serialize object using pickle
    buffer = pickle.dumps(obj)
    storage = torch.ByteStorage.from_buffer(buffer)
    tensor = torch.ByteTensor(storage).to("cuda")
    
    # Get tensor size
    local_size = torch.tensor([tensor.numel()], device="cuda")
    size_list = [torch.tensor([0], device="cuda") for _ in range(world_size)]
    dist.all_gather(size_list, local_size)
    size_list = [size.item() for size in size_list]
    
    # Gather all tensors
    max_size = max(size_list)
    tensor_list = [torch.zeros(max_size, dtype=torch.uint8, device="cuda") for _ in range(world_size)]
    
    if tensor.numel() < max_size:
        padding = torch.zeros(max_size - tensor.numel(), dtype=torch.uint8, device="cuda")
        tensor = torch.cat([tensor, padding])
    
    dist.all_gather(tensor_list, tensor)
    
    # Deserialize objects
    gathered_objects = []
    for size, tensor in zip(size_list, tensor_list):
        buffer = tensor.cpu().numpy().tobytes()[:size]
        gathered_objects.append(pickle.loads(buffer))
    
    return gathered_objects