import os
import torch
import argparse

class Config:
    # Paths
    FLUX_PATH = "/home/bingxing2/home/scx7ky6/xxx/black-forest-labs/FLUX___1-dev"
    DATASET_PATH = "/home/bingxing2/home/scx7ky6/xxx/VLM-R1-main/dataset.jsonl"
    IMAGE_PATH = "/home/bingxing2/home/scx7ky6/xxx/"
    OUTPUT_DIR = "outputs"
    CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
    
    # GRPO hyperparameters
    NUM_ITERATIONS = 1000  # Total training iterations
    NUM_SAMPLES_PER_PROMPT = 16  # Number of edited images to generate per prompt
    LEARNING_RATE = 5e-6
    BETA = 0.1  # KL regularization coefficient
    EPSILON = 0.2  # PPO clipping parameter
    
    # RF-inversion parameters
    NUM_INVERSION_STEPS = 28
    GAMMA = 0.5  # RF-inversion gamma parameter
    START_TIMESTEP = 0
    STOP_TIMESTEP = 0.25
    NUM_INFERENCE_STEPS = 28
    ETA = 0.9
    
    # Guidance parameters for diversity
    GUIDANCE_SCALE = 7.5  # Higher values can increase diversity
    
    # Multi-node distributed training settings
    DISTRIBUTED = False
    NODE_RANK = 0  # Current node rank
    WORLD_SIZE = 8  # Total number of GPUs (4 GPUs x 2 nodes)
    NUM_NODES = 2  # Number of nodes
    GPUS_PER_NODE = 4  # GPUs per node
    MASTER_ADDR = 'localhost'  # Master node address
    MASTER_PORT = '12345'  # Master port
    
    # Device allocation for single-node setup
    VLLM_ACTOR_DEVICE = 0  # GPU for vLLM actor model (first node, first GPU)
    VLLM_REWARD_DEVICE = 0  # GPU for vLLM reward model (can be same as actor if memory allows)
    RF_INVERSION_DEVICES = [1, 2, 3]  # GPUs for RF-inversion (single node)
    TRAINING_DEVICE = 3  # GPU for training
    REFERENCE_DEVICE = 3  # GPU for reference model
    
    # Device allocation for multi-node setup
    # Node 0: Actor + Reward models
    # Node 1: RF-inversion + Training
    NODE_0_DEVICES = {
        'actor': 0,
        # 'reward': 1,
        'rf_inversion': [1, 2, 3]
    }
    
    NODE_1_DEVICES = {
        'reward': 0,
        'rf_inversion': [1],
        'training': 2,
        'reference': 3
    }
    
    # Other settings
    BATCH_SIZE = 4
    GRAD_ACCUMULATION_STEPS = 4
    SAVE_EVERY = 50  # Save checkpoint every N iterations
    LOG_EVERY = 10  # Log metrics every N iterations
    SEED = 42
    
    # Model settings
    DTYPE = torch.float16
    
    # VLM model paths
    VLM_ACTOR_PATH = "/home/bingxing2/home/scx7ky6/xxx/models/Qwen2.5-VL-7B-Instruct-rec-lora-force-merged"
    VLM_REWARD_PATH = "/home/bingxing2/home/scx7ky6/.cache/huggingface/hub/models--ZTE-AIM--7B-Curr-ReFT/snapshots/677a41c37a3e1e01a4e684ae3c22419990fa8dec"
    
    def __init__(self, args=None):
        """Update config with command line arguments"""
        if args:
            # Update distributed training settings
            self.DISTRIBUTED = args.multi_node
            if self.DISTRIBUTED:
                self.NODE_RANK = args.node_rank
                self.WORLD_SIZE = args.world_size
                self.MASTER_ADDR = args.master_addr
                self.MASTER_PORT = args.master_port
                
                # Set device allocation based on node rank
                if self.NODE_RANK == 0:
                    # Node 0: Actor + Reward models
                    self.VLLM_ACTOR_DEVICE = self.NODE_0_DEVICES['actor']
                    # self.VLLM_REWARD_DEVICE = self.NODE_0_DEVICES['reward'] 
                    self.RF_INVERSION_DEVICES = self.NODE_0_DEVICES['rf_inversion']
                    
                    # These will not be used on this node
                    self.TRAINING_DEVICE = None
                    self.REFERENCE_DEVICE = None
                else:
                    # Node 1: RF-inversion + Training
                    self.VLLM_REWARD_DEVICE = self.NODE_1_DEVICES['reward']
                
                    self.RF_INVERSION_DEVICES = self.NODE_1_DEVICES['rf_inversion']
                    self.TRAINING_DEVICE = self.NODE_1_DEVICES['training']
                    self.REFERENCE_DEVICE = self.NODE_1_DEVICES['reference']
                    
                    # These will not be used on this node
                    self.VLLM_ACTOR_DEVICE = None

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Train RF-inversion with GRPO")
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    
    # Distributed training arguments
    parser.add_argument('--multi_node', action='store_true', help='Enable multi-node distributed training')
    parser.add_argument('--node_rank', type=int, default=0, help='Node rank for distributed training')
    parser.add_argument('--world_size', type=int, default=8, help='Total number of GPUs across all nodes')
    parser.add_argument('--master_addr', type=str, default='localhost', help='Master node address')
    parser.add_argument('--master_port', type=str, default='12345', help='Master port')
    
    return parser.parse_args()