import os
import torch
import torch.distributed as dist
import argparse
from config import Config, parse_args
from dataset import create_dataloader
from models.flux_model import MultiNodeRFInversion, RFInversionModel
from models.reward import create_reward_model
from models.vlm_actor import create_vlm_actor
from training.grpo import GRPOTrainer
from training.utils import (
    set_seed, 
    save_metrics, 
    plot_metrics, 
    save_sample_images,
    log_gpu_memory_usage,
    setup_distributed,
    cleanup_distributed,
    barrier
)

def main():
    """Main entry point"""
    # Set the tokenizers parallelism environment variable to avoid warnings
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    # Parse arguments
    args = parse_args()
    
    # Create configuration with parsed args
    config = Config(args)
    
    # Set random seed for reproducibility
    set_seed(config.SEED)
    
    # Initialize models based on node rank
    policy_model = None
    reference_model = None
    reward_model = None
    rf_inversion = None
    vlm_actor = None
    
    # Initialize distributed environment first if needed
    if config.DISTRIBUTED:
        print(f"Setting up distributed environment: rank={config.NODE_RANK}, world_size={config.WORLD_SIZE}")
        setup_distributed(
            rank=config.NODE_RANK,  # Use node rank directly for inter-node communication
            world_size=config.NUM_NODES,  # World size for node communication is number of nodes
            master_addr=config.MASTER_ADDR,
            master_port=config.MASTER_PORT
        )
    
    print(f"Running on node {config.NODE_RANK} in {'distributed' if config.DISTRIBUTED else 'standalone'} mode")
    
    # Load vLLM models - these have their own distribution mechanism
    if config.DISTRIBUTED:
        # In distributed mode, different nodes have different roles
        if config.NODE_RANK == 0:
            # Node 0: Load VLM Actor
            print(f"Initializing VLM actor on device cuda:{config.VLLM_ACTOR_DEVICE}...")
            torch.cuda.set_device(config.VLLM_ACTOR_DEVICE)
            vlm_actor = create_vlm_actor(config)
            
        elif config.NODE_RANK == 1:
            # Node 1: Load VLM Reward model
            print(f"Initializing reward model on device cuda:{config.VLLM_REWARD_DEVICE}...")
            torch.cuda.set_device(config.VLLM_REWARD_DEVICE)
            reward_model = create_reward_model(config)
            
        # Synchronize after loading vLLM models
        if dist.is_initialized():
            barrier()
    else:
        # Standalone mode - load all models on one machine
        print(f"Initializing VLM actor on device cuda:{config.VLLM_ACTOR_DEVICE}...")
        vlm_actor = create_vlm_actor(config)
        
        print(f"Loading reward model on cuda:{config.VLLM_REWARD_DEVICE}...")
        reward_model = create_reward_model(config)
    
    # Now load RF-inversion model on all nodes
    if config.DISTRIBUTED:
        print(f"Initializing RF-inversion on node {config.NODE_RANK}...")
        rf_inversion = MultiNodeRFInversion(config)
        
        # Load policy and reference models on training node (Node 1)
        if config.NODE_RANK == 1:
            print(f"Initializing policy model for training on device cuda:{config.TRAINING_DEVICE}...")
            policy_model = RFInversionModel(config, f"cuda:{config.TRAINING_DEVICE}")
            
            print(f"Initializing reference model on device cuda:{config.REFERENCE_DEVICE}...")
            reference_model = RFInversionModel(config, f"cuda:{config.REFERENCE_DEVICE}")
            
            # Freeze reference model parameters
            for param in reference_model.parameters():
                param.requires_grad = False
    else:
        # Standalone mode - initialize all on one machine
        print("Initializing multi-GPU RF-inversion system...")
        rf_inversion = MultiNodeRFInversion(config)
        
        # We still need a single policy model for saving/loading checkpoints
        print(f"Initializing policy model for training on device cuda:{config.TRAINING_DEVICE}...")
        policy_model = RFInversionModel(config, f"cuda:{config.TRAINING_DEVICE}")
        
        # We'll keep the reference model on a different GPU for KL divergence calculations
        print(f"Initializing reference model on device cuda:{config.REFERENCE_DEVICE}...")
        reference_model = RFInversionModel(config, f"cuda:{config.REFERENCE_DEVICE}")
        
        # Freeze reference model parameters
        for param in reference_model.parameters():
            param.requires_grad = False
    
    # Synchronize all nodes before continuing
    if config.DISTRIBUTED and dist.is_initialized():
        barrier()
    
    # Log memory usage
    log_gpu_memory_usage()
    
    # Create dataloader (same for all nodes)
    dataloader = create_dataloader(config, 
                                  rank=config.NODE_RANK if config.DISTRIBUTED else 0,
                                  world_size=config.NUM_NODES if config.DISTRIBUTED else 1)
    
    # Create trainer
    trainer = GRPOTrainer(
        config=config,
        policy_model=policy_model,
        reference_model=reference_model,
        reward_model=reward_model,
        rf_inversion=rf_inversion,
        vlm_actor=vlm_actor,
        device=f"cuda:{config.TRAINING_DEVICE}" if config.TRAINING_DEVICE is not None else None
    )
    
    # Resume from checkpoint if specified
    if args.resume and policy_model:
        trainer.load_checkpoint(args.resume)
    
    # Train model (all nodes participate but with different roles)
    trainer.train(dataloader)
    
    # Save final metrics and plots (only on training node)
    if policy_model:
        save_metrics(trainer.metrics, config.OUTPUT_DIR)
        plot_metrics(trainer.metrics, config.OUTPUT_DIR)
    
    # Clean up resources
    if rf_inversion:
        rf_inversion.cleanup()
    
    # Cleanup distributed environment
    if config.DISTRIBUTED and dist.is_initialized():
        cleanup_distributed()

if __name__ == "__main__":
    main()