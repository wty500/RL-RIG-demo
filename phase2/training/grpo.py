import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.distributed as dist
import numpy as np
import os
import time
import threading
from typing import List, Dict, Any, Optional, Tuple
from PIL import Image
import math
from config import Config
from tqdm import tqdm
from training.utils import all_gather_object, barrier

class GRPOTrainer:
    """GRPO Trainer for RF-inversion model with multi-GPU support and VLM actor"""
    
    def __init__(self, 
                 config: Config,
                 policy_model,
                 reference_model,
                 reward_model,
                 rf_inversion=None,
                 vlm_actor=None,
                 device=None):
        """
        Args:
            config: Configuration object
            policy_model: The model to train
            reference_model: Reference model for KL regularization
            reward_model: Model that computes rewards
            rf_inversion: Optional multi-GPU RF-inversion system
            vlm_actor: Optional VLM actor for generating edit prompts
            device: Device to place the optimizer and training state on
        """
        self.config = config
        self.policy_model = policy_model
        self.reference_model = reference_model
        self.reward_model = reward_model
        self.rf_inversion = rf_inversion
        self.vlm_actor = vlm_actor
        self.device = device or f"cuda:{config.TRAINING_DEVICE}"
        self.is_distributed = config.DISTRIBUTED
        self.node_rank = config.NODE_RANK if self.is_distributed else 0
        self.world_size = config.WORLD_SIZE if self.is_distributed else 1
        
        # In GRPO, we'll use a separate optimizer for each policy model
        # But only create optimizer on the training node
        if self.policy_model and hasattr(self.policy_model, 'get_trainable_parameters'):
            self.optimizer = optim.Adam(
                self.policy_model.get_trainable_parameters(),
                lr=config.LEARNING_RATE
            )
            
            # Move optimizer state to the specified device
            for state in self.optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(self.device)
        else:
            self.optimizer = None
        
        # Training state
        self.iteration = 0
        self.best_reward = -float('inf')
        
        # Metrics tracking
        self.metrics = {
            'iteration': [],
            'loss': [],
            'rewards': [],
            'kl_div': [],
            'policy_ratio': [],
            'advantage': []
        }
    
    def train_step(self, batch):
        """
        Perform one training step
        
        Args:
            batch: Dictionary containing 'image', 'prompt', 'original_prompt', 'sample_id'
        
        Returns:
            Dictionary of metrics
        """
        images = batch['image']
        prompts = batch['prompt']
        original_prompts = batch['original_prompt']
        sample_ids = batch['sample_id']
        batch_size = len(images)
        
        # Step 1: Use VLM actor to generate editing prompts (if available)
        # This happens only on the node with VLM actor
        edit_prompts = prompts
        vlm_time = 0.0
        
        # Initialize local_edit_prompts for all nodes
        local_edit_prompts = None
        
        if self.vlm_actor:
            print(f"Generating edit prompts using VLM actor...")
            start_time = time.time()
            
            # Use batch processing directly through vLLM for improved efficiency
            local_edit_prompts = self.vlm_actor.generate_edit_prompts_batch(images, prompts)
            
            # If no edit prompt was generated for some images, use original prompt
            for i in range(batch_size):
                if not local_edit_prompts[i]:
                    local_edit_prompts[i] = prompts[i]
            
            vlm_time = time.time() - start_time
            print(f"VLM actor completed in {vlm_time:.2f}s")
            print(f"Generated prompts: {local_edit_prompts}")
        
        # In distributed setting, broadcast prompts from actor node to all nodes
        if self.is_distributed:
            # Gather prompts from all nodes (only node_rank 0 has valid prompts)
            if dist.is_initialized():
                # Use prompts as placeholder if local_edit_prompts is None
                # This ensures nodes without VLM actor have something to send
                data_to_gather = local_edit_prompts if local_edit_prompts is not None else prompts
                
                gathered_prompts = all_gather_object(data_to_gather)
                
                # Use prompts from node 0, which has the VLM actor
                edit_prompts = gathered_prompts[0]
                
                # Make sure all nodes have the same prompts
                barrier()
        elif local_edit_prompts is not None:
            # Non-distributed mode with VLM actor
            edit_prompts = local_edit_prompts
        
        # Step 2: Generate multiple images per prompt using the RF-inversion system
        print(f"Generating {self.config.NUM_SAMPLES_PER_PROMPT} samples per prompt...")
        start_time = time.time()
        
        if self.rf_inversion:
            # Use multi-GPU RF-inversion
            samples = self.rf_inversion.generate_samples(
                images=images,
                prompts=edit_prompts,
                num_samples=self.config.NUM_SAMPLES_PER_PROMPT
            )
        else:
            # Fall back to single-GPU policy model
            samples = self.policy_model.generate_samples(
                images=images,
                prompts=edit_prompts,
                num_samples=self.config.NUM_SAMPLES_PER_PROMPT
            )
        
        generation_time = time.time() - start_time
        print(f"Generation completed in {generation_time:.2f}s")
        
        edited_images = samples['edited_images']  # Shape: [batch_size, num_samples]
        latents = samples['latents']  # Shape: [batch_size]
        
        # Step 3: Compute rewards for all generated images
        # This happens on the reward model node
        print("Computing rewards...")
        start_time = time.time()
        
        all_rewards = []
        
        # Only compute rewards on the node with reward model
        if self.reward_model:
            for i in range(batch_size):
                # Compute rewards for the batch of edited images
                rewards = self.reward_model.compute_rewards(
                    images=edited_images[i],
                    prompts=[original_prompts[i]] * self.config.NUM_SAMPLES_PER_PROMPT
                )
                all_rewards.append(rewards)
        
        # In distributed setting, broadcast rewards from reward model node to all nodes
        if self.is_distributed and dist.is_initialized():
            # Gather rewards from all nodes
            gathered_rewards = all_gather_object(all_rewards)
            if self.node_rank == 1:  # Assuming node 1 has reward model
                all_rewards = all_rewards
            else:
                # Use rewards from node 1
                all_rewards = gathered_rewards[1] if len(gathered_rewards) > 1 else []
            
            # Make sure all nodes have the same rewards
            barrier()
        
        reward_time = time.time() - start_time
        print(f"Reward computation completed in {reward_time:.2f}s")
        
        # Convert to tensor: [batch_size, num_samples]
        rewards = torch.tensor(all_rewards, dtype=torch.float32, device=self.device)
        
        # Step 4: Compute advantages according to GRPO method 
        # GRPO normalizes rewards within each group to get advantages
        advantages = torch.zeros_like(rewards)
        
        for i in range(batch_size):
            group_rewards = rewards[i]
            # Normalize rewards to zero mean and unit variance within the group
            mean = group_rewards.mean()
            std = group_rewards.std() + 1e-8  # Avoid division by zero
            advantages[i] = (group_rewards - mean) / std
        
        # Step 5: Calculate KL divergence between policy and reference model
        print("Computing KL divergence...")
        start_time = time.time()
        
        # For RF-inversion, we need to compute log probabilities from both models
        kl_div = torch.zeros(batch_size, self.config.NUM_SAMPLES_PER_PROMPT, 
                        device=self.device)
        
        if self.policy_model and self.reference_model:
            for i in range(batch_size):
                for j in range(self.config.NUM_SAMPLES_PER_PROMPT):
                    # Get latents for this sample
                    img_latents = latents[i]
                    
                    # Compute log probabilities from policy and reference models
                    # This is simplified - in a real implementation, you'd extract actual log probs
                    # from both transformer models based on the specific latents
                    policy_log_prob = self.policy_model.get_log_probs(
                        img_latents['inverted_latents'], 
                        img_latents['latent_image_ids']
                    )
                    
                    ref_log_prob = self.reference_model.get_log_probs(
                        img_latents['inverted_latents'], 
                        img_latents['latent_image_ids']
                    )
                    
                    # KL divergence: KL(p||q) = E_p[log(p) - log(q)]
                    kl = policy_log_prob - ref_log_prob
                    kl_div[i, j] = kl.mean()  # Mean over tokens
        
        # In distributed setting, broadcast KL from training node to all nodes
        if self.is_distributed and dist.is_initialized():
            # Gather KL from all nodes
            gathered_kl = [torch.zeros_like(kl_div) for _ in range(self.world_size)]
            dist.all_gather(gathered_kl, kl_div)
            if self.node_rank == 1:  # Assuming node 1 does training
                kl_div = kl_div
            else:
                # Use KL from node 1
                kl_div = gathered_kl[1] if len(gathered_kl) > 1 else kl_div
            
            # Make sure all nodes have the same KL
            barrier()
        
        kl_time = time.time() - start_time
        print(f"KL divergence computation completed in {kl_time:.2f}s")
        
        # Step 6: Calculate policy ratio for PPO-style clipping
        # In GRPO, we need to compute the ratio of new vs old policy probabilities
        policy_ratio = torch.ones(batch_size, self.config.NUM_SAMPLES_PER_PROMPT, 
                                device=self.device)
        
        # Step 7: Compute policy loss using GRPO
        # GRPO loss has two components:
        # 1. Policy gradient loss with clipping (like PPO)
        # 2. KL regularization term
        
        # Compute clipped PPO-style objective
        clipped_ratio = torch.clamp(
            policy_ratio,
            1.0 - self.config.EPSILON,
            1.0 + self.config.EPSILON
        )
        
        policy_loss_1 = policy_ratio * advantages
        policy_loss_2 = clipped_ratio * advantages
        policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()
        
        # Add KL regularization term
        kl_reg_loss = self.config.BETA * kl_div.mean()
        
        # Total loss
        total_loss = policy_loss + kl_reg_loss
        
        # Step 8: Backpropagate and update model (only if on training node)
        if self.optimizer and (not self.is_distributed or self.node_rank == 1):
            self.optimizer.zero_grad()
            total_loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(
                self.policy_model.get_trainable_parameters(), 
                max_norm=1.0
            )
            
            self.optimizer.step()
            
            # In distributed setting, broadcast updated parameters to all nodes
            if self.is_distributed and dist.is_initialized():
                for param in self.policy_model.parameters():
                    dist.broadcast(param.data, src=1)  # Assuming node 1 is the training node
        
        # Update metrics
        metrics = {
            'loss': total_loss.item(),
            'policy_loss': policy_loss.item(),
            'kl_loss': kl_reg_loss.item(),
            'rewards': rewards.mean().item(),
            'advantages': advantages.mean().item(),
            'policy_ratio': policy_ratio.mean().item(),
            'kl_div': kl_div.mean().item(),
            'generation_time': generation_time,
            'reward_time': reward_time,
            'kl_time': kl_time
        }
        
        if self.vlm_actor:
            metrics['vlm_time'] = vlm_time
        
        return metrics
    
    def train(self, dataloader):
        """
        Train the model using the GRPO algorithm
        
        Args:
            dataloader: DataLoader providing training batches
        """
        print(f"Starting GRPO training for {self.config.NUM_ITERATIONS} iterations...")
        
        self.iteration = 0
        if self.policy_model:
            self.policy_model.train()
        
        # Create output directories
        os.makedirs(self.config.OUTPUT_DIR, exist_ok=True)
        os.makedirs(self.config.CHECKPOINT_DIR, exist_ok=True)
        
        # Training loop
        data_iterator = iter(dataloader)
        
        for iteration in range(self.config.NUM_ITERATIONS):
            self.iteration = iteration
            start_time = time.time()
            
            # Get batch
            try:
                batch = next(data_iterator)
            except StopIteration:
                # Reset iterator if we run out of data
                data_iterator = iter(dataloader)
                batch = next(data_iterator)
            
            # If distributed, make sure all processes use the same batch
            if self.is_distributed and dist.is_initialized():
                # Synchronize all processes to use same batch
                barrier()
            
            # Train step
            metrics = self.train_step(batch)
            
            # Synchronize after training step
            if self.is_distributed and dist.is_initialized():
                barrier()
            
            # Log metrics
            if iteration % self.config.LOG_EVERY == 0:
                elapsed = time.time() - start_time
                print(f"Iteration {iteration}/{self.config.NUM_ITERATIONS} | "
                     f"Loss: {metrics['loss']:.4f} | "
                     f"Reward: {metrics['rewards']:.4f} | "
                     f"Time: {elapsed:.2f}s | "
                     f"Generation: {metrics['generation_time']:.2f}s | "
                     f"Reward: {metrics['reward_time']:.2f}s")
                
                # Update metrics for tracking
                for k, v in metrics.items():
                    if k in self.metrics:
                        self.metrics[k].append(v)
                self.metrics['iteration'].append(iteration)
                
                # Save sample images for visualization
                if hasattr(batch, 'sample_id') and len(batch['sample_id']) > 0:
                    # Save first sample from batch
                    sample_images = [batch['image'][0]]  # Original image
                    if self.rf_inversion:
                        # Use multi-GPU RF-inversion to generate a sample
                        latents_info = self.rf_inversion.rf_invert(batch['image'][0])
                        prompt = batch['prompt'][0]
                        
                        # If VLM actor is enabled, generate edit prompt
                        if self.vlm_actor:
                            edit_prompt = self.vlm_actor.generate_edit_prompt(
                                image=batch['image'][0],
                                prompt=prompt
                            )
                            if edit_prompt:
                                prompt = edit_prompt
                        
                        edited_image = self.rf_inversion.generate(
                            prompt,
                            latents_info['inverted_latents'],
                            latents_info['image_latents'],
                            latents_info['latent_image_ids']
                        )
                        sample_images.append(edited_image)
                    elif self.policy_model:
                        # Use single-GPU policy model
                        edited_images = self.policy_model.forward([batch['image'][0]], [batch['prompt'][0]])
                        sample_images.append(edited_images[0])
                    
                    # Save images
                    save_sample_images(
                        sample_images,
                        [f"Original", batch['prompt'][0]],
                        os.path.join(self.config.OUTPUT_DIR, f"samples_iter_{iteration}"),
                        prefix=f"sample_{batch['sample_id'][0]}"
                    )
                
                # Save if this is the best reward so far
                if metrics['rewards'] > self.best_reward and self.policy_model:
                    self.best_reward = metrics['rewards']
                    self.save_checkpoint(os.path.join(
                        self.config.CHECKPOINT_DIR, 
                        f"best_model.pt"
                    ))
            
            # Save checkpoint
            if iteration % self.config.SAVE_EVERY == 0 and self.policy_model:
                self.save_checkpoint(os.path.join(
                    self.config.CHECKPOINT_DIR,
                    f"checkpoint_{iteration:06d}.pt"
                ))
            
            # Synchronize at the end of iteration
            if self.is_distributed and dist.is_initialized():
                barrier()
        
        # Save final checkpoint
        if self.policy_model:
            self.save_checkpoint(os.path.join(
                self.config.CHECKPOINT_DIR,
                "final_model.pt"
            ))
        
        print("Training complete!")
    
    def save_checkpoint(self, path):
        """Save training checkpoint"""
        if not self.policy_model:
            print("No policy model available for saving checkpoint")
            return
            
        # Save model
        self.policy_model.save_checkpoint(path)
        
        # Save optimizer and training state
        state_dict = {
            'optimizer': self.optimizer.state_dict(),
            'iteration': self.iteration,
            'best_reward': self.best_reward,
            'metrics': self.metrics
        }
        
        # Save trainer state to a separate file
        trainer_path = os.path.splitext(path)[0] + "_trainer.pt"
        torch.save(state_dict, trainer_path)
        print(f"Trainer state saved to {trainer_path}")
    
    def load_checkpoint(self, path):
        """Load training checkpoint"""
        if not self.policy_model:
            print("No policy model available for loading checkpoint")
            return False
            
        # Load model
        self.policy_model.load_checkpoint(path)
        
        # Load optimizer and training state
        trainer_path = os.path.splitext(path)[0] + "_trainer.pt"
        if os.path.exists(trainer_path):
            state_dict = torch.load(trainer_path, map_location=self.device)
            self.optimizer.load_state_dict(state_dict['optimizer'])
            self.iteration = state_dict['iteration']
            self.best_reward = state_dict['best_reward']
            self.metrics = state_dict['metrics']
            print(f"Trainer state loaded from {trainer_path}")
            return True
        else:
            print(f"Trainer state file {trainer_path} not found, skipping")
            return False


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