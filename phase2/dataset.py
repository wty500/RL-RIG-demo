import json
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os
import random
from config import Config

class RFInversionDataset(Dataset):
    """Dataset for RF-inversion training with GRPO"""
    
    def __init__(self, jsonl_path, transform=None):
        """
        Args:
            jsonl_path: Path to the JSONL file containing the dataset
            transform: Optional transform to be applied to the images
        """
        self.transform = transform
        self.samples = []
        
        # Load dataset from JSONL file
        with open(jsonl_path, 'r') as f:
            for line in f:
                item = json.loads(line)
                item['image_path'] = Config.IMAGE_PATH + item['image'] 
                if os.path.exists(item['image_path']):
                    self.samples.append(item)
        
        print(f"Loaded {len(self.samples)} valid samples from {jsonl_path}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        item = self.samples[idx]
        
        # Load image
        image = Image.open(item['image_path']).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        # Get prompt and metadata
        prompt = item['prompt']
        original_prompt = item.get('original_prompt', prompt)
        sample_id = item.get('sample_id', str(idx))
        
        return {
            'image': image,
            'prompt': prompt,
            'original_prompt': original_prompt,
            'sample_id': sample_id,
            'image_path': item['image_path']
        }


def custom_collate_fn(batch):
    """
    Custom collate function that handles PIL images.
    
    Args:
        batch: List of samples from the dataset
    
    Returns:
        Collated batch that keeps PIL images as-is
    """
    # Group items by key
    result = {
        'image': [],
        'prompt': [],
        'original_prompt': [],
        'sample_id': [],
        'image_path': []
    }
    
    # Collect each item type separately
    for sample in batch:
        for key in result:
            result[key].append(sample[key])
    
    return result


def create_dataloader(config, rank=0, world_size=1):
    """Create a DataLoader for RF-inversion training"""
    dataset = RFInversionDataset(config.DATASET_PATH)
    
    # If distributed, use DistributedSampler
    if world_size > 1:
        from torch.utils.data.distributed import DistributedSampler
        sampler = DistributedSampler(
            dataset, 
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=config.SEED
        )
        shuffle = False
    else:
        sampler = None
        shuffle = True
    
    # Create dataloader with custom collate function
    dataloader = DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
        collate_fn=custom_collate_fn  # Use custom collate function
    )
    
    return dataloader