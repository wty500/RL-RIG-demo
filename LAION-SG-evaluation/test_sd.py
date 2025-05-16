import torch
import torch.multiprocessing as mp
from torchvision.utils import save_image
from torchvision.transforms import ToPILImage
import pandas as pd
from pathlib import Path
import os
import numpy as np
from PIL import Image
from diffusers import StableDiffusion3Pipeline
from sgEncoderTraining.datasets.laion_dataset import build_laion_loaders
from configs.configs_laion import parse_args

# Set up DagsHub filesystem
from dagshub.streaming import DagsHubFilesystem
while True:
    try:
        fs = DagsHubFilesystem('./LAION_datasets', repo_url='https://dagshub.com/DagsHub-Datasets/LAION-Aesthetics-V2-6.5plus')
        fs.install_hooks()
        break
    except Exception as e:
        print(f"Error installing DagsHub filesystem: {e}")
        print("Retrying installation...")
        continue

def process_on_gpu(rank, world_size, args, output_dir, train_dataloader):
    device_id = rank 
    device = f"cuda:{device_id}"
    torch.cuda.set_device(device)
    
    # Initialize FLUX pipeline on the specified GPU
    flux_pipe = StableDiffusion3Pipeline.from_pretrained(
        "./models/stable-diffusion-3___5-large", # Changed to relative path
        torch_dtype=torch.float16,
    ).to(device)

    while True:
        try:
            local_metadata = []
            global_idx = -1  # Global sample counter
            print(f"Process {rank} on {device} starting to process samples")
            for batch in train_dataloader:
                global_idx += 1
                # if global_idx % 5 != rank:
                #     print(f"Process {rank} skipping sample {global_idx}")
                #     continue
                (all_imgs, all_triples, all_global_ids, all_isolated_items, 
                all_text_prompts, all_original_sizes, all_crop_top_lefts, all_ids) = batch
                
                # Use sample_id provided in the dataset as filename
                sample_id = all_ids[0]
                if int(sample_id) % 4 != rank: # Distribute workload based on sample_id
                    print(f"Process {rank} skipping sample {sample_id}")
                    continue
                # prompt = all_text_prompts[0]
                prompt = ""
                real_tensor = all_imgs[0]

                seen_items = set()
                for item in all_isolated_items[0]:
                    seen_items.add(item)
                
                for item in seen_items:
                    prompt += f"{item}; "

                # Process triples, remove duplicates
                seen_triples = set()
                for triple in all_triples[0]:
                    # Create tuple representation of triple to detect duplicates
                    triple_tuple = (triple['item1'], triple['relation'], triple['item2'])
                    # Add non-duplicate triples to the set
                    seen_triples.add(triple_tuple)
                
                # Append triple information to construct the full prompt
                for triple_val in seen_triples: # Renamed variable to avoid conflict
                    prompt += f"{triple_val[0]} {triple_val[1]} {triple_val[2]}; "
                
                prompt += all_text_prompts[0]
                # Define save paths for real and generated images
                real_path = output_dir / "real_images" / f"{sample_id}.png"
                gen_path = output_dir / "sd_generated_images" / f"{sample_id}.png"
                
                # If image already exists, skip
                if gen_path.exists():
                    print(f"Sample {sample_id} already generated, skipping")
                    local_metadata.append({
                        "sample_id": sample_id,
                        "prompt": prompt,
                        "real_image": str(real_path.relative_to(output_dir)),
                        "generated_image": str(gen_path.relative_to(output_dir)),
                        "all_triples": all_triples,
                    })
                    continue

                # Save real image (currently commented out)
                # real_tensor_display = real_tensor.squeeze(0).cpu().clamp(0, 1)
                # real_pil = ToPILImage()(real_tensor_display)
                # real_pil.save(real_path)
                
                # Use FLUX pipeline to generate image
                generated_image = flux_pipe(
                    prompt=prompt,
                    negative_prompt="",
                    num_inference_steps=28,
                    guidance_scale=7.0,
                ).images[0]
                
                generated_image.save(gen_path)
                
                # Record sample metadata
                local_metadata.append({
                    "sample_id": sample_id,
                    "prompt": prompt,
                    "real_image": str(real_path.relative_to(output_dir)),
                    "generated_image": str(gen_path.relative_to(output_dir)),
                    "all_triples": all_triples,
                })
                
                print(f"Process {rank} finished processing sample {global_idx}, saved to {gen_path}")
            print(f"Process {rank} on {device} finished processing, saved {len(local_metadata)} samples")
            # Save metadata for the current process
            metadata_file = output_dir / f"metadata_rank_{rank}.csv"
            pd.DataFrame(local_metadata).to_csv(metadata_file, index=False)
            break
            
        except Exception as e:
            print(f"Process {rank} on {device} encountered an error: {str(e)}")
            # If an error occurs, save partially collected metadata
            if 'local_metadata' in locals() and len(local_metadata) > 0:
                metadata_file = output_dir / f"metadata_rank_{rank}_partial.csv"
                pd.DataFrame(local_metadata).to_csv(metadata_file, index=False)
                print(f"Saved partial metadata for GPU {device}, {len(local_metadata)} samples in total")
        
        finally:
            torch.cuda.empty_cache()

if __name__ == "__main__":
    # Set multiprocessing start method to 'spawn'
    mp.set_start_method('spawn', force=True)
    
    # Create output directory and subdirectories
    output_dir = Path("./sd_dataset") # Already relative
    (output_dir / "real_images").mkdir(parents=True, exist_ok=True)
    (output_dir / "sd_generated_images").mkdir(parents=True, exist_ok=True)
    
    # Parse arguments
    args = parse_args()
    args.val_batch_size = 1
    args.batch_size = 1
    args.num_inference_steps = 50
    args.size = 1024
    args.seed = 42
    # Initialize data loaders, each process reads from the same dataset
    train_dataloader, val_dataloader = build_laion_loaders(args=args)
    # args.samples_per_gpu = 400  # Number of samples to process per GPU
    
    world_size = 4  
    
    # Start processes
    processes = []
    for rank in range(world_size):
        p = mp.Process(
            target=process_on_gpu,
            args=(rank, world_size, args, output_dir,  val_dataloader)
        )
        p.start()
        processes.append(p)
    
    # Wait for all processes to finish
    for p in processes:
        p.join()
    
    # Merge metadata from all processes
    metadata_files = list(output_dir.glob("metadata_rank_*.csv"))
    all_metadata_list = [] # Renamed to avoid conflict with pandas DataFrame
    # Dictionary to track unique sample_ids
    unique_samples = {}
    for file in metadata_files:
        rank_metadata = pd.read_csv(file)
        for _, row in rank_metadata.iterrows():
            sample_id = row['sample_id']
            if sample_id not in unique_samples:
                unique_samples[sample_id] = row.to_dict()
    
    # Convert unique samples dictionary to dataframes
    all_metadata_df_list = [pd.DataFrame(list(unique_samples.values()))] if unique_samples else [] # Renamed
    
    # Save the final combined metadata and delete temporary CSV files from each process
    if all_metadata_df_list: # Check the renamed list
        combined_metadata = pd.concat(all_metadata_df_list, ignore_index=True)
        metadata_file = output_dir / "metadata.csv"
        combined_metadata.to_csv(metadata_file, index=False)
        
        for file in metadata_files:
            os.remove(file)
        
        print(f"Dataset successfully built, {len(combined_metadata)} samples in total on {world_size} GPUs")
    else:
        print("No metadata collected from any GPU. Please check process logs for detailed errors.")

