import torch
import torch.multiprocessing as mp
from torchvision.utils import save_image
from torchvision.transforms import ToPILImage
import pandas as pd
from pathlib import Path
import os
import numpy as np
from PIL import Image
from diffusers import FluxPipeline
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
    flux_pipe = FluxPipeline.from_pretrained(
        args.flux_model_path,  # Use model path from args
        torch_dtype=torch.float16,
    ).to(device)

    while True:
        try:
            local_metadata = []
            global_idx = -1  # Global sample counter
            print(f"Process {rank} starting processing samples on {device}")
            for batch in train_dataloader:
                global_idx += 1
                # if global_idx % 5 != rank:
                #     print(f"Process {rank} skipping sample {global_idx}")
                #     continue
                (all_imgs, all_triples, all_global_ids, all_isolated_items, 
                all_text_prompts, all_original_sizes, all_crop_top_lefts, all_ids) = batch
                
                # Use sample_id from the dataset as filename
                sample_id = all_ids[0]
                if int(sample_id) % world_size != rank: # Distribute based on world_size
                    # print(f"Process {rank} skipping sample {sample_id} (belongs to rank {int(sample_id) % world_size})")
                    continue
                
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
                for triple_tuple in seen_triples: # Iterate over the set of tuples
                    prompt += f"{triple_tuple[0]} {triple_tuple[1]} {triple_tuple[2]}; "
                
                prompt += all_text_prompts[0]
                # Define save paths for real and generated images
                real_path = output_dir / "real_images" / f"{sample_id}.png"
                gen_path = output_dir / "generated_images" / f"{sample_id}.png"
                
                # If images already exist (both real and generated), skip this sample
                if real_path.exists() and gen_path.exists():
                    print(f"Sample {sample_id} already generated, skipping")
                    local_metadata.append({
                        "sample_id": sample_id,
                        "prompt": prompt,
                        "real_image": str(real_path.relative_to(output_dir)),
                        "generated_image": str(gen_path.relative_to(output_dir)),
                        "all_triples": all_triples[0], # Store the actual triples list
                    })
                    continue

                # Save real image
                real_tensor_display = real_tensor.squeeze(0).cpu().clamp(0, 1)
                real_pil = ToPILImage()(real_tensor_display)
                real_pil.save(real_path)
                
                # Generate image using FLUX pipeline
                generated_image = flux_pipe(
                    prompt=prompt,
                    num_inference_steps=args.num_inference_steps,
                    height=args.size,
                    width=args.size,
                ).images[0]
                
                generated_image.save(gen_path)
                
                # Record metadata for the sample
                local_metadata.append({
                    "sample_id": sample_id,
                    "prompt": prompt,
                    "real_image": str(real_path.relative_to(output_dir)),
                    "generated_image": str(gen_path.relative_to(output_dir)),
                    "all_triples": all_triples[0], # Store the actual triples list
                })
                
                print(f"Process {rank} finished processing sample_id {sample_id}, saved to {gen_path}")
            print(f"Process {rank} finished processing on {device}, saved {len(local_metadata)} samples")
            # Save metadata for the current process
            metadata_file = output_dir / f"metadata_rank_{rank}.csv"
            pd.DataFrame(local_metadata).to_csv(metadata_file, index=False)
            break
            
        except Exception as e:
            print(f"Process {rank} encountered an error on {device}: {str(e)}")
            # If an error occurs, save the partially collected metadata
            if 'local_metadata' in locals() and len(local_metadata) > 0:
                metadata_file = output_dir / f"metadata_rank_{rank}_partial.csv"
                pd.DataFrame(local_metadata).to_csv(metadata_file, index=False)
                print(f"Partial metadata saved for GPU {device}, {len(local_metadata)} samples")
        
        finally:
            torch.cuda.empty_cache()

if __name__ == "__main__":
    # Set multiprocessing start method to 'spawn'
    mp.set_start_method('spawn', force=True)
    
    # Create output directory and subdirectories
    output_dir = Path("./flux_dataset")
    (output_dir / "real_images").mkdir(parents=True, exist_ok=True)
    (output_dir / "generated_images").mkdir(parents=True, exist_ok=True)
    
    # Parse arguments
    args = parse_args()
    args.val_batch_size = 1
    args.batch_size = 1 # Each GPU processes one sample at a time from the dataloader
    args.num_inference_steps = 50
    args.size = 1024
    args.seed = 42
    # Define the model path (user should adjust this path if necessary)
    args.flux_model_path = "./FLUX_1-dev" # Example relative path

    # Initialize data loaders, each process reads from the same dataset
    # Using val_dataloader as per the original script's process_on_gpu call
    train_dataloader, val_dataloader = build_laion_loaders(args=args) 
    
    world_size = 4  # Number of GPUs to use
    
    # Start processes
    processes = []
    for rank in range(world_size):
        p = mp.Process(
            target=process_on_gpu,
            args=(rank, world_size, args, output_dir, val_dataloader) # Pass val_dataloader
        )
        p.start()
        processes.append(p)
    
    # Wait for all processes to finish
    for p in processes:
        p.join()
    
    # Merge metadata from all processes
    metadata_files = list(output_dir.glob("metadata_rank_*.csv"))
    all_metadata_dfs = [] # Renamed for clarity
    # Dictionary to track unique sample_ids to avoid duplicates if ranks overlap due to errors/restarts
    unique_samples = {} 
    for file in metadata_files:
        try:
            rank_metadata_df = pd.read_csv(file)
            for _, row in rank_metadata_df.iterrows():
                sample_id = row['sample_id']
                if sample_id not in unique_samples: # Add only if sample_id is new
                    unique_samples[sample_id] = row.to_dict()
        except pd.errors.EmptyDataError:
            print(f"Warning: Metadata file {file} is empty and will be skipped.")
        except Exception as e:
            print(f"Error reading metadata file {file}: {e}")

    # Convert unique samples dictionary to a DataFrame
    if unique_samples:
        combined_metadata_df = pd.DataFrame(list(unique_samples.values()))
        metadata_file = output_dir / "metadata.csv"
        combined_metadata_df.to_csv(metadata_file, index=False)
        
        # Remove temporary CSV files from each process
        for file in metadata_files:
            try:
                os.remove(file)
            except OSError as e:
                print(f"Error removing temporary file {file}: {e}")
        
        print(f"Dataset successfully built. Combined metadata for {len(combined_metadata_df)} unique samples saved to {metadata_file}.")
        print(f"Total samples processed across {world_size} GPUs (may include duplicates if partial files were generated): {sum(pd.read_csv(f).shape[0] for f in metadata_files if f.exists())}")

    else:
        print("No metadata collected from any GPU, or all metadata files were empty. Please check process logs for detailed errors.")

