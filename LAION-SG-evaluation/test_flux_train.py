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

# Set up DagsHub file system
from dagshub.streaming import DagsHubFilesystem
while True:
    try:
        # Path './LAION_datasets' is relative to the current working directory
        fs = DagsHubFilesystem('./LAION_datasets', repo_url='https://dagshub.com/DagsHub-Datasets/LAION-Aesthetics-V2-6.5plus')
        fs.install_hooks()
        break
    except Exception as e:
        print(f"Error installing DagsHub file system: {e}")
        print("Retrying installation...")
        continue

def process_on_gpu(rank, world_size, args, output_dir, train_dataloader):
    device_id = rank
    device = f"cuda:{device_id}"
    torch.cuda.set_device(device)

    # Initialize FLUX pipeline on the specified GPU
    # NOTE: Adjust this path to be relative to your project/working directory
    # For example, if your model is in a 'models/FLUX_1_dev' subdirectory:
    # model_path = "./models/FLUX_1_dev"
    model_path = "./FLUX_1_dev_model_directory" # Placeholder: Update this path
    flux_pipe = FluxPipeline.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
    ).to(device)

    while True:
        try:
            local_trainmeta = []
            global_idx = -1  # Global sample counter
            print(f"Process {rank} on {device} starting to process samples")
            for batch in train_dataloader:
                global_idx += 1
                # if global_idx % 5 != rank:
                #     print(f"Process {rank} skipping sample {global_idx}")
                #     continue
                (all_imgs, all_triples, all_global_ids, all_isolated_items,
                all_text_prompts, all_original_sizes, all_crop_top_lefts, all_ids) = batch

                # Use sample_id from the dataset as the filename
                sample_id = all_ids[0]
                if int(sample_id) % 4 != rank:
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
                for triple in seen_triples:
                    prompt += f"{triple[0]} {triple[1]} {triple[2]}; "

                prompt += all_text_prompts[0]
                # Define save paths for real and generated images
                # These paths are relative to output_dir, which is relative to CWD
                real_path = output_dir / "real_images" / f"{sample_id}.png"
                gen_path = output_dir / "generated_images" / f"{sample_id}.png"

                # If images already exist (both real and generated), skip this sample
                if real_path.exists() and gen_path.exists():
                    print(f"Sample {sample_id} already generated, skipping")
                    local_trainmeta.append({
                        "sample_id": sample_id,
                        "prompt": prompt,
                        "real_image": str(real_path.relative_to(output_dir)),
                        "generated_image": str(gen_path.relative_to(output_dir)),
                        "all_triples": all_triples,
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

                # Record sample metadata
                local_trainmeta.append({
                    "sample_id": sample_id,
                    "prompt": prompt,
                    "real_image": str(real_path.relative_to(output_dir)),
                    "generated_image": str(gen_path.relative_to(output_dir)),
                    "all_triples": all_triples,
                })

                print(f"Process {rank} finished processing sample {global_idx}, saved to {gen_path}")
            print(f"Process {rank} on {device} finished processing, saved {len(local_trainmeta)} samples")
            # Save metadata for the current process
            trainmeta_file = output_dir / f"trainmeta_rank_{rank}.csv"
            pd.DataFrame(local_trainmeta).to_csv(trainmeta_file, index=False)
            break

        except Exception as e:
            print(f"Process {rank} on {device} encountered an error: {str(e)}")
            # If an error occurs, save the partially collected metadata
            if 'local_trainmeta' in locals() and len(local_trainmeta) > 0:
                trainmeta_file = output_dir / f"trainmeta_rank_{rank}_partial.csv"
                pd.DataFrame(local_trainmeta).to_csv(trainmeta_file, index=False)
                print(f"Partial metadata saved for GPU {device}, {len(local_trainmeta)} samples")

        finally:
            torch.cuda.empty_cache()

if __name__ == "__main__":
    # Set multiprocessing start method to 'spawn'
    mp.set_start_method('spawn', force=True)

    # Create output directory and subdirectories
    # Path "./flux_dataset" is relative to the current working directory
    output_dir = Path("./flux_dataset")
    (output_dir / "real_images").mkdir(parents=True, exist_ok=True)
    (output_dir / "generated_images").mkdir(parents=True, exist_ok=True)

    # Parse arguments
    args = parse_args()
    args.val_batch_size = 1
    args.batch_size = 1
    args.num_inference_steps = 50
    args.size = 1024
    args.seed = 42
    # Initialize data loaders, each process reads from the same dataset
    train_dataloader, val_dataloader = build_laion_loaders(args=args)
    # args.samples_per_gpu = 400  # Number of samples per GPU

    world_size = 4

    # Start processes
    processes = []
    for rank in range(world_size):
        p = mp.Process(
            target=process_on_gpu,
            args=(rank, world_size, args, output_dir,  train_dataloader)
        )
        p.start()
        processes.append(p)

    # Wait for all processes to finish
    for p in processes:
        p.join()

    # Merge metadata from all processes
    trainmeta_files = list(output_dir.glob("trainmeta_rank_*.csv"))
    # Read all metadata files and combine them, removing duplicates
    all_trainmeta = []
    for file in trainmeta_files:
        rank_trainmeta = pd.read_csv(file)
        all_trainmeta.append(rank_trainmeta)

    # Combine and deduplicate based on sample_id
    if all_trainmeta:
        combined_trainmeta = pd.concat(all_trainmeta, ignore_index=True)
        combined_trainmeta = combined_trainmeta.drop_duplicates(subset=['sample_id'])
        all_trainmeta = [combined_trainmeta] # Keep it as a list for the next concat

    # Save the final merged metadata and delete temporary CSV files from each process
    if all_trainmeta: # Check if list is not empty after deduplication
        # If all_trainmeta was reset to [deduplicated_df], concat is fine.
        # If it could be an empty list after deduplication of empty inputs,
        # then combined_trainmeta might be more appropriate to use directly.
        # Assuming combined_trainmeta from above is the one to save.
        final_combined_trainmeta = all_trainmeta[0] # Get the deduplicated DataFrame
        trainmeta_file = output_dir / "trainmeta.csv"
        final_combined_trainmeta.to_csv(trainmeta_file, index=False)

        for file in trainmeta_files:
            try:
                os.remove(file)
            except OSError as e:
                print(f"Error deleting file {file}: {e}")

        print(f"Dataset successfully built, {len(final_combined_trainmeta)} samples on {world_size} GPUs")
    else:
        print("No metadata collected or all metadata was empty. Please check process logs for detailed errors.")

