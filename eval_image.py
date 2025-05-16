import pandas as pd
import torch
from PIL import Image
from vllm import LLM, EngineArgs, SamplingParams
import re
import os
import time
from transformers import AutoProcessor

# Setup model and processor
model_id = "models--ZTE-AIM--7B-Curr-ReFT/snapshots/677a41c37a3e1e01a4e684ae3c22419990fa8dec"
print(f"Loading model from {model_id}...")
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=False)

# Configure vLLM engine for cuda:0 regardless of metadata device field
engine_args = EngineArgs(
    model=model_id,
    dtype="float16",
    gpu_memory_utilization=0.85,
    tensor_parallel_size=1,
    max_model_len=20480,
    trust_remote_code=True,
    device="cuda:0",  # Fixed to cuda:0 as requested
    enforce_eager=True,
    limit_mm_per_prompt={"image": 1}
)

def main():
    # Read metadata.csv
    metadata_file = "metadata.csv"
    
    print(f"Reading metadata from {metadata_file}")
    df = pd.read_csv(metadata_file)
    
    # Check if 'score' column already exists, add it if not
    # if 'score' not in df.columns:
    df['score'] = None
    
    # Get indices that need processing (where score is null)
    to_process = df[pd.isna(df['score'])]
    
    if len(to_process) == 0:
        print("All images already processed, nothing to do.")
        return
        
    print(f"Processing {len(to_process)} unscored images on cuda:0")
    
    # Initialize vLLM
    print("Initializing vLLM on cuda:0...")
    llm = LLM(**vars(engine_args))
    
    # Prepare batch inputs
    batch_inputs = []
    valid_indices = []  # Keep track of which indices in the batch are valid
    
    start_time = time.time()
    
    # Prepare all images for processing
    for i, (idx, row) in enumerate(to_process.iterrows()):
        try:
            image_path = "/home/bingxing2/home/scx7ky6/wty/"+row['generated_image']
            image_path = image_path.replace('generated_images', 'real_images')
            # image_path = image_path.replace('png', 'jpg')
            prompt = row['prompt']
            sample_id = row['sample_id']
            
            # Load and process image
            image = Image.open(image_path)
            if image.mode != "RGB":
                image = image.convert("RGB")
            
            eval_size = (224, 224)
            image_for_eval = image.resize(eval_size)
            
            # Parse prompt to get descriptions
            prompt_parts = prompt.split('; ')
            # For prompts with multiple parts separated by ';'
            if len(prompt_parts) > 1:
                # The first part is usually a title or context, not a description to check
                descriptions = prompt_parts[:-1]
            else:
                # If no semicolons, treat the whole prompt as one description
                descriptions = prompt_parts
                
            length = len(descriptions)
            descriptions_text = '; '.join(descriptions)
            
            query = f"How many of the following {length} descriptions does this image satisfy?\n-----\n{descriptions_text}\n-----\nPlease analyze step by step, and finally give the number of satisfied descriptions, ranging from 0 to {length}, in \\boxed{{}} format."

            # print(query)
            # exit()
            
            # Format prompt - using the same format as in the provided script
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
            valid_indices.append(idx)
            
            if i % 100 == 0:
                print(f"Prepared {i+1}/{len(to_process)} images")
                
        except Exception as e:
            print(f"Error processing image {image_path} (sample {sample_id}): {e}")
    
    if not batch_inputs:
        print("No valid images to process")
        return
    
    # Set sampling parameters
    sampling_params = SamplingParams(
        max_tokens=1024,
        temperature=0.6,
        top_p=0.95,
        top_k=50
    )
    
    # Process all inputs in a single batch
    print(f"Processing batch of {len(batch_inputs)} images")
    
    # Generate outputs
    try:
        outputs = llm.generate(batch_inputs, sampling_params)
        
        # Process outputs
        for j, output in enumerate(outputs):
            idx = valid_indices[j]
            response_text = output.outputs[0].text
            sample_id = df.loc[idx, 'sample_id']
            prompt = df.loc[idx, 'prompt']
            
            print(f"Sample {sample_id} response: {response_text[:100]}...")
            
            # Parse response to extract score
            try:
                # Try to find the last boxed{}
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
                    # Try to find any number as a last resort
                    numbers = re.findall(r'\d+', response_text[-100:])
                    if numbers:
                        number_str = numbers[-1]
                    else:
                        raise ValueError("No boxed{}, <answer> tags, or numbers found in response.")
                
                number = int(number_str)
                
                # Get total number of descriptions to check against
                prompt_parts = prompt.split('; ')
                if len(prompt_parts) <= 1:
                    length = 1
                else:
                    length = len(prompt_parts) - 1  # Subtract first element that's not a description
                
                score = number / length if length > 0 else 0.0
                print(f"Sample {sample_id}: {number}/{length} = {score:.4f}")
                
                # Update score in dataframe
                df.at[idx, 'score'] = score
                
            except (IndexError, ValueError) as e:
                print(f"Error parsing score for sample {sample_id}: {e}")
                # Set a default score
                df.at[idx, 'score'] = 0.0
            
            # Save progress periodically
            if (j+1) % 10 == 0 or j == len(outputs) - 1:
                df.to_csv(metadata_file, index=False)
                elapsed = time.time() - start_time
                processed = j + 1
                images_per_sec = processed / elapsed if elapsed > 0 else 0
                print(f"Saved progress after processing {processed}/{len(outputs)} images ({images_per_sec:.2f} images/sec)")
        
    except Exception as e:
        print(f"Error in batch processing: {e}")
    
    # Final save
    df.to_csv("qwen_score_real.csv", index=False)
    
    # Calculate and print stats
    elapsed = time.time() - start_time
    processed = sum(pd.notna(df['score']))
    images_per_sec = processed / elapsed if elapsed > 0 else 0
    print(f"Completed processing {processed} images in {elapsed:.2f} seconds ({images_per_sec:.2f} images/sec)")
    avg_score = df['score'].mean()
    print(f"Average score: {avg_score:.4f}")

if __name__ == "__main__":
    main()