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
import threading

pipe = FluxPipeline.from_pretrained(
    "/home/bingxing2/home/scx7ky6/wty/black-forest-labs/FLUX___1-dev",
    torch_dtype=torch.bfloat16,
    custom_pipeline="/home/bingxing2/home/scx7ky6/wty/pipeline_rf_inversion_sde.py")

image = Image.open("/home/bingxing2/home/scx7ky6/wty/edited_image_force1/523300.png")
pipe.to("cuda:0")
prompt = "add a male young person walking away from tall building; realistic; 8k; high quality; best quality; masterpiece; photo"
inverted_latents, image_latents, latent_image_ids = pipe.invert(
    image=image, 
    num_inversion_steps=28, 
    gamma=0.5
)

edited_image = pipe(
    prompt=prompt,
    inverted_latents=inverted_latents,
    image_latents=image_latents,
    latent_image_ids=latent_image_ids,
    start_timestep=0,
    stop_timestep=7/28,
    num_inference_steps=28,
    eta=0.9,    
).images[0]
edited_image.save("/home/bingxing2/home/scx7ky6/wty/523300_edited.png")