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

# DagsHub file system
from dagshub.streaming import DagsHubFilesystem
fs = DagsHubFilesystem('./LAION_datasets', repo_url='https://dagshub.com/DagsHub-Datasets/LAION-Aesthetics-V2-6.5plus')
fs.install_hooks()

FLUX_PARALLEL_SIZE = 3
pipe_list = []
for i in range(FLUX_PARALLEL_SIZE):
    pipe = FluxPipeline.from_pretrained(
        "black-forest-labs/FLUX___1-dev",
        torch_dtype=torch.bfloat16,
        custom_pipeline="pipeline_flux_rf_inversion.py")
    pipe.to(f"cuda:{i+1}") 
    pipe_list.append(pipe)

# Flux的锁机制
pipe_locks = [threading.Lock() for _ in range(FLUX_PARALLEL_SIZE)]
