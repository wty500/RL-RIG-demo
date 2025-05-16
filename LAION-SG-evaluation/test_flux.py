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

# 设置DagsHub文件系统
from dagshub.streaming import DagsHubFilesystem
while True:
    try:
        fs = DagsHubFilesystem('./LAION_datasets', repo_url='https://dagshub.com/DagsHub-Datasets/LAION-Aesthetics-V2-6.5plus')
        fs.install_hooks()
        break
    except Exception as e:
        print(f"安装DagsHub文件系统时出错: {e}")
        print("重试安装...")
        continue

def process_on_gpu(rank, world_size, args, output_dir, train_dataloader):
    device_id = rank 
    device = f"cuda:{device_id}"
    torch.cuda.set_device(device)
    
    # 在指定GPU上初始化FLUX pipeline
    flux_pipe = FluxPipeline.from_pretrained(
        "/home/bingxing2/home/scx7ky6/wty/black-forest-labs/FLUX___1-dev",
        torch_dtype=torch.float16,
    ).to(device)

    while True:
        try:
            local_metadata = []
            global_idx = -1  # 全局样本计数器
            print(f"进程 {rank} 在 {device} 上开始处理样本")
            for batch in train_dataloader:
                global_idx += 1
                # if global_idx % 5 != rank:
                #     print(f"进程 {rank} 跳过样本 {global_idx}")
                #     continue
                (all_imgs, all_triples, all_global_ids, all_isolated_items, 
                all_text_prompts, all_original_sizes, all_crop_top_lefts, all_ids) = batch
                
                # 使用数据集中提供的 sample_id 作为文件名
                sample_id = all_ids[0]
                if int(sample_id) % 4 != rank:
                    print(f"进程 {rank} 跳过样本 {sample_id}")
                    continue
                # prompt = all_text_prompts[0]
                prompt = ""
                real_tensor = all_imgs[0]

                seen_items = set()
                for item in all_isolated_items[0]:
                    seen_items.add(item)
                
                for item in seen_items:
                    prompt += f"{item}; "

                # 处理三元组，去除重复项
                seen_triples = set()
                for triple in all_triples[0]:
                    # 创建三元组的元组表示以检测重复
                    triple_tuple = (triple['item1'], triple['relation'], triple['item2'])
                    # 将非重复三元组添加到集合中
                    seen_triples.add(triple_tuple)
                
                # 追加三元组信息构造完整提示词
                for triple in seen_triples:
                    prompt += f"{triple[0]} {triple[1]} {triple[2]}; "
                
                prompt += all_text_prompts[0]
                # 定义真实图像和生成图像的保存路径
                real_path = output_dir / "real_images" / f"{sample_id}.png"
                gen_path = output_dir / "generated_images" / f"{sample_id}.png"
                
                # 如果图片已存在（真实与生成图片同时存在），则跳过此样本
                if real_path.exists() and gen_path.exists():
                    print(f"样本 {sample_id} 已生成，跳过")
                    local_metadata.append({
                        "sample_id": sample_id,
                        "prompt": prompt,
                        "real_image": str(real_path.relative_to(output_dir)),
                        "generated_image": str(gen_path.relative_to(output_dir)),
                        "all_triples": all_triples,
                    })
                    continue

                # 保存真实图像
                real_tensor_display = real_tensor.squeeze(0).cpu().clamp(0, 1)
                real_pil = ToPILImage()(real_tensor_display)
                real_pil.save(real_path)
                
                # 使用FLUX pipeline生成图像
                generated_image = flux_pipe(
                    prompt=prompt,
                    num_inference_steps=args.num_inference_steps,
                    height=args.size,
                    width=args.size,
                ).images[0]
                
                generated_image.save(gen_path)
                
                # 记录样本的元数据
                local_metadata.append({
                    "sample_id": sample_id,
                    "prompt": prompt,
                    "real_image": str(real_path.relative_to(output_dir)),
                    "generated_image": str(gen_path.relative_to(output_dir)),
                    "all_triples": all_triples,
                })
                
                print(f"进程 {rank} 处理样本 {global_idx} 完成，保存到 {gen_path}")
            print(f"进程 {rank} 在 {device} 上完成处理，保存 {len(local_metadata)} 个样本")
            # 保存当前进程的元数据
            metadata_file = output_dir / f"metadata_rank_{rank}.csv"
            pd.DataFrame(local_metadata).to_csv(metadata_file, index=False)
            break
            
        except Exception as e:
            print(f"进程 {rank} 在 {device} 上出错: {str(e)}")
            # 如果出错，则保存已收集的部分元数据
            if 'local_metadata' in locals() and len(local_metadata) > 0:
                metadata_file = output_dir / f"metadata_rank_{rank}_partial.csv"
                pd.DataFrame(local_metadata).to_csv(metadata_file, index=False)
                print(f"已为GPU {device} 保存部分元数据，共 {len(local_metadata)} 个样本")
        
        finally:
            torch.cuda.empty_cache()

if __name__ == "__main__":
    # 设置多进程启动方式为 'spawn'
    mp.set_start_method('spawn', force=True)
    
    # 创建输出目录及子目录
    output_dir = Path("./flux_dataset")
    (output_dir / "real_images").mkdir(parents=True, exist_ok=True)
    (output_dir / "generated_images").mkdir(parents=True, exist_ok=True)
    
    # 解析参数
    args = parse_args()
    args.val_batch_size = 1
    args.batch_size = 1
    args.num_inference_steps = 50
    args.size = 1024
    args.seed = 42
    # 初始化数据加载器，每个进程都从同一个数据集读取数据
    train_dataloader, val_dataloader = build_laion_loaders(args=args)
    # args.samples_per_gpu = 400  # 每个GPU处理样本的数量
    
    world_size = 4  
    
    # 启动各进程
    processes = []
    for rank in range(world_size):
        p = mp.Process(
            target=process_on_gpu,
            args=(rank, world_size, args, output_dir,  val_dataloader)
        )
        p.start()
        processes.append(p)
    
    # 等待所有进程结束
    for p in processes:
        p.join()
    
    # 合并各进程的元数据
    metadata_files = list(output_dir.glob("metadata_rank_*.csv"))
    all_metadata = []
    # Dictionary to track unique sample_ids
    unique_samples = {}
    for file in metadata_files:
        rank_metadata = pd.read_csv(file)
        for _, row in rank_metadata.iterrows():
            sample_id = row['sample_id']
            if sample_id not in unique_samples:
                unique_samples[sample_id] = row.to_dict()
    
    # Convert unique samples dictionary to dataframes
    all_metadata = [pd.DataFrame(list(unique_samples.values()))] if unique_samples else []
    
    # 保存最终合并的元数据并删除各进程临时生成的CSV文件
    if all_metadata:
        combined_metadata = pd.concat(all_metadata, ignore_index=True)
        metadata_file = output_dir / "metadata.csv"
        combined_metadata.to_csv(metadata_file, index=False)
        
        for file in metadata_files:
            os.remove(file)
        
        print(f"数据集成功构建，在 {world_size} 个GPU上共有 {len(combined_metadata)} 个样本")
    else:
        print("未从任何GPU收集元数据。请检查各进程日志了解详细错误。")
