#!/bin/bash
#SBATCH --job-name=multi_node_gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --qos=gpugpu
#SBATCH --time=0
#SBATCH --output=/dev/null

module add compilers/cuda/12.2_cudnn8 compilers/gcc/13.2.0

# 获取分配到的两台节点列表
NODES=($(scontrol show hostnames $SLURM_JOB_NODELIST))
NODE1=${NODES[0]}
NODE2=${NODES[1]}

# 第1步：在节点1上后台运行 Python 脚本，日志写入 node1-<JOBID>.log
srun --nodes=1 --ntasks=1 --gres=gpu:4 --nodelist=$NODE1 \
     bash -lc "nvidia-smi && conda activate verl && cd ~/wty && python rf_inverse_vllm.py" \
     > node1-${SLURM_JOB_ID}.log 2>&1 & :contentReference[oaicite:10]{index=10}

# 等待 10 秒，确保第1步进程启动
sleep 10

# 第2步：在节点2上运行 Shell 脚本，日志写入 node2-<JOBID>.log
srun --nodes=1 --ntasks=1 --gres=gpu:4 --nodelist=$NODE2 \
     bash -lc "nvidia-smi && conda activate openr1 && \
               cd /home/bingxing2/home/scx7ky6/wty/VLM-R1-main && \
               bash run_scripts/run_grpo_rec_lora.sh" \
     > node2-${SLURM_JOB_ID}.log 2>&1

# 当第二步完成后，作业自动结束
