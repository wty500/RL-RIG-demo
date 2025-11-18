#!/bin/bash
#SBATCH --job-name=multi_node_gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --qos=gpugpu
#SBATCH --time=0
#SBATCH --output=/dev/null

module add compilers/cuda/12.2_cudnn8 compilers/gcc/13.2.0

# Get nodes
NODES=($(scontrol show hostnames $SLURM_JOB_NODELIST))
NODE1=${NODES[0]}
NODE2=${NODES[1]}

# Run Python on node 1, log to node1-<JOBID>.log
srun --nodes=1 --ntasks=1 --gres=gpu:4 --nodelist=$NODE1 \
     bash -lc "nvidia-smi && conda activate verl && cd ~/wty && python rf_inverse_vllm.py" \
     > node1-${SLURM_JOB_ID}.log 2>&1 & :contentReference[oaicite:10]{index=10}

# wait for tasks on node 1 to start
sleep 10

# Run Shell on node 2, log to node2-<JOBID>.log
srun --nodes=1 --ntasks=1 --gres=gpu:4 --nodelist=$NODE2 \
     bash -lc "nvidia-smi && conda activate openr1 && \
               cd /home/bingxing2/home/scx7ky6/wty/VLM-R1-main && \
               bash run_scripts/run_grpo_rec_lora.sh" \
     > node2-${SLURM_JOB_ID}.log 2>&1

# exit after node 2 is completed
