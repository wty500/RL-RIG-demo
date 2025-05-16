#!/bin/bash
#SBATCH --job-name=multi_node_rf_grpo
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --qos=gpugpu
#SBATCH --time=72:00:00
#SBATCH --output=logs/slurm-%j-%N.out

# Load required modules
module add compilers/cuda/12.2_cudnn8 compilers/gcc/13.2.0

# Create logs directory
mkdir -p logs

# Set up environment variables for distributed training
export MASTER_ADDR=$(hostname -s)
export MASTER_PORT=29500
export WORLD_SIZE=$((SLURM_NNODES * SLURM_NTASKS_PER_NODE))
export TORCH_DISTRIBUTED_DEBUG=DETAIL  # Enable detailed logging for debugging
export NCCL_DEBUG=WARN

# Node information
echo "Master node: $MASTER_ADDR"
echo "Master port: $MASTER_PORT"
echo "World size: $WORLD_SIZE"
echo "SLURM_NODELIST: $SLURM_NODELIST"
echo "SLURM_JOB_ID: $SLURM_JOB_ID"

# Create multi_prog.conf file to specify roles for each node
cat > multi_prog.conf << EOF
0 python main.py --multi_node --node_rank=0 --world_size=$WORLD_SIZE --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT
1 python main.py --multi_node --node_rank=1 --world_size=$WORLD_SIZE --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT
EOF

# Use srun with multi-prog mode to launch different tasks on different nodes
srun --output=logs/srun-%j-%N-%t.out --multi-prog multi_prog.conf