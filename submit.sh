#!/bin/bash
#SBATCH --job-name=train_smart           # Job name
#SBATCH --nodes=11                        # Number of nodes
#SBATCH --ntasks-per-node=1              # One task per node (1 GPU per node)
#SBATCH --gpus-per-node=1                # One GPU per node
#SBATCH --cpus-per-task=40               # CPU cores per task
#SBATCH --partition=cpu-gpu-v100         # GPU partition (modify if needed)
#SBATCH --time=7-00:00:00                # Maximum wall time (7 days)
#SBATCH --output=smart-log-%j.out        # Log file output

source ~/.bashrc
conda activate SMART

# Get master node's address
MASTER_ADDR=$(scontrol show hostnames $SLURM_NODELIST | head -n 1)
MASTER_PORT=29500  # Choose an open port

# Total number of processes (world size)
WORLD_SIZE=$SLURM_NNODES

# Launch PyTorch distributed training
srun torchrun --nnodes=$SLURM_NNODES \
              --nproc_per_node=1 \
              --rdzv_id=$SLURM_JOB_ID \
              --rdzv_backend=c10d \
              --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
              smart/train.py