#!/bin/bash
# Train one model on all five folds (one GPU job for each fold).
#   mkdir -p logs && sbatch --export=ALL,MODEL=resnet34 slurm/train.sbatch
# MODEL is resnet18, resnet34 or vgg16. Submit from the repository root.
# Change the partition and GPU lines for your cluster.
#SBATCH --job-name=canola_train
#SBATCH --array=0-4
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.log
set -euo pipefail
module load apptainer
export TORCH_HOME=${TORCH_HOME:-$PWD/data/torch}   # downloaded ImageNet weights
apptainer exec --nv -B "$PWD" --env TORCH_HOME="$TORCH_HOME" canola.sif \
    python scripts/04_train.py --model "$MODEL" --fold "$SLURM_ARRAY_TASK_ID" \
    --tiles data/holdout_training_set --workers "$SLURM_CPUS_PER_TASK"
