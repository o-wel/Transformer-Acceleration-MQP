#!/usr/bin/env bash
#SBATCH --account=isp
#SBATCH --partition=academic
#SBATCH --qos=long
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
set -eo pipefail
source /etc/profile.d/modules.sh
source "$HOME/MQP/Torch/setup.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export TMPDIR="$MQP_RUN/comparison/tmp/$SLURM_JOB_ID"
export TRITON_CACHE_DIR="$MQP_RUN/comparison/triton-cache/$SLURM_JOB_ID"
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR"
"$MQP_PYTHON" -u "$MQP_COMPARISON/optimization_comparison.py" "$1" --out "$MQP_RUN" --shard "${SLURM_ARRAY_TASK_ID:-0}"
