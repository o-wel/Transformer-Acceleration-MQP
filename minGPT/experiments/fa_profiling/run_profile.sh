#!/usr/bin/env bash
#SBATCH --account=isp
#SBATCH --partition=academic
#SBATCH --qos=long
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --job-name=mqp-fa-profile
set -eo pipefail
source /etc/profile.d/modules.sh
source /etc/profile.d/30-set_modulepath.sh
source /home/sashazli/MQP/Torch/setup.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
TASK_ROOT=/home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT
export TMPDIR="$TASK_ROOT/experiments/fa_profiling/results/$SLURM_JOB_ID/tmp"
export TRITON_CACHE_DIR="$TASK_ROOT/experiments/fa_profiling/results/$SLURM_JOB_ID/triton-cache"
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR"
nvidia-smi
find /cm/shared/apps/cuda12.6/toolkit /cm/shared/apps/cuda-latest -maxdepth 6 -name ncu -type f -print > "$TMPDIR/ncu-paths.txt" 2>/dev/null || true
"$TASK_ROOT/experiments/ax_optimization/.venv/bin/python" -u "$TASK_ROOT/experiments/fa_profiling/profile_fa.py" --out "$TASK_ROOT/experiments/fa_profiling/results/$SLURM_JOB_ID"
"$TASK_ROOT/experiments/ax_optimization/.venv/bin/python" "$TASK_ROOT/experiments/fa_profiling/analyze_profile.py" "$TASK_ROOT/experiments/fa_profiling/results/$SLURM_JOB_ID"
NCU_BIN=$(head -n 1 "$TMPDIR/ncu-paths.txt")
if [ -n "$NCU_BIN" ]; then
  for TASK_WARPS in 8 4; do
    "$NCU_BIN" --profile-from-start off --kernel-name regex:_fwd --launch-count 1 --set full --export "$TASK_ROOT/experiments/fa_profiling/results/$SLURM_JOB_ID/ncu-fa$TASK_WARPS" "$TASK_ROOT/experiments/ax_optimization/.venv/bin/python" -u "$TASK_ROOT/experiments/fa_profiling/profile_fa.py" --out "$TASK_ROOT/experiments/fa_profiling/results/$SLURM_JOB_ID/ncu$TASK_WARPS" --kernel-only --warps "$TASK_WARPS" > "$TASK_ROOT/experiments/fa_profiling/results/$SLURM_JOB_ID/ncu$TASK_WARPS.log" 2>&1 || true
  done
fi
