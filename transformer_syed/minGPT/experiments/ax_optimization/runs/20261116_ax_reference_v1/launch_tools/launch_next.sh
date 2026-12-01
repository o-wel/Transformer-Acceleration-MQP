#!/usr/bin/env bash
#SBATCH --account=isp
#SBATCH --partition=academic
#SBATCH --qos=long
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --job-name=ax-submit-next
set -eo pipefail
source /etc/profile.d/modules.sh
source /etc/profile.d/30-set_modulepath.sh
source "$HOME/MQP/Torch/setup.sh"
"$MQP_AX_PYTHON" "$(dirname "$0")/launch_next.py" "$1" "$2"
