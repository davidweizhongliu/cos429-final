#!/bin/bash
# HoldStill's fixed-budget codec cache entries (CPU only): holdstill/build_fixed.py, one shard per array task.
#   sbatch --array=0-9 holdstill/slurm/build_fixed.slurm --videos-file evaluation/splits/heldout_videos.txt \
#       --tc 32 16 8 --num-shards 10 [--step2-only]
#SBATCH --job-name=holdstill-fixed-build
#SBATCH --account=allcs
#SBATCH --partition=all,cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:59:00
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
source evaluation/slurm/ionic/env.sh
export ONLINE_CODEC_CACHE_DIR="$PWD/cache/online_codec"
echo "host: $(hostname)  job: $SLURM_JOB_ID  array task: ${SLURM_ARRAY_TASK_ID:-none}  args: $*"
python holdstill/build_fixed.py "$@"
