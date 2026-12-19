#!/bin/bash
# EpiPEN's codec cache entries without the model (CPU only), on ionic: EpiPEN/tools/homography_build.py, one shard
# per array task. --mode: none (plain builds) | demote (Step 2) | epipen (Step 2 + Step 3).
#   sbatch --array=0-39 EpiPEN/slurm/homography_build.slurm --mode epipen \
#       --videos-file evaluation/splits/heldout_videos.txt --tc 32 16 8 --check --num-shards 40
# (the shard index comes from $SLURM_ARRAY_TASK_ID). Rerunning is safe: built entries are reused.
#SBATCH --job-name=homography-build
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
python EpiPEN/tools/homography_build.py "$@"
