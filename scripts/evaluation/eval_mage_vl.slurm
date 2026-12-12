#!/bin/bash
# Evaluate Mage-VL on VSI-Bench questions. All arguments are passed to eval_mage_vl.py.
# GPU: Della's A100s under account karthikn (gres type a100 keeps MIG slices out). Slurm picks the partition: jobs of
# 30 min or less go to gputest (at most 3 running per user), longer ones to gpu. To use PLI's H100s instead:
#   sbatch --account=pli_x --partition=pli --qos=pli-low --gres=gpu:1 scripts/evaluation/eval_mage_vl.slurm ...
# (or submit_eval.sh --pli). Timings (logging item 8) depend on the GPU, so keep runs to be compared on one type.
# Submit from the repo root.
#
# One job:
#   sbatch scripts/evaluation/eval_mage_vl.slurm --questions debiased --target-canvas 32
#
# Split into concurrent shards with a job array (one GPU per shard; videos are dealt round-robin):
#   sbatch --array=0-7 scripts/evaluation/eval_mage_vl.slurm --num-shards 8 --questions debiased \
#       --codec-engine dcvc-rt --target-canvas 32
#
# Rerunning is safe. If any shard ran out of time or hit errors, submit the exact same command again: answered
# questions are skipped and finished shards exit at once. To resubmit only some shards: --array=3,5 (same
# --num-shards). The shard that answers the run's last question writes results/<run>/predictions.jsonl and
# summary.json. Check progress without a GPU:
#   python scripts/evaluation/eval_mage_vl.py <same arguments> --merge-only
#SBATCH --job-name=mage-eval
#SBATCH --account=karthikn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail

source /usr/licensed/anaconda3/2026.7.1/etc/profile.d/conda.sh
conda activate /scratch/gpfs/KARTHIKN/dl3533/conda/envs/mage

# Compute nodes have no internet: use the prefetched weights; skip optional Hub kernels.
export HF_HOME=/scratch/gpfs/KARTHIKN/dl3533/hf_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export USE_HUB_KERNELS=NO
# Codec preprocessing (canvases + patch positions) is cached per video and setting; keep it with the project.
# Mage builds each entry in a temporary folder and renames it when done, so a killed job leaves no partial entry.
export ONLINE_CODEC_CACHE_DIR="$PWD/cache/online_codec"

echo "host: $(hostname)  job: $SLURM_JOB_ID  array task: ${SLURM_ARRAY_TASK_ID:-none}  args: $*"
python scripts/evaluation/eval_mage_vl.py "$@"
