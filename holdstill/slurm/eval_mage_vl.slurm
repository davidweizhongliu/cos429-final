#!/bin/bash
# Evaluate Mage-VL on VSI-Bench questions on ionic. All arguments are passed to scripts/evaluation/eval_mage_vl.py.
# Ionic version of scripts/evaluation/eval_mage_vl.slurm (same arguments, same results/ layout).
# GPU: one A6000 (48 GB) by default. Timings (logging item 8) depend on the GPU, so keep runs you compare on one
# type. Another type: sbatch --gres=gpu:l40:1 ... (A100/A40/L40/A5000/RTX 3090 work; not RTX 2080 Ti, too small).
# Submit from the repo root (or use holdstill/slurm/submit_eval.sh).
#
# One job:
#   sbatch holdstill/slurm/eval_mage_vl.slurm --questions debiased --target-canvas 32
# Concurrent shards (job array, one GPU each):
#   sbatch --array=0-7 holdstill/slurm/eval_mage_vl.slurm --num-shards 8 --questions debiased --target-canvas 32
# Rerunning the exact same command is safe: answered questions are skipped, finished shards exit at once.
# Progress without a GPU:  python scripts/evaluation/eval_mage_vl.py <same arguments> --merge-only
#SBATCH --job-name=mage-eval
#SBATCH --account=allcs
#SBATCH --partition=all,cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a6000:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
source holdstill/slurm/env.sh
# Codec preprocessing cache (canvases + patch positions), per video and setting; kept with the project.
export ONLINE_CODEC_CACHE_DIR="$PWD/cache/online_codec"

echo "host: $(hostname)  job: $SLURM_JOB_ID  array task: ${SLURM_ARRAY_TASK_ID:-none}  args: $*"
python scripts/evaluation/eval_mage_vl.py "$@"
