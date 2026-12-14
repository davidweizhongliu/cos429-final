#!/bin/bash
# Della copy of scripts/evaluation/eval_mage_vl.slurm (same account, env and GPU) that runs holdstill/eval_holdstill.py:
# the partner's eval_mage_vl.py, unchanged, with HoldStill's token drop. Needs results/holdstill_entries/ (from
# holdstill/export_entries.py) copied into the Della checkout. From the repo root:
#   sbatch --array=0-7 holdstill/slurm/eval_holdstill_della.slurm --num-shards 8 --questions debiased \
#       --ids-file holdstill/splits/heldout_ids.txt --reader-fix --target-canvas 32
# Progress without a GPU:  python holdstill/eval_holdstill.py <same arguments> --merge-only
#SBATCH --job-name=holdstill-eval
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
python holdstill/eval_holdstill.py "$@"
