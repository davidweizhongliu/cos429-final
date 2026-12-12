#!/bin/bash
#SBATCH --job-name=video-records
#SBATCH --account=karthikn
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Build the per-video records shared by all runs (run logging items 1-3: video info, macroblock bit cost, motion
# vectors) under results/per_video/. CPU only, one video per CPU. Videos that already have records are skipped, so
# rerunning is safe. Takes eval_mage_vl.py's arguments (only --questions, --ids-file, --limit and
# --video-records-dir matter here). Submit from the repo root:
#   sbatch scripts/evaluation/video_records.slurm --questions debiased
# Usually submitted by submit_eval.sh, ahead of the evaluation shards.
# Sizing: ~6-17 s and ~10-25 MB per video, ~1.5 GB of memory per worker for the longest videos; the debiased set
# (~274 videos) takes about 7 min with 8 CPUs.
set -euo pipefail
source /usr/licensed/anaconda3/2026.7.1/etc/profile.d/conda.sh
conda activate /scratch/gpfs/KARTHIKN/dl3533/conda/envs/mage
echo "host: $(hostname)  job: $SLURM_JOB_ID  cpus: $SLURM_CPUS_PER_TASK  args: $*"
python scripts/evaluation/video_records.py "$@"
