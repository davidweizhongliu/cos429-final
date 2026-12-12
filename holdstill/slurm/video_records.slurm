#!/bin/bash
# Build the per-video records shared by all runs (logging items 1-3: video info, macroblock bit cost, motion
# vectors) under results/per_video/, on ionic. CPU only, one video per CPU; videos with records are skipped.
# Ionic version of scripts/evaluation/video_records.slurm; takes eval_mage_vl.py's arguments (only --questions,
# --ids-file, --limit and --video-records-dir matter). Submit from the repo root:
#   sbatch holdstill/slurm/video_records.slurm --questions debiased
# Sizing (from Della): ~6-17 s and ~10-25 MB per video, ~1.5 GB memory per worker; debiased (~274 videos) ~7 min.
#SBATCH --job-name=video-records
#SBATCH --account=allcs
#SBATCH --partition=all,cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source holdstill/slurm/env.sh
echo "host: $(hostname)  job: $SLURM_JOB_ID  cpus: $SLURM_CPUS_PER_TASK  args: $*"
python scripts/evaluation/video_records.py "$@"
