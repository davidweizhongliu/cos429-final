#!/bin/bash
# HoldStill's drop decisions as token-drop entries (CPU only): holdstill/export_entries.py with the given arguments.
#   sbatch holdstill/slurm/export_entries.slurm --split heldout [--step2-only]
#SBATCH --job-name=holdstill-export
#SBATCH --account=allcs
#SBATCH --partition=all,cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=00:59:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source evaluation/slurm/ionic/env.sh
echo "host: $(hostname)  job: $SLURM_JOB_ID  args: $*"
python holdstill/export_entries.py --workers "$SLURM_CPUS_PER_TASK" "$@"
