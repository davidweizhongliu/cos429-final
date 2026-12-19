#!/bin/bash
# Mage-VL with HoldStill's token drop on ionic: holdstill/eval_holdstill.py (eval_mage_vl.py with HoldStill as the
# method). Same arguments as eval_mage_vl.py, plus --reader-fix (required), --budget flexible|fixed and --step2-only;
# entries from holdstill/export_entries.py. GPU: one A6000 (see evaluation/slurm/ionic/eval_mage_vl.slurm).
#   sbatch --array=0-7 holdstill/slurm/eval_holdstill.slurm --num-shards 8 --questions debiased \
#       --ids-file evaluation/splits/heldout_ids.txt --reader-fix --target-canvas 32
# Progress without a GPU:  python holdstill/eval_holdstill.py <same arguments> --merge-only
#SBATCH --job-name=holdstill-eval
#SBATCH --account=allcs
#SBATCH --partition=all,cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a6000:1
#SBATCH --mem=32G
#SBATCH --time=00:59:00
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
source evaluation/slurm/ionic/env.sh
# Codec preprocessing cache (canvases + patch positions), per video and setting; kept with the project.
export ONLINE_CODEC_CACHE_DIR="$PWD/cache/online_codec"

echo "host: $(hostname)  job: $SLURM_JOB_ID  array task: ${SLURM_ARRAY_TASK_ID:-none}  args: $*"
python holdstill/eval_holdstill.py "$@"
