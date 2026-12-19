#!/bin/bash
# Smoke test on ionic: run the three Mage-VL README examples (image, frame-sampled video, codec video) on one GPU.
# Ionic version of evaluation/slurm/della/smoke_mage_vl.slurm. Submit from the repo root:
#   sbatch evaluation/slurm/ionic/smoke_mage_vl.slurm
#SBATCH --job-name=mage-smoke
#SBATCH --account=allcs
#SBATCH --partition=all,cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a6000:1
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source evaluation/slurm/ionic/env.sh

echo "host: $(hostname)  job: $SLURM_JOB_ID  gpus: $CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; print('torch', torch.__version__, 'cuda ok:', torch.cuda.is_available())"

cd Mage
EX=mage_vl/assets/examples

echo; echo "=== image ==="
python mage_vl/inference_base.py --mode offline \
  --image $EX/dog.jpg --question "Describe this image in detail."

echo; echo "=== video: frame sampling ==="
python mage_vl/inference_base.py --mode offline \
  --video $EX/soccer-broadcast.mp4 --video-backend frames --num-frames 32 \
  --question "Describe this video."

echo; echo "=== video: traditional codec ==="
python mage_vl/inference_base.py --mode offline \
  --video $EX/soccer-broadcast.mp4 --video-backend codec --codec-engine traditional --num-frames 32 \
  --question "Describe this video."

echo; echo "done"
