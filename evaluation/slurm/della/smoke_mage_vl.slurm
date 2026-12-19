#!/bin/bash
# Smoke test: run the three Mage-VL README examples (image, frame-sampled video, codec video) on one GPU.
# Submit from the repo root:  sbatch evaluation/slurm/della/smoke_mage_vl.slurm
#SBATCH --job-name=mage-smoke
#SBATCH --account=pli_x
#SBATCH --partition=pli
#SBATCH --qos=pli-low
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

source /usr/licensed/anaconda3/2026.7.1/etc/profile.d/conda.sh
conda activate /scratch/gpfs/KARTHIKN/dl3533/conda/envs/mage

# Compute nodes have no internet: use the weights prefetched into the scratch HF cache.
export HF_HOME=/scratch/gpfs/KARTHIKN/dl3533/hf_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# transformers otherwise fetches optional speed-up kernels from the Hub at load time, which fails offline.
export USE_HUB_KERNELS=NO

echo "host: $(hostname)  job: $SLURM_JOB_ID  gpus: $CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total --format=csv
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
