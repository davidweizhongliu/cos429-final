#!/bin/bash
# Phase A of the homography method (DESIGN.md, Decisions): measure only, on a list of development videos, at
# tc32/16/8. No model, no questions, nothing demoted. Job array: each task takes every N-th video.
#
#   per video and tc: plain reader-fixed build (reused if cached), measure build, invariant check against the
#   plain build, inspection pictures (results/homography_inspect/<entry>/)
#
# Per-build summaries: results/homography_builds/{none,measure-<hash>}.shard<i>of<N>.jsonl. Rerunning is safe:
# built entries are reused. The GPU is not used; asking for one routes these 30-min tasks to gputest.
# Submit from the repo root, with the array size = the number of shards:
#   sbatch --array=0-3 scripts/evaluation/homography/phase_a.slurm holdstill/splits/dev_videos.txt
#SBATCH --job-name=homography-phaseA
#SBATCH --account=karthikn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%A_%a.out

set -uo pipefail  # no -e: a failed video is reported, and the later steps still run

videos=${1:?usage: sbatch --array=0-<N-1> phase_a.slurm <videos file>}
shards=${SLURM_ARRAY_TASK_COUNT:-1}
shard=${SLURM_ARRAY_TASK_ID:-0}

source /usr/licensed/anaconda3/2026.7.1/etc/profile.d/conda.sh
conda activate /scratch/gpfs/KARTHIKN/dl3533/conda/envs/mage

export HF_HOME=/scratch/gpfs/KARTHIKN/dl3533/hf_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export USE_HUB_KERNELS=NO
export ONLINE_CODEC_CACHE_DIR="$PWD/cache/online_codec"

P=scripts/evaluation/homography
echo "host: $(hostname)  job: ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}  shard $shard of $shards  videos: $videos"
status=0
python $P/homography_build.py --mode none --videos-file "$videos" --tc 32 16 8 \
    --num-shards "$shards" --shard "$shard" || status=1
python $P/homography_build.py --mode measure --videos-file "$videos" --tc 32 16 8 \
    --num-shards "$shards" --shard "$shard" --check --inspect 12 || status=1
echo "== done (status $status)"
exit $status
