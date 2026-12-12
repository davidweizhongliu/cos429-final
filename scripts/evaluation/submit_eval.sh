#!/bin/bash
# Submit one evaluation: the per-video records first (CPU job), then the evaluation shards (GPU job array), which
# start only if the records job succeeds. Run from the repo root on a login node:
#
#   scripts/evaluation/submit_eval.sh --shards 8 --questions debiased --codec-engine dcvc-rt --target-canvas 32
#   scripts/evaluation/submit_eval.sh --dry-run --shards 1 --questions debiased --target-canvas 32
#
#   --shards N       number of GPU shards (default 1); do not also pass --num-shards
#   --gpu-time T     time limit of each GPU shard (default: the job script's 02:00:00). On Della, 00:30:00 or less
#                    runs in the gputest partition, which usually starts at once (at most 3 such jobs per user)
#   --pli            use PLI's H100s (account pli_x) instead of Della's A100s (account karthikn)
#   --no-records-job don't submit the CPU job; the shards build missing per-video records themselves (~6-17 s of
#                    GPU-job time per new video). For small runs, or when the CPU queue is slow
#   --dry-run        check everything and print the sbatch commands without submitting
#   everything else is passed unchanged to eval_mage_vl.py (and to video_records.py, which uses only the
#   question-selection options)
#
# Before submitting it runs, on this node and without a GPU:
#   1. eval_mage_vl.py <args> --merge-only: catches bad arguments, and a results folder started with other settings,
#      before anything is queued; if every question is already answered it submits nothing.
#   2. video_records.py --count-missing: the CPU job is skipped when every video already has its records.
# Two separate jobs because one Slurm job has one resource request: the CPU step would otherwise hold GPUs.
# Resubmitting the same command is safe (both steps skip finished work).
set -euo pipefail

shards=1
dry_run=0
gpu_opts=()
records_job_wanted=1
args=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --shards) shards="$2"; shift 2 ;;
        --shards=*) shards="${1#*=}"; shift ;;
        --dry-run) dry_run=1; shift ;;
        --gpu-time) gpu_opts+=(--time="$2"); shift 2 ;;
        --gpu-time=*) gpu_opts+=(--time="${1#*=}"); shift ;;
        --no-records-job) records_job_wanted=0; shift ;;
        --pli) gpu_opts+=(--account=pli_x --partition=pli --qos=pli-low --gres=gpu:1); shift ;;
        --num-shards|--num-shards=*|--shard|--shard=*|--merge-only)
            echo "submit_eval.sh: use --shards N; $1 is set by this script" >&2; exit 2 ;;
        *) args+=("$1"); shift ;;
    esac
done
if ! [[ "$shards" =~ ^[1-9][0-9]*$ ]]; then
    echo "submit_eval.sh: --shards must be a positive integer (got '$shards')" >&2; exit 2
fi
if [[ ! -f scripts/evaluation/eval_mage_vl.py ]]; then
    echo "submit_eval.sh: run from the repo root" >&2; exit 2
fi

source /usr/licensed/anaconda3/2026.7.1/etc/profile.d/conda.sh
conda activate /scratch/gpfs/KARTHIKN/dl3533/conda/envs/mage
export HF_HOME=/scratch/gpfs/KARTHIKN/dl3533/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p logs

echo "== check: eval_mage_vl.py --merge-only"
preflight=$(python scripts/evaluation/eval_mage_vl.py "${args[@]}" --num-shards "$shards" --merge-only 2>&1) || {
    echo "$preflight"; echo "submit_eval.sh: check failed, nothing submitted" >&2; exit 1; }
echo "$preflight" | grep -E "^(progress|video records|unanswered|complete)" || true
if grep -q "^complete:" <<<"$preflight"; then
    echo "every question is already answered; nothing to submit"; exit 0
fi

echo "== check: per-video records"
missing=$(python scripts/evaluation/video_records.py "${args[@]}" --count-missing)
echo "videos without records: $missing"

submit() {  # print the command; run it unless --dry-run; echo the job id
    echo "+ sbatch $*" >&2
    if [[ $dry_run -eq 1 ]]; then echo "DRYRUN"; else sbatch --parsable "$@"; fi
}

dependency=()
if [[ "$missing" -gt 0 && $records_job_wanted -eq 0 ]]; then
    echo "no records job (--no-records-job): the shards build the $missing missing record(s)"
elif [[ "$missing" -gt 0 ]]; then
    records_job=$(submit scripts/evaluation/video_records.slurm "${args[@]}")
    echo "records job: $records_job"
    # afterok: shards wait for a successful records job; if it fails, Slurm cancels them instead of leaving them
    # pending forever.
    dependency=(--dependency="afterok:${records_job%%;*}" --kill-on-invalid-dep=yes)
fi

array=()
if [[ "$shards" -gt 1 ]]; then
    array=(--array="0-$((shards - 1))")
fi
eval_job=$(submit "${array[@]}" "${gpu_opts[@]}" "${dependency[@]}" scripts/evaluation/eval_mage_vl.slurm \
    --num-shards "$shards" "${args[@]}")
echo "evaluation job: $eval_job ($shards shard(s))"
if [[ $dry_run -eq 0 ]]; then
    echo "watch: squeue -u $USER    progress: python scripts/evaluation/eval_mage_vl.py ${args[*]} --num-shards $shards --merge-only"
fi
