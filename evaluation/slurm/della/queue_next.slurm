#!/bin/bash
#SBATCH --job-name=queue-next
#SBATCH --account=karthikn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out
# Follow-up job of submit_queue.sh: starts once a run's shards have all ended and advances the queue (submits the
# next run, or resubmits an incomplete one). Not meant to be submitted by hand. The GPU is only there so Slurm routes
# this short job to gputest, which starts at once; the CPU partition's queue was ~13 h. Uses it for about a minute.
set -euo pipefail
echo "host: $(hostname)  job: $SLURM_JOB_ID  queue: $1"
export QUEUE_SELF_JOB="$SLURM_JOB_ID"
# Jobs submitted from inside a job would otherwise inherit this job's Slurm settings.
unset $(compgen -v | grep -E '^(SLURM|SBATCH)_') || true
unset QUEUE_LOCK_HELD  # inherited from the submitting script; this job must take the queue lock itself
evaluation/slurm/della/submit_queue.sh "$1"
