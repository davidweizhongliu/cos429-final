#!/bin/bash
# Run a list of evaluations one after another with a single command. Run from the repo root on a login node:
#
#   evaluation/slurm/della/submit_queue.sh evaluation/baselines/baselines_debiased.txt
#   evaluation/slurm/della/submit_queue.sh --dry-run evaluation/baselines/baselines_debiased.txt
#
# The queue file has one run per line (submit_eval.sh arguments; # comments and blank lines ignored). Each call
# advances the queue by one step:
#   - runs already complete are skipped (submit_eval.sh's own check);
#   - the first incomplete run is submitted with submit_eval.sh, followed by a small job (queue_next.slurm) that
#     starts once every shard of that run has ended, successfully or not, and calls this script again;
#   - so the next run is submitted when the previous one finishes, and a run left incomplete (a shard timed out or
#     errored) is resubmitted, which only does the missing work. A run submitted MAX_ATTEMPTS times without
#     completing stops the queue.
# Why not submit everything at once with dependencies: gputest allows 25 queued jobs per user (array tasks count
# individually) and the six baselines have 72 shards. Here at most one run's shards plus one follow-up are queued.
# The follow-up job needs a GPU to be routed to gputest (the CPU queue was ~13 h); it uses it for about a minute.
#
# Safety:
#   - Everything from the first check to the last state write runs under a per-queue lock, so simultaneous calls
#     (two terminals, or a terminal and a follow-up job) cannot both submit.
#   - The evaluation job is recorded as soon as it is submitted, and its follow-up separately. Whenever the last
#     evaluation is still queued and no follow-up is active (its submission failed, or it was cancelled), the next
#     call attaches a new follow-up instead of submitting the evaluation again.
#   - Before submitting a run it counts all your queued jobs (array tasks individually) and needs room for the shards
#     plus the follow-up (QUEUE_MAX_JOBS, default 25). Without room it schedules a retry in 15 min instead.
#   - Every follow-up or retry job also needs a free slot. Inside a follow-up job it waits for one up to
#     QUEUE_WAIT_SEC (480 s, within the job's 10 min); from a terminal it doesn't wait. If none frees up it stops
#     with "restart the queue by hand", without changing the state.
#
# State: results/queues/<queue name>.log, tab-separated lines:
#   <time> eval <run> <eval job> <run arguments>      a run was submitted
#   <time> follow <run> <eval job> <follow-up job>     its follow-up was submitted ("retry" in place of an eval job:
#                                                      a delayed retry after a capacity check)
# Stop the queue: scancel --name=queue-<queue name>   (and scancel the running mage-eval jobs if wanted).
set -euo pipefail
MAX_ATTEMPTS=3
MAX_JOBS="${QUEUE_MAX_JOBS:-25}"

usage="usage: submit_queue.sh [--dry-run] <queue file>"
dry_run=()
queue=""
for arg in "$@"; do  # --dry-run may come before or after the queue file; anything else is an error
    case "$arg" in
        --dry-run) dry_run=(--dry-run) ;;
        -*) echo "submit_queue.sh: unknown option $arg; $usage" >&2; exit 2 ;;
        *) [[ -z "$queue" ]] || { echo "submit_queue.sh: one queue file only; $usage" >&2; exit 2; }
           queue="$arg" ;;
    esac
done
[[ -n "$queue" ]] || { echo "$usage" >&2; exit 2; }
[[ -f "$queue" ]] || { echo "submit_queue.sh: no such queue file: $queue" >&2; exit 2; }
[[ -f evaluation/eval_mage_vl.py ]] || { echo "submit_queue.sh: run from the repo root" >&2; exit 2; }
name=$(basename "$queue" .txt)
state="results/queues/$name.log"
mkdir -p results/queues logs

# Re-run this script under the per-queue lock (held until it exits).
if [[ -z "${QUEUE_LOCK_HELD:-}" ]]; then
    exec env QUEUE_LOCK_HELD=1 python3 evaluation/slurm/della/with_lock.py "results/queues/.$name.lock" \
        "$0" "${dry_run[@]}" "$queue"
fi
touch "$state"

queued() { [[ -n "$1" && -n "$(squeue -h -j "$1" 2>/dev/null)" ]]; }
now() { date '+%F %T'; }
in_use() { squeue -u "$USER" -h -r -o %i 2>/dev/null | wc -l; }

wait_for_slots() {  # <n>: succeed once n more jobs fit under MAX_JOBS. Inside a follow-up job, wait up to
    # QUEUE_WAIT_SEC (default 480 s, within its 10-min limit); from a terminal, don't wait.
    local n="$1" waited=0 limit=0
    [[ -n "${QUEUE_SELF_JOB:-}" ]] && limit="${QUEUE_WAIT_SEC:-480}"
    while [[ $(( $(in_use) + n )) -gt $MAX_JOBS ]]; do
        if [[ $waited -ge $limit ]]; then
            echo "submit_queue.sh: the job queue is full ($(in_use) of $MAX_JOBS in use, $n more needed); nothing" \
                 "submitted. Restart the queue by hand once jobs have finished: submit_queue.sh $queue" >&2
            return 1
        fi
        sleep 30; waited=$((waited + 30))
    done
}

submit_follow() {  # <run> <eval job or "retry"> [extra sbatch options]: submit and record a follow-up job
    local run="$1" eval_job="$2"; shift 2
    local follow
    wait_for_slots 1 || exit 1
    if ! follow=$(sbatch --parsable --job-name="queue-$name" "$@" evaluation/slurm/della/queue_next.slurm "$queue"); then
        echo "submit_queue.sh: the follow-up job could not be submitted. Call this script again to attach one." >&2
        exit 1
    fi
    printf '%s\tfollow\t%s\t%s\t%s\n' "$(now)" "$run" "$eval_job" "${follow%%;*}" >>"$state"
    echo "follow-up job ${follow%%;*} ($*)"
}

# 1. A follow-up is already queued (and it is not this job): the queue is advancing; do nothing.
last_follow=$(awk -F'\t' '$2 == "follow" {id = $5} END {print id}' "$state")
if [[ "$last_follow" != "${QUEUE_SELF_JOB:-}" ]] && queued "$last_follow"; then
    echo "queue $name is already running: follow-up job $last_follow is queued; nothing submitted"
    exit 0
fi

# 2. The last evaluation is still queued but no follow-up is active (step 1): its follow-up failed to submit or was
#    cancelled. Attach a new one rather than submitting the evaluation again.
read -r last_run last_eval < <(awk -F'\t' '$2 == "eval" {r = $3; e = $4} END {print r, e}' "$state") || true
if [[ -n "${last_eval:-}" ]] && queued "$last_eval"; then
    echo "evaluation job $last_eval (run $last_run) is queued without an active follow-up; attaching one"
    if [[ ${#dry_run[@]} -gt 0 ]]; then echo "(dry run: nothing submitted)"; exit 0; fi
    submit_follow "$last_run" "$last_eval" --dependency="afterany:$last_eval"
    exit 0
fi

# 3. Advance: submit the first incomplete run.
mapfile -t runs < <(grep -vE '^\s*(#|$)' "$queue")
echo "queue $name: ${#runs[@]} runs"
for i in "${!runs[@]}"; do
    read -r -a run_args <<<"${runs[$i]}"
    n=$((i + 1))
    check=$(evaluation/slurm/della/submit_eval.sh --dry-run "${run_args[@]}" 2>&1) || {
        echo "$check"; echo "submit_queue.sh: run $n fails its checks; queue stopped" >&2; exit 1; }
    if grep -q "nothing to submit" <<<"$check"; then
        echo "run $n complete: ${runs[$i]}"
        continue
    fi
    attempts=$(awk -F'\t' -v n="$n" '$2 == "eval" && $3 == n' "$state" | wc -l)
    if [[ $attempts -ge $MAX_ATTEMPTS ]]; then
        echo "submit_queue.sh: run $n was submitted $attempts times and is still incomplete; queue stopped." >&2
        echo "Check its logs, fix, then call this script again after deleting its lines from $state." >&2
        exit 1
    fi
    # Capacity: this run's jobs (records job if any + shards) + its follow-up, on top of everything queued now.
    need=$(( $(grep -cE '^\+ sbatch' <<<"$check") - 1 ))  # sbatch lines in the dry run, minus the eval line...
    shards=$(sed -n 's/^evaluation job: DRYRUN (\([0-9]*\) shard.*/\1/p' <<<"$check")
    need=$(( need + shards + 1 ))                          # ...plus one job per shard, plus the follow-up
    have=$(squeue -u "$USER" -h -r -o %i 2>/dev/null | wc -l)
    echo "run $n: needs $need job slots; $have of $MAX_JOBS in use"
    if [[ $((have + need)) -gt $MAX_JOBS ]]; then
        echo "not enough room for run $n; retrying in 15 min"
        if [[ ${#dry_run[@]} -gt 0 ]]; then echo "(dry run: nothing submitted)"; exit 0; fi
        submit_follow "$n" retry --begin=now+15minutes
        exit 0
    fi
    echo "run $n: submitting (attempt $((attempts + 1)) of $MAX_ATTEMPTS): ${runs[$i]}"
    out=$(evaluation/slurm/della/submit_eval.sh "${dry_run[@]}" "${run_args[@]}" 2>&1) || { echo "$out"; exit 1; }
    echo "$out" | grep -E "^\+ sbatch|job:" || true
    if [[ ${#dry_run[@]} -gt 0 ]]; then
        echo "+ sbatch --dependency=afterany:<evaluation job> --job-name=queue-$name evaluation/slurm/della/queue_next.slurm $queue"
        echo "(dry run: nothing submitted)"
        exit 0
    fi
    eval_job=$(sed -n 's/^evaluation job: \([0-9]*\).*/\1/p' <<<"$out")
    [[ -n "$eval_job" ]] || { echo "$out"; echo "submit_queue.sh: could not read the evaluation job id" >&2; exit 1; }
    printf '%s\teval\t%s\t%s\t%s\n' "$(now)" "$n" "$eval_job" "${runs[$i]}" >>"$state"  # recorded before the follow-up
    submit_follow "$n" "$eval_job" --dependency="afterany:$eval_job"
    exit 0
done
echo "queue $name: all ${#runs[@]} runs complete"
