# holdstill/

Hellen's working folder on branch `dev2`. Runs on Princeton CS's **ionic** cluster (Slurm account `allcs`), not
Della. Everything else in the repo (`scripts/evaluation/*.py`, `results/` layout, VSI-Bench scoring) is shared and
used unchanged.

## Setup on ionic

Follow the top-level [README](../README.md) setup with these changes:

| Step | Ionic |
|---|---|
| 2. Environment | `/n/fs/scratch/hl9442/conda/envs/mage`. Ionic has no system CUDA, so `causal-conv1d`/`mamba-ssm` need `conda install -c conda-forge "cuda-nvcc=13.0"` in the env and `CUDA_HOME=$CONDA_PREFIX` before `pip install`. Keep `CONDA_PKGS_DIRS` and `PIP_CACHE_DIR` on scratch (home quota is ~5 GB). |
| 3. Weights | `HF_HOME=/n/fs/scratch/hl9442/hf_cache`; snapshot `d88b153` (same as the baselines). |
| 5–6. Jobs | Use the scripts in `slurm/` below instead of `scripts/tests/` and `scripts/evaluation/*.slurm`. |

## `slurm/`

Ionic versions of the Della job scripts: account `allcs`, partitions `all,cs`, one A6000 (48 GB) by default.
Submit everything from the repo root.

| File | Ionic version of | Use |
|---|---|---|
| `env.sh` | the paths in each Della script | conda env, `HF_HOME`, offline settings; `source holdstill/slurm/env.sh` in a login shell too |
| `smoke_mage_vl.slurm` | `scripts/tests/smoke_mage_vl.slurm` | `sbatch holdstill/slurm/smoke_mage_vl.slurm` |
| `eval_mage_vl.slurm` | `scripts/evaluation/eval_mage_vl.slurm` | one evaluation job or shard array; arguments go to `eval_mage_vl.py` |
| `video_records.slurm` | `scripts/evaluation/video_records.slurm` | per-video records (CPU) |
| `submit_eval.sh` | `scripts/evaluation/submit_eval.sh` | records job + shards in one command; `--gpu TYPE` instead of `--pli` |

Not ported: `submit_queue.sh` / `queue_next.slurm`, which work around Della's `gputest` queue limits.

GPU types: `a6000` (default), `a100`, `a40`, `l40`, `a5000`, `rtx_3090`. A plain `--gres=gpu:1` can land on an RTX
2080 Ti (11 GB), which is too small. Timings are logged per question, so keep runs you compare on one GPU type.
