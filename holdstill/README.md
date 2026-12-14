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

## The method (code in this folder)

Drops Mage-VL tokens (2x2 blocks) that show content the model has already seen and that moved only because the camera
moved. Development videos only (`splits/dev_videos.txt`); Mage itself is not changed.

| File | Role |
|---|---|
| `geometry_encode.py` | re-encodes each video (x264, no B-frames, 1 reference) and extracts frame t-1 -> t motion vectors (`results/geometry/`) |
| `homography.py` | Step 2 geometry: one RANSAC homography per frame from the codec vectors, chained between sampled frames (`results/homography/`) |
| `fundamental.py` | Step 3: per-frame F from the codec vectors (MAGSAC++), fitted lazily where Step 2's motion check fails |
| `redundancy.py` | the decision: seen map + seen / looks-the-same / moved-with-the-camera checks per picked patch |
| `config.py` | all thresholds (final preset "B5-0" + Step 3) |
| `check_redundancy.py` | runs the method on Mage's real selections and writes tokens, review sheets, timings |
| `test_redundancy.py` | synthetic tests (final method and Step 2 alone) |
| `plot_geometry.py`, `plotstyle.py`, `make_split.py` | figures, plot style, the dev / held-out split |
| `entries.py` | the token-drop entry format, settings and tag (`holdstill-<hash>`) for Mage-VL's flexible-budget eval |
| `export_entries.py` | writes one entry per video and tc (`results/holdstill_entries/holdstill/<tag>/`), each checked offline with the partner's `token_drop.py` |
| `eval_holdstill.py` | runs the partner's `eval_mage_vl.py` (unchanged) with HoldStill's entries as the flexible source |
| `slurm/eval_holdstill.slurm`, `slurm/eval_holdstill_della.slurm` | GPU jobs for that, on ionic / on Della |

Run from the repo root with the mage env:

    python holdstill/geometry_encode.py --videos-file holdstill/splits/dev_videos.txt --workers 12 --threads 4
    python holdstill/homography.py --videos-file holdstill/splits/dev_videos.txt --workers 24
    python holdstill/test_redundancy.py
    python holdstill/check_redundancy.py --workers 24 --tag final --compare step3=false

Mage-VL eval with HoldStill's drops (entries first; the eval needs `--reader-fix`):

    python holdstill/export_entries.py --workers 24 [--split heldout]
    sbatch --array=0-7 holdstill/slurm/eval_holdstill.slurm --num-shards 8 --questions debiased \
        --ids-file holdstill/splits/dev_ids.txt --reader-fix --target-canvas 32
    python holdstill/eval_holdstill.py <same arguments> --merge-only     # progress, then merge

Experiments that were tried and not kept are in `../archive/` (see its README).
