# cos429-final

Camera-motion-aware token reuse for codec-based video language models (COS 429 final project).

When the camera moves, a codec-based video model such as Mage-VL spends visual tokens on scenery it has already seen.
Both methods here find those patches from geometry and drop them, without training anything:

| | **EpiPEN** ([EpiPEN/](EpiPEN/)) | **HoldStill** ([holdstill/](holdstill/)) |
|---|---|---|
| Geometry | SIFT + MAGSAC++ homography from each sampled frame straight to its group's keyframe | codec motion vectors: one homography per video frame, chained between sampled frames |
| Step 2 (homography) | a block is redundant if it matches the warped keyframe (per-video Otsu cutoff) | a patch is redundant if one earlier frame covers it, looks the same there, and it moved with the camera on every step in between |
| Step 3 (parallax) | fundamental matrix from the same matches; search along the epipolar line for a match | fundamental matrix from the motion vectors, used where the homography motion check fails |

**Results: [RESULTS.md](RESULTS.md).** In short: up to 7.5% (EpiPEN) and 4.7% (HoldStill) fewer visual tokens on
VSI-Bench, with no measurable change in accuracy.

EpiPEN's design, decisions and journal are in [DESIGN.md](DESIGN.md); the original pitch is in
[project_description.md](project_description.md).

## Layout

| Path | What it is |
|---|---|
| [`EpiPEN/`](EpiPEN/README.md) | The EpiPEN method: Step 2 (`homography/`), Step 3 (`epipen_*.py`), its settings, checks and run lists. |
| [`holdstill/`](holdstill/README.md) | The HoldStill method: preprocessing, decision, export and eval scripts. |
| `evaluation/` | Shared by both: the VSI-Bench runner and scorer, token dropping inside Mage-VL, run logging, the comparison script, the baselines, the development / held-out split, the comparison results, and job scripts for Della and ionic. |
| [`RESULTS.md`](RESULTS.md) | All final results. |
| `Mage/` | Submodule: [microsoft/Mage](https://github.com/microsoft/Mage) (MIT). Mage-VL is the model we build on. |
| `VSI-Bench/` | Submodule: [nyu-visionx/VSI-Bench](https://huggingface.co/datasets/nyu-visionx/VSI-Bench) (Apache-2.0), the evaluation set of egocentric indoor videos. |
| `results/`, `cache/`, `logs/` | Run outputs, Mage's codec cache and Slurm logs (not tracked). |

HoldStill also uses two parts of EpiPEN's code: the fixed-budget demotion inside Mage's build
(`EpiPEN/homography/homography_demotion.py`) and its entry check (`EpiPEN/tools/homography_check.py`).

Only code used for the final evaluation is kept. Exploratory scripts, plots and the settings that were not chosen are in
the git history (commit `d44a1e3` and earlier).

## Setup

Written for Della (`della-pli` login node, H100 compute nodes); differences on ionic are listed
[below](#setup-on-ionic). Steps 1–5 need internet and run on the login node; Slurm compute nodes have no internet, so
everything they use must be downloaded first.

### 1. Clone with submodules

```bash
cd /scratch/gpfs/KARTHIKN/$USER
git clone --recurse-submodules https://github.com/davidweizhongliu/cos429-final
cd cos429-final
# in an existing clone instead:  git submodule update --init
```

### 2. Python environment

```bash
conda create -y -p /scratch/gpfs/KARTHIKN/$USER/conda/envs/mage python=3.11
conda activate /scratch/gpfs/KARTHIKN/$USER/conda/envs/mage

# torch 2.10 for CUDA 13: the newest version with prebuilt mamba-ssm / causal-conv1d wheels
pip install "torch==2.10.*" "torchvision==0.25.*" --index-url https://download.pytorch.org/whl/cu130

# CUDA extensions: --no-build-isolation lets their setup see torch; they download prebuilt wheels, no compiling
pip install ninja packaging wheel
pip install --no-build-isolation causal-conv1d mamba-ssm

# the rest of Mage-VL's requirements, minus flash-attn (not needed, see Log)
pip install -r <(grep -vE '^flash-attn' Mage/mage_vl/requirements.txt)

# full FFmpeg with native H.264/HEVC decoders (Della's system ffmpeg cannot decode H.264)
conda install -y -c conda-forge ffmpeg

# to read the VSI-Bench parquet subsets; pinned because codec-video-prep needs numpy<2
pip install "numpy==1.26.4" "pandas<3" "pyarrow<20"

# PyAV, for the motion-vector records (run logging item 3); bundles its own FFmpeg, used by nothing else here
pip install "av==18.1.1"

# scikit-image (EpiPEN's Otsu cutoff) and PyYAML (the settings files); numpy pinned again so pip cannot upgrade it
pip install "scikit-image==0.26.0" "pyyaml==6.0.4" "numpy==1.26.4"
```

Check:

```bash
python -c "import torch, mamba_ssm, causal_conv1d, transformers; print(torch.__version__, transformers.__version__)"
# expect 2.10.0+cu130 and 5.27.0
ffmpeg -hide_banner -decoders | grep -E ' (h264|hevc) '   # both should be listed
which ffprobe cv-preinfer                                  # both inside the env
python -c "import numpy, skimage, cv2; print(numpy.__version__, skimage.__version__, cv2.__version__)"
# expect 1.26.4, 0.26.0 and 4.11.0 (OpenCV comes with Mage's requirements; SIFT and MAGSAC++ are in it)
python -c "import yaml; print(yaml.__version__)"   # expect 6.0.4
```

### 3. Mage-VL weights

Keep the Hugging Face cache on scratch (home quota is small) and download the model (10.85 GB):

```bash
export HF_HOME=/scratch/gpfs/KARTHIKN/$USER/hf_cache   # add to ~/.bashrc
hf download microsoft/Mage-VL
```

### 4. VSI-Bench videos

The submodule holds the question files; the videos are git-lfs zips (about 5.7 GB):

```bash
cd VSI-Bench
git lfs pull
for z in arkitscenes scannet scannetpp; do unzip -q -n $z.zip; done
printf 'arkitscenes/\nscannet/\nscannetpp/\n' >> "$(git rev-parse --git-dir)/info/exclude"   # keep videos out of git
cd ..
```

Check: `arkitscenes/` 150 videos, `scannet/` 312, `scannetpp/` 50. `test.jsonl` (the `full` config) has 5,130
questions over 288 scenes, and every referenced video should exist. The `debiased` and `pruned` configs are
`test_debiased.parquet` and `test_pruned.parquet`.

### 5. Inference smoke test

```bash
mkdir -p logs
sbatch evaluation/slurm/della/smoke_mage_vl.slurm
```

It runs the three examples from `Mage/mage_vl/README.md` (image, frame-sampled video, traditional-codec video) on one
H100 and takes under 2 minutes. Each prints a description; compare with the sample outputs in that README.
The script has our env and cache paths and the `pli_x` account hard-coded; edit them if yours differ.

Offline settings the job needs (copy these into any Mage-VL job):

```bash
export HF_HOME=/scratch/gpfs/KARTHIKN/$USER/hf_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # compute nodes have no internet
export USE_HUB_KERNELS=NO                        # otherwise transformers tries to download kernels at load time
```

### Setup on ionic

Job scripts for Princeton CS's ionic cluster are in `evaluation/slurm/ionic/` (shared) and `holdstill/slurm/`. They use
account `allcs`, partitions `all,cs` and one A6000, and take their paths from `evaluation/slurm/ionic/env.sh`, which can
also be sourced in a login shell. Differences to the steps above:

| Step | Ionic |
|---|---|
| 2. Environment | Ionic has no system CUDA: run `conda install -c conda-forge "cuda-nvcc=13.0"` in the env and set `CUDA_HOME=$CONDA_PREFIX` before installing `causal-conv1d` and `mamba-ssm`. Keep `CONDA_PKGS_DIRS` and `PIP_CACHE_DIR` on scratch (home quota is about 5 GB). scikit-image is installed outside the env (`pip install --no-deps --target`) and added through `PYTHONPATH` in `env.sh`. |
| 3. Weights | `HF_HOME=/n/fs/scratch/hl9442/hf_cache`, snapshot `d88b153` (same as on Della). |
| 5. Smoke test | `sbatch evaluation/slurm/ionic/smoke_mage_vl.slurm` |

- Ask for a GPU type: a plain `--gres=gpu:1` can land on an 11 GB RTX 2080 Ti, which is too small. Keep runs you compare
  on one type.
- Add `--exclude=node915`: that node has no `/usr/local/anaconda3`, so `env.sh` fails there (seen 2026-12-19).

## Evaluate on VSI-Bench

Submit everything from the repo root. This section covers the runner and the baselines; how to run each method is in
[EpiPEN/README.md](EpiPEN/README.md) and [holdstill/README.md](holdstill/README.md).

**On ionic**

```bash
# the baseline of RESULTS.md (repeat with --target-canvas 16 and 8)
args="--num-shards 8 --questions debiased --ids-file evaluation/splits/heldout_ids.txt --reader-fix --target-canvas 32"
sbatch --array=0-7 evaluation/slurm/ionic/eval_mage_vl.slurm $args
python evaluation/eval_mage_vl.py $args --merge-only        # progress; writes the score once everything is answered

# compare two finished runs (paired bootstrap over videos)
python evaluation/compare_runs.py results/<baseline run> results/<method run> --json comparison.json
```

**On Della**

```bash
# several runs one after another (queue file: one run's submit_eval.sh arguments per line). Each run is submitted when
# the previous one ends; incomplete runs are resubmitted (up to 3 times). Stop: scancel --name=queue-<name>
evaluation/slurm/della/submit_queue.sh evaluation/baselines/baselines_reader_fix_debiased.txt

# one run: submits the per-video records job (CPU), then the shards (GPU array), which start only if that succeeds.
# Checks the arguments first; --dry-run prints the sbatch commands without submitting.
evaluation/slurm/della/submit_eval.sh --shards 8 --questions debiased --codec-engine dcvc-rt --target-canvas 32
# GPUs: Della A100s (account karthikn) by default; --pli for PLI's H100s. --gpu-time 00:30:00 runs short shards in
# gputest (usually starts at once). --no-records-job skips the CPU job; the shards then build missing records.
```

**Corrected baseline.** Mage's released HEVC reader shows the model copies of earlier frames in place of some sampled
frames. `--reader-fix` corrects this (run names contain `_readerfix`; see `evaluation/baselines/reader_fix.py`), and
`evaluation/baselines/count_copies.py <run folder> [<run folder> ...]` counts the copies.

Notes:

- `--questions` takes `full`, `debiased`, `pruned` or a `.jsonl`/`.parquet` file; `--ids-file` keeps only listed ids.
- `--backend codec` (default) with `--codec-engine hevc` (Mage default) or `dcvc-rt`, and `--target-canvas 32/16/8`;
  or `--backend frames --num-frames N`.
- Defaults follow the official VSI-Bench setup (prompts, greedy decoding, 16 new tokens) and Mage's
  `inference_base.py`: codec `--patch 16`; `--max-pixels` 150,000 for codec and the processor's 4,000,000 for
  frames. Pass `--max-pixels 150000` with frames to match the codec canvas resolution.
- **Sharding:** `--num-shards N` deals the videos round-robin into N shards; each array task takes
  `--shard $SLURM_ARRAY_TASK_ID` automatically.
- **Reruns are safe.** If a job runs out of time or some questions error, submit the exact same command again.
  Answered questions are skipped, errored ones are retried, and a line cut off by a killed job is dropped. Finished
  shards exit at once. `--array=3,5` resubmits only those shards. A second copy of a running shard refuses to start.
  A results folder started with other settings, an edited question file or another model snapshot is refused.
- Output in `results/<run name>/`:
  - `shards/predictions.shard{i}of{N}.jsonl`, `shards/summary.shard{i}of{N}.json` and `shards/jobs.jsonl` (one
    line per job: Slurm IDs, host, GPU, versions, arguments);
  - `run.json` (the settings);
  - `videos/<dataset>/<scene>.json` and `.npz`: this run's record per video (canvases, tokens, groups and
    keyframes, codec timing, every sampled frame's patch scores, selected patches); see DESIGN.md, "Run logging
    requirements";
  - `predictions.jsonl` and `summary.json`, written once every question is answered and every video has all its
    logging files (a rerun rebuilds missing video records without answering again).
- Shared by all runs: `results/per_video/<dataset>/<scene>/` (video info, macroblock bit cost, motion vectors).
- Score a full-set run on the debiased subset too with `vsibench.py ... --subset debiased`.
- **Publishing:** finished runs go to the public Hugging Face dataset
  [dl3533/cos429](https://huggingface.co/datasets/dl3533/cos429), one top-level folder per method (`baselines/` holds
  the six first runs), each run in its layout above, lock files left out. Use the `mage` env's `hf`/huggingface_hub
  (logged in as `dl3533`), then add the folder to the dataset README's table:
  ```bash
  hf upload dl3533/cos429 results/<run> <method>/<run> --repo-type dataset --exclude "*.lock"
  ```
  `results/per_video/` (3 GB, shared by all runs) is not uploaded.

## Log

### 2026-12-11: Repository setup

- Moved the original README to `project_description.md`; this file is now the setup guide and step log.
- Added submodules: `Mage/` pinned at `ebe8581`, `VSI-Bench/` pinned at `3a6a1cf`.

### 2026-12-11: Mage-VL environment

- Plain `pip install torch` gave torch 2.15 (CUDA 13.2). `mamba-ssm` and `flash-attn` have no prebuilt wheels for it,
  and compiling them failed: torch 2.15's headers need C++20, and both packages build with C++17.
- Prebuilt `mamba-ssm` 2.3.2.post1 and `causal-conv1d` 1.7.0 wheels exist for torch 2.9 and 2.10, so we use torch 2.10
  (still meets Mage-VL's `torch>=2.9`).
- `flash-attn` is left out. Its newest release (2.8.3.post2) has prebuilt wheels only up to torch 2.8. Mage-VL does
  not need it: the model code supports PyTorch `sdpa` attention, and `inference_base.py` does not ask for flash
  attention.
- Installs ran on the login node.

### 2026-12-11: Mage-VL weights

- Downloaded `microsoft/Mage-VL` (Apache-2.0), snapshot `d88b153`, into `/scratch/gpfs/KARTHIKN/dl3533/hf_cache`.

### 2026-12-11: Smoke test

Two failures before it worked:

- **Hub kernels** (job 19414577). Loading the model made transformers try to download `kernels-community/activation`,
  an optional speed-up, which fails offline. Fixed with `USE_HUB_KERNELS=NO`.
- **FFmpeg** (job 19416816). Della's `/usr/bin/ffprobe` is the RHEL build without FFmpeg's native H.264 decoder
  ("libopenh264: Unable to create decoder"), so the codec path failed. Fixed by installing conda-forge's `ffmpeg` into
  the env. This matters for our own method too: FFmpeg exports motion vectors only from its native decoders.

Job 19417013 (1 H100, 4 CPUs, 32 GB; 1 min 39 s): all three examples produced outputs matching the README samples.

### 2026-12-11: VSI-Bench

- `git lfs pull` and unzip as in Setup step 4. All 288 scenes referenced by `test.jsonl` have their video.
- `full` question types: object size (953), absolute distance (834), relative distance (710), appearance order (618),
  counting (565), relative direction easy/medium/hard (217/378/373), room size (288), route planning (194).
