# cos429-final

Camera-motion-aware token reuse for codec-based video LMs (COS 429 final project).
The method, plan, current status and journal are in [DESIGN.md](DESIGN.md); the original pitch is in
[project_description.md](project_description.md).
Two implementations live here: version 1 (EpiPEN, partner) and version 2 (HoldStill, `holdstill/`); [VERSIONS.md](VERSIONS.md)
says which folder belongs to which.

This README records each setup and experiment step as we take it, so the work can be reproduced.
[Setup](#setup) is the current working process; the [Log](#log) below it says what went wrong along the way and why.

## Layout

| Path | What it is |
|---|---|
| `Mage/` | Submodule: [microsoft/Mage](https://github.com/microsoft/Mage) (MIT). Mage-VL is the codec-based video LM we build on. |
| `VSI-Bench/` | Submodule: [nyu-visionx/VSI-Bench](https://huggingface.co/datasets/nyu-visionx/VSI-Bench) (Apache-2.0), the evaluation set of egocentric indoor-scene videos. |
| `hyperparameters.yaml` | Every hyperparameter (evaluation, Step 2, planned Step 3, statistics), each marked chosen / preset / mirror / planned. The code reads it through `hyperparameters.py`; change values only in the YAML. |
| `homography/` | Step 2 (homography demotion, ablation 1), one module per step. |
| `EpiPEN/` | Step 3 (epipolar line search) and the full method, to be built; holds `panorama.py` and `utils.py`, COS 429 homework code (affine RANSAC) kept for a later RANSAC ablation. |
| `scripts/tests/` | Slurm checks. `smoke_mage_vl.slurm` checks that Mage-VL inference works. |
| `scripts/evaluation/` | VSI-Bench evaluation, shared by every run: `eval_mage_vl.py` (runner), `vsibench.py` (questions, official prompts and scoring), `eval_mage_vl.slurm` (job), logging and submission scripts. One subfolder per family of runs for what only those runs use (queue files, checks): `baselines/` now; `homography/`, `epipen/` etc. as they come. |
| `scripts/evaluation/baselines/` | Baseline queue files; `reader_fix.py` + `count_copies.py`: the "frame reading corrected" baseline (`--reader-fix`) and the check for frames Mage's reader copies. |
| `results/` | One folder per evaluation run: `run.json`, `shards/` (per-shard predictions and job log), merged `predictions.jsonl` and `summary.json`. |
| `cache/` | Mage-VL codec preprocessing cache, one folder per video and setting (not tracked). |
| `logs/` | Slurm output (not tracked). |

## Setup

Tested on Della (`della-pli` login node, H100 compute nodes). Steps 1–5 need internet and run on the login node;
Slurm compute nodes have no internet, so everything they use must be downloaded first.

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

# scikit-image (the homography method's Otsu cutoff) and matplotlib (its inspection plots); numpy pinned again so
# pip cannot upgrade it
pip install "scikit-image==0.26.0" "matplotlib==3.11.2" "numpy==1.26.4"

# PyYAML reads hyperparameters.yaml (every script imports it); SciPy is pinned below 2.0 because EpiPEN/panorama.py
# imports from scipy.ndimage.filters, which SciPy 2.0 removes
pip install "pyyaml==6.0.4" "scipy==1.17.1" "numpy==1.26.4"
```

`EpiPEN/panorama.py` imports `utils` (`pad`, `unpad`, `get_output_space`, `warp_image`): that is the COS 429
homework's helper file `EpiPEN/utils.py`, included in the repo, not a pip package (the PyPI package named `utils` is
unrelated; do not install it). Only the later RANSAC ablation uses them; nothing in the current pipeline imports
`panorama.py`.

Check:

```bash
python -c "import torch, mamba_ssm, causal_conv1d, transformers; print(torch.__version__, transformers.__version__)"
# expect 2.10.0+cu130 and 5.27.0
ffmpeg -hide_banner -decoders | grep -E ' (h264|hevc) '   # both should be listed
which ffprobe cv-preinfer                                  # both inside the env
python -c "import numpy, skimage, cv2; print(numpy.__version__, skimage.__version__, cv2.__version__)"
# expect 1.26.4, 0.26.0 and 4.11.0 (OpenCV comes with Mage's requirements; SIFT and MAGSAC++ are in it)
python -c "import yaml, scipy, hyperparameters; print(yaml.__version__, scipy.__version__)"   # from the repo root
# expect 6.0.4 and 1.17.1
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
sbatch scripts/tests/smoke_mage_vl.slurm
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

### 6. Evaluate on VSI-Bench

```bash
# several runs one after another, one command (queue file: one run's submit_eval.sh arguments per line). Each run is
# submitted when the previous one ends; incomplete runs are resubmitted (up to 3 times). Stop: scancel --name=queue-<name>
scripts/evaluation/submit_queue.sh scripts/evaluation/baselines/baselines_debiased.txt

# usual way: one command submits the per-video records job (CPU) and then the shards (GPU array), which start only
# if the records job succeeds. Checks the arguments first; --dry-run prints the sbatch commands without submitting.
scripts/evaluation/submit_eval.sh --shards 8 --questions debiased --codec-engine dcvc-rt --target-canvas 32
# GPUs: Della A100s (account karthikn) by default; --pli for PLI's H100s. --gpu-time 00:30:00 runs short shards in
# gputest (usually starts at once). --no-records-job skips the CPU job; the shards then build missing records.

# or step by step. Per-video records shared by all runs (CPU only; ~6-17 s per video, ~25 MB each; the evaluator
# builds any that are missing, but that spends GPU-job time):
sbatch scripts/evaluation/video_records.slurm --questions debiased
# one job
sbatch scripts/evaluation/eval_mage_vl.slurm --questions debiased --target-canvas 32
# or 8 concurrent shards (job array; one GPU each)
sbatch --array=0-7 scripts/evaluation/eval_mage_vl.slurm --num-shards 8 --questions debiased \
    --codec-engine dcvc-rt --target-canvas 32
# progress / merge, no GPU needed (same arguments, plus --merge-only)
python scripts/evaluation/eval_mage_vl.py --num-shards 8 --questions debiased --codec-engine dcvc-rt \
    --target-canvas 32 --merge-only
python scripts/evaluation/vsibench.py results/mage_vl_codec_dcvcrt_tc32_debiased/predictions.jsonl

# corrected baseline: hevc with Mage's reader switch that stops sampled frames being replaced by copies
# (run names end in _readerfix; see scripts/evaluation/baselines/reader_fix.py)
scripts/evaluation/submit_queue.sh scripts/evaluation/baselines/baselines_reader_fix_debiased.txt
python scripts/evaluation/baselines/count_copies.py results/mage_vl_codec_hevc_tc32_debiased \
    results/mage_vl_codec_hevc_readerfix_tc32_debiased
```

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
