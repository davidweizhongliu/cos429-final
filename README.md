# cos429-final

Camera-motion-aware token reuse for codec-based video LMs (COS 429 final project).
The method, plan, current status and journal are in [DESIGN.md](DESIGN.md); the original pitch is in
[project_description.md](project_description.md).

This README records each setup and experiment step as we take it, so the work can be reproduced.
[Setup](#setup) is the current working process; the [Log](#log) below it says what went wrong along the way and why.

## Layout

| Path | What it is |
|---|---|
| `Mage/` | Submodule: [microsoft/Mage](https://github.com/microsoft/Mage) (MIT). Mage-VL is the codec-based video LM we build on. |
| `VSI-Bench/` | Submodule: [nyu-visionx/VSI-Bench](https://huggingface.co/datasets/nyu-visionx/VSI-Bench) (Apache-2.0), the evaluation set of egocentric indoor-scene videos. |
| `scripts/tests/` | Slurm checks. `smoke_mage_vl.slurm` checks that Mage-VL inference works. |
| `scripts/evaluation/` | Evaluation jobs (empty so far). |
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
```

Check:

```bash
python -c "import torch, mamba_ssm, causal_conv1d, transformers; print(torch.__version__, transformers.__version__)"
# expect 2.10.0+cu130 and 5.27.0
ffmpeg -hide_banner -decoders | grep -E ' (h264|hevc) '   # both should be listed
which ffprobe cv-preinfer                                  # both inside the env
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
