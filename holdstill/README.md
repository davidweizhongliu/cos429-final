# HoldStill

Training-free visual-token reduction for Mage-VL from the video codec's own motion vectors. Results are in
[RESULTS.md](../RESULTS.md).

A patch Mage-VL picked is redundant if one earlier frame that the model has seen

1. covers (almost) all of the patch,
2. looks the same there, and
3. the patch moved the way the camera moved on every frame in between.

A 2×2 block (one visual token) is dropped when at least 3 of its 4 patches are redundant. This is the setting called
**sweep A** in the run names. Camera motion comes from one homography per frame, fitted to motion vectors (**Step 2**).
Where a patch fails check 3 against the homography, it is checked again against a fundamental matrix, so static objects
with parallax are not mistaken for moving ones (**Step 3**). `--step2-only` leaves Step 3 out.

## Files

| File | Role |
|---|---|
| `config.py` | All settings. They are hashed into the entry tag. |
| `geometry_encode.py` | Re-encodes each video so that every frame points to the frame before it, and extracts the motion vectors. Geometry only: Mage still reads the original video. |
| `homography.py` | Step 2 geometry: one homography per frame, chained between sampled frames. |
| `fundamental.py` | Step 3 geometry: fundamental matrix per frame, fitted only when needed. |
| `redundancy.py` | The decision: which picked patches the model has already seen. |
| `export_entries.py`, `entries.py` | Write the decisions as one entry per video and tc, in the format the evaluation reads, and check each one. |
| `eval_holdstill.py` | Evaluation: `evaluation/eval_mage_vl.py` with HoldStill as the method, at a flexible or fixed budget. |
| `fixed.py`, `fixed_launcher.py`, `build_fixed.py` | Fixed budget: the dropped blocks are demoted inside Mage's build (with EpiPEN's demotion code), and building those entries on CPU. |
| `slurm/` | Job scripts for ionic. |

## Run

From the repo root, after the [setup](../README.md#setup); on ionic, `source evaluation/slurm/ionic/env.sh` first.

The decisions are made on the patches Mage-VL picks in the baseline, so they need the baseline's per-video records in
`results/mage_groups/mage_vl_codec_hevc_readerfix_tc{32,16,8}_debiased/<dataset>/<scene>.{json,npz}`. Copy them from the
Hugging Face dataset [dl3533/cos429](https://huggingface.co/datasets/dl3533/cos429), folder
`baselines/<same run name>/videos/`.

```bash
# 1. geometry, once per video (CPU)
python holdstill/geometry_encode.py --videos-file evaluation/splits/heldout_videos.txt --workers 12 --threads 4
python holdstill/homography.py --videos-file evaluation/splits/heldout_videos.txt --workers 24

# 2. decisions (CPU)
sbatch holdstill/slurm/export_entries.slurm --split heldout

# 3. evaluation (GPU; repeat with --target-canvas 16 and 8)
args="--num-shards 8 --questions debiased --ids-file evaluation/splits/heldout_ids.txt --reader-fix --target-canvas 32"
sbatch --array=0-7 holdstill/slurm/eval_holdstill.slurm $args
python holdstill/eval_holdstill.py $args --merge-only          # progress; writes the score once all is answered

# fixed budget: build the entries first (CPU), then evaluate with --budget fixed
sbatch --array=0-9 holdstill/slurm/build_fixed.slurm --videos-file evaluation/splits/heldout_videos.txt \
    --tc 32 16 8 --num-shards 10
sbatch --array=0-7 holdstill/slurm/eval_holdstill.slurm $args --budget fixed
```

For the version without Step 3, add `--step2-only` to steps 2 and 3 and to the fixed-budget build.
