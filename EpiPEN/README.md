# EpiPEN

Training-free visual-token reduction for Mage-VL from sparse matches and epipolar geometry. The design, decisions and
journal are in [DESIGN.md](../DESIGN.md); results are in [RESULTS.md](../RESULTS.md).

**Step 2 (homography).** Match each sampled frame to its group's keyframe (SIFT), fit a homography (MAGSAC++), warp the
keyframe onto the frame, and mark the blocks that look the same (per-video Otsu cutoff).
**Step 3 (epipolar).** For blocks the homography cannot explain (parallax), search along the epipolar line in the
keyframe for a match.
The marked blocks are *demoted*. Run names and options say `homography` (or `demote`) for Step 2 alone and `epipen` for
Step 2 + Step 3.

## Files

| Path | Role |
|---|---|
| `hyperparameters.yaml`, `hyperparameters.py` | All settings of both steps, and their loader. Change values only in the YAML; they are hashed into the cache tag. |
| `homography/` | Step 2, one module per stage: `_frames` (groups, keyframes), `_geometry` (matching, homography, block difference), `_cutoff` (Otsu), `_selection` (demoted scores into Mage's selector), `_output` (checks, files), `_settings`. `homography_demotion.py` ties them together inside Mage's codec build. |
| `epipen_geometry.py` | Step 3: fundamental matrix and epipolar line search. |
| `epipen_demotion.py`, `epipen_output.py`, `epipen_settings.py` | Step 2 + Step 3 combined, its output files and its settings. |
| `tools/homography_build.py` | Builds the cache entries on CPU ahead of the GPU jobs. |
| `tools/homography_check.py`, `tools/epipen_check.py` | Check every entry against the baseline build; the evaluation refuses an entry that fails. |
| `runs/*.txt` | The evaluation runs, one per line, for `evaluation/slurm/della/submit_queue.sh`. |
| `slurm/homography_build.slurm` | `homography_build.py` as a job array on ionic. |

## Run

From the repo root, after the [setup](../README.md#setup).

| Variant | Option of `evaluation/eval_mage_vl.py` |
|---|---|
| Step 2, fixed budget | `--reader-fix --homography demote` |
| Full, fixed budget | `--reader-fix --homography epipen` |
| Step 2, flexible budget | `--reader-fix --flexible` |
| Full, flexible budget | `--reader-fix --flexible epipen` |

The flexible runs read the entries of the fixed runs, so build those first (or run the fixed variant first).

```bash
# ionic: build the entries (CPU), then evaluate (repeat with --target-canvas 16 and 8)
sbatch --array=0-39 EpiPEN/slurm/homography_build.slurm --mode epipen \
    --videos-file evaluation/splits/heldout_videos.txt --tc 32 16 8 --check --num-shards 40
args="--num-shards 8 --questions debiased --ids-file evaluation/splits/heldout_ids.txt --reader-fix --target-canvas 32"
sbatch --array=0-7 evaluation/slurm/ionic/eval_mage_vl.slurm $args --flexible epipen
python evaluation/eval_mage_vl.py $args --flexible epipen --merge-only

# Della: all tc of one variant family, one after another
evaluation/slurm/della/submit_queue.sh EpiPEN/runs/homography_debiased.txt    # Step 2, fixed
evaluation/slurm/della/submit_queue.sh EpiPEN/runs/flexible_debiased.txt      # Step 2, flexible
evaluation/slurm/della/submit_queue.sh EpiPEN/runs/epipen_debiased.txt        # full, fixed then flexible
```

`runs/released_debiased*.txt` are the same variants on Mage-VL as released (no `--reader-fix`), run on Della only.
