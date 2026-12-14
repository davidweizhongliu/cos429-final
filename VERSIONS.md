# Which code is which

The repo holds two implementations of the same idea: drop Mage-VL tokens that show scenery the model has already
seen and that moved only because the camera moved. Folder names are hard-coded in both, so nothing was moved; this file
is the map.

| | **Version 1: EpiPEN** (partner, branch `dev`) | **Version 2: HoldStill** (Hellen, branch `dev2`) |
|---|---|---|
| Code | `homography/` (Step 2), `EpiPEN/` (Step 3), `hyperparameters.py` / `.yaml` | `holdstill/` |
| Evaluation glue | `scripts/evaluation/homography/`, `scripts/evaluation/epipen/`, `scripts/evaluation/flexible/` (`token_drop.py`: drops blocks inside Mage-VL) | none yet (drops are decided offline; feeding them to Mage-VL is not built) |
| Geometry | SIFT + MAGSAC++ homography from each frame straight to its group's keyframe (sampled frames only) | codec motion vectors: one RANSAC homography per frame, chained between sampled frames |
| Step 2 rule | block difference D after warping, per-video Otsu cutoff | one source must cover the patch; it must look the same (luma, 3x3 cells, chroma, brightness, detail) and move with the camera on every frame step (preset B5-0) |
| Step 3 | F (MAGSAC++) from the same SIFT matches; search along the epipolar line for the lowest D | F (MAGSAC++) from the codec vectors, fitted lazily only where the motion check fails; Sampson distance replaces the homography residual |
| Design notes / results | `DESIGN.md` | `holdstill/README.md`; log at `/n/fs/scratch/hl9442/log.md` |
| Not kept | | `archive/` (see `archive/README.md`) |

**Shared by both:** `Mage/`, `VSI-Bench/` (submodules), `scripts/evaluation/` outside the folders above
(`eval_mage_vl.py`, `vsibench.py`, `video_records.py`, `compare_runs.py`, baselines), `holdstill/splits/` (the
dev / held-out split both versions use), `results/` (outputs, not in git).
