# EpiPEN: design doc and journal

**EpiPEN: A Training-Free Method for Visual Token Reduction in Codec-Native Video-Language Models via Epipolar Geometry**
(Epipolar Patch Encoding of Novel Content)

This is the main working document. Read it first when picking the project back up.
Update **Status** at the end of every work session and add a dated **Journal** entry.
Setup commands live in [README.md](README.md); the original pitch is in [project_description.md](project_description.md).

## Status

*Last updated 2026-12-12.*

- **Stage:** setup done; Step 1 (manual inspection) not started.
- **Done:** Mage-VL installs and runs offline on Della (image, frame-sampled and codec video all work). VSI-Bench is
  downloaded and unzipped. Everything is committed on the `dev` branch (`6b7924b`).
- **Next:**
  1. Pick a small set of VSI-Bench videos with lots of camera motion, and decide the dev/held-out split (see Open questions).
  2. Write a Step 1 script: run Mage-VL with the HEVC codec at tc32, save keyframes and the patches picked from
     in-between frames, count those tokens, and render the outlined-patch videos.
  3. Run it at tc32, tc16 and tc8.
- **Blockers:** none.

## Project summary

On videos where there is a large amount of camera motion over the same still scene, current codec-based token
reduction methods such as Mage-VL have little effect: camera motion produces large motion vectors even though nothing
in the scene itself has changed. By using homographies and epipolar geometry to estimate the differences caused only
by camera motion, we can cut costs and keep similar accuracy, avoiding redundant visual tokens that show the same part
of the scene again and add no useful visual context for the model.

The name: we only "inject" visual tokens where they are actually needed. Paper figures can show image patches being
injected into a model with an epipen.

| | |
|---|---|
| Model | Mage-VL (4B, Qwen3-4B decoder). LLaVA-OneVision-2 as future work. |
| Dataset | VSI-Bench; others if time allows (Charades). |
| External comparison | FlashGaze, if time allows. |
| Code | <https://github.com/davidweizhongliu/cos429-final>, `dev` branch |

## Background

- **Setting.** Egocentric video: the camera moves constantly, often over a scene that barely changes.
- **Why codecs break down.** Codecs save cost by compressing the video, and codec-native video LMs reuse that
  compression to skip tokens. With heavy camera motion every block has a large motion vector and large residual, so
  almost every patch looks "changed" even when the scene is not.
- **Our fix.** Use a homography to subtract the global camera motion from the motion vectors, then compare what
  remains with absolute pixel differences.
- **Where it sits.** Matryoshka-style methods compress tokens after they are computed. We decide whether to compute
  them at all.
- **Related work.** Mage-VL, CoPE-VideoLM, Gated Residual Tokenization / DIVE-Bench, Matryoshka-style token
  compression, FlashGaze. GRIC for choosing between homography and epipolar models:
  <https://people.inf.ethz.ch/pomarc/pubs/Repko3DIM05.pdf>

Core loop:

1. Encode keyframe 1 and keep its patches cached.
2. Use the existing codec to get motion vectors and residuals from keyframe 1 to frame 2.
3. Fit a homography with RANSAC.
4. Apply the homography and work out which patches are new or unseen.
5. Encode only the patches we haven't seen before.

## Plan

### Step 1. Manual inspection

- Download Mage-VL and VSI-Bench. *(Done, see README.)*
- Run the original model on a small set of handpicked videos with lots of camera motion, using
  `video_backend="codec"` and `codec_config={"engine": "hevc", "target_canvas": 32}`, everything else at defaults.
  Check that accuracy is close to what the paper reports.
- For each video, save the full keyframes and the patches Mage-VL picks from the frames in between. Count how many
  tokens come from those in-between frames: that is the most we could ever save.
- Make short videos showing each keyframe followed by the in-between frames, with the picked patches outlined. Watch
  them to see whether the picked patches show new things or mostly parts of the scene the model has already seen.
- Repeat at tc16 and tc8. The goal is to see whether we could get tc32-level accuracy at a token budget similar to
  tc16 and tc8.

### Step 2. Homography fix (ablation 1)

- Use the motion vectors the video file already stores. For each small block of each frame, they say how far it
  moved since the previous frame.
- Estimate the camera's motion as a homography with RANSAC: the single warp that explains how most of the frame moved.
- Only trust the warp if it explains most of the frame, using matches from all over the image. If it doesn't (a
  scene cut, lots of moving objects), keep Mage-VL's original choices for that frame. Check a few warps by eye by
  overlaying the warped previous frame on the current one.
- Drop a patch Mage-VL picked only if all four are true:
  1. **Moved with the camera:** its motion matches the warp closely.
  2. **Looks the same:** the video file's own record of how well it was predicted says so.
  3. **Already in view:** following the warp backwards lands inside the earlier frame, not off its edge.
  4. **Already seen:** the model has seen it, in a keyframe or in an earlier picked patch.
- Pick the cutoffs for "closely" and "looks the same" on the development videos. Watch videos of what each setting
  would drop, reject settings that drop moving objects or new content, and choose the one with the best accuracy for
  the fewest tokens. Measure distances as fractions of a patch so the cutoffs work at any resolution.

### Step 3. Parallax with epipolar geometry (ablation 2)

When the camera moves sideways or forward, closer objects shift more than farther ones, so the Step 2 warp can't
explain them. For anything that isn't moving, this extra shift always points along a line through one shared point,
the epipole, which marks the direction the camera is travelling. Finding it separates "nearby but still" from
"actually moving".

- **Find the epipole.** For each motion vector the warp didn't explain, draw the line through where the warp expected
  the content and where it actually is. Use RANSAC to find the point most of these lines pass through.
- **Decide whether to use it.** Use the epipole for a frame only if many lines pass through it and they come from all
  over the frame. Otherwise the leftover motion is probably one moving object, so use Step 2 alone for that frame. We
  take this simpler approach because motion-vector errors will probably be too many for methods like GRIC to work.
- **Lower the score of parallax patches.** If the warp didn't explain a patch but its line passes through the
  epipole, it is probably nearby scenery that isn't moving. Multiply its importance score by a factor between 0 and
  1, so it is kept only when there is room. With a top-k budget this lowers its rank; with an adaptive budget and a
  fixed threshold it can fall below the threshold and be dropped.

### Step 4. Full evaluation

Five versions:

1. Mage-VL baseline.
2. Mage-VL with the motion term removed from its score, so patches are ranked only by how poorly the codec predicted
   them.
3. Mage-VL's built-in neural-codec option (DCVC-RT).
4. Step 2 (homography only).
5. Step 2 + Step 3 (homography and epipolar).

Optional, if time allows or as future work: FlashGaze and VideoLLaMA3-7B variants.

Run each version two ways:

- **Fixed top-k budget:** the same number of tokens as tc8, tc16 and tc32, with freed slots given to the next-best
  patches. We want to match the baseline's tc32 accuracy using only tc16 or tc8 amounts of tokens.
- **Flexible budget:** leave freed slots empty, so videos with little new content use fewer tokens instead of being
  filled up to tc32, tc16 or tc8.

Test on held-out VSI-Bench videos, plus Charades if time allows. Report:

- accuracy against the number of tokens used, and tokens saved at the same accuracy;
- total running time, including our extra processing;
- results by type of camera motion and by type of question;
- for every question whose answer changed, which patches were dropped, to see whether we removed something the model
  needed.

## Technical notes

Facts we have checked, so they don't have to be rediscovered.

- **Environment.** Conda env `/scratch/gpfs/KARTHIKN/dl3533/conda/envs/mage`: torch 2.10.0+cu130, transformers 5.27.0,
  mamba-ssm 2.3.2.post1, conda-forge FFmpeg. No flash-attn: Mage-VL uses PyTorch `sdpa`. Details in README.
- **Compute nodes are offline.** Every Mage-VL job needs `HF_HOME=/scratch/gpfs/KARTHIKN/dl3533/hf_cache`,
  `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and `USE_HUB_KERNELS=NO`. Template: `scripts/tests/smoke_mage_vl.slurm`
  (1 H100, 4 CPUs, 32 GB; the three README examples take about 1.5 minutes).
- **FFmpeg.** Use the env's FFmpeg, not `/usr/bin/ffmpeg`: Della's system build has no native H.264 decoder, and
  FFmpeg exports motion vectors (`-flags2 +export_mvs`) only from its native H.264/HEVC decoders.
- **Codec settings in `Mage/mage_vl/inference_base.py`.** `--video-backend codec --codec-engine traditional` sets
  `engine="hevc"`; `--codec-engine neural` sets `engine="dcvc-rt"`. `--num-frames N` sets `target_canvas=N`, so
  tc32/tc16/tc8 are `--num-frames 32/16/8`. Patch size is 16.
- **Where the codec logic lives.** The model's own code, downloaded with the weights:
  `$HF_HOME/modules/transformers_modules/microsoft/Mage_hyphen_VL/d88b153.../` (`codec_video_processing_mage_vl.py`,
  `processing_mage_vl.py`, `modeling_mage_vl.py`). The traditional-codec path calls the `cv-preinfer` command from the
  `codec-video-prep` package. `CodecConfig` there has `target_canvas` (default 32) and `engine` (default `hevc`, or the
  `CODEC_ENGINE` env var).
- **Reported accuracy.** The Mage-VL README reports **64.3** on VSI-Bench for Mage-VL-4B (Qwen3-VL-4B: 53.3). It does
  not say which codec settings or VSI-Bench version that used.
- **VSI-Bench.** `full` config: 5,130 questions, 288 scenes, all videos present. Question types: object size (953),
  absolute distance (834), relative distance (710), appearance order (618), counting (565), relative direction
  easy/medium/hard (217/378/373), room size (288), route planning (194). Videos come from ARKitScenes (150), ScanNet
  (312) and ScanNet++ (50). The `debiased` and `pruned` configs are the parquet files.

## Open questions

- **Dev/held-out split.** Steps 1–2 tune cutoffs on "development videos" and Step 4 tests on held-out videos. Fix the
  split (by scene, so no video is in both) before looking at any results, and never tune on the held-out part.
- **Which reported number to match.** What settings produced Mage-VL's 64.3 on VSI-Bench (codec or frames, tc,
  `full` or `debiased`)? Check the Mage paper before comparing in Step 1.
- **Scoring.** VSI-Bench mixes multiple-choice and numeric answers. Use the benchmark's official metrics (accuracy for
  multiple choice, mean relative accuracy for numbers).
- **Which motion vectors.** Do we read motion vectors from the original VSI-Bench files, or from the re-encode that
  `cv-preinfer` makes? They need to match the patches Mage-VL scores.

## Decisions

- **2026-12-11** Use torch 2.10 (cu130) instead of the newest torch, because prebuilt mamba-ssm and causal-conv1d
  wheels exist only up to 2.10.
- **2026-12-11** Leave out flash-attn: no prebuilt wheel for torch 2.9 or later, and Mage-VL doesn't need it.
- **2026-12-11** Mage and VSI-Bench are git submodules; VSI-Bench videos stay out of git.

## Journal

### 2026-12-12

- Started this design doc from the project plan.

### 2026-12-11

- Set up the repo: original README moved to `project_description.md`, Mage and VSI-Bench added as submodules.
- Got Mage-VL running on Della. Fixes needed: torch 2.10 instead of 2.15, no flash-attn, `USE_HUB_KERNELS=NO`, and
  conda-forge FFmpeg. Smoke test job 19417013 passed all three README examples.
- Downloaded and unzipped VSI-Bench; all 288 scenes have their video.
- Committed on `dev` (`6b7924b`).
