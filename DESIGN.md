# EpiPEN: design doc and journal

**EpiPEN: A Training-Free Method for Visual Token Reduction in Codec-Native Video-Language Models via Epipolar Geometry**
(Epipolar Patch Encoding of Novel Content)

This is the main working document. Read it first when picking the project back up.
Update **Status** at the end of every work session and add a dated **Journal** entry.
Setup commands live in [README.md](README.md); the original pitch is in [project_description.md](project_description.md).

> **Paths changed on 2026-12-19.** The repo was reorganized into one folder per method plus the shared `evaluation/`. The
> text below, including [Code](#code), keeps the paths it was written with:
>
> | Written here | Now |
> |---|---|
> | `homography/` | `EpiPEN/homography/` |
> | `hyperparameters.yaml` (Steps 2 and 3) | `EpiPEN/hyperparameters.yaml` |
> | `hyperparameters.yaml` (evaluation, statistics, Mage's inherited settings) | `evaluation/eval_settings.yaml` |
> | `scripts/evaluation/*.py`, `scripts/evaluation/baselines/`, `flexible/token_drop.py` | `evaluation/`, `evaluation/baselines/`, `evaluation/token_drop.py` |
> | `scripts/evaluation/*.sh`, `*.slurm`, `scripts/tests/` | `evaluation/slurm/della/` |
> | `scripts/evaluation/{homography,epipen}/*.py` | `EpiPEN/tools/` |
> | `scripts/evaluation/{homography,epipen,flexible}/*.txt` | `EpiPEN/runs/` |
> | `holdstill/splits/` | `evaluation/splits/` (Status, "Next", item 8; old runs still resume and merge) |
>
> Removed, because the final evaluation does not use them: the `measure` mode, `homography_inspect.py`, `phase_a.slurm`,
> `prototype_token_drop.py`, `EpiPEN/panorama.py` and `utils.py`. They are in the git history (commit `d44a1e3`). Results
> of all methods re-run on one cluster are in [RESULTS.md](RESULTS.md).

## Status

*Last updated 2026-12-13.*

- **Big picture (2026-12-13).** Our own methods form a 2×2: method (homography only = Step 2; full EpiPEN = Step 2 +
  epipolar Step 3) × budget (**fixed**: demoted blocks' slots refilled with the next bit-cost blocks, same tokens;
  **flexible**: demoted blocks dropped before the vision encoder, fewer tokens). Every cell is compared with the
  `readerfix` baseline at the same tc on the 219 held-out videos (1,928 questions), paired bootstrap over videos.
  Released HEVC and DCVC-RT are context only (copied-frame finding, where Mage stands). The same 2×2 is also run on
  Mage-VL as released, against released HEVC: the second table below (Decisions, "Released-reader runs").
- **Results so far** (overall score, difference to `readerfix` with 95% interval; tokens = mean visual tokens per
  question; Journal "Phase B done", "Flexible tc32 done", "Flexible tc16 done"):

  | Run | tc32 | tc16 | tc8 |
  |---|---|---|---|
  | `readerfix` baseline (held-out) | 55.91, 4,301 tokens | 50.50, 2,128 tokens | 47.61, 1,065 tokens |
  | Homography, fixed | 56.22, +0.30 [−0.68, +1.20] | 50.11, −0.38 [−1.36, +0.51] | 47.43, −0.17 [−1.35, +1.15] |
  | Homography, flexible | 56.05, +0.14 [−0.69, +0.96], −4.7% tokens | 51.60, **+1.11 [+0.32, +1.89]**, −2.4% tokens | 47.27, −0.34 [−1.02, +0.37], −1.5% tokens |
  | Full EpiPEN, fixed | 55.80, −0.11 [−1.35, +1.00] | 51.33, +0.83 [−0.54, +2.19] | 48.14, +0.54 [−0.91, +2.18] |
  | Full EpiPEN, flexible | 55.40, −0.51 [−1.52, +0.35], **−7.5% tokens** | 50.39, −0.10 [−0.97, +0.72], −4.7% tokens | 47.29, −0.32 [−1.18, +0.62], −3.6% tokens |

  **EpiPEN reading (2026-12-13, Journal "EpiPEN Phase B done"):** the flexible budget drops 3.6–7.5% of visual
  tokens with no measurable accuracy change; at tc32 it keeps 99.1% of `readerfix`'s score (97.3% at the interval's
  low end). All three flexible point estimates are slightly negative, so a small loss is not ruled out. Step 3
  reaches 1.5–2× the blocks of Step 2. Against the homography alone, tc16 has two intervals excluding 0 in opposite
  directions (fixed +1.21, flexible −1.21), mirroring Step 2's own tc16 results; treated as noise.

  **On Mage-VL as released** (difference to released HEVC at the same tc; Journal "Released-reader runs done"):

  | Run | tc32 | tc16 | tc8 |
  |---|---|---|---|
  | Released HEVC (held-out) | 54.78, 4,303 tokens | 51.77, 2,116 tokens | 44.79, 1,047 tokens |
  | Homography, fixed | 55.56, +0.77 [−0.25, +1.84] | 51.82, +0.05 [−1.23, +1.45] | 45.48, +0.69 [−0.34, +1.74] |
  | Homography, flexible | 54.53, −0.26 [−1.29, +0.74], −5.2% tokens | 51.04, −0.73 [−1.63, +0.22], −3.3% tokens | 44.91, +0.12 [−0.96, +1.05], −2.1% tokens |
  | Full EpiPEN, fixed | 55.39, +0.61 [−0.63, +1.85] | 51.86, +0.09 [−1.21, +1.39] | 45.26, +0.47 [−0.95, +1.96] |
  | Full EpiPEN, flexible | 53.88, −0.91 [−2.06, +0.20], −8.1% tokens | 49.93, **−1.84 [−3.00, −0.66]**, −5.8% tokens | 45.45, +0.67 [−0.70, +2.03], −4.7% tokens |

  Reading: at a fixed budget, all six estimates are positive and none excludes 0. EpiPEN flexible drops more tokens
  than on `readerfix`. EpiPEN flexible tc16 is a measurable loss, the second negative sign at that setting. It is to
  be examined in the end-of-project analysis.

  Reading: the homography alone reaches few blocks (2–7% of in-between picks), so at a fixed budget it changes
  nothing measurable; leaving the demoted blocks out costs no measurable accuracy at 1.5–4.7% fewer tokens. The tc16
  flexible gain is the only overall interval excluding 0 among the six method comparisons; it survives a correction
  for six comparisons (two-sided bootstrap p = 0.005, Bonferroni ×6 = 0.03; 99.17% interval [+0.08, +2.20]), but it
  is not repeated at tc32 (which drops more) or tc8, goes against the fixed tc16 result, and has no identified
  mechanism, so it is reported as found, not as an effect of the method. A rerun on the same inputs would only check
  reproducibility (greedy decoding); it says nothing about chance or generalization, which need new data (other
  videos or another benchmark). All six runs are uploaded (`homography/`, `flexible/`). User's reading: a promising direction; the size of the
  saving depends on how much Step 3 can demote safely.
- **Stage (2026-12-12):** nine baselines are done (debiased): HEVC and DCVC-RT as released, plus HEVC with frame
  reading corrected (`readerfix`), each at tc32/16/8 (scores in the Journal). All are in the public HF dataset
  `dl3533/cos429` under `baselines/` (its README describes the files and the copied-frame bug). Future method runs go
  in sibling folders. Shared `results/per_video/` (3 GB) is not uploaded.
- **Corrected HEVC vs released** (overall; paired bootstrap over videos, 95% interval): tc32 55.6 vs 54.3
  (+1.35, −0.04 to +2.80); tc16 50.2 vs 51.3 (−1.09, −2.91 to +1.00); tc8 47.4 vs 44.6 (+2.81, +0.66 to +5.04).
  Same mean tokens (within 1.5%). 28–36% of questions change score between the two. *Corrected 2026-12-13:* that is
  not run-to-run (execution) variation, since the two runs have different inputs (different frames): it shows that
  answers are very sensitive to small changes in the model's input, so per-question churn says little on its own.
  Compare every method with a paired bootstrap over videos, which measures how much a difference depends on which
  videos are sampled.
- **Done:** Mage-VL runs offline on Della. VSI-Bench is downloaded and unzipped. `scripts/evaluation/` can answer and
  score any list of VSI-Bench questions (see [Code](#code)), with either codec engine (`hevc` default or `dcvc-rt`),
  split into concurrent Slurm array shards, and resubmitted safely after a timeout (idempotent reruns).
  `submit_queue.sh` chains whole runs on Della's gputest (A100s); it ran the six baselines unattended.
- **Run logging implemented (2026-12-12):** all 8 per-video items and the per-question fields are recorded; tested
  on 6 debiased questions (hevc, local H100), the score dump also on DCVC-RT. See the table below and the Journal.
- **Plan revised 2026-12-12** after review (see Decisions): Mage scores patches by bit cost, so baselines, the
  "looks the same" check and the keyframe reference changed, and a premise check now comes before Steps 2–3.
- **Found 2026-12-12:** Mage's released HEVC path shows the model copies of earlier frames in place of 17–22% of
  sampled frames (a reader default; see Technical notes). `--reader-fix` gives the corrected baseline; its three
  runs are done and uploaded.
- **Next:**
  1. **Split adopted (2026-12-12, Decisions):** 55 development / 219 held-out debiased videos
     (`holdstill/splits/`). Phase A on the 55 is done and the settings are frozen (D, 0.5, 500, 12; Decisions).
     **Phase B done (2026-12-13):** no measurable difference from the `readerfix` baselines at any budget
     (tc32 +0.30 [−0.68, +1.20], tc16 −0.38, tc8 −0.17; Journal "Phase B done"). Uploaded to `homography/`.
  2. [Step 1b premise check](#step-1b-premise-check-before-building-steps-23): *moved to end-of-project analysis
     (2026-12-13, Decisions)*; Step 3 is built regardless. Use reader-fixed builds when it is run.
  3. New method runs: add a subfolder `scripts/evaluation/<method>/` with its queue file, run it with
     `submit_queue.sh` (after an explicit go-ahead), and upload each run to its own folder in `dl3533/cos429`.
     Build them on the corrected reader (`--reader-fix`) and compare mainly with the `readerfix` baselines.
  4. **Flexible budget:** done at tc32/16/8 (table above), uploaded under `flexible/` with its comparisons.
     The tc16 +1.11 is reported as found (see the reading above); testing whether it generalizes needs new data,
     not a rerun.
  5. **Step 3 (full EpiPEN) is built** in `EpiPEN/` (Code) and passes its synthetic, byte-identity and
     invariant checks (Journal "Step 3 built"). **Search range decided (user, 2026-12-13): fixed ±32 grid px**
     (Decisions); the per-frame range collapsed. Built with it on two videos (Journal "Fixed range built"): checks
     pass. Step 3 adds 2,039–2,301 demotions to Step 2's 2,045–3,406 per video, and replaced baseline picks go from
     128–286 to 291–454. It runs in 22–30 s per video (101 s before). Whether those demotions are real parallax or
     chance matches is end-of-project analysis (10% of them sit at the ±32 edge); no Phase A gate (user, Decisions).
  6. **EpiPEN Phase B done (2026-12-13):** all six runs (fixed and flexible, tc32/16/8; 1,928 questions each, 0
     errors), results in the table above. Uploaded to `epipen/` on HF with 12 comparisons; README updated.
  6b. **Released-reader runs done (2026-12-13):** the same four variants on Mage-VL as released, tc32/16/8 (12 runs,
     1,928 questions each, 0 errors), results in the second table above. Uploaded to `released/` on HF with 12
     comparisons and a separate README table (commit `0404de1`).
  7. End of project: the Step 3 analysis (overlays, best shifts, low-parallax frames), the Step 1b premise check, and
     EpiPEN flexible tc16 (by task and source; are the dropped tokens from copied frames?).
  8. **After Phase B finishes** (user, 2026-12-13): rename `holdstill/` (or only its `splits/` + `make_split.py`;
     undecided, the folder is also Hellen's ionic setup) to `data_split/`. Not before: the queue's shards read
     `holdstill/splits/heldout_ids.txt`. Needs `eval_mage_vl.py` to compare `run.json` on question content
     (`questions_md5`) rather than the `ids_file` path, or every held-out run would be refused on resume or merge;
     update the ~14 files that mention the path.
- **Committed:** the Step 3 code and everything before it is on `dev` and pushed (`d237fcf`, `5b8e0b4`); Phase B runs
  that code. The released-reader support is in `0ff1216`. Not yet committed: the tc16/tc8 queue file and this
  doc's later edits.
- **Blockers:** none.

## Run logging requirements

Every evaluation run must record the following, so that a run never has to be repeated to answer a later question.
Selection in Mage-VL does not depend on the question, so video-level records are written **once per video per budget
setting** and cover all of that video's questions. Question-level records are separate and join to them by video ID.

### Per video, once per budget setting (tc32, tc16, tc8, …)

*Revised 2026-12-12.* Items 2 and 3 are the same at every budget, so they are saved **once per video**, not once per
budget.

1. **Video info.** Video ID, source dataset (ScanNet, ScanNet++ or ARKitScenes), resolution, frame rate and length.
   *Already in Mage's cache.*
2. **Bit cost for every block, with frame type.** This replaces "residual energy", since bit cost is what Mage
   actually scores by. *Already computed by Mage's reader.*
3. **Motion vectors for every block,** from our own FFmpeg extractor. For each block: position, size, vector,
   direction (past or future frame) and whether it is intra-coded. Also record whether the encode uses B-frames.
   *New work.* Needed to fit the homography and the epipole offline.
4. **Importance score for every in-between patch, including unselected ones.** Lets us re-run any selector offline.
   Mage computes these but doesn't save them. *New work: add a dump.*
5. **Selected patches.** Frame, row, column and score for each. *Already in the cache.*
6. **Groups and keyframes.** Which frames form each group and which frame is its keyframe. *Already in the cache.*
   This matters more now, because the "already seen" check and the chained homography both work relative to each
   group's keyframe.
7. **Actual token and canvas counts.** The real numbers, not assumed from tc, split into keyframe tokens and
   in-between tokens. Results are plotted against these.
8. **Timing.** Codec reading and selection (*already in the cache*), plus the vision encoder and the language model
   timed separately (*new work*).

**Dropped:**

- **Residual energy.** The appearance check now warps the earlier frame and compares pixels. That is computed while
  running the method, not logged in advance.
- **A separate intra flag from Mage's reader.** The FFmpeg extractor covers it (item 3).

**New code (implemented 2026-12-12):** the motion-vector extractor (item 3, `video_records.py`), the score dump
(item 4, `codec_logging.py`) and the split timing (item 8, `eval_mage_vl.py`). Everything else is copied from Mage's
cache.

### Per question

Question ID, video ID, task type, ground truth, raw output, parsed answer and score, keyed so they join to the video
records.

### Where each item is recorded (implemented 2026-12-12)

Shared by all runs, once per video: `results/per_video/<dataset>/<scene>/` (`video_records.py`). Per run, once per
video: `results/<run>/videos/<dataset>/<scene>.json` + `.npz` (`eval_mage_vl.py`). Per question:
`predictions.jsonl`. File formats are in the docstrings of `video_records.py` and `codec_logging.py`.

| Item | Where | Source / notes |
|---|---|---|
| 1. Video info | `per_video/.../video_info.json`, copied into the run's video `.json` | PyAV: resolution, fps, frame count, duration, codec, I/P/B counts, B-frame use. |
| 2. Bit cost, frame type | `per_video/.../bitcost_mb.npz` | Mage's own reader (`cv_reader_fetch_bitcost`, `mb` grid: what Mage scores H.264 by), **every frame**. 4×4 sub-block bit cost not stored (16× the size; Mage doesn't use it for H.264). Grid is 30×41 for 640×480, as the reader returns it. |
| 3. Motion vectors, intra, B-frames | `per_video/.../motion_vectors.npz` | FFmpeg `export_mvs` via PyAV, **every frame**: block size, centre, quarter-pel vector, list (−1 past / +1 future); intra map = macroblocks without a vector. Slice-threaded decode (frame threading gave different vectors each run). FFmpeg does not export *which* reference frame of a list a vector uses. |
| 4. Scores for every sampled patch | Run's video `.npz` (`patch_scores`, `block_scores`, `good`, `selected`, …) | Dumped from inside Mage's selector (`codec_logging.py`); both engines. Checked: rerunning top-k (with DCVC's per-frame cap) on the dump reproduces Mage's selection exactly, and a logged build is identical to an unlogged one. |
| 5. Selected patches | Run's video `.npz` (`selected_frame/row/col`, `selected_is_keyframe`, `selected_patch_score`, `selected_block_score`, `src_patch_position`) | From the cache entry plus the dump. |
| 6. Groups and keyframes | Run's video `.json` → `groups[]` | From `meta.json`; keyframe = each group's first frame (after Mage swaps out a bad first frame). |
| 7. Token and canvas counts | Run's video `.json` → `tokens`, `canvases`; also per question | Counted from the actual model input: `<\|image_pad\|>` total, split by source frame into keyframe / in-between; canvases in the input vs in the cache entry. |
| 8. Timing | Codec: run's video `.json` → `timing_sec` (build wall time, Mage's per-step timing for hevc). Vision / LM: per question `t_vision`, `t_language_model` | Vision = GPU-synchronised forward hooks on the vision tower; LM = rest of `generate`. Vision timing is per question because the encoder runs for every question. |
| Per question | `predictions.jsonl` | Adds `video_id`, `parsed_answer` (official first-word rule), token split, `n_canvases`, `t_vision`, `t_language_model`. |

Cache entries built before logging have no score dump; they are deleted and rebuilt on first use. `run.json` now holds
`logging_version`, so a results folder from before logging is never continued.

## Code

**`EpiPEN/` (Step 3, built 2026-12-13):** `epipen_settings.py` (mode `epipen`, `FROZEN_EPIPEN`, cache tag; entries under
`<cache>/reader_fix/epipen/<tag>/`), `epipen_geometry.py` (F fit, F to the grid, search range, epipole, line search),
`epipen_output.py` (`epipen_epipolar.{npz,json}`), `epipen_demotion.py` (Step 2's `Demotion` + Step 3 in `on_groups`;
demoted = Step 2 OR Step 3; Step 2's files keep their names). Hooks in Step 2's code, none changing its output:
`measure_frame` keeps its matches in memory, `on_groups` keeps the greys, `install` takes a state class, selection
demotes in any mode but measure. `codec_logging.method_module` dispatches on the mode; `eval_mage_vl.py --homography
epipen`; `homography_build.py --mode epipen` (and `--log-dir`); `scripts/evaluation/epipen/epipen_check.py` runs
after `homography_check.py` on every EpiPEN entry. Flexible budget: `eval_mage_vl.py --reader-fix --flexible epipen`
(run names `..._readerfix_epipen_flexible_tc<N>_...`; `token_drop.SOURCE_FOLDERS` picks `epipen/` from the tag's
mode; plain `--flexible` is unchanged and means Step 2). Phase B queue: `scripts/evaluation/epipen/epipen_debiased.txt`
(fixed tc32/16/8, then flexible tc32/16/8).

**All hyperparameters are in `hyperparameters.yaml`** at the repo root (user, 2026-12-13; read through the small
loader `hyperparameters.py`, which also checks that Step 3's F threshold still follows from Step 2's): evaluation settings, Mage's
inherited codec settings (reference only), Step 2's fixed procedure and frozen cutoff, Step 3's planned settings and
the bootstrap. `homography_settings.py`, `homography_frames.py`, `eval_mage_vl.py`, `compare_runs.py`,
`homography_build.py` and `prototype_token_drop.py` read their values from it; change a value only in the YAML. Each value
is marked chosen, preset, mirror (copies a fact about Mage) or planned. Step 2's values are hashed into the cache tag.

Method code lives in top-level folders named after the method: `homography/` (Step 2, ablation 1, and the parts
Step 3 shares: SIFT matching, warp, cutoff) and `EpiPEN/` (user, 2026-12-13: Step 3 and the code combining Step 2's
and Step 3's demotions into full EpiPEN; imports from `homography/`; also holds the user's `panorama.py` and
`utils.py`, COS 429 homework code with an affine RANSAC, so EpiPEN/ goes at the end of sys.path); everything
that runs, checks and scores it is under `scripts/evaluation/` (user, 2026-12-13). Run from the repo root; usage is also in README step 6. Scripts every run uses sit
directly in `scripts/evaluation/`; what only one family of runs uses (queue files, checks) goes in its own subfolder:
`baselines/` now, `homography/`, `epipen/` etc. as they come.

- **`baselines/`** — queue files `baselines_debiased.txt` (the six first baselines) and
  `baselines_reader_fix_debiased.txt` (corrected HEVC, tc32/16/8); `reader_fix.py` (the reader bug, the fix, and
  checks: copied frames in a score dump, and the reader asked directly with target-only on and off);
  `count_copies.py` (command line: copied-frame and copied-patch shares per run, `--reader-check DATASET/SCENE`).
- **`homography/`** (Step 2; written 2026-12-12). `eval_mage_vl.py --reader-fix --homography demote` runs it with
  the frozen settings (`homography_demotion.FROZEN_DEMOTE`; `--homography measure` logs only). Run names gain
  `_homography` (`mage_vl_codec_hevc_readerfix_homography_tc32_debiased`); `run.json` holds the full settings; each
  video record gets `homography` (settings) and `homography_result` (decision, counts, per group, timing), and its
  `.npz` the demotion's arrays prefixed `h_`. Queue file: `homography_debiased.txt` (Phase B, tc32/16/8). Before any
  homography entry is used (built or reused), `codec_logging.py` runs `homography_check.check` against the stored
  reader-fixed entry and refuses it on any failure (the question errors, the shard fails); all 822 baseline entries
  (274 videos × tc32/16/8) exist. *Layout (2026-12-13, user):* the method itself lives at the repo root in
  **`homography/homography_demotion.py`**; `scripts/evaluation/homography/` holds only what runs and checks it
  (build, check, inspect, Phase A job, queue file). `codec_logging.homography_module()` imports the method from the
  root folder; `codec_logging.homography_tools()` also puts the evaluation tools on the path.
  - Repo-root `homography/` (split into one module per step, 2026-12-13): `homography_settings.py` (constants,
    decided and frozen settings, cache tag), `homography_frames.py` (step 1: groups, keyframes, native frames,
    frame-numbering check), `homography_geometry.py` (steps 2-3: SIFT match, MAGSAC++ fit, Mage's grid, in view, D),
    `homography_cutoff.py` (step 4: Otsu, fallbacks, ceiling, demotion mask), `homography_selection.py` (step 5:
    demoted scores, baseline replay, recording), `homography_output.py` (step 6: final checks and the two files;
    file formats in its docstring). `homography_demotion.py` ties them together and re-exports the names the
    evaluation scripts use (`hd.FROZEN_DEMOTE`, `hd.settings_tag`, …).
  - `homography_demotion.py` (repo root `homography/`): the method, run inside Mage's build. `codec_logging.py` passes
    `--epipen-homography <settings>` to its launcher, which installs it before the score dump wraps the selector (the
    dump keeps Mage's original scores). Wraps `prepare_frames` (keeps Mage's frames), `build_readiness_groups`
    (after grouping, before any selection: native frames from Mage's reader, SIFT/MAGSAC++, in view, D, Otsu,
    demotion masks) and the selector (demoted scores in; records actual and replayed-baseline picks). Modes
    `measure` (scores unchanged) and `demote`. Writes `epipen_homography.{npz,json}` into the cache entry (file
    formats in its docstring). Entries live under `cache/online_codec/reader_fix/homography/<mode>-<settings hash>/`.
  - `homography_build.py`: builds entries without the model (processor only, CPU), modes `none` / `measure` /
    `demote`, videos `dev` (the 14) or names; logs real token and canvas counts to `results/homography_builds/`.
  - `homography_check.py`: invariants against the reader-fixed entry of the same video (same entry name one level
    up): frames, groups, keyframes, canvases, original scores, baseline replay = baseline build's selection,
    keyframes never demoted, scores unchanged outside the mask; measure: identical selection.
  - `phase_a.slurm`: Phase A as a job array over a videos file (`sbatch --array=0-5
    scripts/evaluation/homography/phase_a.slurm holdstill/splits/dev_videos.txt`): per video and tc, baseline and
    measure builds, invariant check, pictures.
  - `homography_inspect.py`: Phase A pictures (D histograms with Otsu cutoffs, match quality against distance to the
    keyframe, per-frame panels: frame | warped keyframe | difference | blocks).
- **`flexible/`** (flexible budget; prototype 2026-12-12, in `eval_mage_vl.py` since 2026-12-13).
  `eval_mage_vl.py --reader-fix --flexible` (not with `--homography`) installs `token_drop` with the frozen demote
  tag; the video's demote entry must already exist (built by the `--homography demote` run of the same tc), nothing
  is rebuilt. Run names gain `_flexible` (`mage_vl_codec_hevc_readerfix_flexible_tc32_debiased_heldout_ids`);
  `run.json` holds `flexible` (source tag and the demote settings). Video records get `flexible` (decision, tokens
  and canvases before/after) and `.npz` arrays `f_kept_positions` / `f_dropped_positions` (frame, row, col per
  patch, in each canvas's **raster** order; *corrected 2026-12-13:* not the model's input order, which is 2×2 block
  order per canvas, as in the input's `patch_positions`. The kept list is filtered, so it cannot be reordered
  directly: `token_drop.input_order_positions(npz)` rebuilds each canvas's full positions and keep mask from
  `src_patch_position`, reorders both, then filters; checked equal to the real input on 6 videos); each question gets `n_flexible_dropped_tokens`. Since 2026-12-13 the video
  record's `timing_sec.homography_source` also holds the source demote entry's build time and homography steps
  (runs before that: take them from the `--homography demote` run's record of the same video and tc), and
  `token_drop` checks each source entry's recorded settings (JSON and .npz) against the tag and the run's settings. Queue file: `flexible_debiased.txt`
  (tc32, tc16, tc8).
  - `token_drop.py`: `install(processor, source_tag)` wraps four helpers of Mage's codec processor module
    (`process_codec_video`, `drop_padding_canvases`, `codec_image_processor_outputs`,
    `codec_positions_for_processor`) and drops the baseline picks that the frozen Step 2 rule demotes, as whole 2×2
    blocks, before the vision encoder. A canvas with k kept tokens becomes grid row `[1, 2, 2k]`; a canvas with none
    is left out. The model is not changed. The demotion comes from the homography entry of the same video: a demote
    entry's `demoted`, or the frozen rule recomputed from a measure entry's D (identical on all 329 demote entries
    checked). Keyframe tokens are never dropped; every in-between token must be a `baseline_selected` block of that
    entry, else the call fails.
  - `prototype_token_drop.py`: local check on development videos (Journal 2026-12-12, "Token-drop prototype").
- **`--reader-fix`** (`eval_mage_vl.py`, hevc only): `codec_logging.py` adds Mage's `--disable_target_only` to the
  cv-preinfer command and builds under `cache/online_codec/reader_fix/` (Mage's cache key ignores the flag). Each
  build's `epipen_build.json` records `reader_fix`; an entry whose value differs from the run's is refused. Run
  names gain `_readerfix` (`mage_vl_codec_hevc_readerfix_tc32_debiased`); `run.json` records `reader_fix` only when
  on, so the released baselines' folders still match.

- **`compare_runs.py`** — paired comparison of two finished runs on their shared (or `--ids-file`) questions: official
  scores per task, mean tokens, questions changed, paired bootstrap over videos of the overall difference (also per
  source). `--json` writes the result (`results/comparisons/`).
- **`vsibench.py`** — loads questions (`full`, `debiased`, `pruned`, or any `.jsonl`/`.parquet`; optional id list),
  builds the official prompt, and scores answers exactly like the official lmms-eval task: first word of the output,
  exact letter match for multiple choice, mean relative accuracy (10 thresholds, 0.50–0.95) for numbers, overall = mean
  of the 8 tasks with the three relative-direction levels averaged into one. On a partial subset missing some
  relative-direction levels, the levels present are averaged (the official code has no rule for this; complete
  configs are unaffected). As a script it scores a predictions file (`--subset debiased` to score only those
  questions).
- **`eval_mage_vl.py`** — loads Mage-VL once, sorts questions by video, and answers each with greedy decoding and
  16 new tokens. Backends: `codec` (`--codec-engine hevc` = Mage default, or `dcvc-rt` = neural codec;
  `--target-canvas`) or `frames` (`--num-frames`). For `dcvc-rt` the script points Mage at the snapshot's
  `neural_codec/` folder, because transformers' module cache holds only the `.py` files. DCVC-RT preparation takes
  ~44 s per new video at tc32 (vs 2–7 s for `hevc`), so a tc32 DCVC-RT pass over 274 debiased videos needs ~3.5 h of
  preparation: shard it. Defaults follow Mage's `inference_base.py`:
  - codec `--patch 16`;
  - `--max-pixels` 150,000 for codec;
  - for frames, the processor's own 4,000,000, which leaves VSI-Bench's 640×480 frames at full size (32 frames =
    9,600 visual tokens). With `--max-pixels 150000`, frames are 320×416, as on the codec canvases (4,160 tokens).
    The frames budget is set on the shared image processor (`size["longest_edge"]`), because the frames path takes
    no per-call budget.

  The model is pinned to the cached snapshot's commit, which is recorded in `run.json`.
  - **Sharding:** `--num-shards N` deals the sorted videos round-robin into N shards, so all of a video's questions
    stay in one shard. `--shard` defaults to `$SLURM_ARRAY_TASK_ID`. An array job without `--num-shards` is refused.
  - **Idempotent reruns:** the same command can be resubmitted after a timeout or crash.
    - Answered questions are skipped, by any shard and under any shard count.
    - Errored questions are retried.
    - The shard's own file is rewritten atomically at start, which drops old error records and any line cut off by a
      kill.
    - A POSIX lock per shard file (works across nodes on GPFS, released when the process dies) stops a duplicate
      submission from running the same shard twice.
    - `run.json` fixes the settings of a results folder, so a rerun with different settings is refused. It also
      records an md5 of the selected questions' content (a question file edited in place is caught) and the model
      revision (a new snapshot is caught). It is checked and created under a lock, so two launches with different
      settings can't both claim a new folder.
    - Mage's codec cache is already safe: each entry is built in a temporary folder and renamed when done.
  - **Outputs** in `results/<run>/`:
    - `run.json`: the settings;
    - `shards/predictions.shard{i}of{N}.jsonl`: one line per question;
    - `shards/summary.shard{i}of{N}.json`;
    - `shards/jobs.jsonl`: one line per job, with Slurm IDs, host, GPU, model revision, versions and arguments;
    - `predictions.jsonl` and `summary.json`: merged and written atomically by whichever shard answers the run's
      last question. `--merge-only` reports progress per shard (and merges if complete) without loading the model.
  - Exits non-zero if any question in the shard errored, so the Slurm job shows as failed.
- **`video_records.py`** — logging items 1–3 for one video, written once to `results/per_video/` and shared by all
  runs; the evaluator builds missing ones, or precompute on CPU with `--questions debiased`.
- **`codec_logging.py`** — logging item 4. Inside the evaluator it swaps the `subprocess` module of Mage's codec
  module for a stand-in that runs the same codec command through this file; there it wraps Mage's selector, runs
  Mage's own entry point, and writes `epipen_scores.npz` into the cache entry. Unknown codec commands are refused
  rather than run unlogged.
- **`video_records.slurm`** — CPU job (`cpu` partition, account `karthikn`, 8 CPUs, 32 GB, 1 h) running
  `video_records.py` with one video per CPU; takes the evaluator's arguments and ignores the ones it doesn't use.
- **`submit_eval.sh`** — one command per evaluation, from a login node: checks the arguments and the results
  folder with `eval_mage_vl.py --merge-only` (this creates `results/<run>/run.json`, claiming the folder for these
  settings), submits nothing if the run is complete, submits `video_records.slurm` only if some video lacks records,
  then the shards as a job array with `--dependency=afterok:<records job> --kill-on-invalid-dep=yes` (if the records
  job fails, Slurm cancels the shards instead of leaving them pending). Options: `--shards N`, `--gpu-time T`,
  `--pli` (H100s instead of Della A100s), `--no-records-job` (shards build missing records themselves), `--dry-run`.
  Two jobs rather than one because a Slurm job has one resource request.
- **`submit_queue.sh <queue file>`** + **`queue_next.slurm`** — runs a list of evaluations one after another from a
  single command. Each call skips complete runs, submits the first incomplete one with `submit_eval.sh`, and queues
  `queue_next.slurm` with `--dependency=afterany:<that run>`; that job calls `submit_queue.sh` again (next run, or the
  same run resubmitted if incomplete; stops after 3 attempts). State in `results/queues/<name>.log`. Runs under a
  per-queue lock; records each evaluation before its follow-up and repairs a missing follow-up; checks queue capacity
  first (retry in 15 min if full); a second call while a follow-up job is queued does nothing. Needed because gputest allows 25 queued jobs per user and the six
  baselines have 72 shards. The follow-up job takes a GPU only to be routed to gputest (CPU queue ~13 h).
  `baselines/baselines_debiased.txt`: the six first baselines (hevc 8 shards, DCVC-RT 16 shards, 30-min shards).
- **`eval_mage_vl.slurm`** — 1 Della A100 (account `karthikn`, `--gres=gpu:a100:1`, no MIG), 4 CPUs, 32 GB, 2 h;
  jobs of ≤30 min are routed to `gputest` (max 3 running per user). PLI H100s via `submit_eval.sh --pli`. Sets the offline variables and
  `ONLINE_CODEC_CACHE_DIR=cache/online_codec`. Arguments pass through to `eval_mage_vl.py`; submit with
  `--array=0-(N-1)` plus `--num-shards N` to shard.
- **`vsibench.read_predictions`** — reads prediction files tolerantly: it skips cut-off lines, and a successful record
  for an id beats any error record. Used by both the runner and the scorer.
- **Test (local H100, 12 debiased questions, tc32):** codec preparation 2–7 s per new video and ~0.1 s when cached;
  answering ~0.5 s per question; 4,160–4,680 visual tokens per question; all outputs in the expected short form.
  Estimated full runs: debiased ~45 min, full set ~70 min, at tc32 on one GPU.

## Project summary

On videos where there is a large amount of camera motion over the same still scene, current codec-based token
reduction methods such as Mage-VL have little effect: camera motion produces large motion vectors even though nothing
in the scene itself has changed. By using homographies and epipolar geometry to estimate the differences caused only
by camera motion, we can cut costs and keep similar accuracy, avoiding redundant visual tokens that show the same part
of the scene again and add no useful visual context for the model.

**What the project is for (user, 2026-12-12).** A class final project: the idea counts most toward the grade, and
the results matter less. The results are there to tell us whether the idea is worth pursuing beyond the course,
not to deliver a strong headline number.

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

Core loop (revised again 2026-12-12; the original pitch used codec residuals, and an earlier revision codec motion
vectors with chained homographies; neither is used now):

1. Mage builds its groups from bit cost as usual; each group's keyframe (first usable frame) is encoded whole.
2. Match each other sampled frame directly to its group's keyframe with SIFT and fit a homography with MAGSAC++.
3. Warp the keyframe into the frame and compare pixels per 2×2 block. Bit cost stays the base score.
4. Demote blocks that are in view and look the same (below a per-video Otsu cutoff), so Mage's top-k spends its
   budget on blocks that are new or changed.
5. Later versions: count patches already admitted in the group as "seen" too (Step 2 uses only the keyframe), and
   treat parallax with the epipole (Step 3).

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
- Note: Mage's released code scores patches by **bit cost**, keeps the first frame of each group whole as its keyframe,
  and selects 2×2 blocks of patches from the other frames (see Technical notes).

### Step 1b. Premise check (before building Steps 2–3)

*2026-12-13: now end-of-project analysis, not a gate (Decisions); Step 3 is built regardless.*

Bit cost may already discount pure pans. In a clean pan, motion compensation leaves small residuals, and the encoder
codes neighbouring motion vectors predictively (H.264 skip/direct modes and motion-vector prediction; HEVC merge mode),
so a whole field of identical vectors also costs few bits. If so, Mage already treats a simple pan as cheap, and the
overspending is mainly in:

- **parallax**, where vectors vary with depth and cost more;
- **rotation, roll and zoom**, which block translation can't model, so residuals stay high;
- **fast motion** beyond the encoder's search range, which gets intra-coded;
- **gradual drift**: bit cost measures change against the codec's previous frame, while the model's reference is the
  group's keyframe.

VSI-Bench walkthroughs have plenty of parallax and turning, so the problem probably still exists, but its source may
differ from what we assumed. Cheap check: on a few videos, compare each patch's bit cost with how well the
homography explains it.

- If high-cost **selected** patches are mostly ones the homography explains, the premise holds and Step 2 is the core.
- If they are mostly **parallax**, Step 3 becomes the main contribution rather than an extension.

### Step 2. Homography fix (ablation 1)

*Rewritten 2026-12-12 to match the Decisions ("Step 2 pipeline and cutoff rule", "Step 2, second Codex review");
those entries are the full specification.* A preliminary version: its accuracy is not expected to be strong.

- **Geometry from SIFT, not codec motion vectors.** The files are x264 with `ref=3`, 3 B-frames and pyramids, so a
  vector's reference frame is unknown. SIFT on full-resolution frames (640×480, or 480×640 for portrait videos),
  Lowe's ratio test at 0.8, homography fitted with MAGSAC++ (OpenCV), then scaled to Mage's grid using the sizes in
  that video's `meta.json` (Technical notes, "Frame geometry"). Inlier threshold 3.0 native px of reprojection
  error (OpenCV's default; MAGSAC++ treats it as the largest noise level considered), maxIters 2000, confidence
  0.995. It implies a feature-position noise σ = 3.0 / √5.991 ≈ 1.23 px (Hartley & Zisserman: 95% of correct
  matches kept for a point constraint, χ² with 2 degrees of freedom), which Step 3's threshold reuses. All values:
  `hyperparameters.py`.
- **Reference is the group's keyframe**, matched directly (no chaining through in-between frames).
- **No trust check** in the first run (ablation). A frame whose fit fails numerically keeps its original scores.
- **Base score is bit cost.** A 2×2 block is **demoted** (ranked below every non-demoted block, original order kept)
  if it is (1) **in view**: all of it maps inside the keyframe, and (2) **looks the same**: D, the mean absolute
  pixel difference to the warped keyframe, is at or below the video's Otsu cutoff. Mage's top-k then runs unchanged.
  "Moved with the camera" is implied by (2); "already seen" counts only the keyframe in this version (patches already
  admitted in the group are a later extension).
- **Cutoffs set on the development split** (revised 2026-12-12: 20%/80% split, Decisions): the procedure is
  settled on the 55 development videos (Phase A), frozen, then run once on the 219 held-out videos (Phase B). (Before
  the split: settled label-free on the 14 `full`-only videos, then all 274; withdrawn.)

### Step 3. Parallax with epipolar geometry (ablation 2)

When the camera moves sideways or forward, closer objects shift more than farther ones, so the Step 2 warp can't
explain them. For anything that isn't moving, this extra shift lies along the point's epipolar line, the line
through the epipole (the image of the other camera position). Searching along that line finds still scenery at
other depths that Step 2 misses.

*Design 2026-12-13, decided with the user (Decisions): SIFT correspondences (not codec motion vectors: B-frames
and `ref=3` leave a vector's reference frame unknown); a search along each block's epipolar line; **no trust check**
(the plain version first; trust checks are planned add-ons, Open questions); a fixed search range of ±32 grid px
(*changed 2026-12-13 from a per-frame range, which collapsed; Decisions*); Step 2's cutoff reused; settings preselected, not tuned. Code in `EpiPEN/` (Code). Corrected
after Codex review the same day: coordinate conventions, Step 2 kept explicitly, fallbacks, wording. The original
text (epipole from motion vectors, score multiplied by a factor in (0, 1)) is replaced; see the Journal.*

**Conventions.** Step 2's H maps keyframe → frame (`cv2.findHomography(pts_key, pts_frame)`, native pixels), so a
frame point c is predicted in the keyframe at H⁻¹c. F is fitted to the same (keyframe, frame) matches, so
x_frameᵀ F x_key = 0, and the epipolar line in the keyframe of a frame point c is l = Fᵀc (OpenCV's convention).
Both are fitted in native pixels and moved to Mage's grid with the same scale matrix A (`scale_matrix`; keyframe and
frame have the same size): H_grid = A H A⁻¹ as in Step 2, and F_grid = A⁻ᵀ F A⁻¹ (a line transforms differently
from a point).

Per frame, against its group's keyframe, after Step 2:

1. **Fit F.** `cv2.findFundamentalMat(pts_key, pts_frame, cv2.USAC_MAGSAC, ransacReprojThreshold=2.40,
   confidence=0.995, maxIters=2000)` on the ratio-0.8 matches. Threshold derived, not copied (user, 2026-12-13): F
   is scored by distance to the epipolar line (OpenCV: Sampson-type, native px), a constraint in one direction,
   so with Step 2's implied noise σ ≈ 1.23 px the 95% threshold is √3.841 · σ = 1.96σ ≈ 2.40 px (H's 3.0 px is
   √5.991 · σ, two directions). Both thresholds then rest on one stated noise assumption. No camera intrinsics (the
   videos carry none). Matches on moving objects mostly fall out as outliers.
2. **No trust check** (user): F is used for every frame. Fallbacks, not checks: if F cannot be fitted (too few
   matches for OpenCV, no or non-finite F), if H failed in Step 2, or if Step 2 produced no cutoff for the video
   (its separation or size fallback), the frame or video keeps exactly its Step 2 result.
3. **Search range R = 32 grid px, fixed** (user, 2026-12-13; one 2×2 block, about 48 native px). Mage resizes
   every VSI-Bench video to the same 320×416 grid, so R is the same share of the frame for every video; it does not
   adapt to how far the camera moved, so larger parallax is missed (accepted: the plain version errs towards fewer
   demotions). *Parallax matches* are still counted and their shifts logged (not used): matches that are F-inliers
   and H-outliers (each fit's own mask); a shift is the signed distance along l = Fᵀx_frame between the foot of
   H⁻¹x_frame on l and the foot of x_key on l (grid pixels). *Replaced:* R = 95th percentile of |shift| + 32 px per
   frame. With a median of 12 parallax matches per frame it followed single wrong matches (median R 280 px; Journal
   "Step 3 built").
4. **Search along the line, per block** (an approximation). For each eligible block (Step 2's eligibility) that
   Step 2 did not demote, with centre c: start s = the foot of H⁻¹c on l = Fᵀc, u = unit direction of l. For
   t = −R … R in 1 px steps, sample the keyframe at H⁻¹q + (s − H⁻¹c) + t·u for every pixel q of the block, and
   take D(t), the mean absolute grey difference, as in Step 2 (same greys, bilinear). The whole H-warped block is
   translated by its centre's shift: this does not enforce each pixel's own epipolar displacement, and is wrong
   across depth boundaries inside a block. Positions where the shifted block is not entirely inside the keyframe are
   skipped. Skipped blocks (search not defined): the block that contains the frame's epipole, tested only when the
   epipole is finite (an epipole at infinity is not turned into pixel coordinates); a zero or non-finite line
   direction; H⁻¹c behind the camera (w at or below Step 2's min_w). Because H and F are fitted separately they
   need not agree, so t = 0 (at s) can differ from Step 2's position H⁻¹c.
5. **Demote.** step3_demoted = min over t of D(t) at or below the video's Step 2 cutoff (the value computed from
   Step 2's original D distribution, not an Otsu recomputed on the minima; user). **final_demoted = step2_demoted OR
   step3_demoted**, so Step 2's demotions are kept whatever the search does. Demotion works as in Step 2 (ranked
   below every non-demoted block, original order kept), so the fixed-budget machinery is reused unchanged. The
   flexible budget reads EpiPEN's `epipen/<tag>/` entries (same files, `demoted` = the OR) with `--flexible epipen`
   (added 2026-12-13).

**Preselected settings** (user, 2026-12-13; fixed in advance, not tuned): R = ±32 grid px, 1 px step,
the F threshold above (2.40 px, derived from Step 2's), skipping only the block containing the epipole. They are
choices; no search over them. All are in `hyperparameters.yaml` (`step3`).

**What it can and cannot tell apart.** Still scenery at another depth than the plane H fits shifts along its
epipolar line, so the search can find it. A low D does not prove the content is static or already seen: repetitive
or plain texture can match by chance along the line, and a moving object whose motion happens to lie along the
line can pass. Taking the minimum over many positions lowers every block's D a little, so some changed blocks will
be demoted; how many is what the sanity check looks at (a uniqueness test is one of the planned add-ons).

**No Phase A gate** (user, 2026-12-13; Decisions). The settings are preselected and not tuned, so nothing a
development-set look could show would change what runs; correctness is covered by the synthetic test and the
invariant checks on every build. Step 3 runs once per budget on the 219 held-out videos (Phase B; queue file
`scripts/evaluation/epipen/epipen_debiased.txt`), fixed and flexible, compared with `readerfix` and with the
homography-only runs. **End-of-project analysis** (with the Step 1b premise check), on the development videos and
without answers: overlays of correspondences, warps and the best line matches; added demotions on repetitive texture;
distribution of best shifts (how many sit at the ±32 edge) and search lengths; share of frames with few parallax
matches (nearly pure rotation, the evidence for the first add-on); runtime. If it shows mostly chance matches, an
add-on is a new, separately evaluated version, not a fix to this one.

**Logged.** Per frame: F_grid, fit status, F-inlier and parallax-match counts, R, the 95th percentile of the
parallax shifts (logged only), the epipole (homogeneous). Per
block: s, best t, D at t = 0, min D, number of positions searched, step2_demoted, step3_demoted. Step 3 runtime per
video. (GRIC is not computed in this version; it belongs to the add-on.) Cost: about 130 blocks × up to
65 positions × 32×32 pixels per frame, vectorised; measured 22–30 s per video at tc32 (Journal "Fixed range built").

### Step 4. Full evaluation

Versions (revised 2026-12-12; the old "motion term removed" baseline is dropped because Mage's released code has no
motion term):

1. **Mage-VL default** (bit-cost selection), as released.
1b. **Mage-VL default, frame reading corrected** (`--reader-fix`): the same with Mage's own reader switch, so no
   sampled frame is a copy of an earlier one (Technical notes). A corrected baseline, not part of EpiPEN: EpiPEN is
   compared mainly against it, and the gap between 1 and 1b is reported as a finding of its own.
2. **Mage-VL's DCVC-RT option** (neural codec; has no copied frames).
3. *Optional:* **motion-magnitude selector** following the paper's description, to show how badly a naive motion-based
   score handles camera motion.
4. **EpiPEN, homography only:** bit cost, with blocks that are in view and look the same as the warped keyframe
   demoted (Step 2).
5. **EpiPEN, homography + epipolar:** as 4, and parallax patches also get a lowered score (Step 3).

Optional, if time allows or as future work: FlashGaze and VideoLLaMA3-7B variants.

Run each version two ways:

- **Fixed top-k budget:** the same number of tokens as the baseline's tc8, tc16 and tc32 runs (matched to their logged
  token counts), with freed slots given to the next-best patches. We want to match the baseline's tc32 accuracy using
  only tc16 or tc8 amounts of tokens.
- **Flexible budget:** leave freed slots empty, so videos with little new content use fewer tokens instead of being
  filled up to tc32, tc16 or tc8. Mechanism (2026-12-12, Journal "Flexible budget looked into", corrected): keep the
  baseline's (`readerfix`) picks, drop the demoted ones as single 2×2 blocks **before the vision encoder** (no
  padding, no partly empty canvases), so the saving covers vision compute as well as language-model tokens.

Test on the 219 held-out debiased videos (1,928 questions; revised 2026-12-12, Decisions: 20%/80% split; the
baselines are scored on the same questions), plus Charades if time allows. Report:

- accuracy against the **logged** number of visual tokens (x-axis is actual tokens, not tc), with canvas counts, and
  tokens saved at the same accuracy;
- total running time, including our extra processing;
- results by type of camera motion and by type of question;
- for every question whose answer changed, which patches were dropped, to see whether we removed something the model
  needed.

### Notes for the report

- The Mage-VL paper describes its patch score as motion-vector magnitude plus residual energy; the released code
  scores by bit cost (`score_source: bitcost`). We evaluate the released code, and say so.
- VSI-Bench videos are H.264. Mage's `engine="hevc"` is the name of its traditional-codec path, not the file format.
- Cost of the flexible budget: the homography step runs once per video and budget setting and is cached; the
  token saving applies to every question. Per video, total time = H + Q·c, and the flexible budget is cheaper
  once Q > H / δ, where H is the homography step, Q the number of questions and δ the saving per question. H is
  measured (≈ 10–13 s per video at tc32, four videos); δ is not. The logged per-question times (vision + language
  model, held-out, vs `readerfix`) give δ = 1.8 ms at tc32 (vision −4.8 ms, language model +3.0 ms), 5.1 ms at
  tc16 and 13.8 ms at tc8. tc8 drops the fewest tokens (1.5%) yet shows the largest saving, so these numbers
  mostly reflect which A100 type each shard ran on: they do not establish a positive saving at all
  (*corrected 2026-12-13* after review; this note first gave 3,000 questions as the break-even point). As an
  illustration only: if a question saved 4 ms (the vision-encoder difference at tc32), break-even would be
  about 3,000 questions per video; VSI-Bench asks about 9 (1,928 over 219 videos). Measuring δ properly would
  need both runs on the same GPU. A system that caches the vision output, or the language model's cache for the
  video, across questions would save even less per question. The limit is the token reduction (1.5–4.7%), not the one-time cost: only a
  much larger reduction (e.g. from Step 3) would make the saving matter. The homography step runs on the CPU,
  so it could also run ahead of time alongside the GPU. Report framing: "amortizable in principle; at our token
  reduction the per-question saving is too small for that to matter."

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
- **How Mage-VL's codec path selects patches** (checked on cached output for ARKitScenes `41069025` at tc32):
  - It reads the original VSI-Bench file directly (no re-encode) with `cv_reader_fast`, a compiled reader in
    `codec-video-prep` with its own bundled FFmpeg libraries.
  - **Patches are scored by bit cost** (`score_source: bitcost`): how many bits the encoder spent on each block. Motion
    vectors are not used in the default path.
  - It samples 256 frames uniformly (tc32), shifting samples off codec I-frames (`avoid_keyframes`), and resizes to
    320×416, a 20×26 grid of 16-px patches (portrait videos: 416×320, 26×20; see "Frame geometry" below).
- **Frame geometry (checked 2026-12-12).** 222 of the 274 debiased videos are landscape 640×480 (W×H); **52
  ARKitScenes videos are portrait, 480×640** (stored that way in the stream: `stream_hw` [640, 480] as H×W, not a
  rotation flag). In H×W, Mage resizes 480×640 → 320×416 (landscape) and 640×480 → 416×320 (portrait), so x and y
  scale differently (0.65 along the long side, 0.667 along the short side), and pads the bottom and right to a
  multiple of 16 (no padding at either size, but the code allows it). Each cache entry's `meta.json`
  records `orig_hw`, `resize_hw` and `padded_hw`: geometry code must read those, scale with
  `S = diag(resize_w / orig_w, resize_h / orig_h, 1)` (H_grid = S · H · S⁻¹), and treat padding as never in view.
  Both orientations give 130 2×2 blocks per frame.
  - Frames are split into groups by a "readiness" rule. **The first frame of each group is kept whole** (520 patches)
    — this is Mage's keyframe, not the codec's I-frame. Other frames in the group contribute selected **2×2 blocks** of
    patches, ranked by bit cost.
  - Each group fills 4 canvases. tc32 gave **9 groups → 36 canvases, 18,720 patches, 4,680 visual tokens** (2×2
    merge), so `target_canvas` is a target, not an exact budget. Token counts must be logged, not assumed.
  - The cache folder per video and setting holds `meta.json` (video metadata, sampling, groups, per-step timing),
    `src_patch_position.npy` (frame, row, column of every canvas patch), `frame_ids.npy` (sampled frames) and the
    canvas images.
  - VSI-Bench videos contain B-frames, so motion vectors can point to future frames.
- **Mage's selection in detail** (read from `codec_selector/core/pipeline.py`, `plugins/groupers/readiness.py`,
  `plugins/selectors/topk_2x2_bitcost.py`, codec-video-prep 0.2.5; settings from a cached `meta.json`):
  - Sampling: tc × 8 frames, uniform; samples on codec I-frames are moved one frame later.
  - Score: H.264 macroblock bit cost → `log1p` → divided by **that frame's own** 99th percentile, clipped to
    [0, 1] → nearest-neighbour resize to 320×416 → summed per patch, then per 2×2 block (130 blocks per frame).
    Scores are relative within each frame, so a nearly static frame still has blocks near 1.
  - Groups: threshold = mean top-390 block-score sum over fixed 32-frame chunks; each group grows from 8 sampled
    frames (max 64) until that sum passes the threshold with picks spread over 3 time bins, and stops once a frame
    adds < 5%. Trailing frames short of 8 are dropped.
  - Selection: first usable frame of the group whole (520 patches); the other 3 canvases = global top 390 blocks
    over all other frames. No per-frame cap (hevc), no comparison with the keyframe or other picks; the only pixel
    check is `frame_is_bad` (black, solid or corrupt frames), one frame at a time. Bit cost compares a block with
    the encoder's reference (about 1/30 s earlier), not with the keyframe or the patches already picked.
  - Consequence: keyframe tokens are exactly 25% of every run's tokens, and tc changes the **number of groups**
    (HEVC mean 8.4 / 4.1 / 2.0 at tc32/16/8), not the in-between budget per group. Freed in-between slots cannot
    buy more keyframes unless grouping changes.
- **Copied frames in Mage's HEVC path (found 2026-12-12).** Mage reads only its sampled frames, with `cv_reader_fast`
  in "target-only" mode (default). In that mode the reader returns no bit cost for most sampled **P-frames**, and
  `cv_reader_fetch_bitcost` then silently replaces the whole record, **pixels included**, with the previous sampled
  frame's. Those canvases show the earlier frame again under the later frame's id and timestamp; identical scores
  make top-k pick the same blocks in both.
  - Debiased baselines, dense check (`count_copies.py`; every sampled frame against its own frame in our full-video
    read): frames that are another sampled frame's 16.7% / 20.9% / 21.5% at tc32 / 16 / 8 (11,645 / 7,286 / 3,741
    frames; every mismatched frame is a copy of another sampled frame); videos affected 233 / 267 / 273 of 274.
    The within-group heuristic finds slightly fewer (16.1% / 20.4% / 21.2%); in-between patches selected from those
    frames: 16.9% / 20.9% / 21.2%. DCVC-RT: none. Corrected (`readerfix`) runs: 0 of 121,008 sampled frames wrong.
  - Checked on scannetpp/09c1414f1b: 79 of 83 sampled P-frames come back without bit cost (B-frames all fine);
    patches labelled frame 85 match decoded frame 64 (mean difference 3.7 grey levels) and not frame 85 (110).
    Our full-video records (`bitcost_mb.npz`) are not affected: no frame of the 274 videos repeats its predecessor.
  - Fix: Mage's own `cv-preinfer --disable_target_only` ("Disable target-only bitcost pruning for legacy-compatible
    bitcost maps"; sets `CVR_DISABLE_TARGET_ONLY=1`), which Mage-VL's processor never passes. Every frame then gets
    its own pixels and the same bit cost as a full read, at the same reading time (6.8 s vs 6.7 s for 256 frames).
    The switch is Mage's; that its default duplicates frames is our finding.
  - Grouping uses bit cost, so a fixed build can have different groups and token counts (09c1414f1b at tc32: 9 groups
    / 4,680 tokens fixed vs 8 / 4,160 released). Compare against logged tokens, as planned.
- **numpy must stay below 2** (`codec-video-prep` requires it): use pandas<3 and pyarrow<20 with numpy 1.26.4.
- **Reported accuracy.** The Mage-VL README reports **64.3** on VSI-Bench for Mage-VL-4B (Qwen3-VL-4B: 53.3). It does
  not say which codec settings or VSI-Bench version that used.
- **VSI-Bench.** `full` config: 5,130 questions, 288 scenes, all videos present. Question types: object size (953),
  absolute distance (834), relative distance (710), appearance order (618), counting (565), relative direction
  easy/medium/hard (217/378/373), room size (288), route planning (194). Videos come from ARKitScenes (150), ScanNet
  (312) and ScanNet++ (50). The `debiased` and `pruned` configs are the parquet files.

## Open questions

- **Step 3 add-ons, planned after the plain version** (user, 2026-12-13: build the plain version first, then add
  trust checks). In order of simplicity:
  1. *Parallax count:* if fewer than N of the frame's matches fit F but not H, no search (t = 0 only, i.e. the
     Step 2 result). Uses the count the search range already computes; N set on the development split. Why: in a
     pure-rotation frame F is undetermined; its lines still pass through H's prediction, so t = 0 still finds what
     Step 2 finds, but the search runs in an arbitrary direction and can only add chance matches.
  2. *GRIC* of F against H per frame (Torr; Background): no N, standard penalty constants, but needs a noise
     estimate.
  3. *Uniqueness* per block: the best shift must be clearly better than the others, as in stereo matching.
  4. *Plain RANSAC instead of MAGSAC++* (user, 2026-12-13), using the course's RANSAC (`EpiPEN/panorama.py`, which
     fits an affine transform; it would need a homography and an 8-point F fit; `utils.py` is in `EpiPEN/`).
     As written it fits each candidate on 20% of all matches, not a minimal sample. Tested 2026-12-13 on synthetic
     affine matches: exact with 5–10% wrong matches, fails with 30% (3 of 140 correct matches found: a 40-match
     sample is all correct with probability 6×10⁻⁷). In our data the median frame has 74% of its SIFT matches
     outside H's 3 px threshold (p25 62%, p90 89%; 98% of frames above 10%; 28,254 frames of 207 measure entries),
     so the ablation needs minimal samples (4 matches for H, 7–8 for F) and enough iterations for that outlier rate.
  Like Step 2's missing trust check, each is an ablation on top of the plain fit.

- ~~**Dev/held-out split.**~~ Resolved 2026-12-12: first no split, then (same day) a 20%/80% split by video
  (`holdstill/splits/`; see Decisions).
- **Which reported number to match.** What settings produced Mage-VL's 64.3 on VSI-Bench (codec or frames, tc,
  `full` or `debiased`)? Check the Mage paper before comparing in Step 1. Our debiased HEVC tc32 baseline scored
  54.3; the user expects debiased scores to differ from the reported number, so this gap alone is not treated as a
  setup problem (2026-12-12). The debiased subset removes questions that can be answered without the video (from
  text and priors alone), so scores on it are expected to be lower. A like-for-like check would need a `full` run.
  (The message of commit d938b32 states this the wrong way round; this entry is the correct statement.)
- **Scoring.** VSI-Bench mixes multiple-choice and numeric answers. Use the benchmark's official metrics (accuracy for
  multiple choice, mean relative accuracy for numbers).
- **Correspondences for Step 3.** *Resolved 2026-12-13 (Decisions): SIFT matches, plus a search along each block's
  epipolar line.* Step 2 uses SIFT matches to the keyframe, which sidesteps the B-frame problem
  (Decisions 2026-12-12). Step 3's text still finds the epipole from codec motion vectors the warp didn't explain;
  decide whether it uses the SIFT matches the homography rejected instead. If motion vectors stay: the files contain
  B-frames (frames 1 and 19 of `arkitscenes/41069025` are B), `ref=3`, so a vector's reference frame is unknown;
  either handle that or make a no-B-frame encode used only for geometry, frames aligned to the originals.
- **Default settings.** Mage's config sets codec `patch` 14 and leaves the canvas pixel budget at 4,000,000;
  `inference_base.py` passes 16 and 150,000 (what our script uses, what the cache above was built with, and what the
  six baselines used). Still unconfirmed which of the two Mage's reported numbers used; methods must use the same
  settings as the baselines they are compared with.

## Decisions

- **2026-12-11** Use torch 2.10 (cu130) instead of the newest torch, because prebuilt mamba-ssm and causal-conv1d
  wheels exist only up to 2.10.
- **2026-12-11** Leave out flash-attn: no prebuilt wheel for torch 2.9 or later, and Mage-VL doesn't need it.
- **2026-12-11** Mage and VSI-Bench are git submodules; VSI-Bench videos stay out of git.
- **2026-12-12** Score with the official VSI-Bench prompts and metrics, so numbers compare with published ones.
- **2026-12-12** No full evaluation job is submitted without an explicit go-ahead. Short tests (`--limit`) on the local
  H100 are fine.
- **2026-12-12** Every evaluation run must meet the [run logging requirements](#run-logging-requirements).
- **2026-12-12** Run the Step 1b premise check (bit cost vs. homography explanation) before building Steps 2–3; its
  result decides whether Step 2 or Step 3 is the core contribution.
- **2026-12-13** (user) The Step 1b premise check no longer comes before Step 3; it becomes analysis at the end
  (sorting the selected in-between blocks into explained by the homography, by parallax, out of view, or
  unexplained). Reason: the epipolar step is the project's idea (its title, and Step 2 was always ablation 1), and
  the idea is what the course grades, so Step 3 is built whatever the check finds. Even as first written, the check
  only decided whether Step 2 or Step 3 is the core, not whether to build Step 3. Replaces the 2026-12-12 entry
  above.
- **2026-12-13** (user) Step 3 finds each block's correspondence by searching along its epipolar line in the
  keyframe, using the SIFT matches of Step 2 to fit the epipolar geometry (not codec motion vectors). The rest of
  the Step 3 draft is a proposal awaiting review.
- **2026-12-13** (user) No trust check in Step 3, as in Step 2: F is used for every frame (a numerically failed fit
  keeps the Step 2 result). The point is whether the classical epipolar fit helps on its own; GRIC and similar
  checks are a possible add-on later (Open questions).
- **2026-12-13** (user) Step 3 keeps Step 2's frozen cutoff rule (Otsu on D, capped at 12 grey levels), now applied
  to the minimum D over the line search, so the search is the only difference between the two ablations. Read as:
  each video's cutoff is the value Step 2 computes from D at zero shift, not an Otsu recomputed on the minima
  (which would move with the search).
- **2026-12-13** (user) **No Phase A gate for Step 3.** Its settings are preselected and not tuned, so a
  development-set sanity check could not change what runs; bugs are covered by the synthetic test and the
  invariant checks on every build. The overlays and the rest of that check move to the end-of-project analysis,
  next to the Step 1b premise check. Replaces "Phase A on the development split becomes a sanity check" below.
- **2026-12-13** Greedy decoding is enforced: `eval_mage_vl.py` refuses `evaluation.do_sample` other than false.
  `run.json` does not record it, so a changed value would mix sampled and greedy answers in a resumed run (Codex
  review); enforcing keeps every existing run's `run.json` valid, where recording it would not.
- **2026-12-13** (user) *Replaces the per-frame range in the next entries:* Step 3 searches a **fixed ±32 grid px**
  along each line (one block; 65 positions at 1 px). The per-frame range (95th percentile of parallax shifts +
  32 px) collapsed on the first build: about 12 parallax matches per frame make the percentile track single wrong
  matches (median range 280 px, most of the line). Accepted cost: parallax beyond 32 px is missed. The parallax
  shifts are still logged. Since every video is resized to the same grid, the range is the same share of the frame
  for every video. Why 32 (Journal "Fixed range estimated"): it is the one-block margin of the first design, reused
  as the range. On that build, the best D of Step 3's demotions was the same near and far (median 7.5–8.9 whether
  the shift was ≤ 8 px or > 128 px). Chance matches over ~300 positions would look like that, which argues for a
  short range; the end-of-project overlays will check it. 32 is not derived from how large the parallax is, which
  depends on camera motion and depth: it is a manual choice, like the ceiling of 12 (Decisions, "How the
  hyperparameters are described in the report").
- **2026-12-13** (user; *range superseded by the entry above*) Step 3's search range is set per frame from the parallax observed in that frame (95th
  percentile of the shifts of matches that fit F but not H, plus a margin; see the next entries for the settings),
  rather than one fixed range or the whole epipolar line. A whole-line search mostly adds chance matches
  (false demotions of new content) and positions at impossible depths; cost is a minor reason. The range is part
  of the measurement, not a trust check, though it shortens the search where parallax is small.
- **2026-12-13** (user) Build the plain Step 3 first: F for every frame, and frames with too few parallax matches
  search ±margin. Trust checks follow as add-ons (Open questions), starting with the parallax count. Reason: in a
  pure-rotation frame the line search still contains Step 2's test (lines pass through H's prediction), so the
  plain version degrades to Step 2 plus some chance matches rather than failing.
- **2026-12-13** (user; *percentile and margin replaced by the fixed ±32 px range above*) Step 3's settings are preselected, not tuned: 95th percentile, 32 px margin (one block; also
  the range when a frame has no parallax matches), no cap, 1 px step, skip only the block containing the frame's
  epipole, F fitted with MAGSAC++ at threshold 3.0 native px (*superseded the same day by the next entry: 2.40 px*).
  Phase A on the development split becomes a sanity
  check (overlays, added demotions on repetitive texture, search lengths, runtime), with no answer-based tuning.
- **2026-12-13** (user) Step 3's F threshold is derived, not copied: H's 3.0 px implies a noise σ ≈ 1.23 px
  (3.0 / √5.991); F's line constraint at the same σ and 95% gives √3.841 · σ ≈ 2.40 px (Hartley & Zisserman). Step 2
  keeps 3.0 (frozen, evaluated).
- **2026-12-13** (user) One file, `hyperparameters.yaml` (first a Python file, switched to YAML the same day),
  holds every hyperparameter, and the code reads from it.
- **2026-12-13** (user) MAGSAC++ (OpenCV) fits both H and F; the course's plain RANSAC (`EpiPEN/panorama.py`) is a
  later ablation if time allows.
- **2026-12-13** (user) Step 3's code goes in the top-level `EpiPEN/` folder (full method = Step 2 + Step 3);
  `homography/` stays as ablation 1 and the shared parts.
- **2026-12-13** (Codex review, adopted) Step 3 keeps Step 2 explicitly: final_demoted = step2_demoted OR
  step3_demoted (H and F are fitted separately, so the search's t = 0 can differ from Step 2's position). Search
  from H⁻¹c (H maps keyframe → frame); F moved to the grid as A⁻ᵀ F A⁻¹. Fallbacks (no F, failed H, no Step 2
  cutoff → Step 2 result) are definitions, not trust checks. GRIC is not computed in the first version.
- **2026-12-12** Baselines: Mage-VL default (bit cost), DCVC-RT, optional motion-magnitude selector. The "motion term
  removed" baseline is dropped (no such term in the released code).
- **2026-12-12** Don't compute codec residuals. "Looks the same" = warp the keyframe with the chained homography and
  compare pixels. Bit cost stays the base score; FFmpeg motion vectors are used only for geometry.
- **2026-12-12** "Already seen" is measured against the group's keyframe plus patches already admitted in the group,
  with homographies chained back to that keyframe.
- **2026-12-12** Plot accuracy against logged visual tokens (and log canvas counts), not tc values.
- **2026-12-12** First baselines: Mage-VL default (bit cost) and DCVC-RT, each at tc32, tc16 and tc8.
- **2026-12-12** Evaluation jobs are sharded by video (Slurm job arrays) and must be idempotent. Resubmitting the same
  command after a timeout or crash skips answered questions and retries errored ones. A results folder is tied to one
  set of settings (`run.json`).
- **2026-12-12** Mage's copied frames are fixed with Mage's own reader switch (`--reader-fix`) and reported as a
  corrected baseline ("frame reading corrected"), not as an EpiPEN contribution. EpiPEN is compared mainly against
  it. Its code lives with the baselines (`scripts/evaluation/baselines/`), not in a method folder.
- **2026-12-12** `scripts/evaluation/` layout: scripts every run uses at the top level, one subfolder per family of
  runs (`baselines/`, later `homography/`, `epipen/`, …) for its queue files and checks.
- **2026-12-12** Step 2 (homography) is a **preliminary version / ablation**, not the main contribution; its
  accuracy is not expected to be strong. It estimates each sampled frame's homography from **SIFT** features, not
  codec motion vectors (the files are x264 with `ref=3`, 3 B-frames and pyramids, so a vector's reference frame is
  unknown). Pipeline: SIFT on full-resolution frames (640×480; *corrected later that day:* or 480×640, 52 portrait
  ARKitScenes videos) → 2-nearest-neighbour matching with **Lowe's ratio test at 0.8** (the value given in lecture)
  → homography fit → trust check (enough inliers, spread over the frame) → each sampled frame matched directly to
  its group's keyframe (no chaining); the homography is then scaled to Mage's grid (320×416, or 416×320 for
  portrait; read from each video's `meta.json`, not assumed).
- **2026-12-12** The homography is fitted with **MAGSAC++** (`cv2.findHomography(..., cv2.USAC_MAGSAC)`, Barath et
  al., CVPR 2020) with OpenCV's default settings, instead of plain RANSAC with a chosen inlier threshold. MAGSAC++
  averages over noise levels, so the fit barely depends on a threshold (OpenCV's threshold argument acts only as an
  upper bound on the noise level). This settles the fit only. Still open, and to be set without answers or accuracy
  (from inlier-count and coverage distributions, and an elbow analysis of the leftover distances): the trust check,
  and the cutoff for when a point or patch counts as "explained by the homography" (used by Step 1b and by Step 2's
  "looks the same"). Parallax is still not modelled by any homography fit; that is Step 3.
- **2026-12-12** *(Superseded later that day by the 20%/80% split below.)* **Label-free tuning, no dev/held-out
  split** (user's choice). Every setting of Steps 2–3 (trust
  check, "explained" cutoff, "looks the same" cutoff, down-weighting) is chosen without answers or accuracy: from
  distributions and elbow analyses of the measured quantities and by looking at what a setting would drop. All 274
  debiased videos are used for evaluation, which keeps the comparison as tight as possible (single-run differences
  of 1–2 points are noise) and comparable with all nine baselines. The 14 videos that are only in the `full` config
  (48 questions) may be used for extra checks. Accuracy is never used to pick a setting; the accuracy-vs-tokens
  curve is reported as a result. Why not use the `full` set's other questions for tuning: 2,720 of its 2,768 extra
  questions are on the same 274 videos, and selection is per video, so tuning on them would tune on the test videos.
- **2026-12-12** First Step 2 run: **no trust check**, as an ablation, to see the raw effect of the homography.
- **2026-12-12** **Step 2 pipeline and cutoff rule** (after Codex's review: label-free is not enough; the
  *procedure* must be frozen before it touches the evaluation videos, then applied unchanged).
  - Phase A, development: run the pipeline in measure-only mode on the **14 videos that are only in the `full`
    config** (not among the 274 evaluation videos). From their histograms and drop overlays, settle (1) D or log D
    and (2) the minimum Otsu separation score. Write both here, then freeze. No setting changes afterwards.
    (Extended by the second Codex review below: also the minimum eligible-block count and any grey-level ceiling.)
  - Phase B, evaluation: run once on all 274 debiased videos.
  - Per video (inside Mage's build, corrected reader): decode the sampled frames at full resolution; per group,
    keyframe = first usable frame; per other sampled frame: SIFT, ratio test 0.8, MAGSAC++ homography (no trust
    check; fewer than 4 matches → no homography, frame keeps Mage's choices), scaled to Mage's grid; warp the
    keyframe (Mage's resized pixels) into the frame; per 2×2 block: *in view* (all of it maps inside the keyframe)
    and D = mean absolute pixel difference to the warped keyframe (0–255).
  - Cutoff, per video: Otsu's method on the D (or log D) values of every in-view block of every non-keyframe frame
    with a homography, selected by Mage or not. If the Otsu separation score (between-class / total variance) is
    below the frozen minimum, drop nothing in that video.
  - Drop = in view and D ≤ cutoff: the block's bit-cost score is set to zero (superseded below: *demoted* below all
    other blocks instead, since zero does not exclude a block). Mage's top-k then runs unchanged
    (fixed budget: freed slots go to the next-best blocks). Only the keyframe counts as "seen" in this version.
  - Logged: original and modified scores, per frame homography and match/inlier counts, per block D / in view /
    dropped, per video cutoff and separation score.
- **2026-12-12** **Step 2, second Codex review** (Codex approved the design with qualifications; recorded here before
  the freeze). Status: **checked** = verified in code or data; **adopted** = requirement, no choice involved;
  **decided** = the user's choice (confirmed 2026-12-12).
  - **Checked: development videos are scene-disjoint.** The 14 `full`-only videos share no room with the 274
    evaluation videos: ScanNet `scene0208_00` and `scene0598_02` have no other scan of their room among the
    evaluation videos; all 11 ARKitScenes ones come from visits with no evaluation video (`visit_id` from ARKitScenes'
    `3dod_train_val_splits.csv`; their IDs sit within 6–60 of evaluation IDs, but the visits differ). No evaluation
    room or visit has two evaluation videos, so bootstrapping over videos is bootstrapping over scenes. (Venue, as
    opposed to visit, is not in that table.)
  - **Checked: grouping is untouched by construction.** `run_bitcost_readiness` builds every group from the original
    scores before it calls the selector group by group, and our hook is the selector wrapper in `codec_logging.py`.
    Consequence for implementation: the per-video cutoff needs D from every group, so it must be computed before the
    first group's selection (e.g. from the cached frame IDs and groups, then applied in the wrapper).
  - **Checked: zero is not exclusion.** Mage's top-k always fills the 390-block budget when there are enough
    candidates, so zeroed blocks are still picked once positive ones run out, and ties among zeros fall to
    `argpartition` order. Hence:
  - **Adopted: the operation is called *demotion*** (not "drop"). Logged per video: demotion mask, baseline
    selections removed, their replacements, demoted blocks still selected. A frame without a homography keeps its
    own scores but its selections can still change, because other frames' scores changed; the log makes that visible.
  - **Decided: demoted score = original − (group's highest candidate score + 1)**, instead of zero. Every demoted
    block then ranks below every non-demoted one, and demoted blocks keep their bit-cost order among themselves, so
    the tie-break is defined. (Scores are sums of a map clipped to [0, 1], so they are ≥ 0.)
  - **Adopted: numerical failures keep the original scores** for that frame, logged with a reason: fewer than 4
    matches, `findHomography` returns `None`, non-finite entries, singular or ill-conditioned matrix (failed
    inversion), points mapping to infinity (w ≤ 0 or ≈ 0). This adds no inlier-count or coverage threshold, so the
    "no trust check" ablation stands. The actual OpenCV parameters (method, threshold, confidence, max iterations,
    SIFT settings, OpenCV version) are written into each run's records, not "defaults".
  - **Adopted: invariants checked on every Phase B video** against the `readerfix` build of the same tc: same sampled
    frame IDs, same groups, same keyframes, same good-frame mask, same canvas and token counts; keyframe blocks are
    never demoted; scores outside the demotion mask equal the baseline's.
  - **Known weakness (Codex point 1): Otsu separation ≠ redundancy.** A well-separated split can have both classes
    far from the keyframe (e.g. D clustered at 80 and 120), and the lower class would still be demoted. Accepted for
    this preliminary ablation and said so in the report. In Phase A, look specifically at videos with high separation
    **and** high cutoffs; if needed, add an **absolute ceiling on the cutoff** (in grey levels), chosen and frozen
    there. A separation minimum cannot provide that protection.
  - **Full Otsu procedure** (decided parts fixed now; *open* parts settled and frozen in Phase A):
    - transform (*open*): D or `log1p(D)` (handles D = 0). If thresholding in log space, compare in log space; also
      save the cutoff in grey levels.
    - histogram (decided): 256 bins over the data's min–max (`skimage.filters.threshold_otsu` default); tie-break:
      the lowest threshold that maximises between-class variance (skimage takes the first maximum).
    - separation score (decided): between-class variance / total variance at the chosen threshold (0–1).
    - fallbacks (decided): demote nothing in a video if it has fewer than a minimum number of eligible blocks, or
      zero variance, or separation below the frozen minimum. *Open:* the minimum block count and the minimum
      separation; an absolute grey-level ceiling on the cutoff, if any.
    - eligible blocks: in-view blocks of non-keyframe frames that Mage's selector considers (good-frame mask) and
      that have a valid homography and a finite D; the same set the demotion is applied to.
  - **Decided (user, 2026-12-12): warp, in-view test, SIFT.** All in Mage's grid coordinates, with
    `H_grid = S · H · S⁻¹` (Technical notes, "Frame geometry"), H mapping keyframe → frame.
    - warp: `cv2.warpPerspective(keyframe, H_grid, (padded_w, padded_h), flags=INTER_LINEAR,
      borderMode=BORDER_REPLICATE)`. Edge handling barely matters, since D is computed only for blocks entirely in
      view; replicate only keeps pixels within half a pixel of the keyframe's edge from blending with black.
    - in view: map the block's four corners (pixel-edge coordinates, 32×32 px) with H_grid⁻¹ (frame → keyframe).
      In view iff every corner has w > 0 and lands inside [0, resize_w] × [0, resize_h] (the unpadded keyframe).
      Exact, not an approximation: w is affine in (x, y), so w > 0 at the corners means w > 0 over the whole block,
      and the image of the block is then the convex quadrilateral of the mapped corners.
    - SIFT: `cv2.SIFT_create()` defaults (all features, 3 octave layers, contrast 0.04, edge 10, σ 1.6) on the
      greyscale full-resolution frame; brute-force L2 matching, `knnMatch(k=2)`, ratio 0.8 (exact and
      deterministic, unlike FLANN). Settings and the OpenCV version are recorded in each run.
    - D (decided, user, 2026-12-12): **greyscale**. Both Mage's resized frame and the warped keyframe are converted
      with `cv2.cvtColor(..., COLOR_BGR2GRAY)` (0.299 R + 0.587 G + 0.114 B); D = mean |difference| over the block's
      32×32 pixels, in grey levels (0–255). Chosen over the mean of B, G, R: H.264 stores colour at half resolution,
      so detail is mostly in brightness; colour-only changes are rare in these scenes; SIFT also works on greyscale.
      A frame-wide exposure change raises D everywhere, which fails safe (nothing demoted).
  - **Decided (user, 2026-12-12): degenerate fits far from the keyframe are left to the grey-level ceiling.** No
    trust check and no chaining are added (Journal 2026-12-12, "direct matching to the keyframe fails beyond ~50
    frames"). Blocks under a bad fit have high D, so the ceiling chosen in Phase A keeps them from being demoted;
    the ceiling is therefore expected, not optional. Accepted limitation, said so in the report: demotion mostly
    reaches frames within 1–2 s of their keyframe, and a bad warp over a plain wall or floor can match by chance.
    The method is known to be limited; no further engineering here.
  - *(Withdrawn later that day when the user switched to the 20%/80% split: Phase A is redone on the 55
    development videos and the settings frozen again; `FROZEN_DEMOTE` is unset until then.)*
    **Step 2 frozen settings (user, 2026-12-12, after Phase A; Journal "Phase A run"):** transform **D**, minimum
    separation **0.5**, minimum eligible blocks **500**, ceiling **12 grey levels**. In code as
    `homography_demotion.FROZEN_DEMOTE`, the only settings `eval_mage_vl.py --homography demote` accepts. Why:
    Otsu cut at 49.5–78.1 (D) and 18.8–49.6 (log1p D) on every development entry, so the ceiling sets the cutoff in
    all of them and D vs log1p gives identical demotions (D keeps everything in grey levels). Separation was
    0.62–0.72 and eligible blocks ≥ 1,861, so 0.5 and 500 never trigger there; they guard only against a video
    with no split or very few measurable blocks. Ceiling 12: just below the 5th percentile of D in frames with
    < 10 inliers (13.0), near the median under fits with ≥ 30 inliers (12.2); by eye it demotes content already in
    the keyframe and keeps new content (Journal). In effect the rule is "demote an eligible block if D ≤ 12".
    Caveat for the report: the development videos are 11 ARKitScenes (5 portrait), 2 ScanNet, 1 ScanNet++;
    the evaluation set is 139 / 86 / 49. Phase B reports demotion per source.
  - **Not covered by offline replay:** the dumps let us recompute cutoffs and selections for any setting without the
    model, but any accuracy for a changed setting needs model inference (and is not used to pick settings).
  - **Question this experiment answers:** at the same token budget, does per-video Otsu homography demotion pick
    better blocks than bit cost alone? Token savings (flexible budget) are a separate experiment.
- **2026-12-12** **20%/80% development / held-out split** (user; supersedes "no split"). The split is
  `holdstill/splits/` from branch `dev2` (`make_split.py`, seed 429): the 274 debiased videos split by video,
  stratified by source, 20% development (55 videos, 434 questions: 28 ARKitScenes, 17 ScanNet, 10 ScanNet++),
  80% held-out (219 videos, 1,928 questions). The Step 2 settings are re-chosen on the 55 development videos (Phase
  A redone there); Phase B runs once on the held-out videos only (`--ids-file holdstill/splits/heldout_ids.txt`;
  run names gain `_heldout_ids`), and baselines are compared on the same held-out questions. No room or visit has
  two debiased videos (checked 2026-12-12), so a by-video split is scene-disjoint. The earlier Phase A on the 14
  `full`-only videos and its frozen values are withdrawn (kept in the Journal as a record). **Values are chosen
  label-free on the 55 development videos, as before** (user, 2026-12-12): from the D distributions and by looking
  at what a setting would demote; the development questions' answers and accuracy are not used. Only the debiased
  set is used (user): the 14 `full`-only videos are not development material.
- **2026-12-12** **Step 2 frozen settings (split)** (user, after Phase A on the 55 development videos; Journal
  "Phase A on the 55 development videos"): transform **D**, minimum separation **0.5**, minimum eligible blocks
  **500**, ceiling **12** grey levels (`FROZEN_DEMOTE` in `homography_demotion.py`). The same values as the
  withdrawn ones. On the development videos no entry fails the separation or block-count fallback and every Otsu
  cutoff (≥ 15.1 on either transform) is above 12, so in effect: demote in-view non-keyframe blocks with D ≤ 12.
- **2026-12-13** (user) **How the hyperparameters are described in the report.** Two values are chosen manually,
  not derived, and both change results:
  - the **ceiling of 12 grey levels**, from the development videos' D distributions and demotion overlays.
  - the **search range of ±32 grid px**, from one development build's shift diagnostics; one block width.

  Neither used answers or accuracy, and both were frozen before the held-out runs. The analysis behind 12 has
  magic numbers of its own: the 10 / 30 inlier bins, the percentiles used as reference points, the candidates
  10 / 12 / 15 / 20 and the 7 frames checked by eye.
  - **Hand-set guards that never fired** (footnote): minimum separation 0.5, minimum eligible blocks 500,
    `align_max_grey` 10, `max_condition` 1e12, `min_w` 1e-6. On the held-out runs (219 videos × tc32/16/8) the
    ceiling set the cutoff in all 657 builds: Otsu ≥ 33.1, separation ≥ 0.61, eligible blocks ≥ 1,031.
  - **Defaults and conventions:** SIFT settings, ratio 0.8 (Lowe), H 3.0 px with 2000 iterations and 0.995
    confidence (OpenCV defaults), the bootstrap settings, greedy decoding.
  - **Derived:** F 2.40 px (from 3.0 px; σ is assumed through 3.0, not measured), Step 3 reusing Step 2's cutoff,
    the 1 px step, 4 minimum matches.
  - **Mage's own:** blocks, patch, tc, frames, grouping, top-k.

  Report wording: "The ceiling (12 grey levels) and search range (±32 px) were chosen manually on the development
  videos by inspecting D distributions and demotion overlays, without using answers or accuracy, and frozen before
  the held-out runs. At 12, about 5% of blocks under poorly constrained homographies fall below the cutoff. We did
  not run a sensitivity analysis over either value."

  The "5%" is the 5th percentile of D under fits with fewer than 10 inliers: 11.8 on the 55 development videos,
  13.0 on the first 14. It is an intuition, not a significance level or a confidence interval, because that group
  is defined by an arbitrary bin and is not the same as new content.
- **2026-12-13** (user) **Released-reader runs.** The four method variants are also run on Mage-VL as released:
  homography only and full EpiPEN, each with the fixed and the flexible budget. They start from the released HEVC
  build (no `--reader-fix`, so Mage's copied frames are included) instead of `readerfix`. Their purpose is a
  comparison with Mage's official baseline, not a replacement for the main runs: the report explains the copied-frame
  bug and why the main runs use the reader fix.
  - **Scope:** tc32, tc16 and tc8, on the held-out questions, with settings unchanged (`hyperparameters.yaml`).
    tc32 ran first, in `scripts/evaluation/released/released_debiased.txt`; that scoping was Claude's reading of
    "4 runs". The user then added tc16 and tc8, in `released_debiased_tc16_tc8.txt`.
  - **Comparison:** each run against the released HEVC run at the same tc, `mage_vl_codec_hevc_tc{32,16,8}_debiased`
    (`compare_runs.py`).
  - **How it works:** the method asks the reader for Mage's whole sampled frame list, so the released reader makes
    the same copies Mage saw (`fetch_native(request_ids=...)`), and the method measures exactly the frames Mage
    shows.
  - **Not deduplication:** EpiPEN compares each frame only with its keyframe, so it demotes a copied frame only
    where its content is already in the keyframe.
  - **Where the outputs go:** entries go under `<cache>/homography|epipen/<tag>/`, beside the released baseline, not
    under `reader_fix/`. Run names have no `readerfix`.
  - **Reader check:** `homography_check` and `token_drop` refuse an entry whose reader differs from its baseline's.
  - **Tests:** a local test (6 held-out questions, all 4 variants) reproduced the released run's answers and
    tokens. Flexible drops equaled the demoted baseline picks, and keyframe tokens were unchanged. Rebuilding
    `readerfix` entries with the new code gave byte-identical results.

## Journal

### 2026-12-12

- Started this design doc from the project plan.
- Looked at VSI-Bench sources and subsets: the tiny (400) and 560-question subsets from the paper are not published;
  VSI-Bench-Debiased (2,362 questions, 274 videos) is, as the `debiased` config.
- Wrote `scripts/evaluation/` (runner, official prompts and scoring, Slurm job). Installed pandas and pyarrow; pinned
  them so numpy stays at 1.26.4. Tested on 12 debiased questions on the local H100.
- Submitted tc32/16/8 debiased baselines, then cancelled them at the user's request before any output: the scripts need
  review and the runs must log the items in [Run logging requirements](#run-logging-requirements).
- Found that Mage scores patches by bit cost, keeps the first frame of each group whole, and gave 36 canvases at tc32;
  its reader gives no motion vectors or residuals, so those need our own extractor.
- Plan revised after review: added the Step 1b premise check (bit cost may already discount pure pans, leaving
  parallax, rotation/zoom, fast motion and drift as the real overspend); replaced the baselines; dropped residuals in
  favour of warped-pixel comparison; reference is the group keyframe via chained homographies; plot against logged
  tokens. Logging item 2 now records bit cost instead of residual energy; item 6 adds canvas counts.
- Per-video logging list revised again (user): 8 items; new code is only the motion-vector extractor, the score dump
  and the split timing; everything else is copied from Mage's cache.
- First baselines fixed: Mage-VL default (bit cost) and DCVC-RT, each at tc32/tc16/tc8 (six runs).
- Added `--codec-engine hevc|dcvc-rt` to `eval_mage_vl.py`. The first DCVC-RT try failed ("bundled generator not
  found"): transformers copies only `.py` files into its module cache, so `neural_codec/` was missing. Fixed by
  passing `dcvc.pkg_dir` = snapshot's `neural_codec/`. Local H100 test, 2 debiased questions at tc32: 0 errors,
  3,640 visual tokens (`hevc` gave 4,160–4,680 in the earlier 12-question test), preparation 44 s for the new video.
- Added sharding via Slurm job arrays, with idempotent reruns (see [Code](#code)). Local H100 test, 12 debiased
  questions at tc32 in 2 shards, all passed:
  - a simulated kill (an error record plus a cut-off line) was cleaned up, and the rerun redid only that question;
  - a duplicate copy of a running shard refused to start;
  - the last shard merged the run, and overall was 44.8, the same as the unsharded test;
  - rerunning after completion did nothing;
  - changing to 4 shards redid nothing;
  - a different tc in the same folder was refused, and so was an array job without `--num-shards`.
- Fixed four issues from Astra's review of the evaluator:
  1. **Settings race:** two simultaneous launches with different settings could both claim a new results folder.
     `run.json` is now checked and created under a lock. Test: 5 trials of simultaneous tc8 + tc32 launches; each
     time exactly one claimed the folder and the other was refused.
  2. **Frames ignored `--max-pixels`:** the budget is now applied via the image processor's `size["longest_edge"]`.
     The default is now per backend, as in `inference_base.py`. Test: 9,600 tokens at the default vs 4,160 at
     150,000; the codec path was unchanged at 4,680.
  3. **Resume didn't identify inputs:** `run.json` now holds an md5 of the selected questions' content and the model
     revision, and loading is pinned to that revision. Test: editing a ground truth in place was refused on rerun.
  4. **Partial subsets scored NaN:** they no longer do when a relative-direction level is missing; the levels present
     are averaged. Complete configs are unchanged.

  Also replaced the old "Core loop", which still used codec residuals, with the revised warped-pixel version.
  Astra's remaining point stands: the run logging requirements are not implemented yet, so full evaluations stay on
  hold.
- Fixed two edge cases for a local model folder (`--model /path`); the default `microsoft/Mage-VL` is unaffected:
  1. **Edits inside the folder went undetected on resume:** the recorded revision was only the path. It is now
     `<path>@files-md5:<hash>`, where the hash covers every file's relative path, size and modification time
     (`.git`/`__pycache__` skipped). Stat-based, not a content hash of the weights, so copying the folder also
     changes it. Test: stable on rerun; editing, adding or removing a file each changed it.
  2. **`--codec-engine dcvc-rt` crashed:** the path was passed to `snapshot_download` as a repo id
     (`HFValidationError`). The folder is now used as its own snapshot, with a clear error if `neural_codec/` is
     missing. Test (model loading stubbed): the hub ID and the snapshot given as a folder both resolve to the same
     `neural_codec/`.
- **Implemented the run logging requirements** (all 8 per-video items and the per-question fields; table under
  [Run logging requirements](#run-logging-requirements)). New: `video_records.py`, `codec_logging.py`; PyAV 18.1.1
  installed in the `mage` env (README step 2). Tests, all on the login node / local H100, outputs in scratch:
  - **Score dump, hevc and DCVC-RT** (scene0011_00, tc32): the logged build is identical to Mage's unlogged one
    (`src_patch_position`, groups, `input_ids`); rerunning top-k on the dumped block scores (with DCVC's per-frame
    cap) reproduces Mage's keep masks exactly; keep masks match `src_patch_position` (16,640 patches); keyframes
    match each group's first frame. An entry cached before logging was detected and rebuilt.
  - **Motion vectors:** PyAV's frame-threaded decoding exported a different number of vectors each run
    (3,296,049–3,296,350 for scene0011_00); slice-threaded and single-threaded decoding both give 3,295,988,
    field-for-field identical across runs, so the extractor uses slice threading. Frame types from PyAV and from
    Mage's reader agree on all 2,374 frames.
  - **Per-video records:** 6–17 s and 10–25 MB per video (2.4k–5.5k frames); debiased set ≈ 274 videos ≈ 1 h CPU,
    ~7 GB.
  - **End to end:** 6 debiased questions (3 videos), hevc tc32: all answered; keyframe + in-between tokens = total
    (1,170 + 3,510 = 4,680, 36 canvases); first question's vision time 0.45 s (warm-up), then ~0.09 s, LM ~0.3–0.5 s.
  - `results/per_video/` and `results/*/videos/**/*.npz` added to `.gitignore`.
- Fixed three issues from a review of the logging code, plus two found while fixing them:
  1. **A run counted as complete with video records missing** (only the `.json` was checked, and only reported).
     Complete now requires every answered video's `.json`, `.npz` (codec) and shared records; a rerun rebuilds a
     missing record (prepare only, no answering) for videos whose questions are all answered. Test: deleted one
     `.npz` and one video's shared records → `--merge-only` refused "complete"; the rerun rebuilt both, answered
     nothing again (still 6 lines), and completed.
  2. **Build timing could be lost** (written after Mage published the cache entry). The launcher now writes
     `epipen_build.json` inside the build folder, so it is published with the entry; an entry missing it is rebuilt.
     Test: deleted the timing file of a cached entry → rebuilt, timing present (4.56 s) and copied into the record.
  3. **`.gitignore` missed the `.npz` files** (they sit one folder deeper); now `results/*/videos/**/*.npz`, checked
     with `git check-ignore`.
  4. (Found while fixing.) The progress line's elapsed time reused a timer that was reset for every question.
  5. (Found while testing `submit_eval.sh`.) A `--target-canvas` that is not a multiple of 4 passed every check and
     would only have failed inside the GPU job; now refused when arguments are parsed.
- Added `video_records.slurm` (CPU job; `video_records.py --workers`, default `$SLURM_CPUS_PER_TASK`) and
  `submit_eval.sh` (records job, then the shards, dependent on it). Tests: a 3-worker build gave field-for-field the
  same arrays as the serial build; `--dry-run` in four cases (records complete → shards only; records missing →
  records job + dependent 4-shard array; run complete → nothing; bad arguments → nothing); `sbatch --test-only`
  accepted both job scripts. Nothing submitted.
- **Smoke test on Slurm (job 19475028, 2 shards, Della A100-SXM4-80GB, `gputest`), DCVC-RT tc32, first 20 debiased
  questions (8 ARKitScenes videos), `--no-records-job`:** both shards started within a minute and finished in ~4 min;
  20/20 answered, 0 errors; 8/8 videos with all logging files; keyframe + in-between tokens = total on every question.
  On the A100: DCVC-RT preparation 18–60 s per video (mean ~38 s), per-video records 3–15 s, answering ~0.6 s per
  question (vision ~0.12 s, LM ~0.47 s). 28–32 canvases (3,640–4,160 tokens). One video's dump has 255 of 256 sampled
  frames: Mage's own grouping left the last sampled frame out of every group, so it never reached the selector.
  Fixed after it: `jobs.jsonl` recorded `model_revision: None` (transformers 5 leaves `config._commit_hash` unset); it
  now records the pinned revision. Shard logs are now named `mage-eval-<array job>_<task>.out` (were per-task job IDs).
  Sizing for the full debiased DCVC-RT tc32 run (274 videos, 2,362 questions) on A100s: ~3 h of preparation +
  ~40 min of records (none if precomputed) + ~25 min answering ≈ 4 h of GPU time; 8 shards ≈ 30–35 min each.
- Added `submit_queue.sh` / `queue_next.slurm` and `queues/baselines_debiased.txt` (user: one command, runs chained).
  Tested with stand-in `sbatch`/`squeue`: complete run skipped, next run + follow-up submitted, a second call refused
  while the follow-up was queued, an incomplete run resubmitted by the follow-up and stopped after 3 attempts, an
  all-complete queue reported as done; real dry run of the baselines queue; `sbatch --test-only` on the follow-up job.
- Fixed two submission-safety bugs in `submit_queue.sh` from a review, plus a capacity check it suggested:
  1. **Simultaneous calls could both submit** (check and submit were not locked). The whole check → submit → record
     sequence now runs under a per-queue POSIX lock (`with_lock.py`, works across nodes on GPFS).
  2. **A failed follow-up submission lost the evaluation** (state was written only after both). The evaluation is now
     recorded right after it is submitted, the follow-up separately; a later call attaches a follow-up to a queued
     evaluation that has none instead of submitting another evaluation.
  3. **Capacity:** before submitting a run it counts all queued jobs (array tasks individually) and needs room for the
     shards plus the follow-up (25 by default); otherwise it schedules a retry in 15 min.
  Also: `QUEUE_LOCK_HELD` would have been inherited by follow-up jobs (sbatch exports the environment), letting them
  skip the lock; `queue_next.slurm` now clears it. Tests with stand-in `sbatch`/`squeue`: two simultaneous starts → one
  evaluation, the other refused; failed follow-up → evaluation recorded, restart attached a follow-up and submitted no
  new evaluation; 20 other jobs queued → delayed retry, which submitted the run once there was room.
- Fixed two more `submit_queue.sh` edge cases from a further review:
  1. **Cancelled follow-up:** restarting after cancelling the follow-up (its evaluation still queued) submitted the
     evaluation again. Now, whenever the last evaluation is queued and no follow-up is active, it attaches a new
     follow-up, whatever the earlier records say.
  2. **Full queue (25/25):** the follow-up/retry job itself could not be submitted. Inside a follow-up job it now waits
     for a free slot up to `QUEUE_WAIT_SEC` (480 s); from a terminal it doesn't wait. If none frees it stops with
     "restart the queue by hand", leaving the state unchanged.
  Tests with stand-in `sbatch`/`squeue`: cancelled follow-up → new follow-up attached, still one evaluation; 25/25
  from a terminal → message, exit 1, no submissions, no state; 25/25 in a follow-up with a slot freeing after 20 s →
  retry submitted; 25/25 with nothing freeing → message after the wait, no state. Earlier scenarios re-run.
- **Unintended real submission (my error):** my "dry run" check put `--dry-run` after the queue file, which the
  script ignored, so it really submitted the baselines queue: evaluation job 19476814 (HEVC tc32, 8 shards) and
  follow-up 19476815, at 04:07. Left running pending the user's decision. Fixed: `--dry-run` is now accepted before
  or after the queue file, and any other option or extra argument is an error (tested with stand-in `sbatch`: no calls).
- `.gitignore` now ignores all of `results/` (user's call; nothing there was ever committed). It replaces the
  separate per_video, npz, smoke and queues patterns.
- **Baselines (debiased) done**, queue `baselines_debiased` submitted 04:11, all 6 runs complete by ~07:45 (every
  follow-up handed over from a compute node; no retries, no resubmits). Each run: 2,362 questions, 0 errors, 0
  unparsed answers, 274 videos with record json + npz; 274 per-video records. Overall (VSI-Bench score):
  HEVC tc32/16/8 = 54.3 / 51.3 / 44.6; DCVC-RT tc32/16/8 = 54.7 / 51.2 / 46.6. Mean visual tokens ≈ 4.2k / 2.1k /
  1.05k. Mean prepare s/question: HEVC ~0.4, DCVC-RT ~4.2. Per-task scores in `results/*/summary.json`.
- Fixed a recovery case from a second review: a per-video records folder with one file missing could never be
  rebuilt (a rename cannot replace a non-empty folder). `video_records.build` now works under a per-video POSIX lock:
  re-check, build, remove the incomplete folder, publish. Tests: removed only `motion_vectors.npz` → rebuilt, identical
  to the original; two processes building the same new video at once → one folder, no leftovers.
- GPU jobs moved from PLI (H100, `pli_x`) to Della's A100s (account `karthikn`) at the user's request; PLI stays
  available with `submit_eval.sh --pli`. Queue estimates (`sbatch --test-only`, 2026-12-12 ~04:00): Della ≤30 min →
  `gputest`, start at once; Della 2 h → ~Dec 20; PLI 2 h → ~Dec 13; CPU job → ~13 h at any time limit. Added
  `--gpu-time` and `--no-records-job` to `submit_eval.sh`. All earlier timings were measured on the H100; A100 runs
  will be slower, and timing comparisons (item 8) should stay within one GPU type (`jobs.jsonl` records the GPU).
- Read Mage's selection code end to end (Technical notes, "Mage's selection in detail"). Keyframe tokens are 25% of
  every baseline run; tc sets the number of groups.
- **Found copied frames in Mage's HEVC path** (Technical notes): 16–21% of sampled frames are copies of earlier ones
  because of the reader's target-only default; DCVC-RT has none. Cause traced to P-frames returned without bit cost
  and the wrapper's silent fill-in.
- Added `--reader-fix` (corrected baseline) and moved the baselines queue to `scripts/evaluation/baselines/`; new
  `baselines/reader_fix.py`, `count_copies.py`, `baselines_reader_fix_debiased.txt`. Tests (local H100, login node):
  - `count_copies.py` reproduces 16.1% / 16.9% (hevc tc32) and 0 (DCVC-RT tc32); `--reader-check` on 09c1414f1b:
    79 P-frames without bit cost released, 0 fixed.
  - 3 debiased questions on 09c1414f1b with `--reader-fix`, tc32: 0 errors; entry built under
    `cache/online_codec/reader_fix/`, `reader_fix: true` in the build file and the run's video record; 0 copied
    frames (78 in the released entry); same sampled frame ids; top-k replay of the dump matches the selection;
    patches labelled frames 85 / 170 / 235 now match their own decoded frames (3–7 grey levels, 46–73 vs the frame
    they used to copy).
  - A released run pointed at the fixed cache refused the entry (`built with reader_fix=True`).
  - `--reader-fix` with DCVC-RT or the frames backend is refused; the baselines queue dry run still reports all six
    runs complete; the reader-fix queue dry run would submit run 1 (8 shards). That dry run created
    `results/mage_vl_codec_hevc_readerfix_tc32_debiased/run.json` (it claims the folder, as every dry run does).
- Fixed two points from Codex's review of the reader fix, and added the check it suggested:
  1. **An inherited `CVR_DISABLE_TARGET_ONLY=1` could mislabel a build:** a released command then built fixed
     canvases but recorded `reader_fix: false`. The codec launcher now sets the variable from the flag alone. Test
     (launcher run directly on 09c1414f1b): released command with `=1` inherited → `reader_fix: false`, 78 copies,
     same selection and canvas layout as the cached released entry; fixed command with the variable unset →
     `reader_fix: true`, 0 copies, identical to the cached fixed entry. (The two released builds differ in 2 frames'
     block scores by ≤ 1.8e-4, float rounding, most likely the A100 vs local CPU; selections identical.)
  2. **`reader_fix.py` said grouping and the token budget were unchanged:** now it separates unchanged algorithms
     and settings from changed groups, selections and token counts.
  3. **The within-group check is a heuristic** (it finds copies, cannot show a frame is correct, misses copies
     across groups). Added `dense_check`, now the default in `count_copies.py` for hevc runs: every sampled frame's
     block scores against its own frame recomputed from `bitcost_mb.npz`. On 09c1414f1b: 79 frames wrong in the
     released build (all copies of other sampled frames; the heuristic found 78), 0 in the fixed build.
- **Corrected HEVC baselines done.** Queue `baselines_reader_fix_debiased` submitted by the user at 10:40; all three
  runs complete by ~11:23 (no retries). Each run: 2,362 questions, 0 errors, 274 videos with record json + npz, every
  video record `reader_fix: true`; within-group check: 0 copied frames in all three. Overall (released → corrected):
  tc32 54.28 → 55.63, tc16 51.27 → 50.18, tc8 44.58 → 47.39. Mean tokens 4,313 → 4,318, 2,120 → 2,133,
  1,047 → 1,061; mean groups per video unchanged to ±0.03. Paired bootstrap over videos (1,000 resamples, seed 0),
  difference and 95% interval: +1.35 [−0.04, +2.80], −1.09 [−2.91, +1.00], +2.81 [+0.66, +5.04]. 667 / 854 / 794 of
  2,362 questions change score between the two runs. Per task, appearance order and relative direction gain most at
  tc32 and tc8 (up to +6.0 and +5.2) but move in opposite directions at tc16. Reading: the fix clearly helps at tc8,
  probably at tc32, and is within noise at tc16. GPUs were mixed A100 models (40/80 GB, SXM/PCIe); see `jobs.jsonl`.
- **Dense check over all six HEVC runs** (local, login node): released tc32 / 16 / 8: 11,645 / 7,286 / 3,741 sampled
  frames (16.7% / 20.9% / 21.5%) do not match their own frame in the full-video read, all of them copies of another
  sampled frame; 233 / 267 / 273 of 274 videos affected. Corrected runs: 0 wrong frames in any video. The heuristic
  undercounts slightly (it misses copies across groups). On the login node, a single process for released tc32 was
  killed twice (exit 137, no OOM recorded in the user cgroup; probably the login node's limit on long processes);
  it ran as six parallel slices of its videos, ~4 min each, ~4.8 s per video. HF README updated with these counts
  (commit `1c79db30`); its patch shares stay the within-group ones, labelled as lower bounds.
- Uploaded the three `readerfix` runs to `dl3533/cos429` under `baselines/` (568 files each, as the released HEVC
  runs; lock files left out) and extended its README: rows in the baselines table, a section on the copied-frame bug
  and the comparison above, the `reader_fix` record field, and a corrected GPU note (the released tc16/tc8 runs also
  used 40 GB and PCIe A100s). Commit `21ed4bbf`.
- Second Codex review of the Step 2 design: approved with qualifications, recorded under Decisions ("Step 2, second
  Codex review"). Checked three of its points: the 14 development videos are scene-disjoint from the 274 (ARKitScenes
  visit IDs from the public split table; ScanNet room numbers); grouping is built before the selector runs, so
  demotion inside the selector cannot change groups; Mage's top-k fills its budget even with zero scores, so a zeroed
  block is demoted, not excluded.
- The user confirmed the three proposals from that review: demotion as original − (group's highest score + 1),
  skimage Otsu defaults (256 bins, first maximum) with separation = between-class / total variance, and the
  demote-nothing fallbacks. Brought the stale parts of this doc in line with the Step 2 decisions (Core loop, Plan
  Step 2, Step 4 version 4) and turned the B-frames open question into "correspondences for Step 3". Not committed
  (the user commits).
- Found 52 portrait (480×640) ARKitScenes videos among the 274; Mage gives them a 416×320 canvas (26×20 grid). The
  design had assumed 640×480 everywhere; corrected (Technical notes, "Frame geometry": geometry code reads each
  entry's `meta.json` and scales x and y separately). Installed scikit-image 0.26.0 in the `mage` env (numpy still
  1.26.4, `codec_selector` imports) and added it to README step 2. Recorded the warp, in-view test and SIFT
  settings as decided, then D on greyscale (user's choice).
- **Implemented Step 2** (`scripts/evaluation/homography/`, see [Code](#code)); installed matplotlib 3.11.2 (README
  step 2). Tested on development video scannet/scene0208_00, tc32, local (login node):
  - Native frames come from Mage's own reader at native size. Checked first on 24 frames: its numbering matches
    PyAV's (own frame 2–4 grey levels apart, neighbours 20–53; the difference is colour conversion). In the build,
    every native frame shrunk to Mage's size is within 0.42 grey levels of Mage's frame (guard: 10).
  - Builds: plain reader fix 4.8 s; measure 18 s (native read 3.3 s, SIFT + fits 8.7 s); same 8 groups and 4,160
    visual tokens. `homography_check.py`: OK for measure (selection identical to the baseline) and demote.
  - Demote, placeholder settings for the mechanics only (D, separation ≥ 0.5, ≥ 100 blocks, ceiling 15): 1,349
    blocks demoted, 98 of 3,120 selected blocks replaced, 0 demoted blocks still selected, tokens unchanged.
  - **Finding: direct matching to the keyframe fails beyond ~50 frames.** This video's groups span up to ~400
    frames. By distance to the keyframe: 1–20 frames: median 66 inliers, median D 14.6; 20–50: 18, 35; 50–100: 10,
    50; 100+: 6, 60–68. Far frames get degenerate homographies (5–8 MAGSAC++ inliers, a sliver of the keyframe
    stretched over the frame) that pass every numerical check and count as "in view". Their D is high (40–150), but
    they dominate the distribution: Otsu cuts at 76 grey levels on D (37.6 on log1p D), which would demote blocks
    that look nothing like the keyframe (Codex's point 1). 30 of 248 frames failed numerically (22 singular, 8
    inconsistent w), all far from their keyframe. User's decision: leave it to the Phase A ceiling (Decisions).
- **Phase A run** (job 19513538, gputest, 11 min, status 0): 14 development videos × tc32/16/8, baseline and
  measure builds, 0 errors, 42/42 invariant checks OK, pictures for all 42 entries (`results/homography_inspect/`).
  - Measure build 13–18 s at tc32 (plain build 2–5 s), 5–9 s at tc8. Frames failing numerically: 7–55% per entry.
  - Otsu, every entry: cutoff 49.5–78.1 grey levels on D (median 64), 18.8–49.6 on log1p D (median 28.8);
    separation 0.62–0.72 (D) and 0.59–0.74 (log1p); eligible blocks ≥ 1,861 per entry. So Otsu always cuts far
    above where blocks look alike, and separation barely varies between videos.
  - D of eligible blocks (298,432) by the frame's MAGSAC++ inliers, percentiles 5/25/50/75/95: ≥ 30 inliers
    (57k blocks) 2.6/6.2/12.2/22.6/52.2; 10–29 (58k) 6.4/18.4/36.8/65.4/121; < 10 (183k) 13.0/34/55.5/84/137.
  - Candidate ceilings, all entries pooled (share of eligible blocks at or below it / share of those in frames with
    < 10 inliers / Mage's selected in-between blocks affected): 10: 12.0% / 16% / 2.8%; 12: 14.9% / 18% / 3.9%;
    15: 19.0% / 21% / 5.5%; 20: 25.3% / 25% / 8.0%.
  - By eye at 12 (7 frames: 3 good fits, 4 with < 10 inliers): good fits demote content that is in the keyframe and
    keep new content (D 15–30 at a frame's new edge); low-inlier frames close to their keyframe (6–7 frames;
    plain bathtub, wallpaper: few SIFT features) are roughly aligned and demote the same surfaces; a degenerate
    fit 144 frames away lets through one block (plain dark ceiling, D 11) out of ~50.
- **Settings frozen** (user): D, separation 0.5, 500 blocks, ceiling 12 (Decisions, "Step 2 frozen settings").
- **Phase B prepared.** `--homography demote` in `eval_mage_vl.py`, queue `homography/homography_debiased.txt`
  (tc32 12 shards, tc16/8 8 shards). Local test (H100 login node), 6 debiased questions on 3 ARKitScenes videos at
  tc32, results in scratch: 0 errors, all logging files; tokens 4,160 = the readerfix run's for each video, same
  groups; demoted 855 / 2,045 / 3,088 blocks, 46 / 128 / 295 of 3,120 picks replaced, none still selected, no
  fallback; build 12–19 s per video. `homography_check.py` flagged original scores differing from the readerfix
  entries by up to 2.4e-4 in 2 videos: float rounding between machines (those entries were built on cluster nodes;
  a plain build on the same machine matches exactly), no selection affected. The check now compares scores with a
  1e-3 tolerance (as `reader_fix.py`); all 3 test entries and all 42 Phase A entries pass. Queue dry run OK; it
  created `results/mage_vl_codec_hevc_readerfix_homography_tc32_debiased/run.json`, as every dry run does.
- Codex review of Phase B: the baseline check ran only in Phase A, not in the evaluation path. Now every homography
  entry is checked against its reader-fixed entry before use (built or reused), and refused on failure. Tests: 6
  questions from reused entries: all answered, checks passed; a scratch copy of one video's entries with one block
  added to the stored baseline's selection: the question errored ("fails the check against its reader-fixed
  baseline: baseline replay differs") and the shard exited non-zero. All 822 baseline entries exist with their dumps.
- **Switched to the 20%/80% split** (user; pulled `dev2`: `holdstill/splits/`, Decisions). Withdrew the frozen
  values (`FROZEN_DEMOTE = None`; `--homography demote` refuses to run until re-frozen); removed the tc32 results
  folder the dry run had claimed (it held only `run.json`). Run names now include the ids file's name
  (`..._debiased_heldout_ids`; runs without one unchanged); the Phase B queue uses the held-out ids.
  `homography_build.py` takes `--videos-file`, `--num-shards/--shard`, `--check`, `--inspect N` (one summary file
  per shard); `phase_a.slurm` is now a job array over a videos file. Local test on one development video
  (arkitscenes/41069025, tc32): build 20 s, check OK, pictures written; demote refused; run names as above.
- **Phase A on the 55 development videos** (job 19536285, 6-task array, user-submitted). All 165 measure entries
  built; 20 were refused by the check with "group specs differ". Cause: float rounding again, this time in the
  readiness statistics stored in `group_specs` (score sum 344693.22 vs 344693.19, baseline built on another node).
  Group bounds, stop reasons and selected frames were identical. `homography_check.py` now compares `group_specs`
  exactly except floats (rtol 1e-5). Rechecked all 207 measure entries (165 + the 42 withdrawn ones): all pass.
  Drew the 20 missing pictures locally (3 s each).
  - Otsu on all 165 entries: cutoff 41.8–96.7 grey levels on D (median 70.7), 15.1–49.3 on log1p D (median
    27.5); separation 0.62–0.77 (D), 0.56–0.80 (log1p); eligible blocks ≥ 1,237. No entry has separation < 0.5.
    By source, median cutoff on D: ARKitScenes 66.9, ScanNet 73.2, ScanNet++ 76.4.
  - Frame status (all): ok 18,932, few matches 1,126, no homography 1,294, singular 1,887, inconsistent w 455.
  - D of eligible blocks by inliers, percentiles 5/25/50/75/95: ≥ 30 (225k blocks) 1.8/4.3/9.1/20.4/56.2;
    10–29 (240k) 4.3/15.6/35.6/66.2/131; < 10 (787k) 11.8/33.6/56.9/89.3/149. Per source, ≥ 30 inliers medians:
    ARKitScenes 8.1, ScanNet 9.0, ScanNet++ 16.3.
  - Mage's non-keyframe picks with D ≤ ceiling (all sources; tc32 / tc16 / tc8): 10: 6.1/3.6/2.5%;
    12: 7.6/4.5/3.1%; 15: 9.5/5.6/4.0%; 20: 12.3/7.4/5.6%. At 12 by source, tc32: ARKitScenes 7.0%, ScanNet 11.4%,
    ScanNet++ 2.6%.
- **Settings re-frozen** (user): D, 0.5, 500, 12 (Decisions, "Step 2 frozen settings (split)"). Phase B queue dry
  run OK. Local test (H100 login node; note: set `ONLINE_CODEC_CACHE_DIR=$PWD/cache/online_codec` as the Slurm
  script does, otherwise the cache goes to `hf_cache/` and the check finds no baseline): 6 held-out questions on 4
  ARKitScenes videos at tc32, all answered, all logging files; visual tokens equal to the readerfix run's; no
  fallback; 112–295 of 3,120–3,510 picks replaced, none demoted still selected. Total input tokens differ by 0–90
  per video (same for both questions of a video): Mage's processor writes a timestamp before each run of
  consecutive tokens from one frame (`_timestamp_runs` in `codec_video_processing_mage_vl.py`), so the text depends
  on which frames get picks.
- **Flexible budget looked into** (user asked, before Phase B). What Mage allows: each group always gets
  `images_per_group` canvases (keyframe + selected blocks), empty slots filled with black patches at position −1;
  the processor drops only canvases that are entirely padding and **rejects a partly padded canvas** ("encountered
  half-padding canvas"). Two ways to leave demoted slots empty: (a) drop whole canvases (works with Mage as is);
  (b) drop single LLM tokens after the vision encoder (one 2×2 block = one merged token; needs a hook that filters
  the merged embeddings and the processor's per-timestamp `<|image_pad|>` counts; looks feasible, not built).
  Offline on the 165 development entries, ceiling 12, keeping Mage's picks minus the demoted ones: (b) saves 5.7% /
  3.3% / 2.3% of visual tokens at tc32/16/8 (ScanNet 8.6% at tc32, ScanNet++ 1.9%); (a) saves 1.25% / 0.43% / 0%
  of canvases (a canvas is dropped only if ≥ 130 of a group's 390 picks are demoted). So with the homography
  version, a flexible budget saves little; it matters only if Step 3 demotes much more.
  - *Corrected later that day:* the two ways above missed a third: **(c) drop single 2×2 blocks before the vision
    encoder.** The model does not need full canvases (checked in `modeling_mage_vl.py`). The vision RoPE is built
    from each patch's explicit (frame, row, column) (`forward_from_positions`); the merger takes 4 consecutive
    patches, and every merge unit on Mage's canvases is one aligned 2×2 block from one frame (0 misaligned of 1,040
    on a development entry); the language model uses plain 1D positions. Vision attention runs **per canvas**
    (each canvas is its own image, `grid_thw` row `[1, h, w]`, so `frame_windows_size = 4` never splits anything),
    and the per-image split also comes from `grid_thw`. A canvas with k kept tokens can therefore be passed as
    `[1, 2, 2k]`, with only its kept patches' pixels and positions: windows, split and token count all come out
    right with no change to the model. The half-padding error is a check in Mage's processor
    (`drop_padding_canvases`), not a model limit. Unlike (b), dropped blocks never reach the vision encoder, so it
    saves vision compute as well as language-model tokens (the same 5.7% / 3.3% / 2.3% of tokens at ceiling 12).
    Caveat: kept tokens attend to fewer neighbours on their canvas than in training, so their embeddings shift
    somewhat; the prototype measures by how much. Prototype: `scripts/evaluation/flexible/` (Code).
- **Token-drop prototype** (option c; `flexible/prototype_token_drop.py`, local H100, tc32, reader-fixed canvases,
  demotion = frozen rule recomputed from the Phase A measure entries). Development videos arkitscenes/41069025,
  scannet/scene0030_02, scannetpp/1ada7a0617:
  - Plumbing: the drop path with nothing dropped gives identical prompt ids, pixels, positions and vision embeddings
    (bit-exact) on all three.
  - Dropped 46 / 286 / 30 of 4,160 tokens (1.1% / 6.9% / 0.7%; no canvas emptied). Prompt `<|image_pad|>` count,
    pixel rows, grid patches and positions all agree; the model answers normally.
  - Kept tokens' vision embeddings vs the full input, cosine: median 1.000 (canvases that lost nothing are untouched,
    since attention is per canvas), 5th percentile 0.992 / 0.949 / 0.995, minimum 0.72–0.75. So tokens next to
    dropped blocks shift noticeably; the effect grows with how much is dropped.
  - Vision encoder 84 ms → 82 / 78 / 83 ms per question: it is a small part of the cost at this scale, so the saving
    is mainly language-model tokens.
  - Raw answers (2 questions per video, not scored, too few to mean anything): 3 of 6 changed, 2 of them on the
    ScanNet video with the most drops.
  - Offline: the stored `demoted` of all 329 Phase B demote entries built so far equals the frozen rule recomputed
    from their D, so a held-out flexible run can read the demote entries directly.
- **Phase B done** (Step 2 homography, fixed budget, 219 held-out videos, 1,928 questions; queue
  `homography_debiased`, all three runs complete by ~00:30 on 2026-12-13, 0 errors, no video fell back). Compared with
  the `readerfix` baselines on the same questions (`compare_runs.py`, paired bootstrap over videos, 1,000 resamples,
  seed 0; `results/comparisons/homography_vs_readerfix_tc*_heldout.json`):

  | tc | readerfix | homography | diff [95% CI] | tokens (both) | in-between picks replaced | questions changed |
  |---|---|---|---|---|---|---|
  | 32 | 55.91 | 56.22 | +0.30 [−0.68, +1.20] | 4,301 | 7.2% (51,295 / 709,020) | 325 |
  | 16 | 50.50 | 50.11 | −0.38 [−1.36, +0.51] | 2,128 | 3.9% (13,809 / 351,390) | 329 |
  | 8 | 47.61 | 47.43 | −0.17 [−1.35, +1.15] | 1,065 | 2.6% (4,442 / 173,550) | 309 |

  By source every interval contains 0 (largest: ARKitScenes tc32 +0.82 [−0.74, +2.37]). Per-task differences of up
  to ±4 points (relative direction −3.9 at tc16, +2.5 at tc8) flip sign between budgets: noise. Reading: at the same
  token count, demoting what the keyframe already shows and refilling with the next bit-cost blocks neither helps nor
  hurts measurably. Expected, given how little changes (5.4% / 2.9% / 1.9% of all visual tokens); ~16% of questions
  change score anyway (*corrected 2026-12-13:* this shows how sensitive answers are to small input changes, not
  execution noise). Token counts are identical
  by construction, so this run says nothing about savings (that is the flexible budget). 920 / 210 demoted blocks
  were still selected at tc32 / tc16 (groups whose non-demoted candidates ran out).

### 2026-12-13

- Uploaded the three Phase B runs to `dl3533/cos429` under `homography/` (466 / 458 / 458 files, no lock files) and
  the three comparison files under `homography/comparisons/`; added a "Homography (Step 2)" section to its README
  (method, settings, results table, extra record fields).
- **Flexible budget wired in** (`eval_mage_vl.py --flexible`, Code). `token_drop` now also checks that the
  canvases hold exactly as many in-between blocks as the entry has baseline picks, and records the kept and dropped
  positions. Expected saving, computed from the Phase B demote entries before running (picks that are demoted, over
  the readerfix tokens): **5.5%** of visual tokens at tc32 (ScanNet 9.2%, ARKitScenes 4.5%, ScanNet++ 2.2%); per
  video median 4.0%, 90th percentile 11.2%, maximum 28.8%.
- Test, 6 held-out questions (gputest job 19543491; the login H100 was taken by another user's vLLM server): 0
  errors; on every question readerfix tokens − flexible tokens = logged drop (112–295 per video) = the count from
  the demote entry; keyframe tokens and canvases unchanged; all 6 answers equal the readerfix run's.
- Submitted the flexible tc32 run on the held-out videos (`submit_queue.sh flexible/flexible_debiased.txt`; job
  19543607, 8 shards).
- Added tc16 and tc8 to `flexible_debiased.txt` (user: run them even if null); the queue's follow-up job picks them
  up after tc32. Their demote entries exist for all 219 held-out videos.
- **Flexible tc32 done** (job 19543607, ~00:55; 1,928 questions, 0 errors). Against `readerfix` tc32 on the same
  questions (`results/comparisons/flexible_vs_readerfix_tc32_heldout.json`): overall 55.91 → 56.05, **+0.14
  [−0.69, +0.96]**, with **4.7% fewer visual tokens** per question (4,301 → 4,098; ScanNet −7.4%, ARKitScenes −4.3%,
  ScanNet++ −1.8%; the 5.5% estimate was over tokens, not questions). By source: ARKitScenes +1.37 [−0.18, +2.96],
  ScanNet −0.20, ScanNet++ −0.25. 262 questions changed score (fewer than the fixed budget's 325). Reading: the
  demoted blocks can be left out without measurable loss; the saving is small. Mean vision-encoder time 0.129 →
  0.125 s and language-model time 0.465 → 0.468 s per question: no measurable speed-up (shards ran on mixed A100
  types, so timings compare only roughly). These times leave out the homography step, which runs once per video
  before any question (roughly 10–13 s per video at tc32 in the four videos checked; see the review entry below), so end to end the flexible
  budget is slower than `readerfix`, not faster. The step is a one-time cost per video, but the per-question
  saving is too small to measure on mixed hardware; even an assumed 4 ms per question would need about 3,000
  questions per video to pay it back (Notes for the report).
- **Flexible tc16 done** (queue run 2, 1,928 questions, 0 errors; `results/comparisons/flexible_vs_readerfix_tc16_heldout.json`):
  overall 50.50 → 51.60, **+1.11 [+0.32, +1.89]**, 2.4% fewer visual tokens (2,128 → 2,077). By source: ScanNet
  +1.41 [−0.04, +2.93], ScanNet++ +1.05 [−0.89, +2.99], ARKitScenes +0.51 [−0.40, +1.56]. 230 questions changed
  score. The first interval to exclude 0, but the fixed budget at tc16 went the other way (−0.38), tc32, which
  drops more, gave only +0.14, and no mechanism is identified for a gain from dropping 2.4% of tokens. Treated as
  unconfirmed. *Corrected 2026-12-13 (review):* (1) the multiplicity argument first given here ("one such interval
  in six by chance is about one in four") was the chance that any one of six intervals excludes 0, not evidence
  against this one: its two-sided bootstrap p is 0.005 (10,000 resamples), 0.03 after a Bonferroni correction for
  six comparisons (99.17% interval [+0.08, +2.20]), so it is not explained by the number of comparisons alone;
  (2) "a rerun would settle it" was wrong: greedy decoding on the same inputs checks only reproducibility, not
  chance or generalization, which need new data.
- **Flexible tc8 done** (queue run 3, 0 errors; `results/comparisons/flexible_vs_readerfix_tc8_heldout.json`):
  47.61 → 47.27, **−0.34 [−1.02, +0.37]**, 1.5% fewer visual tokens (1,065 → 1,049). By source: ARKitScenes +0.23,
  ScanNet −0.34, ScanNet++ −1.07 [−2.21, −0.04] (one of 18 by-source intervals across the six method runs to
  exclude 0, in the other direction; about one such interval is expected by chance among 18). 206 questions changed score. Over tc32/16/8 the flexible budget is +0.14 / +1.11 /
  −0.34: no consistent direction.
- Uploaded the three flexible runs to `dl3533/cos429` under `flexible/` (458 files each, no lock files) and their
  comparisons under `flexible/comparisons/`; added a "Flexible budget" section to its README (mechanism, results,
  the tc16 caveat, extra record fields).
- **Moved the method to `homography/homography_demotion.py`** at the repo root (user: method code at the top level,
  `scripts/evaluation/` only runs and checks it). Updated the imports in `codec_logging.py` (`homography_module()`
  now loads from the root folder; new `homography_tools()` for check/inspect), `homography_check.py`,
  `homography_inspect.py`, `homography_build.py` and `flexible/token_drop.py`, plus docstrings and help text.
  Checked: settings tags unchanged (`measure-9e914ac8d6`, `demote-08ad25174a`), so every cache entry and
  `run.json` still matches (`--merge-only` on the homography and flexible runs: complete, no refusal);
  `homography_check.py` passes on a Phase B entry; a fresh plain + demote build of arkitscenes/41069025 at tc8
  into a scratch cache went through Mage's build subprocess with the moved module, check OK (test lines removed
  from `results/homography_builds/`).
- **Split `homography_demotion.py` into one module per step** (user: each step its own helper, one file tying them
  together; layout in Code). A pure refactor; the cache tags hash the settings, not the code, so behaviour had to
  stay identical. Checked against reference builds made with the old code first: 3 development videos
  (arkitscenes/41125760 portrait, scannet/scene0030_02, scannetpp/1ada7a0617) × tc32/8 × measure/demote, 12
  entries, built into scratch caches on the same machine: every array of `epipen_homography.npz`, the JSON
  except timing values (key order included) and Mage's own selection files and score dump are identical; all 12
  pass `homography_check`. Tags unchanged; `homography_inspect.py`, `homography_check.py` and `token_drop.py` import
  and run. Test lines removed from `results/homography_builds/`.
- **Acted on an outside review (four points).**
  1. *Flexible timing left out the homography step.* The flexible runs reuse entries built by the `homography/`
     runs, so their prepare times (0.03–0.14 s) do not include that work. New flexible records now carry
     `timing_sec.homography_source` (the source entry, its build wall time and per-step homography times). The
     three uploaded runs predate it; for them, the same video and `tc` in the `homography/` run hold the cost
     (`timing_sec.codec_build_wall`, `homography_result.timing_sec`). The HF README says so.
  2. *Logged positions are not in model-input order.* `f_kept_positions` / `f_dropped_positions` are each canvas's
     raster order; the model receives 2×2-block order. Kept as is (the uploaded runs use this format) and
     documented as raster order in `token_drop.py`, the Code section and the HF README, which had said "canvas
     order".
  3. *Flexible mode did not check its source entry's settings.* `token_drop.check_source` now refuses an entry
     unless the tag of its recorded settings equals the folder's tag, the npz settings equal the JSON settings,
     and both equal the demotion settings the run asked for (`--flexible` passes them). Tested on all 658 demote
     entries (pass), measure entries checked against measure settings (pass), and three tampered copies (JSON
     settings changed, npz settings changed, measure entry under the demote tag): all refused.
  4. *Wrong reading of the released vs reader-fixed difference.* I had called the 28–36% of questions that change
     between them "run-to-run variation". The two runs have different inputs, so that number shows how sensitive
     answers are to input changes, not execution noise (decoding is greedy). I had also suggested rerunning
     flexible tc16 to settle the gain; a rerun only checks reproducibility. And my earlier multiplicity argument
     was too strong: with 10,000 bootstrap resamples the tc16 gain has two-sided p = 0.005, 0.03 after Bonferroni
     for six comparisons (99.17% interval [+0.08, +2.20]). It survives the correction. It is still not repeated at
     tc32 or tc8 and has no mechanism, so it is reported as found; testing it needs new data. Corrected in Status,
     Next, the Phase B and tc16/tc8 entries above, and the HF README.

  Short check of the new code path: gputest job 19547411 (6 held-out questions, 4 ARKitScenes videos, tc32,
  `--flexible`). All four source entries passed the new check; answers and dropped tokens are identical to the
  first flexible test (job 19543491); `timing_sec.homography_source` is filled. Example (41069043): source build
  16.3 s, of which the homography step is 13.2 s (geometry 9.8 s, native fetch 2.3 s); the codec prepare in the
  flexible run itself is 3.2 s. In this video the homography step costs about 4× the plain prepare (the other
  three: 12.4–16.5 s builds); a total-runtime comparison must include it.
- **Second review round** (the four fixes above confirmed; two documentation points).
  1. *Converting positions needs more than `raster_to_block`.* The kept list is filtered, so it no longer fills each
     canvas's grid, and the conversion I had documented could not work. New `token_drop.input_order_positions(npz)`
     rebuilds the full per-canvas positions (`src_patch_position`) and keep mask (kept unless in
     `f_dropped_positions`), reorders both into 2×2-block order, then filters. Works on the uploaded runs as they
     are. Checked: runs without error on all 657 video records of the three flexible runs (positions unique within
     each video); on 6 held-out videos (2 per source, one portrait) of flexible tc32 its output equals the
     `patch_positions` the processor builds for the model, exactly (gputest job 19547727; script kept in the session
     scratchpad, not the repo). The raw `f_kept_positions` matched on none, as expected.
  2. *The 3,000-question break-even was too definite.* It used the vision-encoder saving only. The logged total
     (vision + language model) saving is 1.8 ms at tc32, 5.1 ms at tc16 and 13.8 ms at tc8, largest where the
     fewest tokens are dropped, so the timings reflect the mix of GPUs and show no reliable saving. Notes for the
     report now gives 3,000 as an illustration under an assumed 4 ms per question.
- **End-to-end test of the current code** (after the move, the split into step modules and the review fixes):
  gputest job 19548005, empty scratch codec cache, 6 held-out questions (4 ARKitScenes videos), tc32: a plain
  `--reader-fix` run (builds the baselines), then `--homography demote` (builds the homography entries inside the
  evaluation, runs the built-in check against the baseline, answers). The 4 fresh homography entries are
  identical to the repository cache entries the uploaded runs used (`epipen_homography.npz`, `epipen_scores.npz`,
  frame ids, patch positions, canvas JPEGs byte for byte, homography JSON except timing); answers, scores and
  token counts equal the uploaded homography tc32 run, and the baseline step's equal the uploaded `readerfix` tc32
  run. (A first attempt, job 19547888, built identical entries but correctly refused to answer: the check needs
  the reader-fixed baseline entry, which the empty cache did not have.) Together with the 12-entry refactor check
  (ScanNet, ScanNet++, a portrait video, tc32 and tc8) and the flexible test (job 19547411), the current code
  reproduces the uploaded results wherever tested.
- **Step 3 design started.** The premise check (Step 1b) is no longer a gate (Decisions, user). Decided with the
  user: SIFT correspondences and a search along each block's epipolar line. Rewrote the Step 3 plan as a draft:
  F by MAGSAC++, a GRIC test against H per frame, a search along l = Fᵀc that reduces to Step 2's D at zero shift,
  a search range taken from the frame's observed parallax, and Step 2's demotion and cutoff reused. Replaced the
  original text (epipole from codec motion vectors; score multiplied by a factor), which predates the SIFT
  decision. Then (user) no trust check, as in Step 2: GRIC and a uniqueness test moved to Open questions as later add-ons.
  Same cutoff as Step 2 (user). Search range per frame from the frame's observed parallax (user; option b over a
  fixed range or the whole line). Then (user) the plain version first, frames with few parallax matches searching
  ±margin; trust checks as planned add-ons, the parallax count first (Open questions).
- **Step 3 design finished** (user decisions, then a Codex review). User: code in the top-level `EpiPEN/` folder;
  settings preselected (95th percentile, 32 px margin, no cap, 1 px step, skip the block containing the epipole),
  so Phase A is a sanity check, not tuning. Codex review, all adopted after checking the code: the draft searched
  from H c, but Step 2's H maps keyframe → frame, so the prediction is H⁻¹c; F goes to the grid as A⁻ᵀ F A⁻¹ (not
  like H); because separately fitted H and F need not agree, Step 2 is kept explicitly (final = Step 2 OR Step 3)
  instead of relying on t = 0 reproducing it; fallbacks spelled out; H and F inlier thresholds share a number but
  not a residual; the search is clipped to positions inside the keyframe and its lengths logged; the block search
  is described as an approximation (one shift per block, wrong across depth edges) and the claim that moving
  objects never match is withdrawn; epipole at infinity handled in homogeneous coordinates; GRIC logging dropped
  from the first version. Step 3 section rewritten accordingly.
- **Thresholds and `hyperparameters.py`.** Explained the MAGSAC++ inlier thresholds (never stated in this doc before:
  H's 3.0 px was only in code). User chose the Hartley & Zisserman derivation: F at 2.40 px from H's implied noise
  σ ≈ 1.23 px; Step 2 unchanged. New `hyperparameters.py` at the repo root lists every hyperparameter, and the
  evaluation and method code now read from it (Code). Checked identical before/after: both cache tags
  (`measure-9e914ac8d6`, `demote-08ad25174a`) and the full settings JSON, the parsed arguments of five
  `eval_mage_vl.py` commands, `MIN_GROUP_FRAMES`, and a `compare_runs.py` output (byte-identical to the stored
  `flexible_vs_readerfix_tc16_heldout.json`); `homography_check` passes on a stored entry; `--merge-only` on
  homography tc16 and flexible tc8 completes with no settings refusal; the build tool and the flexible prototype
  import and parse. Also found that `EpiPEN/` already exists (the user's `panorama.py`); doc corrected from `epipen/`.
- **Settings file switched to YAML** (user). `hyperparameters.yaml` holds the values (floats written with a decimal
  point: PyYAML reads `1e12` as a string, which would have changed the cache tag); `hyperparameters.py` is now a
  loader that keeps the same names and refuses an F threshold that no longer follows from H's (tested: 3.0 for F
  refused). Same checks as above, all identical (tags, settings JSON, parsed arguments, the stored tc16 comparison);
  `homography_check` OK, `--merge-only` on homography tc32 complete. MAGSAC++ for both fits (user); RANSAC moved to
  the Step 3 add-ons. README Setup now installs `pyyaml==6.0.4` and pins `scipy==1.17.1` (`panorama.py` imports from
  `scipy.ndimage.filters`, removed in SciPy 2.0), and says `utils` is the homework's helper file, not a pip package.
- **`EpiPEN/utils.py` added** (user). `panorama.py` and `utils.py` import with the pinned packages (only the expected
  SciPy deprecation warning). Synthetic test of the course RANSAC: exact up to 10% wrong matches, fails at 30%
  because it samples 20% of all matches per iteration (Open questions, add-on 4). Measured on Step 2's entries: the
  median frame has 74% of its matches outside H's threshold, wrong matches and parallax together; that share is
  also the pool Step 3's parallax matches come from (F-inliers among them), to be split in Phase A.

- **Step 3 built** in `EpiPEN/` (Code). Tests: (1) synthetic two-view scene: F convention holds (true frame
  points 0.03 px from their lines), true keyframe points lie on l = Fᵀc after the grid transform (median 0.02 px),
  parallax shifts track inverse depth (correlation 0.991), and the line search recovers 48/48 planted per-block
  shifts exactly with D = 0; (2) Step 2 with the new hooks is byte-identical to the cached entry of held-out
  arkitscenes/41069043 (all npz arrays; JSON except timing); (3) a full EpiPEN build of development video
  scannet/scene0030_02 at tc32 in a scratch cache passes `homography_check` and `epipen_check`.
  **Finding: the search range degenerates.** In that build the median frame has 66 SIFT matches, 9 H-inliers, 20
  F-inliers and 12 parallax matches, so the 95th percentile of the parallax shifts is about their maximum and one
  wrong match near its line sets the range: R median 280 px, 90th percentile 529 px on a 416×320 grid, a median of
  304 positions per block (the search is clipped to the keyframe, so in effect most of the line). Step 3 demoted
  3,615 blocks on top of Step 2's 3,406 (baseline picks replaced: 286 → 540); 64% of its demotions come from shifts
  beyond 32 px, and their D falls from a median 29.8 at t = 0 to 7.8 (cutoff 12). Runtime 101 s per video for
  Step 3 against Step 2's 13 s. Whether these demotions are real parallax or chance matches over ~300 positions
  needs overlays; the range rule is back with the user.
- **Fixed range estimated** from that build's log (per-frame range; scannet/scene0030_02, tc32, Step 2 cutoff 12).
  The code has since been set to a fixed ±32 grid px (`hyperparameters.yaml`); not yet built or confirmed by the
  user. Step 3 demotions whose best shift was within ±8 / 16 / 32 / 64 / 128 px: 489 / 818 / 1,290 / 1,939 / 2,712
  of 3,615. Under ±32, those 1,290 are demoted for certain (the minimum is the same). Blocks whose best shift was
  farther may still pass inside ±32, so 1,290 is a lower bound. Best |shift| of Step 3 demotions: median 58 px, 90th
  percentile 216 px. The minimum D of these demotions does not depend on the shift (median 8.9 / 7.7 / 7.5 / 7.5 for
  |t| ≤ 8, 8–32, 32–128, > 128): a far match looks as good as a near one. That is what chance matches over many
  positions would look like, but it does not prove it; the overlays decide. Per frame: 12 parallax matches
  (median; 10th percentile 5.5, 90th 39); their 95th-percentile shift is a median 248 px (10th percentile 53).
  Resolution: every VSI-Bench video is 640×480 or 480×640 and Mage resizes it to a 320×416 grid (150,000-pixel
  budget), so a range in grid pixels is the same share of the frame for every video. It does not adapt to camera
  baseline or depth.
- **Fixed ±32 px range adopted** (user; Decisions). DESIGN's Step 3 text updated to match the code.
- **Code review of Step 3 against the spec** (`EpiPEN/epipen_geometry.py`, `epipen_demotion.py`,
  `epipen_settings.py`, `epipen_check.py`): no defects found. Checked: F is fitted as `findFundamentalMat(key,
  frame)`, so x_frameᵀ F x_key = 0; F_grid = A⁻ᵀ F A⁻¹ holds for the affine `scale_matrix` (half-pixel offset
  included); lines l = Fᵀc, foot of H⁻¹c and the line direction are correct; the skipped epipole is Fᵀ's null vector
  (the frame point with no keyframe line); block centres and corners use the pixel-centre convention; search
  candidates are Step 2's eligible blocks (all corners in front and in view) minus Step 2's demotions; t = 0 is
  index K; final = Step 2 OR Step 3; padded frames are refused upstream; the loader still checks 2.40 against 3.0.
  Gap, not a defect: the flexible budget's `token_drop` reads only `homography/<demote tag>/` entries, so a flexible
  EpiPEN run needs it extended (Status, Next 6).
- **Fixed range built** (login node, CPU, scratch cache with the existing `readerfix` baseline entries; tag
  `epipen-7084678a4e`; tc32). Synthetic geometry test: all passed. Both builds pass `homography_check` and
  `epipen_check`; tokens unchanged (4,160).

  | Video | Step 2 demoted | Step 3 added | Baseline picks replaced (Step 2 → EpiPEN) | Step 3 time |
  |---|---|---|---|---|
  | scannet/scene0030_02 (development) | 3,406 | 2,039 (was 3,615 with the per-frame range) | 286 → 454 | 29.8 s (was 101 s) |
  | arkitscenes/41069043 (held-out; build check only, no answers) | 2,045 | 2,301 | 128 → 291 | 22.2 s |

  Of the searched blocks, 19% / 26% have min D ≤ 12 against 3% / 5% at t = 0. Best |shift| of Step 3's demotions:
  median 16 px, spread fairly evenly over 0–32, with the 90th percentile at the edge (32). Their D at t = 0 is a
  median 20–22 grey levels (min D 7–8). arkitscenes/41069043 has a median of only 5 parallax matches per frame, so F
  is weakly determined there, yet it gets the most Step 3 demotions. That fits chance matches (or a poor F) as
  well as real parallax; Phase A's overlays decide, and it is the case for the parallax-count add-on.
  *(Later the same day, user: no Phase A gate; the overlays are end-of-project analysis. Decisions.)*
- **Flexible EpiPEN wired in.** `eval_mage_vl.py --flexible epipen` (plain `--flexible` unchanged = Step 2);
  `token_drop` takes the cache folder from the source tag's mode (`SOURCE_FOLDERS`) and reads an epipen entry's
  `demoted` (Step 2 OR Step 3) as it reads a demote entry's. Run names `..._readerfix_epipen_flexible_tc<N>_...`.
  Queue file `scripts/evaluation/epipen/epipen_debiased.txt`: fixed tc32 (16 shards), tc16 (12), tc8 (8), then
  flexible tc32/16/8 (8 each).
  Checks: (1) `--merge-only` on the existing homography tc32, flexible tc32/16/8 and readerfix tc16 runs: complete,
  no settings refusal, scores unchanged (their `run.json` and names are untouched). (2) Local end-to-end test on
  the H100, pinned to 4 CPUs like a Slurm shard, scratch cache holding only the readerfix baseline entries, first 6
  held-out questions (4 ARKitScenes videos), tc32: `--homography epipen` built the 4 EpiPEN entries (both checks
  passed) and answered, 0 errors; its entry for 41069043 is identical to the build tool's (all three npz files;
  both JSONs except timing). `--flexible epipen` then dropped 185–463 tokens per video, exactly the EpiPEN-demoted
  baseline picks (in-between only) of each entry; readerfix tokens − flexible tokens = the logged drop on all 6
  questions; keyframe tokens unchanged; `timing_sec.homography_source` holds the EpiPEN build (32–38 s, Step 3
  16–22 s on 4 CPUs). (3) `submit_eval.sh --dry-run` on a fixed and a flexible line: correct sbatch commands.
  Codex independently checked the flexible path on a development video at tc8 (1,040 → 952 tokens: 60 by Step 2,
  28 more by Step 3; alignment and whole merge units kept; Step 3 time recorded; homography-only CLI unchanged).
- **HF README rewritten** (user: one main table; the method tables lacked `readerfix`'s tokens). One results table
  on the 1,928 held-out questions, grouped by tc: `readerfix` (reference, with tokens), released HEVC, DCVC-RT,
  homography fixed and flexible, each with score, difference to `readerfix` (95% interval), mean tokens and token
  change. The released and DCVC-RT runs were rescored on the held-out questions for it
  (`results/comparisons/{hevc,dcvcrt}_vs_readerfix_tc{32,16,8}_heldout.json`, uploaded to `baselines/comparisons/`):
  released − `readerfix` −1.13 [−2.78, +0.43] / +1.27 [−1.03, +3.40] / −2.82 [−5.32, −0.25] at tc32/16/8 (over
  all 274 videos it was −1.35 / +1.09 / −2.81, same signs); DCVC-RT −0.99 / +1.64 / −0.62, no interval excluding 0.
  Method sections keep only descriptions and fields. HF commit `83fb6c2`. EpiPEN rows are added when Phase B ends.
- **Phase B of EpiPEN launched** by the user (`submit_queue.sh scripts/evaluation/epipen/epipen_debiased.txt`; first
  run job 19553704, 16 shards). First shards: no errors; 75 of 142 questions after 7.6 min (the first 25 took
  5.5 min, including model loading), so a tc32 shard takes roughly 12–15 min, within the 30-min limit.
- **EpiPEN Phase B done.** The queue ran all six runs unattended (04:22–~07:30; 1,928 questions each, 0 errors).
  Paired bootstrap over videos, against `readerfix` on the held-out questions:

  | tc | Fixed | Flexible | Flexible tokens (`readerfix` → EpiPEN) |
  |---|---|---|---|
  | 32 | 55.80, −0.11 [−1.35, +1.00] | 55.40, −0.51 [−1.52, +0.35] | 4,301 → 3,978 (−7.5%) |
  | 16 | 51.33, +0.83 [−0.54, +2.19] | 50.39, −0.10 [−0.97, +0.72] | 2,128 → 2,028 (−4.7%) |
  | 8 | 48.14, +0.54 [−0.91, +2.18] | 47.29, −0.32 [−1.18, +0.62] | 1,065 → 1,026 (−3.6%) |

  Against the homography alone: fixed −0.41 [−1.31, +0.44] / +1.21 [+0.03, +2.39] / +0.71 [−0.33, +1.86]; flexible
  −0.65 [−1.48, +0.13] / −1.21 [−2.18, −0.13] / +0.02 [−0.97, +1.01], with 2.9% / 2.3% / 2.1% fewer tokens (tc32/16/8).
  The two tc16 intervals point in opposite directions and mirror Step 2's tc16 results (fixed −0.38, flexible
  +1.11); EpiPEN itself sits at `readerfix`'s level at tc16. Per source against `readerfix`, only ARKitScenes tc16
  flexible excludes 0 (−1.10 [−1.96, −0.16]; one of 9). Reach: 11.1% / 7.1% / 5.4% of in-between picks replaced
  (Step 2: 7.2% / 3.9% / 2.6%). Flexible tc32 savings by source: ScanNet 11.0%, ARKitScenes 6.7%, ScanNet++ 3.8%.
  Cost: EpiPEN build median 42 / 24 / 14 s per video (Step 3 21 / 11 / 6 s), so fixed-run prepare 4.9 / 2.8 / 1.8 s
  per question. User's framing: even taking the tc32 point estimate as a true loss, 99.1% of `readerfix`'s accuracy
  is kept at 7.5% fewer tokens (97.3% at the interval's low end).
  Comparisons in `results/comparisons/` (`epipen_vs_readerfix`, `epipen_flexible_vs_readerfix`,
  `epipen_vs_homography`, `epipen_flexible_vs_flexible`, each tc). Uploaded: six runs to `epipen/` (474 / 466 / 458
  and 458 ×3 files, no lock files) and the comparisons to `epipen/comparisons/`; HF README gained EpiPEN rows, a
  "What it shows" update and an EpiPEN section (commit `61e0128`).
  Also computed (not uploaded): every run against DCVC-RT (`results/comparisons/*_vs_dcvcrt_tc*_heldout.json`).
  Homography flexible is token-matched to DCVC-RT at every tc (+0.7% / +0.0% / +0.1%) at +1.13 / −0.53 / +0.28
  points, no interval excluding 0.
- **Greedy decoding enforced** (Codex review): `do_sample` was read from the YAML but not recorded in `run.json`.
  `eval_mage_vl.py` now refuses any value but false (Decisions). Tested: with `do_sample: true` in a temporary
  YAML edit the parser refuses; YAML restored.
- **Released-reader runs done** (Decisions, "Released-reader runs"). Two queues ran unattended (09:19–13:45):
  `released_debiased.txt` (tc32) and `released_debiased_tc16_tc8.txt`. All 12 runs answered 1,928 questions with
  0 errors. Paired bootstrap over videos, each run against released HEVC at the same tc, on the held-out questions.
  Released HEVC scores 54.78 / 51.77 / 44.79 at 4,303 / 2,116 / 1,047 tokens.

  | Run | tc32 | tc16 | tc8 |
  |---|---|---|---|
  | Homography, fixed | 55.56, +0.77 [−0.25, +1.84] | 51.82, +0.05 [−1.23, +1.45] | 45.48, +0.69 [−0.34, +1.74] |
  | EpiPEN, fixed | 55.39, +0.61 [−0.63, +1.85] | 51.86, +0.09 [−1.21, +1.39] | 45.26, +0.47 [−0.95, +1.96] |
  | Homography, flexible | 54.53, −0.26 [−1.29, +0.74], −5.2% tokens | 51.04, −0.73 [−1.63, +0.22], −3.3% | 44.91, +0.12 [−0.96, +1.05], −2.1% |
  | EpiPEN, flexible | 53.88, −0.91 [−2.06, +0.20], −8.1% tokens | 49.93, **−1.84 [−3.00, −0.66]**, −5.8% | 45.45, +0.67 [−0.70, +2.03], −4.7% |

  - **Fixed:** all six point estimates are positive, and no interval excludes 0. The runs share questions, baseline
    and most demotions, so their signs are not independent. On `readerfix` the fixed results were mixed.
    Interpretation, formed after seeing the results: the released build has more redundancy (copied frames) for
    demotion to push out.
  - **Flexible:** the released build drops more tokens than `readerfix` (EpiPEN 8.1 / 5.8 / 4.7% against 7.5 / 4.7 /
    3.6%).
  - **EpiPEN flexible tc16** is the one interval that excludes 0 (−1.84). On `readerfix`, EpiPEN flexible tc16 vs
    homography flexible was also negative (−1.21 [−2.18, −0.13]), so this is a second sign at the same setting. To be
    examined in the end-of-project analysis: by task and source, and whether the dropped tokens come from copied
    frames.
  - **Per source**, three intervals exclude 0, among many: EpiPEN flexible tc32 ARKitScenes −2.34 [−4.50, −0.36];
    EpiPEN fixed tc32 ScanNet++ +2.03 [+0.30, +3.86]; homography fixed tc8 ARKitScenes +2.16 [+0.18, +4.08].
  - Comparisons are in `results/comparisons/released_<run>_vs_hevc_tc*_heldout.json`.
  - **Uploaded** to HF under `released/`. File counts match locally (458–474 per run, no lock files). The 12
    comparisons are in `released/comparisons/`. The README gained a second results table, "Applied to Mage-VL as
    released", with released HEVC as the reference, plus Folders rows and an "On Mage-VL as released" section. The
    live README is byte-identical to the staged one (commit `0404de1`).

### 2026-12-11

- Set up the repo: original README moved to `project_description.md`, Mage and VSI-Bench added as submodules.
- Got Mage-VL running on Della. Fixes needed: torch 2.10 instead of 2.15, no flash-attn, `USE_HUB_KERNELS=NO`, and
  conda-forge FFmpeg. Smoke test job 19417013 passed all three README examples.
- Downloaded and unzipped VSI-Bench; all 288 scenes have their video.
- Committed on `dev` (`6b7924b`).
