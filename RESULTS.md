# Results

All methods on one machine, against one baseline. Runs made on Princeton CS's ionic cluster (A6000 GPUs),
finished 2026-12-19.

- **Questions:** VSI-Bench *debiased*, the 219 held-out videos (1,928 questions): 111 ARKitScenes (530 questions),
  69 ScanNet (772), 39 ScanNet++ (626). The other 55 videos were used for development only.
- **Model:** Mage-VL, HEVC codec path, at 32 / 16 / 8 target canvases (tc32, tc16, tc8).
- **Baseline:** Mage-VL with its frame-reading bug corrected (`--reader-fix`). Every difference below is against this
  baseline at the same tc.
- **Budgets:** *flexible* = the redundant tokens are removed before the vision encoder, so the model sees fewer tokens.
  *Fixed* = they are replaced by the next patches in Mage's ranking, so the token count stays the same.
- **Score:** the official VSI-Bench overall score (0–100). Cells give the score, the difference to the baseline with its
  95% interval (paired bootstrap over videos), and the change in mean visual tokens per question. Bold = the interval
  excludes 0.

## Main results

**Flexible budget (fewer tokens)**

| Method | tc32 | tc16 | tc8 |
|---|---|---|---|
| Baseline | 56.11, 4,301 tokens | 50.78, 2,128 tokens | 47.44, 1,064 tokens |
| EpiPEN, Step 2 only | 55.86, −0.25 [−1.14, +0.53], −4.7% tokens | 50.84, +0.06 [−0.62, +0.72], −2.4% tokens | 47.26, −0.19 [−0.77, +0.47], −1.5% tokens |
| EpiPEN, full (Step 2 + 3) | 55.44, −0.66 [−1.57, +0.10], −7.5% tokens | 50.31, −0.47 [−1.26, +0.32], −4.7% tokens | 47.33, −0.11 [−1.03, +0.94], −3.6% tokens |
| HoldStill, Step 2 only | 56.16, +0.05 [−0.57, +0.71], −3.9% tokens | 50.28, −0.50 [−1.21, +0.05], −1.6% tokens | 47.21, −0.23 [−0.71, +0.16], −0.6% tokens |
| HoldStill, full (Step 2 + 3) | 56.05, −0.06 [−0.69, +0.56], −4.7% tokens | 50.44, −0.35 [−1.09, +0.21], −1.9% tokens | 47.43, −0.01 [−0.52, +0.46], −0.7% tokens |

**Fixed budget (same tokens)**

| Method | tc32 | tc16 | tc8 |
|---|---|---|---|
| Baseline | 56.11, 4,301 tokens | 50.78, 2,128 tokens | 47.44, 1,064 tokens |
| EpiPEN, Step 2 only | 56.57, +0.46 [−0.49, +1.35] | 50.58, −0.20 [−1.08, +0.65] | 47.73, +0.29 [−0.90, +1.54] |
| EpiPEN, full (Step 2 + 3) | 55.90, −0.21 [−1.40, +0.91] | 51.41, +0.63 [−0.78, +2.02] | 47.41, −0.03 [−1.42, +1.39] |
| HoldStill, Step 2 only | 55.78, −0.33 [−1.14, +0.46] | 50.22, −0.56 [−1.38, +0.16] | 47.96, +0.52 [−0.11, +1.12] |
| HoldStill, full (Step 2 + 3) | 55.96, −0.15 [−1.05, +0.71] | 50.25, −0.53 [−1.41, +0.28] | 48.16, +0.72 [−0.19, +1.62] |

What this says:

- **No method changes accuracy measurably, at any setting.** All 24 overall intervals include 0.
- **EpiPEN saves the most tokens** (7.5% at tc32), with the lowest point estimate there (−0.66, interval up to +0.10).
- **HoldStill saves as many tokens as EpiPEN's Step 2 alone at tc32** (4.7%), and fewer at tc16 and tc8.
- **Step 3 increases the saving in both methods** (tc32: EpiPEN 4.7% to 7.5%, HoldStill 3.9% to 4.7%).
- "No measurable change" is not "no change": at tc32 the intervals still allow a loss of about 0.7 points for HoldStill
  and 1.6 for EpiPEN.

**The two methods compared directly** (flexible, same questions)

| HoldStill (full) minus | tc32 | tc16 | tc8 |
|---|---|---|---|
| EpiPEN Step 2 only | +0.18 [−0.71, +1.20], 4,100 vs 4,098 tokens | −0.40 [−1.23, +0.30], 2,087 vs 2,077 tokens | +0.17 [−0.52, +0.82], 1,057 vs 1,049 tokens |
| EpiPEN full | +0.60 [−0.32, +1.71], 4,100 vs 3,978 tokens | +0.12 [−0.77, +0.89], 2,087 vs 2,028 tokens | +0.10 [−1.04, +1.15], 1,057 vs 1,026 tokens |

None of these differences is distinguishable from 0.

## By video dataset (flexible, difference to the baseline)

| | tc32: ARKitScenes | ScanNet | ScanNet++ |
|---|---|---|---|
| EpiPEN, Step 2 only | +0.53 [−1.17, +2.26] | −0.92 [−2.45, +0.54] | −0.20 [−1.38, +0.90] |
| EpiPEN, full | +0.17 [−1.39, +1.68] | **−1.76 [−3.29, −0.27]** | −0.65 [−2.60, +0.81] |
| HoldStill, Step 2 only | −0.62 [−1.50, +0.24] | +0.26 [−1.16, +1.54] | +0.27 [−0.29, +0.81] |
| HoldStill, full | **−0.77 [−1.58, −0.01]** | +0.60 [−0.92, +2.11] | −0.33 [−1.01, +0.34] |

| | tc16: ARKitScenes | ScanNet | ScanNet++ |
|---|---|---|---|
| EpiPEN, Step 2 only | +0.37 [−0.74, +1.37] | +0.21 [−0.77, +1.21] | −0.43 [−2.28, +1.36] |
| EpiPEN, full | −0.53 [−1.75, +0.76] | −1.04 [−2.73, +0.59] | +0.41 [−0.79, +1.64] |
| HoldStill, Step 2 only | **−1.08 [−2.23, −0.11]** | −0.28 [−1.63, +0.90] | +0.18 [−0.32, +0.73] |
| HoldStill, full | −0.87 [−2.03, +0.20] | +0.10 [−1.26, +1.26] | −0.29 [−1.66, +0.60] |

| | tc8: ARKitScenes | ScanNet | ScanNet++ |
|---|---|---|---|
| EpiPEN, Step 2 only | −0.39 [−1.41, +0.55] | +0.06 [−1.00, +1.41] | +0.21 [−0.88, +1.57] |
| EpiPEN, full | +0.99 [−0.37, +2.54] | −0.43 [−2.07, +1.31] | −0.17 [−1.87, +1.72] |
| HoldStill, Step 2 only | +0.21 [−0.17, +0.54] | −0.70 [−1.80, +0.21] | −0.06 [−0.20, 0.00] |
| HoldStill, full | +0.11 [−0.19, +0.40] | −0.43 [−1.56, +0.75] | +0.64 [−0.12, +2.17] |

Three of these 36 intervals exclude 0, all losses: EpiPEN on ScanNet at tc32, HoldStill on ARKitScenes at tc32, and
HoldStill Step 2 on ARKitScenes at tc16. With 36 intervals at the 95% level, about two are expected by chance, so these
are hints, not findings.

## By question type (tc32, flexible, difference to the baseline in points)

| Question type | Baseline | EpiPEN Step 2 | EpiPEN full | HoldStill Step 2 | HoldStill full |
|---|---|---|---|---|---|
| object counting | 53.4 | −1.18 | −0.84 | 0.00 | −0.10 |
| object abs distance | 40.9 | −0.31 | −0.97 | +0.44 | +0.36 |
| object size estimation | 58.5 | −0.21 | −0.93 | −0.38 | −0.82 |
| room size estimation | 64.7 | −0.44 | −0.44 | −0.25 | −0.19 |
| object rel distance | 60.0 | +1.13 | +1.51 | 0.00 | 0.00 |
| object rel direction | 63.1 | −0.58 | −1.17 | −0.17 | −1.94 |
| route planning | 29.4 | 0.00 | −3.26 | 0.00 | +2.17 |
| object appearance order | 79.0 | −0.39 | +0.78 | +0.78 | 0.00 |

No intervals were computed per question type; several types have few questions, so single cells are noisy.

## Caveats

- **HoldStill's setting** ("sweep A": drop a 2×2 block when 3 of its 4 patches are redundant) was chosen on the 55
  development videos for how many tokens it drops, not for accuracy. The target, roughly the token saving of EpiPEN's
  Step 2, came from token counts on the held-out videos; no held-out accuracy was used.
- **The 3-of-4 rule is less strict by design.** On synthetic scenes it fails 2 of 15 tests that the stricter 4-of-4 rule
  passes: it drops a block when only one of its patches has a small local change, or a brief movement (test script:
  `holdstill/test_redundancy.py` in commit `d44a1e3`).
- The stricter setting was evaluated on the held-out videos before sweep A (next section), so sweep A is the second
  HoldStill setting tried on them, not the first.

## Earlier HoldStill setting (4 of 4 patches must be redundant)

Same comparison, for completeness. The code now contains only sweep A; `min_block_redundant_share = 1.0` in
`holdstill/config.py` gives this rule.

| Method | tc32 | tc16 | tc8 |
|---|---|---|---|
| Step 2 only, flexible | 55.52, −0.59 [−1.31, +0.08], −2.3% tokens | 50.49, −0.29 [−0.87, +0.17], −0.9% tokens | 47.50, +0.06 [−0.39, +0.59], −0.3% tokens |
| Full, flexible | 56.09, −0.02 [−0.85, +0.70], −2.9% tokens | 50.73, −0.05 [−0.62, +0.46], −1.2% tokens | 47.78, +0.34 [−0.17, +0.91], −0.4% tokens |
| Step 2 only, fixed | 55.91, −0.20 [−1.06, +0.60] | 50.59, −0.19 [−0.90, +0.52] | 48.10, **+0.66 [+0.17, +1.21]** |
| Full, fixed | 56.11, 0.00 [−0.86, +0.78] | 50.27, −0.52 [−1.28, +0.22] | 47.76, +0.32 [−0.17, +0.91] |

The one interval that excludes 0 is a gain at a fixed budget. It does not repeat at tc32 or tc16 and is one of 36 overall
comparisons on this page, so it is treated as chance.

## Computing cost

One-time preprocessing per video on CPU, in seconds. Medians over the 219 held-out videos, as recorded by these runs on
ionic:

| | tc32 | tc16 | tc8 |
|---|---|---|---|
| EpiPEN, Step 2 only | 44 | 23 | 14 |
| EpiPEN, full | 73 | 38 | 21 |
| HoldStill, full: geometry (re-encode 20, motion vectors 11, homographies 20) | 51 | 51 | 51 |
| HoldStill, full: decision | 57 | 19 | 8 |
| **HoldStill, full: total** | **108** | **70** | **59** |

HoldStill's geometry covers every video frame, so it costs the same at every tc and is computed once for all three;
EpiPEN's covers only the sampled frames. These are job records, not a controlled benchmark: EpiPEN ran with 4 CPU cores
per video, HoldStill's re-encode with 4 threads and the rest of it on one core, with 24 videos in parallel. HoldStill's
one-off check of each re-encode (24 s) is not included.

**Neither method saves time overall on VSI-Bench.** At tc32 HoldStill saved about 23 ms of 1,100 ms per question (2%),
measured with the stricter setting (2.9% fewer tokens) on questions answered by the same GPU node. Preprocessing would
pay for itself only after thousands of questions per video; the benchmark has about 9. What both methods save is visual
tokens.

## Where everything is

| What | Where |
|---|---|
| The numbers on this page | `evaluation/comparisons/*.json`, written by `evaluation/compare_runs.py` |
| Per-question answers and settings of every run | `results/<run>/` on ionic, `/n/fs/scratch/hl9442/cos429-final/results/` (too large for git) |
| EpiPEN's original runs on Della, including Mage-VL as released | tables in [DESIGN.md](DESIGN.md#status); files in the Hugging Face dataset [dl3533/cos429](https://huggingface.co/datasets/dl3533/cos429) |

File names in `evaluation/comparisons/`:

- `partner_homography`, `partner_epipen`: EpiPEN's Step 2 and full method at a fixed budget.
- `partner_flexible`, `partner_epipen_flexible`: the same two at a flexible budget.
- `holdstill-sweepA[-step2][_fixed]`: HoldStill. `holdstill[-step2][_fixed]` is the earlier setting.
- `sweepA_vs_partner_*`: the direct comparisons.

Scores differ slightly between clusters (baseline at tc32: 56.11 on ionic, 55.91 on Della), so compare runs from the same
one.
