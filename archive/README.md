# archive/

Code that was written for HoldStill experiments but is **not part of the final method**. Kept for reference and for
the write-up's ablations; nothing in `holdstill/` imports it. Results and the reasoning for each decision are in
`/n/fs/scratch/hl9442/log.md` (2026-12-13 entries and earlier).

## `holdstill_full/`

A copy of every `holdstill/*.py` as it was on 2026-12-13, **before** the cleanup, with all options still in the code
(strict/relaxed chains, ORB fallback, residual-line epipole, codec photometric anchor, v1 rules, MAGSAC++ and SIFT
geometry, direct seen map, ...). The files import each other from `holdstill/`, so to run one, copy this whole folder
back over `holdstill/` (the cleaned files have the same names).

| File | What it was for | Outcome |
|---|---|---|
| `epipolar.py`, `test_epipolar.py` | Step 3 v1: epipole from the homography's residual lines | replaced by codec F (`holdstill/fundamental.py`): valid on 10% of frames vs 86% |
| `check_lazy_epipoles.py` | eager vs lazy epipole fitting | lazy kept (same decisions, 13x faster) |
| `check_fundamental.py` | codec F vs residual-line epipole on 5 videos | F chosen |
| `check_homography.py` | quality of the codec homography fits, trust thresholds | trust is reported only; relaxed chains used |
| `check_magsac_homography.py` | MAGSAC++ instead of RANSAC for Step 2's H | RANSAC kept (3.80% vs 3.30% tc32) |
| `sift_geometry.py`, `check_sift_geometry.py` | SIFT matches instead of codec vectors for H and F | codec kept (SIFT H +0.24 pts but ~3x total time; SIFT F useless between consecutive frames) |
| `match_budget.py`, `check_fixed_budget.py` | pixel-only vs motion-only vs both at a fixed token budget | both kept; motion-only clearly worse |
| `compare_partner.py` | partner's Step 2/3 (SIFT + MAGSAC++, keyframe-relative) on our dev videos | comparison only |
| `codec_partner.py` | partner's pipeline with codec geometry | fails (codec vectors are short-range) |
| `hybrid_step3.py` | our Step 2 + partner's Step 3 search | not kept (thin content lost) |
| `compare_alignment.py` | early codec vs ORB alignment study | ORB fallback not used |
| `tune_redundancy.py` | offline threshold sweeps on saved patch metrics | thresholds frozen as B5-0 |
| `redundancy.py`, `config.py`, `check_redundancy.py`, `homography.py`, `test_redundancy.py` | the pre-cleanup versions with every option | cleaned versions in `holdstill/` |

Experiment caches stay where they were written: `results/homography_magsac*/`, `results/homography_sift/`,
`results/epipolar/`, and the per-experiment files in `results/redundancy/_checks/`.
