"""Loader for hyperparameters.yaml, the project's single list of hyperparameters (edit values there, not here).

Exposes each section under the name the code uses (EVALUATION, STEP2_FIXED, ...). It also checks that Step 3's F
threshold still follows from Step 2's H threshold (same noise assumption; DESIGN.md, Decisions), so the two cannot
drift apart.
"""

import math
from pathlib import Path

import yaml

_H = yaml.safe_load((Path(__file__).resolve().parent / "hyperparameters.yaml").read_text())

EVALUATION = _H["evaluation"]
MAGE_INHERITED = _H["mage_inherited"]  # reference only
STEP2_FIXED = _H["step2"]["fixed"]
STEP2_FROZEN_DEMOTE = _H["step2"]["frozen_demote"]
STEP2_MIN_GROUP_FRAMES = _H["step2"]["min_group_frames"]
STEP3 = _H["step3"]
STATISTICS = _H["statistics"]

# Noise level implied by H's threshold (95% of correct matches kept: chi-squared, 2 degrees of freedom for a point
# constraint, 1 for a line constraint), and the F threshold it implies.
CHI2_95 = {1: 3.841, 2: 5.991}
NOISE_SIGMA_PX = STEP2_FIXED["homography"]["ransacReprojThreshold"] / math.sqrt(CHI2_95[2])
_f = round(math.sqrt(CHI2_95[1]) * NOISE_SIGMA_PX, 2)
if STEP3["fundamental"]["ransacReprojThreshold"] != _f:
    raise ValueError(f"hyperparameters.yaml: step3 F threshold should be {_f} px (derived from step2's H threshold)")
