"""EpiPEN (Step 2 + Step 3), settings: the mode, the frozen settings and the cache tag.

DESIGN.md, Plan "Step 3" and its Decisions (2026-12-13). Values come from <repo>/hyperparameters.yaml: Step 2's frozen
cutoff settings (step2.frozen_demote) and Step 3's (step3). The settings dict is Step 2's demote settings with
mode "epipen" and a "step3" entry, so Step 2's code runs unchanged on it and the cache tag covers both steps.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "homography"))  # Step 2: <repo>/homography/
import homography_settings as hs  # noqa: E402

hp = hs.hp  # <repo>/hyperparameters.py
VERSION = 1  # Step 3's code version (Step 2's is hs.VERSION); part of the settings, so of the cache tag
MODE = "epipen"
CACHE_DIR = "epipen"  # under <codec cache root>/reader_fix/, next to Step 2's "homography"
# Step 2's files keep their names (demoted = Step 2 OR Step 3), so Step 2's tools read EpiPEN entries unchanged;
# Step 3's own log is in these two.
NPZ_FILE = hs.NPZ_FILE
JSON_FILE = hs.JSON_FILE
EPI_NPZ_FILE = "epipen_epipolar.npz"
EPI_JSON_FILE = "epipen_epipolar.json"
STEP3_KEYS = ("fundamental", "search_range_px", "step_px", "epipole_rule", "cutoff", "combine", "trust_check")

FROZEN_EPIPEN = {**hs.FROZEN_DEMOTE, "mode": MODE, "step3": hp.STEP3}

# Per-frame Step 3 status, in the order stored in the .npz (`e_status` indexes this tuple). "not_searched": the
# frame has no Step 2 result to extend (keyframe, bad frame, failed homography, or the video's Step 2 fallback).
STATUS = ("ok", "not_searched", "few_matches", "no_fundamental", "nonfinite")


def normalize_settings(s: dict) -> dict:
    """Validated, canonical EpiPEN settings: Step 2's demote settings (validated by Step 2's own rules) with mode
    "epipen", Step 3's settings and version."""
    s = dict(s or {})
    if s.get("mode") != MODE:
        raise ValueError(f"EpiPEN settings need mode {MODE!r} (got {s.get('mode')!r})")
    step3 = s.get("step3")
    if not isinstance(step3, dict) or tuple(sorted(step3)) != tuple(sorted(STEP3_KEYS)):
        raise ValueError(f"EpiPEN settings need step3 with exactly the keys {STEP3_KEYS}")
    if step3["trust_check"] is not None:
        raise ValueError("EpiPEN first version: no trust check (DESIGN.md, Decisions)")
    if step3["fundamental"]["method"] != "USAC_MAGSAC":
        raise ValueError("EpiPEN: F is fitted with MAGSAC++ (DESIGN.md, Decisions)")
    out = hs.normalize_settings({**{k: v for k, v in s.items() if k != "step3"}, "mode": "demote"})
    out.update(mode=MODE, step3=step3, step3_version=VERSION)
    return out


settings_json = hs.settings_json
settings_tag = hs.settings_tag  # "<mode>-<hash>", so "epipen-..."
