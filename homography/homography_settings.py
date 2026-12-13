"""Homography demotion, settings: constants, the decided and frozen values, and the cache tag.

DESIGN.md, Decisions 2026-12-12 ("Step 2 pipeline and cutoff rule", "Step 2, second Codex review", "Step 2 frozen
settings (split)").
"""

import hashlib
import json

VERSION = 1
NPZ_FILE = "epipen_homography.npz"
JSON_FILE = "epipen_homography.json"
CACHE_DIR = "homography"  # under <codec cache root>/reader_fix/
MODES = ("measure", "demote")
TRANSFORMS = ("D", "log1p")
READER_FIX_ENV = "CVR_DISABLE_TARGET_ONLY"

# Decided settings (DESIGN.md, Decisions 2026-12-12). Part of every build's settings and cache folder name, so a
# change here can never reuse an entry built with other values.
FIXED = {
    "grey": "cv2.cvtColor COLOR_BGR2GRAY",
    "sift": {"nfeatures": 0, "nOctaveLayers": 3, "contrastThreshold": 0.04, "edgeThreshold": 10, "sigma": 1.6},
    "matcher": "cv2.BFMatcher NORM_L2, knnMatch k=2",
    "ratio": 0.8,
    "homography": {"method": "USAC_MAGSAC", "ransacReprojThreshold": 3.0, "maxIters": 2000, "confidence": 0.995},
    "min_matches": 4,
    # Numerical guards only (not a trust check): inversion counts as failed above this condition number, and an
    # inverse mapping is undefined where w (normalised to median 1 over the inliers) is below min_w.
    "max_condition": 1e12,
    "min_w": 1e-6,
    "warp": "cv2.warpPerspective INTER_LINEAR BORDER_REPLICATE, float32 grey, keyframe -> frame",
    "block_patches": 2,
    "otsu": "skimage.filters.threshold_otsu nbins=256; low class = values <= threshold; "
            "separation = between-class variance / total variance",
    "align_max_grey": 10.0,  # our native frame vs Mage's frame; above this the frame numbering is wrong
}

# Phase B (evaluation) settings: frozen once Phase A on the development split (holdstill/splits/dev_videos.txt) is
# done (DESIGN.md, Decisions). eval_mage_vl.py --homography demote uses exactly these and refuses to run while this
# is None. The values frozen earlier from the 14 `full`-only videos (D, 0.5, 500, 12.0) were withdrawn on 2026-12-12
# when the user switched to the 20%/80% split. Re-frozen 2026-12-12 from Phase A on the 55 development videos (job
# 19536285, label-free; DESIGN.md, Decisions "Step 2 frozen settings (split)"): same values.
FROZEN_DEMOTE = {"mode": "demote", "transform": "D", "min_separation": 0.5, "min_blocks": 500, "ceiling": 12.0}

# Per-frame status, in the order stored in the .npz (`status` indexes this tuple).
STATUS = ("ok", "keyframe", "bad_frame", "no_keyframe", "few_matches", "no_homography", "nonfinite", "singular",
          "inconsistent_w")
FAILURES = ("few_matches", "no_homography", "nonfinite", "singular", "inconsistent_w")


def normalize_settings(s: dict) -> dict:
    """Validated, canonical settings. measure: only the mode. demote: the Phase A choices are all required (ceiling
    may be None = no ceiling)."""
    s = dict(s or {})
    mode = s.get("mode")
    if mode not in MODES:
        raise ValueError(f"homography mode must be one of {MODES} (got {mode!r})")
    out = {"mode": mode, "version": VERSION, "fixed": FIXED}
    phase_a = ("transform", "min_separation", "min_blocks", "ceiling")
    if mode == "measure":
        given = [k for k in phase_a if s.get(k) is not None]
        if given:
            raise ValueError(f"measure mode takes no cutoff settings (got {given})")
        return out
    if s.get("transform") not in TRANSFORMS:
        raise ValueError(f"demote needs transform in {TRANSFORMS} (got {s.get('transform')!r})")
    try:
        min_sep = float(s["min_separation"])
        min_blocks = int(s["min_blocks"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("demote needs min_separation (0-1) and min_blocks (integer >= 2)") from None
    if not 0.0 <= min_sep <= 1.0 or min_blocks < 2:
        raise ValueError(f"min_separation must be in [0, 1] and min_blocks >= 2 (got {min_sep}, {min_blocks})")
    ceiling = s.get("ceiling")
    if ceiling is not None:
        ceiling = float(ceiling)
        if not ceiling > 0:
            raise ValueError(f"ceiling must be positive grey levels or None (got {ceiling})")
    out.update(transform=s["transform"], min_separation=min_sep, min_blocks=min_blocks, ceiling=ceiling)
    return out


def settings_json(s: dict) -> str:
    return json.dumps(s, sort_keys=True, separators=(",", ":"))


def settings_tag(s: dict) -> str:
    """Cache subfolder for these settings: mode plus a hash of everything (fixed settings included)."""
    return f"{s['mode']}-{hashlib.sha1(settings_json(s).encode()).hexdigest()[:10]}"
