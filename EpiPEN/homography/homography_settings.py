"""Homography demotion, settings: constants, the decided and frozen values, and the cache tag.

DESIGN.md, Decisions 2026-12-12 ("Step 2 pipeline and cutoff rule", "Step 2, second Codex review", "Step 2 frozen
settings (split)").
"""

import hashlib
import json
import sys
from pathlib import Path

VERSION = 1
NPZ_FILE = "epipen_homography.npz"
JSON_FILE = "epipen_homography.json"
CACHE_DIR = "homography"  # under <codec cache root>/reader_fix/
MODE = "demote"
TRANSFORMS = ("D", "log1p")
READER_FIX_ENV = "CVR_DISABLE_TARGET_ONLY"

# The values live in EpiPEN/hyperparameters.yaml (the method's single list of settings); they are re-exported here
# under the names the rest of homography/ uses. FIXED is hashed into every build's settings and cache folder name, so
# a change there can never reuse an entry built with other values. FROZEN_DEMOTE: the Phase B cutoff settings, frozen
# from Phase A on the 55 development videos (DESIGN.md, Decisions "Step 2 frozen settings (split)");
# eval_mage_vl.py --homography demote uses exactly these.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hyperparameters as hp  # noqa: E402

FIXED = hp.STEP2_FIXED
FROZEN_DEMOTE = hp.STEP2_FROZEN_DEMOTE

# Per-frame status, in the order stored in the .npz (`status` indexes this tuple).
STATUS = ("ok", "keyframe", "bad_frame", "no_keyframe", "few_matches", "no_homography", "nonfinite", "singular",
          "inconsistent_w")


def normalize_settings(s: dict) -> dict:
    """Validated, canonical settings: the Phase A choices are all required (ceiling may be None = no ceiling)."""
    s = dict(s or {})
    if s.get("mode") != MODE:
        raise ValueError(f"homography mode must be {MODE!r} (got {s.get('mode')!r})")
    out = {"mode": MODE, "version": VERSION, "fixed": FIXED}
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
