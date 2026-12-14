"""HoldStill's drop decisions as Mage-VL token-drop entries: the format, the settings and the tag.

The partner's flexible-budget path (scripts/evaluation/flexible/token_drop.py, not changed) drops, before the vision
encoder, the baseline (reader-fixed) picks that a method marks `demoted`. It reads them from one entry per video:

    <codec cache root>/reader_fix/<folder>/<tag>/<plain build's entry name>/
        epipen_homography.npz   frame_id (n,), demoted (n, nby, nbx), baseline_selected (n, nby, nbx), settings
        epipen_homography.json  tag, settings, decision, timing_sec (+ counts)
        epipen_build.json       reader_fix (must equal the plain build's)

and checks that the recorded settings hash to <tag> ("<mode>-<sha1[:10]>"), and that every in-between block on the
canvases is a baseline pick. HoldStill's entries use mode "holdstill", folder "holdstill/". This module is light
(only config.py) so the eval wrapper (eval_holdstill.py) can import it on the GPU nodes.
"""
import hashlib
import json

import config

MODE = "holdstill"
FOLDER = "holdstill"  # under <codec cache root>/reader_fix/, next to the partner's homography/ and epipen/
ENTRY_VERSION = 1
# token_drop.py reads these names (homography_settings.NPZ_FILE / JSON_FILE, codec_logging.BUILD_FILE)
NPZ_FILE = "epipen_homography.npz"
JSON_FILE = "epipen_homography.json"
BUILD_FILE = "epipen_build.json"
INDEX_FILE = "index.json"  # {"tc32": {"dataset/scene": entry name}}, written by export_entries.py
# versions of the cached inputs the decisions are made from (asserted against the modules by export_entries.py)
GEOMETRY_VERSION = 1  # geometry_encode.GEOM_VERSION
HOMOGRAPHY_VERSION = 2  # homography.HOMOGRAPHY_VERSION


def settings(redundancy: config.RedundancyConfig = config.REDUNDANCY) -> dict:
    """Everything the decisions depend on, as plain JSON values (a json round trip, so the dict compares equal to the
    one token_drop reads back from the entry's JSON)."""
    s = {"mode": MODE, "version": ENTRY_VERSION, "geometry_version": GEOMETRY_VERSION,
         "homography_version": HOMOGRAPHY_VERSION, "homography_fit": config.HOMOGRAPHY_FIT.to_dict(),
         "homography_trust": config.HOMOGRAPHY_TRUST.to_dict(), "redundancy": redundancy.to_dict(),
         "fundamental": config.FUNDAMENTAL.to_dict(), "unit": "mage 2x2 block"}
    return json.loads(json.dumps(s))


def settings_json(s: dict) -> str:  # = homography_settings.settings_json
    return json.dumps(s, sort_keys=True, separators=(",", ":"))


def settings_tag(s: dict) -> str:  # = homography_settings.settings_tag
    return f"{s['mode']}-{hashlib.sha1(settings_json(s).encode()).hexdigest()[:10]}"


def tag(redundancy: config.RedundancyConfig = config.REDUNDANCY) -> str:
    return settings_tag(settings(redundancy))


def register(token_drop) -> None:
    """Teach an imported scripts/evaluation/flexible/token_drop module (in this process; the file is not changed)
    about HoldStill entries: their folder, and that their stored `demoted` is the decision (token_drop's own
    demotion_by_frame recomputes the partner's Step 2 rule for any mode but demote/epipen)."""
    if getattr(token_drop, "_holdstill_registered", False):
        return
    token_drop.SOURCE_FOLDERS[MODE] = FOLDER
    original = token_drop.demotion_by_frame

    def demotion_by_frame(entry, source_tag, expected=None):
        if not source_tag.startswith(MODE + "-"):
            return original(entry, source_tag, expected)
        import numpy as np

        z = np.load(entry / NPZ_FILE)
        info = json.loads((entry / JSON_FILE).read_text())
        token_drop.check_source(entry, info, z, source_tag, expected)  # the partner's checks, unchanged
        fids = z["frame_id"].tolist()
        if len(set(fids)) != len(fids):
            raise RuntimeError(f"token_drop: {entry} has a frame in two groups")
        demoted, base = z["demoted"], z["baseline_selected"]
        if (demoted & ~base).any():
            raise RuntimeError(f"token_drop: {entry} demotes a block that is not a baseline pick")
        by_frame = {f: (demoted[i], base[i]) for i, f in enumerate(fids)}
        return by_frame, {"entry_mode": MODE, **{k: info["decision"].get(k)
                                                 for k in ("fallback", "threshold", "cutoff_grey")}}

    token_drop.demotion_by_frame = demotion_by_frame
    token_drop._holdstill_registered = True
