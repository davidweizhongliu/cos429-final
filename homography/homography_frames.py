"""Homography demotion, step 1: the frames to work on.

From Mage's groups and resized frames: one record ("row") per frame of every group the pipeline processes, each
group's keyframe, the native-resolution frames from Mage's own reader, and a check that both readers number the
frames the same way.
"""

import cv2
import numpy as np

from homography_geometry import grey
from homography_settings import FIXED, hp

MIN_GROUP_FRAMES = hp.STEP2_MIN_GROUP_FRAMES  # Mage selects blocks only in groups this long


def grid_layout(frames, geom, patch: int) -> dict:
    """Mage's frame size and the 2x2-block grid on it. Refuses padded frames (none in VSI-Bench)."""
    h1, w1 = frames[0].shape[:2]
    rh, rw, pb, pr = geom
    if (pb, pr) != (0, 0) or (rh, rw) != (h1, w1):
        # The reader scales straight to the padded size; the geometry assumes no padding (true for every VSI-Bench
        # video). Refuse rather than guess.
        raise RuntimeError(f"homography: padded frames are not supported (resize {rh}x{rw}, pad {pb}/{pr})")
    bp = patch * FIXED["block_patches"]
    if h1 % bp or w1 % bp:
        raise RuntimeError(f"homography: frame {h1}x{w1} is not a whole number of {bp}-px blocks")
    return {"grid_hw": (h1, w1), "block_px": bp, "blocks_hw": (h1 // bp, w1 // bp)}


def group_rows(frame_ids, specs, good_all) -> tuple[dict, list, list]:
    """Groups the pipeline processes (>= 4 frames), their keyframes (first good frame) and one row per frame.

    Returns (groups by index, rows in pipeline order, processed (index, spec) pairs). A row's status starts as
    keyframe, bad_frame, no_keyframe (group without a good frame) or ok (to be measured)."""
    processed = [(gi, sp) for gi, sp in enumerate(specs) if int(sp.end) - int(sp.start) >= MIN_GROUP_FRAMES]
    groups, rows = {}, []
    for gi, sp in processed:
        idx = list(range(int(sp.start), int(sp.end)))
        good = [good_all[i] for i in idx]
        key_pos = next((p for p, g in enumerate(good) if g), None)
        groups[gi] = {"group": gi, "frame_ids": [frame_ids[i] for i in idx], "good": good, "key_pos": key_pos,
                      "keyframe": frame_ids[idx[key_pos]] if key_pos is not None else None}
        for p, i in enumerate(idx):
            rows.append({"group": gi, "position": p, "frame_id": frame_ids[i], "frame_index": i,
                         "is_keyframe": p == key_pos, "good": good[p],
                         "status": "keyframe" if p == key_pos else
                         ("bad_frame" if not good[p] else ("ok" if key_pos is not None else "no_keyframe"))})
    return groups, rows, processed


def fetch_native(video: str, rows: list, native_hw, request_ids=None) -> dict:
    """frame_id -> native-resolution BGR frame, for every keyframe and every frame to be measured, from Mage's own
    reader, so the frame numbering is Mage's.

    request_ids: None with the reader fix (only the frames needed are read). Without it (the released reader), Mage's
    full sampled list: in target-only mode the reader replaces a frame it has no bit cost for with the previous
    *requested* frame, so asking for exactly Mage's list reproduces the copies Mage shows (mage_greys_checked then
    verifies every frame against Mage's own pixels)."""
    from codec_selector.codec_patch_gop.video_processor import cv_reader_fetch_bitcost

    want = sorted({r["frame_id"] for r in rows if r["status"] in ("ok", "keyframe")})
    ask = sorted({int(x) for x in request_ids}) if request_ids is not None else want
    if not set(want) <= set(ask):
        raise RuntimeError("homography: frames to measure are not among the requested frames")
    items = cv_reader_fetch_bitcost(video, ask, bitcost_grid="mb", export_pixels=1,
                                    out_w=native_hw[1], out_h=native_hw[0]) if want else []
    native = {int(it["frame_idx"]): it["pixels"] for it in items}
    if not set(want) <= set(native) or (request_ids is None and sorted(native) != want):
        raise RuntimeError("homography: the reader did not return the requested native frames")
    native = {f: native[f] for f in want}
    for fid, px in native.items():
        if px.shape[:2] != native_hw:
            raise RuntimeError(f"homography: native frame {fid} is {px.shape[:2]}, expected {native_hw}")
    return native


def mage_greys_checked(rows: list, frames, native: dict, grid_hw) -> dict:
    """frame_id -> Mage's resized frame in grey, for every fetched frame. Records each row's align_diff (our native
    frame shrunk to Mage's size vs Mage's frame) and refuses a frame above align_max_grey: the numbering is off."""
    h1, w1 = grid_hw
    mage_grey = {}
    for r in rows:
        if r["frame_id"] not in native:
            continue
        g_mage = grey(frames[r["frame_index"]])
        mage_grey[r["frame_id"]] = g_mage
        small = grey(cv2.resize(native[r["frame_id"]], (w1, h1), interpolation=cv2.INTER_AREA))
        r["align_diff"] = float(np.abs(small.astype(np.float32) - g_mage).mean())
        if r["align_diff"] > FIXED["align_max_grey"]:
            raise RuntimeError(f"homography: frame {r['frame_id']}: our native frame differs from Mage's by "
                               f"{r['align_diff']:.1f} grey levels; frame numbering is off")
    return mage_grey
