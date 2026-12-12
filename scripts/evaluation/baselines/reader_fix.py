"""The reader fix (eval_mage_vl.py --reader-fix): the "Mage-VL, frame reading corrected" baseline.

The bug, in Mage-VL's released HEVC path (`engine="hevc"`, codec-video-prep 0.2.5):
  Mage reads only the frames it samples, with `cv_reader_fast` in "target-only" mode (its default). In that mode the
  reader returns no bit cost for most sampled P-frames; B-frames are fine. `cv_reader_fetch_bitcost`
  (codec_selector/codec_patch_gop/video_processor.py) then silently replaces the whole record of such a frame,
  pixels included, with the last record that had a bit cost, i.e. an earlier sampled frame. The canvases show that
  earlier frame again under the later frame's id and timestamp, and since the two have identical scores the selector
  tends to pick the same blocks from both copies.

  Debiased baselines (DESIGN.md, Journal 2026-12-12): 16% of sampled frames are copies at tc32 and 21% at tc8,
  supplying 17% and 21% of the in-between patches; 233 of 274 videos affected at tc32. DCVC-RT reads frames
  another way and has no copies.

The fix is Mage's own switch: `cv-preinfer --disable_target_only` ("Disable target-only bitcost pruning for
legacy-compatible bitcost maps"), which sets CVR_DISABLE_TARGET_ONLY=1 for the reader. Mage-VL's processor never
passes it. With it, every requested frame comes back with its own pixels and a bit cost identical to a full read of
the video, at the same reading time (6.8 s vs 6.7 s for 256 frames of scannetpp/09c1414f1b).

What stays the same: every algorithm and setting (sampled frame ids, the scoring formula, the grouping rule, the
top-k selector, tc). What changes: the bit costs and pixels of the frames that were copies, and so everything
computed from them. Grouping depends on bit cost, so groups, keyframes, selections and the actual token and canvas
counts can differ (09c1414f1b at tc32: 9 groups and 4,680 tokens fixed vs 8 and 4,160 released). Compare runs
against their logged token counts.

eval_mage_vl.py --reader-fix makes codec_logging.py add the flag to Mage's cv-preinfer command (its launcher then
sets CVR_DISABLE_TARGET_ONLY from the flag alone), and keeps those builds in their own cache folder (Mage's cache key
does not include the flag).

Checks, front end count_copies.py:
  - `dense_check` (the strong one): recompute each sampled frame's block scores from our full-video bit-cost read
    (results/per_video/.../bitcost_mb.npz, logging item 2) and compare with the dump. A frame passes only if it
    matches its own frame id.
  - `copied_frames` / `dump_summary`: a frame whose scores equal an earlier sampled frame's in its group. A
    heuristic: it finds copies but cannot show that a frame is correct, and misses a copy from another group.
  - `reader_check`: asks the reader directly, target-only on and off.
"""

import numpy as np

FLAG = "--disable_target_only"  # also in codec_logging.py, which adds it to the cv-preinfer command
LOOKBACK = 4  # copies seen so far are 1-3 samples back (a run of P-frames without bit cost all copy one frame)


def copied_frames(group: np.ndarray, block_scores: np.ndarray, lookback: int = LOOKBACK) -> np.ndarray:
    """Bool per sampled frame (score-dump order): its block scores equal those of a frame up to `lookback` samples
    earlier in its group. Real frames never repeat a bit-cost map exactly (no frame of the 274 debiased videos equals
    its predecessor in a full read), so an identical map means the reader copied the record."""
    flat = block_scores.reshape(len(block_scores), -1)
    out = np.zeros(len(flat), dtype=bool)
    for i in range(len(flat)):
        for k in range(max(0, i - lookback), i):
            if group[k] == group[i] and np.array_equal(flat[i], flat[k]):
                out[i] = True
                break
    return out


def dump_summary(dump) -> dict:
    """Copied frames, and the in-between patches selected from them, in one video's score dump (run .npz)."""
    copies = copied_frames(dump["group"], dump["block_scores"])
    between = ~dump["is_keyframe"].astype(bool)
    selected = dump["selected"].reshape(len(copies), -1).sum(1)
    return {"frames": int(len(copies)), "copied_frames": int(copies.sum()),
            "inbetween_patches": int(selected[between].sum()),
            "inbetween_patches_from_copies": int(selected[between & copies].sum())}


PCT = 99.0  # Mage's bitcost_pct (meta.json); with log1p and nearest-neighbour resize, as in bitcost_item_to_score_map


def dense_block_scores(mb_bit_cost: np.ndarray, hb: int, wb: int, patch: int = 16, block: int = 2) -> np.ndarray:
    """Mage's block scores for one frame, from its macroblock bit costs (bitcost_item_to_score_map, then the patch
    and block sums of the selector)."""
    import cv2

    a = np.log1p(np.maximum(mb_bit_cost.astype(np.float32), 0.0))
    a = np.clip(a / max(float(np.percentile(a, PCT)), 1e-6), 0.0, 1.0).astype(np.float32)
    a = cv2.resize(a, (wb * patch, hb * patch), interpolation=cv2.INTER_NEAREST)
    p = a.reshape(hb, patch, wb, patch).sum(axis=(1, 3))
    return p.reshape(hb // block, block, wb // block, block).sum(axis=(1, 3))


def dense_check(dump, mb_bit_cost: np.ndarray, patch: int = 16, atol: float = 1e-3) -> dict:
    """Compare every sampled frame's block scores in a score dump with those recomputed from the full-video read.

    `wrong` = frames that do not match their own frame id. Of those, `copies` match some other frame (the
    reader filled in another frame's record); the rest match no frame."""
    hb, wb = dump["patch_scores"].shape[1:]
    frame_ids = [int(f) for f in dump["frame_id"]]
    own = np.stack([dense_block_scores(mb_bit_cost[f], hb, wb, patch) for f in frame_ids])
    match_own = np.abs(own - dump["block_scores"]).reshape(len(own), -1).max(1) <= atol
    wrong = [i for i in range(len(frame_ids)) if not match_own[i]]
    candidates = {f: own[i] for i, f in enumerate(frame_ids)}
    copies = sum(any(np.abs(candidates[f] - dump["block_scores"][i]).max() <= atol
                     for f in frame_ids if f != frame_ids[i]) for i in wrong)
    return {"frames": len(frame_ids), "wrong": len(wrong), "copies_of_other_sampled_frames": int(copies)}


def reader_check(video: str, frame_ids: list[int]) -> dict:
    """Read `frame_ids` with Mage's reader twice, target-only on (Mage's default) and off (the fix), and count the
    frames returned without a bit cost, by picture type. The reader reads CVR_DISABLE_TARGET_ONLY on every call."""
    import os
    from collections import Counter

    from codec_selector.codec_patch_gop.video_processor import _read_video_fast_selected

    saved = os.environ.pop("CVR_DISABLE_TARGET_ONLY", None)
    out = {}
    try:
        for mode, value in (("released", None), ("reader_fix", "1")):
            if value:
                os.environ["CVR_DISABLE_TARGET_ONLY"] = value
            frames = _read_video_fast_selected(video, [int(f) for f in frame_ids], thread_count=1, export_bitcost=1,
                                               thread_type="slice", export_pixels=0, out_w=0, out_h=0)
            missing = Counter(str(f.get("pict_type")) for f in frames if f.get("bitcost") is None)
            out[mode] = {"frames": len(frames), "without_bitcost": sum(missing.values()),
                         "without_bitcost_by_type": dict(missing)}
    finally:
        os.environ.pop("CVR_DISABLE_TARGET_ONLY", None)
        if saved is not None:
            os.environ["CVR_DISABLE_TARGET_ONLY"] = saved
    return out
