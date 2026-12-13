"""Homography demotion, step 5: Mage's top-k selection with demoted blocks, and what it would have picked without.

The demoted score is original - (group's highest candidate score + 1): every demoted block ranks below every other
candidate and demoted blocks keep their bit-cost order (Mage's top-k always fills its budget, so "demoted" is not
"excluded"). The baseline replays Mage's top-k on the original scores, in the same order and code path, so each
build records exactly which picks the demotion replaced.
"""

import numpy as np

from homography_settings import FIXED


def empty_selection(rows: list, blocks_hw):
    """Every row's selection fields, empty until its group's selector call records them."""
    for r in rows:
        r["score_original"] = np.full(blocks_hw, np.nan, np.float32)
        r["score_used"] = np.full(blocks_hw, np.nan, np.float32)
        r["baseline_selected"] = np.zeros(blocks_hw, bool)
        r["selected"] = np.zeros(blocks_hw, bool)


def check_call(gi: int, g: dict, a: dict):
    """The selector's arguments must describe the group as measured. Returns (frame ids, good mask, block scores)."""
    ids = [int(x) for x in a["group_frame_ids"]]
    if ids != g["frame_ids"]:
        raise RuntimeError(f"homography: group {gi} frames differ from the measured ones")
    good_in = [bool(x) for x in a["good_mask"]]
    if good_in != g["good"]:
        raise RuntimeError(f"homography: group {gi} good-frame mask differs from Mage's")
    given = a["group_block_scores"]
    if given is None:
        raise RuntimeError("homography: Mage's selector was called without block scores")
    return ids, good_in, given


def demoted_scores(original: list, cand: list, masks: dict, mode: str):
    """Scores to hand Mage's selector: candidates' demoted blocks lowered by (highest candidate score + 1), in
    demote mode only. masks: position -> flat demotion mask. Returns (used, top score, offset, blocks demoted)."""
    top = max((float(original[p].max()) for p in cand), default=0.0)
    offset = top + 1.0
    used = [o.copy() for o in original]
    n_dem = 0
    for p in cand:
        dem = masks[p]
        if mode != "measure" and dem.any():  # demote, and EpiPEN's "epipen"
            used[p][dem] -= offset
            n_dem += int(dem.sum())
    return used, top, offset, n_dem


def baseline_picks(post_ids: list, post_good: list, by_id: dict, keep_shape, images_per_group: int, n_blocks: int):
    """Mage's top-k on the original scores (keyframe whole, the rest of the group's canvases from the global top
    blocks of its other good frames). Returns ({(frame_id, block index)}, block budget)."""
    s_full = keep_shape[1] * keep_shape[2]
    budget = max(0, (int(images_per_group) * s_full - s_full) // FIXED["block_patches"] ** 2)
    cat, owner = [], []
    for t in range(1, len(post_ids)):
        if post_good[t]:
            cat.append(by_id[post_ids[t]])
            owner.append(np.full(n_blocks, post_ids[t]))
    picks = set()
    if cat and budget > 0:
        sc, ow = np.concatenate(cat), np.concatenate(owner)
        pos = np.concatenate([np.arange(n_blocks)] * len(cat))
        k = min(budget, len(sc))
        topk = np.argpartition(-sc, kth=k - 1)[:k] if k < len(sc) else np.arange(len(sc))
        picks = {(int(ow[j]), int(pos[j])) for j in topk}
    return picks, budget


def selected_blocks(gi: int, keep: np.ndarray, n_frames: int, blocks_hw) -> np.ndarray:
    """(frames, nby, nbx) bool from Mage's per-patch keep mask; refuses a 2x2 block that is only partly kept."""
    nby, nbx = blocks_hw
    sel = keep.reshape(n_frames, nby, 2, nbx, 2)
    any_b, all_b = sel.any(axis=(2, 4)), sel.all(axis=(2, 4))
    if not np.array_equal(any_b, all_b):
        raise RuntimeError(f"homography: group {gi}: a selected 2x2 block is only partly kept")
    return any_b


def record_group(row_of: dict, gi: int, post_ids: list, ids: list, by_id: dict, used: list, any_b: np.ndarray,
                 picks: set, blocks_hw):
    """Each frame's original and used scores, actual picks, and baseline picks (a keyframe: its whole frame)."""
    nby, nbx = blocks_hw
    for t, fid in enumerate(post_ids):
        r = row_of[(gi, fid)]
        r["score_original"] = by_id[fid].reshape(nby, nbx).copy()
        r["score_used"] = used[ids.index(fid)].reshape(nby, nbx).copy()
        r["selected"] = any_b[t].copy()
        b = np.zeros(nby * nbx, bool)
        for (f, j) in picks:
            if f == fid:
                b[j] = True
        r["baseline_selected"] = b.reshape(nby, nbx) if not r["is_keyframe"] else any_b[t].copy()
