#!/usr/bin/env python
"""EpiPEN Step 2: homography demotion inside Mage's hevc build. This file ties the steps together; each step is in
its own module next to it.

Specification: DESIGN.md, Plan "Step 2" and the Decisions of 2026-12-12 ("Step 2 pipeline and cutoff rule",
"Step 2, second Codex review"). Reader-fixed builds only.

  step  module                    what it does
  -     homography_settings.py    constants, decided and frozen settings, cache tag
  1     homography_frames.py      groups and keyframes, native frames from Mage's reader, frame-numbering check
  2-3   homography_geometry.py    SIFT match to the keyframe, MAGSAC++ homography, Mage's grid; per 2x2 block:
                                  in view of the keyframe, and D against the warped keyframe
  4     homography_cutoff.py      the video's Otsu cutoff (fallbacks, ceiling) and the demotion mask
  5     homography_selection.py   demoted scores into Mage's top-k, and the replayed baseline picks
  6     homography_output.py      final checks; epipen_homography.{json,npz} (file formats in its docstring)

Runs inside the codec build subprocess (codec_logging.py's launcher, `--epipen-homography <settings json>`).
`install` wraps three functions of Mage's pipeline module (`codec_selector.core.pipeline`):

  prepare_frames           -> Demotion.on_prepare: remembers Mage's resized frames (what the model sees, what D
                              compares).
  build_readiness_groups   -> Demotion.on_groups: once the groups exist, before any group is selected: steps 1-4.
  process_group_topk_2x2   -> Demotion.selector: step 5, per group ("measure" hands Mage its own scores).

Demotion.finish (called by the launcher after Mage's build) is step 6. Grouping runs on the original scores before
any of this, so groups, keyframes and the token budget are those of the reader-fixed build.
"""

import functools
import inspect
import os
import time

import numpy as np

import homography_cutoff as cutoff
import homography_frames as frames_step
import homography_geometry as geometry
import homography_output as output
import homography_selection as selection
# Re-exported: the evaluation scripts use these through `import homography_demotion as hd`.
from homography_cutoff import TRANSFORMS, decide, otsu, transform, untransform  # noqa: F401
from homography_geometry import grey, warp_keyframe  # noqa: F401
from homography_settings import (CACHE_DIR, FAILURES, FIXED, FROZEN_DEMOTE, JSON_FILE, MODES, NPZ_FILE,  # noqa: F401
                                 READER_FIX_ENV, STATUS, VERSION, normalize_settings, settings_json, settings_tag)


class Demotion:
    """State of one video's build, filled by the three wrapped pipeline steps and written by finish."""

    def __init__(self, settings: dict, video: str, patch: int):
        self.s = settings
        self.video = video
        self.patch = int(patch)
        self.frames = None  # Mage's resized frames (BGR), from prepare_frames
        self.geom = None  # (resize_h, resize_w, pad_bottom, pad_right)
        self.rows = None  # one dict per frame of every processed group
        self.video_info = {}
        self.groups = {}
        self.selector_calls = 0
        self.timing = {}

    def on_prepare(self, result):
        frames, resize_h, resize_w, pad_bottom, pad_right = result
        self.frames = frames
        self.geom = (int(resize_h), int(resize_w), int(pad_bottom), int(pad_right))

    def on_groups(self, frame_ids, specs, probe_video):
        """Steps 1-4, once per video, before Mage selects anything."""
        if self.rows is not None:
            raise RuntimeError("homography: groups were built twice in one build")
        if self.frames is None:
            raise RuntimeError("homography: groups were built before the frames were prepared")
        t_start = time.perf_counter()
        from codec_selector.codec_patch_gop.frame_utils import frame_is_bad

        # Step 1: frames, groups and keyframes
        frame_ids = [int(x) for x in frame_ids]
        layout = frames_step.grid_layout(self.frames, self.geom, self.patch)
        meta = probe_video(self.video)
        native_hw = (int(meta.height), int(meta.width))
        good_all = [not frame_is_bad(f) for f in self.frames]
        self.groups, rows, processed = frames_step.group_rows(frame_ids, specs, good_all)
        t0 = time.perf_counter()
        # Released reader (no reader fix): read Mage's whole sampled list, so the native frames carry the same copies
        # as Mage's frames and the method measures what Mage shows (DESIGN.md, "Released-reader runs").
        released = os.environ.get(READER_FIX_ENV) != "1"
        native = frames_step.fetch_native(self.video, rows, native_hw, request_ids=frame_ids if released else None)
        self.timing["fetch_native_sec"] = time.perf_counter() - t0
        geometry.empty_measurements(rows, layout["blocks_hw"])
        t0 = time.perf_counter()
        mage_grey = frames_step.mage_greys_checked(rows, self.frames, native, layout["grid_hw"])
        self.timing["align_check_sec"] = time.perf_counter() - t0

        # Steps 2-3: homography to the keyframe, in view and D per block
        t0 = time.perf_counter()
        geometry.measure_groups(rows, self.groups, native, mage_grey, native_hw, layout)
        self.timing["geometry_sec"] = time.perf_counter() - t0

        # Step 4: the video's cutoff and the demotion mask
        d_eligible = cutoff.mark_eligible(rows, layout["blocks_hw"])
        t0 = time.perf_counter()
        self.decision = cutoff.demote(rows, d_eligible, self.s)
        self.timing["otsu_sec"] = time.perf_counter() - t0

        selection.empty_selection(rows, layout["blocks_hw"])
        self.mage_grey, self.layout, self.native_hw = mage_grey, layout, native_hw  # for EpiPEN's Step 3
        self.rows = rows
        self.row_of = {(r["group"], r["frame_id"]): r for r in rows}
        self.grid = layout["blocks_hw"]
        self.video_info = {"video": self.video, "native_hw": list(native_hw), "grid_hw": list(layout["grid_hw"]),
                           "patch": self.patch, "block_px": layout["block_px"], "blocks_hw": list(self.grid),
                           "n_groups": len(specs), "n_groups_processed": len(processed)}
        self.timing["on_groups_total_sec"] = time.perf_counter() - t_start

    def selector(self, inner, signature, args, kwargs):
        """Step 5, once per group: Mage's selector on the demoted scores, plus the replayed baseline."""
        ba = signature.bind(*args, **kwargs)
        a = ba.arguments
        gi = int(a["group_idx"])
        if self.rows is None or gi not in self.groups:
            raise RuntimeError(f"homography: selector called for group {gi}, which was not measured")
        g = self.groups[gi]
        ids, good_in, given = selection.check_call(gi, g, a)
        original = [np.asarray(b, np.float32).reshape(-1) for b in given]
        cand = [p for p, gd in enumerate(good_in) if gd and p != g["key_pos"]]
        masks = {p: self.row_of[(gi, ids[p])]["demoted"].reshape(-1) for p in cand}
        used, top, offset, n_dem = selection.demoted_scores(original, cand, masks, self.s["mode"])

        # Mage's selector swaps a bad first frame with the first good one, in place, in every list it is given. The
        # pipeline's own block-score list is not passed through (ours is), so swap it the same way afterwards: the
        # score dump that wraps this reads it after the call.
        swap = None if good_in[0] else next((p for p in range(1, len(good_in)) if good_in[p]), None)
        ba.arguments["group_block_scores"] = [u.reshape(np.asarray(b).shape) for u, b in zip(used, given)]
        result = inner(*ba.args, **ba.kwargs)
        if swap is not None:
            given[0], given[swap] = given[swap], given[0]
        meta, keep = result[0], np.asarray(result[1])
        post_ids = [int(x) for x in meta["frame_ids"]]
        if g["keyframe"] is not None and post_ids[0] != g["keyframe"]:
            raise RuntimeError(f"homography: group {gi}: Mage's keyframe {post_ids[0]} is not {g['keyframe']}")

        post_good = [bool(x) for x in a["good_mask"]]  # swapped in place by the selector
        by_id = {ids[p]: original[p] for p in range(len(ids))}
        picks, budget = selection.baseline_picks(post_ids, post_good, by_id, keep.shape, a["images_per_group"],
                                                 self.grid[0] * self.grid[1])
        any_b = selection.selected_blocks(gi, keep, len(post_ids), self.grid)
        selection.record_group(self.row_of, gi, post_ids, ids, by_id, used, any_b, picks, self.grid)
        g.update(n_candidates=len(cand), top_candidate_score=top, demotion_offset=offset, n_demoted=n_dem,
                 block_budget=budget)
        self.selector_calls += 1
        return result

    def finish(self, out_dir: str):
        """Step 6: final checks, then epipen_homography.{json,npz} into the build folder."""
        if self.rows is None:
            raise RuntimeError("homography: the groups were never measured")
        if self.selector_calls != len(self.groups):
            raise RuntimeError(f"homography: selector ran for {self.selector_calls} of {len(self.groups)} groups")
        output.check_rows(self.rows)
        video_counts = output.counts(self.rows, self.s["mode"])
        video_summary = output.summary(self.s, self.video_info, self.decision, video_counts, self.rows, self.groups,
                                       self.timing)
        output.write(out_dir, self.rows, self.s, video_summary)


_STATE = None


def install(P, settings: dict, video: str, patch: int, state_cls=Demotion, normalize=normalize_settings) -> Demotion:
    """Wrap Mage's pipeline module P (codec_selector.core.pipeline). Call before codec_logging wraps the selector,
    so the score dump wraps this and records Mage's original scores. EpiPEN passes its own state class (Step 2, then
    Step 3) and settings normalizer."""
    global _STATE
    # Runs on reader-fixed builds (the method's main runs) and on the released reader (comparison with Mage as
    # released; on_groups then reads Mage's whole sampled list so its native frames carry Mage's copies).
    state = state_cls(normalize(settings), video, patch)

    prepare = P.prepare_frames

    @functools.wraps(prepare)
    def prepare_frames(*a, **k):
        out = prepare(*a, **k)
        state.on_prepare(out)
        return out

    groups = P.build_readiness_groups

    @functools.wraps(groups)
    def build_readiness_groups(*a, **k):
        specs = groups(*a, **k)
        frame_ids = inspect.signature(groups).bind(*a, **k).arguments["frame_ids"]
        state.on_groups(frame_ids, specs, P.probe_video)
        return specs

    def build_fixed_groups(*a, **k):
        raise RuntimeError("homography: only Mage's readiness grouping is supported")

    selector = P.process_group_topk_2x2
    sig = inspect.signature(selector)

    # functools.wraps: codec_logging's score dump reads the selector's argument names through this wrapper.
    @functools.wraps(selector)
    def process_group_topk_2x2(*a, **k):
        return state.selector(selector, sig, a, k)

    P.prepare_frames = prepare_frames
    P.build_readiness_groups = build_readiness_groups
    P.build_fixed_groups = build_fixed_groups
    P.process_group_topk_2x2 = process_group_topk_2x2
    _STATE = state
    return state
