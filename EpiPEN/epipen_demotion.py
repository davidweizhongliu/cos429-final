#!/usr/bin/env python
"""EpiPEN: Step 2 (homography demotion) + Step 3 (epipolar line search) inside Mage's hevc build. This file ties
the steps together; Step 2 is <repo>/homography/ unchanged, Step 3 is in the modules next to this one.

Specification: DESIGN.md, Plan "Step 3" and the Decisions of 2026-12-13. Reader-fixed builds only.

  step  module                    what it does
  -     epipen_settings.py        mode "epipen", frozen settings (hyperparameters.yaml), cache tag
  1-4   <repo>/homography/        Step 2: groups, SIFT matches and H per frame, D, the video's cutoff, Step 2's
                                  demotion mask
  5     epipen_geometry.py        Step 3 per frame: F from the same matches (MAGSAC++), search along each remaining
                                  eligible block's epipolar line over a fixed range (step3.search_range_px)
  6     (here)                    demoted = Step 2 OR Step 3 (Step 3: min D over the search at or below Step 2's
                                  cutoff for the video)
  7     homography_selection.py   Step 2's code: demoted scores into Mage's top-k, the replayed baseline picks
  8     homography_output.py,     Step 2's files (demoted = the OR) and Step 3's log (epipen_epipolar.*)
        epipen_output.py

Runs in the codec build subprocess like Step 2 (codec_logging.py dispatches on the settings' mode). Fallbacks are
definitions, not trust checks: a frame without a Step 2 result, or whose F cannot be fitted, keeps its Step 2
result; a video where Step 2 fell back (no cutoff) gets no Step 3 demotions either.
"""

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "homography"))  # Step 2: <repo>/homography/

import homography_cutoff as cutoff  # noqa: E402
import homography_demotion as hd  # noqa: E402
import homography_geometry as g2  # noqa: E402

import epipen_geometry as geo  # noqa: E402
import epipen_output as output  # noqa: E402
# Re-exported for codec_logging.py and the evaluation scripts (the same names homography_demotion offers).
from epipen_settings import (CACHE_DIR, EPI_JSON_FILE, EPI_NPZ_FILE, FROZEN_EPIPEN, JSON_FILE, MODE,  # noqa: F401,E402
                             NPZ_FILE, STATUS, VERSION, normalize_settings, settings_json, settings_tag)
from homography_settings import READER_FIX_ENV  # noqa: F401,E402


def empty_step3(r: dict, blocks_hw):
    """A row's Step 3 fields, set to "not searched"; step2_demoted is Step 2's mask as Step 2 left it."""
    nby, nbx = blocks_hw
    r.update(e_status="not_searched", F_native=np.full((3, 3), np.nan), F_grid=np.full((3, 3), np.nan),
             n_f_inliers=0, n_parallax=0, search_R=np.nan, parallax_p95=np.nan, epipole=np.full(3, np.nan),
             e_start=np.full((nby, nbx, 2), np.nan, np.float32), e_best_t=np.full((nby, nbx), np.nan, np.float32),
             e_d_t0=np.full((nby, nbx), np.nan, np.float32), e_min_d=np.full((nby, nbx), np.nan, np.float32),
             e_n_pos=np.zeros((nby, nbx), np.int16), step2_demoted=r["demoted"].copy(),
             step3_demoted=np.zeros((nby, nbx), bool))


def step3_frame(r: dict, m: dict, key_grey, frame_grey, A, threshold: float, s: dict, layout: dict):
    """Step 3 for one frame with a Step 2 result: fit F, search range, line search, Step 3's demotion mask."""
    st = s["step3"]
    F, f_inl, status = geo.fit_fundamental(m["pts_key"], m["pts_frame"], st["fundamental"])
    r["n_f_inliers"] = int(f_inl.sum())
    if status != "ok":
        r["e_status"] = status
        return
    F_grid = geo.f_to_grid(F, A)
    Hinv = np.linalg.inv(r["H_grid"])
    xk = (geo.homog(m["pts_key"]) @ A.T)[:, :2]
    xf = (geo.homog(m["pts_frame"]) @ A.T)[:, :2]
    parallax = f_inl & ~m["h_inliers"]
    shifts = geo.parallax_shifts(F_grid, Hinv, xk, xf, parallax)
    R = float(st["search_range_px"])
    e = geo.frame_epipole(F_grid)
    skip = geo.epipole_block(e, layout["blocks_hw"], layout["block_px"])
    cand = r["eligible"] & ~r["step2_demoted"]
    res = geo.search_frame(frame_grey, key_grey, F_grid, Hinv, cand, R, layout, st, skip)
    with np.errstate(invalid="ignore"):
        step3 = cand & np.isfinite(res["min_d"]) & (cutoff.transform(res["min_d"], s["transform"]) <= threshold)
    r.update(e_status="ok", F_native=F, F_grid=F_grid, n_parallax=int(parallax.sum()), search_R=R, epipole=e,
             parallax_p95=float(np.percentile(np.abs(shifts), 95)) if shifts.size else np.nan,
             e_start=res["start"], e_best_t=res["best_t"], e_d_t0=res["d_t0"], e_min_d=res["min_d"],
             e_n_pos=res["n_pos"], step3_demoted=step3)
    r["demoted"] = r["step2_demoted"] | step3


class EpiPENDemotion(hd.Demotion):
    """Step 2's state (homography_demotion.Demotion) plus Step 3, run once the Step 2 masks exist."""

    def on_groups(self, frame_ids, specs, probe_video):
        super().on_groups(frame_ids, specs, probe_video)  # Step 2, steps 1-4: Step 2's `demoted` masks
        t0 = time.perf_counter()
        blocks_hw = self.layout["blocks_hw"]
        A = g2.scale_matrix(self.native_hw, self.layout["grid_hw"])
        threshold = self.decision["threshold"] if self.decision.get("fallback") is None else None
        for r in self.rows:
            empty_step3(r, blocks_hw)
            m = r.pop("_match", None)
            if threshold is None or r["status"] != "ok" or m is None:
                continue
            key = self.groups[r["group"]]["keyframe"]
            step3_frame(r, m, self.mage_grey[key], self.mage_grey[r["frame_id"]], A, threshold, self.s, self.layout)
        self.timing["epipolar_sec"] = time.perf_counter() - t0
        self.timing["on_groups_total_sec"] += self.timing["epipolar_sec"]

    def finish(self, out_dir: str):
        for r in self.rows:
            if not np.array_equal(r["demoted"], r["step2_demoted"] | r["step3_demoted"]):
                raise RuntimeError(f"EpiPEN: frame {r['frame_id']}: demoted is not Step 2 OR Step 3")
            if r["step3_demoted"].any() and (r["is_keyframe"] or (r["step3_demoted"] & ~r["eligible"]).any()):
                raise RuntimeError(f"EpiPEN: frame {r['frame_id']}: Step 3 demoted an ineligible block")
        super().finish(out_dir)  # Step 2's checks and files (demoted = the OR)
        fallback = self.decision.get("fallback")
        output.write(out_dir, self.rows, self.s, output.summary(self.s, self.rows, self.timing, fallback))


def install(P, settings: dict, video: str, patch: int) -> EpiPENDemotion:
    """Wrap Mage's pipeline module P exactly as Step 2 does, with EpiPEN's state."""
    return hd.install(P, settings, video, patch, state_cls=EpiPENDemotion, normalize=normalize_settings)
