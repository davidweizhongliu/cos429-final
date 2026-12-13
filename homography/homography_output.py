"""Homography demotion, step 6: final checks, and the two files written into the build folder (Mage publishes them
with the cache entry).

  epipen_homography.json   settings and versions; per video: native and grid size, Otsu result(s), decision,
                           counts, timing; per group: keyframe, candidates, demotion offset, selection changes.
  epipen_homography.npz    one row per frame of every processed group, in pipeline order (before Mage's swap of a
                           bad first frame), joined to the score dump by frame_id:
      group, position, frame_id                  int16, int16, int32
      is_keyframe, good                          bool (good = Mage's frame_is_bad check, as the selector uses)
      status                                     int8, index into status_names
      n_kp_keyframe, n_kp, n_matches, n_inliers  int32 (SIFT keypoints, ratio-test matches, MAGSAC++ inliers)
      H_native, H_grid                           float64 (3, 3), keyframe -> frame; NaN without a homography
      align_diff                                 float32, mean |grey| between our native frame shrunk to Mage's size
                                                 and Mage's frame (frame-numbering guard); NaN if not fetched
      in_view, eligible, demoted                 bool (n, nby, nbx)
      D                                          float32 (n, nby, nbx), NaN where not in view or not computed
      score_original, score_used                 float32 (n, nby, nbx): Mage's block scores, and what it ranked
      baseline_selected, selected                bool (n, nby, nbx): top-k on the original scores, actual picks
"""

import json
from pathlib import Path

import cv2
import numpy as np

from homography_settings import JSON_FILE, NPZ_FILE, STATUS, VERSION, settings_json, settings_tag


def check_rows(rows: list):
    """Invariants over the whole video: no keyframe block demoted, no score changed outside the demotion mask."""
    for r in rows:
        if r["is_keyframe"] and r["demoted"].any():
            raise RuntimeError("homography: a keyframe block was demoted")
        changed = r["score_used"] != r["score_original"]
        if np.any(changed & ~r["demoted"]):
            raise RuntimeError(f"homography: frame {r['frame_id']}: a score changed outside the demotion mask")


def counts(rows: list, mode: str) -> dict:
    """Per-video counts over the candidate frames (good non-keyframes). Refuses a measure build that changed
    Mage's selection."""
    cand = [r for r in rows if not r["is_keyframe"] and r["good"]]
    tot = lambda key: int(sum(int(r[key].sum()) for r in cand))  # noqa: E731
    removed = sum(int((r["baseline_selected"] & ~r["selected"]).sum()) for r in cand)
    added = sum(int((r["selected"] & ~r["baseline_selected"]).sum()) for r in cand)
    still = sum(int((r["selected"] & r["demoted"]).sum()) for r in cand)
    status_counts = {s: sum(r["status"] == s for r in rows) for s in STATUS}
    if mode == "measure" and (removed or added):
        raise RuntimeError("homography: measure mode changed Mage's selection")
    return {"frames": len(rows), "candidate_frames": len(cand), "status": status_counts,
            "in_view_blocks": tot("in_view"), "eligible_blocks": tot("eligible"),
            "demoted_blocks": tot("demoted"), "baseline_selected_blocks": tot("baseline_selected"),
            "selected_blocks": tot("selected"), "removed_from_baseline": removed,
            "replacements": added, "demoted_still_selected": still}


def summary(s: dict, video_info: dict, decision: dict, video_counts: dict, rows: list, groups: dict,
            timing: dict) -> dict:
    import skimage

    return {
        "settings": s, "tag": settings_tag(s),
        "versions": {"opencv": cv2.__version__, "numpy": np.__version__, "skimage": skimage.__version__,
                     "homography_demotion": VERSION},
        **video_info,
        "decision": decision,
        "counts": video_counts,
        "align_diff_max": float(np.nanmax([r["align_diff"] for r in rows])) if rows else None,
        "groups": [{k: v for k, v in g.items() if k not in ("good",)} for g in groups.values()],
        "timing_sec": {k: round(v, 3) for k, v in timing.items()},
    }


def write(out_dir: str, rows: list, s: dict, video_summary: dict):
    stack = lambda key, dt=None: np.stack([np.asarray(r[key], dt) for r in rows])  # noqa: E731
    np.savez_compressed(
        Path(out_dir) / NPZ_FILE,
        group=np.asarray([r["group"] for r in rows], np.int16),
        position=np.asarray([r["position"] for r in rows], np.int16),
        frame_id=np.asarray([r["frame_id"] for r in rows], np.int32),
        is_keyframe=np.asarray([r["is_keyframe"] for r in rows], bool),
        good=np.asarray([r["good"] for r in rows], bool),
        status=np.asarray([STATUS.index(r["status"]) for r in rows], np.int8),
        status_names=np.asarray(STATUS),
        n_kp_keyframe=np.asarray([r["n_kp_keyframe"] for r in rows], np.int32),
        n_kp=np.asarray([r["n_kp"] for r in rows], np.int32),
        n_matches=np.asarray([r["n_matches"] for r in rows], np.int32),
        n_inliers=np.asarray([r["n_inliers"] for r in rows], np.int32),
        H_native=stack("H_native", np.float64), H_grid=stack("H_grid", np.float64),
        align_diff=np.asarray([r["align_diff"] for r in rows], np.float32),
        in_view=stack("in_view", bool), eligible=stack("eligible", bool), demoted=stack("demoted", bool),
        D=stack("D", np.float32),
        score_original=stack("score_original", np.float32), score_used=stack("score_used", np.float32),
        baseline_selected=stack("baseline_selected", bool), selected=stack("selected", bool),
        settings=np.asarray(settings_json(s)),
    )
    (Path(out_dir) / JSON_FILE).write_text(json.dumps(video_summary, indent=2, default=_jsonable) + "\n")


def _jsonable(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))
