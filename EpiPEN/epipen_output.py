"""EpiPEN Step 3, output: epipen_epipolar.{json,npz} next to Step 2's files in the build folder.

Step 2's epipen_homography.{json,npz} are written by Step 2's own code, with `demoted` = Step 2 OR Step 3 (what
Mage's selection used). These two files hold Step 3's log:

  epipen_epipolar.npz  (one row per frame, in the order of epipen_homography.npz)
    group, frame_id                 as in epipen_homography.npz
    e_status                        index into epipen_settings.STATUS
    F_native, F_grid                (3, 3), NaN when not fitted
    n_f_inliers, n_parallax         F-inliers; parallax matches (F-inliers that are H-outliers)
    search_R                        search range, Mage grid px (fixed; NaN when not searched)
    parallax_p95                    95th percentile of |shift| of the parallax matches (logged only), grid px
    epipole                         the frame's epipole (homogeneous, Mage grid), NaN when not fitted
    e_start (nby, nbx, 2)           start s of each searched block's line search (grid px)
    e_best_t, e_d_t0, e_min_d       best shift, D at t = 0 (at s), min D over the search
    e_n_pos                         positions searched (0: not searched, or no position inside the keyframe)
    step2_demoted, step3_demoted    the two demotion masks; Step 2's npz `demoted` is their OR
    settings                        canonical settings json (as Step 2's npz)

  epipen_epipolar.json: settings, tag, counts, the distribution of search ranges, timing.
"""

import json
from pathlib import Path

import numpy as np

from epipen_settings import EPI_JSON_FILE, EPI_NPZ_FILE, STATUS, settings_json, settings_tag


def summary(s: dict, rows: list, timing: dict, video_fallback) -> dict:
    searched = [r for r in rows if r["e_status"] == "ok"]
    P95 = np.array([r["parallax_p95"] for r in searched], np.float64)
    P95 = P95[np.isfinite(P95)]
    tot = lambda key: int(sum(int(np.asarray(r[key]).sum()) for r in rows))  # noqa: E731
    n_pos = np.concatenate([r["e_n_pos"][r["e_n_pos"] > 0] for r in rows]) if rows else np.zeros(0)
    return {
        "tag": settings_tag(s), "settings": s,
        "step2_fallback": video_fallback,
        "counts": {
            "frames": len(rows), "frames_searched": len(searched),
            "status": {st: sum(r["e_status"] == st for r in rows) for st in STATUS},
            "blocks_searched": int(n_pos.size),
            "step2_demoted": tot("step2_demoted"), "step3_demoted": tot("step3_demoted"),
            "demoted": tot("demoted"),
            "frames_without_parallax_matches": sum(r["n_parallax"] == 0 for r in searched),
        },
        "search_R_px": s["step3"]["search_range_px"],
        "parallax_p95_px": ({q: round(float(np.percentile(P95, q)), 2) for q in (0, 25, 50, 75, 95, 100)}
                            if P95.size else None),
        "positions_per_block": ({q: int(np.percentile(n_pos, q)) for q in (0, 50, 95, 100)} if n_pos.size else None),
        "timing_sec": {k: round(v, 3) for k, v in timing.items()},
    }


def write(out_dir: str, rows: list, s: dict, video_summary: dict):
    stack = lambda key, dt=None: np.stack([np.asarray(r[key], dt) for r in rows])  # noqa: E731
    out = Path(out_dir)
    np.savez_compressed(
        out / EPI_NPZ_FILE,
        group=np.asarray([r["group"] for r in rows], np.int16),
        frame_id=np.asarray([r["frame_id"] for r in rows], np.int32),
        e_status=np.asarray([STATUS.index(r["e_status"]) for r in rows], np.int8),
        F_native=stack("F_native", np.float64), F_grid=stack("F_grid", np.float64),
        n_f_inliers=np.asarray([r["n_f_inliers"] for r in rows], np.int32),
        n_parallax=np.asarray([r["n_parallax"] for r in rows], np.int32),
        search_R=np.asarray([r["search_R"] for r in rows], np.float32),
        parallax_p95=np.asarray([r["parallax_p95"] for r in rows], np.float32),
        epipole=stack("epipole", np.float64),
        e_start=stack("e_start", np.float32), e_best_t=stack("e_best_t", np.float32),
        e_d_t0=stack("e_d_t0", np.float32), e_min_d=stack("e_min_d", np.float32),
        e_n_pos=stack("e_n_pos", np.int16),
        step2_demoted=stack("step2_demoted", bool), step3_demoted=stack("step3_demoted", bool),
        settings=np.asarray(settings_json(s)),
    )
    (out / EPI_JSON_FILE).write_text(json.dumps(video_summary, indent=1, default=_jsonable))


def _jsonable(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))
