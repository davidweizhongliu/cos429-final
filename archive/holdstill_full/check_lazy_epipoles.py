#!/usr/bin/env python
"""Step 3: eager vs lazy epipole fitting on the development videos (relaxed chains, motion_reference="epipolar").

Eager: every frame's epipole is fitted up front (epipolar.fit_video; timed fresh here, not read from the cache).
Lazy: the motion check first uses Step 2's homography alone; only (patch, source) pairs that passed coverage and the
photometric checks and then fail as moved_independently (with enough known steps) are re-checked, at their bad steps,
and only those frames' epipoles are fitted (epipolar.LazyEpipoles, shared across the tcs of a video).

Checks, per picked patch: identical decision (redundant / dropped block) and identical failure reasons.
Reports: frames fitted, fit seconds and total Step 3 seconds per video, eager vs lazy.

Usage:  python holdstill/check_lazy_epipoles.py --workers 16
Output: results/epipolar/_checks/lazy_vs_eager.json
"""

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "holdstill"))
import config  # noqa: E402
import epipolar as ep  # noqa: E402
import redundancy as rd  # noqa: E402

DEV = REPO / "holdstill" / "splits" / "dev_videos.txt"
OUT = REPO / "results" / "epipolar" / "_checks"


def run_video(job):
    video, tcs = job
    cv2.setNumThreads(1)
    rec, mv, frames = rd.load_inputs(video, tcs)
    base = dataclasses.replace(config.REDUNDANCY, chain_mode="relaxed", motion_reference="epipolar")
    eager_cfg = dataclasses.replace(base, epipole_fit="eager")
    lazy_cfg = dataclasses.replace(base, epipole_fit="lazy")

    t0 = time.perf_counter()
    eager_ep = ep.fit_video(mv, rec)
    eager_fit = time.perf_counter() - t0
    n_frames = len(rec["H"])
    fittable = int(sum(np.all(np.isfinite(rec["H"][t])) for t in range(1, n_frames)))
    lazy_ep = ep.LazyEpipoles(mv, rec)

    out = {"video": video, "n_frames": n_frames, "fittable_frames": fittable,
           "eager_fit_sec": eager_fit, "eager_valid_frames": int(eager_ep["valid"].sum()), "tcs": {}}
    for tc in tcs:
        res = {}
        for name, cfg, eps in (("eager", eager_cfg, eager_ep), ("lazy", lazy_cfg, lazy_ep)):
            fit0 = lazy_ep.seconds
            t1 = time.perf_counter()
            rows, grid, prof = rd.run_selection(video, tc, rec, mv, frames, cfg, epipoles=eps)
            sec = time.perf_counter() - t1
            nk = [r for r in rows if not r["is_keyframe"]]
            res[name] = {
                "rows": nk, "sec": sec, "motion_sec": prof.sec.get("motion", 0.0),
                "epipolar_sec": prof.sec.get("epipolar", 0.0),
                "lazy_fit_sec": lazy_ep.seconds - fit0 if name == "lazy" else 0.0,
            }
        a, b = res["eager"]["rows"], res["lazy"]["rows"]
        n_p = diff_red = diff_drop = diff_reason = 0
        for ra, rb in zip(a, b):
            assert ra["frame"] == rb["frame"]
            n_p += len(ra["redundant"])
            diff_red += int((ra["redundant"] != rb["redundant"]).sum())
            diff_drop += int((ra["dropped"] != rb["dropped"]).sum())
            fa = np.stack([ra["fail"][k] for k in rd.REASONS])
            fb = np.stack([rb["fail"][k] for k in rd.REASONS])
            diff_reason += int((fa != fb).any(0).sum())
        out["tcs"][tc] = {
            "patches": n_p, "diff_redundant": diff_red, "diff_dropped": diff_drop, "diff_first_reason": diff_reason,
            "dropped_units": int(sum(r["n_dropped_units"] for r in a)),
            "eager_sec": res["eager"]["sec"], "lazy_sec": res["lazy"]["sec"],
            "eager_motion_sec": res["eager"]["motion_sec"], "lazy_motion_sec": res["lazy"]["motion_sec"],
            "lazy_fit_sec": res["lazy"]["lazy_fit_sec"], "lazy_fitted_after": lazy_ep.n_fitted,
        }
    out["lazy_fitted_frames"] = lazy_ep.n_fitted
    out["lazy_fit_sec"] = lazy_ep.seconds
    out["lazy_valid_frames"] = int(sum(lazy_ep.valid.values()))
    # the lazily fitted epipoles must equal the eager ones
    out["lazy_epipole_mismatch"] = int(sum(
        1 for t, e in lazy_ep.E.items()
        if lazy_ep.valid[t] != bool(eager_ep["valid"][t])
        or (lazy_ep.valid[t] and not np.allclose(e, eager_ep["E"][t], equal_nan=True))))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos-file", default=str(DEV))
    p.add_argument("--tcs", default="32,16,8")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    videos = Path(args.videos_file).read_text().split()
    dev = set(DEV.read_text().split())
    if not set(videos) <= dev:
        sys.exit("development videos only")
    tcs = [int(x) for x in args.tcs.split(",")]
    t0 = time.time()
    jobs = [(v, tcs) for v in videos]
    if args.workers > 1:
        from multiprocessing import Pool
        with Pool(args.workers) as pool:
            results = pool.map(run_video, jobs, chunksize=1)
    else:
        results = [run_video(j) for j in jobs]

    def med(x):
        return float(np.median(x))

    rep = {"n_videos": len(results), "tcs": tcs, "wall_seconds": round(time.time() - t0, 1),
           "epipolar_config": config.EPIPOLAR.to_dict(),
           "fitting": {
               "eager_fit_sec_median": med([r["eager_fit_sec"] for r in results]),
               "eager_fit_sec_total": float(sum(r["eager_fit_sec"] for r in results)),
               "eager_ms_per_frame": 1e3 * sum(r["eager_fit_sec"] for r in results)
               / max(sum(r["fittable_frames"] for r in results), 1),
               "lazy_fit_sec_median": med([r["lazy_fit_sec"] for r in results]),
               "lazy_fit_sec_total": float(sum(r["lazy_fit_sec"] for r in results)),
               "fittable_frames": int(sum(r["fittable_frames"] for r in results)),
               "lazy_fitted_frames": int(sum(r["lazy_fitted_frames"] for r in results)),
               "lazy_fitted_share": sum(r["lazy_fitted_frames"] for r in results)
               / max(sum(r["fittable_frames"] for r in results), 1),
               "lazy_fitted_frames_median": med([r["lazy_fitted_frames"] for r in results]),
               "eager_valid_frames": int(sum(r["eager_valid_frames"] for r in results)),
               "lazy_valid_frames": int(sum(r["lazy_valid_frames"] for r in results)),
               "lazy_epipole_mismatch": int(sum(r["lazy_epipole_mismatch"] for r in results)),
           }, "per_tc": {}}
    for tc in tcs:
        rs = [r["tcs"][tc] for r in results]
        rep["per_tc"][tc] = {
            **{k: int(sum(x[k] for x in rs)) for k in ("patches", "diff_redundant", "diff_dropped",
                                                        "diff_first_reason", "dropped_units")},
            "eager_selection_sec_median": med([x["eager_sec"] for x in rs]),
            "lazy_selection_sec_median": med([x["lazy_sec"] for x in rs]),
            "eager_motion_sec_median": med([x["eager_motion_sec"] for x in rs]),
            "lazy_motion_sec_median": med([x["lazy_motion_sec"] for x in rs]),
            "lazy_fit_sec_median": med([x["lazy_fit_sec"] for x in rs]),
        }
    rep["per_video"] = [{k: v for k, v in r.items() if k != "tcs"} for r in results]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lazy_vs_eager.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps({k: v for k, v in rep.items() if k != "per_video"}, indent=1, default=float))


if __name__ == "__main__":
    main()
