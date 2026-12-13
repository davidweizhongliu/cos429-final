#!/usr/bin/env python
"""The partner's Step 2 and Step 3 (his code, his frozen settings) with codec geometry instead of SIFT + MAGSAC++.

His pipeline needs, per in-between frame, a homography keyframe -> frame and, for Step 3, point correspondences
between the two (F is fitted on them with MAGSAC++; the H-inliers mark which are not parallax). Here:
  - homography: our codec-vector homographies chained from the keyframe to the frame (homography.chain_homographies,
    relaxed: untrusted steps allowed, a missing or degenerate step refuses the frame);
  - correspondences: a grid of frame points (every 16 native px) tracked back to the keyframe along the codec vectors
    (redundancy.MotionResiduals.track_back, the median vector of the 3x3 cells around a point at every step); a point
    whose track lost its vectors is dropped. H-inliers: reprojection error under the chained H <= his 3 px.
  (CODEC_H_SOURCE=tracks, the default: the homography is instead his MAGSAC++ fit on those codec tracks.)
Result on dev (2026-12-13, one video, tc32): neither works over Mage's keyframe gaps (up to ~400 frames): chained
homographies drift until refused on 77% of frames; codec tracks are lost (fewer than his minimum matches) on 92%.
Everything after that is his code unchanged: in-view test, D per block, per-video Otsu cutoff and fallbacks, Step 3
F fit and +-32 px line search. His SIFT version runs in the same pass for a paired comparison.

Offline, development videos only; no model, no accuracy.

    python holdstill/codec_partner.py --workers 16
Outputs: results/redundancy/_checks/codec_partner.json
"""
import argparse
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
import compare_partner as cp  # noqa: E402
import homography as hg  # noqa: E402
import redundancy as rd  # noqa: E402

GRID_STEP = 32  # native px between tracked points
H_SOURCE = os.environ.get("CODEC_H_SOURCE", "tracks")  # "tracks": MAGSAC++ on codec tracks; "chain": chained H
H_INLIER_PX = 3.0  # his MAGSAC++ homography threshold (homography_settings FIXED)


def make_rows(groups):
    gdict, rows = {}, []
    for gi, g in enumerate(groups):
        gdict[gi] = {"group": gi, "frame_ids": list(g.frame_ids), "good": [True] * len(g.frame_ids), "key_pos": 0,
                     "keyframe": g.frame_ids[0]}
        for p_, fid in enumerate(g.frame_ids):
            rows.append({"group": gi, "position": p_, "frame_id": fid, "frame_index": None, "is_keyframe": p_ == 0,
                         "good": True, "status": "keyframe" if p_ == 0 else "ok"})
    return gdict, rows


def measure_codec(P, rows, gdict, rec, motion, mage_grey, native_hw, layout, prof):
    """His measure_frame, with the codec chain as H and codec tracks as the matches."""
    Hh, W = native_hw
    xs, ys = np.meshgrid(np.arange(GRID_STEP / 2, W, GRID_STEP), np.arange(GRID_STEP / 2, Hh, GRID_STEP))
    grid_pts = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)
    grid_hw, bp = layout["grid_hw"], layout["block_px"]
    for r in rows:
        if r["is_keyframe"] or r["status"] != "ok":
            continue
        key = gdict[r["group"]]["keyframe"]
        f = r["frame_id"]
        t0 = time.perf_counter()
        tr = motion.track_back(f, key, grid_pts, 0.5)[key]
        prof["track"] += time.perf_counter() - t0
        ok = np.isfinite(tr).all(1) & (tr[:, 0] >= 0) & (tr[:, 0] < W) & (tr[:, 1] >= 0) & (tr[:, 1] < Hh)
        pts_key, pts_frame = tr[ok], grid_pts[ok]
        t0 = time.perf_counter()
        if H_SOURCE == "chain":
            ch = hg.chain_homographies(rec, key, f, require_trusted=False)
            if not ch.ok:
                r["status"] = f"chain_{ch.reason}"
                prof["chain"] += time.perf_counter() - t0
                continue
            Hm = ch.M
            err = np.linalg.norm(hg.apply_homography(Hm, pts_key) - pts_frame, axis=1) if len(pts_key) else \
                np.zeros(0)
            inl = err <= H_INLIER_PX
        else:  # "tracks": his MAGSAC++ homography on the codec-tracked correspondences
            Hm, inl, status = P.g2.fit_homography(pts_key.astype(np.float32), pts_frame.astype(np.float32))
            if status != "ok":
                r["status"] = f"tracks_{status}"
                prof["chain"] += time.perf_counter() - t0
                continue
        prof["chain"] += time.perf_counter() - t0
        r["n_matches"], r["n_inliers"] = len(pts_key), int(inl.sum())
        r["_match"] = {"pts_key": pts_key, "pts_frame": pts_frame, "h_inliers": inl}
        ch = type("C", (), {"M": Hm})
        t0 = time.perf_counter()
        # sign/scale normalisation as his to_grid, on the frame grid points (real points of the frame)
        H_grid, Hinv_grid, status = P.g2.to_grid(ch.M, native_hw, grid_hw, grid_pts)
        if status != "ok":
            r["status"] = status
            prof["measure"] += time.perf_counter() - t0
            continue
        r["H_native"], r["H_grid"] = ch.M, H_grid
        r["in_view"] = P.g2.in_view_blocks(Hinv_grid, grid_hw, bp)
        warped = P.g2.warp_keyframe(mage_grey[key], H_grid, grid_hw)
        D = P.g2.block_d(mage_grey[f], warped, bp).astype(np.float32)
        r["D"] = np.where(r["in_view"], D, np.nan).astype(np.float32)
        prof["measure"] += time.perf_counter() - t0


def decide(P, rows, gdict, mage_grey, native_hw, layout, blocks_hw, prof):
    """His Step 2 decision and Step 3 on measured rows; returns the Step 2 decision dict."""
    t0 = time.perf_counter()
    d_elig = P.hc.mark_eligible(rows, blocks_hw)
    decision = P.hc.demote(rows, d_elig, P.hs.normalize_settings(P.hs.FROZEN_DEMOTE))
    prof["decide"] += time.perf_counter() - t0
    thr = decision["threshold"] if decision.get("fallback") is None else None
    s3 = P.es.normalize_settings(P.es.FROZEN_EPIPEN)
    A = P.g2.scale_matrix(native_hw, layout["grid_hw"])
    t0 = time.perf_counter()
    for r in rows:
        P.ed.empty_step3(r, blocks_hw)
        m = r.pop("_match", None)
        if thr is None or r["status"] != "ok" or m is None:
            continue
        P.ed.step3_frame(r, m, mage_grey[gdict[r["group"]]["keyframe"]], mage_grey[r["frame_id"]], A, thr, s3,
                         layout)
    prof["step3"] += time.perf_counter() - t0
    return decision


def picked_sets(rows, groups, gdict, blocks_hw):
    by = {(r["group"], r["frame_id"]): r for r in rows}
    s2, s3, picked, status = set(), set(), 0, []
    for gi, g in enumerate(groups):
        for i, fid in enumerate(g.frame_ids[1:], 1):
            r = by[(gi, fid)]
            status.append(r["status"])
            pk = g.selected[i][::2, ::2][:blocks_hw[0], :blocks_hw[1]]
            picked += int(pk.sum())
            for a, b in zip(*np.nonzero(pk & r["step2_demoted"])):
                s2.add((int(fid), int(a), int(b)))
            for a, b in zip(*np.nonzero(pk & (r["step2_demoted"] | r["step3_demoted"]))):
                s3.add((int(fid), int(a), int(b)))
    return s2, s3, picked, status


def run_video(job):
    video, tcs, root = job
    cv2.setNumThreads(1)
    P = cp.import_partner(Path(root))
    rec, mv, frames = rd.load_inputs(video, tcs)
    W, Hh = int(rec["width"]), int(rec["height"])
    native = {f: cv2.cvtColor(im, cv2.COLOR_YCrCb2BGR) for f, im in frames.items()}
    motion = rd.MotionResiduals(mv, rec, "homography")
    out = {"video": video, "tcs": {}}
    for tc in tcs:
        groups = rd.load_mage_selection(video, tc, len(rec["H"]), W, Hh)
        hb, wb = groups[0].selected.shape[1:]
        layout = {"grid_hw": (16 * hb, 16 * wb), "block_px": 32, "blocks_hw": (hb // 2, wb // 2)}
        blocks_hw = layout["blocks_hw"]
        mage_grey = {f: P.g2.grey(cv2.resize(native[f], (16 * wb, 16 * hb), interpolation=cv2.INTER_AREA))
                     for f in {f for g in groups for f in g.frame_ids}}
        res = {}
        for name in ("sift", "codec"):
            prof = {k: 0.0 for k in ("measure", "chain", "track", "decide", "step3")}
            gdict, rows = make_rows(groups)
            P.g2.empty_measurements(rows, blocks_hw)
            t0 = time.perf_counter()
            if name == "sift":
                P.g2.measure_groups(rows, gdict, native, mage_grey, (Hh, W), layout)
                prof["measure"] = time.perf_counter() - t0
            else:
                measure_codec(P, rows, gdict, rec, motion, mage_grey, (Hh, W), layout, prof)
            decision = decide(P, rows, gdict, mage_grey, (Hh, W), layout, blocks_hw, prof)
            s2, s3, picked, status = picked_sets(rows, groups, gdict, blocks_hw)
            res[name] = {"s2": s2, "s3": s3, "picked": picked, "prof": prof,
                         "cutoff": decision.get("threshold"), "fallback": decision.get("fallback"),
                         "failed_share": float(np.mean([s != "ok" for s in status])) if status else 0.0,
                         "status_counts": {s: status.count(s) for s in set(status)}}
        res["keyframe_units"] = len(groups) * blocks_hw[0] * blocks_hw[1]
        out["tcs"][tc] = res
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--partner-repo", default=str(cp.PARTNER))
    p.add_argument("--videos-file", default=str(cp.DEV))
    p.add_argument("--tcs", default="32,16,8")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    videos = [l.strip() for l in Path(args.videos_file).read_text().split("\n") if l.strip()]
    if not set(videos) <= set(cp.DEV.read_text().split()):
        sys.exit("refusing: development videos only (holdstill/splits/dev_videos.txt)")
    tcs = tuple(int(x) for x in args.tcs.split(","))
    jobs = [(v, tcs, args.partner_repo) for v in videos]
    t0 = time.time()
    if args.workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
            results = list(pool.map(run_video, jobs))
    else:
        results = [run_video(j) for j in jobs]
    rep = {"n_videos": len(results), "tcs": list(tcs), "wall_seconds": round(time.time() - t0, 1),
           "partner_commit": os.popen(f"git -C {args.partner_repo} rev-parse --short HEAD").read().strip()}
    for tc in tcs:
        R = [r["tcs"][tc] for r in results]
        total = sum(x["keyframe_units"] + x["sift"]["picked"] for x in R)
        row = {"visual_tokens": total}
        for name in ("sift", "codec"):
            for st in ("s2", "s3"):
                k = sum(len(x[name][st]) for x in R)
                row[f"{name}_{st}"] = k
                row[f"{name}_{st}_share_of_all"] = k / total
            row[f"{name}_failed_frames"] = float(np.mean([x[name]["failed_share"] for x in R]))
            row[f"{name}_fallback_videos"] = int(sum(x[name]["fallback"] is not None for x in R))
            row[f"{name}_cutoff_median"] = float(np.nanmedian([x[name]["cutoff"] if x[name]["cutoff"] is not None
                                                               else np.nan for x in R]))
            row[f"{name}_seconds_per_video_median"] = {
                k: float(np.median([x[name]["prof"][k] for x in R])) for k in R[0][name]["prof"]}
            sc = {}
            for x in R:
                for s, c in x[name]["status_counts"].items():
                    sc[s] = sc.get(s, 0) + c
            row[f"{name}_frame_status"] = sc
        for st in ("s2", "s3"):
            both = sum(len(x["sift"][st] & x["codec"][st]) for x in R)
            row[f"overlap_{st}"] = {"both": both, "only_sift": row[f"sift_{st}"] - both,
                                    "only_codec": row[f"codec_{st}"] - both}
        rep[f"tc{tc}"] = row
    cp.OUT.mkdir(parents=True, exist_ok=True)
    (cp.OUT / "codec_partner.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float))


if __name__ == "__main__":
    main()
