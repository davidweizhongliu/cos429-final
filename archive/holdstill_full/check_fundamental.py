#!/usr/bin/env python
"""Step 3 alternatives on five development videos: the residual-line epipole (epipolar.fit_one, from Step 2's
homography residuals) against a fundamental matrix fitted directly on all of a frame's codec correspondences with
OpenCV USAC_MAGSAC (epipolar.fit_fundamental), whose Sampson distance is the motion residual.

A. Synthetic scenes (test_epipolar.py's): epipole error, static points' and the object's distance to the constraint.
B. Every frame of the five videos, both estimators (eager here, for statistics only): valid-fit rate (all frames, by
   homography state), status mix (degeneracy), spatial coverage of the evidence, geometric consistency (agreement of
   the two epipoles where both are valid, frame-to-frame stability, share of significant homography outliers each one
   explains), runtime per frame.
C. Redundancy (relaxed chains, tc32/16/8), Step 2 = v2 defaults and preset B5, motion reference homography (Step 2
   alone) / epipolar (lazy) / fundamental (lazy): dropped tokens, additional over Step 2, lazy fits and their time,
   overlap of the two Step 3s; review sheet of the blocks only the F-based Step 3 adds.

Homographies stay as they are for the seen map; Step 2 is unchanged. Development videos only.

    python holdstill/check_fundamental.py --workers 5
Outputs: results/epipolar/_checks/fundamental_vs_epipole.json, holdstill/figures/epipolar/fundamental_review_*.png
"""
import argparse
import dataclasses
import json
import os
import sys
import time
import zlib
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "holdstill"))
import check_redundancy as cr  # noqa: E402
import config  # noqa: E402
import epipolar as ep  # noqa: E402
import homography as hg  # noqa: E402
import redundancy as rd  # noqa: E402

VIDEOS = ("arkitscenes/41069025", "arkitscenes/41142280", "scannet/scene0030_02", "scannet/scene0050_01",
          "scannetpp/1ada7a0617")  # the five of the epipole threshold sweep (epipolar_sweep.json)
DEV = REPO / "holdstill" / "splits" / "dev_videos.txt"
OUT = REPO / "results" / "epipolar" / "_checks"
FIG = REPO / "holdstill" / "figures" / "epipolar"
B5 = dict(max_photometric_mae=12.0, min_detail_ratio=0.5, max_motion_residual=0.3, max_bad_steps=2,
          min_known_steps=0.5)
FOV_DEG = 60.0  # assumed horizontal field of view for epipole angles (as epipolar.py's evaluation)


# --------------------------------------------------------------------------------------------- A. synthetic
def synthetic():
    import test_epipolar as te

    room = te.smooth(1, 1.5, 6.0)
    planes = np.select([np.arange(te.W)[None].repeat(te.H, 0) < 213, np.arange(te.W)[None].repeat(te.H, 0) < 426],
                       [np.full((te.H, te.W), 1.5), np.full((te.H, te.W), 3.0)], np.full((te.H, te.W), 6.0))
    obj = ((260, 180, 400, 300), (5.0, -3.0))
    scenes = [("forward translation", room, te.rot(0.2, 0.1), np.array([0, 0, -0.08]), None, 0),
              ("sideways translation", room, te.rot(0.3), np.array([-0.06, 0, 0]), None, 1),
              ("pure rotation", room, te.rot(1.0, 0.5, 0.2), np.zeros(3), None, 2),
              ("three depth planes + moving object", planes, te.rot(0.2), np.array([0.04, 0.0, -0.04]), obj, 3),
              ("moving object, translating scene", room, te.rot(0.2), np.array([0, 0, -0.08]), obj, 4),
              ("moving object, rotating camera", room, te.rot(1.0), np.zeros(3), obj, 5)]
    out = []
    for name, depth, R, T, mov, seed in scenes:
        cur, ref, o, noisy = te.correspondences(depth, R, T, mov, seed)
        Hm, _ = hg.fit_homography(cur, ref, config.HOMOGRAPHY_FIT)
        pred = hg.apply_homography(Hm, ref)
        row = {"scene": name}
        for est in ("epipole", "fundamental"):
            t0 = time.perf_counter()
            if est == "epipole":
                f = ep.fit_frame(cur, pred, te.W, te.H, True, config.EPIPOLAR, seed=seed)
                e = f["e"]
            else:
                f = ep.fit_fundamental_points(cur, ref, Hm, te.W, te.H)
                e = ep.f_epipole(f["F"]) if f["status"] == "ok" else np.full(3, np.nan)
            r = {"status": f["status"], "ms": 1e3 * (time.perf_counter() - t0)}
            if f["status"] == "ok":
                if np.linalg.norm(T) > 0:
                    r["epipole_error_deg"] = te.angle_to_truth(e, T)
                res = (ep.fundamental_residuals(ref, cur, pred, f["F"]) if est == "fundamental"
                       else ep.epipolar_residuals(pred, cur - pred, e))
                raw = (ep.sampson(f["F"], ref, cur) if est == "fundamental" else ep._off_line(pred, cur - pred, e,
                                                                                               config.EPIPOLAR))
                static = ~o & ~noisy
                r["static_distance_median_px"] = float(np.median(raw[static]))
                r["static_distance_p90_px"] = float(np.percentile(raw[static], 90))
                if o.any():
                    r["object_distance_median_px"] = float(np.median(raw[o & ~noisy]))
                    r["object_motion_residual_median_px"] = float(np.median(res[o & ~noisy]))
            row[est] = r
        out.append(row)
    return out


# ------------------------------------------------------------------------------------------ B. estimators
def estimator_stats(video):
    dataset, scene = video.split("/")
    rec = hg.load(dataset, scene)
    mv = dict(np.load(rd.geometry_encode.out_dir(dataset, scene) / "motion_vectors.npz"))
    W, Hh = int(rec["width"]), int(rec["height"])
    n = len(rec["H"])
    f_px = W / (2 * np.tan(np.deg2rad(FOV_DEG) / 2))
    rows = []
    for t in range(1, n):
        Ht = rec["H"][t]
        hstate = "missing" if not np.all(np.isfinite(Ht)) else ("trusted" if rec["trusted"][t] else "untrusted")
        t0 = time.perf_counter()
        a = ep.fit_one(mv, rec, t)
        ta = time.perf_counter() - t0
        t0 = time.perf_counter()
        b = ep.fit_fundamental(mv, rec, t)
        tb = time.perf_counter() - t0
        e_b = ep.f_epipole(b["F"]) if b["status"] == "ok" else np.full(3, np.nan)
        row = {"t": t, "h": hstate, "a_status": a["status"], "b_status": b["status"], "a_ms": 1e3 * ta,
               "b_ms": 1e3 * tb, "a_cov": a.get("cell_coverage", np.nan), "b_cov": b["cell_coverage"],
               "a_e": a["e"], "b_e": e_b, "b_sampson_par": b["sampson_parallax_median"]}
        # share of the frame's significant homography outliers each valid estimator explains (residual after it
        # below Step 2's motion threshold, 0.1 patch = 2.46 px on the 640-wide grid, here in px of this video)
        if hstate != "missing":
            cur, ref, _, _ = hg.get_correspondences(mv, t, W, Hh)
            if len(cur):
                pred = hg.apply_homography(Ht, ref)
                mag = np.linalg.norm(cur - pred, axis=1)
                sig = (mag >= config.EPIPOLAR.min_residual_px) & (mag <= config.EPIPOLAR.max_residual_px)
                thr = config.REDUNDANCY.max_motion_residual * rd.MageGrid(W, Hh, 20, 26).patch_px
                row["n_sig"] = int(sig.sum())
                if sig.any() and a["status"] == "ok":
                    row["a_explained"] = float((ep.epipolar_residuals(pred[sig], (cur - pred)[sig], a["e"])
                                                <= thr).mean())
                if sig.any() and b["status"] == "ok":
                    row["b_explained"] = float((ep.fundamental_residuals(ref[sig], cur[sig], pred[sig], b["F"])
                                                <= thr).mean())
        if a["status"] == "ok" and b["status"] == "ok":
            row["agree_deg"] = ep._ray_angle_deg(a["e"], e_b, f_px, W / 2, Hh / 2)
        rows.append(row)
    # frame-to-frame stability (consecutive frames both valid)
    stab = {"a": [], "b": []}
    for p, q in zip(rows[:-1], rows[1:]):
        for k in ("a", "b"):
            if p[f"{k}_status"] == "ok" and q[f"{k}_status"] == "ok":
                stab[k].append(ep._ray_angle_deg(p[f"{k}_e"], q[f"{k}_e"], f_px, W / 2, Hh / 2))
    for r in rows:
        r.pop("a_e"), r.pop("b_e")
    return {"video": video, "n_frames": n, "rows": rows, "stability": stab}


# ------------------------------------------------------------------------------------------ C. redundancy
def redundancy(video, tcs):
    rec, mv, frames = rd.load_inputs(video, tcs)
    rng = np.random.default_rng(zlib.crc32(video.encode()))
    out = {}
    for base_name, base in (("v2", {}), ("b5", B5)):
        lazy_e, lazy_f = ep.LazyEpipoles(mv, rec), ep.LazyFundamentals(mv, rec)
        for tc in tcs:
            runs = {}
            for ref_name, kw, eps in (("homography", {}, None),
                                      ("epipolar", {"motion_reference": "epipolar", "epipole_fit": "lazy"}, lazy_e),
                                      ("fundamental", {"motion_reference": "fundamental"}, lazy_f)):
                cfg = dataclasses.replace(config.REDUNDANCY, chain_mode="relaxed", **base, **kw)
                s0 = (lazy_e.seconds, lazy_f.seconds)
                t0 = time.perf_counter()
                rows, grid, prof = rd.run_selection(video, tc, rec, mv, frames, cfg, epipoles=eps,
                                                    crops=(ref_name == "fundamental"))
                sec = time.perf_counter() - t0
                nk = [r for r in rows if not r["is_keyframe"]]
                runs[ref_name] = {"rows": nk, "sec": sec,
                                  "fit_sec": (lazy_e.seconds - s0[0]) if ref_name == "epipolar" else
                                  (lazy_f.seconds - s0[1]) if ref_name == "fundamental" else 0.0}
            h, e, f = runs["homography"]["rows"], runs["epipolar"]["rows"], runs["fundamental"]["rows"]
            res = {"visual_units": int(sum(r["n_units"] for r in rows)),
                   "dropped": {k: int(sum(r["n_dropped_units"] for r in runs[k]["rows"])) for k in runs},
                   "sec": {k: runs[k]["sec"] for k in runs}, "fit_sec": {k: runs[k]["fit_sec"] for k in runs}}
            # block-level sets (units = 2x2 blocks; "dropped" is per patch, a block's 4 patches agree)
            def blocks(rr):
                return {(r["frame"], int(a) // 2, int(b) // 2) for r in rr
                        for a, b, d in zip(r["rows"], r["cols"], r["dropped"]) if d}
            bh, be, bf = blocks(h), blocks(e), blocks(f)
            res["added_over_step2"] = {"epipolar": len(be - bh), "fundamental": len(bf - bh),
                                       "both": len((be - bh) & (bf - bh))}
            res["lost_vs_step2"] = {"epipolar": len(bh - be), "fundamental": len(bh - bf)}
            crops = []
            for a_, b_ in zip(h, f):
                for c in b_["crops"]:
                    i = np.flatnonzero((a_["rows"] == c["row"]) & (a_["cols"] == c["col"]))
                    if len(i) and not a_["dropped"][i[0]]:
                        crops.append(dict(c, video=video, frame=a_["frame"], gap=a_["frame"] - c["source"],
                                          why=cr._block_reason(a_, c["row"], c["col"])))
            res["review"] = [crops[j] for j in rng.permutation(len(crops))[:12]]
            out[f"{base_name}_tc{tc}"] = res
        out[f"{base_name}_lazy"] = {"epipolar_fitted": lazy_e.n_fitted, "epipolar_valid": int(sum(lazy_e.valid.values())),
                                    "epipolar_sec": lazy_e.seconds, "fundamental_fitted": lazy_f.n_fitted,
                                    "fundamental_valid": int(sum(lazy_f.valid.values())),
                                    "fundamental_sec": lazy_f.seconds}
    return out


def run_video(job):
    video, tcs = job
    cv2.setNumThreads(1)
    return {"video": video, "estimators": estimator_stats(video), "redundancy": redundancy(video, tcs)}


# ------------------------------------------------------------------------------------------------ report
def summarize(results, tcs, syn):
    def med(x):
        x = [v for v in x if v == v]
        return float(np.median(x)) if x else None

    rows = [r for res in results for r in res["estimators"]["rows"]]
    est = {}
    for k, name in (("a", "epipole (residual lines)"), ("b", "fundamental (MAGSAC++ on codec)")):
        st = {}
        for r in rows:
            st[r[f"{k}_status"]] = st.get(r[f"{k}_status"], 0) + 1
        by_h = {}
        for h in ("trusted", "untrusted", "missing"):
            sub = [r for r in rows if r["h"] == h]
            by_h[h] = {"frames": len(sub), "valid_rate": float(np.mean([r[f"{k}_status"] == "ok" for r in sub]))
                       if sub else None}
        ok = [r for r in rows if r[f"{k}_status"] == "ok"]
        stab = [a for res in results for a in res["estimators"]["stability"][k]]
        est[name] = {
            "valid_rate_all_frames": len(ok) / len(rows), "valid_rate_by_homography": by_h, "status": st,
            "coverage_median_valid": med([r[f"{k}_cov"] for r in ok]),
            "coverage_median_all": med([r[f"{k}_cov"] for r in rows]),
            "explained_share_of_significant_outliers_median": med([r.get(f"{k}_explained", np.nan) for r in ok]),
            "frame_to_frame_epipole_deg_median": med(stab),
            "ms_per_frame_median": med([r[f"{k}_ms"] for r in rows]),
            "ms_per_frame_mean": float(np.mean([r[f"{k}_ms"] for r in rows])),
        }
    est["fundamental (MAGSAC++ on codec)"]["sampson_parallax_median_px"] = med([r["b_sampson_par"] for r in rows
                                                                               if r["b_status"] == "ok"])
    both = [r for r in rows if "agree_deg" in r]
    agree = {"frames_both_valid": len(both), "epipole_angle_deg_median": med([r["agree_deg"] for r in both]),
             "within_10deg": float(np.mean([r["agree_deg"] <= 10 for r in both])) if both else None}
    red = {}
    for base in ("v2", "b5"):
        for tc in tcs:
            k = f"{base}_tc{tc}"
            R = [res["redundancy"][k] for res in results]
            vu = sum(x["visual_units"] for x in R)
            d = {m: sum(x["dropped"][m] for x in R) for m in ("homography", "epipolar", "fundamental")}
            red[k] = {"visual_tokens": vu, "dropped": d, "share_of_all": {m: v / vu for m, v in d.items()},
                      "added_over_step2": {m: sum(x["added_over_step2"][m] for x in R)
                                           for m in ("epipolar", "fundamental", "both")},
                      "lost_vs_step2": {m: sum(x["lost_vs_step2"][m] for x in R) for m in ("epipolar", "fundamental")},
                      "selection_sec_median": {m: med([x["sec"][m] for x in R]) for m in d},
                      "lazy_fit_sec_median": {m: med([x["fit_sec"][m] for x in R]) for m in ("epipolar", "fundamental")}}
        L = [res["redundancy"][f"{base}_lazy"] for res in results]
        red[f"{base}_lazy"] = {k: int(sum(x[k] for x in L)) if "sec" not in k else float(sum(x[k] for x in L))
                               for k in L[0]}
    red["frames_in_videos"] = int(sum(res["estimators"]["n_frames"] for res in results))
    return {"videos": [r["video"] for r in results], "synthetic": syn, "estimators": est, "agreement": agree,
            "redundancy": red}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tcs", default="32,16,8")
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    dev = set(DEV.read_text().split())
    if not set(VIDEOS) <= dev:
        sys.exit("development videos only")
    tcs = [int(x) for x in args.tcs.split(",")]
    t0 = time.time()
    syn = synthetic()
    jobs = [(v, tcs) for v in VIDEOS]
    if args.workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
            results = list(pool.map(run_video, jobs))
    else:
        results = [run_video(j) for j in jobs]
    rep = summarize(results, tcs, syn)
    rep["wall_seconds"] = round(time.time() - t0, 1)
    rep["configs"] = {"fundamental": config.FUNDAMENTAL.to_dict(), "epipolar": config.EPIPOLAR.to_dict(),
                      "b5": B5}
    FIG.mkdir(parents=True, exist_ok=True)
    for base in ("v2", "b5"):
        for tc in tcs:
            pool = [c for res in results for c in res["redundancy"][f"{base}_tc{tc}"]["review"]]
            cr.write_review(pool, 48, FIG / f"fundamental_review_{base}_tc{tc}.png",
                            f"{base} tc{tc}: blocks only the F-based Step 3 adds (kept by Step 2 for the reason shown)")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fundamental_vs_epipole.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float))


if __name__ == "__main__":
    main()
