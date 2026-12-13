#!/usr/bin/env python
"""Keyframe -> frame alignment for Mage groups: why do long homography chains fail, and what should replace them?
Development videos only (refuses anything else). Nothing here changes Mage, its groups, or the cached fits.

Frame pairs: for the corrected-HEVC baselines (readerfix) at tc32 / tc16 / tc8, every non-keyframe frame of every
Mage group paired with its group keyframe (results/mage_groups/, unchanged). Every method sees the same pairs.

Methods (each gives a candidate keyframe -> frame homography and its own accept / refuse decision):
  strict          chain of the cached codec-vector homographies; accepted only if every step is trusted and the
                  chain passes check_transform (homography.chain_homographies).
  relaxed         the same chain through untrusted steps (steps and chain must still pass check_transform);
                  accepted if the endpoint pixel check passes (VERIFY).
  strict_magsac / relaxed_magsac
                  the same two, with the consecutive-frame homographies refitted with MAGSAC++ (cv2.USAC_MAGSAC)
                  instead of RANSAC, same codec vectors, same thresholds. Fitted in memory, never cached.
  orb_ransac / orb_magsac
                  direct: ORB features on the original keyframe and frame, ratio-test matching, homography with
                  RANSAC / MAGSAC++; accepted if enough inliers, check_transform and the endpoint pixel check pass.
  sift_magsac     diagnostic: the same with SIFT features (L2 matching); a stronger matcher, to tell "ORB is too
                  weak" apart from "the two frames share too little content".
  hybrid          the relaxed (RANSAC) chain refined at the endpoints by ECC (cv2.findTransformECC, homography
                  motion, coarse to fine at 1/4 and 1/2 resolution); accepted if ECC converges, check_transform and
                  the endpoint pixel check pass. No candidate if the relaxed chain has none.
  identity        no warp (reference only).

Metrics per pair and method (original video luma; overlap = keyframe pixels landing inside the frame):
  overlap, abs photometric error (mean |frame - warped keyframe| over the overlap), relative error reduction
  (1 - error with warp / error without warp, same overlap), acceptance, local patch alignment (32 px patches of the frame with
  texture whose +-8 px search window lies in the overlap: best normalised cross-correlation shift against the warped
  keyframe; a patch is aligned if its best NCC >= 0.6 at a shift <= 2 px; also the median shift of matched patches),
  computational cost: ms incurred per pair, averaged over all pairs (a method that refuses early is cheap): chain
  composition, feature matching + robust fit, ECC, and the endpoint check where the method uses it; hybrid includes
  the chain it starts from. ORB / SIFT detection is per frame (reused across a group) and reported separately.
  For orb_*, hybrid: drift_px = mean corner distance between the relaxed chain and that method's homography.

Note: the endpoint pixel check uses the same photometric error that is reported, so photometric numbers of accepted
pairs are biased in favour of the verified methods; the local patch residual is the independent quality measure.

Run from the repo root with the mage env:
    python holdstill/compare_alignment.py --videos-file holdstill/splits/geometry_test_videos.txt --tag test5
    python holdstill/compare_alignment.py --tag dev55 --workers 16
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "holdstill"))
sys.path.insert(0, str(REPO / "scripts" / "evaluation"))
import check_homography as ch  # noqa: E402
import config  # noqa: E402
import geometry_encode  # noqa: E402
import homography as hg  # noqa: E402
import vsibench  # noqa: E402

OUT = REPO / "results" / "alignment"
FIG = REPO / "holdstill" / "figures" / "alignment"
DEV = ch.DEV
METHODS = ("strict", "strict_magsac", "relaxed", "relaxed_magsac", "orb_ransac", "orb_magsac", "sift_magsac",
           "hybrid")
# endpoint pixel check (PLACEHOLDER, to be tuned on dev): enough overlap, and the warp removes most of the error or
# leaves little (the second clause covers pairs that barely moved, where "no warp" is already good)
VERIFY = {"min_overlap": 0.3, "max_ratio": 0.6, "max_abs_err": 4.0}
ORB = {"nfeatures": 3000, "ratio": 0.8, "threshold_px": 3.0, "min_inliers": 20}
ECC = {"scales": (0.25, 0.5), "iters": 50, "eps": 1e-5, "gauss": 3}
PATCH = {"size": 32, "search_px": 8, "min_std": 8.0, "min_ncc": 0.6, "good_px": 2.0}


# ------------------------------------------------------------------------------------------------------ metrics
def warp_metrics(cur, src, M):
    """overlap, abs error with and without the warp, and local patch alignment for src warped onto cur by M."""
    Hh, W = cur.shape
    warped = cv2.warpPerspective(src, M, (W, Hh), flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(np.ones_like(src), M, (W, Hh), flags=cv2.INTER_NEAREST)
    valid = cv2.erode(valid, np.ones((5, 5), np.uint8)) > 0
    out = {"overlap": float(valid.mean())}
    if out["overlap"] < 0.05:
        return out
    c, w, s = cur.astype(np.float32), warped.astype(np.float32), src.astype(np.float32)
    out["err"] = float(np.abs(c - w)[valid].mean())
    out["err_identity"] = float(np.abs(c - s)[valid].mean())
    out["reduction"] = 1.0 - out["err"] / out["err_identity"] if out["err_identity"] > 0 else np.nan
    P, R = PATCH["size"], PATCH["search_px"]
    res, matched = [], []
    for y in range(R, Hh - P - R + 1, P):
        for x in range(R, W - P - R + 1, P):
            if not valid[y - R:y + P + R, x - R:x + P + R].all():
                continue
            t = c[y:y + P, x:x + P]
            if t.std() < PATCH["min_std"]:
                continue
            ncc = cv2.matchTemplate(w[y - R:y + P + R, x - R:x + P + R], t, cv2.TM_CCOEFF_NORMED)
            _, best, _, (bx, by) = cv2.minMaxLoc(ncc)
            matched.append(best >= PATCH["min_ncc"])
            res.append(np.hypot(bx - R, by - R) if best >= PATCH["min_ncc"] else np.inf)
    out["n_patches"] = len(res)
    if res:
        res = np.asarray(res)
        out["patch_good"] = float((res <= PATCH["good_px"]).mean())  # matched content within good_px
        out["patch_good4"] = float((res <= 2 * PATCH["good_px"]).mean())
        out["patch_matched"] = float(np.mean(matched))
        out["patch_residual"] = float(np.median(res[np.isfinite(res)])) if np.isfinite(res).any() else None
    return out


def verified(m) -> bool:
    if m.get("err") is None or m["overlap"] < VERIFY["min_overlap"]:
        return False
    return m["err"] <= VERIFY["max_abs_err"] or m["err"] <= VERIFY["max_ratio"] * m["err_identity"]


def corner_drift(A, B, W, Hh) -> float:
    c = hg._corners(W, Hh)
    return float(np.linalg.norm(hg.apply_homography(A, c) - hg.apply_homography(B, c), axis=1).mean())


# ------------------------------------------------------------------------------------------------ MAGSAC steps
def fit_magsac_steps(dataset, scene, W, Hh):
    """Consecutive-frame homographies from the same codec vectors with MAGSAC++; a rec usable by chain_homographies."""
    cfg = config.HOMOGRAPHY_FIT
    mv = dict(np.load(geometry_encode.out_dir(dataset, scene) / "motion_vectors.npz"))
    n = len(mv["frame_offsets"]) - 1
    Hs = np.full((n, 3, 3), np.nan)
    rec = {"status": np.zeros(n, dtype=np.int8)}
    for k in hg.METRICS:
        rec[k] = np.zeros(n, dtype=bool) if k == "orientation_ok" else np.full(n, np.nan)
    intra = mv["intra_mb"].reshape(n, -1).mean(axis=1)
    rec["status"][0] = 1
    for t in range(1, n):
        cur, ref, n_vec, _ = hg.get_correspondences(mv, t, W, Hh)
        rec["n_vectors"][t] = n_vec
        H, mask = (None, None)
        if len(cur) >= max(cfg.min_points, 4):
            H, mask = cv2.findHomography(ref.astype(np.float32), cur.astype(np.float32), cv2.USAC_MAGSAC,
                                         cfg.ransac_threshold_px, maxIters=cfg.ransac_max_iters,
                                         confidence=cfg.ransac_confidence)
        if H is None or not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-12 or mask is None or not mask.any():
            rec["status"][t] = 2 if len(cur) < max(cfg.min_points, 4) else 3
            continue
        Hs[t] = H / H[2, 2]
        for k, v in hg.validate_homography(Hs[t], cur, ref, mask.ravel().astype(bool), W, Hh, float(intra[t]),
                                           cfg).items():
            rec[k][t] = v
    rec.update(H=Hs, width=W, height=Hh)
    rec["failures"] = hg.trust_failures(rec)
    rec["trusted"] = ~np.any(np.stack(list(rec["failures"].values())), axis=0)
    return rec


# ---------------------------------------------------------------------------------------------------- ORB / ECC
def orb_features(img, orb):
    kp, des = orb.detectAndCompute(img, None)
    return np.float32([k.pt for k in kp]).reshape(-1, 2), des


def orb_homography(fa, fb, method, matcher):  # also used for SIFT features (matcher decides the norm)
    """Homography mapping image a's points to image b's; (H or None, n_matches, n_inliers)."""
    (pa, da), (pb, db) = fa, fb
    if da is None or db is None or len(da) < 2 or len(db) < 2:
        return None, 0, 0
    good = [m[0] for m in matcher.knnMatch(da, db, k=2) if len(m) == 2 and m[0].distance < ORB["ratio"] * m[1].distance]
    if len(good) < max(ORB["min_inliers"], 4):
        return None, len(good), 0
    src = pa[[m.queryIdx for m in good]]
    dst = pb[[m.trainIdx for m in good]]
    H, mask = cv2.findHomography(src, dst, method, ORB["threshold_px"], maxIters=2000, confidence=0.999)
    if H is None or not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-12 or mask is None:
        return None, len(good), 0
    return H / H[2, 2], len(good), int(mask.sum())


def ecc_refine(cur, src, M0):
    """Refine M0 (src -> cur) by ECC, coarse to fine. Returns (M or None, correlation)."""
    Winv = np.linalg.inv(M0)  # ECC's warp maps template (cur) coordinates into the input image (src)
    Winv /= Winv[2, 2]
    cc = np.nan
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, ECC["iters"], ECC["eps"])
    for s in ECC["scales"]:
        S = np.diag([s, s, 1.0])
        size = (int(round(cur.shape[1] * s)), int(round(cur.shape[0] * s)))
        c = cv2.resize(cur, size, interpolation=cv2.INTER_AREA).astype(np.float32)
        r = cv2.resize(src, size, interpolation=cv2.INTER_AREA).astype(np.float32)
        Ws = (S @ Winv @ np.linalg.inv(S)).astype(np.float32)
        try:
            cc, Ws = cv2.findTransformECC(c, r, Ws, cv2.MOTION_HOMOGRAPHY, crit, None, ECC["gauss"])
        except cv2.error:
            return None, np.nan
        Winv = np.linalg.inv(S) @ Ws.astype(np.float64) @ S
        Winv /= Winv[2, 2]
    M = np.linalg.inv(Winv)
    return M / M[2, 2], float(cc)


# ---------------------------------------------------------------------------------------------------- per video
def run_video(video: str) -> dict:
    cv2.setNumThreads(1)
    t_start = time.time()
    dataset, scene = video.split("/")
    rec = hg.load(dataset, scene)
    W, Hh, n = int(rec["width"]), int(rec["height"]), len(rec["H"])
    groups = ch.load_groups(video, n)

    t0 = time.time()
    rec_m = fit_magsac_steps(dataset, scene, W, Hh)
    t_magsac_fit = time.time() - t0

    steps = sorted(set(np.linspace(1, n - 1, ch.N_STEP_SAMPLES).round().astype(int).tolist()))
    need = set(steps) | {t - 1 for t in steps}
    for gs in groups.values():
        for kf, ids, _ in gs:
            need |= set(ids) | {kf}
    frames = {}
    for i, (_, y) in enumerate(geometry_encode._frames(vsibench.video_path({"dataset": dataset, "scene_name": scene}))):
        if i in need:
            frames[i] = y
        if i >= max(need):
            break

    # single steps, RANSAC vs MAGSAC (same frames)
    step_rows = []
    for t in steps:
        row = {"t": t}
        for name, r in (("ransac", rec), ("magsac", rec_m)):
            c = hg.chain_homographies(r, t - 1, t, require_trusted=False)
            row[name] = {"trusted": bool(r["trusted"][t])}
            if c.ok:
                m = warp_metrics(frames[t], frames[t - 1], c.M)
                row[name].update({k: m.get(k) for k in ("overlap", "err", "err_identity", "reduction", "patch_good",
                                                         "patch_good4")})
        step_rows.append(row)

    # ORB features once per frame
    orb = cv2.ORB_create(nfeatures=ORB["nfeatures"])
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pair_frames = set()
    for gs in groups.values():
        for kf, ids, _ in gs:
            pair_frames |= set(ids) | {kf}
    t0 = time.time()
    feats = {f: orb_features(frames[f], orb) for f in sorted(pair_frames)}
    t_orb_detect = (time.time() - t0) / max(len(feats), 1)
    sift = cv2.SIFT_create(nfeatures=ORB["nfeatures"])
    sift_matcher = cv2.BFMatcher(cv2.NORM_L2)
    t0 = time.time()
    sfeats = {f: orb_features(frames[f], sift) for f in sorted(pair_frames)}
    t_sift_detect = (time.time() - t0) / max(len(sfeats), 1)

    rows = []
    for tc, gs in groups.items():
        for gi, (kf, ids, sel) in enumerate(gs):
            for f in ids:
                if f == kf:
                    continue
                cur, src = frames[f], frames[kf]
                row = {"tc": tc, "group": gi, "keyframe": kf, "frame": f, "selected": f in sel,
                       "n_steps": abs(f - kf)}
                M = {}
                cost = {}

                for name, r, strict in (("strict", rec, True), ("relaxed", rec, False),
                                        ("strict_magsac", rec_m, True), ("relaxed_magsac", rec_m, False)):
                    t1 = time.perf_counter()
                    c = hg.chain_homographies(r, kf, f, require_trusted=strict)
                    cost[name] = time.perf_counter() - t1
                    row[name] = {"valid": c.ok, "reason": c.reason, "n_untrusted": c.n_untrusted}
                    if c.ok:
                        M[name] = c.M

                for name, meth, fs, mt in (("orb_ransac", cv2.RANSAC, feats, matcher),
                                           ("orb_magsac", cv2.USAC_MAGSAC, feats, matcher),
                                           ("sift_magsac", cv2.USAC_MAGSAC, sfeats, sift_matcher)):
                    t1 = time.perf_counter()
                    H, nm, ni = orb_homography(fs[kf], fs[f], meth, mt)
                    cost[name] = time.perf_counter() - t1
                    reason = None
                    if H is None or ni < ORB["min_inliers"]:
                        reason = "few_matches"
                    else:
                        reason = hg.check_transform(H, W, Hh)
                    row[name] = {"valid": reason is None, "reason": reason, "n_matches": nm, "n_inliers": ni}
                    if reason is None:
                        M[name] = H

                if "relaxed" in M:
                    t1 = time.perf_counter()
                    H, cc = ecc_refine(cur, src, M["relaxed"])
                    cost["hybrid"] = cost["relaxed"] + time.perf_counter() - t1  # the chain it starts from, too
                    reason = "ecc_failed" if H is None else hg.check_transform(H, W, Hh)
                    row["hybrid"] = {"valid": reason is None, "reason": reason, "ecc_cc": cc}
                    if reason is None:
                        M["hybrid"] = H
                else:
                    cost["hybrid"] = cost["relaxed"]  # the chain was computed and refused
                    row["hybrid"] = {"valid": False, "reason": "no_init"}

                row["identity"] = warp_metrics(cur, src, np.eye(3))
                for name in METHODS:
                    d = row[name]
                    if name in M:
                        t1 = time.perf_counter()
                        d.update(warp_metrics(cur, src, M[name]))
                        t_verify = time.perf_counter() - t1
                        d["accepted"] = d["valid"] if name.startswith("strict") else verified(d)
                        d["verify_ms"] = 1000 * t_verify  # metrics run for every method; only some pay for it
                        if not name.startswith("strict"):
                            cost[name] += t_verify  # the endpoint check is part of these methods
                        if name in ("orb_ransac", "orb_magsac", "sift_magsac", "hybrid") and "relaxed" in M:
                            d["drift_px"] = corner_drift(M["relaxed"], M[name], W, Hh)
                    else:
                        d["accepted"] = False
                    d["cost_ms"] = 1000 * cost[name]
                rows.append(row)
    return {"video": video, "n_frames": n, "steps": step_rows, "pairs": rows,
            "trusted_share": {"ransac": float(rec["trusted"][1:].mean()),
                              "magsac": float(rec_m["trusted"][1:].mean())},
            "timing_sec": {"magsac_fit": round(t_magsac_fit, 2), "orb_detect_ms_per_frame": 1000 * t_orb_detect,
                           "sift_detect_ms_per_frame": 1000 * t_sift_detect,
                           "n_frames_fitted": n - 1, "total": round(time.time() - t_start, 1)}}


# ------------------------------------------------------------------------------------------------------ summary
BINS = [(1, 10), (10, 30), (30, 100), (100, 300), (300, 1000), (1000, 10 ** 6)]


def _med(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.median(x)) if x else None


def summarize(pairs, rows_filter=lambda p: True):
    out = {}
    ps = [p for p in pairs if rows_filter(p)]
    for name in METHODS + ("identity",):
        d = [p[name] for p in ps]
        acc = [x for x in d if x.get("accepted", name == "identity")]
        out[name] = {
            "pairs": len(d),
            "valid": float(np.mean([x.get("valid", True) for x in d])) if d else None,
            "accepted": float(np.mean([x.get("accepted", name == "identity") for x in d])) if d else None,
            "accepted_overlap": _med([x.get("overlap") for x in acc]),
            "accepted_err": _med([x.get("err") for x in acc]),
            "accepted_reduction": _med([x.get("reduction") for x in acc]),
            "accepted_patch_good": _med([x.get("patch_good") for x in acc]),
            "accepted_patch_good4": _med([x.get("patch_good4") for x in acc]),
            "accepted_patch_residual": _med([x.get("patch_residual") for x in acc]),
            "candidate_reduction": _med([x.get("reduction") for x in d]),
            "candidate_patch_good": _med([x.get("patch_good") for x in d]),
            "candidate_patch_good4": _med([x.get("patch_good4") for x in d]),
            "cost_ms_median": _med([x.get("cost_ms") for x in d]),
            "cost_ms_mean": float(np.mean([x.get("cost_ms", 0) for x in d])) if d else None,
            "drift_px_median_accepted": _med([x.get("drift_px") for x in acc]),
        }
    return out


def report(results) -> dict:
    pairs = [p for r in results for p in r["pairs"]]
    rep = {"n_videos": len(results), "videos": [r["video"] for r in results], "verify": VERIFY, "orb": ORB,
           "ecc": ECC, "patch": PATCH, "by_tc": {}, "by_tc_and_length": {}}
    for tc in (32, 16, 8):
        rep["by_tc"][f"tc{tc}"] = summarize(pairs, lambda p, tc=tc: p["tc"] == tc)
        rep["by_tc_and_length"][f"tc{tc}"] = {
            f"{lo}-{hi - 1}": summarize(pairs, lambda p, tc=tc, lo=lo, hi=hi: p["tc"] == tc and lo <= p["n_steps"] < hi)
            for lo, hi in BINS}
    # on pairs where every verified method has a candidate: like-for-like quality
    common = lambda p: all(p[m].get("valid") for m in ("relaxed", "orb_magsac", "hybrid"))  # noqa: E731
    rep["common_candidates"] = {f"tc{tc}": summarize(pairs, lambda p, tc=tc: p["tc"] == tc and common(p))
                                for tc in (32, 16, 8)}
    # diagnosis: drift = disagreement between the relaxed chain and the endpoint refinement it started from
    drift = {}
    for lo, hi in BINS:
        d = [p["hybrid"]["drift_px"] for p in pairs if lo <= p["n_steps"] < hi and p["hybrid"].get("accepted")]
        o = [p["orb_magsac"]["drift_px"] for p in pairs if lo <= p["n_steps"] < hi and p["orb_magsac"].get("accepted")
             and p["orb_magsac"].get("drift_px") is not None]
        drift[f"{lo}-{hi - 1}"] = {"hybrid_n": len(d), "hybrid_median_px": _med(d),
                                   "orb_magsac_n": len(o), "orb_magsac_median_px": _med(o)}
    rep["drift_vs_length"] = drift
    rep["matches_vs_length"] = {f"{lo}-{hi - 1}": {
        m: {"n": len(x), "inliers_median": _med(x), "inliers_ge_min": float(np.mean(np.array(x) >= ORB["min_inliers"]))}
        for m in ("orb_magsac", "sift_magsac")
        for x in [[p[m]["n_inliers"] for p in pairs if lo <= p["n_steps"] < hi]] if x} for lo, hi in BINS}
    # thresholds: strict refusals for untrusted steps that the relaxed chain gets right
    unt = [p for p in pairs if p["strict"]["reason"] == "untrusted_step"]
    rep["strict_refused_untrusted"] = {
        "pairs": len(unt), "relaxed_valid": float(np.mean([p["relaxed"]["valid"] for p in unt])) if unt else None,
        "relaxed_accepted": float(np.mean([p["relaxed"]["accepted"] for p in unt])) if unt else None,
        "relaxed_patch_good_median": _med([p["relaxed"].get("patch_good") for p in unt])}
    # single steps and trust: RANSAC vs MAGSAC on the codec vectors
    st = [s for r in results for s in r["steps"]]
    rep["single_steps"] = {name: {"trusted_share_all_frames": float(np.mean([r["trusted_share"][name] for r in results])),
                                  "sampled_steps": len(st),
                                  "reduction_median": _med([s[name].get("reduction") for s in st]),
                                  "patch_good_median": _med([s[name].get("patch_good") for s in st]),
                                  "patch_good4_median": _med([s[name].get("patch_good4") for s in st]),
                                  "err_median": _med([s[name].get("err") for s in st])}
                           for name in ("ransac", "magsac")}
    tim = [r["timing_sec"] for r in results]
    det = {"orb_ransac": "orb_detect_ms_per_frame", "orb_magsac": "orb_detect_ms_per_frame",
           "sift_magsac": "sift_detect_ms_per_frame"}
    for tc in (32, 16, 8):
        for name in METHODS:
            s = rep["by_tc"][f"tc{tc}"][name]
            extra = float(np.median([t[det[name]] for t in tim])) if name in det else 0.0
            s["cost_ms_mean_incl_detection"] = s["cost_ms_mean"] + extra  # ~1 new frame's features per pair
    rep["timing"] = {"magsac_fit_ms_per_frame": float(np.median([t["magsac_fit"] / t["n_frames_fitted"] * 1000
                                                                  for t in tim])),
                     "orb_detect_ms_per_frame": float(np.median([t["orb_detect_ms_per_frame"] for t in tim])),
                     "sift_detect_ms_per_frame": float(np.median([t["sift_detect_ms_per_frame"] for t in tim])),
                     "video_total_sec_median": float(np.median([t["total"] for t in tim]))}
    return rep


# ------------------------------------------------------------------------------------------------------ figures
COL = {"strict": "#257de0", "strict_magsac": "#9ccaf7", "relaxed": "#f47230", "relaxed_magsac": "#f9b38f",
       "orb_ransac": "#7a5c99", "orb_magsac": "#00b894", "sift_magsac": "#1a7f6b", "hybrid": "#f2a600", "identity": "#999999"}
MARK = {"strict": "o", "strict_magsac": "o", "relaxed": "s", "relaxed_magsac": "s", "orb_ransac": "^",
        "orb_magsac": "^", "sift_magsac": "v", "hybrid": "D", "identity": "x"}
LABEL = {"strict": "strict chain", "strict_magsac": "strict chain (MAGSAC steps)", "relaxed": "relaxed chain + check",
         "relaxed_magsac": "relaxed chain (MAGSAC steps) + check", "orb_ransac": "ORB + RANSAC + check",
         "orb_magsac": "ORB + MAGSAC + check",
         "sift_magsac": "SIFT + MAGSAC + check (diagnostic)", "hybrid": "chain + ECC refine + check", "identity": "no warp"}


def plot_tc(rep, tc, out, min_pairs=15):
    plt = ch._mpl()
    by = rep["by_tc_and_length"][f"tc{tc}"]
    mids = {k: np.sqrt(lo * min(hi - 1, 5000)) for k, (lo, hi) in zip(by, BINS)}
    panels = [("accepted", "acceptance rate (all pairs)", (0, 1.02)),
              ("accepted_overlap", "overlap (accepted pairs)", (0, 1.02)),
              ("accepted_err", "abs error, grey levels (accepted)", None),
              ("accepted_reduction", "relative error reduction (accepted)", (0, 1.02)),
              ("accepted_patch_good", "patches aligned ≤ 2 px (accepted)", (0, 1.02)),
              ("cost_ms_mean", "cost incurred per pair, ms (mean; excl. feature detection)", None)]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.2))
    for a, (key, title, ylim) in zip(ax.ravel(), panels):
        for name in METHODS + ("identity",):
            if name == "identity" and key in ("accepted", "cost_ms_mean"):
                continue
            xs, ys = [], []
            for k, v in by.items():
                if v[name]["pairs"] >= min_pairs and v[name][key] is not None:
                    if key != "accepted" and v[name]["accepted"] * v[name]["pairs"] < 5:
                        continue
                    xs.append(mids[k])
                    ys.append(v[name][key])
            if xs:
                a.plot(xs, ys, marker=MARK[name], color=COL[name], lw=2, ms=6, label=LABEL[name],
                       ls="--" if "magsac" in name and name.startswith(("strict", "relaxed")) else "-")
        a.set_xscale("log")
        if key == "cost_ms_mean":
            a.set_yscale("log")
        if ylim:
            a.set_ylim(*ylim)
        a.set_title(title, fontsize=10)
        a.set_xlabel("chain length (frames from keyframe)", fontsize=8.5)
    h, lab = ax[0, 0].get_legend_handles_labels()
    h2, lab2 = ax[1, 0].get_legend_handles_labels()
    for hh, ll in zip(h2, lab2):
        if ll not in lab:
            h.append(hh)
            lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=8.5, frameon=False)
    fig.suptitle(f"tc{tc}: Mage group keyframe → frame alignment, {rep['n_videos']} dev videos "
                 f"(length bins with ≥ {min_pairs} pairs)", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_drift(rep, out):
    plt = ch._mpl()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    d = rep["drift_vs_length"]
    mids = [np.sqrt(lo * min(hi - 1, 5000)) for lo, hi in BINS]
    for key, name in (("hybrid", "hybrid"), ("orb_magsac", "orb_magsac")):
        xs = [m for m, v in zip(mids, d.values()) if v[f"{key}_n"] >= 10]
        ys = [v[f"{key}_median_px"] for v in d.values() if v[f"{key}_n"] >= 10]
        ax[0].plot(xs, ys, marker=MARK[name], color=COL[name], lw=2, label=f"{LABEL[name]} vs relaxed chain")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("chain length (frames from keyframe)")
    ax[0].set_ylabel("median corner distance, px")
    ax[0].set_title("Chain drift: where the chain puts the frame corners vs a verified endpoint fit", fontsize=9.5)
    ax[0].legend(fontsize=8)
    # trust question: strict refusals the relaxed chain gets right, by tc
    a = ax[1]
    names = ["strict", "relaxed", "orb_magsac", "hybrid"]
    x = np.arange(3)
    for i, name in enumerate(names):
        vals = [rep["by_tc"][f"tc{tc}"][name]["accepted"] for tc in (32, 16, 8)]
        a.bar(x + (i - 1.5) * 0.2, vals, 0.18, color=COL[name], label=LABEL[name], edgecolor="white")
        for xx, v in zip(x + (i - 1.5) * 0.2, vals):
            a.text(xx, v + 0.01, f"{v:.0%}", ha="center", fontsize=7, color="#444444")
    a.set_xticks(x, ["tc32", "tc16", "tc8"])
    a.set_ylim(0, 1.05)
    a.set_ylabel("acceptance rate")
    a.set_title("Acceptance by setting (all pairs)", fontsize=9.5)
    a.legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos-file", default=str(DEV))
    p.add_argument("--tag", required=True)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    videos = [l.strip() for l in Path(args.videos_file).read_text().split("\n") if l.strip()]
    if not set(videos) <= set(DEV.read_text().split()):
        sys.exit("refusing: development videos only (holdstill/splits/dev_videos.txt)")
    t0 = time.time()
    if args.workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
            results = list(pool.map(run_video, videos))
    else:
        results = [run_video(v) for v in videos]
    rep = report(results)
    rep["wall_seconds"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    (OUT / f"compare_{args.tag}.json").write_text(json.dumps({"report": rep, "videos": results}, default=float) + "\n")
    for tc in (32, 16, 8):
        plot_tc(rep, tc, FIG / f"{args.tag}_tc{tc}.png", min_pairs=15 if len(videos) > 10 else 8)
    plot_drift(rep, FIG / f"{args.tag}_drift_acceptance.png")
    print(json.dumps({k: rep[k] for k in ("by_tc", "drift_vs_length", "matches_vs_length", "strict_refused_untrusted", "single_steps",
                                          "timing", "wall_seconds")}, indent=1, default=float))


if __name__ == "__main__":
    main()
