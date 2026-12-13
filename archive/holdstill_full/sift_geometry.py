"""SIFT instead of codec motion vectors as the source of Step 2's H and Step 3's F (experiment; dev videos only).

For every decoded frame t of a video: SIFT on the grey native frame and matches t-1 -> t with the partner's settings
(OpenCV's SIFT defaults, brute-force 2-NN, Lowe's ratio 0.8; his hyperparameters.yaml step2.fixed). Everything after
the correspondences is ours and unchanged, so only the source of the points differs from results/homography:
  H: homography.fit_homography with config.HOMOGRAPHY_FIT (RANSAC, 2 px), the per-frame metrics of
     homography.validate_homography; written as homographies.npz in the same format, so homography.load and the
     whole redundancy pipeline read it (HOLDSTILL_HOMOGRAPHY_ROOT=results/homography_sift).
  F: epipolar.fit_fundamental_points with config.FUNDAMENTAL (MAGSAC++, 1 px, coherent parallax evidence), on the same
     matches, with this H as the plane reference; stored per frame (fundamentals.npz), read by
     epipolar.CachedFundamentals when HOLDSTILL_FUNDAMENTAL_ROOT points here.
Usage: python holdstill/sift_geometry.py --videos-file holdstill/splits/dev_videos.txt --workers 40
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "holdstill"))
import config  # noqa: E402
import epipolar as ep  # noqa: E402
import homography as hg  # noqa: E402

SIFT_ROOT = REPO / "results" / "homography_sift"
DEV = REPO / "holdstill" / "splits" / "dev_videos.txt"
SIFT = {"nfeatures": 0, "nOctaveLayers": 3, "contrastThreshold": 0.04, "edgeThreshold": 10, "sigma": 1.6}
RATIO = 0.8


def features(sift, grey):
    kps, desc = sift.detectAndCompute(grey, None)
    return np.float32([k.pt for k in kps]).reshape(-1, 2), desc


def match(desc_a, desc_b, ratio=RATIO) -> np.ndarray:
    """(m, 2) index pairs (a, b) passing Lowe's ratio test on brute-force 2-NN matches (as the partner's)."""
    if desc_a is None or desc_b is None or len(desc_a) < 1 or len(desc_b) < 2:
        return np.zeros((0, 2), np.int64)
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_a, desc_b, k=2)
    pairs = [(m.queryIdx, m.trainIdx) for p in knn if len(p) == 2 for m, n in [p] if m.distance < ratio * n.distance]
    return np.asarray(pairs, np.int64).reshape(-1, 2)


def build(video: str, root: Path = SIFT_ROOT, force: bool = False) -> dict:
    if os.environ.get("SIFT_F_NOCOH"):
        return build_f_nocoh(video, root)
    import av

    sys.path.insert(0, str(REPO / "scripts" / "evaluation"))
    import geometry_encode
    import vsibench

    ds, sc = video.split("/")
    out = hg.out_dir(ds, sc, root)
    if not force and (out / "homography_info.json").exists() and (out / "fundamentals.npz").exists():
        return json.loads((out / "homography_info.json").read_text())
    mv = np.load(geometry_encode.out_dir(ds, sc) / "motion_vectors.npz")
    n = len(mv["frame_offsets"]) - 1
    intra = mv["intra_mb"].reshape(n, -1).mean(axis=1)
    fit_cfg, f_cfg = config.HOMOGRAPHY_FIT, config.FUNDAMENTAL
    Hs = np.full((n, 3, 3), np.nan)
    m = {"status": np.zeros(n, np.int8)}
    for k in hg.METRICS:
        m[k] = np.zeros(n, bool) if k == "orientation_ok" else np.full(n, np.nan)
    m["status"][0] = 1
    m["intra_share"][:] = intra
    F = np.full((n, 3, 3), np.nan)
    f_status = np.full(n, ep.F_STATUS.index("first_frame"), np.int8)
    n_kp = np.zeros(n, np.int32)
    sift = cv2.SIFT_create(**SIFT)
    tm = {"decode": 0.0, "sift": 0.0, "match": 0.0, "fit_h": 0.0, "fit_f": 0.0}
    prev, W, Hh, t = None, None, None, -1
    t0 = time.perf_counter()
    with av.open(str(vsibench.video_path({"dataset": ds, "scene_name": sc}))) as c:
        s = c.streams.video[0]
        s.thread_type, s.thread_count = "AUTO", 2
        for t, fr in enumerate(c.decode(s)):
            if t >= n:
                raise RuntimeError(f"{video}: more decoded frames than motion-vector frames ({n})")
            grey = cv2.cvtColor(fr.to_ndarray(format="rgb24"), cv2.COLOR_RGB2GRAY)
            Hh, W = grey.shape
            t1 = time.perf_counter(); tm["decode"] += t1 - t0
            pts, desc = features(sift, grey)
            n_kp[t] = len(pts)
            t2 = time.perf_counter(); tm["sift"] += t2 - t1
            if prev is not None:
                pairs = match(prev[1], desc)
                ref, cur = prev[0][pairs[:, 0]].astype(np.float64), pts[pairs[:, 1]].astype(np.float64)
                t3 = time.perf_counter(); tm["match"] += t3 - t2
                m["n_vectors"][t], m["n_total"][t], m["n_out_of_frame"][t] = len(pairs), len(cur), 0
                H, inl = hg.fit_homography(cur, ref, fit_cfg)
                if H is None:
                    m["status"][t] = 2 if len(cur) < max(fit_cfg.min_points, 4) else 3
                else:
                    Hs[t] = H
                    for k, v in hg.validate_homography(H, cur, ref, inl, W, Hh, float(intra[t]), fit_cfg).items():
                        m[k][t] = v
                t4 = time.perf_counter(); tm["fit_h"] += t4 - t3
                f = ep.fit_fundamental_points(cur, ref, Hs[t], W, Hh, f_cfg)
                F[t], f_status[t] = f["F"], ep.F_STATUS.index(f["status"])
                tm["fit_f"] += time.perf_counter() - t4
            prev = (pts, desc)
            t0 = time.perf_counter()
    if t + 1 != n:
        raise RuntimeError(f"{video}: decoded {t + 1} frames, motion vectors have {n}")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "homographies.npz", H=Hs, width=W, height=Hh, **m)
    np.savez_compressed(out / "fundamentals.npz", F=F, status=f_status, n_keypoints=n_kp)
    fitted = m["status"] == 0
    info = {"video_id": video, "width": W, "height": Hh, "source": "sift",
            "sift": SIFT, "ratio": RATIO, "fit_config": fit_cfg.to_dict(), "fundamental_config": f_cfg.to_dict(),
            "summary": {"n_frames": n, "fitted": int(fitted.sum()),
                        "trusted_under_default_trust_config": int(hg.is_trusted(m).sum()),
                        "median_matches": float(np.median(m["n_total"][1:])),
                        "median_keypoints": float(np.median(n_kp)),
                        "f_status_counts": {s_: int((f_status[1:] == i).sum()) for i, s_ in enumerate(ep.F_STATUS)}},
            "timing_sec": {k: round(v, 2) for k, v in tm.items()}, "opencv": cv2.__version__,
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "homography_info.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def build_f_nocoh(video: str, root: Path = SIFT_ROOT) -> dict:
    """F from the same SIFT matches without the coherent-parallax filter (fundamentals_nocoh.npz), partner-style: the
    filter needs >= 4 of 8 neighbouring 8 px cells to hold a vector, which dense codec vectors meet and sparse SIFT
    points almost never do. Reuses the stored SIFT H (not rewritten) as the plane reference."""
    import dataclasses

    import av
    sys.path.insert(0, str(REPO / "scripts" / "evaluation"))
    import vsibench

    ds, sc = video.split("/")
    out = hg.out_dir(ds, sc, root)
    if (out / "fundamentals_nocoh.npz").exists():
        return json.loads((out / "homography_info.json").read_text())
    Hs = np.load(out / "homographies.npz")["H"]
    n = len(Hs)
    f_cfg = dataclasses.replace(config.FUNDAMENTAL, coherent_parallax=False)
    F = np.full((n, 3, 3), np.nan)
    f_status = np.full(n, ep.F_STATUS.index("first_frame"), np.int8)
    sift = cv2.SIFT_create(**SIFT)
    prev, t = None, -1
    t0 = time.perf_counter()
    with av.open(str(vsibench.video_path({"dataset": ds, "scene_name": sc}))) as c:
        s = c.streams.video[0]
        s.thread_type, s.thread_count = "AUTO", 2
        for t, fr in enumerate(c.decode(s)):
            grey = cv2.cvtColor(fr.to_ndarray(format="rgb24"), cv2.COLOR_RGB2GRAY)
            Hh, W = grey.shape
            pts, desc = features(sift, grey)
            if prev is not None:
                pairs = match(prev[1], desc)
                ref, cur = prev[0][pairs[:, 0]].astype(np.float64), pts[pairs[:, 1]].astype(np.float64)
                f = ep.fit_fundamental_points(cur, ref, Hs[t], W, Hh, f_cfg)
                F[t], f_status[t] = f["F"], ep.F_STATUS.index(f["status"])
            prev = (pts, desc)
    if t + 1 != n:
        raise RuntimeError(f"{video}: decoded {t + 1} frames, H has {n}")
    np.savez_compressed(out / "fundamentals_nocoh.npz", F=F, status=f_status)
    info = json.loads((out / "homography_info.json").read_text())
    info = {**info, "summary": {**info["summary"], "nocoh_f_status_counts":
                                {s_: int((f_status[1:] == i).sum()) for i, s_ in enumerate(ep.F_STATUS)},
                                "nocoh_sec": round(time.perf_counter() - t0, 1)}}
    return info


def _one(job):
    video, force = job
    cv2.setNumThreads(1)
    t0 = time.time()
    try:
        info = build(video, force=force)
    except Exception as exc:
        return f"{video}: FAILED {type(exc).__name__}: {exc}"
    s = info["summary"]
    return (f"{video}: {s['n_frames']} frames, fitted {s['fitted']}, median matches {s['median_matches']:.0f}, "
            f"timing {info['timing_sec']}, {time.time() - t0:.0f}s")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos-file", default=str(DEV))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    videos = Path(a.videos_file).read_text().split()
    if not set(videos) <= set(DEV.read_text().split()):
        sys.exit("refusing: development videos only")
    # longest first, so the pool is not left waiting on one long video at the end
    videos.sort(key=lambda v: -len(hg.load(*v.split("/"), root=hg.REPO / "results" / "homography")["H"]))
    t0 = time.time()
    if a.workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as pool:
            for i, msg in enumerate(pool.map(_one, [(v, a.force) for v in videos]), 1):
                print(f"[{i}/{len(videos)}] {msg}", flush=True)
    else:
        for i, v in enumerate(videos, 1):
            print(f"[{i}/{len(videos)}] {_one((v, a.force))}", flush=True)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
