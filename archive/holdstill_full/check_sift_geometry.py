"""Codec motion vectors vs SIFT matches as the source of H and F, on every consecutive frame step (dev videos).

Same estimators for both (H: RANSAC 2 px, F: MAGSAC++ 1 px with coherent parallax evidence); only the points differ.
Reads results/homography (codec H), results/homography_sift (SIFT H and F, sift_geometry.py); fits codec F here.
Writes results/homography_sift/_checks/codec_vs_sift.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config  # noqa: E402
import epipolar as ep  # noqa: E402
import geometry_encode  # noqa: E402
import homography as hg  # noqa: E402

REPO = HERE.parent
ROOTS = {"codec": REPO / "results" / "homography", "sift": REPO / "results" / "homography_sift"}
FOV_DEG = 60.0


def one(video):
    import cv2
    cv2.setNumThreads(1)
    ds, sc = video.split("/")
    recs = {k: hg.load(ds, sc, root=r) for k, r in ROOTS.items()}
    mv = dict(np.load(geometry_encode.out_dir(ds, sc) / "motion_vectors.npz"))
    W, Hh = int(recs["codec"]["width"]), int(recs["codec"]["height"])
    n = len(recs["codec"]["H"])
    f_px = W / (2 * np.tan(np.deg2rad(FOV_DEG) / 2))
    sf = np.load(ROOTS["sift"] / ds / sc / "fundamentals_nocoh.npz")  # SIFT F without the coherence filter
    F = {"sift": sf["F"], "codec": np.full((n, 3, 3), np.nan)}
    st = {"sift": np.array([ep.F_STATUS[i] for i in sf["status"]]), "codec": np.array(["first_frame"] * n, object)}
    t0 = time.perf_counter()
    for t in range(1, n):
        f = ep.fit_fundamental(mv, recs["codec"], t)
        F["codec"][t], st["codec"][t] = f["F"], f["status"]
    codec_f_sec = time.perf_counter() - t0
    out = {"video": video, "n_steps": n - 1, "codec_f_sec": codec_f_sec}
    e = {}
    for k in ROOTS:
        r = recs[k]
        ok = r["status"][1:] == 0
        out[k] = {"fitted": int(ok.sum()), "trusted": int(r["trusted"][1:].sum()),
                  "n_points": r["n_total"][1:].tolist(), "inlier_ratio": r["inlier_ratio"][1:].tolist(),
                  "inlier_err": r["median_inlier_error"][1:].tolist(),
                  "f_status": {s: int((st[k][1:] == s).sum()) for s in ep.F_STATUS}}
        valid = st[k] == "ok"
        e[k] = np.array([ep.f_epipole(F[k][t]) if valid[t] else np.full(3, np.nan) for t in range(n)])
        stab = [ep._ray_angle_deg(e[k][t - 1], e[k][t], f_px, W / 2, Hh / 2)
                for t in range(2, n) if valid[t - 1] and valid[t]]
        out[k]["f_stability_deg"] = stab
    both = (st["codec"] == "ok") & (st["sift"] == "ok")
    out["f_agree_deg"] = [ep._ray_angle_deg(e["codec"][t], e["sift"][t], f_px, W / 2, Hh / 2)
                          for t in np.flatnonzero(both)]
    # H agreement: where both fitted, mean displacement between the two H over a frame grid (px)
    g = np.stack(np.meshgrid(np.linspace(0, W - 1, 9), np.linspace(0, Hh - 1, 7)), -1).reshape(-1, 2)
    hd = []
    for t in range(1, n):
        A, B = recs["codec"]["H"][t], recs["sift"]["H"][t]
        if np.all(np.isfinite(A)) and np.all(np.isfinite(B)):
            hd.append(float(np.mean(np.linalg.norm(hg.apply_homography(A, g) - hg.apply_homography(B, g), axis=1))))
    out["h_disagree_px"] = hd
    info = json.loads((ROOTS["sift"] / ds / sc / "homography_info.json").read_text())
    out["sift_timing"] = info["timing_sec"]
    cinfo = json.loads((ROOTS["codec"] / ds / sc / "homography_info.json").read_text())
    out["codec_h_sec"] = cinfo["timing_sec"]["fit"]
    return out


def med(x):
    x = np.asarray([v for v in x if v == v], float)
    return float(np.median(x)) if len(x) else None


def main():
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    videos = (HERE / "splits" / "dev_videos.txt").read_text().split()
    with ProcessPoolExecutor(40, mp_context=mp.get_context("spawn")) as pool:
        res = list(pool.map(one, videos))
    steps = sum(r["n_steps"] for r in res)
    rep = {"n_videos": len(res), "steps": steps}
    for k in ROOTS:
        cat = lambda key: [v for r in res for v in r[k][key]]  # noqa: E731
        fs = {}
        for r in res:
            for s, c in r[k]["f_status"].items():
                fs[s] = fs.get(s, 0) + c
        rep[k] = {"h_fitted_share": sum(r[k]["fitted"] for r in res) / steps,
                  "h_trusted_share_default_trust": sum(r[k]["trusted"] for r in res) / steps,
                  "h_points_median": med(cat("n_points")), "h_inlier_ratio_median": med(cat("inlier_ratio")),
                  "h_inlier_error_median_px": med(cat("inlier_err")),
                  "f_valid_share": fs.get("ok", 0) / steps,
                  "f_status_share": {s: c / steps for s, c in fs.items() if c},
                  "f_frame_to_frame_epipole_deg_median": med(cat("f_stability_deg"))}
    rep["f_epipole_agreement_deg_median"] = med([v for r in res for v in r["f_agree_deg"]])
    rep["f_both_valid_share"] = len([v for r in res for v in r["f_agree_deg"]]) / steps
    hd = [v for r in res for v in r["h_disagree_px"]]
    rep["h_disagreement_px"] = {"median": med(hd), "p90": float(np.percentile(hd, 90)),
                                "share_over_2px": float(np.mean(np.asarray(hd) > 2))}
    frames = steps + len(res)
    tm = {k: sum(r["sift_timing"][k] for r in res) for k in res[0]["sift_timing"]}
    rep["ms_per_frame"] = {
        "codec": {"h_fit": 1e3 * sum(r["codec_h_sec"] for r in res) / frames,
                  "f_fit_every_frame": 1e3 * sum(r["codec_f_sec"] for r in res) / frames},
        "sift": {k: 1e3 * v / frames for k, v in tm.items()}}
    out = ROOTS["sift"] / "_checks" / "codec_vs_sift.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
