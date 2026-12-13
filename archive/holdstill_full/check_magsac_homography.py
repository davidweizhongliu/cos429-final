"""Compare the Step 2 homography fits made with RANSAC (results/homography) and MAGSAC++ (results/homography_magsac,
built with HOLDSTILL_HOMOGRAPHY_METHOD=magsac HOLDSTILL_HOMOGRAPHY_ROOT=...) on the dev videos.

Per fit: trusted share under the default TrustConfig, which trust checks fail, inlier ratio, median inlier and all-point
reprojection error, fit time. Writes results/homography_magsac/_checks/ransac_vs_magsac.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import homography as hg  # noqa: E402

REPO = HERE.parent
ROOTS = {"ransac": REPO / "results" / "homography", "magsac": REPO / "results" / "homography_magsac",
         "magsac1": REPO / "results" / "homography_magsac1"}


def main():
    vids = [v.split("/") for v in (HERE / "splits" / "dev_videos.txt").read_text().split()]
    out = {}
    for name, root in ROOTS.items():
        tr, fails, ir, ie, me, fit, steps, frames = [], {}, [], [], [], 0.0, 0, 0
        per_video = {}
        for ds, sc in vids:
            rec = hg.load(ds, sc, root=root)
            info = json.loads((hg.out_dir(ds, sc, root) / "homography_info.json").read_text())
            t = rec["trusted"][1:]  # frame 0 has no previous frame
            tr.append(t)
            for k, v in rec["failures"].items():
                fails[k] = fails.get(k, 0) + int(v[1:].sum())
            ok = rec["status"][1:] == 0
            ir.append(rec["inlier_ratio"][1:][ok]); ie.append(rec["median_inlier_error"][1:][ok])
            me.append(rec["median_error"][1:][ok])
            fit += info["timing_sec"]["fit"]; steps += len(t); frames += len(rec["trusted"])
            per_video[f"{ds}/{sc}"] = float(t.mean())
        t = np.concatenate(tr)
        out[name] = {
            "steps": steps, "trusted_share": float(t.mean()),
            "median_video_trusted_share": float(np.median(list(per_video.values()))),
            "trust_failures_share": {k: v / steps for k, v in sorted(fails.items(), key=lambda kv: -kv[1])},
            "median_inlier_ratio": float(np.nanmedian(np.concatenate(ir))),
            "median_inlier_error_px": float(np.nanmedian(np.concatenate(ie))),
            "median_all_point_error_px": float(np.nanmedian(np.concatenate(me))),
            "fit_ms_per_frame": 1000 * fit / frames, "per_video_trusted_share": per_video}
    a, b = out["ransac"]["per_video_trusted_share"], out["magsac"]["per_video_trusted_share"]
    d = np.array([b[k] - a[k] for k in a])
    out["per_video_trusted_change"] = {"median": float(np.median(d)), "min": float(d.min()), "max": float(d.max()),
                                       "n_better": int((d > 0.005).sum()), "n_worse": int((d < -0.005).sum())}
    p = ROOTS["magsac"] / "_checks" / "ransac_vs_magsac.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    for name in ROOTS:
        o = {k: v for k, v in out[name].items() if k != "per_video_trusted_share"}
        print(name, json.dumps(o, indent=1))
    print(out["per_video_trusted_change"])


if __name__ == "__main__":
    main()
