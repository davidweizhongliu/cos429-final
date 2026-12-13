#!/usr/bin/env python
"""Synthetic tests for holdstill/epipolar.py (Step 3): known 3D scenes and camera motions, no real video.

A pinhole camera (f = 500 px, 640 x 480) sees a scene of known depth. For every 8x8 cell centre of frame t the true
point in frame t-1 is computed from the depth and the camera motion; vectors are rounded to quarter pixels like
H.264, and 15% of cells get random "flat area" vectors. The dominant homography is fitted exactly as Step 2 does
(homography.fit_homography), then the epipole. The true epipole in frame t is K T (X_t = R X_{t-1} + T).

Scenarios: forward translation, sideways translation (epipole at infinity), pure rotation (no parallax: must skip),
multiple depth planes, an independently moving object in a translating scene (epipole still right, object off its
lines), and an independently moving object with a rotating camera (one object's motion only: must skip).
Pass: the right status and, with an epipole, static points close to their epipolar lines (median <= 0.5 px, 90th pct
<= 1 px), moving-object points >= 2 px off (median), and the line direction at static points within 5 deg of the
true one (90th pct). Not for several planes: there Step 2's RANSAC homography mixes the planes instead of being one
plane's homography, so the residual lines meet near, not at, the true epipole (and fit the residuals better than it).

    python holdstill/test_epipolar.py       # writes results/epipolar/_checks/synthetic_tests.json
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "holdstill"))
import config  # noqa: E402
import epipolar as ep  # noqa: E402
import homography as hg  # noqa: E402

W, H, F = 640, 480, 500.0
K = np.array([[F, 0, W / 2 - 0.5], [0, F, H / 2 - 0.5], [0, 0, 1]])
OUT = REPO / "results" / "epipolar" / "_checks"


def rot(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0):
    y, p, r = np.deg2rad([yaw_deg, pitch_deg, roll_deg])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


def smooth(seed, lo, hi):
    rng = np.random.default_rng(seed)
    z = cv2.resize(rng.random((4, 5)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    z = (z - z.min()) / (z.max() - z.min())
    return lo + (hi - lo) * z


def correspondences(depth, R, T, moving=None, seed=0, noise_share=0.15):
    """cur (cell centres of frame t), ref (where they were in frame t-1), and which cells are on a moving object."""
    xs, ys = np.meshgrid(np.arange(W // 8) * 8 + 3.5, np.arange(H // 8) * 8 + 3.5)
    cur = np.column_stack([xs.ravel(), ys.ravel()])
    Z = depth[cur[:, 1].astype(int), cur[:, 0].astype(int)]
    X_t = (np.column_stack([cur, np.ones(len(cur))]) @ np.linalg.inv(K).T) * Z[:, None]
    X_prev = (X_t - T) @ R  # R^T (X_t - T), row-wise
    p = X_prev @ K.T
    ref = p[:, :2] / p[:, 2:3]
    obj = np.zeros(len(cur), bool)
    if moving is not None:
        (x0, y0, x1, y1), (dx, dy) = moving
        obj = (cur[:, 0] >= x0) & (cur[:, 0] < x1) & (cur[:, 1] >= y0) & (cur[:, 1] < y1)
        ref[obj] -= (dx, dy)  # the object moved by (dx, dy) on screen on top of the camera's motion
    rng = np.random.default_rng(seed)
    mv = np.round((ref - cur) * 4) / 4  # quarter-pel vectors
    noisy = rng.random(len(cur)) < noise_share
    mv[noisy] += rng.uniform(-4, 4, (int(noisy.sum()), 2))
    ref = cur + mv
    inside = (ref[:, 0] >= -0.5) & (ref[:, 0] <= W - 0.5) & (ref[:, 1] >= -0.5) & (ref[:, 1] <= H - 0.5)
    return cur[inside], ref[inside], obj[inside], noisy[inside]


def angle_to_truth(e, T):
    a, b = np.linalg.inv(K) @ e, T
    return float(np.rad2deg(np.arccos(np.clip(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)), 0, 1))))


def run(name, depth, R, T, expect, moving=None, seed=0):
    cur, ref, obj, noisy = correspondences(depth, R, T, moving, seed)
    Hm, _ = hg.fit_homography(cur, ref, config.HOMOGRAPHY_FIT)
    pred = hg.apply_homography(Hm, ref)
    f = ep.fit_frame(cur, pred, W, H, True, config.EPIPOLAR, seed=seed)
    res = {"name": name, "status": f["status"], **{k: (float(f[k]) if np.isscalar(f[k]) else None)
                                                    for k in ep.METRICS}}
    ok = f["status"] == expect["status"] if isinstance(expect["status"], str) else f["status"] in expect["status"]
    if f["status"] == "ok" and np.linalg.norm(T) > 0:
        res["epipole_error_deg"] = angle_to_truth(f["e"], T)  # reported; poorly constrained when lines are near-parallel
        res["kind"] = ep.kind(f["e"], W, H)
        # what the use depends on: the direction of each static point's epipolar line
        static = ~obj & ~noisy
        e_true = K @ T
        s_est = ep._sin_angles(f["e"][None], pred[static], (e_true[:2][None] - e_true[2] * pred[static]))[0]
        res["line_direction_error_p90_deg"] = float(np.rad2deg(np.arcsin(np.clip(np.percentile(s_est, 90), 0, 1))))
        if expect.get("check_direction", True):
            ok &= res["line_direction_error_p90_deg"] <= expect.get("max_error_deg", 5.0)
        if "kind" in expect:
            ok &= res["kind"] == expect["kind"]
        r = cur - pred
        # geometry: every point's distance off its epipolar line (epipolar_residuals applies it only to significant
        # outliers, and keeps |r| for the rest; checked separately below)
        perp = ep._off_line(pred, r, f["e"], config.EPIPOLAR)
        used = ep.epipolar_residuals(pred, r, f["e"])
        mag = np.linalg.norm(r, axis=1)
        band = (mag >= config.EPIPOLAR.min_residual_px) & (mag <= config.EPIPOLAR.max_residual_px)
        ok &= bool(np.all(used <= mag + 1e-9)) and bool(np.allclose(used[~band], mag[~band]))
        res["static_median_offline_px"] = float(np.median(perp[static]))
        res["static_p90_offline_px"] = float(np.percentile(perp[static], 90))
        ok &= res["static_p90_offline_px"] <= 1.0
        res["static_median_homography_residual_px"] = float(np.median(np.linalg.norm(r[static], axis=1)))
        ok &= res["static_median_offline_px"] <= 0.5
        if obj.any():
            res["object_median_offline_px"] = float(np.median(perp[obj & ~noisy]))
            ok &= res["object_median_offline_px"] >= 2.0
    res["expect"] = expect
    res["ok"] = bool(ok)
    return res


def main():
    I3 = np.eye(3)
    room = smooth(1, 1.5, 6.0)
    planes = np.select([np.arange(W)[None].repeat(H, 0) < 213, np.arange(W)[None].repeat(H, 0) < 426],
                       [np.full((H, W), 1.5), np.full((H, W), 3.0)], np.full((H, W), 6.0))
    obj = ((260, 180, 400, 300), (5.0, -3.0))
    results = [
        run("forward translation", room, rot(0.2, 0.1), np.array([0, 0, -0.08]), {"status": "ok", "kind": "inside"}),
        run("sideways translation (epipole at infinity)", room, rot(0.3), np.array([-0.06, 0, 0]),
            {"status": "ok", "kind": "far"}, seed=1),
        run("pure rotation (no parallax: skip)", room, rot(1.0, 0.5, 0.2), np.zeros(3),
            {"status": ("few_outliers",)}, seed=2),
        run("multiple depth planes (1.5 / 3 / 6 m), diagonal motion, + moving object", planes, rot(0.2),
            np.array([0.04, 0.0, -0.04]), {"status": "ok", "check_direction": False}, moving=obj, seed=3),
        run("moving object in a translating scene", room, rot(0.2), np.array([0, 0, -0.08]), {"status": "ok"},
            moving=obj, seed=4),
        run("moving object, rotating camera (one object's motion only: skip)", room, rot(1.0), np.zeros(3),
            {"status": ("low_coverage", "few_outliers", "low_inlier_ratio")}, moving=obj, seed=5),
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "synthetic_tests.json").write_text(json.dumps(results, indent=1))
    for r in results:
        extra = ", ".join(f"{k}={r[k]:.2f}" if isinstance(r[k], float) else f"{k}={r[k]}" for k in
                          ("epipole_error_deg", "line_direction_error_p90_deg", "kind", "static_median_homography_residual_px",
                           "static_median_offline_px", "static_p90_offline_px", "object_median_offline_px", "n_outliers", "inlier_ratio",
                           "cell_coverage") if k in r and r[k] is not None)
        print(f"{'pass' if r['ok'] else 'FAIL'}  {r['name']:62s} {r['status']:15s} {extra}")
    print("all pass:", all(r["ok"] for r in results))


if __name__ == "__main__":
    main()
