#!/usr/bin/env python
"""Estimate, trust and compose per-frame camera homographies from the geometry re-encode's motion vectors (Step 2).

Input: results/geometry/<dataset>/<scene>/motion_vectors.npz (geometry_encode.py), where every vector of frame t
points to frame t-1. Mage is not involved here.

Conventions
-----------
- Frames are numbered as in Mage and results/geometry (presentation order). Frame 0 is the only I-frame and has no
  homography.
- ``H[t]`` maps frame t-1 to frame t:  x_t ~ H[t] @ x_{t-1}  (homogeneous, normalised so H[2, 2] = 1).
- Coordinates are original-video pixels with the origin at the *centre* of the top-left pixel, as OpenCV uses
  (``cv2.warpPerspective(frame_prev, H[t], (W, H))`` lines frame t-1 up with frame t). FFmpeg's block centres are
  given with the origin at the pixel corner, so 0.5 px is subtracted.
- One correspondence per 8x8 sub-block: a 16x16 vector gives 4 point pairs, a 16x8 vector 2, an 8x8 vector 1. Every
  8x8 area of the frame then weighs the same, however the encoder partitioned it.
- Correspondences whose reference point lies outside frame t-1 are dropped (H.264 may point into padded border).

Fitting vs trust
----------------
Fitting (``compute_video_homographies``, settings ``config.FitConfig``) records, per frame:

    status               0 fitted, 1 first frame, 2 too few points, 3 OpenCV returned nothing
    n_vectors            motion vectors exported for the frame
    n_total              correspondences considered (8x8 sub-blocks with the reference inside the frame)
    n_out_of_frame       sub-blocks dropped because their reference was outside the frame
    n_inliers            correspondences supporting the homography (RANSAC inliers)
    inlier_ratio         n_inliers / n_total
    inlier_coverage      fraction of the frame's macroblocks containing at least one inlier
    inlier_cell_coverage fraction of FitConfig.coverage_grid cells with >= cell_min_mb_fraction of their
                         macroblocks holding an inlier (spread over the frame)
    median_inlier_error  median reprojection error over inliers (px)
    median_error         median reprojection error over all correspondences (px)
    p90_error            90th percentile of the same
    intra_share          fraction of macroblocks without a vector (intra-coded)
    det                  determinant of H's upper-left 2x2 (area scale)
    max_perspective      max |w - 1| over the four frame corners (projective distortion)
    orientation_ok       H maps the frame to a convex quadrilateral with the same orientation (no flip)
    shift_px             displacement of the frame centre under H (camera speed, px/frame)

Trust (``trust_failures`` / ``is_trusted``, settings ``config.TrustConfig``) is computed from those numbers when
results are loaded (``load``), never stored as the truth, so trust thresholds can change without refitting.
``trust_failures`` gives every reason a frame fails (several can apply).

Chaining (``chain_homographies``) composes per-frame homographies between any two frames and refuses: invalid
indices, missing steps, untrusted steps (unless asked not to), numerically degenerate steps or results (non-finite,
ill-conditioned, extreme area scale, points sent to infinity / behind the camera, flips).

Cache
-----
Per video: results/homography/<dataset>/<scene>/homographies.npz (H, the arrays above, width, height) and
homography_info.json (fit settings, source provenance, summary under the default trust config, timing). A cached fit
is reused only if the homography version, the FitConfig and the source geometry (geometry_version, its creation
time, and motion_vectors.npz size + modification time) all match; the source file's sha256 is recorded too.

Run from the repo root with the mage env (`source holdstill/slurm/env.sh`):

    python holdstill/homography.py --videos-file holdstill/splits/dev_videos.txt --workers 8
"""

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "holdstill"))
sys.path.insert(0, str(REPO / "scripts" / "evaluation"))

import config  # noqa: E402
import geometry_encode  # noqa: E402
import vsibench  # noqa: E402

# HOLDSTILL_HOMOGRAPHY_ROOT / HOLDSTILL_HOMOGRAPHY_METHOD: an alternative fit (e.g. MAGSAC++) in its own cache, read by
# every script (and their worker processes) of a run; unset = the default RANSAC fits in results/homography
HOMOGRAPHY_ROOT = Path(os.environ.get("HOLDSTILL_HOMOGRAPHY_ROOT", str(REPO / "results" / "homography")))
HOMOGRAPHY_VERSION = 2
STATUS = {0: "fitted", 1: "first_frame", 2: "too_few_points", 3: "fit_failed"}
METRICS = ("n_vectors", "n_total", "n_out_of_frame", "n_inliers", "inlier_ratio", "inlier_coverage",
           "inlier_cell_coverage", "median_inlier_error", "median_error", "p90_error", "intra_share", "det",
           "max_perspective", "orientation_ok", "shift_px")
TRUST_REASONS = ("not_fitted", "few_inliers", "low_inlier_ratio", "low_cell_coverage", "low_inlier_coverage",
                 "high_median_error", "high_median_inlier_error", "bad_det", "high_perspective", "flipped")


# ------------------------------------------------------------------------------------------------ correspondences
def get_correspondences(mv: dict, t: int, width: int, height: int):
    """Point pairs of frame t, as (current (N, 2), reference (N, 2), n_vectors, n_out_of_frame).

    current = sub-block centre in frame t, reference = where it came from in frame t-1 (pixel-centre coordinates).
    """
    s = slice(int(mv["frame_offsets"][t]), int(mv["frame_offsets"][t + 1]))
    keep = mv["source"][s] == -1  # list 0 = previous frame (all of them, in the geometry encode)
    w = mv["w"][s][keep].astype(np.float64)
    h = mv["h"][s][keep].astype(np.float64)
    cx = mv["dst_x"][s][keep].astype(np.float64)
    cy = mv["dst_y"][s][keep].astype(np.float64)
    scale = mv["motion_scale"][s][keep].astype(np.float64)
    dx = mv["motion_x"][s][keep] / scale
    dy = mv["motion_y"][s][keep] / scale
    n_vectors = int(keep.sum())
    if n_vectors == 0:
        return np.zeros((0, 2)), np.zeros((0, 2)), 0, 0

    # split each block into 8x8 sub-blocks (blocks smaller than 8 px on a side stay whole on that side)
    nx = np.maximum(w // 8, 1).astype(np.int64)
    ny = np.maximum(h // 8, 1).astype(np.int64)
    reps = nx * ny
    blk = np.repeat(np.arange(n_vectors), reps)
    k = np.arange(reps.sum()) - np.repeat(np.cumsum(reps) - reps, reps)  # index of the sub-block within its block
    ix, iy = k % nx[blk], k // nx[blk]
    sub_w, sub_h = w[blk] / nx[blk], h[blk] / ny[blk]
    x = cx[blk] - w[blk] / 2 + sub_w * (ix + 0.5) - 0.5  # FFmpeg centre (pixel-corner origin) -> pixel-centre origin
    y = cy[blk] - h[blk] / 2 + sub_h * (iy + 0.5) - 0.5
    cur = np.column_stack([x, y])
    ref = cur + np.column_stack([dx[blk], dy[blk]])

    inside = (ref[:, 0] >= -0.5) & (ref[:, 0] <= width - 0.5) & (ref[:, 1] >= -0.5) & (ref[:, 1] <= height - 0.5)
    return cur[inside], ref[inside], n_vectors, int((~inside).sum())


# ---------------------------------------------------------------------------------------------------- geometry
def apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Map (N, 2) points with H."""
    p = np.column_stack([pts, np.ones(len(pts))]) @ H.T
    return p[:, :2] / p[:, 2:3]


def reprojection_errors(H: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Distance (px) between H(src) and dst, per point."""
    return np.linalg.norm(apply_homography(H, src) - dst, axis=1)


def _corners(width: int, height: int) -> np.ndarray:
    return np.array([[-0.5, -0.5], [width - 0.5, -0.5], [width - 0.5, height - 0.5], [-0.5, height - 0.5]])


def _corner_geometry(H: np.ndarray, width: int, height: int):
    """(w at the four corners, convex-and-same-orientation flag) for the frame outline mapped by H."""
    c = _corners(width, height)
    w = np.column_stack([c, np.ones(4)]) @ H[2]
    if np.any(w <= 0):
        return w, False
    q = apply_homography(H, c)
    e = np.roll(q, -1, axis=0) - q  # edges of the mapped quadrilateral
    turn = e[:, 0] * np.roll(e, -1, axis=0)[:, 1] - e[:, 1] * np.roll(e, -1, axis=0)[:, 0]
    return w, bool(np.all(turn > 0))  # image y points down: the identity gives positive turns


def fit_homography(cur: np.ndarray, ref: np.ndarray, cfg: config.FitConfig):
    """Homography mapping ref (frame t-1) to cur (frame t) with RANSAC (default) or MAGSAC++ (cfg.method).
    Returns (H or None, inlier mask or None).

    OpenCV's RANSAC refines the winning model on all its inliers (Levenberg-Marquardt) before returning; USAC_MAGSAC
    weights points by their residual (no hard threshold inside; ransac_threshold_px bounds the noise scale and
    defines the returned inlier mask).
    """
    if len(cur) < max(cfg.min_points, 4):
        return None, None
    method = {"ransac": cv2.RANSAC, "magsac": cv2.USAC_MAGSAC}[cfg.method]
    H, mask = cv2.findHomography(ref.astype(np.float32), cur.astype(np.float32), method,
                                 cfg.ransac_threshold_px, maxIters=cfg.ransac_max_iters,
                                 confidence=cfg.ransac_confidence)
    if H is None or not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-12:
        return None, None
    return H / H[2, 2], mask.ravel().astype(bool)


def validate_homography(H, cur, ref, inliers, width, height, intra_share, cfg: config.FitConfig) -> dict:
    """The per-frame numbers listed in the module docstring (everything except status and n_vectors)."""
    err = reprojection_errors(H, ref, cur)
    mb_rows, mb_cols = (height + 15) // 16, (width + 15) // 16
    mb = np.zeros((mb_rows, mb_cols), dtype=bool)
    pin = cur[inliers]
    mb[np.clip((pin[:, 1] + 0.5) // 16, 0, mb_rows - 1).astype(int),
       np.clip((pin[:, 0] + 0.5) // 16, 0, mb_cols - 1).astype(int)] = True
    gr, gc = cfg.coverage_grid
    r_edges = np.linspace(0, mb_rows, gr + 1).round().astype(int)
    c_edges = np.linspace(0, mb_cols, gc + 1).round().astype(int)
    cells = [mb[r_edges[i]:r_edges[i + 1], c_edges[j]:c_edges[j + 1]].mean() >= cfg.cell_min_mb_fraction
             for i in range(gr) for j in range(gc)]
    w, orientation_ok = _corner_geometry(H, width, height)
    centre = np.array([[(width - 1) / 2, (height - 1) / 2]])
    return {
        "n_total": len(cur),
        "n_inliers": int(inliers.sum()),
        "inlier_ratio": float(inliers.mean()),
        "inlier_coverage": float(mb.mean()),
        "inlier_cell_coverage": float(np.mean(cells)),
        "median_inlier_error": float(np.median(err[inliers])) if inliers.any() else np.nan,
        "median_error": float(np.median(err)),
        "p90_error": float(np.percentile(err, 90)),
        "intra_share": intra_share,
        "det": float(np.linalg.det(H[:2, :2])),
        "max_perspective": float(np.max(np.abs(w - 1))),
        "orientation_ok": orientation_ok,
        "shift_px": float(np.linalg.norm(apply_homography(H, centre) - centre)) if orientation_ok else np.nan,
    }


# ------------------------------------------------------------------------------------------------------- trust
def trust_failures(m: dict, cfg: config.TrustConfig = config.HOMOGRAPHY_TRUST) -> dict:
    """{reason: bool array (True = fails for this reason)} for every frame; reasons in TRUST_REASONS order.

    Works on one video's arrays (as saved / loaded). Frames that were not fitted fail only "not_fitted".
    """
    a = {k: np.asarray(m[k]) for k in METRICS + ("status",)}
    fitted = a["status"] == 0
    with np.errstate(invalid="ignore"):
        f = {
            "not_fitted": ~fitted,
            "few_inliers": a["n_inliers"] < cfg.min_inliers,
            "low_inlier_ratio": a["inlier_ratio"] < cfg.min_inlier_ratio,
            "low_cell_coverage": a["inlier_cell_coverage"] < cfg.min_cell_coverage,
            "low_inlier_coverage": a["inlier_coverage"] < cfg.min_inlier_coverage,
            "high_median_error": a["median_error"] > cfg.max_median_error_px,
            "high_median_inlier_error": a["median_inlier_error"] > cfg.max_median_inlier_error_px,
            "bad_det": (a["det"] < cfg.det_range[0]) | (a["det"] > cfg.det_range[1]),
            "high_perspective": a["max_perspective"] > cfg.max_perspective,
            "flipped": ~a["orientation_ok"].astype(bool),
        }
    for k in TRUST_REASONS[1:]:
        f[k] = f[k] & fitted
    return f


def is_trusted(m: dict, cfg: config.TrustConfig = config.HOMOGRAPHY_TRUST) -> np.ndarray:
    """Per-frame trust (bool array): fitted and failing no criterion."""
    return ~np.any(np.stack(list(trust_failures(m, cfg).values())), axis=0)


def check_transform(M: np.ndarray, width: int, height: int, cfg: config.TrustConfig = config.HOMOGRAPHY_TRUST):
    """None if M is a usable frame-to-frame transform, else a short reason (used for chains and their steps)."""
    if M is None or M.shape != (3, 3) or not np.all(np.isfinite(M)):
        return "non_finite"
    if abs(M[2, 2]) < 1e-12:
        return "degenerate"
    M = M / M[2, 2]
    # condition number in coordinates normalised to [-1, 1] (Hartley): in pixel units a plain shift of t px already
    # has cond ~ t^2, which says nothing about degeneracy
    T = np.array([[2.0 / width, 0, -1 + 1.0 / width], [0, 2.0 / height, -1 + 1.0 / height], [0, 0, 1]])
    cond = np.linalg.cond(T @ M @ np.linalg.inv(T))
    if not np.isfinite(cond) or cond > cfg.chain_max_cond:
        return "ill_conditioned"
    det = float(np.linalg.det(M[:2, :2]))
    if det <= 0:
        return "flipped"  # a reflection (or worse): say so rather than "extreme_scale"
    if not (cfg.chain_det_range[0] <= det <= cfg.chain_det_range[1]):
        return "extreme_scale"
    w, convex = _corner_geometry(M, width, height)
    if np.any(w <= 0):
        return "corner_at_infinity"
    if np.max(np.abs(w - 1)) > cfg.chain_max_perspective:
        return "extreme_perspective"
    if not convex:
        return "flipped"
    return None


# --------------------------------------------------------------------------------------------------- per video
def compute_video_homographies(mv: dict, width: int, height: int, cfg: config.FitConfig = config.HOMOGRAPHY_FIT):
    """H (n, 3, 3), NaN where not fitted, and the per-frame arrays of the module docstring (no trust)."""
    n = len(mv["frame_offsets"]) - 1
    Hs = np.full((n, 3, 3), np.nan)
    out = {"status": np.zeros(n, dtype=np.int8)}
    for k in METRICS:
        out[k] = np.zeros(n, dtype=bool) if k == "orientation_ok" else np.full(n, np.nan)
    intra = mv["intra_mb"].reshape(n, -1).mean(axis=1)
    out["status"][0] = 1
    out["intra_share"][:] = intra
    for t in range(1, n):
        cur, ref, n_vec, n_out = get_correspondences(mv, t, width, height)
        out["n_vectors"][t], out["n_total"][t], out["n_out_of_frame"][t] = n_vec, len(cur), n_out
        H, inliers = fit_homography(cur, ref, cfg)
        if H is None:
            out["status"][t] = 2 if len(cur) < max(cfg.min_points, 4) else 3
            continue
        Hs[t] = H
        for k, v in validate_homography(H, cur, ref, inliers, width, height, float(intra[t]), cfg).items():
            out[k][t] = v
    return Hs, out


# ----------------------------------------------------------------------------------------------------- chaining
def compose_homographies(homographies) -> np.ndarray:
    """Product of homographies applied in list order: first element first (returns H_last @ ... @ H_first).

    Raw composition, no checks; use chain_homographies for anything that will be used.
    """
    M = np.eye(3)
    for H in homographies:
        M = H @ M
    return M / M[2, 2]


@dataclass
class Chain:
    M: np.ndarray  # maps frame a to frame b; NaN unless ok
    ok: bool
    reason: str | None  # None if ok, else why the chain is refused
    n_steps: int
    n_untrusted: int  # untrusted steps in the chain (also counted when require_trusted=False)


def _is_index(x) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def chain_homographies(rec: dict, a, b, cfg: config.TrustConfig = config.HOMOGRAPHY_TRUST,
                       require_trusted: bool = True) -> Chain:
    """Transform from frame a to frame b (either order) by chaining per-frame homographies, with checks.

    rec: one video as returned by ``load`` (needs H, trusted, width, height).
    a < b: H[b] @ ... @ H[a + 1].  a > b: the inverse of the a <- b chain.  a == b: identity.
    Refused (ok False, M NaN), checked in this order: invalid_index (not an integer frame id inside the video),
    missing_step (a step was never fitted), untrusted_step (a step is untrusted; skipped if require_trusted=False),
    degenerate_step (a step fails check_transform), then the chain's own check_transform reason.
    """
    H, trusted, width, height = rec["H"], rec["trusted"], int(rec["width"]), int(rec["height"])
    nan = np.full((3, 3), np.nan)
    if not (_is_index(a) and _is_index(b)) or not (0 <= a < len(H) and 0 <= b < len(H)):
        return Chain(nan, False, "invalid_index", 0, 0)
    if a == b:
        return Chain(np.eye(3), True, None, 0, 0)
    lo, hi = int(min(a, b)), int(max(a, b))
    steps = H[lo + 1:hi + 1]
    n_untrusted = int((~trusted[lo + 1:hi + 1]).sum())
    if not np.all(np.isfinite(steps)):
        return Chain(nan, False, "missing_step", hi - lo, n_untrusted)
    if require_trusted and n_untrusted:
        return Chain(nan, False, "untrusted_step", hi - lo, n_untrusted)
    for S in steps:
        if check_transform(S, width, height, cfg) is not None:
            return Chain(nan, False, "degenerate_step", hi - lo, n_untrusted)
    M = compose_homographies(steps)
    reason = check_transform(M, width, height, cfg)
    if reason is None and a > b:
        M = np.linalg.inv(M)
        M = M / M[2, 2]
        reason = check_transform(M, width, height, cfg)
    if reason is not None:
        return Chain(nan, False, reason, hi - lo, n_untrusted)
    return Chain(M, True, None, hi - lo, n_untrusted)


# ------------------------------------------------------------------------------------------------------- files
def out_dir(dataset: str, scene: str, root: Path = HOMOGRAPHY_ROOT) -> Path:
    return root / dataset / scene


def source_provenance(dataset: str, scene: str, with_hash: bool = False) -> dict:
    """Identity of the geometry record a fit is made from (what cache validation compares)."""
    geo = geometry_encode.out_dir(dataset, scene)
    ginfo = json.loads((geo / "geometry_info.json").read_text())
    st = (geo / "motion_vectors.npz").stat()
    prov = {"geometry_dir": str(geo), "geometry_version": ginfo.get("geometry_version"),
            "geometry_created": ginfo.get("created"), "motion_vectors_size": st.st_size,
            "motion_vectors_mtime_ns": st.st_mtime_ns}
    if with_hash:
        h = hashlib.sha256()
        with open(geo / "motion_vectors.npz", "rb") as f:
            for chunk in iter(lambda: f.read(8 << 20), b""):
                h.update(chunk)
        prov["motion_vectors_sha256"] = h.hexdigest()
    return prov


def _cache_key(dataset: str, scene: str, cfg: config.FitConfig) -> dict:
    fc = cfg.to_dict()
    if fc.get("method") == "ransac":  # the default: the key existing RANSAC caches were written with
        fc.pop("method")
    return {"homography_version": HOMOGRAPHY_VERSION, "fit_config": fc,
            "source": source_provenance(dataset, scene)}


def is_complete(dataset: str, scene: str, cfg: config.FitConfig = config.HOMOGRAPHY_FIT,
                root: Path = HOMOGRAPHY_ROOT) -> bool:
    """A cached fit exists for this version, FitConfig and source geometry (TrustConfig plays no part)."""
    path = out_dir(dataset, scene, root)
    try:
        info = json.loads((path / "homography_info.json").read_text())
        key = _cache_key(dataset, scene, cfg)
    except (OSError, ValueError):
        return False
    stored = dict(info.get("cache_key", {}))
    stored["source"] = {k: v for k, v in stored.get("source", {}).items() if k != "motion_vectors_sha256"}
    return (path / "homographies.npz").exists() and stored == key


def load(dataset: str, scene: str, trust_cfg: config.TrustConfig = config.HOMOGRAPHY_TRUST,
         root: Path = HOMOGRAPHY_ROOT) -> dict:
    """One video's saved arrays plus ``trusted`` (and ``failures``) computed now under trust_cfg."""
    rec = dict(np.load(out_dir(dataset, scene, root) / "homographies.npz"))
    rec["failures"] = trust_failures(rec, trust_cfg)
    rec["trusted"] = ~np.any(np.stack(list(rec["failures"].values())), axis=0)
    return rec


def build(dataset: str, scene: str, fit_cfg: config.FitConfig = config.HOMOGRAPHY_FIT,
          root: Path = HOMOGRAPHY_ROOT, force: bool = False) -> dict:
    """Fit one video (unless a valid cache exists) and write its two files (temporary name, then rename)."""
    final = out_dir(dataset, scene, root)
    if not force and is_complete(dataset, scene, fit_cfg, root):
        return json.loads((final / "homography_info.json").read_text())
    geo = geometry_encode.out_dir(dataset, scene)
    if not geometry_encode.is_complete(geo):
        raise FileNotFoundError(f"{dataset}/{scene}: no validated geometry encode in {geo}")
    ginfo = json.loads((geo / "geometry_info.json").read_text())
    width, height = ginfo["stream_info"]["width"], ginfo["stream_info"]["height"]
    key = _cache_key(dataset, scene, fit_cfg)
    key["source"] = source_provenance(dataset, scene, with_hash=True)

    t0 = time.time()
    mv = dict(np.load(geo / "motion_vectors.npz"))
    t_load = time.time() - t0
    t0 = time.time()
    Hs, m = compute_video_homographies(mv, width, height, fit_cfg)
    t_fit = time.time() - t0
    if source_provenance(dataset, scene) != {k: v for k, v in key["source"].items() if k != "motion_vectors_sha256"}:
        raise RuntimeError(f"{dataset}/{scene}: source geometry changed while fitting")

    trusted = is_trusted(m)
    fitted = m["status"] == 0
    summary = {
        "n_frames": int(len(Hs)), "fitted": int(fitted.sum()),
        "status_counts": {STATUS[s]: int((m["status"] == s).sum()) for s in STATUS},
        "trusted_under_default_trust_config": int(trusted.sum()),
        "median_inlier_ratio": float(np.nanmedian(m["inlier_ratio"])) if fitted.any() else None,
        "median_inlier_error_px": float(np.nanmedian(m["median_inlier_error"])) if fitted.any() else None,
        "median_shift_px": float(np.nanmedian(m["shift_px"])) if fitted.any() else None,
    }
    info = {"video_id": f"{dataset}/{scene}", "width": width, "height": height, "cache_key": key,
            "default_trust_config": config.HOMOGRAPHY_TRUST.to_dict(), "summary": summary,
            "timing_sec": {"load": round(t_load, 2), "fit": round(t_fit, 2)}, "opencv": cv2.__version__,
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    final.mkdir(parents=True, exist_ok=True)
    tmp = final / f".homographies.{os.getpid()}.npz"
    np.savez_compressed(tmp, H=Hs, width=width, height=height, **m)
    os.replace(tmp, final / "homographies.npz")
    tmp = final / f".homography_info.{os.getpid()}.json"
    tmp.write_text(json.dumps(info, indent=2) + "\n")
    os.replace(tmp, final / "homography_info.json")
    return info


def _build_one(job):
    dataset, scene, force = job
    cv2.setNumThreads(1)  # one video per process
    t0 = time.time()
    try:
        info = build(dataset, scene, force=force)
    except Exception as exc:  # report and go on
        return False, f"{dataset}/{scene}: FAILED {type(exc).__name__}: {exc}"
    s = info["summary"]
    return True, (f"{dataset}/{scene}: {s['n_frames']} frames, fitted {s['fitted']}, trusted (default) "
                  f"{s['trusted_under_default_trust_config'] / max(s['n_frames'] - 1, 1):.1%}, median inlier ratio "
                  f"{s['median_inlier_ratio']:.2f}, fit {info['timing_sec']['fit']}s, {time.time() - t0:.1f}s")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--videos", nargs="+", help="<dataset>/<scene> ...")
    g.add_argument("--videos-file", help="one <dataset>/<scene> per line (e.g. holdstill/splits/dev_videos.txt)")
    g.add_argument("--questions", help="VSI-Bench config or question file; all its videos")
    p.add_argument("--ids-file", help="with --questions: keep only these question ids")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--force", action="store_true", help="refit even if a valid cached fit exists")
    args = p.parse_args()

    if args.questions:
        qs = vsibench.load_questions(args.questions, args.ids_file)
        videos = sorted({f"{q['dataset']}/{q['scene_name']}" for q in qs})
    else:
        videos = args.videos or [l.strip() for l in Path(args.videos_file).read_text().split("\n") if l.strip()]
    jobs = [(*v.split("/", 1), args.force) for v in videos]
    print(f"{len(jobs)} videos; {args.workers} worker(s); fit config {config.HOMOGRAPHY_FIT.to_dict()}", flush=True)
    t0 = time.time()
    ok_all = True
    if args.workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
            for n, (ok, line) in enumerate(pool.map(_build_one, jobs), 1):
                ok_all &= ok
                print(f"[{n}/{len(jobs)}] {line}", flush=True)
    else:
        for n, job in enumerate(jobs, 1):
            ok, line = _build_one(job)
            ok_all &= ok
            print(f"[{n}/{len(jobs)}] {line}", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)
    if not ok_all:
        sys.exit("some videos failed; see above")


if __name__ == "__main__":
    main()
