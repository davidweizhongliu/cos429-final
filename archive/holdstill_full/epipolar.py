#!/usr/bin/env python
"""Step 3: per-frame epipole from the homography's residual motion vectors (plane + parallax). Optional (Ablation 2).

Model
-----
Step 2 fits one homography H[t] per frame (frame t-1 -> t) to the codec vectors. For a static point that is not on
the homography's dominant plane, plane + parallax says

    x_t  ~  H[t] x_{t-1}  +  k * e_t        (homogeneous; k depends on the point's depth off the plane)

so its residual r = x_t - H[t](x_{t-1}) lies on the line through the predicted point p = H[t](x_{t-1}) and the
epipole e_t (the image of frame t-1's camera centre in frame t, i.e. where the camera is heading). A point that moves
by itself leaves that line. Forward motion puts e_t inside the image; sideways motion puts it far away or at infinity
(e_t = (ex, ey, 0)), which is why everything here is homogeneous.

Per frame (``fit_frame``):
  1. residuals of every 8x8 correspondence (reusing homography.get_correspondences and the cached H[t]);
  2. parallax evidence = "significant" outliers: min_residual_px <= |r| <= max_residual_px, and coherent: within
     coherence_px of the median residual of the 3x3 neighbouring cells (codec vectors in flat areas are noise with
     random directions; parallax and moving objects are smooth);
  3. two-line RANSAC: the lines (p, q) of two outliers meet at a candidate epipole (cross product, so parallel lines
     give a point at infinity); inliers = residuals within max_angle_deg of the line towards the candidate;
     refined by least squares on the inlier lines (smallest singular vector, Hartley-normalised coordinates);
  4. validation, first failure recorded as the status: the frame's homography is trusted, >= min_outliers coherent
     outliers (otherwise: not enough parallax evidence, e.g. pure rotation or a far scene), inlier lines not all alike
     (degenerate), inlier ratio, spatial coverage of the inliers (lines from all over the frame; one moving object
     covers few cells), median inlier angle. Frames that fail use Step 2 alone.

Use (``epipolar_residuals``): with a valid epipole, the part of a residual that leaves the epipolar line (its
perpendicular distance) replaces |r| as "motion not explained by the camera". This only ever replaces the motion
condition: a patch still has to be seen before (kept content) and look the same now (redundancy.py checks both),
because a point that moves along its epipolar line is indistinguishable from parallax.

Cache: results/epipolar/<dataset>/<scene>/epipoles.npz + epipolar_info.json, keyed on the version, EpipolarConfig,
TrustConfig and the cached homographies file. No depth, optical flow or learned features anywhere.

    python holdstill/epipolar.py --workers 16                 # dev videos: fit (cached), evaluate, figures
"""
import argparse
import dataclasses
import json
import os
import sys
import time
import warnings
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "holdstill"))
import config  # noqa: E402
import homography as hg  # noqa: E402

EPIPOLAR_ROOT = REPO / "results" / "epipolar"
EPIPOLAR_VERSION = 1
DEV = REPO / "holdstill" / "splits" / "dev_videos.txt"
STATUS = ("ok", "first_frame", "untrusted_homography", "few_outliers", "degenerate", "low_inlier_ratio",
          "low_coverage", "high_angle")
METRICS = ("n_points", "n_significant", "n_outliers", "n_inliers", "inlier_ratio", "cell_coverage",
           "median_angle_deg", "line_spread")
STAGES = ("residuals", "ransac", "validate")


# ------------------------------------------------------------------------------------------------- residuals
def residual_field(mv: dict, rec: dict, t: int):
    """(cur, pred) for frame t: where each 8x8 correspondence is (cur) and where H[t] puts it (pred), (N, 2) each."""
    W, Hh = int(rec["width"]), int(rec["height"])
    cur, ref, _, _ = hg.get_correspondences(mv, t, W, Hh)
    if not len(cur):
        return cur, cur
    return cur, hg.apply_homography(rec["H"][t], ref)


def coherent(cur: np.ndarray, r: np.ndarray, width: int, height: int, cfg: config.EpipolarConfig,
             only: np.ndarray | None = None) -> np.ndarray:
    """Points whose residual is within coherence_px of the median residual of the 3x3 cells around them (the
    neighbours are all vectors). only: evaluate just these points (the significant outliers); False elsewhere."""
    gw, gh = -(-width // 8), -(-height // 8)
    ix = np.clip(np.floor((cur[:, 0] + 0.5) / 8).astype(int), 0, gw - 1)
    iy = np.clip(np.floor((cur[:, 1] + 0.5) / 8).astype(int), 0, gh - 1)
    g = np.full((2, gh + 2, gw + 2), np.nan, np.float64)
    g[0, iy + 1, ix + 1], g[1, iy + 1, ix + 1] = r[:, 0], r[:, 1]
    sel = np.flatnonzero(only) if only is not None else np.arange(len(cur))
    out = np.zeros(len(cur), bool)
    if not sel.size:
        return out
    dy, dx = np.array([-1, -1, -1, 0, 0, 1, 1, 1]), np.array([-1, 0, 1, -1, 1, -1, 0, 1])
    nb = g[:, iy[sel, None] + 1 + dy, ix[sel, None] + 1 + dx]  # (2, k, 8): the neighbours only
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(nb, axis=-1)
    n_nb = np.isfinite(nb[0]).sum(-1)
    dev = np.hypot(r[sel, 0] - med[0], r[sel, 1] - med[1])
    out[sel] = (n_nb >= cfg.min_neighbours) & (dev <= cfg.coherence_px)
    return out


# ---------------------------------------------------------------------------------------------- geometry
def _hartley(p: np.ndarray):
    """Similarity T (3x3) moving points to zero mean and mean distance sqrt(2)."""
    c = p.mean(0)
    s = np.sqrt(2) / max(np.mean(np.linalg.norm(p - c, axis=1)), 1e-9)
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])


def _lines(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Homogeneous lines through p and q, scaled so (a, b) has unit norm (then l . (x, y, 1) = signed distance)."""
    ph = np.column_stack([p, np.ones(len(p))])
    qh = np.column_stack([q, np.ones(len(q))])
    L = np.cross(ph, qh)
    return L / np.maximum(np.linalg.norm(L[:, :2], axis=1, keepdims=True), 1e-12)


def _sin_angles(E: np.ndarray, p: np.ndarray, r: np.ndarray) -> np.ndarray:
    """|sin| of the angle between each residual r and the line from p towards each epipole E (k, 3) -> (k, N).
    Homogeneous: the direction towards e = (ex, ey, ew) from p is (ex, ey) - ew * p, also for ew = 0 (infinity)."""
    d = E[:, None, :2] - E[:, None, 2:3] * p[None]
    cross = np.abs(d[..., 0] * r[None, :, 1] - d[..., 1] * r[None, :, 0])
    nd = np.linalg.norm(d, axis=-1)
    nr = np.linalg.norm(r, axis=1)[None]
    return np.where(nd > 1e-12, cross / np.maximum(nd * nr, 1e-12), 0.0)


def epipolar_residuals(p: np.ndarray, r: np.ndarray, e: np.ndarray, cfg: config.EpipolarConfig = config.EPIPOLAR):
    """Per point (px): the part of residual r (at predicted point p) off the line through p and epipole e, i.e. the
    motion the camera does not explain. Only significant homography outliers (min_residual_px..max_residual_px, the
    band the epipole was fitted on) are corrected; every other point keeps |r|, as does a point within
    near_epipole_px of a finite e (its line is undefined)."""
    mag = np.linalg.norm(r, axis=1)
    out = mag.copy()
    band = (mag >= cfg.min_residual_px) & (mag <= cfg.max_residual_px)
    if band.any():
        out[band] = _off_line(p[band], r[band], e, cfg)
    return out


def _off_line(p: np.ndarray, r: np.ndarray, e: np.ndarray, cfg: config.EpipolarConfig):
    d = e[:2][None] - e[2] * p
    nd = np.linalg.norm(d, axis=1)
    perp = np.abs(d[:, 0] * r[:, 1] - d[:, 1] * r[:, 0]) / np.maximum(nd, 1e-12)
    dist = nd / abs(e[2]) if abs(e[2]) > 1e-12 else np.full(len(p), np.inf)
    return np.where(dist > cfg.near_epipole_px, perp, np.linalg.norm(r, axis=1))


# -------------------------------------------------------------------------------------------------- fitting
def fit_frame(cur: np.ndarray, pred: np.ndarray, width: int, height: int, trusted: bool,
              cfg: config.EpipolarConfig = config.EPIPOLAR, seed: int = 0, prof: dict | None = None) -> dict:
    """Epipole of one frame from its correspondences (cur) and their homography predictions (pred)."""
    prof = prof if prof is not None else {}
    t0 = time.perf_counter()
    out = {"e": np.full(3, np.nan), "status": "ok", **{k: np.nan for k in METRICS}}
    out["n_points"] = len(cur)
    if not trusted:
        out["status"] = "untrusted_homography"
    r = cur - pred if len(cur) else np.zeros((0, 2))
    mag = np.linalg.norm(r, axis=1)
    sig = (mag >= cfg.min_residual_px) & (mag <= cfg.max_residual_px)
    out["n_significant"] = int(sig.sum())
    # only significant homography outliers are examined: vectors the homography explains carry no parallax
    use = coherent(cur, r, width, height, cfg, only=sig) if sig.sum() >= max(cfg.min_outliers, 2) else np.zeros_like(sig)
    n = int(use.sum())
    out["n_outliers"] = n
    prof["residuals"] = prof.get("residuals", 0.0) + time.perf_counter() - t0
    if out["status"] != "ok":
        return out
    if n < max(cfg.min_outliers, 2):
        out["status"] = "few_outliers"
        return out

    t1 = time.perf_counter()
    P, Q, R = pred[use], cur[use], r[use]
    T = _hartley(P)
    Pn = (np.column_stack([P, np.ones(n)]) @ T.T)[:, :2]
    Qn = (np.column_stack([Q, np.ones(n)]) @ T.T)[:, :2]
    Rn = Qn - Pn
    L = _lines(Pn, Qn)
    rng = np.random.default_rng(cfg.seed * 1_000_003 + seed)
    ij = rng.integers(0, n, size=(cfg.ransac_iters, 2))
    ij = ij[ij[:, 0] != ij[:, 1]]
    E = np.cross(L[ij[:, 0]], L[ij[:, 1]])
    nE = np.linalg.norm(E, axis=1)
    E = E[nE > 1e-12] / nE[nE > 1e-12, None]
    s_thr = np.sin(np.deg2rad(cfg.max_angle_deg))
    best = None
    for k0 in range(0, len(E), 128):  # chunks keep memory small
        cnt = (_sin_angles(E[k0:k0 + 128], Pn, Rn) <= s_thr).sum(1)
        k = int(np.argmax(cnt))
        if best is None or cnt[k] > best[0]:
            best = (int(cnt[k]), E[k0 + k])
    if best is None:
        out["status"] = "degenerate"
        prof["ransac"] = prof.get("ransac", 0.0) + time.perf_counter() - t1
        return out
    e = best[1]
    inl = _sin_angles(e[None], Pn, Rn)[0] <= s_thr
    for _ in range(3):  # least-squares refinement on the inlier lines
        if inl.sum() < 2:
            break
        e = np.linalg.svd(L[inl])[2][-1]
        inl = _sin_angles(e[None], Pn, Rn)[0] <= s_thr
    prof["ransac"] = prof.get("ransac", 0.0) + time.perf_counter() - t1

    t2 = time.perf_counter()
    e_px = np.linalg.solve(T, e)  # back to pixel coordinates
    e_px = e_px / np.linalg.norm(e_px)
    out["e"] = e_px
    n_in = int(inl.sum())
    out["n_inliers"] = n_in
    out["inlier_ratio"] = n_in / n
    gr, gc = cfg.coverage_grid
    cy = np.clip((Q[inl, 1] / height * gr).astype(int), 0, gr - 1)
    cx = np.clip((Q[inl, 0] / width * gc).astype(int), 0, gc - 1)
    counts = np.bincount(cy * gc + cx, minlength=gr * gc)
    out["cell_coverage"] = float((counts >= cfg.min_cell_points).mean())
    ang = np.rad2deg(np.arcsin(np.clip(_sin_angles(e[None], Pn[inl], Rn[inl])[0], 0, 1))) if n_in else np.array([90.])
    out["median_angle_deg"] = float(np.median(ang))
    sv = np.linalg.svd(L[inl], compute_uv=False) if n_in >= 2 else np.array([1.0, 0.0])
    out["line_spread"] = float(sv[1] / max(sv[0], 1e-12))
    if out["line_spread"] < cfg.min_line_spread:
        out["status"] = "degenerate"
    elif out["inlier_ratio"] < cfg.min_inlier_ratio:
        out["status"] = "low_inlier_ratio"
    elif out["cell_coverage"] < cfg.min_cell_coverage:
        out["status"] = "low_coverage"
    elif out["median_angle_deg"] > cfg.max_median_angle_deg:
        out["status"] = "high_angle"
    prof["validate"] = prof.get("validate", 0.0) + time.perf_counter() - t2
    return out


def fit_one(mv: dict, rec: dict, t: int, cfg: config.EpipolarConfig = config.EPIPOLAR, prof: dict | None = None):
    """Frame t's epipole (fit_frame's dict), or a status-only dict for the first frame / an unusable homography."""
    prof = prof if prof is not None else {}
    if t == 0:
        return {"e": np.full(3, np.nan), "status": "first_frame"}
    if not np.all(np.isfinite(rec["H"][t])):
        return {"e": np.full(3, np.nan), "status": "untrusted_homography"}
    t0 = time.perf_counter()
    cur, pred = residual_field(mv, rec, t)
    prof["residuals"] = prof.get("residuals", 0.0) + time.perf_counter() - t0
    return fit_frame(cur, pred, int(rec["width"]), int(rec["height"]), bool(rec["trusted"][t]), cfg, seed=t,
                     prof=prof)


class LazyEpipoles:
    """Epipoles fitted only when asked for (redundancy's motion check asks only for the steps where a candidate patch,
    seen and photometrically redundant, failed the homography motion check), each once, kept in memory. Same fit and
    seed per frame as fit_video, so a frame's epipole is identical either way."""

    def __init__(self, mv: dict, rec: dict, cfg: config.EpipolarConfig = config.EPIPOLAR):
        self.mv, self.rec, self.cfg = mv, rec, cfg
        self.E, self.valid, self.status = {}, {}, {}
        self.seconds, self.prof = 0.0, {k: 0.0 for k in STAGES}

    def get(self, t: int):
        """(E (3,), valid) of frame t."""
        if t not in self.E:
            t0 = time.perf_counter()
            f = fit_one(self.mv, self.rec, t, self.cfg, self.prof)
            self.seconds += time.perf_counter() - t0
            self.E[t], self.status[t] = f["e"], f["status"]
            self.valid[t] = f["status"] == "ok"
        return self.E[t], self.valid[t]

    @property
    def n_fitted(self) -> int:
        return len(self.E)


def fit_video(mv: dict, rec: dict, cfg: config.EpipolarConfig = config.EPIPOLAR) -> dict:
    """Every frame's epipole: E (n, 3) in pixel coordinates (unit norm, NaN without a fit), valid (n,), status codes,
    the METRICS arrays, and the seconds spent per stage."""
    n = len(rec["H"])
    W, Hh = int(rec["width"]), int(rec["height"])
    E = np.full((n, 3), np.nan)
    status = np.zeros(n, np.int8)
    metrics = {k: np.full(n, np.nan) for k in METRICS}
    prof = {k: 0.0 for k in STAGES}
    for t in range(n):
        f = fit_one(mv, rec, t, cfg, prof)
        E[t] = f["e"]
        status[t] = STATUS.index(f["status"])
        for k in METRICS:
            metrics[k][t] = f.get(k, np.nan)
    return {"E": E, "valid": status == 0, "status": status, **metrics, "width": W, "height": Hh,
            "profile_sec": prof}


# ------------------------------------------------------------------- alternative: F from codec correspondences
F_STATUS = ("ok", "first_frame", "few_points", "no_fit", "few_parallax", "low_coverage")
F_METRICS = ("n_points", "n_inliers", "inlier_ratio", "n_parallax", "n_parallax_inliers", "cell_coverage",
             "sampson_inlier_median", "sampson_parallax_median")


def sampson(F: np.ndarray, ref: np.ndarray, cur: np.ndarray) -> np.ndarray:
    """sqrt of the Sampson error (px, first-order distance to the epipolar constraint) of pairs ref (frame t-1) ->
    cur (frame t), with cur^T F ref = 0."""
    X = np.column_stack([ref, np.ones(len(ref))])
    Xp = np.column_stack([cur, np.ones(len(cur))])
    Fx = X @ F.T  # rows: F x
    Ftxp = Xp @ F  # rows: F^T x'
    num = np.einsum("ij,ij->i", Xp, Fx) ** 2
    den = Fx[:, 0] ** 2 + Fx[:, 1] ** 2 + Ftxp[:, 0] ** 2 + Ftxp[:, 1] ** 2
    return np.sqrt(num / np.maximum(den, 1e-12))


def f_epipole(F: np.ndarray) -> np.ndarray:
    """The epipole in frame t (F^T e = 0), homogeneous, unit norm: comparable with the residual-line epipole."""
    return np.linalg.svd(F.T)[2][-1]


def fit_fundamental(mv: dict, rec: dict, t: int, cfg: config.FundamentalConfig = config.FUNDAMENTAL) -> dict:
    """Frame t's F from all its codec correspondences (MAGSAC++), independent of the homography; the homography is
    only used afterwards to tell parallax (F-inliers it does not explain) from plane motion, i.e. degeneracy."""
    if t == 0:
        return {"F": np.full((3, 3), np.nan), "status": "first_frame", **{k: np.nan for k in F_METRICS}}
    W, Hh = int(rec["width"]), int(rec["height"])
    cur, ref, _, _ = hg.get_correspondences(mv, t, W, Hh)
    return fit_fundamental_points(cur, ref, rec["H"][t], W, Hh, cfg)


def fit_fundamental_points(cur, ref, Ht, W, Hh, cfg: config.FundamentalConfig = config.FUNDAMENTAL) -> dict:
    """fit_fundamental on given pairs ref (frame t-1) -> cur (frame t); Ht: Step 2's homography (NaN if none)."""
    import cv2

    out = {"F": np.full((3, 3), np.nan), "status": "ok", **{k: np.nan for k in F_METRICS}}
    out["n_points"] = len(cur)
    if len(cur) < cfg.min_points:
        out["status"] = "few_points"
        return out
    try:
        F, mask = cv2.findFundamentalMat(ref.astype(np.float64), cur.astype(np.float64), cv2.USAC_MAGSAC,
                                         cfg.threshold_px, cfg.confidence, cfg.max_iters)
    except cv2.error:  # USAC asserts on some degenerate samples (seen with SIFT matches): a failed fit
        F, mask = None, None
    if F is None or F.shape != (3, 3) or not np.all(np.isfinite(F)):
        out["status"] = "no_fit"
        return out
    inl = mask.ravel().astype(bool)
    out["F"] = F
    out["n_inliers"], out["inlier_ratio"] = int(inl.sum()), float(inl.mean())
    d = sampson(F, ref, cur)
    out["sampson_inlier_median"] = float(np.median(d[inl])) if inl.any() else np.nan
    if np.all(np.isfinite(Ht)):
        rv = cur - hg.apply_homography(Ht, ref)
        r = np.linalg.norm(rv, axis=1)
        par = (r >= cfg.min_parallax_px) & (r <= cfg.max_parallax_px)
        if cfg.coherent_parallax and par.sum() >= cfg.min_parallax_inliers:
            # as the epipole's evidence: residuals that agree with their neighbours (isolated codec noise does not
            # constrain F; without this, noise spread over the frame passes a pure rotation as "parallax")
            par = coherent(cur, rv, W, Hh, config.EPIPOLAR, only=par)
    else:  # no homography: every correspondence counts as evidence (none is explained by a plane)
        par = np.ones(len(cur), bool)
    pin = par & inl
    out["n_parallax"], out["n_parallax_inliers"] = int(par.sum()), int(pin.sum())
    out["sampson_parallax_median"] = float(np.median(d[pin])) if pin.any() else np.nan
    gr, gc = cfg.coverage_grid
    cy = np.clip((cur[pin, 1] / Hh * gr).astype(int), 0, gr - 1)
    cx = np.clip((cur[pin, 0] / W * gc).astype(int), 0, gc - 1)
    out["cell_coverage"] = float((np.bincount(cy * gc + cx, minlength=gr * gc) >= cfg.min_cell_points).mean())
    if pin.sum() < cfg.min_parallax_inliers:
        out["status"] = "few_parallax"  # plane or pure rotation: F is not determined by the scene
    elif out["cell_coverage"] < cfg.min_cell_coverage:
        out["status"] = "low_coverage"  # parallax from one region only (e.g. one moving object)
    return out


def fundamental_residuals(ref: np.ndarray, cur: np.ndarray, pred: np.ndarray, F: np.ndarray,
                          cfg: config.EpipolarConfig = config.EPIPOLAR) -> np.ndarray:
    """Motion residual (px) with a valid F: Step 2's |cur - H ref|, replaced by the Sampson distance to F for the
    significant homography outliers (the same min_residual_px..max_residual_px band as the epipole), capped at |r|:
    a vector consistent with the plane or with the camera's epipolar geometry counts as camera motion."""
    mag = np.linalg.norm(cur - pred, axis=1)
    out = mag.copy()
    band = (mag >= cfg.min_residual_px) & (mag <= cfg.max_residual_px)
    if band.any():
        out[band] = np.minimum(mag[band], sampson(F, ref[band], cur[band]))
    return out


class LazyFundamentals:
    """F per frame, fitted only when the motion check asks (as LazyEpipoles); E maps frame -> F (cached)."""

    def __init__(self, mv: dict, rec: dict, cfg: config.FundamentalConfig = config.FUNDAMENTAL):
        self.mv, self.rec, self.cfg = mv, rec, cfg
        self.E, self.valid, self.status = {}, {}, {}
        self.seconds = 0.0

    def get(self, t: int):
        if t not in self.E:
            t0 = time.perf_counter()
            f = fit_fundamental(self.mv, self.rec, t, self.cfg)
            self.seconds += time.perf_counter() - t0
            self.E[t], self.status[t] = f["F"], f["status"]
            self.valid[t] = f["status"] == "ok"
        return self.E[t], self.valid[t]

    @property
    def n_fitted(self) -> int:
        return len(self.E)


class CachedFundamentals(LazyFundamentals):
    """F per frame read from a precomputed file (sift_geometry.py: F from SIFT matches instead of codec vectors)."""

    def __init__(self, path):
        d = np.load(path)
        self._F, self._st = d["F"], d["status"]
        self.E, self.valid, self.status = {}, {}, {}
        self.seconds = 0.0

    def get(self, t: int):
        if t not in self.E:
            self.E[t], self.status[t] = self._F[t], F_STATUS[int(self._st[t])]
            self.valid[t] = self.status[t] == "ok"
        return self.E[t], self.valid[t]


# ---------------------------------------------------------------------------------------------------- cache
def out_dir(dataset: str, scene: str, root: Path = EPIPOLAR_ROOT) -> Path:
    return root / dataset / scene


def _cache_key(dataset: str, scene: str, cfg: config.EpipolarConfig) -> dict:
    st = (hg.out_dir(dataset, scene) / "homographies.npz").stat()
    return {"epipolar_version": EPIPOLAR_VERSION, "epipolar_config": cfg.to_dict(),
            "trust_config": config.HOMOGRAPHY_TRUST.to_dict(),
            "homographies": {"size": st.st_size, "mtime_ns": st.st_mtime_ns}}


def load_or_build(video: str, rec: dict | None = None, mv: dict | None = None,
                  cfg: config.EpipolarConfig = config.EPIPOLAR, force: bool = False) -> dict:
    """One video's epipoles, from the cache if it matches (version, configs, homographies file), else fitted."""
    import geometry_encode

    dataset, scene = video.split("/")
    d = out_dir(dataset, scene)
    key = json.loads(json.dumps(_cache_key(dataset, scene, cfg)))
    if not force:
        try:
            info = json.loads((d / "epipolar_info.json").read_text())
            if info["cache_key"] == key:
                z = dict(np.load(d / "epipoles.npz"))
                z["profile_sec"] = info["profile_sec"]
                return z
        except (OSError, ValueError, KeyError):
            pass
    rec = rec if rec is not None else hg.load(dataset, scene)
    mv = mv if mv is not None else dict(np.load(geometry_encode.out_dir(dataset, scene) / "motion_vectors.npz"))
    res = fit_video(mv, rec, cfg)
    d.mkdir(parents=True, exist_ok=True)
    arrays = {k: v for k, v in res.items() if k != "profile_sec"}
    tmp = d / "epipoles.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    tmp.replace(d / "epipoles.npz")
    (d / "epipolar_info.json").write_text(json.dumps({"cache_key": key, "profile_sec": res["profile_sec"],
                                                      "n_frames": len(res["E"]),
                                                      "valid_share": float(res["valid"].mean())}, indent=1))
    return res


# ----------------------------------------------------------------------------------------------- evaluation
def _ray_angle_deg(e1, e2, f, cx, cy):
    """Angle between two epipoles as viewing directions under an approximate camera (focal f px)."""
    K_inv = np.array([[1 / f, 0, -cx / f], [0, 1 / f, -cy / f], [0, 0, 1]])
    a, b = K_inv @ e1, K_inv @ e2
    c = abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.rad2deg(np.arccos(np.clip(c, -1, 1))))


def kind(e, width, height, far=3.0):
    """'inside' (heading into the picture: forward/backward), 'outside' (beyond the frame), 'far' (more than `far`
    frame sizes from the centre, or at infinity: sideways)."""
    if abs(e[2]) < 1e-12:
        return "far"
    x, y = e[0] / e[2], e[1] / e[2]
    if -0.5 <= x <= width - 0.5 and -0.5 <= y <= height - 0.5:
        return "inside"
    return "far" if np.hypot(x - width / 2, y - height / 2) > far * max(width, height) else "outside"


def evaluate_video(job) -> dict:
    video, cfg_over, force = job
    cfg = dataclasses.replace(config.EPIPOLAR, **cfg_over)
    dataset, scene = video.split("/")
    rec = hg.load(dataset, scene)
    t0 = time.time()
    if force or cfg_over:
        import geometry_encode
        mv = dict(np.load(geometry_encode.out_dir(dataset, scene) / "motion_vectors.npz"))
        res = fit_video(mv, rec, cfg) if cfg_over else load_or_build(video, rec, mv, cfg, force=True)
    else:
        res = load_or_build(video, rec, None, cfg)
    W, Hh = int(rec["width"]), int(rec["height"])
    f = W / (2 * np.tan(np.deg2rad(30)))  # assumed 60 deg horizontal field of view (stability metric only)
    valid = res["valid"].astype(bool)
    idx = np.flatnonzero(valid)
    stab = [_ray_angle_deg(res["E"][a], res["E"][b], f, W / 2, Hh / 2) for a, b in zip(idx[:-1], idx[1:]) if b - a == 1]
    return {"video": video, "n_frames": len(valid), "trusted": int(rec["trusted"].sum()),
            "status": {s: int((res["status"] == i).sum()) for i, s in enumerate(STATUS)},
            "valid_metrics": {k: [float(x) for x in np.asarray(res[k])[valid]] for k in METRICS},
            "kinds": [kind(res["E"][t], W, Hh) for t in idx],
            "stability_deg": stab, "profile_sec": res["profile_sec"], "seconds": time.time() - t0}


def _q(x, q):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if len(x) else None


def summarize(results) -> dict:
    n = sum(r["n_frames"] for r in results)
    trusted = sum(r["trusted"] for r in results)
    st = {s: sum(r["status"][s] for r in results) for s in STATUS}
    kinds = [k for r in results for k in r["kinds"]]
    vm = {k: [x for r in results for x in r["valid_metrics"][k]] for k in METRICS}
    prof = {k: sum(r["profile_sec"][k] for r in results) for k in STAGES}
    per_video_valid = [r["status"]["ok"] / max(r["trusted"], 1) for r in results]
    return {"n_videos": len(results), "n_frames": n, "trusted_frames": trusted,
            "status_share_of_trusted": {s: st[s] / max(trusted, 1) for s in STATUS if s not in
                                        ("first_frame", "untrusted_homography")},
            "untrusted_share_of_frames": st["untrusted_homography"] / max(n, 1),
            "valid_share_of_frames": st["ok"] / max(n, 1),
            "valid_share_of_trusted_per_video": {"median": _q(per_video_valid, 50), "min": _q(per_video_valid, 0),
                                                 "max": _q(per_video_valid, 100)},
            "valid_epipole_kind": {k: kinds.count(k) / max(len(kinds), 1) for k in ("inside", "outside", "far")},
            "valid_metrics_median": {k: _q(v, 50) for k, v in vm.items()},
            "stability_deg_between_consecutive_valid": {"median": _q([x for r in results for x in r["stability_deg"]], 50),
                                                         "p90": _q([x for r in results for x in r["stability_deg"]], 90)},
            "ms_per_frame": {k: 1000 * v / max(n - len(results), 1) for k, v in prof.items()},
            "ms_per_frame_total": 1000 * sum(prof.values()) / max(n - len(results), 1)}


def plot(rep, results, out):
    sys.path.insert(0, str(REPO / "holdstill"))
    import check_homography as ch

    plt = ch._mpl()
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.4))
    a = ax[0]
    names = [s for s in STATUS if s not in ("first_frame", "untrusted_homography")]
    v = [rep["status_share_of_trusted"][s] for s in names]
    a.barh(range(len(names)), v, color=[ch.C3] + [ch.C2] * (len(names) - 1), edgecolor="white")
    for i, x in enumerate(v):
        a.text(x + 0.005, i, f"{x:.1%}", va="center", fontsize=8, color=ch.INK2)
    a.set_yticks(range(len(names)), ["epipole used"] + [f"skipped: {s.replace('_', ' ')}" for s in names[1:]],
                 fontsize=8.5)
    a.invert_yaxis()
    a.set_xlim(0, 1)
    a.set_xlabel("share of frames with a trusted homography")
    a.set_title("Which frames get an epipole (first failed check)", fontsize=10)
    a = ax[1]
    per = sorted(r["status"]["ok"] / max(r["trusted"], 1) for r in results)
    a.bar(range(len(per)), per, color=ch.C1, edgecolor="white")
    a.set_xlabel("dev videos (sorted)")
    a.set_ylabel("frames with a valid epipole (of trusted)")
    a.set_ylim(0, 1)
    a.set_title("Per video", fontsize=10)
    a = ax[2]
    st = np.array([x for r in results for x in r["stability_deg"]])
    if len(st):
        a.hist(np.clip(st, 0, 90), bins=45, color=ch.C1, edgecolor="white")
    a.set_xlabel("angle between consecutive frames' epipoles (deg, assumed 60° FOV)")
    a.set_ylabel("frame pairs")
    a.set_title("Stability (a real camera heading changes slowly)", fontsize=10)
    fig.suptitle(f"Step 3 epipoles on {rep['n_videos']} dev videos: {rep['valid_share_of_frames']:.1%} of frames "
                 f"usable, {rep['ms_per_frame_total']:.2f} ms per frame", x=0.01, ha="left", fontsize=12,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos-file", default=str(DEV))
    p.add_argument("--tag", default="dev")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override an EpipolarConfig field (not cached)")
    p.add_argument("--force", action="store_true", help="refit even if cached")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    videos = [l.strip() for l in Path(args.videos_file).read_text().split("\n") if l.strip()]
    if not set(videos) <= set(DEV.read_text().split()):
        sys.exit("refusing: development videos only (holdstill/splits/dev_videos.txt)")
    types = {f.name: f.type for f in dataclasses.fields(config.EpipolarConfig)}
    over = {}
    for item in args.set or []:
        k, _, v = item.partition("=")
        if k not in types:
            sys.exit(f"unknown field {k!r}")
        over[k] = types[k](v)
    jobs = [(v, over, args.force) for v in videos]
    t0 = time.time()
    if args.workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
            results = list(pool.map(evaluate_video, jobs))
    else:
        results = [evaluate_video(j) for j in jobs]
    rep = summarize(results)
    rep["overrides"], rep["wall_seconds"] = over, round(time.time() - t0, 1)
    out = EPIPOLAR_ROOT / "_checks"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"epipolar_{args.tag}.json").write_text(json.dumps({"report": rep, "videos": [
        {k: v for k, v in r.items() if k not in ("valid_metrics", "kinds", "stability_deg")} for r in results]},
        indent=1))
    fig_dir = REPO / "holdstill" / "figures" / "epipolar"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot(rep, results, fig_dir / f"epipolar_{args.tag}.png")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
