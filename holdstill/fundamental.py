"""Step 3: per-frame fundamental matrix from the codec motion vectors, used only where Step 2's motion check fails.

Step 2 checks that a patch moved the way the camera moved by comparing its codec vectors with the frame's homography
H[t] (frame t-1 -> t). A static point off the homography's dominant plane also leaves H (parallax), so Step 2 alone
rejects some static content. Step 3 fits F[t] to all of frame t's codec correspondences (MAGSAC++, independent of H)
and, for the significant homography outliers only (min_parallax_px..max_parallax_px), replaces |cur - H ref| by the
Sampson distance to F, capped at |cur - H ref|: a vector explained by the plane or by the camera's epipolar geometry
counts as camera motion. A point moving along its epipolar line is indistinguishable from parallax, which is why a
patch must still have been seen and look the same (redundancy.py checks both).

F is valid only with enough coherent parallax evidence spread over the frame (otherwise: plane or pure rotation, or one
moving object); frames without a valid F use Step 2 alone. F is fitted lazily (LazyFundamentals): only for the steps
where a seen, photometrically redundant patch failed the homography check, about one frame in ten.
"""
import time
import warnings

import numpy as np

import config
import homography as hg

F_STATUS = ("ok", "first_frame", "few_points", "no_fit", "few_parallax", "low_coverage")


def coherent(cur: np.ndarray, r: np.ndarray, width: int, height: int, cfg: config.FundamentalConfig,
             only: np.ndarray) -> np.ndarray:
    """Points (among `only`) whose residual r is within coherence_px of the median residual of the 3x3 neighbouring
    8x8 cells (neighbours: all vectors), with at least min_neighbours neighbours; False elsewhere."""
    gw, gh = -(-width // 8), -(-height // 8)
    ix = np.clip(np.floor((cur[:, 0] + 0.5) / 8).astype(int), 0, gw - 1)
    iy = np.clip(np.floor((cur[:, 1] + 0.5) / 8).astype(int), 0, gh - 1)
    g = np.full((2, gh + 2, gw + 2), np.nan, np.float64)
    g[0, iy + 1, ix + 1], g[1, iy + 1, ix + 1] = r[:, 0], r[:, 1]
    sel = np.flatnonzero(only)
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


def fit_fundamental(mv: dict, rec: dict, t: int, cfg: config.FundamentalConfig = config.FUNDAMENTAL) -> dict:
    """Frame t's F ({"F", "status"}) from all its codec correspondences (MAGSAC++), independent of the homography;
    the homography is only used afterwards to tell parallax (F-inliers it does not explain) from plane motion."""
    import cv2

    out = {"F": np.full((3, 3), np.nan), "status": "ok"}
    if t == 0:
        out["status"] = "first_frame"
        return out
    W, Hh = int(rec["width"]), int(rec["height"])
    cur, ref, _, _ = hg.get_correspondences(mv, t, W, Hh)
    if len(cur) < cfg.min_points:
        out["status"] = "few_points"
        return out
    try:
        F, mask = cv2.findFundamentalMat(ref.astype(np.float64), cur.astype(np.float64), cv2.USAC_MAGSAC,
                                         cfg.threshold_px, cfg.confidence, cfg.max_iters)
    except cv2.error:  # USAC asserts on some degenerate samples: a failed fit
        F, mask = None, None
    if F is None or F.shape != (3, 3) or not np.all(np.isfinite(F)):
        out["status"] = "no_fit"
        return out
    inl = mask.ravel().astype(bool)
    out["F"] = F
    Ht = rec["H"][t]
    if np.all(np.isfinite(Ht)):
        rv = cur - hg.apply_homography(Ht, ref)
        r = np.linalg.norm(rv, axis=1)
        par = (r >= cfg.min_parallax_px) & (r <= cfg.max_parallax_px)
        if par.sum() >= cfg.min_parallax_inliers:
            par = coherent(cur, rv, W, Hh, cfg, only=par)
    else:  # no homography: every correspondence counts as evidence (none is explained by a plane)
        par = np.ones(len(cur), bool)
    pin = par & inl
    gr, gc = cfg.coverage_grid
    cy = np.clip((cur[pin, 1] / Hh * gr).astype(int), 0, gr - 1)
    cx = np.clip((cur[pin, 0] / W * gc).astype(int), 0, gc - 1)
    coverage = float((np.bincount(cy * gc + cx, minlength=gr * gc) >= cfg.min_cell_points).mean())
    if pin.sum() < cfg.min_parallax_inliers:
        out["status"] = "few_parallax"  # plane or pure rotation: F is not determined by the scene
    elif coverage < cfg.min_cell_coverage:
        out["status"] = "low_coverage"  # parallax from one region only (e.g. one moving object)
    return out


def fundamental_residuals(ref: np.ndarray, cur: np.ndarray, pred: np.ndarray, F: np.ndarray,
                          cfg: config.FundamentalConfig = config.FUNDAMENTAL) -> np.ndarray:
    """Motion residual (px) with a valid F: Step 2's |cur - pred| (pred = H ref), replaced by the Sampson distance to
    F for the significant homography outliers (min_parallax_px..max_parallax_px), capped at |cur - pred|."""
    mag = np.linalg.norm(cur - pred, axis=1)
    out = mag.copy()
    band = (mag >= cfg.min_parallax_px) & (mag <= cfg.max_parallax_px)
    if band.any():
        out[band] = np.minimum(mag[band], sampson(F, ref[band], cur[band]))
    return out


class LazyFundamentals:
    """F per frame, fitted only when the motion check asks for it, each frame once; E maps frame -> F."""

    def __init__(self, mv: dict, rec: dict, cfg: config.FundamentalConfig = config.FUNDAMENTAL):
        self.mv, self.rec, self.cfg = mv, rec, cfg
        self.E, self.valid, self.status = {}, {}, {}
        self.seconds = 0.0

    def get(self, t: int):
        """(F (3, 3), valid) of frame t."""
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
