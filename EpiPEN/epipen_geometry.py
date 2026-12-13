"""EpiPEN Step 3, geometry: F from Step 2's SIFT matches, the frame's search range, and the search along each
block's epipolar line in the keyframe.

Conventions (DESIGN.md, Plan "Step 3"): Step 2's H maps keyframe -> frame, so a frame point c is predicted in the
keyframe at H^-1 c. F is fitted to the same (keyframe, frame) matches, so x_frame^T F x_key = 0, and the epipolar
line in the keyframe of a frame point c is l = F^T c. Both are fitted in native pixels and moved to Mage's grid with
the same scale matrix A: H_grid = A H A^-1 (Step 2), F_grid = A^-T F A^-1. Points use OpenCV's pixel-centre
convention (pixel i covers [i - 0.5, i + 0.5]).
"""

import cv2
import numpy as np

from homography_settings import FIXED

MIN_F_MATCHES = 8  # numerical: fewer matches than the 8-point minimum cannot give a unique F
REMAP_MAX_ROWS = 32000  # cv2.remap needs output dimensions below SHRT_MAX (32767)


def homog(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, np.float64).reshape(-1, 2)
    return np.c_[p, np.ones(len(p))]


def fit_fundamental(pts_key: np.ndarray, pts_frame: np.ndarray, f: dict):
    """MAGSAC++ fundamental matrix with x_frame^T F x_key = 0 (native pixels). Returns (F or None, inlier mask,
    status). No trust check (DESIGN.md, Decisions): only numerical failures return None."""
    n = len(pts_key)
    none = np.zeros(n, bool)
    if n < MIN_F_MATCHES:
        return None, none, "few_matches"
    try:
        F, mask = cv2.findFundamentalMat(np.float32(pts_key), np.float32(pts_frame), cv2.USAC_MAGSAC,
                                         f["ransacReprojThreshold"], f["confidence"], f["maxIters"])
    except cv2.error:
        return None, none, "no_fundamental"
    if F is None or F.shape != (3, 3):
        return None, none, "no_fundamental"
    inliers = mask.ravel().astype(bool) if mask is not None else none
    if not np.all(np.isfinite(F)):
        return None, inliers, "nonfinite"
    return F.astype(np.float64), inliers, "ok"


def f_to_grid(F_native: np.ndarray, A: np.ndarray) -> np.ndarray:
    """x_grid = A x_native in both images, so x_f^T F x_k = x_f,grid^T (A^-T F A^-1) x_k,grid."""
    Ainv = np.linalg.inv(A)
    return Ainv.T @ F_native @ Ainv


def lines_and_starts(F_grid: np.ndarray, Hinv_grid: np.ndarray, pts_frame: np.ndarray):
    """For frame points c (grid): H^-1 c, the keyframe line l = F^T c, the foot s of H^-1 c on l and the unit
    direction u of l. valid: H^-1 c in front (w above Step 2's min_w) and a finite, non-zero line normal."""
    C = homog(pts_frame)
    L = C @ F_grid  # row i: (F^T c_i)^T
    P = C @ Hinv_grid.T
    w = P[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        p0 = P[:, :2] / w[:, None]
        n = L[:, :2]
        nn = (n * n).sum(1)
        s = p0 - (((n * p0).sum(1) + L[:, 2]) / nn)[:, None] * n
        u = np.c_[-n[:, 1], n[:, 0]] / np.sqrt(nn)[:, None]
    valid = (w > FIXED["min_w"]) & (nn > 0) & np.isfinite(s).all(1) & np.isfinite(u).all(1)
    return s, u, p0, valid


def parallax_shifts(F_grid, Hinv_grid, xk_grid, xf_grid, parallax: np.ndarray) -> np.ndarray:
    """Shifts of the frame's parallax matches (F-inliers that are H-outliers): the signed distance along
    l = F^T x_frame between the feet of H^-1 x_frame and of x_key (grid px). Logged only: the search range is fixed
    (hyperparameters.yaml, step3.search_range_px); a range from these was tried and dropped (DESIGN.md, Journal)."""
    if not parallax.any():
        return np.zeros(0)
    s, u, _, valid = lines_and_starts(F_grid, Hinv_grid, xf_grid[parallax])
    return ((xk_grid[parallax] - s) * u).sum(1)[valid]


def frame_epipole(F_grid: np.ndarray) -> np.ndarray:
    """The frame's epipole e (homogeneous, unit norm): F^T e = 0, so no keyframe line is defined there."""
    return np.linalg.svd(F_grid.T)[2][-1]


def epipole_block(e: np.ndarray, blocks_hw, block_px: int):
    """(by, bx) of the block containing the epipole, or None (outside the frame, or at infinity: never turned into
    pixel coordinates)."""
    if not np.all(np.isfinite(e)) or abs(e[2]) <= 1e-12 * np.linalg.norm(e[:2]):
        return None
    x, y = e[0] / e[2], e[1] / e[2]
    bx, by = int(np.floor((x + 0.5) / block_px)), int(np.floor((y + 0.5) / block_px))
    return (by, bx) if 0 <= by < blocks_hw[0] and 0 <= bx < blocks_hw[1] else None


def search_frame(frame_grey, key_grey, F_grid, Hinv_grid, cand: np.ndarray, R: float, layout: dict, st: dict,
                 skip=None) -> dict:
    """The line search for one frame (DESIGN.md, Step 3, point 4; an approximation: the whole H-warped block is
    translated by its centre's shift). For each candidate block: positions t = -K..K steps (K = floor(R / step)),
    the keyframe sampled at H^-1 q + (s - H^-1 c) + t u for every pixel q of the block (bilinear, as Step 2), D(t) =
    mean absolute grey difference. Positions where the shifted block is not entirely inside the keyframe are
    skipped. Returns per block (nby, nbx): start s, best t, D at t = 0, min D, number of positions searched."""
    bp, (h, w) = layout["block_px"], layout["grid_hw"]
    nby, nbx = layout["blocks_hw"]
    out = {"start": np.full((nby, nbx, 2), np.nan, np.float32), "best_t": np.full((nby, nbx), np.nan, np.float32),
           "d_t0": np.full((nby, nbx), np.nan, np.float32), "min_d": np.full((nby, nbx), np.nan, np.float32),
           "n_pos": np.zeros((nby, nbx), np.int16)}
    cand = cand.copy()
    if skip is not None:
        cand[skip] = False
    by, bx = np.nonzero(cand)
    if by.size == 0:
        return out
    centres = np.c_[bx * bp + (bp - 1) / 2.0, by * bp + (bp - 1) / 2.0]
    s, u, p0, valid = lines_and_starts(F_grid, Hinv_grid, centres)
    by, bx, s, u, p0 = by[valid], bx[valid], s[valid], u[valid], p0[valid]
    if by.size == 0:
        return out
    out["start"][by, bx] = s
    K = int(np.floor(R / st["step_px"]))
    ts = np.arange(-K, K + 1, dtype=np.float64) * st["step_px"]

    # H^-1 of every pixel centre of the frame, and of every block's corners (pixel edges, as Step 2's in-view test)
    ys, xs = np.mgrid[0:nby * bp, 0:nbx * bp]
    Q = np.stack([xs, ys, np.ones_like(xs)], -1).reshape(-1, 3).astype(np.float64) @ Hinv_grid.T
    M = (Q[:, :2] / Q[:, 2:3]).reshape(nby * bp, nbx * bp, 2)
    cx = np.stack([bx * bp - 0.5, (bx + 1) * bp - 0.5, bx * bp - 0.5, (bx + 1) * bp - 0.5], 1)
    cy = np.stack([by * bp - 0.5, by * bp - 0.5, (by + 1) * bp - 0.5, (by + 1) * bp - 0.5], 1)
    Cq = np.stack([cx, cy, np.ones_like(cx)], -1) @ Hinv_grid.T
    corners = Cq[..., :2] / Cq[..., 2:3]  # (B, 4, 2)

    delta = (s - p0)[:, None, :] + ts[None, :, None] * u[:, None, :]  # (B, T, 2)
    moved = corners[:, None, :, :] + delta[:, :, None, :]  # (B, T, 4, 2)
    inside = ((moved[..., 0] >= -0.5) & (moved[..., 0] <= w - 0.5) & (moved[..., 1] >= -0.5)
              & (moved[..., 1] <= h - 0.5)).all(-1)  # (B, T)
    bi, ti = np.nonzero(inside)
    D = np.full(inside.shape, np.inf, np.float64)
    key = np.asarray(key_grey, np.float32)
    frame = np.asarray(frame_grey, np.float32)
    chunk = max(1, REMAP_MAX_ROWS // bp)
    for a in range(0, bi.size, chunk):
        b, t = bi[a:a + chunk], ti[a:a + chunk]
        rows = (by[b][:, None] * bp + np.arange(bp)[None, :])  # (P, bp)
        cols = (bx[b][:, None] * bp + np.arange(bp)[None, :])
        base = M[rows[:, :, None], cols[:, None, :]]  # (P, bp, bp, 2)
        pos = base + delta[b, t][:, None, None, :]
        mx = pos[..., 0].astype(np.float32).reshape(-1, bp)
        my = pos[..., 1].astype(np.float32).reshape(-1, bp)
        sampled = cv2.remap(key, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, bp, bp)
        fb = frame[rows[:, :, None], cols[:, None, :]]
        D[b, t] = np.abs(fb - sampled).mean(axis=(1, 2))
    n_pos = inside.sum(1)
    best = np.argmin(D, axis=1)
    has = n_pos > 0
    out["n_pos"][by, bx] = n_pos
    out["min_d"][by[has], bx[has]] = D[has, best[has]]
    out["best_t"][by[has], bx[has]] = ts[best[has]]
    zero = K  # index of t = 0
    ok0 = inside[:, zero]
    out["d_t0"][by[ok0], bx[ok0]] = D[ok0, zero]
    return out
