"""Homography demotion, steps 2-3: match each frame to its group's keyframe, fit a homography, and measure every
2x2 block (in view of the keyframe, and D = mean |grey frame - grey warped keyframe|).

Step 2 (match and fit): SIFT on greyscale native frames, brute-force 2-NN matching with Lowe's ratio 0.8, homography
keyframe -> frame by MAGSAC++, scaled to Mage's grid (pixel-centre convention, x and y separately). A frame whose fit
fails numerically keeps its original scores; there is no trust check.
Step 3 (measure): in view = all four corners of the block map (w > 0) inside the keyframe; D in grey levels on
Mage's resized frames (the pixels the model sees).
"""

import cv2
import numpy as np

from homography_settings import FIXED


# ============================================================== small pure functions

def grey(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def scale_matrix(src_hw, dst_hw) -> np.ndarray:
    """Maps pixel coordinates of an image of size src_hw to the same point in its resize to dst_hw, with OpenCV's
    pixel-centre convention (pixel i covers [i - 0.5, i + 0.5]), so x and y scale separately."""
    sy, sx = dst_hw[0] / src_hw[0], dst_hw[1] / src_hw[1]
    return np.array([[sx, 0.0, 0.5 * sx - 0.5], [0.0, sy, 0.5 * sy - 0.5], [0.0, 0.0, 1.0]])


def make_sift():
    return cv2.SIFT_create(**FIXED["sift"])


def features(sift, grey_u8: np.ndarray):
    kps, desc = sift.detectAndCompute(grey_u8, None)
    pts = np.float32([k.pt for k in kps]).reshape(-1, 2)
    return pts, desc


def ratio_matches(desc_key, desc_frame, ratio: float = FIXED["ratio"]) -> np.ndarray:
    """(m, 2) index pairs (keyframe, frame) passing Lowe's ratio test on brute-force 2-NN matches."""
    if desc_key is None or desc_frame is None or len(desc_key) < 1 or len(desc_frame) < 2:
        return np.zeros((0, 2), np.int64)
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_key, desc_frame, k=2)
    pairs = [(m.queryIdx, m.trainIdx) for p in knn if len(p) == 2
             for m, n in [p] if m.distance < ratio * n.distance]
    return np.asarray(pairs, np.int64).reshape(-1, 2)


def fit_homography(pts_key: np.ndarray, pts_frame: np.ndarray):
    """MAGSAC++ homography keyframe -> frame (native pixels). Returns (H or None, inlier mask, status)."""
    n = len(pts_key)
    if n < FIXED["min_matches"]:
        return None, np.zeros(n, bool), "few_matches"
    h = FIXED["homography"]
    H, mask = cv2.findHomography(pts_key, pts_frame, cv2.USAC_MAGSAC, h["ransacReprojThreshold"],
                                 maxIters=h["maxIters"], confidence=h["confidence"])
    if H is None:
        return None, np.zeros(n, bool), "no_homography"
    inliers = mask.ravel().astype(bool) if mask is not None else np.zeros(n, bool)
    if not np.all(np.isfinite(H)):
        return None, inliers, "nonfinite"
    return H.astype(np.float64), inliers, "ok"


def to_grid(H_native: np.ndarray, native_hw, grid_hw, pts_frame_inliers: np.ndarray):
    """H in Mage's grid coordinates and its inverse, the inverse scaled so that w = 1 at the median inlier.

    The inliers are real correspondences, so they must all map in front (w > 0); the sign of H is fixed by them
    (H and -H are the same homography). Returns (H_grid, Hinv_grid, status)."""
    A = scale_matrix(native_hw, grid_hw)
    H_grid = A @ H_native @ np.linalg.inv(A)
    try:
        cond = np.linalg.cond(H_grid)
        Hinv = np.linalg.inv(H_grid)
    except np.linalg.LinAlgError:
        return None, None, "singular"
    if not np.isfinite(cond) or cond > FIXED["max_condition"] or not np.all(np.isfinite(Hinv)):
        return None, None, "singular"
    p = np.c_[pts_frame_inliers, np.ones(len(pts_frame_inliers))] @ A.T  # inlier frame points, grid coordinates
    w = (p @ Hinv.T)[:, 2]
    if len(w) == 0:
        return None, None, "inconsistent_w"
    med = float(np.median(w))
    if med == 0 or not np.all(w * np.sign(med) > 0):
        return None, None, "inconsistent_w"
    Hinv = Hinv / med
    H_grid = np.linalg.inv(Hinv)
    return H_grid, Hinv, "ok"


def in_view_blocks(Hinv_grid: np.ndarray, grid_hw, block_px: int) -> np.ndarray:
    """(nby, nbx) bool: all four corners of the block (pixel edges) map with w > min_w inside the keyframe
    [-0.5, W - 0.5] x [-0.5, H - 0.5]. Exact for a homography: w is affine in (x, y), so w > 0 at the corners means
    w > 0 on the whole block, whose image is then the convex quadrilateral of the mapped corners."""
    h, w = grid_hw
    nby, nbx = h // block_px, w // block_px
    xs = np.arange(nbx + 1) * block_px - 0.5
    ys = np.arange(nby + 1) * block_px - 0.5
    X, Y = np.meshgrid(xs, ys)
    q = np.stack([X, Y, np.ones_like(X)], -1) @ Hinv_grid.T
    wq = q[..., 2]
    ok = wq > FIXED["min_w"]
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = q[..., 0] / wq, q[..., 1] / wq
    inside = ok & (u >= -0.5) & (u <= w - 0.5) & (v >= -0.5) & (v <= h - 0.5)
    return inside[:-1, :-1] & inside[1:, :-1] & inside[:-1, 1:] & inside[1:, 1:]


def warp_keyframe(key_grey: np.ndarray, H_grid: np.ndarray, grid_hw) -> np.ndarray:
    h, w = grid_hw
    return cv2.warpPerspective(key_grey.astype(np.float32), H_grid, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def block_d(frame_grey: np.ndarray, warped: np.ndarray, block_px: int) -> np.ndarray:
    h, w = frame_grey.shape
    nby, nbx = h // block_px, w // block_px
    diff = np.abs(frame_grey.astype(np.float32) - warped)[: nby * block_px, : nbx * block_px]
    return diff.reshape(nby, block_px, nbx, block_px).mean(axis=(1, 3))


# ============================================================== per frame and per video

def empty_measurements(rows: list, blocks_hw):
    """Every row's geometry fields, set to "not measured"; measure_frame and the alignment check fill them in."""
    for r in rows:
        r.update(n_kp_keyframe=0, n_kp=0, n_matches=0, n_inliers=0, align_diff=np.nan,
                 H_native=np.full((3, 3), np.nan), H_grid=np.full((3, 3), np.nan),
                 in_view=np.zeros(blocks_hw, bool), D=np.full(blocks_hw, np.nan, np.float32))


def measure_frame(r: dict, sift, key, frame_native, frame_grey, native_hw, layout: dict):
    """Steps 2-3 for one non-keyframe frame (row r) against its keyframe `key` (native SIFT points and descriptors,
    and Mage's grey keyframe). Fills r's counts, homographies, in_view and D; on a failed fit only r's status."""
    grid_hw, bp = layout["grid_hw"], layout["block_px"]
    pts, desc = features(sift, grey(frame_native))
    r["n_kp"] = len(pts)
    pairs = ratio_matches(key["desc"], desc)
    r["n_matches"] = len(pairs)
    H, inl, status = fit_homography(key["pts"][pairs[:, 0]], pts[pairs[:, 1]])
    r["n_inliers"] = int(inl.sum())
    # Kept in memory for EpiPEN's Step 3 (F from the same matches; parallax matches = F-inliers that are H-outliers).
    # Not written by Step 2's output.
    r["_match"] = {"pts_key": key["pts"][pairs[:, 0]], "pts_frame": pts[pairs[:, 1]], "h_inliers": inl}
    if status != "ok":
        r["status"] = status
        return
    H_grid, Hinv_grid, status = to_grid(H, native_hw, grid_hw, pts[pairs[inl, 1]])
    if status != "ok":
        r["status"] = status
        return
    r["H_native"], r["H_grid"] = H, H_grid
    r["in_view"] = in_view_blocks(Hinv_grid, grid_hw, bp)
    warped = warp_keyframe(key["grey"], H_grid, grid_hw)
    D = block_d(frame_grey, warped, bp).astype(np.float32)
    r["D"] = np.where(r["in_view"], D, np.nan).astype(np.float32)


def measure_groups(rows: list, groups: dict, native: dict, mage_grey: dict, native_hw, layout: dict):
    """Steps 2-3 for every group with a keyframe: each frame still `ok` is matched to that group's keyframe."""
    sift = make_sift()
    by_group = {}
    for r in rows:
        by_group.setdefault(r["group"], []).append(r)
    for gi, grows in by_group.items():
        g = groups[gi]
        if g["key_pos"] is None:
            continue
        key_pts, key_desc = features(sift, grey(native[g["keyframe"]]))
        key = {"pts": key_pts, "desc": key_desc, "grey": mage_grey[g["keyframe"]]}
        for r in grows:
            r["n_kp_keyframe"] = len(key_pts)
            if r["status"] == "ok":
                measure_frame(r, sift, key, native[r["frame_id"]], mage_grey[r["frame_id"]], native_hw, layout)
