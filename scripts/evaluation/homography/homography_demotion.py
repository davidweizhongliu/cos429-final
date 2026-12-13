#!/usr/bin/env python
"""EpiPEN Step 2: homography demotion inside Mage's hevc build.

Specification: DESIGN.md, Plan "Step 2" and the Decisions of 2026-12-12 ("Step 2 pipeline and cutoff rule",
"Step 2, second Codex review"). Reader-fixed builds only.

Runs inside the codec build subprocess (codec_logging.py's launcher, `--epipen-homography <settings json>`).
`install` wraps three functions of Mage's pipeline module (`codec_selector.core.pipeline`):

  prepare_frames           remembers Mage's resized frames: the pixels the model sees, and what D compares.
  build_readiness_groups   once the groups exist, before any group is selected: for every group the pipeline
                           processes (at least 4 frames), matches each good non-keyframe frame to the group's
                           keyframe, measures every 2x2 block, and computes the video's Otsu cutoff and demotion.
  process_group_topk_2x2   hands Mage's selector the demoted scores ("demote"; "measure" changes nothing) and
                           records what it picked, and what it would have picked from the original scores.

Grouping runs on the original scores before any of this, so groups, keyframes and the token budget are those of the
reader-fixed build. The demoted score is original - (group's highest candidate score + 1): every demoted block ranks
below every other candidate and demoted blocks keep their bit-cost order (Mage's top-k always fills its budget, so
"demoted" is not "excluded").

Per frame: native-resolution frames from Mage's own reader (same frame numbering; checked against Mage's resized
frames), SIFT on greyscale, brute-force 2-NN matching with Lowe's ratio 0.8, homography keyframe -> frame by
MAGSAC++, scaled to Mage's grid (pixel-centre convention, x and y separately). A frame whose fit fails numerically
keeps its original scores; there is no trust check. Per 2x2 block (32x32 px at patch 16): in view = all four corners
map (w > 0) inside the keyframe; D = mean |grey frame - grey warped keyframe| (grey levels). Per video: Otsu over the
eligible blocks' D or log1p(D); demote = eligible and at or below the cutoff (compared in the transformed space).

Files written into the build folder, so Mage publishes them with the cache entry:

  epipen_homography.json   settings and versions; per video: native and grid size, Otsu result(s), decision,
                           counts, timing; per group: keyframe, candidates, demotion offset, selection changes.
  epipen_homography.npz    one row per frame of every processed group, in pipeline order (before Mage's swap of a
                           bad first frame), joined to the score dump by frame_id:
      group, position, frame_id                  int16, int16, int32
      is_keyframe, good                          bool (good = Mage's frame_is_bad check, as the selector uses)
      status                                     int8, index into status_names
      n_kp_keyframe, n_kp, n_matches, n_inliers  int32 (SIFT keypoints, ratio-test matches, MAGSAC++ inliers)
      H_native, H_grid                           float64 (3, 3), keyframe -> frame; NaN without a homography
      align_diff                                 float32, mean |grey| between our native frame shrunk to Mage's size
                                                 and Mage's frame (frame-numbering guard); NaN if not fetched
      in_view, eligible, demoted                 bool (n, nby, nbx)
      D                                          float32 (n, nby, nbx), NaN where not in view or not computed
      score_original, score_used                 float32 (n, nby, nbx): Mage's block scores, and what it ranked
      baseline_selected, selected                bool (n, nby, nbx): top-k on the original scores, actual picks
"""

import functools
import hashlib
import inspect
import json
import os
import time

import cv2
import numpy as np

VERSION = 1
NPZ_FILE = "epipen_homography.npz"
JSON_FILE = "epipen_homography.json"
CACHE_DIR = "homography"  # under <codec cache root>/reader_fix/
MODES = ("measure", "demote")
TRANSFORMS = ("D", "log1p")
READER_FIX_ENV = "CVR_DISABLE_TARGET_ONLY"

# Decided settings (DESIGN.md, Decisions 2026-12-12). Part of every build's settings and cache folder name, so a
# change here can never reuse an entry built with other values.
FIXED = {
    "grey": "cv2.cvtColor COLOR_BGR2GRAY",
    "sift": {"nfeatures": 0, "nOctaveLayers": 3, "contrastThreshold": 0.04, "edgeThreshold": 10, "sigma": 1.6},
    "matcher": "cv2.BFMatcher NORM_L2, knnMatch k=2",
    "ratio": 0.8,
    "homography": {"method": "USAC_MAGSAC", "ransacReprojThreshold": 3.0, "maxIters": 2000, "confidence": 0.995},
    "min_matches": 4,
    # Numerical guards only (not a trust check): inversion counts as failed above this condition number, and an
    # inverse mapping is undefined where w (normalised to median 1 over the inliers) is below min_w.
    "max_condition": 1e12,
    "min_w": 1e-6,
    "warp": "cv2.warpPerspective INTER_LINEAR BORDER_REPLICATE, float32 grey, keyframe -> frame",
    "block_patches": 2,
    "otsu": "skimage.filters.threshold_otsu nbins=256; low class = values <= threshold; "
            "separation = between-class variance / total variance",
    "align_max_grey": 10.0,  # our native frame vs Mage's frame; above this the frame numbering is wrong
}

# Phase B (evaluation) settings: frozen once Phase A on the development split (holdstill/splits/dev_videos.txt) is
# done (DESIGN.md, Decisions). eval_mage_vl.py --homography demote uses exactly these and refuses to run while this
# is None. The values frozen earlier from the 14 `full`-only videos (D, 0.5, 500, 12.0) were withdrawn on 2026-12-12
# when the user switched to the 20%/80% split. Re-frozen 2026-12-12 from Phase A on the 55 development videos (job
# 19536285, label-free; DESIGN.md, Decisions "Step 2 frozen settings (split)"): same values.
FROZEN_DEMOTE = {"mode": "demote", "transform": "D", "min_separation": 0.5, "min_blocks": 500, "ceiling": 12.0}

STATUS = ("ok", "keyframe", "bad_frame", "no_keyframe", "few_matches", "no_homography", "nonfinite", "singular",
          "inconsistent_w")
FAILURES = ("few_matches", "no_homography", "nonfinite", "singular", "inconsistent_w")


# ============================================================== settings

def normalize_settings(s: dict) -> dict:
    """Validated, canonical settings. measure: only the mode. demote: the Phase A choices are all required (ceiling
    may be None = no ceiling)."""
    s = dict(s or {})
    mode = s.get("mode")
    if mode not in MODES:
        raise ValueError(f"homography mode must be one of {MODES} (got {mode!r})")
    out = {"mode": mode, "version": VERSION, "fixed": FIXED}
    phase_a = ("transform", "min_separation", "min_blocks", "ceiling")
    if mode == "measure":
        given = [k for k in phase_a if s.get(k) is not None]
        if given:
            raise ValueError(f"measure mode takes no cutoff settings (got {given})")
        return out
    if s.get("transform") not in TRANSFORMS:
        raise ValueError(f"demote needs transform in {TRANSFORMS} (got {s.get('transform')!r})")
    try:
        min_sep = float(s["min_separation"])
        min_blocks = int(s["min_blocks"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("demote needs min_separation (0-1) and min_blocks (integer >= 2)") from None
    if not 0.0 <= min_sep <= 1.0 or min_blocks < 2:
        raise ValueError(f"min_separation must be in [0, 1] and min_blocks >= 2 (got {min_sep}, {min_blocks})")
    ceiling = s.get("ceiling")
    if ceiling is not None:
        ceiling = float(ceiling)
        if not ceiling > 0:
            raise ValueError(f"ceiling must be positive grey levels or None (got {ceiling})")
    out.update(transform=s["transform"], min_separation=min_sep, min_blocks=min_blocks, ceiling=ceiling)
    return out


def settings_json(s: dict) -> str:
    return json.dumps(s, sort_keys=True, separators=(",", ":"))


def settings_tag(s: dict) -> str:
    """Cache subfolder for these settings: mode plus a hash of everything (fixed settings included)."""
    return f"{s['mode']}-{hashlib.sha1(settings_json(s).encode()).hexdigest()[:10]}"


# ============================================================== geometry (pure functions)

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


def transform(values, name: str):
    values = np.asarray(values, np.float64)
    return np.log1p(values) if name == "log1p" else values


def untransform(value: float, name: str) -> float:
    return float(np.expm1(value)) if name == "log1p" else float(value)


def otsu(d_values, name: str) -> dict:
    """Otsu on D (grey levels) or log1p(D). threshold is in the transformed space, cutoff_grey in grey levels."""
    from skimage.filters import threshold_otsu

    x = transform(d_values, name)
    out = {"transform": name, "n": int(x.size)}
    if x.size == 0:
        return {**out, "reason": "no_blocks"}
    if float(np.ptp(x)) == 0.0:
        return {**out, "reason": "constant"}
    t = float(threshold_otsu(x, nbins=256))
    low = x <= t
    w0 = float(low.mean())
    sep = 0.0 if w0 in (0.0, 1.0) else w0 * (1 - w0) * (x[low].mean() - x[~low].mean()) ** 2 / x.var()
    return {**out, "threshold": t, "cutoff_grey": untransform(t, name), "separation": float(sep),
            "n_low": int(low.sum())}


def decide(d_eligible: np.ndarray, s: dict) -> dict:
    """The frozen demotion rule for one video: Otsu, fallbacks, optional ceiling. Returns the decision, including
    `threshold` (transformed space) when blocks are to be demoted, else `fallback`."""
    o = otsu(d_eligible, s["transform"])
    dec = {"otsu": o, "min_separation": s["min_separation"], "min_blocks": s["min_blocks"], "ceiling": s["ceiling"]}
    if o["n"] < s["min_blocks"]:
        return {**dec, "fallback": "few_blocks"}
    if "reason" in o:
        return {**dec, "fallback": o["reason"]}
    if o["separation"] < s["min_separation"]:
        return {**dec, "fallback": "low_separation"}
    t = o["threshold"]
    capped = False
    if s["ceiling"] is not None:
        tc = float(transform(s["ceiling"], s["transform"]))
        capped = tc < t
        t = min(t, tc)
    return {**dec, "fallback": None, "threshold": t, "cutoff_grey": untransform(t, s["transform"]),
            "ceiling_applied": capped}


# ============================================================== build-side state

class Demotion:
    def __init__(self, settings: dict, video: str, patch: int):
        self.s = settings
        self.video = video
        self.patch = int(patch)
        self.frames = None  # Mage's resized frames (BGR), from prepare_frames
        self.geom = None  # (resize_h, resize_w, pad_bottom, pad_right)
        self.rows = None
        self.video_info = {}
        self.groups = {}
        self.selector_calls = 0
        self.timing = {}

    # ---------------------------------------------------------- wrapped pipeline steps

    def on_prepare(self, result):
        frames, resize_h, resize_w, pad_bottom, pad_right = result
        self.frames = frames
        self.geom = (int(resize_h), int(resize_w), int(pad_bottom), int(pad_right))

    def on_groups(self, frame_ids, specs, probe_video):
        if self.rows is not None:
            raise RuntimeError("homography: groups were built twice in one build")
        if self.frames is None:
            raise RuntimeError("homography: groups were built before the frames were prepared")
        t_start = time.perf_counter()
        from codec_selector.codec_patch_gop.frame_utils import frame_is_bad
        from codec_selector.codec_patch_gop.video_processor import cv_reader_fetch_bitcost

        frame_ids = [int(x) for x in frame_ids]
        h1, w1 = self.frames[0].shape[:2]
        rh, rw, pb, pr = self.geom
        if (pb, pr) != (0, 0) or (rh, rw) != (h1, w1):
            # The reader scales straight to the padded size; the geometry below assumes no padding (true for every
            # VSI-Bench video). Refuse rather than guess.
            raise RuntimeError(f"homography: padded frames are not supported (resize {rh}x{rw}, pad {pb}/{pr})")
        bp = self.patch * FIXED["block_patches"]
        if h1 % bp or w1 % bp:
            raise RuntimeError(f"homography: frame {h1}x{w1} is not a whole number of {bp}-px blocks")
        nby, nbx = h1 // bp, w1 // bp
        meta = probe_video(self.video)
        native_hw = (int(meta.height), int(meta.width))
        good_all = [not frame_is_bad(f) for f in self.frames]

        processed = [(gi, sp) for gi, sp in enumerate(specs) if int(sp.end) - int(sp.start) >= 4]
        rows = []
        for gi, sp in processed:
            idx = list(range(int(sp.start), int(sp.end)))
            good = [good_all[i] for i in idx]
            key_pos = next((p for p, g in enumerate(good) if g), None)
            self.groups[gi] = {"group": gi, "frame_ids": [frame_ids[i] for i in idx], "good": good,
                               "key_pos": key_pos,
                               "keyframe": frame_ids[idx[key_pos]] if key_pos is not None else None}
            for p, i in enumerate(idx):
                rows.append({"group": gi, "position": p, "frame_id": frame_ids[i], "frame_index": i,
                             "is_keyframe": p == key_pos, "good": good[p],
                             "status": "keyframe" if p == key_pos else
                             ("bad_frame" if not good[p] else ("ok" if key_pos is not None else "no_keyframe"))})

        # Native frames from Mage's own reader (reader fix on): the same frame numbering as Mage's frames.
        t0 = time.perf_counter()
        want = sorted({r["frame_id"] for r in rows if r["status"] in ("ok", "keyframe")})
        items = cv_reader_fetch_bitcost(self.video, want, bitcost_grid="mb", export_pixels=1,
                                        out_w=native_hw[1], out_h=native_hw[0]) if want else []
        native = {int(it["frame_idx"]): it["pixels"] for it in items}
        if sorted(native) != want:
            raise RuntimeError("homography: the reader did not return the requested native frames")
        self.timing["fetch_native_sec"] = time.perf_counter() - t0
        for fid, px in native.items():
            if px.shape[:2] != native_hw:
                raise RuntimeError(f"homography: native frame {fid} is {px.shape[:2]}, expected {native_hw}")

        sift = make_sift()
        t0 = time.perf_counter()
        mage_grey = {}
        for r in rows:
            r.update(n_kp_keyframe=0, n_kp=0, n_matches=0, n_inliers=0, align_diff=np.nan,
                     H_native=np.full((3, 3), np.nan), H_grid=np.full((3, 3), np.nan),
                     in_view=np.zeros((nby, nbx), bool), D=np.full((nby, nbx), np.nan, np.float32))
            if r["frame_id"] in native:
                g_mage = grey(self.frames[r["frame_index"]])
                mage_grey[r["frame_id"]] = g_mage
                small = grey(cv2.resize(native[r["frame_id"]], (w1, h1), interpolation=cv2.INTER_AREA))
                r["align_diff"] = float(np.abs(small.astype(np.float32) - g_mage).mean())
                if r["align_diff"] > FIXED["align_max_grey"]:
                    raise RuntimeError(f"homography: frame {r['frame_id']}: our native frame differs from Mage's by "
                                       f"{r['align_diff']:.1f} grey levels; frame numbering is off")
        self.timing["align_check_sec"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        by_group = {}
        for r in rows:
            by_group.setdefault(r["group"], []).append(r)
        for gi, grows in by_group.items():
            g = self.groups[gi]
            if g["key_pos"] is None:
                continue
            key_id = g["keyframe"]
            key_pts, key_desc = features(sift, grey(native[key_id]))
            for r in grows:
                r["n_kp_keyframe"] = len(key_pts)
                if r["status"] != "ok":
                    continue
                pts, desc = features(sift, grey(native[r["frame_id"]]))
                r["n_kp"] = len(pts)
                pairs = ratio_matches(key_desc, desc)
                r["n_matches"] = len(pairs)
                H, inl, status = fit_homography(key_pts[pairs[:, 0]], pts[pairs[:, 1]])
                r["n_inliers"] = int(inl.sum())
                if status != "ok":
                    r["status"] = status
                    continue
                H_grid, Hinv_grid, status = to_grid(H, native_hw, (h1, w1), pts[pairs[inl, 1]])
                if status != "ok":
                    r["status"] = status
                    continue
                r["H_native"], r["H_grid"] = H, H_grid
                r["in_view"] = in_view_blocks(Hinv_grid, (h1, w1), bp)
                warped = warp_keyframe(mage_grey[key_id], H_grid, (h1, w1))
                D = block_d(mage_grey[r["frame_id"]], warped, bp).astype(np.float32)
                r["D"] = np.where(r["in_view"], D, np.nan).astype(np.float32)
        self.timing["geometry_sec"] = time.perf_counter() - t0

        for r in rows:
            r["eligible"] = (r["status"] == "ok") & r["in_view"] & np.isfinite(r["D"])
            r["demoted"] = np.zeros((nby, nbx), bool)
        d_elig = np.concatenate([r["D"][r["eligible"]] for r in rows]) if rows else np.zeros(0, np.float32)
        t0 = time.perf_counter()
        if self.s["mode"] == "measure":
            self.decision = {"mode": "measure", "otsu": {name: otsu(d_elig, name) for name in TRANSFORMS}}
        else:
            self.decision = {"mode": "demote", **decide(d_elig, self.s)}
            if self.decision["fallback"] is None:
                t = self.decision["threshold"]
                for r in rows:
                    with np.errstate(invalid="ignore"):
                        r["demoted"] = r["eligible"] & (transform(r["D"], self.s["transform"]) <= t)
        self.timing["otsu_sec"] = time.perf_counter() - t0
        for r in rows:
            r["score_original"] = np.full((nby, nbx), np.nan, np.float32)
            r["score_used"] = np.full((nby, nbx), np.nan, np.float32)
            r["baseline_selected"] = np.zeros((nby, nbx), bool)
            r["selected"] = np.zeros((nby, nbx), bool)
        self.rows = rows
        self.row_of = {(r["group"], r["frame_id"]): r for r in rows}
        self.grid = (nby, nbx)
        self.video_info = {"video": self.video, "native_hw": list(native_hw), "grid_hw": [h1, w1],
                           "patch": self.patch, "block_px": bp, "blocks_hw": [nby, nbx],
                           "n_groups": len(specs), "n_groups_processed": len(processed)}
        self.timing["on_groups_total_sec"] = time.perf_counter() - t_start

    def selector(self, inner, signature, args, kwargs):
        ba = signature.bind(*args, **kwargs)
        a = ba.arguments
        gi = int(a["group_idx"])
        if self.rows is None or gi not in self.groups:
            raise RuntimeError(f"homography: selector called for group {gi}, which was not measured")
        g = self.groups[gi]
        ids = [int(x) for x in a["group_frame_ids"]]
        if ids != g["frame_ids"]:
            raise RuntimeError(f"homography: group {gi} frames differ from the measured ones")
        good_in = [bool(x) for x in a["good_mask"]]
        if good_in != g["good"]:
            raise RuntimeError(f"homography: group {gi} good-frame mask differs from Mage's")
        given = a["group_block_scores"]
        if given is None:
            raise RuntimeError("homography: Mage's selector was called without block scores")
        nby, nbx = self.grid
        original = [np.asarray(b, np.float32).reshape(-1) for b in given]
        cand = [p for p, gd in enumerate(good_in) if gd and p != g["key_pos"]]
        top = max((float(original[p].max()) for p in cand), default=0.0)
        offset = top + 1.0
        used = [o.copy() for o in original]
        n_dem = 0
        for p in cand:
            dem = self.row_of[(gi, ids[p])]["demoted"].reshape(-1)
            if self.s["mode"] == "demote" and dem.any():
                used[p][dem] -= offset
                n_dem += int(dem.sum())
        # Mage's selector swaps a bad first frame with the first good one, in place, in every list it is given. The
        # pipeline's own block-score list is not passed through (ours is), so swap it the same way afterwards: the
        # score dump that wraps this reads it after the call.
        swap = None if good_in[0] else next((p for p in range(1, len(good_in)) if good_in[p]), None)
        ba.arguments["group_block_scores"] = [u.reshape(np.asarray(b).shape) for u, b in zip(used, given)]
        result = inner(*ba.args, **ba.kwargs)
        if swap is not None:
            given[0], given[swap] = given[swap], given[0]
        meta, keep = result[0], np.asarray(result[1])
        post_ids = [int(x) for x in meta["frame_ids"]]
        if g["keyframe"] is not None and post_ids[0] != g["keyframe"]:
            raise RuntimeError(f"homography: group {gi}: Mage's keyframe {post_ids[0]} is not {g['keyframe']}")

        # Baseline: Mage's top-k on the original scores, same order and code path as the selector.
        post_good = [bool(x) for x in a["good_mask"]]  # swapped in place by the selector
        by_id = {ids[p]: original[p] for p in range(len(ids))}
        s_full = keep.shape[1] * keep.shape[2]
        budget = max(0, (int(a["images_per_group"]) * s_full - s_full) // FIXED["block_patches"] ** 2)
        cat, owner = [], []
        for t in range(1, len(post_ids)):
            if post_good[t]:
                cat.append(by_id[post_ids[t]])
                owner.append(np.full(nby * nbx, post_ids[t]))
        base_pick = set()
        if cat and budget > 0:
            sc, ow = np.concatenate(cat), np.concatenate(owner)
            pos = np.concatenate([np.arange(nby * nbx)] * len(cat))
            k = min(budget, len(sc))
            topk = np.argpartition(-sc, kth=k - 1)[:k] if k < len(sc) else np.arange(len(sc))
            base_pick = {(int(ow[j]), int(pos[j])) for j in topk}
        sel_blocks = keep.reshape(len(post_ids), nby, 2, nbx, 2)
        any_b, all_b = sel_blocks.any(axis=(2, 4)), sel_blocks.all(axis=(2, 4))
        if not np.array_equal(any_b, all_b):
            raise RuntimeError(f"homography: group {gi}: a selected 2x2 block is only partly kept")
        for t, fid in enumerate(post_ids):
            r = self.row_of[(gi, fid)]
            r["score_original"] = by_id[fid].reshape(nby, nbx).copy()
            r["score_used"] = used[ids.index(fid)].reshape(nby, nbx).copy()
            r["selected"] = any_b[t].copy()
            b = np.zeros(nby * nbx, bool)
            for (f, j) in base_pick:
                if f == fid:
                    b[j] = True
            r["baseline_selected"] = b.reshape(nby, nbx) if not r["is_keyframe"] else any_b[t].copy()
        g.update(n_candidates=len(cand), top_candidate_score=top, demotion_offset=offset, n_demoted=n_dem,
                 block_budget=budget)
        self.selector_calls += 1
        return result

    # ---------------------------------------------------------- output

    def finish(self, out_dir: str):
        from pathlib import Path

        import skimage

        if self.rows is None:
            raise RuntimeError("homography: the groups were never measured")
        if self.selector_calls != len(self.groups):
            raise RuntimeError(f"homography: selector ran for {self.selector_calls} of {len(self.groups)} groups")
        rows = self.rows
        cand = [r for r in rows if not r["is_keyframe"] and r["good"]]
        for r in rows:
            if r["is_keyframe"] and r["demoted"].any():
                raise RuntimeError("homography: a keyframe block was demoted")
            changed = r["score_used"] != r["score_original"]
            if np.any(changed & ~r["demoted"]):
                raise RuntimeError(f"homography: frame {r['frame_id']}: a score changed outside the demotion mask")
        tot = lambda key: int(sum(int(r[key].sum()) for r in cand))  # noqa: E731
        removed = sum(int((r["baseline_selected"] & ~r["selected"]).sum()) for r in cand)
        added = sum(int((r["selected"] & ~r["baseline_selected"]).sum()) for r in cand)
        still = sum(int((r["selected"] & r["demoted"]).sum()) for r in cand)
        status_counts = {s: sum(r["status"] == s for r in rows) for s in STATUS}
        if self.s["mode"] == "measure" and (removed or added):
            raise RuntimeError("homography: measure mode changed Mage's selection")
        summary = {
            "settings": self.s, "tag": settings_tag(self.s),
            "versions": {"opencv": cv2.__version__, "numpy": np.__version__, "skimage": skimage.__version__,
                         "homography_demotion": VERSION},
            **self.video_info,
            "decision": self.decision,
            "counts": {"frames": len(rows), "candidate_frames": len(cand), "status": status_counts,
                       "in_view_blocks": tot("in_view"), "eligible_blocks": tot("eligible"),
                       "demoted_blocks": tot("demoted"), "baseline_selected_blocks": tot("baseline_selected"),
                       "selected_blocks": tot("selected"), "removed_from_baseline": removed,
                       "replacements": added, "demoted_still_selected": still},
            "align_diff_max": float(np.nanmax([r["align_diff"] for r in rows])) if rows else None,
            "groups": [{k: v for k, v in g.items() if k not in ("good",)} for g in self.groups.values()],
            "timing_sec": {k: round(v, 3) for k, v in self.timing.items()},
        }
        stack = lambda key, dt=None: np.stack([np.asarray(r[key], dt) for r in rows])  # noqa: E731
        np.savez_compressed(
            Path(out_dir) / NPZ_FILE,
            group=np.asarray([r["group"] for r in rows], np.int16),
            position=np.asarray([r["position"] for r in rows], np.int16),
            frame_id=np.asarray([r["frame_id"] for r in rows], np.int32),
            is_keyframe=np.asarray([r["is_keyframe"] for r in rows], bool),
            good=np.asarray([r["good"] for r in rows], bool),
            status=np.asarray([STATUS.index(r["status"]) for r in rows], np.int8),
            status_names=np.asarray(STATUS),
            n_kp_keyframe=np.asarray([r["n_kp_keyframe"] for r in rows], np.int32),
            n_kp=np.asarray([r["n_kp"] for r in rows], np.int32),
            n_matches=np.asarray([r["n_matches"] for r in rows], np.int32),
            n_inliers=np.asarray([r["n_inliers"] for r in rows], np.int32),
            H_native=stack("H_native", np.float64), H_grid=stack("H_grid", np.float64),
            align_diff=np.asarray([r["align_diff"] for r in rows], np.float32),
            in_view=stack("in_view", bool), eligible=stack("eligible", bool), demoted=stack("demoted", bool),
            D=stack("D", np.float32),
            score_original=stack("score_original", np.float32), score_used=stack("score_used", np.float32),
            baseline_selected=stack("baseline_selected", bool), selected=stack("selected", bool),
            settings=np.asarray(settings_json(self.s)),
        )
        (Path(out_dir) / JSON_FILE).write_text(json.dumps(summary, indent=2, default=_jsonable) + "\n")


def _jsonable(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


_STATE = None


def install(P, settings: dict, video: str, patch: int) -> Demotion:
    """Wrap Mage's pipeline module P (codec_selector.core.pipeline). Call before codec_logging wraps the selector,
    so the score dump wraps this and records Mage's original scores."""
    global _STATE
    if os.environ.get(READER_FIX_ENV) != "1":
        raise RuntimeError("homography: needs a reader-fixed build (copied frames would corrupt the geometry)")
    state = Demotion(normalize_settings(settings), video, patch)

    prepare = P.prepare_frames

    @functools.wraps(prepare)
    def prepare_frames(*a, **k):
        out = prepare(*a, **k)
        state.on_prepare(out)
        return out

    groups = P.build_readiness_groups

    @functools.wraps(groups)
    def build_readiness_groups(*a, **k):
        specs = groups(*a, **k)
        frame_ids = inspect.signature(groups).bind(*a, **k).arguments["frame_ids"]
        state.on_groups(frame_ids, specs, P.probe_video)
        return specs

    def build_fixed_groups(*a, **k):
        raise RuntimeError("homography: only Mage's readiness grouping is supported")

    selector = P.process_group_topk_2x2
    sig = inspect.signature(selector)

    # functools.wraps: codec_logging's score dump reads the selector's argument names through this wrapper.
    @functools.wraps(selector)
    def process_group_topk_2x2(*a, **k):
        return state.selector(selector, sig, a, k)

    P.prepare_frames = prepare_frames
    P.build_readiness_groups = build_readiness_groups
    P.build_fixed_groups = build_fixed_groups
    P.process_group_topk_2x2 = process_group_topk_2x2
    _STATE = state
    return state
