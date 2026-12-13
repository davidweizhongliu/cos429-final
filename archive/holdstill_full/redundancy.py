"""Step 2 redundancy test: which patches Mage-VL picked show content the model has already seen, and moved only
because the camera moved.

Mage keeps each group's keyframe whole and, from the group's other sampled frames, the top-scoring 2x2 blocks of
16 px patches (scored by H.264 bit cost). Its grid: the frame is resized (no crop) to a multiple of 32 px under
150k pixels and cut into 16 px patches, e.g. 640 x 480 -> 416 x 320 -> 20 x 26 patches of ~24.6 x 24 original px.
One 2x2 block is one visual token (a canvas of 20 x 26 patches = 130 tokens). Camera motion makes almost every block
expensive to code, so many picked blocks show scenery the model has already seen.

Seen map ("what the model has seen", carried forward in time):
  - Sources: the keyframe (all of it) and, for every later sampled frame, the blocks that are kept (picked by Mage
    and not dropped). Dropped blocks add nothing: their content was already seen elsewhere.
  - When the map moves to the next sampled frame, every source is carried with the codec-vector homographies chained
    between the two sampled frames (homography.py; strict: every step trusted, relaxed: every step valid). If that
    step fails, every source is forgotten, unless the optional ORB + MAGSAC fallback links the two frames directly
    (verified on the pixels). A source whose own transform becomes degenerate, or that is older than max_source_age
    frames, is forgotten.

A picked patch in a non-keyframe frame is redundant only if ONE source passes all checks; every check uses that
source (sources are tried newest first, up to max_candidates):
  (c)+(d) seen: that source covers (almost) all of the patch. A patch covered only by several sources together is
      not redundant ("mixed_sources"), so no check ever mixes provenance.
  (b) looks the same, against that source's pixels at the best small shift (<= the motion tolerance), after removing
      the frame-level exposure offset between the two frames: mean |dY|, the worst of 3x3 cells of |dY| (a small
      local change), mean |dCr| and |dCb| (a colour change of equal brightness) and the leftover mean dY (a local
      light) must all be small.
  (a) moved the way the camera moved: on every consecutive-frame step from that source to the current frame, the
      codec vectors where the patch was in that frame agree with that step's homography; a step is bad if more than
      a small share of the patch's sample points moved, and no bad step is allowed (a median over the patch or a
      quantile over steps can hide a small or brief motion). Steps without vectors are unknown, not zero error.
Checks run cheapest first and stop at the first failure (short_circuit). The unit dropped is Mage's 2x2 block:
dropped only if all its picked patches are redundant.

This module only decides; Mage is not changed (no integration yet). Thresholds: config.RedundancyConfig.
Mage's selections come from the baseline runs' dumps in results/mage_groups/<run>/<dataset>/<scene>.{json,npz}.
"""
import json
import os
import sys
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "holdstill"))
import config  # noqa: E402
import geometry_encode  # noqa: E402
import epipolar as ep  # noqa: E402  (Step 3, only for motion_reference="epipolar")
import homography as hg  # noqa: E402

MAGE_GROUPS = REPO / "results" / "mage_groups"
RUNS = {tc: f"mage_vl_codec_hevc_readerfix_tc{tc}_debiased" for tc in (32, 16, 8)}
REASONS = ("not_seen", "mixed_sources", "looks_different", "local_change", "color_change", "brightness_change", "detail_lost",
           "motion_unknown", "moved_independently")
MAGE_PATCH = 16  # px on Mage's resized frame (eval_mage_vl.py passes patch=16, as Mage's inference_base.py does)
MAGE_MAX_PIXELS = 150000  # codec_selector default
MOTION_SAMPLES = 4  # per side: 4 x 4 points per patch read the 8x8 residual grid (about one per cell)
COVER_SAMPLES = 6  # per side: 6 x 6 points per patch measure its coverage by a source (back-projected)
ORB_VERIFY = {"min_overlap": 0.3, "max_ratio": 0.6, "max_abs_err": 4.0}  # as in compare_alignment.py


# ------------------------------------------------------------------------------------------------- profiling
class Profile:
    """Seconds spent per stage (propagate, fallback, warp, photometric, motion), exclusive: time in a nested stage
    counts for that stage only."""

    def __init__(self):
        self.sec = {}
        self._stack = []  # [name, start, seconds spent in nested stages]

    @contextmanager
    def __call__(self, name):
        self._stack.append([name, time.perf_counter(), 0.0])
        try:
            yield
        finally:
            _, t, inner = self._stack.pop()
            dt = time.perf_counter() - t
            self.sec[name] = self.sec.get(name, 0.0) + dt - inner
            if self._stack:
                self._stack[-1][2] += dt


# --------------------------------------------------------------------------------------------- Mage's selections
@dataclass
class MageGroup:
    group: int
    keyframe: int
    frame_ids: list  # sampled frames, keyframe first, increasing
    selected: np.ndarray  # (n, hb, wb) bool: Mage's keep mask (keyframe all True)


def verify_mage_grid(width: int, height: int, hb: int, wb: int):
    """Raise unless Mage's own resize rule maps this frame to exactly hb x wb patches with no padding."""
    try:
        from codec_selector.core.frame_ops import resolve_prepared_frame_geometry
    except ImportError:  # Mage's codec package not installed
        resolve_prepared_frame_geometry = None
    if resolve_prepared_frame_geometry is not None:
        rh, rw, pb, pr, _, _ = resolve_prepared_frame_geometry(height, width, patch=MAGE_PATCH, max_dim=616,
                                                               block_size=2, max_pixels=MAGE_MAX_PIXELS)
        if (pb, pr) != (0, 0) or (rh, rw) != (hb * MAGE_PATCH, wb * MAGE_PATCH):
            raise ValueError(f"Mage grid mismatch: {width}x{height} -> {rw}x{rh} (+{pr},{pb}), record {wb}x{hb}")
    elif abs(width / wb - height / hb) / (width / wb) > 0.1:
        raise ValueError(f"implausible Mage grid {wb}x{hb} for {width}x{height}")


def load_mage_selection(video: str, tc: int, n_frames: int | None = None, width: int | None = None,
                        height: int | None = None) -> list:
    """Mage's groups and keep masks for one video and target canvas (readerfix HEVC baselines), with checks:
    frame order, whole 2x2 blocks, Mage's token counts, and (given width, height) Mage's own grid."""
    run = RUNS[tc]
    j = json.loads((MAGE_GROUPS / run / f"{video}.json").read_text())
    z = np.load(MAGE_GROUPS / run / f"{video}.npz")
    if not (j["reader_fix"] and j["target_canvas"] == tc and j["engine"] == "hevc"):
        raise ValueError(f"{video} tc{tc}: not a readerfix hevc record")
    if n_frames is not None and j["video_info"]["n_frames"] != n_frames:
        raise ValueError(f"{video}: Mage has {j['video_info']['n_frames']} frames, geometry {n_frames}")
    ids = [int(f) for g in j["groups"] for f in g["frame_ids"]]
    if [int(f) for f in z["frame_id"]] != ids:
        raise ValueError(f"{video} tc{tc}: score dump frame order differs from the group record")
    if any(b <= a for a, b in zip(ids, ids[1:])):
        raise ValueError(f"{video} tc{tc}: sampled frames are not increasing")
    sel, kf = z["selected"].astype(bool), z["is_keyframe"]
    hb, wb = sel.shape[1:]
    if hb % 2 or wb % 2:
        raise ValueError(f"{video} tc{tc}: odd patch grid {hb}x{wb}")
    if width is not None:
        verify_mage_grid(width, height, hb, wb)
    b = sel.reshape(len(sel), hb // 2, 2, wb // 2, 2)
    if not np.array_equal(b.any((2, 4)), b.all((2, 4))):
        raise ValueError(f"{video} tc{tc}: selection is not made of whole 2x2 blocks")
    tok = j["tokens"]
    if tok["n_keyframe_tokens"] != int(kf.sum()) * (hb * wb // 4) or \
            tok["n_inbetween_tokens"] != int(b[~kf].any((2, 4)).sum()):
        raise ValueError(f"{video} tc{tc}: token counts differ from the keep masks")
    groups, i = [], 0
    for g in j["groups"]:
        n = len(g["frame_ids"])
        if not (kf[i] and not kf[i + 1:i + n].any() and sel[i].all() and int(g["keyframe"]) == ids[i]):
            raise ValueError(f"{video} tc{tc} group {g['group']}: unexpected keyframe layout")
        groups.append(MageGroup(int(g["group"]), ids[i], ids[i:i + n], sel[i:i + n]))
        i += n
    return groups


class MageGrid:
    """Mage's patch grid on the original frame (whole-frame resize: patch c spans x in [c W / wb, (c+1) W / wb))."""

    def __init__(self, width: int, height: int, hb: int, wb: int):
        self.W, self.H, self.hb, self.wb = int(width), int(height), int(hb), int(wb)
        self.x_edges = np.round(np.arange(wb + 1) * width / wb).astype(int)
        self.y_edges = np.round(np.arange(hb + 1) * height / hb).astype(int)
        self.patch_px = width / wb  # one patch width in original pixels (the unit of distances)
        self.area = np.outer(np.diff(self.y_edges), np.diff(self.x_edges)).astype(np.float32)
        self._rows = np.repeat(np.arange(hb), np.diff(self.y_edges))
        self._cols = np.repeat(np.arange(wb), np.diff(self.x_edges))

    def rect(self, r: int, c: int):
        return self.x_edges[c], self.x_edges[c + 1], self.y_edges[r], self.y_edges[r + 1]

    def to_pixels(self, grid_mask: np.ndarray) -> np.ndarray:
        return grid_mask[self._rows[:, None], self._cols[None, :]]

    def patch_means(self, img: np.ndarray) -> np.ndarray:
        """(hb, wb) mean of a (H, W) image over each patch."""
        s = np.add.reduceat(np.add.reduceat(img.astype(np.float32), self.y_edges[:-1], 0), self.x_edges[:-1], 1)
        return s / self.area

    def covered(self, grid_mask: np.ndarray, q: np.ndarray) -> np.ndarray:
        """For points q (..., 2) in a frame's pixel coordinates: inside the frame, at least 1 px from the edge of the
        frame and of grid_mask's patches (as the eroded pixel masks), and in a patch of grid_mask."""
        out = np.ones(q.shape[:-1], bool)
        for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            x = np.floor(q[..., 0] + dx + 0.5)
            y = np.floor(q[..., 1] + dy + 0.5)
            ok = (x >= 1) & (x <= self.W - 2) & (y >= 1) & (y <= self.H - 2)
            xi = np.clip(x, 0, self.W - 1).astype(np.int64)
            yi = np.clip(y, 0, self.H - 1).astype(np.int64)
            out &= ok & grid_mask[self._rows[yi], self._cols[xi]]
        return out

    def frame_points(self, step: int = 8) -> np.ndarray:
        xs, ys = np.meshgrid(np.arange(step / 2, self.W, step), np.arange(step / 2, self.H, step))
        return np.stack([xs.ravel(), ys.ravel()], -1)

    def sample_points(self, rows: np.ndarray, cols: np.ndarray, k: int = MOTION_SAMPLES) -> np.ndarray:
        """(N, k*k, 2) points spread over each patch (pixel-centre coordinates)."""
        n_side = k
        k = (np.arange(n_side) + 0.5) / n_side
        fx, fy = np.meshgrid(k, k)
        x0, x1 = self.x_edges[cols], self.x_edges[cols + 1]
        y0, y1 = self.y_edges[rows], self.y_edges[rows + 1]
        x = x0[:, None] + (x1 - x0)[:, None] * fx.ravel()[None] - 0.5
        y = y0[:, None] + (y1 - y0)[:, None] * fy.ravel()[None] - 0.5
        return np.stack([x, y], axis=-1)


# ------------------------------------------------------------------------------------------- motion residuals
class MotionResiduals:
    """Per frame t: |codec vector - H[t] prediction| (px) on frame t's 8x8 grid; NaN where there is no inter vector.

    reference="local": the residual vector minus the median residual vector of the window x window cells around it
    (motion relative to the surroundings: smooth parallax of a static 3D scene cancels, an object moving against its
    background does not)."""

    def __init__(self, mv: dict, rec: dict, reference: str = "homography", window: int = 7, epipoles: dict | None = None,
                 prof: "Profile | None" = None):
        if reference not in ("homography", "local", "epipolar", "epipolar+local", "fundamental"):
            raise ValueError(f"unknown motion reference {reference!r}")
        if reference.startswith("epipolar") and epipoles is None:
            raise ValueError("motion reference 'epipolar' needs epipoles (epipolar.load_or_build / fit_video)")
        self.lazy = isinstance(epipoles, (ep.LazyEpipoles, ep.LazyFundamentals))
        if reference == "fundamental" and not isinstance(epipoles, ep.LazyFundamentals):
            raise ValueError("motion reference 'fundamental' needs epipolar.LazyFundamentals")
        if self.lazy and reference not in ("epipolar", "fundamental"):
            raise ValueError("lazy epipoles need motion_reference 'epipolar' (only there is the epipolar residual never "
                             "above Step 2's, so a homography pass decides for every patch that passes it)")
        self.reference, self.window, self.epipoles = reference, int(window), epipoles
        self._emaps = {}
        self.prof = prof or Profile()
        self.mv, self.rec = mv, rec
        self.W, self.H = int(rec["width"]), int(rec["height"])
        self.gw, self.gh = -(-self.W // 8), -(-self.H // 8)
        self._maps, self._vec = {}, {}

    def vectors(self, t: int) -> np.ndarray:
        """(2, gh, gw): where each 8x8 cell of frame t came from in frame t-1, as an offset (ref - cur, px); NaN
        without an inter vector."""
        if t not in self._vec:
            v = np.full((2, self.gh, self.gw), np.nan, np.float32)
            if t >= 1:
                cur, ref, _, _ = hg.get_correspondences(self.mv, t, self.W, self.H)
                if len(cur):
                    ix = np.clip(((cur[:, 0] + 0.5) // 8).astype(int), 0, self.gw - 1)
                    iy = np.clip(((cur[:, 1] + 0.5) // 8).astype(int), 0, self.gh - 1)
                    v[0, iy, ix], v[1, iy, ix] = ref[:, 0] - cur[:, 0], ref[:, 1] - cur[:, 1]
            self._vec[t] = v
        return self._vec[t]

    def track_back(self, f: int, lo: int, pts: np.ndarray, min_cov: float) -> dict:
        """Follow points (n, 2) of frame f back to every frame lo..f-1 along the codec vectors (median vector of the
        3x3 cells around the point at each step). {t: (n, 2) positions in frame t}; NaN once a step had vectors in
        fewer than min_cov of those cells."""
        out = {f: pts.astype(np.float64)}
        p = pts.astype(np.float64).copy()
        off = np.array([-8.0, 0.0, 8.0])
        dx, dy = np.meshgrid(off, off)
        for t in range(f, lo, -1):
            v = self.vectors(t)
            qx = p[:, 0:1] + dx.ravel()[None]
            qy = p[:, 1:2] + dy.ravel()[None]
            ok = np.isfinite(qx) & np.isfinite(qy)
            ix = np.clip(np.floor((np.where(ok, qx, 0) + 0.5) / 8).astype(int), 0, self.gw - 1)
            iy = np.clip(np.floor((np.where(ok, qy, 0) + 0.5) / 8).astype(int), 0, self.gh - 1)
            vx = np.where(ok, v[0, iy, ix], np.nan)
            vy = np.where(ok, v[1, iy, ix], np.nan)
            cov = np.isfinite(vx).mean(1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                step = np.stack([np.nanmedian(vx, 1), np.nanmedian(vy, 1)], 1)
            step[cov < min_cov] = np.nan
            p = p + step
            out[t - 1] = p.copy()
        return out

    def _local(self, cur, ref, Ht, ix, iy) -> np.ndarray:
        d = cur - hg.apply_homography(Ht, ref)  # residual vectors, (N, 2)
        v = np.full((2, self.gh, self.gw), np.nan, np.float32)
        v[0, iy, ix], v[1, iy, ix] = d[:, 0], d[:, 1]
        h = self.window // 2
        pad = np.pad(v, ((0, 0), (h, h), (h, h)), constant_values=np.nan)
        win = np.lib.stride_tricks.sliding_window_view(pad, (self.window, self.window), axis=(1, 2))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(win.reshape(2, self.gh, self.gw, -1), axis=-1)
        return np.hypot(v[0] - med[0], v[1] - med[1]).astype(np.float32)

    def map(self, t: int) -> np.ndarray:
        if t not in self._maps:
            m = np.full((self.gh, self.gw), np.nan, np.float32)
            Ht = self.rec["H"][t]
            if t >= 1 and np.all(np.isfinite(Ht)):
                cur, ref, _, _ = hg.get_correspondences(self.mv, t, self.W, self.H)
                if len(cur):
                    ix = np.clip(((cur[:, 0] + 0.5) // 8).astype(int), 0, self.gw - 1)
                    iy = np.clip(((cur[:, 1] + 0.5) // 8).astype(int), 0, self.gh - 1)
                    epi_ok = self.reference.startswith("epipolar") and not self.lazy and \
                        bool(self.epipoles["valid"][t])
                    if epi_ok:
                        with self.prof("epipolar"):  # Step 3: only motion off the epipolar lines counts
                            pred = hg.apply_homography(Ht, ref)
                            m[iy, ix] = ep.epipolar_residuals(pred, cur - pred, self.epipoles["E"][t])
                    elif self.reference in ("local", "epipolar+local"):
                        m = self._local(cur, ref, Ht, ix, iy)
                    else:  # homography, or epipolar without a usable epipole: Step 2
                        m[iy, ix] = hg.reprojection_errors(Ht, ref, cur)
            self._maps[t] = m
        return self._maps[t]

    def epi_map(self, t: int) -> np.ndarray:
        """Lazy mode: frame t's epipolar residual map, fitting t's epipole now if needed; Step 2's map without a valid
        epipole."""
        if t not in self._emaps:
            with self.prof("epipolar_fit"):
                e, ok = self.epipoles.get(t)
            m = self.map(t)
            if ok:
                with self.prof("epipolar"):
                    cur, ref, _, _ = hg.get_correspondences(self.mv, t, self.W, self.H)
                    ix = np.clip(((cur[:, 0] + 0.5) // 8).astype(int), 0, self.gw - 1)
                    iy = np.clip(((cur[:, 1] + 0.5) // 8).astype(int), 0, self.gh - 1)
                    pred = hg.apply_homography(self.rec["H"][t], ref)
                    m = np.full((self.gh, self.gw), np.nan, np.float32)
                    if self.reference == "fundamental":  # e is this frame's F
                        m[iy, ix] = ep.fundamental_residuals(ref, cur, pred, e)
                    else:
                        m[iy, ix] = ep.epipolar_residuals(pred, cur - pred, e)
            self._emaps[t] = m
        return self._emaps[t]

    def sample(self, t: int, pts: np.ndarray, epi: bool = False) -> np.ndarray:
        """Residuals (px) at (..., 2) points of frame t; NaN outside the frame or without a vector. epi (lazy mode):
        the epipolar map."""
        m = self.epi_map(t) if epi else self.map(t)
        ok = np.isfinite(pts).all(-1)
        ix = np.floor((np.where(ok, pts[..., 0], -1e9) + 0.5) / 8).astype(np.int64)
        iy = np.floor((np.where(ok, pts[..., 1], -1e9) + 0.5) / 8).astype(np.int64)
        inside = ok & (ix >= 0) & (ix < self.gw) & (iy >= 0) & (iy < self.gh)
        out = np.full(ix.shape, np.nan, np.float32)
        out[inside] = m[iy[inside], ix[inside]]
        return out


# -------------------------------------------------------------------------------------------- ORB + MAGSAC step
def orb_magsac_step(a_y: np.ndarray, b_y: np.ndarray, cache: dict, ka, kb):
    """Homography a -> b from ORB features + MAGSAC++, accepted only if it passes the endpoint pixel check."""
    orb = cache.setdefault("_orb", cv2.ORB_create(nfeatures=3000))
    for k, img in ((ka, a_y), (kb, b_y)):
        if k not in cache:
            kp, des = orb.detectAndCompute(img, None)
            cache[k] = (np.float32([p.pt for p in kp]).reshape(-1, 2), des)
    (pa, da), (pb, db) = cache[ka], cache[kb]
    if da is None or db is None or len(da) < 20 or len(db) < 20:
        return None
    m = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.8 * x[1].distance]
    if len(good) < 20:
        return None
    H, mask = cv2.findHomography(pa[[g.queryIdx for g in good]], pb[[g.trainIdx for g in good]], cv2.USAC_MAGSAC,
                                 3.0, maxIters=2000, confidence=0.999)
    if H is None or mask is None or mask.sum() < 20 or not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-12:
        return None
    H = H / H[2, 2]
    h, w = b_y.shape
    if hg.check_transform(H, w, h) is not None:
        return None
    warped = cv2.warpPerspective(a_y, H, (w, h), flags=cv2.INTER_LINEAR).astype(np.float32)
    valid = cv2.erode(cv2.warpPerspective(np.ones_like(a_y), H, (w, h), flags=cv2.INTER_NEAREST),
                      np.ones((5, 5), np.uint8)) > 0
    if valid.mean() < ORB_VERIFY["min_overlap"]:
        return None
    b = b_y.astype(np.float32)
    err, err0 = np.abs(b - warped)[valid].mean(), np.abs(b - a_y.astype(np.float32))[valid].mean()
    return H if (err <= ORB_VERIFY["max_abs_err"] or err <= ORB_VERIFY["max_ratio"] * err0) else None


# ---------------------------------------------------------------------------------------------------- seen map
@dataclass
class Source:
    frame: int
    grid: np.ndarray  # (hb, wb) bool: the patches of this frame the model saw
    is_keyframe: bool
    M: np.ndarray = field(default_factory=lambda: np.eye(3))  # this frame -> the seen map's current frame


class SeenMap:
    def __init__(self, rec: dict, grid: MageGrid, cfg: config.RedundancyConfig = config.REDUNDANCY,
                 prof: Profile | None = None):
        self.rec, self.grid, self.cfg = rec, grid, cfg
        self.prof = prof or Profile()
        self.sources, self.frame = [], None
        self.fallback_intervals = []  # (a, b): carried over this interval by ORB + MAGSAC, not by codec vectors
        self._orb_cache = {}

    def reset(self):
        self.sources, self.frame = [], None

    def advance(self, f: int, frames: dict | None = None) -> dict | None:
        """Map every source to frame f; returns the step's outcome (None if there was nothing to carry)."""
        cfg = self.cfg
        with self.prof("propagate"):
            n_before = len(self.sources)
            if cfg.max_source_age > 0:
                self.sources = [s for s in self.sources if f - s.frame <= cfg.max_source_age]
            n_aged = n_before - len(self.sources)
            if self.frame is None or n_before == 0 or f == self.frame:
                self.frame = f
                return None
            if not self.sources:
                self.frame = f
                return {"from": None, "to": f, "ok": False, "reason": "aged_out", "via": None, "n_untrusted": 0,
                        "n_sources_before": n_before, "n_aged_out": n_aged, "n_sources_after": 0}
            if cfg.seen_geometry == "direct_sift":
                return self._advance_direct(f, frames, n_before, n_aged)
            step = hg.chain_homographies(self.rec, self.frame, f, require_trusted=cfg.chain_mode == "strict")
            M, via = (step.M, "codec") if step.ok else (None, None)
        if M is None and cfg.fallback == "orb_magsac" and frames is not None:
            with self.prof("fallback"):
                M = orb_magsac_step(frames[self.frame][..., 0], frames[f][..., 0], self._orb_cache, self.frame, f)
                if M is not None:
                    via = "orb_magsac"
                    self.fallback_intervals.append((self.frame, f))
        with self.prof("propagate"):
            kept = []
            if M is not None:
                for s in self.sources:
                    T = M @ s.M
                    T = T / T[2, 2]
                    if hg.check_transform(T, self.grid.W, self.grid.H) is None:
                        s.M = T
                        kept.append(s)
            info = {"from": self.frame, "to": f, "ok": M is not None, "reason": step.reason, "via": via,
                    "n_untrusted": step.n_untrusted, "n_sources_before": n_before, "n_aged_out": n_aged,
                    "n_sources_after": len(kept)}
            self.sources = kept
            self.frame = f
        return info

    def _advance_direct(self, f: int, frames: dict, n_before: int, n_aged: int) -> dict:
        """Experiment (cfg.seen_geometry == "direct_sift"): each source mapped to frame f by a homography fitted
        directly to SIFT matches between the two frames (no chain); a source whose fit fails or fails the chain's
        check_transform is dropped, as a refused chain would drop it."""
        import sift_geometry as sg

        if frames is None:
            raise ValueError("direct_sift needs the frames")
        with self.prof("direct_sift"):
            if not hasattr(self, "_sift"):
                self._sift, self._feat, self._direct = cv2.SIFT_create(**sg.SIFT), {}, {}
            for k in {f} | {s.frame for s in self.sources}:
                if k not in self._feat:
                    self._feat[k] = sg.features(self._sift, np.ascontiguousarray(frames[k][..., 0]))
            kept, reasons = [], {}
            for s in self.sources:
                key = (s.frame, f)
                if key not in self._direct:
                    (pa, da), (pb, db) = self._feat[s.frame], self._feat[f]
                    pairs = sg.match(da, db)
                    H, _ = hg.fit_homography(pb[pairs[:, 1]].astype(np.float64), pa[pairs[:, 0]].astype(np.float64),
                                             config.HOMOGRAPHY_FIT)
                    reason = "fit_failed" if H is None else hg.check_transform(H, self.grid.W, self.grid.H)
                    self._direct[key] = (H if reason is None else None, reason)
                M, reason = self._direct[key]
                if M is None:
                    reasons[reason] = reasons.get(reason, 0) + 1
                else:
                    s.M = M
                    kept.append(s)
        info = {"from": self.frame, "to": f, "ok": bool(kept),
                "reason": None if kept else max(reasons, key=reasons.get), "via": "direct_sift" if kept else None,
                "n_untrusted": 0, "n_sources_before": n_before, "n_aged_out": n_aged, "n_sources_after": len(kept)}
        self.sources = kept
        self.frame = f
        return info

    def add(self, f: int, grid_mask: np.ndarray, is_keyframe: bool):
        if self.frame != f:
            raise ValueError("advance the seen map to this frame first")
        if grid_mask.any():
            self.sources.append(Source(f, grid_mask.copy(), is_keyframe))
        self.sources = self.sources[-self.cfg.max_sources:]


# --------------------------------------------------------------------------------------------------- decisions
def _step_inverses(rec: dict, f: int, lo: int) -> dict:
    """{t: map from frame f to frame t} for lo < t <= f, by chaining the steps backwards (NaN if a step is missing)."""
    out, A = {}, np.eye(3)  # A maps frame t to frame f
    for t in range(f, lo, -1):
        try:
            Ai = np.linalg.inv(A)
            out[t] = Ai / Ai[2, 2]
        except np.linalg.LinAlgError:
            out[t] = np.full((3, 3), np.nan)
        Ht = rec["H"][t]
        A = A @ Ht if np.all(np.isfinite(Ht)) else np.full((3, 3), np.nan)
    return out


def _grad(y: np.ndarray, m: np.ndarray) -> float:
    """Mean |horizontal| + mean |vertical| luma difference between neighbouring pixels inside mask m."""
    gx = np.abs(np.diff(y, axis=1))[m[:, 1:] & m[:, :-1]]
    gy = np.abs(np.diff(y, axis=0))[m[1:] & m[:-1]]
    return float((gx.mean() if gx.size else 0.0) + (gy.mean() if gy.size else 0.0))


def _photometric(cur: np.ndarray, img: np.ndarray, mask: np.ndarray, origin, offset: float, rect, S: int,
                 cfg: config.RedundancyConfig, base=(0, 0)) -> dict | None:
    """Best match (lowest mean |dY|) of the patch against ONE source's warped pixels within +-S px, and the other
    photometric numbers at that same shift. img, mask: the source warped onto a window of frame f whose top-left
    corner is origin (x, y) (the patch +- S px, clipped to the frame). None if no shift keeps the source's coverage."""
    x0, x1, y0, y1 = rect
    ox, oy = origin[0] - base[0], origin[1] - base[1]  # compare the patch with the source at rect + base + shift
    hw, ww = mask.shape
    a = cur[y0:y1, x0:x1].astype(np.float32)
    best = None
    for dy in range(-S, S + 1):
        for dx in range(-S, S + 1):
            ya, yb, xa, xb = y0 + dy - oy, y1 + dy - oy, x0 + dx - ox, x1 + dx - ox
            if ya < 0 or xa < 0 or yb > hw or xb > ww:
                continue
            m = mask[ya:yb, xa:xb]
            if m.mean() < cfg.min_seen_fraction:
                continue
            b = img[ya:yb, xa:xb].astype(np.float32)
            dY = a[..., 0] - b[..., 0]
            if cfg.photometric_mean == "global":
                dY = dY - offset
            elif cfg.photometric_mean == "patch":
                dY = dY - dY[m].mean()
            mae = float(np.abs(dY)[m].mean())
            d2 = dy * dy + dx * dx
            if best is None or mae < best[0] - 1e-6 or (abs(mae - best[0]) <= 1e-6 and d2 < best[4]):
                best = (mae, dY, m, b, d2, (dy + base[1], dx + base[0]))
    if best is None:
        return None
    mae, dY, m, b, _, shift = best
    ady = np.abs(dY)
    cells = [ady[np.ix_(ys, xs)][m[np.ix_(ys, xs)]] for ys in np.array_split(np.arange(dY.shape[0]), 3)
             for xs in np.array_split(np.arange(dY.shape[1]), 3)]
    cell = max((float(c.mean()) for c in cells if c.size), default=np.inf)
    chroma = float(max(np.abs(a[..., 1] - b[..., 1])[m].mean(), np.abs(a[..., 2] - b[..., 2])[m].mean()))
    g_cur, g_src = _grad(a[..., 0], m), _grad(b[..., 0], m)
    return {"mae": mae, "cell_mae": cell, "chroma_mae": chroma, "mean_resid": float(dY[m].mean()), "shift": shift,
            "detail_cur": g_cur, "detail_ratio": g_src / max(g_cur, 1e-6)}


def _photo_fail(p: dict | None, cfg) -> list:
    if p is None:
        return ["not_seen"]
    out = []
    if not p["mae"] <= cfg.max_photometric_mae:
        out.append("looks_different")
    if not p["cell_mae"] <= cfg.max_cell_mae:
        out.append("local_change")
    if not p["chroma_mae"] <= cfg.max_chroma_mae:
        out.append("color_change")
    if not abs(p["mean_resid"]) <= cfg.max_local_mean_difference:
        out.append("brightness_change")
    if p["detail_cur"] >= cfg.min_detail_level and not p["detail_ratio"] >= cfg.min_detail_ratio:
        out.append("detail_lost")  # the seen pixels are blurrier than the patch now (e.g. motion blur then)
    return out


def _motion(f: int, items: list, rows, cols, grid: MageGrid, rec, motion: MotionResiduals, cfg) -> dict:
    """Motion history for (patch index, source frame) pairs, vectorised over pairs per step.

    Lazy epipoles (motion.lazy): every pair is first checked against Step 2's homography alone. A pair that then
    fails as moved_independently, with enough known steps, is re-checked at its bad steps with those frames'
    epipolar residuals (fitted now), until more than max_bad_steps of them stay bad. The epipolar residual is never
    above Step 2's and the vectors are the same, so every decision equals the eager one; the logged step scores and
    bad-step counts can differ (pairs that pass keep Step 2's scores; settled pairs keep unre-checked steps)."""
    out = {}
    if not items:
        return out
    idx = np.array([i for i, _ in items])
    src = np.array([s for _, s in items])
    lo = int(src.min())
    inv = _step_inverses(rec, f, lo)
    pts = grid.sample_points(rows[idx], cols[idx])  # (n, S, 2) in frame f
    thr_px = cfg.max_motion_residual * grid.patch_px
    n = len(idx)
    q_step = 1.0 - cfg.max_moving_share
    ts = [t for t in range(lo + 1, f + 1) if (src < t).any()]
    T = len(ts)
    app = np.zeros((T, n), bool)
    known = np.zeros((T, n), bool)
    share = np.zeros((T, n), np.float32)
    score = np.zeros((T, n), np.float32)
    med = np.full((T, n), np.nan, np.float32)
    qs = [None] * T

    def step(r, sel, epi):
        """Fill row r (step ts[r]) for the pairs sel (bool (n,)), from Step 2's map or (epi) the epipolar one."""
        vals = motion.sample(ts[r], qs[r][sel[app[r]]], epi=epi)  # (k, S) px
        fin = np.isfinite(vals)
        kn = fin.mean(1) >= cfg.min_mv_coverage
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sc = np.nanquantile(np.where(fin, vals, np.nan), q_step, axis=1) / grid.patch_px
            md = np.nanmedian(np.where(fin, vals, np.nan), axis=1) / grid.patch_px
        known[r, sel] = kn
        share[r, sel] = np.where(kn, np.where(fin, vals > thr_px, False).sum(1) / np.maximum(fin.sum(1), 1), 0)
        score[r, sel] = np.where(kn, sc, 0)
        med[r, sel] = np.where(kn, md, np.nan)

    for r, t in enumerate(ts):
        a = src < t
        app[r] = a
        B = inv[t]
        if np.all(np.isfinite(B)):
            qs[r] = hg.apply_homography(B, pts[a].reshape(-1, 2)).reshape(int(a.sum()), -1, 2)
            step(r, a, epi=False)

    def bad():  # a bad step: more than max_moving_share of the patch's points moved more than max_motion_residual
        return known & (score > cfg.max_motion_residual)

    known_frac = known.sum(0) / np.maximum(app.sum(0), 1)
    if motion.lazy and cfg.motion_rule == "any_step_share":
        b = bad()
        alive = (b.sum(0) > cfg.max_bad_steps) & (known_frac >= cfg.min_known_steps)
        still = np.zeros(n, int)  # bad steps re-checked with the epipole and still bad
        rs = np.flatnonzero((b & alive[None]).any(1))
        # steps whose epipole is already fitted first; a pair is settled (moved) once more than max_bad_steps of its
        # re-checked steps stay bad, and its remaining steps are not fitted for it (the decision cannot change)
        rs = sorted(rs, key=lambda r: ts[r] not in motion.epipoles.E)
        for r in rs:
            sel = b[r] & alive
            if not sel.any():
                continue
            step(r, sel, epi=True)
            still += sel & known[r] & (score[r] > cfg.max_motion_residual)
            alive &= still <= cfg.max_bad_steps
    b = bad()
    n_bad = b.sum(0)
    max_share = np.where(known, share, 0).max(0) if T else np.zeros(n, np.float32)
    top = np.zeros((n, 3), np.float32)  # each pair's 3 highest step scores (patch widths), for offline sweeps
    if T:
        sc = -np.sort(-np.where(known, score, 0), 0)[:3].T
        top[:, :sc.shape[1]] = sc
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        q90 = np.nanquantile(med, cfg.motion_step_quantile, axis=0) if T else np.full(n, np.nan)
    for k, key in enumerate(items):
        moved = (q90[k] > cfg.max_motion_residual) if cfg.motion_rule == "median_quantile" else \
            (n_bad[k] > cfg.max_bad_steps)
        fails = (["motion_unknown"] if known_frac[k] < cfg.min_known_steps else []) + \
            (["moved_independently"] if moved else [])
        out[key] = {"known_frac": float(known_frac[k]), "max_moving_share": float(max_share[k]),
                    "n_bad_steps": int(n_bad[k]), "median_q": float(q90[k]), "step_scores": top[k], "fails": fails}
    return out


def assess_frame(f: int, frames: dict, selected: np.ndarray, seen_map: SeenMap, motion: MotionResiduals,
                 cfg: config.RedundancyConfig = config.REDUNDANCY, crops: bool = False,
                 seen_pixels: bool = False) -> dict:
    """Per picked patch of frame f: the source used, the metrics, the failed conditions and the decision.

    frames: {frame id: (H, W, 3) uint8 YCrCb} of the original video. Reported metrics belong to the source that
    made the patch redundant, otherwise to its first (newest) candidate; failed conditions are that candidate's (only
    the first one with short_circuit). crops: also return every dropped unit's pixels and the source pixels it
    matched (for reviewing drops by eye)."""
    grid, rec, prof = seen_map.grid, seen_map.rec, seen_map.prof
    W, Hh = grid.W, grid.H
    cur = frames[f]
    rows, cols = np.nonzero(selected)
    n = len(rows)
    kernel = np.ones((3, 3), np.uint8)
    sources = list(reversed(seen_map.sources))  # newest first

    # coverage of each picked patch by each source alone and by all together: back-project 6 x 6 points per patch
    # into every source frame (cheap; pixel masks are warped only for the sources actually compared)
    with prof("coverage"):
        pts = grid.sample_points(rows, cols, COVER_SAMPLES).reshape(-1, 2)
        fpts = grid.frame_points()
        cov = np.zeros((len(sources), n), np.float32)
        hit_any = np.zeros(len(pts), bool)
        frame_any = np.zeros(len(fpts), bool)
        Minvs = [np.linalg.inv(s.M) for s in sources]
        for k, s in enumerate(sources):
            Minv = Minvs[k]
            if n:
                hit = grid.covered(s.grid, hg.apply_homography(Minv, pts))
                cov[k] = hit.reshape(n, -1).mean(1)
                hit_any |= hit
            frame_any |= grid.covered(s.grid, hg.apply_homography(Minv, fpts))
        union_cov = hit_any.reshape(n, -1).mean(1) if n else np.zeros(0, np.float32)
        seen_share = float(frame_any.mean())
    images, offsets, masks = {}, {}, {}

    def source_mask(k):
        if k not in masks:
            with prof("pictures"):
                s = sources[k]
                wm = cv2.warpPerspective(grid.to_pixels(s.grid).astype(np.uint8), s.M, (W, Hh),
                                         flags=cv2.INTER_NEAREST, borderValue=0)
                masks[k] = cv2.erode(wm, kernel) > 0  # stay off the interpolated border
        return masks[k]

    fxy = fpts.astype(np.int64)
    S = int(round(cfg.photometric_max_shift * grid.patch_px))

    def source_offset(k):
        """Frame-level luma offset between frame f and source k: median over points every 8 px they share."""
        if k not in offsets:
            with prof("warp"):
                q = hg.apply_homography(Minvs[k], fpts)
                ok = np.isfinite(q).all(1) & (q[:, 0] >= 0) & (q[:, 0] <= W - 1) & (q[:, 1] >= 0) & \
                    (q[:, 1] <= Hh - 1)
                o = 0.0
                if ok.sum() >= 16:
                    sv = cv2.remap(frames[sources[k].frame][..., 0], q[ok, 0].astype(np.float32)[None],
                                   q[ok, 1].astype(np.float32)[None], cv2.INTER_LINEAR)[0]
                    o = float(np.median(cur[..., 0][fxy[ok, 1], fxy[ok, 0]].astype(np.float32) - sv))
                offsets[k] = o if abs(o) <= cfg.max_global_offset else 0.0
        return offsets[k]

    def source_window(k, i, base=(0, 0)):
        """Source k warped onto patch i moved by base, +- S px (clipped to the frame) only: pixels, coverage mask,
        top-left."""
        with prof("warp"):
            x0, x1, y0, y1 = grid.rect(rows[i], cols[i])
            x0, x1, y0, y1 = x0 + base[0], x1 + base[0], y0 + base[1], y1 + base[1]
            wx0, wx1, wy0, wy1 = max(x0 - S, 0), min(x1 + S, W), max(y0 - S, 0), min(y1 + S, Hh)
            xs, ys = np.meshgrid(np.arange(wx0, wx1, dtype=np.float64), np.arange(wy0, wy1, dtype=np.float64))
            q = hg.apply_homography(Minvs[k], np.stack([xs.ravel(), ys.ravel()], 1)).reshape(*xs.shape, 2)
            q = np.nan_to_num(q, nan=-1e6, posinf=-1e6, neginf=-1e6)
            img = cv2.remap(frames[sources[k].frame], q[..., 0].astype(np.float32), q[..., 1].astype(np.float32),
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            return img, grid.covered(sources[k].grid, q), (wx0, wy0)

    def source_image(k):
        """Source k's whole frame warped into frame f (pictures only)."""
        if k not in images:
            with prof("pictures"):
                images[k] = cv2.warpPerspective(frames[sources[k].frame], sources[k].M, (W, Hh), flags=cv2.INTER_LINEAR)
        return images[k]
    metrics = {k: np.full(n, np.nan, np.float32) for k in ("mae", "cell_mae", "chroma_mae", "mean_resid", "offset",
                                                          "detail_cur", "detail_ratio", "known_frac",
                                                          "max_moving_share", "median_q")}
    n_bad = np.full(n, -1, np.int32)
    step_scores = np.full((n, 3), np.nan, np.float32)
    shift = np.zeros((n, 2), np.int8)
    source = np.full(n, -1, np.int32)
    fail = {k: np.zeros(n, bool) for k in REASONS}
    redundant = np.zeros(n, bool)
    cands = [[k for k in range(len(sources)) if cov[k, i] >= cfg.min_seen_fraction][:cfg.max_candidates]
             for i in range(n)]
    primary = {}  # failed conditions of each patch's first candidate
    for i in range(n):
        if not cands[i]:
            primary[i] = ["mixed_sources" if union_cov[i] >= cfg.min_seen_fraction else "not_seen"]

    def put_photo(i, k, p, off):
        source[i] = sources[k].frame
        metrics["offset"][i] = off
        if p is not None:
            for key in ("mae", "cell_mae", "chroma_mae", "mean_resid", "detail_cur", "detail_ratio"):
                metrics[key][i] = p[key]
            shift[i] = p["shift"]

    def put_motion(i, m):
        for key in ("known_frac", "max_moving_share", "median_q"):
            metrics[key][i] = m[key]
        n_bad[i] = m["n_bad_steps"]
        step_scores[i] = m["step_scores"]

    # where to compare: the homography's position, or (photometric_anchor="codec") where the codec vectors say the
    # patch's content was in the source frame, moved into frame f by the source's homography
    tracks = None
    if cfg.photometric_anchor == "codec" and n and any(cands):
        with prof("track"):
            lo = min(sources[k].frame for c in cands for k in c)
            centres = grid.sample_points(rows, cols, 1)[:, 0]
            tracks = motion.track_back(f, lo, centres, cfg.min_mv_coverage)
            centres_f = centres

    def anchor(i, k):
        if tracks is None:
            return (0, 0)
        q = tracks[sources[k].frame][i]
        if not np.all(np.isfinite(q)):
            return (0, 0)
        d = hg.apply_homography(sources[k].M, q[None])[0] - centres_f[i]
        if not np.all(np.isfinite(d)) or np.hypot(*d) > cfg.max_compensation * grid.patch_px:
            return (0, 0)
        return (int(round(d[0])), int(round(d[1])))

    state = {i: 0 for i in range(n) if cands[i]}  # patch -> index of the candidate being tried
    while state:
        pending = []
        with prof("photometric"):
            for i, j in list(state.items()):
                k = cands[i][j]
                off = source_offset(k)
                base = anchor(i, k)
                img, wmask, origin = source_window(k, i, base)
                p = _photometric(cur, img, wmask, origin, off, grid.rect(rows[i], cols[i]), S, cfg, base)
                fl = _photo_fail(p, cfg)
                if j == 0:
                    put_photo(i, k, p, off)
                if fl and cfg.short_circuit:
                    if j == 0:
                        primary[i] = fl[:1]
                    state[i] = j + 1
                else:
                    pending.append((i, j, k, fl, p, off))
        with prof("motion"):
            res = _motion(f, list({(i, sources[k].frame) for i, _, k, _, _, _ in pending}), rows, cols, grid, rec,
                          motion, cfg)
        for i, j, k, fl, p, off in pending:
            m = res[(i, sources[k].frame)]
            if j == 0:
                put_motion(i, m)
            allf = fl + m["fails"]
            if not allf:
                redundant[i] = True
                put_photo(i, k, p, off)
                put_motion(i, m)
                state[i] = len(cands[i])
                continue
            if j == 0:
                primary[i] = allf[:1] if cfg.short_circuit else allf
            state[i] = j + 1
        state = {i: j for i, j in state.items() if j < len(cands[i])}
    for i, fl in primary.items():
        if not redundant[i]:
            for r in fl:
                fail[r][i] = True

    # the dropped unit
    drop_grid = np.zeros_like(selected)
    if cfg.unit == "block":
        red_grid = np.zeros_like(selected)
        red_grid[rows, cols] = redundant
        hb2, wb2 = selected.shape[0] // 2, selected.shape[1] // 2
        sel_b = selected[:hb2 * 2, :wb2 * 2].reshape(hb2, 2, wb2, 2)
        red_b = red_grid[:hb2 * 2, :wb2 * 2].reshape(hb2, 2, wb2, 2)
        block_drop = sel_b.any((1, 3)) & ~(sel_b & ~red_b).any((1, 3))
        drop_grid[:hb2 * 2, :wb2 * 2] = np.repeat(np.repeat(block_drop, 2, 0), 2, 1)
        drop_grid &= selected
        n_units, n_dropped = int(sel_b.any((1, 3)).sum()), int(block_drop.sum())
    else:
        drop_grid[rows, cols] = redundant
        n_units, n_dropped = n, int(redundant.sum())
    crop_list = []
    if crops:
        step = 2 if cfg.unit == "block" else 1
        frame_to_k = {s.frame: k for k, s in enumerate(sources)}
        for r0, c0 in zip(*np.nonzero(drop_grid[::step, ::step])):
            r0, c0 = int(r0) * step, int(c0) * step
            x0, y0 = grid.x_edges[c0], grid.y_edges[r0]
            x1, y1 = grid.x_edges[min(c0 + step, grid.wb)], grid.y_edges[min(r0 + step, grid.hb)]
            i = int(np.flatnonzero((rows == r0) & (cols == c0))[0])
            img = source_image(frame_to_k[int(source[i])])
            sy, sx = int(shift[i][0]), int(shift[i][1])  # the matched position (codec anchor + fine shift)
            sy = int(np.clip(sy, -y0, Hh - y1))
            sx = int(np.clip(sx, -x0, W - x1))
            crop_list.append({"row": r0, "col": c0, "cur": cur[y0:y1, x0:x1, 0].copy(),
                              "seen": img[y0 + sy:y1 + sy, x0 + sx:x1 + sx, 0].copy(), "source": int(source[i]),
                              "shift": (sy, sx)})
    union = None
    if seen_pixels:  # pixel mask of the whole seen map, for pictures only
        with prof("pictures"):
            union = np.zeros((Hh, W), bool)
            for k in range(len(sources)):
                union |= source_mask(k)
    return {"rows": rows, "cols": cols, "seen_union": union_cov.astype(np.float32),
            "seen_best": (cov.max(0) if len(sources) else np.zeros(n)).astype(np.float32), "source": source,
            "n_candidates": np.array([len(c) for c in cands], np.int16), "shift": shift, "n_bad_steps": n_bad,
            "step_scores": step_scores,
            **metrics, "fail": fail, "redundant": redundant, "dropped": drop_grid[rows, cols],
            "kept_grid": selected & ~drop_grid, "n_units": n_units, "n_dropped_units": n_dropped,
            "seen_share_of_frame": seen_share, "seen": union, "crops": crop_list}


def run_selection(video: str | None, tc: int | None, rec: dict, mv: dict, frames: dict,
                  cfg: config.RedundancyConfig = config.REDUNDANCY, keep_seen: bool = False, crops: bool = False,
                  groups: list | None = None, epipoles=None):
    """Go through Mage's sampled frames in time order. Returns ([one record per sampled frame, keyframes included],
    MageGrid, Profile). groups: Mage's groups (default: loaded and checked for video and tc). epipoles: Step 3's
    epipoles to use (a fit_video dict, or an epipolar.LazyEpipoles to share its fits across calls); default: built
    per cfg.epipole_fit."""
    W, Hh = int(rec["width"]), int(rec["height"])
    if groups is None:
        groups = load_mage_selection(video, tc, len(rec["H"]), W, Hh)
    hb, wb = groups[0].selected.shape[1:]
    grid = MageGrid(W, Hh, hb, wb)
    prof = Profile()
    if cfg.seen_geometry not in ("chain", "direct_sift"):
        raise ValueError(f"unknown seen_geometry {cfg.seen_geometry!r}")
    if cfg.epipole_fit not in ("eager", "lazy"):
        raise ValueError(f"unknown epipole_fit {cfg.epipole_fit!r}")
    if cfg.motion_reference == "fundamental":  # alternative Step 3: codec-fitted F, always lazy
        if not isinstance(epipoles, ep.LazyFundamentals):
            f_root = os.environ.get("HOLDSTILL_FUNDAMENTAL_ROOT")  # experiment: F precomputed elsewhere (SIFT)
            epipoles = (ep.CachedFundamentals(Path(f_root) / video / os.environ.get("HOLDSTILL_FUNDAMENTAL_FILE",
                                                                                     "fundamentals.npz")) if f_root and video
                        else ep.LazyFundamentals(mv, rec))
    elif not cfg.motion_reference.startswith("epipolar"):
        epipoles = None
    elif cfg.epipole_fit == "lazy":  # Step 3, fitted on demand by the motion check (shareable across tcs: pass one in)
        if not isinstance(epipoles, ep.LazyEpipoles):
            epipoles = ep.LazyEpipoles(mv, rec)
    elif epipoles is None:  # Step 3 (Ablation 2), eager: fitted for every frame, cached per video
        with prof("epipolar_fit"):
            epipoles = ep.load_or_build(video, rec, mv) if video else ep.fit_video(mv, rec)
    motion = MotionResiduals(mv, rec, cfg.motion_reference, cfg.motion_window, epipoles, prof)
    seen_map = SeenMap(rec, grid, cfg, prof)
    out = []
    for g in groups:
        if not cfg.across_groups:
            seen_map.reset()
        for i, f in enumerate(g.frame_ids):
            step = seen_map.advance(f, frames)
            row = {"group": g.group, "frame": f, "is_keyframe": i == 0, "step": step}
            if i == 0:
                seen_map.add(f, np.ones((hb, wb), bool), True)
                row["n_units"] = (hb // 2) * (wb // 2) if cfg.unit == "block" else hb * wb
                row["seen_share_of_frame"] = 1.0
            else:
                res = assess_frame(f, frames, g.selected[i], seen_map, motion, cfg, crops=crops, seen_pixels=keep_seen)
                seen_map.add(f, res.pop("kept_grid"), False)
                seen = res.pop("seen")
                if keep_seen:
                    res["seen"] = seen
                row.update(res)
            out.append(row)
    return out, grid, prof


def needed_frames(video: str, n_frames: int, tcs=(32, 16, 8)) -> set:
    return {f for tc in tcs for g in load_mage_selection(video, tc, n_frames) for f in g.frame_ids}


def decode_frames(path, need: set) -> dict:
    """{frame index: (H, W, 3) uint8 YCrCb} for the needed frames of a video (presentation order)."""
    import av

    out = {}
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        s.thread_count = 2  # FFmpeg's default is one thread per core: 48 workers x 80 threads hit the task limit
        for i, fr in enumerate(c.decode(s)):
            if i in need:
                out[i] = cv2.cvtColor(fr.to_ndarray(format="rgb24"), cv2.COLOR_RGB2YCrCb)
            if i >= max(need):
                break
    return out


def load_inputs(video: str, tcs=(32, 16, 8)):
    """(rec, mv, frames): cached homographies, geometry motion vectors, and every sampled frame in colour (YCrCb)."""
    sys.path.insert(0, str(REPO / "scripts" / "evaluation"))
    import vsibench

    dataset, scene = video.split("/")
    rec = hg.load(dataset, scene)
    mv = dict(np.load(geometry_encode.out_dir(dataset, scene) / "motion_vectors.npz"))
    need = needed_frames(video, len(rec["H"]), tcs)
    frames = decode_frames(vsibench.video_path({"dataset": dataset, "scene_name": scene}), need)
    return rec, mv, frames
