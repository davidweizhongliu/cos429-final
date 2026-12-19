"""HoldStill's decision (Step 2, with Step 3 in the motion check): which patches Mage-VL picked show content the model
has already seen, and moved only because the camera moved.

Mage keeps each group's keyframe whole and, from the group's other sampled frames, the top-scoring 2x2 blocks of
16 px patches (scored by H.264 bit cost). Its grid: the frame is resized (no crop) to a multiple of 32 px under
150k pixels and cut into 16 px patches, e.g. 640 x 480 -> 416 x 320 -> 20 x 26 patches of ~24.6 x 24 original px.
One 2x2 block is one visual token (a canvas of 20 x 26 patches = 130 tokens). Camera motion makes almost every block
expensive to code, so many picked blocks show scenery the model has already seen.

Seen map ("what the model has seen", carried forward in time):
  - Sources: the keyframe (all of it) and, for every later sampled frame, the blocks that are kept (picked by Mage
    and not dropped). Dropped blocks add nothing: their content was already seen elsewhere.
  - When the map moves to the next sampled frame, every source is carried with the codec-vector homographies chained
    between the two sampled frames (homography.py; every step must be valid, not necessarily trusted). If that step
    fails, every source is forgotten. A source whose own transform becomes degenerate, or that is older than
    max_source_age frames, is forgotten.

A picked patch in a non-keyframe frame is redundant only if ONE source passes all checks; every check uses that
source (sources are tried newest first, up to max_candidates):
  (c)+(d) seen: that source covers (almost) all of the patch. A patch covered only by several sources together is
      not redundant, so no check ever mixes provenance.
  (b) looks the same, against that source's pixels at the best small shift (<= the motion tolerance), after removing
      the frame-level exposure offset between the two frames: mean |dY|, the worst of 3x3 cells of |dY| (a small
      local change), mean |dCr| and |dCb| (a colour change of equal brightness) and the leftover mean dY (a local
      light) must all be small.
  (a) moved the way the camera moved: on every consecutive-frame step from that source to the current frame, the
      codec vectors where the patch was in that frame agree with that step's homography; a step is bad if more than
      a small share of the patch's sample points moved, and no bad step is allowed (a median over the patch or a
      quantile over steps can hide a small or brief motion). Steps without vectors are unknown, not zero error.
      Step 3 (cfg.step3, fundamental.py): a step that fails against the homography is re-checked against the frame's
      codec-fitted F, so static content off the homography's plane (parallax) is not mistaken for motion.
Checks run cheapest first and stop at the first failure. The unit dropped is Mage's 2x2 block: dropped if at least
min_block_redundant_share of its picked patches are redundant (sweep A: 3 of 4).

This module only decides; export_entries.py writes the decisions for the evaluation. Thresholds:
config.RedundancyConfig.
Mage's selections come from the baseline runs' dumps in results/mage_groups/<run>/<dataset>/<scene>.{json,npz}.
"""
import json
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "holdstill"))
import config  # noqa: E402
import fundamental as fm  # noqa: E402  (Step 3)
import geometry_encode  # noqa: E402
import homography as hg  # noqa: E402

MAGE_GROUPS = REPO / "results" / "mage_groups"
RUNS = {tc: f"mage_vl_codec_hevc_readerfix_tc{tc}_debiased" for tc in (32, 16, 8)}
MAGE_PATCH = 16  # px on Mage's resized frame (eval_mage_vl.py passes patch=16, as Mage's inference_base.py does)
MAGE_MAX_PIXELS = 150000  # codec_selector default
MOTION_SAMPLES = 4  # per side: 4 x 4 points per patch read the 8x8 residual grid (about one per cell)
COVER_SAMPLES = 6  # per side: 6 x 6 points per patch measure its coverage by a source (back-projected)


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
        self._rows = np.repeat(np.arange(hb), np.diff(self.y_edges))
        self._cols = np.repeat(np.arange(wb), np.diff(self.x_edges))

    def rect(self, r: int, c: int):
        return self.x_edges[c], self.x_edges[c + 1], self.y_edges[r], self.y_edges[r + 1]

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
    With fundamentals (Step 3): fund_map(t), the same with the significant homography outliers measured against the
    frame's F (fitted on demand), where t has a valid F."""

    def __init__(self, mv: dict, rec: dict, fundamentals: "fm.LazyFundamentals | None" = None):
        self.fundamentals = fundamentals
        self.mv, self.rec = mv, rec
        self.W, self.H = int(rec["width"]), int(rec["height"])
        self.gw, self.gh = -(-self.W // 8), -(-self.H // 8)
        self._maps, self._fmaps = {}, {}

    def _cells(self, cur):
        ix = np.clip(((cur[:, 0] + 0.5) // 8).astype(int), 0, self.gw - 1)
        iy = np.clip(((cur[:, 1] + 0.5) // 8).astype(int), 0, self.gh - 1)
        return ix, iy

    def map(self, t: int) -> np.ndarray:
        if t not in self._maps:
            m = np.full((self.gh, self.gw), np.nan, np.float32)
            Ht = self.rec["H"][t]
            if t >= 1 and np.all(np.isfinite(Ht)):
                cur, ref, _, _ = hg.get_correspondences(self.mv, t, self.W, self.H)
                if len(cur):
                    ix, iy = self._cells(cur)
                    m[iy, ix] = hg.reprojection_errors(Ht, ref, cur)
            self._maps[t] = m
        return self._maps[t]

    def fund_map(self, t: int) -> np.ndarray:
        """Step 3: frame t's residual map against its F (fitted now if needed); Step 2's map without a valid F."""
        if t not in self._fmaps:
            F, ok = self.fundamentals.get(t)
            m = self.map(t)
            if ok:
                cur, ref, _, _ = hg.get_correspondences(self.mv, t, self.W, self.H)
                ix, iy = self._cells(cur)
                pred = hg.apply_homography(self.rec["H"][t], ref)
                m = np.full((self.gh, self.gw), np.nan, np.float32)
                m[iy, ix] = fm.fundamental_residuals(ref, cur, pred, F)
            self._fmaps[t] = m
        return self._fmaps[t]

    def sample(self, t: int, pts: np.ndarray, fund: bool = False) -> np.ndarray:
        """Residuals (px) at (..., 2) points of frame t; NaN outside the frame or without a vector. fund: Step 3's
        map."""
        m = self.fund_map(t) if fund else self.map(t)
        ok = np.isfinite(pts).all(-1)
        ix = np.floor((np.where(ok, pts[..., 0], -1e9) + 0.5) / 8).astype(np.int64)
        iy = np.floor((np.where(ok, pts[..., 1], -1e9) + 0.5) / 8).astype(np.int64)
        inside = ok & (ix >= 0) & (ix < self.gw) & (iy >= 0) & (iy < self.gh)
        out = np.full(ix.shape, np.nan, np.float32)
        out[inside] = m[iy[inside], ix[inside]]
        return out


# ---------------------------------------------------------------------------------------------------- seen map
@dataclass
class Source:
    frame: int
    grid: np.ndarray  # (hb, wb) bool: the patches of this frame the model saw
    M: np.ndarray = field(default_factory=lambda: np.eye(3))  # this frame -> the seen map's current frame


class SeenMap:
    def __init__(self, rec: dict, grid: MageGrid, cfg: config.RedundancyConfig = config.REDUNDANCY):
        self.rec, self.grid, self.cfg = rec, grid, cfg
        self.sources, self.frame = [], None

    def advance(self, f: int):
        """Map every source to frame f, forgetting the ones that are too old or can no longer be mapped."""
        prev, self.frame = self.frame, f
        self.sources = [s for s in self.sources if f - s.frame <= self.cfg.max_source_age]
        if not self.sources or f == prev:
            return
        step = hg.chain_homographies(self.rec, prev, f, require_trusted=False)
        kept = []
        if step.ok:
            for s in self.sources:
                T = step.M @ s.M
                T = T / T[2, 2]
                if hg.check_transform(T, self.grid.W, self.grid.H) is None:
                    s.M = T
                    kept.append(s)
        self.sources = kept

    def add(self, f: int, grid_mask: np.ndarray):
        if self.frame != f:
            raise ValueError("advance the seen map to this frame first")
        if grid_mask.any():
            self.sources.append(Source(f, grid_mask.copy()))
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


def _looks_the_same(cur: np.ndarray, img: np.ndarray, mask: np.ndarray, origin, offset: float, rect, S: int,
                    cfg: config.RedundancyConfig) -> bool:
    """Check (b): the patch against ONE source's warped pixels at the best shift (lowest mean |dY|) within +-S px,
    every photometric number at that same shift. img, mask: the source warped onto a window of frame f whose top-left
    corner is origin (x, y) (the patch +- S px, clipped to the frame). False if no shift keeps the source's coverage."""
    x0, x1, y0, y1 = rect
    ox, oy = origin  # compare the patch with the source at rect + shift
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
            dY = a[..., 0] - b[..., 0] - offset
            mae = float(np.abs(dY)[m].mean())
            d2 = dy * dy + dx * dx
            if best is None or mae < best[0] - 1e-6 or (abs(mae - best[0]) <= 1e-6 and d2 < best[4]):
                best = (mae, dY, m, b, d2)
    if best is None:
        return False
    mae, dY, m, b, _ = best
    ady = np.abs(dY)
    cells = [ady[np.ix_(ys, xs)][m[np.ix_(ys, xs)]] for ys in np.array_split(np.arange(dY.shape[0]), 3)
             for xs in np.array_split(np.arange(dY.shape[1]), 3)]
    cell = max((float(c.mean()) for c in cells if c.size), default=np.inf)
    chroma = float(max(np.abs(a[..., 1] - b[..., 1])[m].mean(), np.abs(a[..., 2] - b[..., 2])[m].mean()))
    g_cur, g_src = _grad(a[..., 0], m), _grad(b[..., 0], m)
    detail_kept = not g_cur >= cfg.min_detail_level or g_src / max(g_cur, 1e-6) >= cfg.min_detail_ratio
    return (mae <= cfg.max_photometric_mae and cell <= cfg.max_cell_mae and chroma <= cfg.max_chroma_mae
            and abs(float(dY[m].mean())) <= cfg.max_local_mean_difference
            and detail_kept)  # the seen pixels are not blurrier than the patch now (e.g. motion blur then)


def _moved_with_camera(f: int, items: list, rows, cols, grid: MageGrid, rec, motion: MotionResiduals, cfg) -> dict:
    """Check (a) for (patch index, source frame) pairs: {pair: passed}, vectorised over pairs per step.

    Step 3 (motion.fundamentals): every pair is first checked against Step 2's homography alone. A pair that then
    fails on bad steps, with enough known steps, is re-checked at its bad steps with those frames' F
    residuals (F fitted now), until more than max_bad_steps of them stay bad. The F residual is never above Step 2's
    and the vectors are the same, so this equals checking every step against F."""
    if not items:
        return {}
    idx = np.array([i for i, _ in items])
    src = np.array([s for _, s in items])
    lo = int(src.min())
    inv = _step_inverses(rec, f, lo)
    pts = grid.sample_points(rows[idx], cols[idx])  # (n, S, 2) in frame f
    n = len(idx)
    q_step = 1.0 - cfg.max_moving_share
    ts = [t for t in range(lo + 1, f + 1) if (src < t).any()]
    T = len(ts)
    app = np.zeros((T, n), bool)
    known = np.zeros((T, n), bool)
    score = np.zeros((T, n), np.float32)
    qs = [None] * T

    def step(r, sel, fund):
        """Fill row r (step ts[r]) for the pairs sel (bool (n,)), from Step 2's map or (fund) Step 3's."""
        vals = motion.sample(ts[r], qs[r][sel[app[r]]], fund=fund)  # (k, S) px
        fin = np.isfinite(vals)
        kn = fin.mean(1) >= cfg.min_mv_coverage
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sc = np.nanquantile(np.where(fin, vals, np.nan), q_step, axis=1) / grid.patch_px
        known[r, sel] = kn
        score[r, sel] = np.where(kn, sc, 0)

    for r, t in enumerate(ts):
        a = src < t
        app[r] = a
        B = inv[t]
        if np.all(np.isfinite(B)):
            qs[r] = hg.apply_homography(B, pts[a].reshape(-1, 2)).reshape(int(a.sum()), -1, 2)
            step(r, a, fund=False)

    def bad():  # a bad step: more than max_moving_share of the patch's points moved more than max_motion_residual
        return known & (score > cfg.max_motion_residual)

    known_frac = known.sum(0) / np.maximum(app.sum(0), 1)
    if motion.fundamentals is not None:
        b = bad()
        alive = (b.sum(0) > cfg.max_bad_steps) & (known_frac >= cfg.min_known_steps)
        still = np.zeros(n, int)  # bad steps re-checked with F and still bad
        rs = np.flatnonzero((b & alive[None]).any(1))
        # steps whose F is already fitted first; a pair is settled (moved) once more than max_bad_steps of its
        # re-checked steps stay bad, and its remaining steps are not fitted for it (the decision cannot change)
        rs = sorted(rs, key=lambda r: ts[r] not in motion.fundamentals.E)
        for r in rs:
            sel = b[r] & alive
            if not sel.any():
                continue
            step(r, sel, fund=True)
            still += sel & known[r] & (score[r] > cfg.max_motion_residual)
            alive &= still <= cfg.max_bad_steps
    ok = (known_frac >= cfg.min_known_steps) & (bad().sum(0) <= cfg.max_bad_steps)
    return {key: bool(ok[k]) for k, key in enumerate(items)}


def assess_frame(f: int, frames: dict, selected: np.ndarray, seen_map: SeenMap, motion: MotionResiduals,
                 cfg: config.RedundancyConfig = config.REDUNDANCY) -> np.ndarray:
    """(hb, wb) bool: the picked patches of frame f that are dropped.

    frames: {frame id: (H, W, 3) uint8 YCrCb} of the original video."""
    grid, rec = seen_map.grid, seen_map.rec
    W, Hh = grid.W, grid.H
    cur = frames[f]
    rows, cols = np.nonzero(selected)
    n = len(rows)
    sources = list(reversed(seen_map.sources))  # newest first

    # (c)+(d) coverage of each picked patch by each source: back-project 6 x 6 points per patch into the source frame
    pts = grid.sample_points(rows, cols, COVER_SAMPLES).reshape(-1, 2)
    cov = np.zeros((len(sources), n), np.float32)
    Minvs = [np.linalg.inv(s.M) for s in sources]
    if n:
        for k, s in enumerate(sources):
            cov[k] = grid.covered(s.grid, hg.apply_homography(Minvs[k], pts)).reshape(n, -1).mean(1)

    fpts = grid.frame_points()
    fxy = fpts.astype(np.int64)
    S = int(round(cfg.photometric_max_shift * grid.patch_px))
    offsets = {}

    def source_offset(k):
        """Frame-level luma offset between frame f and source k: median over points every 8 px they share."""
        if k not in offsets:
            q = hg.apply_homography(Minvs[k], fpts)
            ok = np.isfinite(q).all(1) & (q[:, 0] >= 0) & (q[:, 0] <= W - 1) & (q[:, 1] >= 0) & (q[:, 1] <= Hh - 1)
            o = 0.0
            if ok.sum() >= 16:
                sv = cv2.remap(frames[sources[k].frame][..., 0], q[ok, 0].astype(np.float32)[None],
                               q[ok, 1].astype(np.float32)[None], cv2.INTER_LINEAR)[0]
                o = float(np.median(cur[..., 0][fxy[ok, 1], fxy[ok, 0]].astype(np.float32) - sv))
            offsets[k] = o if abs(o) <= cfg.max_global_offset else 0.0
        return offsets[k]

    def source_window(k, i):
        """Source k warped onto patch i +- S px (clipped to the frame) only: pixels, coverage mask, top-left."""
        x0, x1, y0, y1 = grid.rect(rows[i], cols[i])
        wx0, wx1, wy0, wy1 = max(x0 - S, 0), min(x1 + S, W), max(y0 - S, 0), min(y1 + S, Hh)
        xs, ys = np.meshgrid(np.arange(wx0, wx1, dtype=np.float64), np.arange(wy0, wy1, dtype=np.float64))
        q = hg.apply_homography(Minvs[k], np.stack([xs.ravel(), ys.ravel()], 1)).reshape(*xs.shape, 2)
        q = np.nan_to_num(q, nan=-1e6, posinf=-1e6, neginf=-1e6)
        img = cv2.remap(frames[sources[k].frame], q[..., 0].astype(np.float32), q[..., 1].astype(np.float32),
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return img, grid.covered(sources[k].grid, q), (wx0, wy0)

    redundant = np.zeros(n, bool)
    cands = [[k for k in range(len(sources)) if cov[k, i] >= cfg.min_seen_fraction][:cfg.max_candidates]
             for i in range(n)]
    trying = {i: 0 for i in range(n) if cands[i]}  # patch -> index of the candidate source being tried
    while trying:
        same = []  # (patch, source) pairs that look the same; their motion is checked together
        for i, j in trying.items():
            k = cands[i][j]
            off = source_offset(k)
            img, wmask, origin = source_window(k, i)
            if _looks_the_same(cur, img, wmask, origin, off, grid.rect(rows[i], cols[i]), S, cfg):
                same.append((i, sources[k].frame))
        passed = _moved_with_camera(f, same, rows, cols, grid, rec, motion, cfg)
        for i, _ in (p for p, ok in passed.items() if ok):
            redundant[i] = True
        trying = {i: j + 1 for i, j in trying.items() if not redundant[i] and j + 1 < len(cands[i])}

    # the dropped unit: Mage's 2x2 block (one token), if enough of its picked patches are redundant
    red_grid = np.zeros_like(selected)
    red_grid[rows, cols] = redundant
    hb2, wb2 = selected.shape[0] // 2, selected.shape[1] // 2  # whole blocks: load_mage_selection checks the grid
    sel_b, red_b = selected.reshape(hb2, 2, wb2, 2), red_grid.reshape(hb2, 2, wb2, 2)
    n_sel, n_red = sel_b.sum((1, 3)), red_b.sum((1, 3))
    block_drop = (n_sel > 0) & (n_red >= cfg.min_block_redundant_share * n_sel - 1e-9)
    return np.repeat(np.repeat(block_drop, 2, 0), 2, 1) & selected


def run_selection(video: str, tc: int, rec: dict, mv: dict, frames: dict,
                  cfg: config.RedundancyConfig = config.REDUNDANCY) -> tuple[list, np.ndarray, np.ndarray]:
    """Go through Mage's sampled frames in time order. Returns (frame ids, is_keyframe (n,), dropped (n, hb, wb))."""
    W, Hh = int(rec["width"]), int(rec["height"])
    groups = load_mage_selection(video, tc, len(rec["H"]), W, Hh)
    hb, wb = groups[0].selected.shape[1:]
    grid = MageGrid(W, Hh, hb, wb)
    motion = MotionResiduals(mv, rec, fm.LazyFundamentals(mv, rec) if cfg.step3 else None)
    seen_map = SeenMap(rec, grid, cfg)
    ids, is_key, dropped = [], [], []
    for g in groups:  # what the model saw in earlier groups counts as seen (Mage's token order is in time)
        for i, f in enumerate(g.frame_ids):
            seen_map.advance(f)
            if i == 0:  # the keyframe: kept whole
                drop = np.zeros((hb, wb), bool)
                seen_map.add(f, np.ones((hb, wb), bool))
            else:
                drop = assess_frame(f, frames, g.selected[i], seen_map, motion, cfg)
                seen_map.add(f, g.selected[i] & ~drop)
            ids.append(f)
            is_key.append(i == 0)
            dropped.append(drop)
    return ids, np.array(is_key), np.stack(dropped)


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
    sys.path.insert(0, str(REPO / "evaluation"))
    import vsibench

    dataset, scene = video.split("/")
    rec = hg.load(dataset, scene)
    mv = dict(np.load(geometry_encode.out_dir(dataset, scene) / "motion_vectors.npz"))
    need = needed_frames(video, len(rec["H"]), tcs)
    frames = decode_frames(vsibench.video_path({"dataset": dataset, "scene_name": scene}), need)
    return rec, mv, frames
