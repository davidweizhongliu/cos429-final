#!/usr/bin/env python
"""Synthetic tests for holdstill/redundancy.py (no real video involved).

A textured world seen by a camera that pans 1 px per frame (so every consecutive-frame homography is a known
translation), 8x8 codec vectors generated from the true motion (intra where content first appears), and Mage-style
groups with chosen picked blocks. Each scenario states which picked blocks must be dropped or kept, and is run with
the current rules (v2) and with the earlier v1 rules (per-patch mean removal, luma only, no cell / colour / local
brightness checks, per-step median + 90th percentile over steps for motion, no source age limit) to show what the
changes fix. Mixed sources are tested on the seen map directly.

    python holdstill/test_redundancy.py        # writes results/redundancy/_checks/synthetic_tests.json
"""
import dataclasses
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "holdstill"))
import config  # noqa: E402
import redundancy as rd  # noqa: E402

W, H, HB, WB = 640, 480, 20, 26
V = 1  # camera pan, px per frame (content moves left)
N = 33  # frames 0..32
SAMPLED = [0, 8, 16, 24, 32]
OUT = REPO / "results" / "redundancy" / "_checks"
V2 = config.REDUNDANCY
V1 = dataclasses.replace(config.REDUNDANCY, photometric_mean="patch", max_cell_mae=np.inf, max_chroma_mae=np.inf,
                         max_local_mean_difference=20.0, motion_rule="median_quantile", max_source_age=0,
                         min_detail_ratio=0.0)
GRID = rd.MageGrid(W, H, HB, WB)


def texture(h, w, seed, lo=30, hi=225):
    rng = np.random.default_rng(seed)
    t = sum(cv2.resize(rng.normal(0, 1, (max(h // s, 2), max(w // s, 2))).astype(np.float32), (w, h),
                       interpolation=cv2.INTER_CUBIC) / (k + 1) for k, s in enumerate((32, 8, 3)))
    t = (t - t.min()) / (t.max() - t.min() + 1e-9)
    return (lo + (hi - lo) * t).astype(np.float32)


class Scene:
    """World texture + objects; renders YCrCb frames, codec vectors and the homography record."""

    def __init__(self, seed=0):
        self.world = np.stack([texture(H + 64, W + 2 * N + 64, seed), 128 + 0.3 * (texture(H + 64, W + 2 * N + 64,
                               seed + 1) - 128), 128 + 0.3 * (texture(H + 64, W + 2 * N + 64, seed + 2) - 128)], -1)
        self.objects = []  # dicts: tex (h, w, 3), pos(t) -> (x, y) top-left in FRAME coords or None if absent
        self.parallax = None  # (x, y) -> extra horizontal codec motion (px) of the background (vectors only)
        self.edits = {}  # t -> list of functions(frame float32 HxWx3) applied after rendering (appearance changes)

    def add_object(self, tex, pos):
        self.objects.append({"tex": tex, "pos": pos})

    def frame(self, t):
        f = self.world[32:32 + H, 32 + V * t:32 + V * t + W].copy()
        for o in self.objects:
            p = o["pos"](t)
            if p is None:
                continue
            x, y = int(round(p[0])), int(round(p[1]))
            h, w = o["tex"].shape[:2]
            f[y:y + h, x:x + w] = o["tex"]
        for e in self.edits.get(t, []):
            e(f)
        return np.clip(f, 0, 255).astype(np.uint8)

    def owner(self, t, x, y):
        """Index of the topmost object covering frame point (x, y) at t, or -1 for the background."""
        for k in range(len(self.objects) - 1, -1, -1):
            p = self.objects[k]["pos"](t)
            if p is None:
                continue
            h, w = self.objects[k]["tex"].shape[:2]
            if p[0] <= x < p[0] + w and p[1] <= y < p[1] + h:
                return k
        return -1

    def vectors(self):
        rows = {k: [] for k in ("w", "h", "dst_x", "dst_y", "motion_x", "motion_y", "motion_scale", "source")}
        offsets = [0, 0]
        for t in range(1, N):
            n = 0
            for by in range(H // 8):
                for bx in range(W // 8):
                    cx, cy = bx * 8 + 4, by * 8 + 4  # FFmpeg centre (pixel-corner origin)
                    k = self.owner(t, cx - 0.5, cy - 0.5)
                    if k >= 0:
                        p0, p1 = self.objects[k]["pos"](t - 1), self.objects[k]["pos"](t)
                        if p0 is None:
                            continue  # appeared: intra
                        d = (p0[0] - p1[0], p0[1] - p1[1])
                    else:
                        if self.owner(t - 1, cx - 0.5 + V, cy - 0.5) >= 0:
                            continue  # background that was hidden at t-1 (disoccluded): intra
                        d = (V + (self.parallax(cx, cy) if self.parallax else 0), 0)
                    for key, val in (("w", 8), ("h", 8), ("dst_x", cx), ("dst_y", cy), ("motion_x", d[0] * 4),
                                     ("motion_y", d[1] * 4), ("motion_scale", 4), ("source", -1)):
                        rows[key].append(val)
                    n += 1
            offsets.append(offsets[-1] + n)
        mv = {k: np.asarray(v, np.float64 if k.startswith("motion") else np.int32) for k, v in rows.items()}
        mv["frame_offsets"] = np.asarray(offsets, np.int64)
        return mv

    def record(self, untrusted=(), missing=()):
        Hs = np.tile(np.array([[1, 0, -V], [0, 1, 0], [0, 0, 1]], float), (N, 1, 1))
        Hs[0] = np.nan
        for t in missing:
            Hs[t] = np.nan
        trusted = np.ones(N, bool)
        trusted[0] = False
        trusted[list(untrusted) + list(missing)] = False
        return {"H": Hs, "trusted": trusted, "width": W, "height": H}


def groups(picks: dict):
    """picks: {sampled frame: [(block row, block col), ...]} -> one Mage group over SAMPLED."""
    sel = np.zeros((len(SAMPLED), HB, WB), bool)
    sel[0] = True
    for i, f in enumerate(SAMPLED[1:], 1):
        for br, bc in picks.get(f, []):
            sel[i, 2 * br:2 * br + 2, 2 * bc:2 * bc + 2] = True
    return [rd.MageGroup(0, 0, list(SAMPLED), sel)]


def block_px(br, bc):
    return GRID.x_edges[2 * bc], GRID.x_edges[2 * bc + 2], GRID.y_edges[2 * br], GRID.y_edges[2 * br + 2]


def run(scene, picks, cfg, rec=None):
    frames = {t: cv2.cvtColor(cv2.cvtColor(scene.frame(t), cv2.COLOR_YCrCb2RGB), cv2.COLOR_RGB2YCrCb)
              for t in SAMPLED}  # round-trip like decoded video
    rows, _, _ = rd.run_selection(None, None, rec or scene.record(), scene.vectors(), frames, cfg,
                                  groups=groups(picks))
    out = {}
    for r in rows:
        if r["is_keyframe"]:
            continue
        for br, bc in picks.get(r["frame"], []):
            sel = (r["rows"] // 2 == br) & (r["cols"] // 2 == bc)
            reasons = sorted({k for k in rd.REASONS if r["fail"][k][sel].any()})
            out[(r["frame"], br, bc)] = {"dropped": bool(r["dropped"][sel].all()), "reasons": reasons}
    return out, rows


def case(name, scene, picks, expect, cfg_kw=None, rec=None, v1=True):
    """expect: {(frame, br, bc): (dropped?, required reason or None)}."""
    res = {"name": name, "checks": []}
    for label, base in (("v2", V2),) + ((("v1", V1),) if v1 else ()):
        cfg = dataclasses.replace(base, **(cfg_kw or {}))
        got, _ = run(scene, picks, cfg, rec)
        for key, (want_drop, want_reason) in expect.items():
            g = got[key]
            want = (want_reason,) if isinstance(want_reason, str) else want_reason
            ok = g["dropped"] == want_drop and (want is None or any(w in g["reasons"] for w in want))
            res["checks"].append({"rules": label, "block": list(key), "want_dropped": want_drop,
                                  "want_reason": want_reason, "dropped": g["dropped"], "reasons": g["reasons"],
                                  "ok": bool(ok)})
    res["v2_ok"] = all(c["ok"] for c in res["checks"] if c["rules"] == "v2")
    res["v1_ok"] = all(c["ok"] for c in res["checks"] if c["rules"] == "v1") if v1 else None
    return res


# ----------------------------------------------------------------------------------------------------- scenarios
def t_control():
    s = Scene(1)
    picks = {8: [(4, 4), (6, 8), (4, 12)]}  # two inside the keyframe's view, one at the right edge (new content)
    return case("control: camera pan only", s, picks,
                {(8, 4, 4): (True, None), (8, 6, 8): (True, None), (8, 4, 12): (False, "not_seen")})


def t_moving_object(cfg_kw=None, v1=True):
    s = Scene(2)
    tex = np.stack([texture(64, 64, 20), np.full((64, 64), 128.), np.full((64, 64), 128.)], -1)
    s.add_object(tex, lambda t: (200 + 3 * t, 200))  # moves right 3 px/frame on screen, independently
    picks = {8: [(4, 4), (4, 5)]}  # blocks over the object at frame 8 (x 224..288, y 200..264)
    return case("moving object", s, picks, {(8, 4, 4): (False, None), (8, 4, 5): (False, None)}, cfg_kw, v1=v1)


def t_brief_local_motion(cfg_kw=None, v1=True):
    """A 16x16 part of one patch moves out and back during 2 of 24 steps: identical at the endpoints."""
    s = Scene(3)
    tex = np.stack([texture(16, 16, 30), np.full((16, 16), 128.), np.full((16, 16), 128.)], -1)
    x_kf, y = 304, 216  # world-fixed small object (moves with the scene) ...
    s.add_object(tex, lambda t: (x_kf - V * t + (8 if t in (10, 11) else 0), y))  # ... except a hop at t = 10, 11
    picks = {24: [(4, 5)]}  # block holding the object at frame 24 (x 280, y 216)
    return case("brief + localized motion (2 of 24 steps, 1/3 of a patch)", s, picks, {(24, 4, 5): (False, None)},
                cfg_kw, v1=v1)


def t_parallax_and_local_reference():
    """Static scene whose codec vectors drift smoothly off the homography (up to 6 px at the bottom, like parallax of
    a tilted floor; pixels unchanged): the homography reference calls it moving, the local reference does not. The
    local reference must still catch the moving object and the brief local motion."""
    s = Scene(6)
    s.parallax = lambda x, y: 6.0 * y / H  # above epipolar.py's 3 px evidence threshold on half the frame
    out = [case("smooth parallax, homography reference (known false alarm)", s, {16: [(8, 6)]},
                {(16, 8, 6): (False, "moved_independently")}, v1=False),
           case("smooth parallax, local reference", s, {16: [(8, 6)]}, {(16, 8, 6): (True, None)},
                cfg_kw={"motion_reference": "local"}, v1=False),
           case("smooth parallax, epipolar reference (Step 3)", s, {16: [(8, 6)]}, {(16, 8, 6): (True, None)},
                cfg_kw={"motion_reference": "epipolar"}, v1=False),
           case("smooth parallax, epipolar reference, lazy epipole fit", s, {16: [(8, 6)]}, {(16, 8, 6): (True, None)},
                cfg_kw={"motion_reference": "epipolar", "epipole_fit": "lazy"}, v1=False),
           case("smooth parallax, fundamental reference (codec F, MAGSAC++)", s, {16: [(8, 6)]},
                {(16, 8, 6): (True, None)}, cfg_kw={"motion_reference": "fundamental"}, v1=False)]
    for kw in ({"motion_reference": "local"}, {"motion_reference": "epipolar"},
               {"motion_reference": "epipolar", "epipole_fit": "lazy"}, {"motion_reference": "fundamental"}):
        for t in (t_moving_object, t_brief_local_motion):
            r = t(cfg_kw=kw, v1=False)
            r["name"] += f", {kw['motion_reference']} reference" + (", lazy epipole fit" if "epipole_fit" in kw else "")
            out.append(r)
    return out


def t_codec_anchor():
    """Step 3, motion-compensated comparison. A static strip nearer than the background moves 1.5 px/frame on screen
    against the background's 1 px (parallax): at frame 16 it is 8 px from where the homography puts it, so it looks
    different there; tracked back along the codec vectors it is found where it really was. Known limitation: a slow
    independent motion (0.5 px/frame, within the per-step motion tolerance, no usable epipole in this scene) is
    tracked the same way and dropped; recorded, not hidden."""
    tex = np.stack([texture(96, 96, 60), 128 + 0.3 * (texture(96, 96, 61) - 128), np.full((96, 96), 128.)], -1)
    s = Scene(13)
    s.add_object(tex, lambda t: (280 - 1.5 * t, 200))  # world-fixed, nearer: faster on screen
    picks = {16: [(5, 6)]}
    out = [case("near static strip (parallax 8 px at frame 16), homography anchor", s, picks,
                {(16, 5, 6): (False, ("looks_different", "local_change"))}, v1=False),
           case("near static strip (parallax 8 px at frame 16), codec anchor (Step 3)", s, picks,
                {(16, 5, 6): (True, None)}, cfg_kw={"photometric_anchor": "codec"}, v1=False)]
    s2 = Scene(14)
    s2.add_object(tex, lambda t: (280 - V * t, 200 + 0.5 * t))  # moves down 0.5 px/frame by itself
    r = case("KNOWN LIMITATION: slow independent motion (0.5 px/frame), codec anchor: dropped", s2, picks,
             {(16, 5, 6): (True, None)}, cfg_kw={"photometric_anchor": "codec"}, v1=False)
    out.append(r)
    for kw in ({"photometric_anchor": "codec"}, {"photometric_anchor": "codec", "motion_reference": "epipolar+local"}):
        for t in (t_moving_object, t_brief_local_motion):
            r = t(cfg_kw=kw, v1=False)
            r["name"] += ", codec anchor" + (" + epipolar+local" if "motion_reference" in kw else "")
            out.append(r)
    return out


def t_disocclusion():
    s = Scene(4)
    occ = np.stack([np.full((96, 96), 60.), np.full((96, 96), 150.), np.full((96, 96), 110.)], -1)
    occ[..., 0] += texture(96, 96, 40, -20, 20)
    s.add_object(occ, lambda t: (240, 150) if t == 0 else None)  # gone after the keyframe: background revealed
    picks = {8: [(3, 5), (4, 5)]}
    return case("disocclusion (occluder gone after the keyframe)", s, picks,
                {(8, 3, 5): (False, None), (8, 4, 5): (False, None)})


def t_dropped_reference():
    """Frame 8 drops a block (seen in the keyframe). With the keyframe aged out, the same content at frame 16 must
    not count as seen: the dropped block was never added to the seen map."""
    s = Scene(5)
    picks = {8: [(5, 6)], 16: [(5, 6)]}  # frame 16's block holds content 8 px to the right of frame 8's
    res = case("dropped reference not used", s, picks, {(8, 5, 6): (True, None), (16, 5, 6): (False, "not_seen")},
               cfg_kw={"max_source_age": 12}, v1=False)
    return res


def t_broken_chain():
    s = Scene(6)
    picks = {16: [(5, 6)]}
    out = []
    out.append(case("untrusted step, strict chains", s, picks, {(16, 5, 6): (False, "not_seen")},
                    cfg_kw={"chain_mode": "strict"}, rec=s.record(untrusted=[12]), v1=False))
    out.append(case("untrusted step, relaxed chains", s, picks, {(16, 5, 6): (True, None)},
                    cfg_kw={"chain_mode": "relaxed"}, rec=s.record(untrusted=[12]), v1=False))
    out.append(case("missing step, no fallback", s, picks, {(16, 5, 6): (False, "not_seen")},
                    rec=s.record(missing=[12]), v1=False))
    out.append(case("missing step, ORB+MAGSAC fallback (seen again; motion over the gap unknown)", s, picks,
                    {(16, 5, 6): (False, "motion_unknown")}, cfg_kw={"fallback": "orb_magsac"},
                    rec=s.record(missing=[12]), v1=False))
    return out


def _edit_rect(t, rect, fn, scene):
    x0, x1, y0, y1 = rect
    scene.edits.setdefault(t, []).append(lambda f: fn(f[y0:y1, x0:x1]))


def t_appearance():
    out = []
    s = Scene(7)
    s.edits[8] = [lambda f: f.__setitem__((..., 0), f[..., 0] + 12)]  # whole frame brighter: exposure
    out.append(case("global exposure change (+12 grey levels)", s, {8: [(5, 6)]}, {(8, 5, 6): (True, None)}))
    s = Scene(8)
    _edit_rect(8, block_px(5, 6), lambda r: r.__setitem__((..., 0), r[..., 0] + 12), s)  # a local light
    out.append(case("local brightness change (+12 on one block)", s, {8: [(5, 6)]},
                    {(8, 5, 6): (False, ("brightness_change", "looks_different"))}))
    s = Scene(9)
    _edit_rect(8, block_px(5, 6), lambda r: r.__setitem__((..., 1), r[..., 1] + 20), s)  # colour, same luma
    out.append(case("colour change of equal brightness (Cr +20)", s, {8: [(5, 6)]},
                    {(8, 5, 6): (False, "color_change")}))
    s = Scene(10)
    x0, _, y0, _ = block_px(5, 6)
    _edit_rect(8, (x0 + 8, x0 + 16, y0 + 8, y0 + 16), lambda r: r.__setitem__((..., 0), r[..., 0] + 40), s)
    out.append(case("small local change (8x8 spot +40 in one patch)", s, {8: [(5, 6)]},
                    {(8, 5, 6): (False, "local_change")}))
    return out


def t_detail_lost():
    """Low-contrast fine texture that was blurred (e.g. motion blur) in the keyframe and is sharp now: the luma MAE is
    small, but the seen copy has lost the detail."""
    s = Scene(12)
    fine = np.random.default_rng(5).normal(0, 6, (H + 64, W + 2 * N + 64)).astype(np.float32)
    s.world[..., 0] = 128 + cv2.GaussianBlur(s.world[..., 0] - 128, (0, 0), 6) * 0.2 + fine  # flat-ish + fine grain
    s.edits[0] = [lambda r: r.__setitem__((..., 0), cv2.GaussianBlur(r[..., 0], (0, 0), 1.5))]
    res = case("detail lost (keyframe blurred, low-contrast texture)", s, {8: [(5, 6)]},
               {(8, 5, 6): (False, "detail_lost")})
    return res


def t_mixed_sources():
    """Two sources each covering half of a patch (shifted by half a patch either way): together the patch is seen,
    but no single source covers it, so no check would mix provenance."""
    s = Scene(11)
    frames = {t: s.frame(t) for t in (0, 8, 16)}
    rec = s.record()
    seen = rd.SeenMap(rec, GRID, V2)
    seen.frame = 16
    r, c = 9, 12
    g = np.zeros((HB, WB), bool)
    g[r - 1:r + 2, c] = True  # a column of 3 patches, so only the horizontal split matters
    half = GRID.patch_px / 2 - 2  # the two halves overlap by 4 px (masks are eroded by 1 px)
    seen.sources = [rd.Source(0, g, False, np.array([[1, 0, half], [0, 1, 0], [0, 0, 1.]])),
                    rd.Source(8, g, False, np.array([[1, 0, -half], [0, 1, 0], [0, 0, 1.]]))]
    sel = np.zeros((HB, WB), bool)
    sel[r, c] = True
    res = rd.assess_frame(16, frames, sel, seen, rd.MotionResiduals(s.vectors(), rec), V2)
    ok = bool(res["fail"]["mixed_sources"][0] and not res["redundant"][0])
    return {"name": "mixed sources (two half-covering sources)", "v2_ok": ok, "v1_ok": None,
            "checks": [{"rules": "v2", "seen_union": float(res["seen_union"][0]),
                        "seen_best_single": float(res["seen_best"][0]),
                        "reasons": [k for k in rd.REASONS if res["fail"][k][0]], "ok": ok}]}


def main():
    results = [t_control(), t_moving_object(), t_brief_local_motion(), t_disocclusion(), t_dropped_reference(),
               *t_broken_chain(), *t_appearance(), t_detail_lost(), t_mixed_sources(),
               *t_parallax_and_local_reference(), *t_codec_anchor()]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "synthetic_tests.json").write_text(json.dumps(results, indent=1, default=float))
    print(f"{'scenario':75s} v2    v1 (old rules)")
    for r in results:
        v1 = "-" if r["v1_ok"] is None else ("pass" if r["v1_ok"] else "FAIL")
        print(f"{r['name']:75s} {'pass' if r['v2_ok'] else 'FAIL':5s} {v1}")
        for c in r["checks"]:
            if not c["ok"]:
                print("    ", c)
    print("all v2 pass:", all(r["v2_ok"] for r in results))


if __name__ == "__main__":
    main()
