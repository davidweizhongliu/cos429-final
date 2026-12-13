#!/usr/bin/env python
"""Checks and figures for holdstill/homography.py. Development videos only (refuses anything else).

1. Synthetic tests
   - recovery: block vectors generated from a known homography (FFmpeg conventions, quarter-pel rounding, 8x8 splits,
     25% outliers), landscape and portrait;
   - localized moving object: a rectangle of the frame moves differently from a partly noisy background; sweep its
     size and record which motion RANSAC picks and whether the trust rule accepts it;
   - chaining: identity, composition order, inverse, and refusal of invalid indices, missing steps, untrusted steps,
     degenerate steps and degenerate results (extreme scale, corner at infinity, flip, ill-conditioned);
   - cache: changing TrustConfig changes trust without refitting; changing FitConfig or the source provenance
     invalidates the cached fit (temporary root, one dev video).
2. Pixel checks on the original videos
   - single steps: warp frame t-1 onto t; error ratio vs no warp, by the step's trust outcome and rejection reasons;
   - Mage group-keyframe chains: for the corrected HEVC baselines (readerfix) at tc32 / tc16 / tc8, each group's
     keyframe chained to every other frame of the group (results/mage_groups/, downloaded from dl3533/cos429);
     chain success and refusal reasons; for successful chains, keyframe warped onto the frame vs no warp; for chains
     refused only for untrusted steps, the same with the unchecked chain (to see what strict trust costs).
3. Figures in holdstill/figures/homography/ and results in results/homography/_checks/.

Run from the repo root with the mage env, after homography.py has fitted the dev videos:
    python holdstill/check_homography.py --workers 16
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "holdstill"))
sys.path.insert(0, str(REPO / "scripts" / "evaluation"))
import config  # noqa: E402
import geometry_encode  # noqa: E402
import homography as hg  # noqa: E402
import vsibench  # noqa: E402

FIG = REPO / "holdstill" / "figures" / "homography"
CHECKS = hg.HOMOGRAPHY_ROOT / "_checks"
GROUPS = REPO / "results" / "mage_groups"
DEV = REPO / "holdstill" / "splits" / "dev_videos.txt"
RUNS = {tc: f"mage_vl_codec_hevc_readerfix_tc{tc}_debiased" for tc in (32, 16, 8)}
N_STEP_SAMPLES = 60  # single-step pixel checks per video


# ---------------------------------------------------------------------------------------------------- synthetic
def _similarity(W, H, a, s, tx, ty, p=(0.0, 0.0)):
    c = np.array([[1, 0, (W - 1) / 2], [0, 1, (H - 1) / 2], [0, 0, 1]])
    R = np.array([[s * np.cos(a), -s * np.sin(a), tx], [s * np.sin(a), s * np.cos(a), ty], [p[0], p[1], 1]])
    return c @ R @ np.linalg.inv(c)


def _fake_mv(W, H, rng, motion, split_frac=0.15):
    """Frame 0 empty; frame 1 = FFmpeg-style vectors of a 16x16 grid (some split into 8x8).

    motion(pc) -> displacement (ref - cur) for a block centred at pc (pixel-centre coordinates).
    """
    rows = []
    for by in range(0, H, 16):
        for bx in range(0, W, 16):
            split = rng.random() < split_frac
            for x0, y0, w in ([(bx + ox, by + oy, 8) for ox in (0, 8) for oy in (0, 8)] if split else [(bx, by, 16)]):
                cx, cy = x0 + w / 2, y0 + w / 2
                d = motion(np.array([cx - 0.5, cy - 0.5]))
                rows.append((-1, w, w, int(cx), int(cy), int(round(d[0] * 4)), int(round(d[1] * 4)), 4))
    a = np.array(rows)
    return {"frame_offsets": np.array([0, 0, len(a)]), "source": a[:, 0].astype(np.int8),
            "w": a[:, 1].astype(np.uint8), "h": a[:, 2].astype(np.uint8), "dst_x": a[:, 3].astype(np.int16),
            "dst_y": a[:, 4].astype(np.int16), "motion_x": a[:, 5].astype(np.int16),
            "motion_y": a[:, 6].astype(np.int16), "motion_scale": a[:, 7].astype(np.uint16),
            "intra_mb": np.zeros((2, (H + 15) // 16, (W + 15) // 16), bool)}


def _displacement_from(Htrue):
    Hinv = np.linalg.inv(Htrue)
    return lambda pc: hg.apply_homography(Hinv, pc[None])[0] - pc


def _fit_one(mv, W, H):
    Hs, m = hg.compute_video_homographies(mv, W, H)
    fails = hg.trust_failures(m)
    trusted = bool(hg.is_trusted(m)[1])
    return Hs[1], m, trusted, [k for k in hg.TRUST_REASONS if fails[k][1]]


def test_recovery(rng) -> dict:
    res = {}
    for W, H in ((640, 480), (480, 640)):  # 52 ARKitScenes dev/held-out videos are portrait
        corners = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], float)
        for name, Ht in (("translation", _similarity(W, H, 0, 1, 7.3, -4.1)),
                         ("rotation_scale", _similarity(W, H, 0.02, 1.03, 5, 3)),
                         ("perspective", _similarity(W, H, 0.01, 0.98, -6, 2, (3e-5, -2e-5)))):
            true_d = _displacement_from(Ht)
            mv = _fake_mv(W, H, rng, lambda pc: true_d(pc) if rng.random() > 0.25 else rng.uniform(-30, 30, 2))
            Hf, m, trusted, reasons = _fit_one(mv, W, H)
            err = float(np.abs(hg.apply_homography(Hf, corners) - hg.apply_homography(Ht, corners)).max())
            res[f"{W}x{H}_{name}"] = {"corner_error_px": round(err, 4), "inlier_ratio": round(float(m["inlier_ratio"][1]), 3),
                                      "trusted": trusted, "ok": bool(err < 0.25 and trusted)}
    return res


def test_moving_object(rng) -> dict:
    """Object rectangle (in cells of the 4x4 grid) moving by a different homography than a partly noisy background."""
    W, H = 640, 480
    Hbg = _similarity(W, H, 0.01, 1.0, 6, -3)
    Hobj = _similarity(W, H, 0.0, 1.0, -12, 9)
    d_bg, d_obj = _displacement_from(Hbg), _displacement_from(Hobj)
    corners = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], float)
    rows = []
    for p_bg in (0.25, 0.4, 0.9):  # share of background blocks with consistent vectors (rest: random, textureless)
        for rc in ((1, 1), (1, 2), (2, 2), (2, 3), (3, 3), (2, 4), (3, 4)):
            ow, oh = rc[1] * W / 4, rc[0] * H / 4

            def motion(pc):
                if pc[0] < ow and pc[1] < oh:
                    return d_obj(pc)
                return d_bg(pc) if rng.random() < p_bg else rng.uniform(-30, 30, 2)

            Hf, m, trusted, reasons = _fit_one(_fake_mv(W, H, rng, motion, split_frac=0.0), W, H)
            e_bg = float(np.abs(hg.apply_homography(Hf, corners) - hg.apply_homography(Hbg, corners)).max())
            e_obj = float(np.abs(hg.apply_homography(Hf, corners) - hg.apply_homography(Hobj, corners)).max())
            picked = "object" if e_obj < e_bg else "background"
            rows.append({"background_consistent": p_bg, "object_cells": rc[0] * rc[1],
                         "object_area": rc[0] * rc[1] / 16, "picked": picked, "trusted": trusted,
                         "reasons": reasons, "cell_coverage": round(float(m["inlier_cell_coverage"][1]), 3),
                         "inlier_coverage": round(float(m["inlier_coverage"][1]), 3),
                         "inlier_ratio": round(float(m["inlier_ratio"][1]), 3)})
    # the property we want: an object covering less than half the frame is never accepted as the camera motion
    small_object_accepted = [r for r in rows if r["picked"] == "object" and r["trusted"] and r["object_area"] < 0.5]
    return {"rows": rows, "ok": not small_object_accepted,
            "accepted_object_fits": [r for r in rows if r["picked"] == "object" and r["trusted"]]}


def test_chaining() -> dict:
    W, H = 640, 480
    S = [_similarity(W, H, 0.01 * i, 1 + 0.005 * i, 3 - i, 1 + i) for i in range(1, 8)]
    Hs = np.stack([np.full((3, 3), np.nan)] + S)  # 8 frames
    rec = {"H": Hs, "trusted": np.array([False] + [True] * 7), "width": W, "height": H}
    c = hg.chain_homographies
    out = {}
    P = S[2] @ S[1] @ S[0]
    out["compose_0_3"] = c(rec, 0, 3).ok and np.allclose(c(rec, 0, 3).M, P / P[2, 2])
    back = c(rec, 3, 0).M @ c(rec, 0, 3).M
    out["inverse_3_0"] = c(rec, 3, 0).ok and np.allclose(back / back[2, 2], np.eye(3))
    out["identity"] = c(rec, 4, 4).ok and np.allclose(c(rec, 4, 4).M, np.eye(3))
    out["numpy_int_ok"] = c(rec, np.int64(1), np.int32(5)).ok
    out["invalid_index"] = all(c(rec, a, b).reason == "invalid_index"
                               for a, b in ((-1, 3), (0, 8), (2.0, 3), (True, 3), (None, 3), (1, "3")))
    r2 = dict(rec, trusted=rec["trusted"].copy())
    r2["trusted"][3] = False
    out["untrusted_step"] = c(r2, 1, 5).reason == "untrusted_step" and c(r2, 3, 1).reason == "untrusted_step"
    lax = c(r2, 1, 5, require_trusted=False)
    out["untrusted_allowed_when_asked"] = lax.ok and lax.n_untrusted == 1
    out["untrusted_outside_chain_ok"] = c(r2, 3, 6).ok  # steps 4..6 only
    r3 = dict(rec, H=Hs.copy())
    r3["H"][4] = np.nan
    out["missing_step"] = c(r3, 2, 6).reason == "missing_step"
    r4 = dict(rec, H=Hs.copy())
    r4["H"][4] = np.diag([1e-4, 1e-4, 1.0])  # trusted by flag, but a collapse
    out["degenerate_step"] = c(r4, 2, 6).reason == "degenerate_step"
    zoom = _similarity(W, H, 0, 1.4, 0, 0)  # each step area x1.96: 4 steps = x14.8
    r5 = {"H": np.stack([np.full((3, 3), np.nan)] + [zoom] * 4), "trusted": np.array([False] + [True] * 4),
          "width": W, "height": H}
    out["extreme_scale"] = c(r5, 0, 1).ok and c(r5, 0, 4).reason == "extreme_scale"
    persp = np.array([[1, 0, 0], [0, 1, 0], [-0.0018, 0, 1.0]])  # w = 0 just inside the right edge
    r6 = {"H": np.stack([np.full((3, 3), np.nan), persp]), "trusted": np.array([False, True]), "width": W, "height": H}
    out["corner_at_infinity"] = hg.check_transform(persp, W, H) == "corner_at_infinity" and \
        c(r6, 0, 1).reason == "degenerate_step"
    flip = np.array([[-1.0, 0, W - 1], [0, 1, 0], [0, 0, 1]])
    out["flip"] = hg.check_transform(flip, W, H) == "flipped"
    out["ill_conditioned"] = hg.check_transform(np.array([[1, 1, 0], [1, 1.0000001, 0], [0, 0, 1.0]]), W, H) in (
        "ill_conditioned", "extreme_scale")
    out["long_valid_shift_not_ill_conditioned"] = hg.check_transform(np.array([[1, 0, 600.0], [0, 1, 0], [0, 0, 1]]),
                                                                     W, H) is None
    out["non_finite"] = hg.check_transform(np.full((3, 3), np.nan), W, H) == "non_finite"
    out = {k: bool(v) for k, v in out.items()}
    out["ok"] = all(out.values())
    return out


def test_cache(video: str) -> dict:
    """Trust config changes need no refit; fit config / provenance changes invalidate (temporary root)."""
    dataset, scene = video.split("/")
    out = {}
    with tempfile.TemporaryDirectory(dir=str(hg.HOMOGRAPHY_ROOT.parent)) as tmp:
        root = Path(tmp)
        t0 = time.time()
        hg.build(dataset, scene, root=root)
        out["fit_seconds"] = round(time.time() - t0, 1)
        npz = hg.out_dir(dataset, scene, root) / "homographies.npz"
        mtime = npz.stat().st_mtime_ns
        out["complete_after_build"] = hg.is_complete(dataset, scene, root=root)
        strict = config.TrustConfig(min_inlier_ratio=0.8)
        a, b = hg.load(dataset, scene, root=root), hg.load(dataset, scene, strict, root=root)
        out["trust_change_changes_trust"] = int(a["trusted"].sum()) != int(b["trusted"].sum())
        t0 = time.time()
        hg.build(dataset, scene, root=root)  # must be a cache hit
        out["rebuild_is_cache_hit"] = npz.stat().st_mtime_ns == mtime and time.time() - t0 < 2
        out["still_complete_after_trust_change"] = hg.is_complete(dataset, scene, root=root)
        out["fit_change_invalidates"] = not hg.is_complete(dataset, scene, config.FitConfig(ransac_threshold_px=3.0),
                                                           root=root)
        info_path = hg.out_dir(dataset, scene, root) / "homography_info.json"
        info = json.loads(info_path.read_text())
        info["cache_key"]["source"]["motion_vectors_size"] += 1  # as if the geometry record had been rebuilt
        info_path.write_text(json.dumps(info))
        out["provenance_change_invalidates"] = not hg.is_complete(dataset, scene, root=root)
        out["sha256_recorded"] = len(info["cache_key"]["source"].get("motion_vectors_sha256", "")) == 64
    out["ok"] = all(v for k, v in out.items() if k != "fit_seconds")
    return out


def synthetic_tests(cache_video: str) -> dict:
    rng = np.random.default_rng(0)
    res = {"recovery": test_recovery(rng), "moving_object": test_moving_object(rng), "chaining": test_chaining(),
           "cache": test_cache(cache_video)}
    res["recovery"]["ok"] = all(v["ok"] for v in res["recovery"].values())
    res["all_ok"] = all(v["ok"] for v in res.values())
    return res


# -------------------------------------------------------------------------------------------- pixels, per video
def _warp_error(cur, src, M):
    """(mean |cur - warp(src)|, mean |cur - src|, overlap fraction) over the overlap, eroded by 2 px."""
    H, W = cur.shape
    warped = cv2.warpPerspective(src, M, (W, H), flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(np.ones_like(src), M, (W, H), flags=cv2.INTER_NEAREST)
    valid = cv2.erode(valid, np.ones((5, 5), np.uint8)) > 0
    ov = float(valid.mean())
    if ov < 0.05:
        return np.nan, np.nan, ov
    c = cur.astype(np.float32)
    return (float(np.abs(c - warped.astype(np.float32))[valid].mean()),
            float(np.abs(c - src.astype(np.float32))[valid].mean()), ov)


def load_groups(video: str, n_frames: int) -> dict:
    """{tc: [(keyframe, [frame ids], {selected frame ids})...]} from the corrected-HEVC baseline records."""
    out = {}
    for tc, run in RUNS.items():
        j = json.loads((GROUPS / run / f"{video}.json").read_text())
        assert j["reader_fix"] and j["target_canvas"] == tc and j["engine"] == "hevc", (video, tc)
        nf = j["video_info"]["n_frames"]
        assert nf == n_frames, f"{video}: Mage record has {nf} frames, geometry {n_frames}"
        groups = []
        for g in j["groups"]:
            ids = [int(x) for x in g["frame_ids"]]
            sel = {ids[int(i)] for i, c in g.get("selected_blocks_per_frame", {}).items() if int(c) > 0}
            groups.append((int(g["keyframe"]), ids, sel))
        out[tc] = groups
    return out


def check_video(video: str) -> dict:
    cv2.setNumThreads(1)
    t_start = time.time()
    dataset, scene = video.split("/")
    rec = hg.load(dataset, scene)
    n = len(rec["H"])
    groups = load_groups(video, n)
    steps = sorted(set(np.linspace(1, n - 1, N_STEP_SAMPLES).round().astype(int).tolist()))
    need = {t for t in steps} | {t - 1 for t in steps}
    for tc in groups:
        for kf, ids, _ in groups[tc]:
            need |= set(ids) | {kf}
    frames = {}
    t0 = time.time()
    for i, (_, y) in enumerate(geometry_encode._frames(vsibench.video_path({"dataset": dataset, "scene_name": scene}))):
        if i in need:
            frames[i] = y
        if i >= max(need):
            break
    t_decode = time.time() - t0

    t0 = time.time()
    step_rows = []
    for t in steps:
        ch = hg.chain_homographies(rec, t - 1, t, require_trusted=False)
        reasons = [k for k in hg.TRUST_REASONS if rec["failures"][k][t]]
        row = {"t": t, "trusted": bool(rec["trusted"][t]), "reasons": reasons, "chain_ok": ch.ok,
               "chain_reason": ch.reason}
        if ch.ok:
            row["err_warp"], row["err_identity"], row["overlap"] = _warp_error(frames[t], frames[t - 1], ch.M)
        step_rows.append(row)

    chain_rows = []
    for tc, gs in groups.items():
        for gi, (kf, ids, sel) in enumerate(gs):
            for f in ids:
                if f == kf:
                    continue
                ch = hg.chain_homographies(rec, kf, f)  # keyframe -> frame f
                row = {"tc": tc, "group": gi, "keyframe": kf, "frame": f, "selected": f in sel, "ok": ch.ok,
                       "reason": ch.reason, "n_steps": ch.n_steps, "n_untrusted": ch.n_untrusted}
                if ch.ok:
                    row["err_warp"], row["err_identity"], row["overlap"] = _warp_error(frames[f], frames[kf], ch.M)
                elif ch.reason == "untrusted_step":
                    lax = hg.chain_homographies(rec, kf, f, require_trusted=False)
                    row["lax_reason"] = lax.reason
                    if lax.ok:
                        row["err_warp"], row["err_identity"], row["overlap"] = _warp_error(frames[f], frames[kf], lax.M)
                chain_rows.append(row)
    t_checks = time.time() - t0
    keep = {}
    if video in EXAMPLES:
        keep = {"frames": frames, "groups": groups}
    return {"video": video, "n_frames": n, "trusted_share": float(rec["trusted"][1:].mean()),
            "failure_counts": {k: int(v[1:].sum()) for k, v in rec["failures"].items()},
            "sole_failure_counts": {k: int((v[1:] & (np.stack(list(rec["failures"].values()))[:, 1:].sum(0) == 1)).sum())
                                    for k, v in rec["failures"].items()},
            "steps": step_rows, "chains": chain_rows,
            "timing_sec": {"decode": round(t_decode, 1), "checks": round(t_checks, 1),
                           "total": round(time.time() - t_start, 1)}, **keep}


EXAMPLES = set()


def _init(examples):
    global EXAMPLES
    EXAMPLES = set(examples)


# ------------------------------------------------------------------------------------------------------ figures
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "legend.frameon": False,
        "figure.dpi": 130})
    return plt


def plot_summary(results, out):
    plt = _mpl()
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.6))
    nfr = sum(r["n_frames"] - 1 for r in results)

    a = ax[0, 0]
    reasons = [k for k in hg.TRUST_REASONS if k != "not_fitted"]
    marg = [sum(r["failure_counts"][k] for r in results) / nfr for k in reasons]
    sole = [sum(r["sole_failure_counts"][k] for r in results) / nfr for k in reasons]
    y = np.arange(len(reasons))
    a.barh(y - 0.2, marg, 0.38, color=C1, label="fails this criterion")
    a.barh(y + 0.2, sole, 0.38, color=C2, label="fails only this criterion")
    for i, (m, s) in enumerate(zip(marg, sole)):
        a.text(m + 0.004, i - 0.2, f"{m:.1%}", va="center", fontsize=7.5, color=INK2)
        a.text(s + 0.004, i + 0.2, f"{s:.1%}", va="center", fontsize=7.5, color=INK2)
    a.set_yticks(y, [k.replace("_", " ") for k in reasons])
    a.invert_yaxis()
    a.set_xlabel("share of dev frames")
    a.set_title(f"Per-frame rejection reasons ({nfr:,} dev frames)")
    a.legend(loc="lower right", fontsize=8)
    a.set_xlim(0, max(marg) * 1.25)

    a = ax[0, 1]
    chains = [c for r in results for c in r["chains"]]
    cats = [("ok", C1, "chain accepted"), ("untrusted_step", C2, "refused: untrusted step"),
            ("other", C3, "refused: missing / degenerate")]
    xs = [32, 16, 8]
    for sel_only, off in ((False, -0.2), (True, 0.2)):
        bottom = np.zeros(3)
        for cat, color, label in cats:
            vals = []
            for tc in xs:
                cs = [c for c in chains if c["tc"] == tc and (c["selected"] or not sel_only)]
                if cat == "ok":
                    v = np.mean([c["ok"] for c in cs])
                elif cat == "untrusted_step":
                    v = np.mean([c["reason"] == "untrusted_step" for c in cs])
                else:
                    v = np.mean([(not c["ok"]) and c["reason"] != "untrusted_step" for c in cs])
                vals.append(v)
            a.bar(np.arange(3) + off, vals, 0.36, bottom=bottom, color=color, edgecolor="white", lw=1,
                  label=label if not sel_only else None, hatch="//" if sel_only else None)
            if cat == "ok":
                for i, v in enumerate(vals):
                    a.text(i + off, v / 2, f"{v:.0%}", ha="center", va="center", fontsize=8, color="white")
            bottom += vals
    a.set_xticks(np.arange(3), ["tc32", "tc16", "tc8"])
    a.set_ylabel("share of keyframe → frame chains")
    a.set_ylim(0, 1.15)
    a.set_title("Mage group keyframe chains\n(solid: all group frames; hatched: frames with selected patches)",
                fontsize=8.8)
    a.legend(loc="upper center", ncol=3, fontsize=7.5)

    a = ax[1, 0]
    bins = [1, 10, 30, 100, 300, 1000, 10000]
    for tc, color, mk in ((32, C1, "o"), (16, C2, "s"), (8, C3, "^")):
        cs = [c for c in chains if c["tc"] == tc]
        xs_, ys_ = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            b = [c["ok"] for c in cs if lo <= c["n_steps"] < hi]
            if len(b) >= 20:
                xs_.append(np.sqrt(lo * hi))
                ys_.append(np.mean(b))
        a.plot(xs_, ys_, marker=mk, color=color, label=f"tc{tc}")
    a.set_xscale("log")
    a.set_ylim(0, 1.02)
    a.set_xlabel("chain length (frames between keyframe and frame; bins with ≥ 20 chains)")
    a.set_ylabel("share accepted")
    a.set_title("Chain acceptance falls with chain length")
    a.legend(fontsize=8)

    a = ax[1, 1]
    pos, ticks, labels = 0, [], []
    groups = [("1 step, trusted", [s for r in results for s in r["steps"] if s.get("err_warp") is not None
                                   and s["trusted"]], C1),
              ("1 step, untrusted", [s for r in results for s in r["steps"] if s.get("err_warp") is not None
                                     and not s["trusted"]], C2)]
    for tc in (32, 16, 8):
        groups.append((f"tc{tc} keyframe,\naccepted", [c for c in chains if c["tc"] == tc and c["ok"]], C1))
        groups.append((f"tc{tc} keyframe,\nuntrusted (unchecked)", [c for c in chains if c["tc"] == tc and not c["ok"]
                                                                   and c.get("err_warp") is not None], C2))
    for label, rows, color in groups:
        x = [r["err_warp"] / r["err_identity"] for r in rows
             if r.get("err_warp") is not None and np.isfinite(r["err_warp"]) and r["err_identity"] > 0]
        if len(x) >= 5:
            bp = a.boxplot([x], positions=[pos], widths=0.6, patch_artist=True, showfliers=False,
                           medianprops=dict(color=INK, lw=1.2), whiskerprops=dict(color=INK2),
                           capprops=dict(color=INK2))
            bp["boxes"][0].set(facecolor=color, edgecolor="white")
            label += f"\nmedian {np.median(x):.2f}, n={len(x)}"
        ticks.append(pos)
        labels.append(label)
        pos += 1
    a.axhline(1, color=INK2, lw=0.8, ls="--")
    a.set_xticks(ticks, labels, fontsize=6.5, rotation=30, ha="right")
    a.set_ylim(0, 1.4)
    a.set_ylabel("error after warp ÷ error without warp")
    a.set_title("Against original pixels (lower = better; overlap only)")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_moving_object(syn, out):
    plt = _mpl()
    rows = syn["moving_object"]["rows"]
    fig, a = plt.subplots(figsize=(8, 3.6))
    marks = {("background", True): ("o", C1, "camera motion picked, accepted"),
             ("background", False): ("o", C4, "camera motion picked, rejected"),
             ("object", True): ("X", C2, "object motion picked, ACCEPTED"),
             ("object", False): ("X", C3, "object motion picked, rejected")}
    seen = set()
    for r in rows:
        mk, color, label = marks[(r["picked"], r["trusted"])]
        a.plot(r["object_area"], r["background_consistent"], mk, ms=9, color=color,
               label=label if (r["picked"], r["trusted"]) not in seen else None)
        seen.add((r["picked"], r["trusted"]))
    a.axvline(0.5, color=INK2, lw=0.8, ls="--")
    a.text(0.505, 0.95, "object covers half the frame", fontsize=7.5, color=INK2, transform=a.get_xaxis_transform())
    a.set_xlabel("moving object area (share of frame)")
    a.set_ylabel("background blocks with\nconsistent vectors")
    a.set_ylim(0.15, 1.0)
    a.set_title("Synthetic: localized moving object vs trust rule")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_coverage_examples(results, out, n=4):
    """Real dev frames rejected for coverage (cell or inlier coverage) only: where the inliers are."""
    plt = _mpl()
    picks = []
    for r in results:
        if "frames" not in r:
            continue
        for s in r["steps"]:
            if s["reasons"] and set(s["reasons"]) <= {"low_cell_coverage", "low_inlier_coverage"} and \
                    s.get("err_warp") is not None and s["t"] in r["frames"] and s["t"] - 1 in r["frames"]:
                picks.append((r, s))
    if not picks:
        return False
    picks = sorted(picks, key=lambda p: p[1]["err_warp"] / max(p[1]["err_identity"], 1e-6))
    picks = [picks[int(i)] for i in np.linspace(0, len(picks) - 1, min(n, len(picks))).round()]
    fig, ax = plt.subplots(len(picks), 2, figsize=(9, 3.1 * len(picks)))
    ax = np.atleast_2d(ax)
    for row, (r, s) in enumerate(picks):
        dataset, scene = r["video"].split("/")
        geo = geometry_encode.out_dir(dataset, scene)
        ginfo = json.loads((geo / "geometry_info.json").read_text())
        W, Hh = ginfo["stream_info"]["width"], ginfo["stream_info"]["height"]
        mv = dict(np.load(geo / "motion_vectors.npz"))
        cur, ref, _, _ = hg.get_correspondences(mv, s["t"], W, Hh)
        H, inl = hg.fit_homography(cur, ref, config.HOMOGRAPHY_FIT)
        rec = hg.load(dataset, scene)
        a = ax[row, 0]
        a.imshow(r["frames"][s["t"]], cmap="gray", vmin=0, vmax=255)
        a.scatter(cur[~inl, 0], cur[~inl, 1], s=3, color=C2, label="outlier")
        a.scatter(cur[inl, 0], cur[inl, 1], s=3, color=C1, label="inlier")
        a.set_title(f"{r['video']} frame {s['t']}\ncell cov {rec['inlier_cell_coverage'][s['t']]:.2f}, "
                    f"inlier cov {rec['inlier_coverage'][s['t']]:.2f}, ratio {rec['inlier_ratio'][s['t']]:.2f}",
                    fontsize=8)
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
        if row == 0:
            a.legend(loc="upper right", fontsize=7, markerscale=3, frameon=True)
        a = ax[row, 1]
        warped = cv2.warpPerspective(r["frames"][s["t"] - 1], H, (W, Hh))
        a.imshow(np.abs(r["frames"][s["t"]].astype(np.int16) - warped.astype(np.int16)), cmap="magma", vmin=0, vmax=60)
        a.set_title(f"|t − warp(t−1)|: {s['err_warp']:.1f} (no warp {s['err_identity']:.1f})", fontsize=8)
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
    fig.suptitle("Dev frames rejected only for spatial coverage", x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_keyframe_examples(res, out):
    """tc32 keyframe -> frame warps: short, median and long accepted chains, and the worst accepted one."""
    plt = _mpl()
    dataset, scene = res["video"].split("/")
    rec = hg.load(dataset, scene)
    ok = [c for c in res["chains"] if c["tc"] == 32 and c["ok"] and np.isfinite(c.get("err_warp", np.nan))]
    if len(ok) < 4:
        return False
    by_len = sorted(ok, key=lambda c: c["n_steps"])
    picks = [("short chain", by_len[len(by_len) // 10]), ("median chain", by_len[len(by_len) // 2]),
             ("long chain", by_len[-1]), ("worst after warp", max(ok, key=lambda c: c["err_warp"]))]
    fig, ax = plt.subplots(4, 4, figsize=(12, 9.6))
    fig.suptitle(f"{res['video']}: tc32 group keyframe warped onto later group frames (accepted chains)", x=0.01,
                 ha="left", fontsize=10.5, fontweight="bold")
    for row, (label, c) in enumerate(picks):
        kf, f = c["keyframe"], c["frame"]
        M = hg.chain_homographies(rec, kf, f).M
        cur, src = res["frames"][f], res["frames"][kf]
        Hh, W = cur.shape
        warped = cv2.warpPerspective(src, M, (W, Hh))
        valid = cv2.warpPerspective(np.ones_like(src), M, (W, Hh), flags=cv2.INTER_NEAREST) > 0
        panels = [(src, f"{label}: keyframe {kf}", "gray", 255),
                  (cur, f"frame {f} ({c['n_steps']} steps)", "gray", 255),
                  (np.abs(cur.astype(np.int16) - src.astype(np.int16)), f"no warp: {c['err_identity']:.1f}", "magma", 80),
                  (np.where(valid, np.abs(cur.astype(np.int16) - warped.astype(np.int16)), 0),
                   f"warped keyframe: {c['err_warp']:.1f} (overlap {c['overlap']:.0%})", "magma", 80)]
        for col, (im, title, cmap, vmax) in enumerate(panels):
            a = ax[row, col]
            a.imshow(im, cmap=cmap, vmin=0, vmax=vmax)
            a.set_title(title, fontsize=8.5)
            a.set_xticks([])
            a.set_yticks([])
            a.grid(False)
    fig.text(0.01, 0, "Mean |difference| in grey levels over the overlap (shown 0–80). Black = outside the warped "
             "keyframe.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.01, 1, 0.96))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return True


# --------------------------------------------------------------------------------------------------------- main
def _ratio_stats(rows):
    x = np.array([r["err_warp"] / r["err_identity"] for r in rows if r.get("err_warp") is not None
                  and np.isfinite(r["err_warp"]) and r["err_identity"] > 0])
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "ratio_median": round(float(np.median(x)), 3), "ratio_p90": round(float(np.percentile(x, 90)), 3),
            "warp_worse_share": round(float(np.mean(x > 1)), 4),
            "err_warp_median": round(float(np.median([r["err_warp"] for r in rows if r.get("err_warp") is not None
                                                     and np.isfinite(r["err_warp"])])), 2),
            "overlap_median": round(float(np.median([r["overlap"] for r in rows if r.get("overlap") is not None])), 3)}


def report(results, syn, t_wall) -> dict:
    nfr = sum(r["n_frames"] - 1 for r in results)
    rep = {"n_videos": len(results), "n_frames_with_step": nfr, "wall_seconds": round(t_wall, 1)}
    trusted_frames = sum(round(r["trusted_share"] * (r["n_frames"] - 1)) for r in results)
    rep["per_frame_trusted_share"] = round(trusted_frames / nfr, 4)
    by_src = {}
    for ds in ("arkitscenes", "scannet", "scannetpp"):
        rs = [r for r in results if r["video"].split("/")[0] == ds]
        n = sum(r["n_frames"] - 1 for r in rs)
        by_src[ds] = {"videos": len(rs), "trusted_share": round(sum(round(r["trusted_share"] * (r["n_frames"] - 1))
                                                                   for r in rs) / n, 4)}
    rep["per_frame_trusted_by_source"] = by_src
    shares = np.array([r["trusted_share"] for r in results])
    rep["per_video_trusted_share"] = {"median": round(float(np.median(shares)), 3), "min": round(float(shares.min()), 3),
                                      "max": round(float(shares.max()), 3)}
    rep["rejection_reasons_share_of_frames"] = {k: round(sum(r["failure_counts"][k] for r in results) / nfr, 4)
                                                for k in hg.TRUST_REASONS}
    rep["sole_rejection_reason_share_of_frames"] = {k: round(sum(r["sole_failure_counts"][k] for r in results) / nfr, 4)
                                                    for k in hg.TRUST_REASONS}
    steps = [s for r in results for s in r["steps"]]
    rep["single_step_pixels"] = {"trusted": _ratio_stats([s for s in steps if s["trusted"]]),
                                 "untrusted": _ratio_stats([s for s in steps if not s["trusted"]])}
    for k in hg.TRUST_REASONS[1:]:
        rows = [s for s in steps if k in s["reasons"]]
        if rows:
            rep["single_step_pixels"][f"fails_{k}"] = _ratio_stats(rows)
    rows = [s for s in steps if s["reasons"] and set(s["reasons"]) <= {"low_cell_coverage", "low_inlier_coverage"}]
    rep["single_step_pixels"]["fails_only_coverage"] = _ratio_stats(rows)
    chains = [c for r in results for c in r["chains"]]
    rep["keyframe_chains"] = {}
    for tc in (32, 16, 8):
        cs = [c for c in chains if c["tc"] == tc]
        sel = [c for c in cs if c["selected"]]
        reasons = {}
        for c in cs:
            reasons[c["reason"] or "ok"] = reasons.get(c["reason"] or "ok", 0) + 1
        n_groups = sum(len({(r['video'], c['group']) for c in r["chains"] if c["tc"] == tc}) for r in results)
        rep["keyframe_chains"][f"tc{tc}"] = {
            "groups": n_groups, "chains": len(cs), "accepted_share": round(float(np.mean([c["ok"] for c in cs])), 4),
            "chains_to_selected_frames": len(sel),
            "accepted_share_selected_frames": round(float(np.mean([c["ok"] for c in sel])), 4) if sel else None,
            "reasons": {k: round(v / len(cs), 4) for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])},
            "chain_length_median": int(np.median([c["n_steps"] for c in cs])),
            "chain_length_max": int(max(c["n_steps"] for c in cs)),
            "untrusted_steps_in_refused_median": float(np.median([c["n_untrusted"] for c in cs if not c["ok"]]))
            if any(not c["ok"] for c in cs) else 0,
            "groups_with_all_chains_accepted": round(float(np.mean([
                all(c["ok"] for c in r["chains"] if c["tc"] == tc and c["group"] == g)
                for r in results for g in {c["group"] for c in r["chains"] if c["tc"] == tc}])), 4),
            "pixels_accepted": _ratio_stats([c for c in cs if c["ok"]]),
            "pixels_refused_untrusted_unchecked": _ratio_stats([c for c in cs if not c["ok"] and c.get("err_warp") is not None]),
        }
    t = [r["timing_sec"] for r in results]
    fit_t = []
    for r in results:
        info = json.loads((hg.out_dir(*r["video"].split("/")) / "homography_info.json").read_text())
        fit_t.append((info["timing_sec"]["load"], info["timing_sec"]["fit"], r["n_frames"]))
    rep["runtime"] = {
        "fit_seconds_per_video": {"median": round(float(np.median([f[1] for f in fit_t])), 1),
                                  "max": round(float(max(f[1] for f in fit_t)), 1),
                                  "total": round(float(sum(f[1] for f in fit_t)), 1)},
        "fit_ms_per_frame_median": round(float(np.median([1000 * f[1] / f[2] for f in fit_t])), 2),
        "mv_load_seconds_median": round(float(np.median([f[0] for f in fit_t])), 2),
        "check_seconds_per_video_median": round(float(np.median([x["total"] for x in t])), 1),
        "check_decode_seconds_total": round(float(sum(x["decode"] for x in t)), 1),
        "check_warp_seconds_total": round(float(sum(x["checks"] for x in t)), 1)}
    rep["synthetic_all_ok"] = syn["all_ok"]
    return rep


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos-file", default=str(DEV))
    p.add_argument("--examples-file", default=str(REPO / "holdstill/splits/geometry_test_videos.txt"))
    p.add_argument("--cache-test-video", default="arkitscenes/41142280")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    videos = [l.strip() for l in Path(args.videos_file).read_text().split("\n") if l.strip()]
    dev = set(DEV.read_text().split())
    if not set(videos) <= dev or args.cache_test_video not in dev:
        sys.exit("refusing: these checks are for dev videos only (holdstill/splits/dev_videos.txt)")
    examples = sorted({l.strip() for l in Path(args.examples_file).read_text().split("\n") if l.strip()} & set(videos))

    t0 = time.time()
    syn = synthetic_tests(args.cache_test_video)
    print("synthetic all_ok:", syn["all_ok"], json.dumps({k: v["ok"] for k, v in syn.items() if isinstance(v, dict)}),
          f"({time.time() - t0:.0f}s)", flush=True)

    t0 = time.time()
    if args.workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        # spawn: OpenCV's thread pool (started by the synthetic tests) does not survive fork
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn"),
                                 initializer=_init, initargs=(examples,)) as pool:
            results = list(pool.map(check_video, videos))
    else:
        _init(examples)
        results = [check_video(v) for v in videos]
    t_wall = time.time() - t0

    FIG.mkdir(parents=True, exist_ok=True)
    for old in FIG.glob("*_warp_examples.png"):  # figures of the previous version of this check
        old.unlink()
    plot_summary(results, FIG / "dev_summary.png")
    plot_moving_object(syn, FIG / "synthetic_moving_object.png")
    plot_coverage_examples(results, FIG / "coverage_rejections.png")
    for res in results:
        if "frames" in res:
            plot_keyframe_examples(res, FIG / f"{res['video'].replace('/', '_')}_keyframe_chains.png")
    for res in results:
        res.pop("frames", None)
        res.pop("groups", None)

    rep = report(results, syn, t_wall)
    CHECKS.mkdir(parents=True, exist_ok=True)
    (CHECKS / "homography_checks_dev.json").write_text(
        json.dumps({"report": rep, "synthetic": syn, "videos": results}, indent=1, default=float) + "\n")
    print(json.dumps(rep, indent=1, default=float))
    print("wrote", FIG, "and", CHECKS / "homography_checks_dev.json")


if __name__ == "__main__":
    main()
