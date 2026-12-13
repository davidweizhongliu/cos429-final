#!/usr/bin/env python
"""Head-to-head on the development videos: the partner's method (dev branch) against ours, with and without Step 3,
on the same Mage-VL selections. Offline: no model, no accuracy; which picked blocks each method would drop.

Partner (his code imported unchanged from his worktree, his frozen settings from his hyperparameters.yaml):
  - his Step 2: SIFT + MAGSAC++ homography of every in-between frame to its group's keyframe; D = mean |grey
    difference| per 2x2 block against the warped keyframe; demoted if in view and D <= the video's Otsu cutoff
    (with his fallbacks);
  - his Step 2+3 (EpiPEN): also F (MAGSAC++) from the same matches and, for each eligible block Step 2 kept, the
    minimum D over +-32 grid px along its epipolar line in the keyframe; demoted if <= the same cutoff.
  A Mage-picked in-between block he demotes is what his flexible budget drops (keyframes are never dropped).
  Differences from his in-Mage runs: native frames come from PyAV here (his: Mage's reader; the same decode), and
  Mage's grey frames are our INTER_AREA resize of them (his: Mage's own frames, which his code checks agree within
  10 grey levels). skimage's threshold_otsu (not installed here) is reimplemented exactly (skimage 0.19-0.24).

Ours: the per-block drops saved by check_redundancy.py runs (relaxed chains), by tag: v2 (no Step 3), v3_epi
(epipole excuses motion), v3_mc_h / v3_mc_epi / v3_mc_epiloc (Step 3: compared where the codec vectors say the
content was; motion checked against the homography / the epipole / epipole or surroundings).

    python holdstill/compare_partner.py --workers 16
Outputs: results/redundancy/_checks/partner_compare.json, holdstill/figures/redundancy/partner_*.png.
"""
import argparse
import json
import os
import sys
import time
import types
import zlib
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "holdstill"))
import homography as hg  # noqa: E402
import redundancy as rd  # noqa: E402

DEV = REPO / "holdstill" / "splits" / "dev_videos.txt"
OUT = REPO / "results" / "redundancy" / "_checks"
FIG = REPO / "holdstill" / "figures" / "redundancy"
PARTNER = Path("/n/fs/scratch/hl9442/cos429-dev")
OURS = ("v2", "v3_epi", "v3_mc_h", "v3_mc_epi", "v3_mc_epiloc")
TCS = (32, 16, 8)


# ------------------------------------------------------------------------------------------ the partner's code
def _threshold_otsu(image=None, nbins=256, *, hist=None):
    """skimage.filters.threshold_otsu for float input (skimage 0.19-0.24), reimplemented exactly."""
    image = np.asarray(image)
    first = image.reshape(-1)[0]
    if np.all(image == first):
        return first
    counts, edges = np.histogram(image.reshape(-1), bins=nbins)
    centers = (edges[:-1] + edges[1:]) / 2
    counts = counts.astype("float32", copy=False)
    w1 = np.cumsum(counts)
    w2 = np.cumsum(counts[::-1])[::-1]
    m1 = np.cumsum(counts * centers) / w1
    m2 = (np.cumsum((counts * centers)[::-1]) / w2[::-1])[::-1]
    var12 = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    return centers[np.argmax(var12)]


def import_partner(root: Path):
    try:
        import skimage.filters  # noqa: F401
    except ImportError:
        sk = types.ModuleType("skimage")
        filt = types.ModuleType("skimage.filters")
        filt.threshold_otsu = _threshold_otsu
        sk.filters = filt
        sys.modules["skimage"], sys.modules["skimage.filters"] = sk, filt
    for sub in ("", "homography", "EpiPEN"):
        p = str(root / sub) if sub else str(root)
        if p not in sys.path:
            sys.path.append(p)  # after ours: our holdstill/homography.py keeps the name "homography"
    import epipen_demotion as ed
    import epipen_geometry as geo
    import epipen_settings as es
    import homography_cutoff as hc
    import homography_geometry as g2
    import homography_settings as hs
    return types.SimpleNamespace(ed=ed, geo=geo, es=es, hc=hc, g2=g2, hs=hs)


def decode_bgr(path, need: set) -> dict:
    import av

    out = {}
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type, s.thread_count = "AUTO", 2
        for i, fr in enumerate(c.decode(s)):
            if i in need:
                out[i] = fr.to_ndarray(format="bgr24")
            if i >= max(need):
                break
    return out


def run_partner(P, groups, native, mage_grey, native_hw, layout, rng, n_crops):
    """His Step 2 and Step 2+3 on one tc's groups. Returns per-block arrays for Mage's picked in-between blocks."""
    blocks_hw = layout["blocks_hw"]
    gdict, rows = {}, []
    for gi, g in enumerate(groups):
        gdict[gi] = {"group": gi, "frame_ids": list(g.frame_ids), "good": [True] * len(g.frame_ids), "key_pos": 0,
                     "keyframe": g.frame_ids[0]}
        for p, fid in enumerate(g.frame_ids):
            rows.append({"group": gi, "position": p, "frame_id": fid, "frame_index": None, "is_keyframe": p == 0,
                         "good": True, "status": "keyframe" if p == 0 else "ok"})
    P.g2.empty_measurements(rows, blocks_hw)
    t0 = time.perf_counter()
    P.g2.measure_groups(rows, gdict, native, mage_grey, native_hw, layout)
    t_geo = time.perf_counter() - t0
    d_elig = P.hc.mark_eligible(rows, blocks_hw)
    s2 = P.hs.normalize_settings(P.hs.FROZEN_DEMOTE)
    decision = P.hc.demote(rows, d_elig, s2)
    t1 = time.perf_counter()
    s3 = P.es.normalize_settings(P.es.FROZEN_EPIPEN)
    thr = decision["threshold"] if decision.get("fallback") is None else None
    A = P.g2.scale_matrix(native_hw, layout["grid_hw"])
    for r in rows:
        P.ed.empty_step3(r, blocks_hw)
        m = r.pop("_match", None)
        if thr is None or r["status"] != "ok" or m is None:
            continue
        P.ed.step3_frame(r, m, mage_grey[gdict[r["group"]]["keyframe"]], mage_grey[r["frame_id"]], A, thr, s3, layout)
    t_step3 = time.perf_counter() - t1

    out = {k: [] for k in ("frame", "br", "bc", "step2", "step3", "eligible", "D", "min_d")}
    crops = {"step3_only": [], "step2": []}
    by = {(r["group"], r["frame_id"]): r for r in rows}
    bp = layout["block_px"]
    for gi, g in enumerate(groups):
        key = gdict[gi]["keyframe"]
        for i, fid in enumerate(g.frame_ids[1:], 1):
            r = by[(gi, fid)]
            picked = g.selected[i][::2, ::2][:blocks_hw[0], :blocks_hw[1]]
            br, bc = np.nonzero(picked)
            out["frame"] += [fid] * len(br)
            out["br"] += list(br)
            out["bc"] += list(bc)
            out["step2"] += list(r["step2_demoted"][br, bc])
            out["step3"] += list(r["step3_demoted"][br, bc])
            out["eligible"] += list(r["eligible"][br, bc])
            out["D"] += list(r["D"][br, bc])
            out["min_d"] += list(r["e_min_d"][br, bc])
            # review crops (the block now | where his method matched it in the keyframe)
            for kind, mask in (("step3_only", r["step3_demoted"] & ~r["step2_demoted"]), ("step2", r["step2_demoted"])):
                cand = [(a, b) for a, b in zip(br, bc) if mask[a, b]]
                for a, b in [cand[j] for j in rng.permutation(len(cand))[:n_crops]]:
                    cur = mage_grey[fid][a * bp:(a + 1) * bp, b * bp:(b + 1) * bp]
                    if kind == "step2":
                        warped = P.g2.warp_keyframe(mage_grey[key], r["H_grid"], layout["grid_hw"])
                        seen = warped[a * bp:(a + 1) * bp, b * bp:(b + 1) * bp]
                    else:
                        c = np.array([[b * bp + (bp - 1) / 2.0, a * bp + (bp - 1) / 2.0]])
                        s_, u_, p0_, ok = P.geo.lines_and_starts(r["F_grid"], np.linalg.inv(r["H_grid"]), c)
                        if not ok[0]:
                            continue
                        # exactly his sampling (epipen_geometry.search_frame): H^-1 of each block pixel, shifted
                        # by (s - H^-1 c) + t u
                        ys_, xs_ = np.mgrid[a * bp:(a + 1) * bp, b * bp:(b + 1) * bp]
                        Q = np.stack([xs_, ys_, np.ones_like(xs_)], -1).reshape(-1, 3).astype(np.float64) \
                            @ np.linalg.inv(r["H_grid"]).T
                        pos = Q[:, :2] / Q[:, 2:3] + (s_[0] - p0_[0]) + r["e_best_t"][a, b] * u_[0]
                        seen = cv2.remap(mage_grey[key].astype(np.float32),
                                         pos[:, 0].astype(np.float32).reshape(bp, bp),
                                         pos[:, 1].astype(np.float32).reshape(bp, bp),
                                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    crops[kind].append({"frame": int(fid), "br": int(a), "bc": int(b), "gap": int(fid - key),
                                        "cur": cur.astype(np.uint8), "seen": np.clip(seen, 0, 255).astype(np.uint8),
                                        "D": float(r["D"][a, b]), "min_d": float(r["e_min_d"][a, b]),
                                        "crop_d": float(np.abs(cur.astype(np.float32) - seen).mean()),
                                        "cutoff": float(thr)})
    res = {k: np.asarray(v) for k, v in out.items()}
    n_frames = sum(len(g.frame_ids) - 1 for g in groups)
    status = [r["status"] for r in rows if not r["is_keyframe"]]
    return res, crops, {"step2_sec": t_geo, "step3_sec": t_step3, "decision": {
        k: (v if not isinstance(v, (np.floating, np.integer)) else float(v)) for k, v in decision.items()
        if k in ("fallback", "cutoff_grey", "threshold")}, "n_inbetween_frames": n_frames,
        "h_failed_share": float(np.mean([s != "ok" for s in status])) if status else None}


def run_video(job):
    video, tcs, root, n_crops = job
    cv2.setNumThreads(1)
    P = import_partner(Path(root))
    dataset, scene = video.split("/")
    rec = hg.load(dataset, scene)
    W, Hh, n = int(rec["width"]), int(rec["height"]), len(rec["H"])
    sys.path.insert(0, str(REPO / "scripts" / "evaluation"))
    import vsibench

    sel = {tc: rd.load_mage_selection(video, tc, n, W, Hh) for tc in tcs}
    need = {f for gs in sel.values() for g in gs for f in g.frame_ids}
    t0 = time.perf_counter()
    native = decode_bgr(vsibench.video_path({"dataset": dataset, "scene_name": scene}), need)
    t_dec = time.perf_counter() - t0
    out = {"video": video, "decode_sec": t_dec, "tcs": {}}
    rng = np.random.default_rng(zlib.crc32(video.encode()))
    for tc in tcs:
        groups = sel[tc]
        hb, wb = groups[0].selected.shape[1:]
        layout = {"grid_hw": (16 * hb, 16 * wb), "block_px": 32, "blocks_hw": (hb // 2, wb // 2)}
        mage_grey = {f: P.g2.grey(cv2.resize(native[f], (16 * wb, 16 * hb), interpolation=cv2.INTER_AREA))
                     for f in {f for g in groups for f in g.frame_ids}}
        blocks, crops, info = run_partner(P, groups, native, mage_grey, (Hh, W), layout, rng, n_crops)
        kf_units = len(groups) * layout["blocks_hw"][0] * layout["blocks_hw"][1]
        out["tcs"][tc] = {"blocks": blocks, "crops": crops, "info": info, "keyframe_units": kf_units,
                          "picked_units": int(len(blocks["frame"]))}
    return out


# ------------------------------------------------------------------------------------------------- ours
def our_drops(tag: str, tc: int, videos: list) -> dict | None:
    """{video: set of (frame, block row, block col)} that our run `tag` drops, plus first failure per block."""
    path = OUT / f"redundancy_{tag}_patches.npz"
    if not path.exists():
        return None
    z = np.load(path)
    key = f"tc{tc}_relaxed"
    if f"{key}/dropped" not in z.files:
        return None
    vid = [str(v) for v in z["videos"]]
    vi, fr, row, col, dr = (z[f"{key}/{k}"] for k in ("video", "frame", "row", "col", "dropped"))
    fails = {r: z[f"{key}/fail_{r}"] for r in rd.REASONS}
    drops, why = {v: set() for v in videos}, {v: {} for v in videos}
    keep = np.isin(np.asarray(vid)[vi], videos)
    for j in np.flatnonzero(dr.astype(bool) & keep):
        drops[vid[vi[j]]].add((int(fr[j]), int(row[j]) // 2, int(col[j]) // 2))
    for j in np.flatnonzero(~dr.astype(bool) & keep):
        b = (int(fr[j]), int(row[j]) // 2, int(col[j]) // 2)
        w = why[vid[vi[j]]]
        r_ = next((r for r in rd.REASONS if fails[r][j]), None)
        if r_ is not None and w.get(b) is None:
            w[b] = r_  # the block's first failing patch (a redundant patch alone does not keep it)
    return {"drops": drops, "why": why}


# ------------------------------------------------------------------------------------------------- report
def write_sheet(pool, n, out, title, seed=0):
    import check_homography as ch

    if not pool:
        return
    rng = np.random.default_rng(seed)
    pick = [pool[i] for i in rng.permutation(len(pool))[:n]]
    plt = ch._mpl()
    cols = 8
    rows_ = -(-len(pick) // cols)
    h = rows_ * 1.45 + 0.5
    fig, ax = plt.subplots(rows_, cols, figsize=(cols * 2.1, h))
    ax = np.atleast_2d(ax)
    for a in ax.ravel():
        a.axis("off")
    for a, c in zip(ax.ravel(), pick):
        pair = np.concatenate([c["cur"], np.full((c["cur"].shape[0], 2), 255, np.uint8), c["seen"]], axis=1)
        a.imshow(pair, cmap="gray", vmin=0, vmax=255)
        lab = f"{c['video'].split('/')[1][:10]} f{c['frame']} ({c['gap']} back)"
        d = c["min_d"] if np.isfinite(c.get("min_d", np.nan)) else c["D"]
        lab += f"\nD {d:.1f} (cut {c['cutoff']:.1f})"
        if c.get("ours"):
            lab += f"\nours: {c['ours']}"
        a.set_title(lab, fontsize=6)
    fig.suptitle(f"{title}: {len(pick)} random of {len(pool)}. Left: the block now (Mage's grey); right: where it "
                 f"was matched in the keyframe.", x=0.01, ha="left", fontsize=9, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.4 / h))
    fig.savefig(out, dpi=110)
    plt.close(fig)


def plot(rep, out):
    import check_homography as ch

    plt = ch._mpl()
    names = [("his Step 2", "his2"), ("his Step 2+3", "his3")] + [(f"ours {t}", t) for t in OURS]
    names = [(lab, k) for lab, k in names if k in rep["tc32"]["dropped_share_of_all"]]
    fig, ax = plt.subplots(1, 1, figsize=(11, 4.6))
    x = np.arange(len(rep["tcs"]))
    w = 0.8 / len(names)
    cols = [ch.C2, "#b24a16", ch.C1, "#174e8c", ch.C3, "#00745c", "#8e6cd8"]
    for j, (lab, k) in enumerate(names):
        v = [rep[f"tc{tc}"]["dropped_share_of_all"][k] for tc in rep["tcs"]]
        xx = x + (j - (len(names) - 1) / 2) * w
        a = ax.bar(xx, v, w * 0.92, color=cols[j % len(cols)], label=lab, edgecolor="white")
        for xi, vi in zip(xx, v):
            ax.text(xi, vi + 0.001, f"{vi:.1%}", ha="center", fontsize=6.5, color=ch.INK2, rotation=90)
    ax.set_xticks(x, [f"tc{tc}" for tc in rep["tcs"]])
    ax.set_ylabel("tokens freed (share of all visual tokens)")
    ax.legend(fontsize=7.5, ncol=2, loc="upper right")
    top = max(rep[f"tc{tc}"]["dropped_share_of_all"][k] for tc in rep["tcs"] for _, k in names)
    ax.set_ylim(0, top * 1.35)
    ax.set_title(f"Partner (orange) vs ours (blue/green), with and without Step 3: Mage-picked blocks each would drop, "
                 f"{rep['n_videos']} dev videos (offline)", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--partner-repo", default=str(PARTNER))
    p.add_argument("--videos-file", default=str(DEV))
    p.add_argument("--tcs", default="32,16,8")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--crops-per-video", type=int, default=3)
    args = p.parse_args()
    videos = [l.strip() for l in Path(args.videos_file).read_text().split("\n") if l.strip()]
    if not set(videos) <= set(DEV.read_text().split()):
        sys.exit("refusing: development videos only (holdstill/splits/dev_videos.txt)")
    tcs = tuple(int(x) for x in args.tcs.split(","))
    jobs = [(v, tcs, args.partner_repo, args.crops_per_video) for v in videos]
    t0 = time.time()
    if args.workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
            results = list(pool.map(run_video, jobs))
    else:
        results = [run_video(j) for j in jobs]
    rep = {"n_videos": len(results), "tcs": list(tcs), "wall_seconds": round(time.time() - t0, 1),
           "partner_commit": os.popen(f"git -C {args.partner_repo} rev-parse --short HEAD").read().strip()}
    FIG.mkdir(parents=True, exist_ok=True)
    for tc in tcs:
        R = [r["tcs"][tc] for r in results]
        total = sum(x["keyframe_units"] + x["picked_units"] for x in R)
        picked = sum(x["picked_units"] for x in R)
        his = {v["video"]: {k: set() for k in ("his2", "his3")} for v in results}
        for res in results:
            b = res["tcs"][tc]["blocks"]
            for j in range(len(b["frame"])):
                key = (int(b["frame"][j]), int(b["br"][j]), int(b["bc"][j]))
                if b["step2"][j]:
                    his[res["video"]]["his2"].add(key)
                if b["step2"][j] or b["step3"][j]:
                    his[res["video"]]["his3"].add(key)
        sets = {k: {v: his[v][k] for v in his} for k in ("his2", "his3")}
        why = {}
        for tag in OURS:
            o = our_drops(tag, tc, videos)
            if o is not None:
                sets[tag] = o["drops"]
                why[tag] = o["why"]
        n = {k: sum(len(s[v]) for v in s) for k, s in sets.items()}
        overlap = {}
        for a_, b_ in (("his2", "v2"), ("his3", "v2"), ("his3", "v3_epi"), ("his3", "v3_mc_h"), ("his3", "v3_mc_epi"),
                       ("his3", "v3_mc_epiloc")):
            if a_ in sets and b_ in sets:
                both = sum(len(sets[a_][v] & sets[b_][v]) for v in videos)
                overlap[f"{a_}_vs_{b_}"] = {"both": both, f"only_{a_}": n[a_] - both, f"only_{b_}": n[b_] - both}
        # why ours keeps the blocks only his Step 2 drops (first failed condition of the block's first kept patch)
        ours_why = {}
        if "v2" in why:
            for v in videos:
                for key in sets["his2"][v] - sets["v2"][v]:
                    w = why["v2"][v].get(key, "not_picked?")
                    ours_why[w] = ours_why.get(w, 0) + 1
        infos = [r["tcs"][tc]["info"] for r in results]
        rep[f"tc{tc}"] = {
            "visual_tokens": total, "picked_inbetween": picked, "dropped": n,
            "dropped_share_of_all": {k: v / max(total, 1) for k, v in n.items()},
            "overlap": overlap, "ours_v2_reason_for_his_step2_only": dict(sorted(ours_why.items(), key=lambda x: -x[1])),
            "his_eligible_share_of_picked": float(np.mean(np.concatenate([r["tcs"][tc]["blocks"]["eligible"]
                                                                         for r in results]))),
            "his_fallback_videos": sum(i["decision"].get("fallback") is not None for i in infos),
            "his_homography_failed_frames": float(np.mean([i["h_failed_share"] for i in infos])),
            "his_seconds_per_video": {"step2_median": float(np.median([i["step2_sec"] for i in infos])),
                                      "step3_median": float(np.median([i["step3_sec"] for i in infos]))},
        }
        # review sheets
        pool3 = [dict(c, video=r["video"]) for r in results for c in r["tcs"][tc]["crops"]["step3_only"]]
        write_sheet(pool3, 48, FIG / f"partner_step3only_tc{tc}.png", f"tc{tc}: blocks only his Step 3 adds")
        if "v2" in sets:
            pool2 = []
            for r in results:
                v = r["video"]
                for c in r["tcs"][tc]["crops"]["step2"]:
                    key = (c["frame"], c["br"], c["bc"])
                    if key not in sets["v2"][v]:
                        pool2.append(dict(c, video=v, ours=why["v2"][v].get(key, "?")))
            write_sheet(pool2, 48, FIG / f"partner_step2_not_ours_tc{tc}.png",
                        f"tc{tc}: his Step 2 drops that our v2 keeps (with our reason)")
    rep["decode_seconds_median"] = float(np.median([r["decode_sec"] for r in results]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "partner_compare.json").write_text(json.dumps(rep, indent=1, default=float))
    plot(rep, FIG / "partner_compare.png")
    print(json.dumps(rep, indent=1, default=float))


if __name__ == "__main__":
    main()
