#!/usr/bin/env python
"""Hybrid: our Step 2 (a check_redundancy.py run) + the partner's Step 3 line search, with an optional guard.

For every Mage-picked in-between block that our Step 2 keeps and the partner's Step 2 measurement finds in view of
the group's keyframe (his SIFT + MAGSAC++ homography and fundamental matrix, his code unchanged), his Step 3 searches
+-32 grid px along the block's epipolar line in the keyframe for the minimum D (mean |grey difference|, Mage's grey
frames) and accepts it at or below his per-video Otsu cutoff. Final drop = ours OR his Step 3 on ours' kept blocks.

His Step 3 alone lets a block with a thin structure (line, cable, text) on a plain background match a plain area: the
mean difference stays small. Guard metrics at the matched position, recorded per accepted block:
  cell_max  = max over the 4x4 cells (8x8 px) of the cell's mean |difference| (a localized mismatch);
  sharp     = min(g_now, g_match) / max(g_now, g_match), g = mean gradient magnitude (structure present in only one);
  textured  = max(g_now, g_match) >= SHARP_LEVEL (sharp is ignored for flat pairs).
Guard: cell_max <= CELL_FACTOR * cutoff and (not textured or sharp >= MIN_SHARP). Counts for a grid of guards.

Offline, development videos only; no model, no accuracy.

    python holdstill/hybrid_step3.py --ours agg_b5 --workers 16
Outputs: results/redundancy/_checks/hybrid_<ours>.json, holdstill/figures/redundancy/hybrid_<ours>_*_tc<N>.png
"""
import argparse
import json
import os
import sys
import time
import zlib
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "holdstill"))
import compare_partner as cp  # noqa: E402
import homography as hg  # noqa: E402
import redundancy as rd  # noqa: E402

CELL_FACTORS = (1.5, 2.0, 2.5, 3.0, np.inf)
MIN_SHARPS = (0.0, 0.5, 0.6, 0.7, 0.8)
CELL_FACTOR, MIN_SHARP = 2.0, 0.6  # the default guard shown on the sheets (PLACEHOLDER until reviewed)
SHARP_LEVEL = 4.0  # grey levels per px (Mage's grey frames); below it on both sides a block is flat


def _grad(img):
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    return float(np.hypot(gx, gy)[1:-1, 1:-1].mean())


def matched_block(P, r, key_grey, a, b, bp):
    """The keyframe block his Step 3 matched block (a, b) with, sampled exactly as epipen_geometry.search_frame."""
    c = np.array([[b * bp + (bp - 1) / 2.0, a * bp + (bp - 1) / 2.0]])
    Hinv = np.linalg.inv(r["H_grid"])
    s_, u_, p0_, ok = P.geo.lines_and_starts(r["F_grid"], Hinv, c)
    if not ok[0]:
        return None
    ys_, xs_ = np.mgrid[a * bp:(a + 1) * bp, b * bp:(b + 1) * bp]
    Q = np.stack([xs_, ys_, np.ones_like(xs_)], -1).reshape(-1, 3).astype(np.float64) @ Hinv.T
    pos = Q[:, :2] / Q[:, 2:3] + (s_[0] - p0_[0]) + r["e_best_t"][a, b] * u_[0]
    return cv2.remap(key_grey.astype(np.float32), pos[:, 0].astype(np.float32).reshape(bp, bp),
                     pos[:, 1].astype(np.float32).reshape(bp, bp), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def guard_metrics(cur, match):
    d = np.abs(cur.astype(np.float32) - match)
    bp = cur.shape[0]
    cells = d.reshape(4, bp // 4, 4, bp // 4).mean((1, 3))
    g0, g1 = _grad(cur.astype(np.float32)), _grad(match)
    hi = max(g0, g1)
    return {"D": float(d.mean()), "cell_max": float(cells.max()), "sharp": float(min(g0, g1) / hi) if hi > 0 else 1.0,
            "textured": bool(hi >= SHARP_LEVEL)}


def passes(m, cutoff, cell_factor, min_sharp):
    return m["cell_max"] <= cell_factor * cutoff and (not m["textured"] or m["sharp"] >= min_sharp)


def run_video(job):
    video, tcs, root, ours, n_crops = job  # ours: {tc: {"drops": set, "why": dict}} for this video
    cv2.setNumThreads(1)
    P = cp.import_partner(Path(root))
    dataset, scene = video.split("/")
    rec = hg.load(dataset, scene)
    W, Hh, n = int(rec["width"]), int(rec["height"]), len(rec["H"])
    sys.path.insert(0, str(REPO / "scripts" / "evaluation"))
    import vsibench

    sel = {tc: rd.load_mage_selection(video, tc, n, W, Hh) for tc in tcs}
    need = {f for gs in sel.values() for g in gs for f in g.frame_ids}
    native = cp.decode_bgr(vsibench.video_path({"dataset": dataset, "scene_name": scene}), need)
    rng = np.random.default_rng(zlib.crc32(video.encode()) + 7)
    out = {"video": video, "tcs": {}}
    for tc in tcs:
        groups = sel[tc]
        hb, wb = groups[0].selected.shape[1:]
        layout = {"grid_hw": (16 * hb, 16 * wb), "block_px": 32, "blocks_hw": (hb // 2, wb // 2)}
        blocks_hw, bp = layout["blocks_hw"], layout["block_px"]
        mage_grey = {f: P.g2.grey(cv2.resize(native[f], (16 * wb, 16 * hb), interpolation=cv2.INTER_AREA))
                     for f in {f for g in groups for f in g.frame_ids}}
        gdict, rows = {}, []
        for gi, g in enumerate(groups):
            gdict[gi] = {"group": gi, "frame_ids": list(g.frame_ids), "good": [True] * len(g.frame_ids),
                         "key_pos": 0, "keyframe": g.frame_ids[0]}
            for p_, fid in enumerate(g.frame_ids):
                rows.append({"group": gi, "position": p_, "frame_id": fid, "frame_index": None,
                             "is_keyframe": p_ == 0, "good": True, "status": "keyframe" if p_ == 0 else "ok"})
        P.g2.empty_measurements(rows, blocks_hw)
        t0 = time.perf_counter()
        P.g2.measure_groups(rows, gdict, native, mage_grey, (Hh, W), layout)
        d_elig = P.hc.mark_eligible(rows, blocks_hw)
        decision = P.hc.demote(rows, d_elig, P.hs.normalize_settings(P.hs.FROZEN_DEMOTE))
        t_meas = time.perf_counter() - t0
        thr = decision["threshold"] if decision.get("fallback") is None else None
        s3 = P.es.normalize_settings(P.es.FROZEN_EPIPEN)
        A = P.g2.scale_matrix((Hh, W), layout["grid_hw"])
        mine_drops, mine_why = ours[tc]["drops"], ours[tc]["why"]
        by = {(r["group"], r["frame_id"]): r for r in rows}
        res = {"picked": 0, "ours": 0, "searched": 0, "accepted": [], "crops": []}
        t_search = 0.0
        for gi, g in enumerate(groups):
            key = gdict[gi]["keyframe"]
            for i, fid in enumerate(g.frame_ids[1:], 1):
                r = by[(gi, fid)]
                picked = g.selected[i][::2, ::2][:blocks_hw[0], :blocks_hw[1]]
                mine = np.zeros(blocks_hw, bool)
                for (f_, a_, b_) in mine_drops:
                    if f_ == fid:
                        mine[a_, b_] = True
                res["picked"] += int(picked.sum())
                res["ours"] += int((mine & picked).sum())
                m = r.pop("_match", None)
                if thr is None or r["status"] != "ok" or m is None:
                    continue
                t1 = time.perf_counter()
                P.ed.empty_step3(r, blocks_hw)
                r["step2_demoted"] = mine.copy()  # his Step 3 searches the eligible blocks this "Step 2" kept
                P.ed.step3_frame(r, m, mage_grey[key], mage_grey[fid], A, thr, s3, layout)
                t_search += time.perf_counter() - t1
                cand = picked & r["eligible"] & ~mine
                res["searched"] += int(cand.sum())
                for a, b in zip(*np.nonzero(cand & r["step3_demoted"])):
                    match = matched_block(P, r, mage_grey[key], a, b, bp)
                    if match is None:
                        continue
                    cur = mage_grey[fid][a * bp:(a + 1) * bp, b * bp:(b + 1) * bp]
                    gm = guard_metrics(cur, match)
                    rec_ = {"frame": int(fid), "br": int(a), "bc": int(b), "gap": int(fid - key),
                            "ours_why": mine_why.get((int(fid), int(a), int(b)), "?"), "cutoff": float(thr),
                            "best_t": float(r["e_best_t"][a, b]), **gm}
                    res["accepted"].append(rec_)
                    res["crops"].append(dict(rec_, cur=cur.astype(np.uint8),
                                             seen=np.clip(match, 0, 255).astype(np.uint8)))
        # keep a few crops per guard outcome (sheets)
        keep = []
        for ok_ in (True, False):
            pool = [c for c in res["crops"] if passes(c, c["cutoff"], CELL_FACTOR, MIN_SHARP) == ok_]
            keep += [pool[j] for j in rng.permutation(len(pool))[:n_crops]]
        res["crops"] = keep
        res["keyframe_units"] = len(groups) * blocks_hw[0] * blocks_hw[1]
        res["measure_sec"], res["search_sec"] = t_meas, t_search
        out["tcs"][tc] = res
    return out


def write_sheet(pool, n, path, title, seed=0):
    for c in pool:
        c["ours"] = f"{c['ours_why']}; cell {c['cell_max']:.0f} sharp {c['sharp']:.2f}" + ("" if c["textured"]
                                                                                         else " (flat)")
        c["min_d"] = c["D"]
    cp.write_sheet(pool, n, path, title, seed)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ours", default="agg_b5", help="the check_redundancy.py run used as our Step 2")
    p.add_argument("--partner-repo", default=str(cp.PARTNER))
    p.add_argument("--videos-file", default=str(cp.DEV))
    p.add_argument("--tcs", default="32,16,8")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--crops-per-video", type=int, default=3)
    args = p.parse_args()
    videos = [l.strip() for l in Path(args.videos_file).read_text().split("\n") if l.strip()]
    if not set(videos) <= set(cp.DEV.read_text().split()):
        sys.exit("refusing: development videos only (holdstill/splits/dev_videos.txt)")
    tcs = tuple(int(x) for x in args.tcs.split(","))
    ours = {}
    for tc in tcs:
        o = cp.our_drops(args.ours, tc, videos)
        if o is None:
            sys.exit(f"no relaxed tc{tc} drops for run {args.ours!r}")
        ours[tc] = o
    jobs = [(v, tcs, args.partner_repo, {tc: {"drops": ours[tc]["drops"][v], "why": ours[tc]["why"][v]}
                                         for tc in tcs}, args.crops_per_video) for v in videos]
    t0 = time.time()
    if args.workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
            results = list(pool.map(run_video, jobs))
    else:
        results = [run_video(j) for j in jobs]
    rep = {"ours": args.ours, "n_videos": len(results), "tcs": list(tcs), "wall_seconds": round(time.time() - t0, 1),
           "partner_commit": os.popen(f"git -C {args.partner_repo} rev-parse --short HEAD").read().strip(),
           "default_guard": {"cell_factor": CELL_FACTOR, "min_sharp": MIN_SHARP, "sharp_level": SHARP_LEVEL}}
    for tc in tcs:
        R = [r["tcs"][tc] for r in results]
        total = sum(x["keyframe_units"] + x["picked"] for x in R)
        acc = [a for x in R for a in x["accepted"]]
        n_ours = sum(x["ours"] for x in R)
        grid = []
        for cf in CELL_FACTORS:
            for ms in MIN_SHARPS:
                k = sum(passes(a, a["cutoff"], cf, ms) for a in acc)
                grid.append({"cell_factor": cf, "min_sharp": ms, "added": k, "added_share_of_all": k / total,
                             "total_share_of_all": (n_ours + k) / total})
        g0 = sum(passes(a, a["cutoff"], CELL_FACTOR, MIN_SHARP) for a in acc)
        why = {}
        for a in acc:
            why[a["ours_why"]] = why.get(a["ours_why"], 0) + 1
        rep[f"tc{tc}"] = {
            "visual_tokens": total, "ours_dropped": n_ours, "ours_share_of_all": n_ours / total,
            "searched_blocks": sum(x["searched"] for x in R),
            "step3_added_unguarded": len(acc), "unguarded_total_share_of_all": (n_ours + len(acc)) / total,
            "step3_added_default_guard": g0, "guarded_total_share_of_all": (n_ours + g0) / total,
            "ours_reason_for_step3_added": dict(sorted(why.items(), key=lambda x: -x[1])),
            "guard_grid": grid,
            "seconds_per_video_median": {"his_measure": float(np.median([x["measure_sec"] for x in R])),
                                         "his_step3_search": float(np.median([x["search_sec"] for x in R]))},
        }
        crops = [dict(c, video=r["video"]) for r in results for c in r["tcs"][tc]["crops"]]
        ok_ = [c for c in crops if passes(c, c["cutoff"], CELL_FACTOR, MIN_SHARP)]
        bad = [c for c in crops if not passes(c, c["cutoff"], CELL_FACTOR, MIN_SHARP)]
        write_sheet(ok_, 48, cp.FIG / f"hybrid_{args.ours}_guard_pass_tc{tc}.png",
                    f"tc{tc}: his Step 3 on blocks {args.ours} keeps, PASSING the guard")
        write_sheet(bad, 48, cp.FIG / f"hybrid_{args.ours}_guard_reject_tc{tc}.png",
                    f"tc{tc}: his Step 3 on blocks {args.ours} keeps, REJECTED by the guard")
    cp.OUT.mkdir(parents=True, exist_ok=True)
    (cp.OUT / f"hybrid_{args.ours}.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps({k: v for k, v in rep.items()}, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
