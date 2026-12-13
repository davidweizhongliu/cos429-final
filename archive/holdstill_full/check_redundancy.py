#!/usr/bin/env python
"""Study of holdstill/redundancy.py (v2) on Mage-VL's real selections. Development videos only (refuses anything else).

For every dev video and target canvas (readerfix HEVC baselines, tc32 / tc16 / tc8) and chain mode, go through Mage's
sampled frames in time order with the seen map (keyframe + patches kept so far, carried forward with codec-vector
homographies; ORB + MAGSAC only with --set fallback=orb_magsac) and record:
  - tokens: Mage's visual tokens (keyframe blocks + picked in-between blocks, one token = one 2x2 block), the blocks
    that would be dropped, as a share of the picked in-between blocks and of all visual tokens, and the tokens freed
    if canvases are not repacked (whole canvases of hb*wb/4 tokens per group only);
  - every picked in-between patch: the metrics of the conditions, the first condition it failed (short-circuit
    order: seen -> one source -> looks the same -> motion), whether it would be dropped, its source frame;
  - the seen map: steps carried / not carried (and why), wipes and how fast the seen share recovers after one;
  - runtime per stage (propagate, fallback, warp, photometric, motion);
  - with --compare KEY=VALUE,...: a second run with other rules (e.g. the v1 rules) on the same selections, how many
    blocks each would drop, and crops of blocks only the other rules drop, labelled with why these rules keep them.
Figures in holdstill/figures/redundancy/, numbers in results/redundancy/_checks/redundancy_<tag>.json (+ _patches.npz
with every picked patch's metrics, for tune_redundancy.py). Mage itself is not changed.

Run from the repo root with the mage env:
    python holdstill/check_redundancy.py --workers 16 --tag v2
"""
import argparse
import dataclasses
import json
import os
import sys
import time
import zlib
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one thread per worker (task limit)
    os.environ.setdefault(_v, "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "holdstill"))
import check_homography as ch  # noqa: E402  (plot style)
import config  # noqa: E402
import redundancy as rd  # noqa: E402

OUT = REPO / "results" / "redundancy" / "_checks"
FIG = REPO / "holdstill" / "figures" / "redundancy"
DEV = REPO / "holdstill" / "splits" / "dev_videos.txt"
STAGES = ("propagate", "fallback", "coverage", "warp", "photometric", "motion", "epipolar", "epipolar_fit", "track")
PATCH_FIELDS = ("seen_union", "seen_best", "n_candidates", "mae", "cell_mae", "chroma_mae", "mean_resid", "offset",
                "detail_cur", "detail_ratio", "known_frac", "max_moving_share", "median_q", "n_bad_steps", "step_scores", "redundant", "dropped")
# the v1 rules, expressed in v2's code (as in test_redundancy.py)
V1_RULES = {"photometric_mean": "patch", "max_cell_mae": float("inf"), "max_chroma_mae": float("inf"),
            "max_local_mean_difference": 20.0, "motion_rule": "median_quantile", "max_source_age": 0,
            "min_detail_ratio": 0.0}


def make_config(overrides: dict, mode: str) -> config.RedundancyConfig:
    return dataclasses.replace(config.REDUNDANCY, **overrides, chain_mode=mode)


def _blocks(m):
    hb2, wb2 = m.shape[0] // 2, m.shape[1] // 2
    return m[:hb2 * 2, :wb2 * 2].reshape(hb2, 2, wb2, 2)


def _recovery(rows):
    """Wipes (a step that lost every source, or every source aged out) and the seen share of the next in-between
    frames of the same group (index 0 = the wiped frame itself)."""
    wipes, after = 0, [[] for _ in range(4)]
    k = None
    for r in rows:
        if r["is_keyframe"]:
            k = None
            continue
        s = r["step"]
        if s is not None and s["n_sources_before"] > s["n_aged_out"] and s["n_sources_after"] == 0 or \
                s is not None and s["reason"] == "aged_out":
            wipes += 1
            k = 0
        if k is not None and k < 4:
            after[k].append(r["seen_share_of_frame"])
            k += 1
    return wipes, after


def _first_reason(r, i):
    for k in rd.REASONS:
        if r["fail"][k][i]:
            return k
    return "redundant"


def _block_reason(r, r0, c0):
    """Why a picked block is kept: the first failed condition of its first non-redundant patch."""
    for i in np.flatnonzero((r["rows"] // 2 == r0 // 2) & (r["cols"] // 2 == c0 // 2)):
        if not r["redundant"][i]:
            return _first_reason(r, i)
    return "redundant"


def summarize_run(rows, grid, prof, cfg, seconds):
    kf = {r["frame"] for r in rows if r["is_keyframe"]}
    nk = [r for r in rows if not r["is_keyframe"]]
    per_canvas = (grid.hb // 2) * (grid.wb // 2)

    def cat(key):
        return np.concatenate([np.asarray(r[key]) for r in nk]) if nk else np.zeros(0)

    patches = {k: cat(k) for k in PATCH_FIELDS}
    fails = {k: np.concatenate([r["fail"][k] for r in nk]) if nk else np.zeros(0, bool) for k in rd.REASONS}
    frame_of = np.concatenate([np.full(len(r["rows"]), r["frame"]) for r in nk]) if nk else np.zeros(0, int)
    src = cat("source").astype(np.int64)
    patches.update({"frame": frame_of, "source": src, "gap": np.where(src >= 0, frame_of - src, -1),
                    "source_is_keyframe": np.isin(src, list(kf)),
                    "group": np.concatenate([np.full(len(r["rows"]), r["group"]) for r in nk]) if nk else np.zeros(0),
                    "shift": np.abs(cat("shift")).max(1) if nk else np.zeros(0),
                    "row": cat("rows").astype(np.int16), "col": cat("cols").astype(np.int16)})
    # ceiling: blocks whose picked patches are each covered by one source
    ceiling = 0
    for r in nk:
        g = np.zeros((grid.hb, grid.wb), bool)
        g[r["rows"], r["cols"]] = r["seen_best"] >= cfg.min_seen_fraction
        sel = np.zeros_like(g)
        sel[r["rows"], r["cols"]] = True
        ceiling += int((_blocks(sel).any((1, 3)) & ~(_blocks(sel) & ~_blocks(g)).any((1, 3))).sum())
    dropped_per_group = {}
    for r in nk:
        dropped_per_group[r["group"]] = dropped_per_group.get(r["group"], 0) + r["n_dropped_units"]
    steps = [r["step"] for r in rows if r["step"] is not None]
    wipes, after = _recovery(rows)
    return {
        "n_sampled": len(rows), "n_keyframes": len(kf), "tokens_per_canvas": per_canvas,
        "keyframe_units": int(sum(r["n_units"] for r in rows if r["is_keyframe"])),
        "picked_units": int(sum(r["n_units"] for r in nk)),
        "dropped_units": int(sum(r["n_dropped_units"] for r in nk)),
        "canvas_tokens_freed": int(sum(d // per_canvas for d in dropped_per_group.values()) * per_canvas),
        "ceiling_units": ceiling,
        "steps": [{k: s[k] for k in ("from", "to", "ok", "reason", "via", "n_untrusted", "n_sources_before",
                                     "n_aged_out", "n_sources_after")} for s in steps],
        "wipes": wipes, "seen_after_wipe": after,
        "seen_share_of_frame": [r["seen_share_of_frame"] for r in nk],
        "empty_seen_frames": int(sum(r["seen_share_of_frame"] == 0 for r in nk)), "n_inbetween": len(nk),
        "patches": patches, "fails": fails, "grid": [grid.hb, grid.wb],
        "seconds": round(seconds, 3), "profile": {k: round(prof.sec.get(k, 0.0), 4) for k in STAGES},
    }


def run_video(job) -> dict:
    video, examples, opts = job
    cv2.setNumThreads(1)
    t0 = time.time()
    rec, mv, frames = rd.load_inputs(video, opts["tcs"])
    out = {"video": video, "runs": {}, "timing_sec": {"load": round(time.time() - t0, 1)}}
    rng = np.random.default_rng(zlib.crc32(video.encode()))  # same review sample on every run
    for tc in opts["tcs"]:
        for mode in opts["modes"]:
            cfg = make_config(opts["overrides"], mode)
            ex = video in examples
            t1 = time.time()
            rows, grid, prof = rd.run_selection(video, tc, rec, mv, frames, cfg, keep_seen=ex,
                                                crops=opts["review"] > 0)
            run = summarize_run(rows, grid, prof, cfg, time.time() - t1)
            nk = [r for r in rows if not r["is_keyframe"]]
            crops = [dict(c, video=video, frame=r["frame"], gap=r["frame"] - c["source"]) for r in nk for c in r["crops"]]
            run["review"] = [crops[i] for i in rng.permutation(len(crops))[:opts["review_per_video"]]]
            if opts["compare"] is not None:
                ref_cfg = dataclasses.replace(cfg, **opts["compare"])
                ref_rows, _, _ = rd.run_selection(video, tc, rec, mv, frames, ref_cfg, crops=True)
                ref_nk = [r for r in ref_rows if not r["is_keyframe"]]
                both = ref_only = main_only = 0
                only = []
                for a, b in zip(nk, ref_nk):
                    da, db = a["dropped"], b["dropped"]
                    both += int((da & db).sum()) // 4
                    ref_only += int((db & ~da).sum()) // 4
                    main_only += int((da & ~db).sum()) // 4
                    for c in b["crops"]:
                        i = np.flatnonzero((a["rows"] == c["row"]) & (a["cols"] == c["col"]))
                        if len(i) and not a["dropped"][i[0]]:
                            only.append(dict(c, video=video, frame=a["frame"], gap=a["frame"] - c["source"],
                                             why=_block_reason(a, c["row"], c["col"])))
                why = {}
                for c in only:
                    why[c["why"]] = why.get(c["why"], 0) + 1
                run["compare"] = {"both": both, "ref_only": ref_only, "main_only": main_only,
                                  "ref_dropped": int(sum(r["n_dropped_units"] for r in ref_nk)), "ref_only_why": why}
                run["compare_review"] = [only[i] for i in rng.permutation(len(only))[:opts["review_per_video"]]]
            if ex:
                run["example_rows"] = [{k: r[k] for k in ("frame", "is_keyframe", "rows", "cols", "dropped", "seen")
                                        if k in r} for r in rows]
                run["example_frames"] = {r["frame"]: frames[r["frame"]] for r in rows}
            out["runs"][f"tc{tc}_{mode}"] = run
    out["timing_sec"]["total"] = round(time.time() - t0, 1)
    return out


# ------------------------------------------------------------------------------------------------------ summary
def _q(x, q):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if len(x) else None


def _count(xs):
    return {k: xs.count(k) / max(len(xs), 1) for k in sorted(set(xs), key=lambda k: -xs.count(k))}


def summarize(results, opts) -> dict:
    rep = {"n_videos": len(results), "overrides": opts["overrides"], "compare": opts["compare"],
           "tcs": list(opts["tcs"]), "modes": list(opts["modes"]),
           "configs": {m: make_config(opts["overrides"], m).to_dict() for m in opts["modes"]}, "runs": {}}
    for tc in opts["tcs"]:
        for mode in opts["modes"]:
            key = f"tc{tc}_{mode}"
            runs = [r["runs"][key] for r in results]
            P = {k: np.concatenate([np.asarray(r["patches"][k]) for r in runs]) for k in runs[0]["patches"]}
            F = {k: np.concatenate([np.asarray(r["fails"][k], bool) for r in runs]) for k in rd.REASONS}
            steps = [s for r in runs for s in r["steps"]]
            red = P["redundant"].astype(bool)
            picked = sum(r["picked_units"] for r in runs)
            kfu = sum(r["keyframe_units"] for r in runs)
            dropped = sum(r["dropped_units"] for r in runs)
            canvas = sum(r["canvas_tokens_freed"] for r in runs)
            total = picked + kfu
            per_video = [r["dropped_units"] / max(r["picked_units"] + r["keyframe_units"], 1) for r in runs]
            prof = {k: sum(r["profile"][k] for r in runs) for k in STAGES}
            n_frames = sum(r["n_sampled"] for r in runs)
            after = [[x for r in runs for x in r["seen_after_wipe"][j]] for j in range(4)]
            entry = {
                "tokens": {
                    "visual_tokens": total, "keyframe_tokens": kfu, "inbetween_tokens": picked,
                    "dropped_tokens": dropped, "dropped_share_of_inbetween": dropped / max(picked, 1),
                    "dropped_share_of_all": dropped / max(total, 1),
                    "canvas_tokens_freed": canvas, "canvas_freed_share_of_all": canvas / max(total, 1),
                    "ceiling_share_of_all": sum(r["ceiling_units"] for r in runs) / max(total, 1),
                    "dropped_share_of_all_per_video": {"median": _q(per_video, 50), "max": _q(per_video, 100)},
                },
                "steps": {"n": len(steps), "carried_share": float(np.mean([s["ok"] for s in steps])) if steps else None,
                          "via": _count([s["via"] or "none" for s in steps]),
                          "not_carried_reasons": _count([s["reason"] or "?" for s in steps if not s["ok"]]),
                          "sources_aged_out": sum(s["n_aged_out"] for s in steps)},
                "recovery": {"wipes": sum(r["wipes"] for r in runs),
                             "empty_seen_share_of_inbetween_frames":
                                 sum(r["empty_seen_frames"] for r in runs) / max(sum(r["n_inbetween"] for r in runs), 1),
                             "seen_share_after_wipe_median": [_q(a, 50) for a in after],
                             "seen_share_median_overall": _q([x for r in runs for x in r["seen_share_of_frame"]], 50)},
                "patches": {
                    "n": int(len(red)), "redundant_share": float(red.mean()),
                    "first_failure_share": {"redundant": float(red.mean()),
                                            **{k: float(F[k].mean()) for k in rd.REASONS}},
                    "redundant_source_keyframe_share": float(P["source_is_keyframe"][red].mean()) if red.any() else None,
                    "redundant_gap_median": _q(P["gap"][red], 50),
                    "redundant_gap_p90": _q(P["gap"][red], 90),
                    "single_source_seen_share": float((P["seen_best"] >= rep["configs"][mode]["min_seen_fraction"]).mean()),
                },
                "runtime": {"seconds_per_video_median": _q([r["seconds"] for r in runs], 50),
                            "seconds_per_video_max": _q([r["seconds"] for r in runs], 100),
                            "ms_per_sampled_frame": 1000 * sum(r["seconds"] for r in runs) / max(n_frames, 1),
                            "stage_ms_per_sampled_frame": {k: 1000 * v / max(n_frames, 1) for k, v in prof.items()}},
            }
            if "compare" in runs[0]:
                c = {k: sum(r["compare"][k] for r in runs) for k in ("both", "ref_only", "main_only", "ref_dropped")}
                why = {}
                for r in runs:
                    for k, v in r["compare"]["ref_only_why"].items():
                        why[k] = why.get(k, 0) + v
                c["ref_only_why_sampled_crops"] = dict(sorted(why.items(), key=lambda x: -x[1]))
                c["ref_dropped_share_of_all"] = c["ref_dropped"] / max(total, 1)
                entry["compare"] = c
            rep["runs"][key] = entry
    rep["load_seconds_median"] = _q([r["timing_sec"]["load"] for r in results], 50)
    return rep


# ------------------------------------------------------------------------------------------------------ figures
REASON_LABEL = {"redundant": "dropped (redundant)", "not_seen": "not seen", "mixed_sources": "seen only by mixing sources",
                "looks_different": "looks different (MAE)", "local_change": "local change (3x3 cell)",
                "color_change": "colour change", "brightness_change": "brightness change (local mean)",
                "detail_lost": "detail lost (seen copy blurrier)",
                "motion_unknown": "motion unknown", "moved_independently": "moved independently"}


def plot_summary(rep, out):
    plt = ch._mpl()
    TCS, MODES = rep["tcs"], rep["modes"]
    tc_col = [ch.C1, ch.C2, ch.C3]
    fig, ax = plt.subplots(1, 3, figsize=(17.5, 5.2), gridspec_kw={"width_ratios": [1, 1.25, 1]})
    # 1: tokens
    a = ax[0]
    x = np.arange(len(TCS))
    mode_col = {m: c for m, c in zip(MODES, [ch.C1, ch.C2, ch.C3, ch.C4])}
    w = 0.8 / len(MODES)
    for i, mode in enumerate(MODES):
        T = [rep["runs"][f"tc{tc}_{mode}"]["tokens"] for tc in TCS]
        off = (i - (len(MODES) - 1) / 2) * w
        v = [t["dropped_share_of_all"] for t in T]
        cv = [t["canvas_freed_share_of_all"] for t in T]
        ub = [t["ceiling_share_of_all"] for t in T]
        a.bar(x + off, ub, w * 0.9, color="white", edgecolor=mode_col[mode], hatch="//", lw=1)
        a.bar(x + off, v, w * 0.9, color=mode_col[mode], label=mode, edgecolor="white")
        a.bar(x + off, cv, w * 0.9, color="none", edgecolor=ch.INK, lw=1.2)
        for xx, vv, cc, uu in zip(x + off, v, cv, ub):
            a.text(xx, uu + 0.003, f"{vv:.1%}\n[{cc:.1%}]", ha="center", fontsize=7.5, color=ch.INK2)
    a.set_xticks(x, [f"tc{tc}" for tc in TCS])
    top = max(rep["runs"][f"tc{tc}_{m}"]["tokens"]["ceiling_share_of_all"] for tc in TCS for m in MODES)
    a.set_ylim(0, 1.35 * top)
    a.set_ylabel("share of all visual tokens (keyframes included)")
    a.set_title("Tokens freed. Filled: dropped blocks; black outline, [ ]: whole\ncanvases freed without repacking; "
                "hatched: ceiling (all patches seen)", fontsize=9.5)
    a.legend(fontsize=8, loc="upper right", title="chains", title_fontsize=8)
    # 2: first failure (last mode)
    mode = MODES[-1]
    a = ax[1]
    names = ["redundant", *rd.REASONS]
    y = np.arange(len(names))
    for i, tc in enumerate(TCS):
        ff = rep["runs"][f"tc{tc}_{mode}"]["patches"]["first_failure_share"]
        v = [ff[n] for n in names]
        yy_ = y + (i - (len(TCS) - 1) / 2) * 0.27
        a.barh(yy_, v, 0.25, color=tc_col[i], label=f"tc{tc}", edgecolor="white")
        for yy, vv in zip(yy_, v):
            if vv >= 0.005:
                a.text(vv + 0.005, yy, f"{vv:.1%}", va="center", fontsize=6.5, color=ch.INK2)
    a.set_yticks(y, [REASON_LABEL[n] for n in names], fontsize=8)
    a.invert_yaxis()
    a.set_xlim(0, 1.0)
    a.set_xlabel("share of Mage's picked in-between patches")
    a.set_title(f"{mode} chains: first condition failed (checked top to bottom)", fontsize=9.5)
    a.legend(fontsize=8, loc="lower right")
    # 3: runtime per stage
    a = ax[2]
    stage_col = dict(zip(STAGES, [ch.C3, ch.C4, "#7a7a7a", ch.C1, ch.C2, "#8e6cd8", "#c2185b", "#5d4037", "#ff8a65"]))
    labels = [f"tc{tc} {m}" for tc in TCS for m in MODES]
    left = np.zeros(len(labels))
    for st in STAGES:
        v = np.array([rep["runs"][f"tc{tc}_{m}"]["runtime"]["stage_ms_per_sampled_frame"][st] for tc in TCS
                      for m in MODES])
        if v.max() <= 0:
            continue
        a.barh(np.arange(len(labels)), v, 0.6, left=left, color=stage_col[st], label=st, edgecolor="white")
        left += v
    tot = [rep["runs"][f"tc{tc}_{m}"]["runtime"]["ms_per_sampled_frame"] for tc in TCS for m in MODES]
    for yy, t, l in zip(range(len(labels)), tot, left):
        a.text(max(l, t) + 0.2, yy, f"{t:.1f} ms", va="center", fontsize=7.5, color=ch.INK2)
    a.set_yticks(np.arange(len(labels)), labels, fontsize=8)
    a.invert_yaxis()
    a.set_xlim(0, 1.3 * max(tot))
    a.set_xlabel("ms per sampled frame, one core (bars: stages; label: total)")
    a.set_title("Runtime by stage (video decoding excluded)", fontsize=9.5)
    a.legend(fontsize=7.5, loc="lower right")
    sub = ", ".join(f"{k}={v}" for k, v in rep["overrides"].items()) or "default thresholds"
    fig.suptitle(f"Redundancy v2 on Mage-VL's real selections, {rep['n_videos']} dev videos ({sub})", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=130)
    plt.close(fig)


def _overlay(frame, row, grid, label):
    img = cv2.cvtColor(frame, cv2.COLOR_YCrCb2BGR)
    if row.get("seen") is not None:
        tint = img.copy()
        tint[row["seen"]] = (0.6 * tint[row["seen"]] + 0.4 * np.array([148, 184, 0])).astype(np.uint8)  # aqua, BGR
        img = tint
    if not row["is_keyframe"]:
        for r, c, d in zip(row["rows"], row["cols"], row["dropped"]):
            x0, x1, y0, y1 = grid.rect(r, c)
            color = (48, 114, 244) if d else (224, 125, 37)  # orange = dropped, blue = kept (BGR)
            cv2.rectangle(img, (int(x0), int(y0)), (int(x1) - 1, int(y1) - 1), color, 2 if d else 1)
    if label:
        cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(img, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def write_examples(res, key):
    run = res["runs"].get(key)
    if not run or "example_rows" not in run:
        return
    video = res["video"]
    any_frame = next(iter(run["example_frames"].values()))
    H, W = any_frame.shape[:2]
    rows = run["example_rows"]
    grid = rd.MageGrid(W, H, *run["grid"])
    name = video.replace("/", "_")
    vw = cv2.VideoWriter(str(FIG / f"{name}_{key}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 2, (W, H))
    for r in rows:
        nd = int(np.sum(r["dropped"])) if not r["is_keyframe"] else 0
        lab = f"frame {r['frame']}  KEYFRAME" if r["is_keyframe"] else \
            f"frame {r['frame']}  picked {len(r['rows']) // 4} blocks, dropped {nd // 4}"
        vw.write(_overlay(run["example_frames"][r["frame"]], r, grid, lab))
    vw.release()
    best = sorted([r for r in rows if not r["is_keyframe"]], key=lambda r: -int(np.sum(r["dropped"])))[:4]
    best = sorted(best, key=lambda r: r["frame"])
    if not best:
        return
    plt = ch._mpl()
    fig, ax = plt.subplots(1, len(best), figsize=(4.2 * len(best), 3.6 * H / W + 0.7))
    for a, r in zip(np.atleast_1d(ax), best):
        a.imshow(cv2.cvtColor(_overlay(run["example_frames"][r["frame"]], r, grid, ""), cv2.COLOR_BGR2RGB))
        a.set_title(f"frame {r['frame']}: dropped {int(np.sum(r['dropped'])) // 4} of {len(r['rows']) // 4} blocks",
                    fontsize=9)
        a.axis("off")
    fig.suptitle(f"{video}, {key}: aqua = seen map, orange = dropped, blue = kept (Mage picked)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / f"{name}_{key}.png", dpi=110)
    plt.close(fig)


def write_review(pool, n, out, title, rng_seed=0):
    """Contact sheet of n random blocks: the block now (left) and the seen pixels it was matched with (right)."""
    if not pool:
        return 0
    rng = np.random.default_rng(rng_seed)
    pick = [pool[i] for i in rng.permutation(len(pool))[:n]]
    plt = ch._mpl()
    cols = 6
    rows_ = -(-len(pick) // cols)
    h = rows_ * 1.75 + 0.5
    fig, ax = plt.subplots(rows_, cols, figsize=(cols * 2.6, h))
    ax = np.atleast_2d(ax)
    for a in ax.ravel():
        a.axis("off")
    for a, c in zip(ax.ravel(), pick):
        pair = np.concatenate([c["cur"], np.full((c["cur"].shape[0], 3), 255, np.uint8), c["seen"]], axis=1)
        a.imshow(pair, cmap="gray", vmin=0, vmax=255)
        extra = f"\nkept: {c['why']}" if "why" in c else ""
        a.set_title(f"{c['video'].split('/')[1][:12]} f{c['frame']} ({c['gap']} back){extra}", fontsize=6.5)
    fig.suptitle(f"{title}: {len(pick)} random blocks of {len(pool)} sampled. Left: the block now; right: the seen "
                 f"pixels it was matched with.", x=0.01, ha="left", fontsize=9, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.4 / h))
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return len(pick)


# --------------------------------------------------------------------------------------------------------- main
def parse_overrides(items) -> dict:
    """KEY=VALUE pairs for config.RedundancyConfig (chain_mode is chosen with --modes)."""
    types = {f.name: f.type for f in dataclasses.fields(config.RedundancyConfig)}
    out = {}
    for item in items or []:
        k, _, v = item.partition("=")
        if k not in types or k == "chain_mode":
            sys.exit(f"unknown or not settable here: {k!r} (fields: {', '.join(types)})")
        t = types[k]
        out[k] = (v.lower() in ("1", "true", "yes")) if t is bool else t(v)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos-file", default=str(DEV))
    p.add_argument("--examples-file", default=str(REPO / "holdstill/splits/geometry_test_videos.txt"),
                   help="videos to write example stills and mp4s for ('' for none)")
    p.add_argument("--tag", default="v2", help="name of this run's outputs")
    p.add_argument("--tcs", default="32,16,8")
    p.add_argument("--modes", default="strict,relaxed")
    p.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="override a config.RedundancyConfig field (repeatable), e.g. --set max_photometric_mae=10")
    p.add_argument("--compare", default=None, metavar="v1|KEY=VALUE,...",
                   help="also run these rules (on top of --set) and compare; 'v1' = the v1 rules")
    p.add_argument("--review", type=int, default=48, help="blocks per tc/mode on each review sheet (0: none)")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    videos = [l.strip() for l in Path(args.videos_file).read_text().split("\n") if l.strip()]
    dev = set(DEV.read_text().split())
    if not set(videos) <= dev:
        sys.exit("refusing: development videos only (holdstill/splits/dev_videos.txt)")
    examples = set(Path(args.examples_file).read_text().split()) & set(videos) if args.examples_file else set()
    compare = None
    if args.compare:
        compare = dict(V1_RULES) if args.compare == "v1" else parse_overrides(args.compare.split(","))
    opts = {"tcs": tuple(int(x) for x in args.tcs.split(",")), "modes": tuple(args.modes.split(",")),
            "overrides": parse_overrides(args.set), "compare": compare, "review": args.review,
            "review_per_video": max(4, -(-3 * args.review // len(videos)))}
    for mode in opts["modes"]:
        cfg = make_config(opts["overrides"], mode)  # fail early on a bad override
        if compare:
            dataclasses.replace(cfg, **compare)
    t0 = time.time()
    jobs = [(v, examples, opts) for v in videos]
    if args.workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
            results = list(pool.map(run_video, jobs))
    else:
        results = [run_video(j) for j in jobs]
    wall = time.time() - t0
    FIG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for res in results:
        for key, run in res["runs"].items():
            if res["video"] in examples:
                write_examples(res, key)
            run.pop("example_rows", None)
            run.pop("example_frames", None)
    rep = summarize(results, opts)
    rep["wall_seconds"] = round(wall, 1)
    plot_summary(rep, FIG / f"{args.tag}_summary.png")
    if args.review:
        for key in results[0]["runs"]:
            write_review([c for r in results for c in r["runs"][key]["review"]], args.review,
                         FIG / f"{args.tag}_review_{key}.png", f"{args.tag} {key}, dropped blocks")
            if compare:
                write_review([c for r in results for c in r["runs"][key]["compare_review"]], args.review,
                             FIG / f"{args.tag}_compare_{key}.png",
                             f"{args.tag} {key}, blocks only the compared rules drop")
    arrays = {}
    for key in results[0]["runs"]:
        for k in list(results[0]["runs"][key]["patches"]) + [f"fail_{r}" for r in rd.REASONS]:
            src = (lambda r: r["fails"][k[5:]]) if k.startswith("fail_") else (lambda r: r["patches"][k])
            arrays[f"{key}/{k}"] = np.concatenate([np.asarray(src(res["runs"][key])) for res in results])
        arrays[f"{key}/video"] = np.concatenate([np.full(len(res["runs"][key]["patches"]["frame"]), i, np.int16)
                                                 for i, res in enumerate(results)])
    np.savez_compressed(OUT / f"redundancy_{args.tag}_patches.npz", videos=np.array([r["video"] for r in results]),
                        **arrays)
    drop = ("patches", "fails", "seen_share_of_frame", "review", "compare_review", "seen_after_wipe")
    small = [{"video": r["video"], "timing_sec": r["timing_sec"],
              "runs": {k: {kk: vv for kk, vv in v.items() if kk not in drop} for k, v in r["runs"].items()}}
             for r in results]
    (OUT / f"redundancy_{args.tag}.json").write_text(json.dumps({"report": rep, "videos": small}, default=float))
    print(json.dumps(rep["runs"], indent=1, default=float))
    print("wall seconds", rep["wall_seconds"])


if __name__ == "__main__":
    main()
