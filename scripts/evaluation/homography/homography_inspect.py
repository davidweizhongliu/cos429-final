#!/usr/bin/env python
"""Pictures of one homography build, for Phase A (DESIGN.md, Decisions 2026-12-12): what the warps look like, the D
distribution, and what a cutoff would demote.

    python scripts/evaluation/homography/homography_inspect.py <entry> [--frames 12] [--cutoff GREY] [--out DIR]

Writes into DIR (default results/homography_inspect/<entry name>/):
  summary.png      D and log1p(D) histograms of the eligible blocks with the Otsu cutoffs (and --cutoff), and match
                   quality (ratio-test matches, MAGSAC++ inliers, median D) against the distance to the keyframe.
  frame_*.png      one panel per chosen frame: Mage's frame | warped keyframe | |difference| | blocks, coloured:
                   grey = not in view, green = eligible and kept, red = demoted (or at/below --cutoff in measure
                   mode), outlines: blue = selected, yellow = selected by the baseline but not now.

Frames are chosen spread over the distance to the keyframe. Mage's frames are read again with Mage's reader (reader
fix on), at Mage's size.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "homography"))  # the method: <repo>/homography/
import homography_demotion as hd  # noqa: E402

REPO = Path(__file__).resolve().parents[3]


def mage_frames(video: str, frame_ids, hw):
    os.environ[hd.READER_FIX_ENV] = "1"
    from codec_selector.codec_patch_gop.video_processor import cv_reader_fetch_bitcost

    items = cv_reader_fetch_bitcost(video, sorted(set(int(f) for f in frame_ids)), bitcost_grid="mb",
                                    export_pixels=1, out_w=hw[1], out_h=hw[0])
    return {int(it["frame_idx"]): it["pixels"] for it in items}


def summary_plot(z, info, path, cutoff=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    D = z["D"][z["eligible"]]
    dec = info["decision"]
    otsus = dec["otsu"] if dec["mode"] == "measure" else {dec["otsu"]["transform"]: dec["otsu"]}
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    for a, name in zip(ax[:2], hd.TRANSFORMS):
        x = hd.transform(D, name)
        a.hist(x, bins=120, color="#4a6fa5")
        o = otsus.get(name)
        if o and "threshold" in o:
            a.axvline(o["threshold"], color="#c0392b", lw=2,
                      label=f"Otsu {o['cutoff_grey']:.1f} grey, separation {o['separation']:.2f}")
        if cutoff is not None:
            a.axvline(float(hd.transform(cutoff, name)), color="#2e7d32", lw=2, ls="--", label=f"--cutoff {cutoff}")
        a.set_title(f"{'D' if name == 'D' else 'log1p(D)'} of {len(D):,} eligible blocks")
        a.set_xlabel("grey levels" if name == "D" else "log1p(grey levels)")
        a.legend(fontsize=8)
    names = list(z["status_names"])
    ok = np.array([names[s] == "ok" for s in z["status"]])
    gap = frame_gaps(z)
    m = ~z["is_keyframe"] & z["good"]
    a = ax[2]
    a.scatter(gap[m], z["n_matches"][m], s=8, label="ratio-test matches", color="#7f8c8d")
    a.scatter(gap[m], z["n_inliers"][m], s=8, label="MAGSAC++ inliers", color="#4a6fa5")
    a.set_yscale("symlog")
    a.set_xlabel("frames from the group's keyframe")
    a.set_ylabel("count")
    b = a.twinx()
    med = np.array([np.nanmedian(np.where(z["eligible"][i], z["D"][i], np.nan)) if ok[i] and z["eligible"][i].any()
                    else np.nan for i in range(len(gap))])
    b.scatter(gap[m], med[m], s=8, color="#c0392b", label="median D (eligible)")
    b.set_ylabel("median D, grey levels", color="#c0392b")
    a.legend(loc="upper right", fontsize=8)
    a.set_title(f"{info['video'].split('/')[-1]}: failures "
                + ", ".join(f"{k} {v}" for k, v in info["counts"]["status"].items()
                            if v and k not in ("ok", "keyframe")))
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def frame_gaps(z):
    key = {int(g): int(f) for g, f, k in zip(z["group"], z["frame_id"], z["is_keyframe"]) if k}
    return np.array([abs(int(f) - key.get(int(g), int(f))) for g, f in zip(z["group"], z["frame_id"])])


def panel(frame, key, H_grid, row, z_i, bp, cutoff, mode):
    h, w = frame.shape[:2]
    fg = hd.grey(frame)
    if np.all(np.isfinite(H_grid)):
        warped = hd.warp_keyframe(hd.grey(key), H_grid, (h, w))
    else:
        warped = np.zeros((h, w), np.float32)
    diff = np.clip(np.abs(fg.astype(np.float32) - warped) * 2, 0, 255).astype(np.uint8)
    blocks = frame.copy()
    over = blocks.copy()
    nby, nbx = z_i["in_view"].shape
    for by in range(nby):
        for bx in range(nbx):
            y0, x0 = by * bp, bx * bp
            if not z_i["in_view"][by, bx]:
                color = (90, 90, 90)
            elif z_i["demoted"][by, bx] or (mode == "measure" and cutoff is not None and z_i["eligible"][by, bx]
                                            and z_i["D"][by, bx] <= cutoff):
                color = (40, 40, 220)
            elif z_i["eligible"][by, bx]:
                color = (60, 170, 60)
            else:
                color = (90, 90, 90)
            cv2.rectangle(over, (x0, y0), (x0 + bp - 1, y0 + bp - 1), color, -1)
    blocks = cv2.addWeighted(over, 0.45, blocks, 0.55, 0)
    for by in range(nby):
        for bx in range(nbx):
            y0, x0 = by * bp, bx * bp
            if z_i["selected"][by, bx]:
                cv2.rectangle(blocks, (x0 + 1, y0 + 1), (x0 + bp - 2, y0 + bp - 2), (230, 120, 30), 2)
            elif z_i["baseline_selected"][by, bx]:
                cv2.rectangle(blocks, (x0 + 1, y0 + 1), (x0 + bp - 2, y0 + bp - 2), (30, 220, 230), 2)
            if np.isfinite(z_i["D"][by, bx]):
                cv2.putText(blocks, f"{z_i['D'][by, bx]:.0f}", (x0 + 3, y0 + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.33,
                            (255, 255, 255), 1, cv2.LINE_AA)
    tiles = [frame, cv2.cvtColor(warped.astype(np.uint8), cv2.COLOR_GRAY2BGR),
             cv2.applyColorMap(diff, cv2.COLORMAP_INFERNO), blocks]
    top = np.full((26, w * 4 + 30, 3), 255, np.uint8)
    cv2.putText(top, row, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    sep = np.full((h, 10, 3), 255, np.uint8)
    body = np.hstack([tiles[0], sep, tiles[1], sep, tiles[2], sep, tiles[3]])
    return np.vstack([top, body])


def inspect_entry(entry: Path, frames: int = 12, cutoff: float | None = None, out: Path | None = None) -> Path:
    entry = Path(entry).resolve()
    z = dict(np.load(entry / hd.NPZ_FILE))
    info = json.loads((entry / hd.JSON_FILE).read_text())
    out = out or REPO / "results" / "homography_inspect" / entry.name
    out.mkdir(parents=True, exist_ok=True)
    summary_plot(z, info, out / "summary.png", cutoff)

    names = list(z["status_names"])
    gap = frame_gaps(z)
    cand = np.flatnonzero(~z["is_keyframe"] & z["good"])
    order = cand[np.argsort(gap[cand], kind="stable")]
    pick = order[np.unique(np.linspace(0, len(order) - 1, min(frames, len(order))).round().astype(int))]
    key_of = {int(g): int(f) for g, f, k in zip(z["group"], z["frame_id"], z["is_keyframe"]) if k}
    need = set(int(z["frame_id"][i]) for i in pick) | {key_of[int(z["group"][i])] for i in pick}
    pixels = mage_frames(info["video"], need, info["grid_hw"])
    bp = info["block_px"]
    for n, i in enumerate(pick):
        fid, g = int(z["frame_id"][i]), int(z["group"][i])
        z_i = {k: z[k][i] for k in ("in_view", "eligible", "demoted", "D", "selected", "baseline_selected")}
        label = (f"group {g}  frame {fid}  keyframe {key_of[g]} (gap {gap[i]})  {names[z['status'][i]]}  "
                 f"matches {z['n_matches'][i]}  inliers {z['n_inliers'][i]}  "
                 f"eligible {int(z_i['eligible'].sum())}  demoted {int(z_i['demoted'].sum())}")
        img = panel(pixels[fid], pixels[key_of[g]], z["H_grid"][i], label, z_i, bp, cutoff,
                    info["settings"]["mode"])
        cv2.imwrite(str(out / f"frame_{n:02d}_gap{gap[i]:04d}_f{fid}.png"), img)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("entry", type=Path)
    p.add_argument("--frames", type=int, default=12)
    p.add_argument("--cutoff", type=float, help="grey levels: colour eligible blocks at or below it red (measure)")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    print(f"wrote {inspect_entry(args.entry, args.frames, args.cutoff, args.out)}")


if __name__ == "__main__":
    main()
