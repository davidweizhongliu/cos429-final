#!/usr/bin/env python
"""Figures for the geometry-only re-encodes (geometry_encode.py). Writes PNGs to holdstill/figures/geometry/.

Per video:
  <dataset>_<scene>_validation.png  pixel alignment (PSNR vs original frames i-1, i, i+1), timestamp difference,
                                    motion-compensation error from t-1 vs t-2 (reference check), frame types
  <dataset>_<scene>_vectors.png     motion vectors on one frame: original P-frame, original B-frame, geometry
                                    re-encode; and per-frame median vector length over the whole video
Across videos:
  summary.png                       storage and runtime per video

Run from the repo root with the mage env:
    python holdstill/plot_geometry.py --videos-file holdstill/splits/geometry_test_videos.txt
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "evaluation"))
import video_records  # noqa: E402
import vsibench  # noqa: E402

sys.path.insert(0, str(REPO / "holdstill"))
import geometry_encode  # noqa: E402

# Reference categorical palette, slots 1-3 (validated all-pairs, light mode); text in neutral inks, never series colors.
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
OUT = REPO / "holdstill" / "figures" / "geometry"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 130,
    "lines.linewidth": 1.4,
})


def frame_slice(mv, f):
    return slice(mv["frame_offsets"][f], mv["frame_offsets"][f + 1])


def median_len(mv, which=-1):
    """Per-frame median vector length (px) over vectors from list `which`; NaN where a frame has none."""
    L = np.hypot(mv["motion_x"] / mv["motion_scale"], mv["motion_y"] / mv["motion_scale"])
    out = np.full(len(mv["frame_offsets"]) - 1, np.nan)
    for f in range(len(out)):
        s = frame_slice(mv, f)
        sel = L[s][mv["source"][s] == which]
        if sel.size:
            out[f] = np.median(sel)
    return out


def decode_frame(path, f):
    for i, (_, g) in enumerate(geometry_encode._frames(path)):
        if i == f:
            return g
    raise IndexError(f)


def plot_validation(video, rec, val, out):
    c = rec["validation"]
    fig, ax = plt.subplots(2, 2, figsize=(11, 6.6))
    fig.suptitle(f"{video}: geometry re-encode checks ({rec['n_frames']} frames) — "
                 f"{'all passed' if c['passed'] else 'FAILED'}", x=0.01, ha="left", fontsize=11, fontweight="bold")

    a = ax[0, 0]
    x = np.arange(len(val["psnr_same"]))
    a.plot(x, val["psnr_prev"], color=C2, lw=0.8, ls="--", label="vs original i−1")
    a.plot(x, val["psnr_next"], color=C3, lw=0.8, ls=":", label="vs original i+1")
    a.plot(x, val["psnr_same"], color=C1, lw=1.2, label="vs original i (same index)")
    a.set_title("Pixel alignment: luma PSNR of geometry frame i")
    a.set_xlabel("frame index")
    a.set_ylabel("PSNR (dB)")
    a.set_ylim(top=np.nanmax(val["psnr_same"]) + 8)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8)
    al = c["alignment"]
    a.text(0.99, 0.97, f"same index best in {al['frames_best_matched_by_same_index']}/{al['frames']} frames",
           transform=a.transAxes, ha="right", va="top", color=INK2, fontsize=8)

    a = ax[0, 1]
    n = min(len(val["pts_original"]), len(val["pts_geometry"]))
    d_ms = (val["pts_geometry"][:n] - val["pts_original"][:n]) * 1e3
    a.axhspan(-geometry_encode.TS_TOL_SEC * 1e3, geometry_encode.TS_TOL_SEC * 1e3, color=GRID, alpha=0.7, lw=0)
    a.plot(np.arange(n), d_ms, color=C1)
    a.set_ylim(-2, 2)
    a.set_title("Timestamp alignment: geometry − original presentation time")
    a.set_xlabel("frame index")
    a.set_ylabel("difference (ms)")
    a.text(0.99, 0.97, f"max |diff| = {c['timestamps']['max_abs_diff_sec'] * 1e3:.3f} ms; band = ±1 ms tolerance",
           transform=a.transAxes, ha="right", va="top", color=INK2, fontsize=8)

    a = ax[1, 0]
    mc = val["mc"]
    a.plot(mc[:, 0], mc[:, 2], "s", ms=4, color=C2, label="frame t−2, same vectors")
    a.plot(mc[:, 0], mc[:, 3], "^", ms=4, color=C3, label="frame t−1, zero motion")
    a.plot(mc[:, 0], mc[:, 1], "o", ms=4, color=C1, label="frame t−1, its vectors")
    a.set_title("Reference check: error predicting frame t from …")
    a.set_xlabel("frame index t (sampled)")
    a.set_ylabel("mean |error| (grey levels)")
    a.set_ylim(0, np.nanmax(mc[:, 1:]) * 1.2)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8, ncol=3)
    r = c["reference"]
    a.text(0.99, 0.97, f"t−1 beats t−2 in {r['mc_t1_beats_t2_fraction'] * 100:.0f}% of {r['mc_frames']} frames",
           transform=a.transAxes, ha="right", va="top", color=INK2, fontsize=8)

    a = ax[1, 1]
    a.grid(False)
    a.set_axis_off()
    orig_types = np.load(video_records.record_dir(*video.split("/")) / "motion_vectors.npz")["pict_type"].astype(str)
    geom_types = np.load(Path(rec["_dir"]) / "motion_vectors.npz")["pict_type"].astype(str)
    k = 32
    shade = {"I": "#d0d0d0", "P": "#f2f2f2", "B": "#ffffff"}
    for row, (name, t) in enumerate([("original", orig_types), ("geometry", geom_types)]):
        y = 0.62 - row * 0.3
        a.text(0.0, y + 0.06, name, transform=a.transAxes, ha="left", va="center", fontsize=9)
        for i in range(k):
            x0 = 0.17 + i * 0.026
            a.add_patch(plt.Rectangle((x0, y), 0.024, 0.12, transform=a.transAxes, facecolor=shade[t[i]],
                                      edgecolor=INK2, lw=0.5))
            a.text(x0 + 0.012, y + 0.06, t[i], transform=a.transAxes, ha="center", va="center", fontsize=7)
    a.set_title(f"Frame types, first {k} frames")
    oc = {t: int((orig_types == t).sum()) for t in "IPB"}
    a.text(0.0, 0.12, f"original: I {oc['I']}, P {oc['P']}, B {oc['B']}; SPS allows "
                      f"{r['original_sps_max_num_ref_frames']} reference frames\n"
                      f"geometry: I {r['pict_types']['I']}, P {r['pict_types']['P']}, B {r['pict_types']['B']}; "
                      f"SPS allows {r['sps_max_num_ref_frames']} reference frame, no reordering; "
                      f"{r['list1_vectors']} future-pointing vectors", transform=a.transAxes, fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def quiver(a, img, mv, f, title, colors, step=2):
    s = frame_slice(mv, f)
    x, y = mv["dst_x"][s].astype(float), mv["dst_y"][s].astype(float)
    dx, dy = mv["motion_x"][s] / mv["motion_scale"][s], mv["motion_y"][s] / mv["motion_scale"][s]
    src = mv["source"][s]
    keep = ((x // 16) % step == 0) & ((y // 16) % step == 0)  # thin out to every `step`-th block
    a.imshow(img, cmap="gray", vmin=0, vmax=255)
    for which, color, name in colors:
        m = keep & (src == which)
        # arrow from where the content was in the reference (dst + motion) to where it is now (dst)
        a.quiver(x[m] + dx[m], y[m] + dy[m], -dx[m], -dy[m], angles="xy", scale_units="xy", scale=1,
                 color=color, width=0.004, headwidth=3, headlength=3.5, label=name)
    intra = int(mv["intra_mb"][f].sum())
    a.set_title(title, fontsize=9)
    a.text(0.01, 0.01, f"{s.stop - s.start} vectors, {intra}/{mv['intra_mb'][f].size} intra macroblocks",
           transform=a.transAxes, color="white", fontsize=7, va="bottom",
           bbox=dict(facecolor="black", alpha=0.5, lw=0, pad=2))
    a.set_xticks([])
    a.set_yticks([])
    a.grid(False)


def plot_vectors(video, rec, out):
    dataset, scene = video.split("/")
    mv_o = dict(np.load(video_records.record_dir(dataset, scene) / "motion_vectors.npz"))
    mv_g = dict(np.load(Path(rec["_dir"]) / "motion_vectors.npz"))
    types = mv_o["pict_type"].astype(str)
    med_g = median_len(mv_g)
    med_oP = np.where(types == "P", median_len(mv_o), np.nan)
    med_oB = np.where(types == "B", median_len(mv_o), np.nan)
    # a frame with clear camera motion that is a P-frame in the original and followed by a B-frame
    cand = [f for f in range(2, len(types) - 1) if types[f] == "P" and types[f + 1] == "B"]
    f = cand[int(np.argmin(np.abs(med_g[cand] - np.nanpercentile(med_g, 75))))]
    src = vsibench.video_path({"dataset": dataset, "scene_name": scene})
    img_f, img_f1 = decode_frame(src, f), decode_frame(src, f + 1)

    fig = plt.figure(figsize=(12, 7.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.32)
    fig.suptitle(f"{video}: motion vectors, original vs geometry re-encode (arrows: reference position → current)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    quiver(fig.add_subplot(gs[0, 0]), img_f, mv_o, f, f"original, frame {f} (P): reference unknown,\n"
           f"SPS allows {rec['validation']['reference']['original_sps_max_num_ref_frames']} (median {med_oP[f]:.1f} px)", [(-1, C2, "past reference")])
    a = fig.add_subplot(gs[0, 1])
    quiver(a, img_f1, mv_o, f + 1, f"original, frame {f + 1} (B): past and future\nreferences",
           [(-1, C2, "past reference"), (1, C3, "future reference")])
    a.legend(loc="upper right", fontsize=7, framealpha=0.85, frameon=True)
    quiver(fig.add_subplot(gs[0, 2]), img_f, mv_g, f, f"geometry, frame {f} (P): reference = frame {f - 1}\n"
           f"(median {med_g[f]:.1f} px)", [(-1, C1, "frame t−1")])

    a = fig.add_subplot(gs[1, :])
    x = np.arange(len(med_g))
    a.plot(x, med_oB, ".", ms=2, color=C3, alpha=0.6, label="original B-frames (past-pointing vectors)")
    a.plot(x, med_oP, "s", ms=2.5, color=C2, alpha=0.8, label="original P-frames (reference unknown, up to 4 frames back)")
    a.plot(x, med_g, color=C1, lw=1.0, label="geometry re-encode (reference = frame t−1)")
    a.axvline(f, color=INK2, lw=0.8, ls="--")
    a.text(f, 1.0, f" frame {f}", transform=a.get_xaxis_transform(), va="top", fontsize=7, color=INK2)
    a.set_yscale("symlog", linthresh=1)
    a.set_ylim(0, np.nanmax(np.r_[med_g, med_oP, med_oB]) * 2)
    a.set_xlabel("frame index")
    a.set_ylabel("median vector length (px)")
    a.set_title("Per-frame median motion-vector length (linear below 1 px, log above)")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8, ncol=3, markerscale=3)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_summary(videos, recs, out):
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    names = [v.replace("/", "/\n") for v in videos]
    x = np.arange(len(videos))
    w = 0.26
    series = [("original_mp4", "original .mp4", C1), ("geometry_mp4", "geometry .mp4", C2),
              ("geometry_motion_vectors_npz", "geometry motion_vectors.npz", C3)]
    a = ax[0]
    for k, (key, label, color) in enumerate(series):
        vals = [r["sizes_bytes"][key] / 1e6 for r in recs]
        a.bar(x + (k - 1) * w, vals, w - 0.03, color=color, label=label)
    for i, r in enumerate(recs):
        s = r["sizes_bytes"]
        added = (s["geometry_mp4"] + s["geometry_motion_vectors_npz"] + s["validation_npz"]) / s["original_mp4"]
        a.text(i, max(s["geometry_mp4"], s["original_mp4"], s["geometry_motion_vectors_npz"]) / 1e6 + 0.8,
               f"+{added:.1f}×", ha="center", fontsize=8, color=INK2)
    a.set_xticks(x, names, fontsize=8)
    a.set_ylabel("MB")
    a.set_title("Storage per video (label: added storage ÷ original .mp4)")
    a.set_ylim(0, max(r["sizes_bytes"]["geometry_mp4"] for r in recs) / 1e6 * 1.15)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8, ncol=3)

    a = ax[1]
    bottom = np.zeros(len(recs))
    for key, label, color in [("encode", "encode (libx264, 8 threads)", C1),
                              ("motion_vectors", "motion-vector extraction", C2),
                              ("validation", "validation", C3)]:
        vals = np.array([r["timing_sec"][key] for r in recs])
        a.bar(x, vals, 0.55, bottom=bottom, color=color, label=label, edgecolor="white", lw=1)
        bottom += vals
    for i, r in enumerate(recs):
        a.text(i, bottom[i] + 1, f"{bottom[i]:.0f} s\n{r['n_frames']} fr", ha="center", fontsize=7.5, color=INK2)
    a.set_xticks(x, names, fontsize=8)
    a.set_ylabel("seconds")
    a.set_ylim(0, bottom.max() * 1.25)
    a.set_title("Runtime per video (5 videos in parallel)")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos-file", default=str(REPO / "holdstill/splits/geometry_test_videos.txt"))
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    videos = [l.strip() for l in Path(args.videos_file).read_text().split("\n") if l.strip()]
    recs = []
    for v in videos:
        d = geometry_encode.out_dir(*v.split("/"))
        rec = json.loads((d / "geometry_info.json").read_text())
        rec["_dir"] = str(d)
        val = dict(np.load(d / "validation.npz"))
        stem = v.replace("/", "_")
        plot_validation(v, rec, val, args.out / f"{stem}_validation.png")
        plot_vectors(v, rec, args.out / f"{stem}_vectors.png")
        recs.append(rec)
        print("wrote", stem, flush=True)
    plot_summary(videos, recs, args.out / "summary.png")
    print("wrote summary.png to", args.out)


if __name__ == "__main__":
    main()
