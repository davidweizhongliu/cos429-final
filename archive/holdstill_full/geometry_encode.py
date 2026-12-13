#!/usr/bin/env python
"""Geometry-only re-encodes of the VSI-Bench videos and their motion vectors (Step 2 preprocessing).

Why: in the original files two thirds of the frames are B-frames, P-frames point ~4 frames back, and FFmpeg does not
export which reference a vector uses, so the vectors can't be chained into frame-to-frame homographies. A copy
re-encoded with one I-frame followed only by P-frames that reference the frame right before them (`-bf 0 -refs 1`)
gives vectors that all mean "displacement from frame t-1". The copy is used only for geometry: Mage keeps reading and
scoring the original files, and nothing here touches them or Mage's bit-cost scoring.

For each video, written to results/geometry/<dataset>/<scene>/ (separate from results/per_video/):

- geometry.mp4         the re-encode (FFMPEG_ARGS below)
- motion_vectors.npz   same layout as results/per_video/.../motion_vectors.npz (built with video_records'
                       own _decode_motion_vectors and _pack_motion_vectors; see that file's docstring)
- validation.npz       per-frame arrays behind the checks (for the plots in plot_geometry.py)
- geometry_info.json   command, versions, sizes, timing and the checks below

Checks (all must pass, else the build is not published and the script exits non-zero):

1. frame_count   same number of decoded frames as the original
2. resolution    same width and height
3. timestamps    every frame's presentation time equals the original frame's at the same index (|diff| < 1 ms)
4. reference     the encode allows exactly what we want: first frame I, all others P; every vector from list 0;
                 SPS allows 1 reference frame and no reordering (has_b_frames 0); decode order = presentation order;
                 x264's own settings string says ref=1, bframes=0. With one reference frame and no reordering, the
                 only frame a P-frame can reference is the one decoded just before it, i.e. t-1.
                 Empirical check on sampled frames: motion-compensating frame t from t-1 with its vectors must beat
                 doing the same from t-2 (if the vectors pointed elsewhere, t-1 would not be the best fit).
5. alignment     geometry frame i matches original frame i (luma PSNR) better than original frames i-1 and i+1,
                 for every frame. Catches an off-by-one or dropped/duplicated frames. Only exception: a neighbour
                 may tie when it is a near-duplicate of original frame i (PSNR between the two originals >= PSNR of
                 the encode), listed in `near_duplicate_ties`.

Run from the repo root with the mage env (`source holdstill/slurm/env.sh`):

    python holdstill/geometry_encode.py --videos arkitscenes/41069025 scannet/scene0030_02
    python holdstill/geometry_encode.py --videos-file holdstill/splits/dev_videos.txt --workers 8
    python holdstill/geometry_encode.py --questions debiased --workers 16          # all 274 debiased videos
"""

import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "evaluation"))

import video_records  # noqa: E402  (the existing extractor; reused, not rewritten)
import vsibench  # noqa: E402

GEOM_ROOT = REPO / "results" / "geometry"
GEOM_VERSION = 1
FFMPEG_ARGS = ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-bf", "0", "-refs", "1", "-g", "100000",
               "-sc_threshold", "0", "-fps_mode", "passthrough", "-an"]
FILES = ("geometry.mp4", "motion_vectors.npz", "validation.npz", "geometry_info.json")
TS_TOL_SEC = 1e-3
MC_SAMPLES = 100  # frames used for the empirical reference check


def out_dir(dataset: str, scene: str, root: Path = GEOM_ROOT) -> Path:
    return root / dataset / scene


def is_complete(path: Path) -> bool:
    if not all((path / f).exists() for f in FILES):
        return False
    try:
        return bool(json.loads((path / "geometry_info.json").read_text())["validation"]["passed"])
    except (ValueError, KeyError):
        return False


# ----------------------------------------------------------------------------------------------------- encoding
def encode(src: Path, dst: Path, threads: int) -> list[str]:
    src, dst = src.resolve(), dst.resolve()
    if dst == src or (REPO / "VSI-Bench").resolve() in dst.parents:
        raise ValueError(f"refusing to write {dst}: would touch the original videos")
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(src), "-map", "0:v:0",
           *FFMPEG_ARGS, "-threads", str(threads), str(dst)]
    subprocess.run(cmd, check=True)
    return cmd


# --------------------------------------------------------------------------------------------------- inspection
def _ffprobe_stream(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json",
                          str(path)], check=True, capture_output=True, text=True).stdout
    return json.loads(out)["streams"][0]


def _sps_ref_info(path: Path) -> dict:
    """max_num_ref_frames from the H.264 SPS in the mp4's avcC (ffprobe 9 no longer reports `refs`)."""
    import av

    with av.open(str(path)) as c:
        extra = bytes(c.streams.video[0].codec_context.extradata or b"")
    if len(extra) < 8 or extra[0] != 1:
        return {"sps_max_num_ref_frames": None, "error": "no avcC extradata"}
    sps_len = int.from_bytes(extra[6:8], "big")
    nal = extra[8:8 + sps_len]
    rbsp = bytearray()  # drop emulation-prevention bytes (00 00 03 -> 00 00)
    zeros = 0
    for b in nal[1:]:
        if zeros >= 2 and b == 3:
            zeros = 0
            continue
        rbsp.append(b)
        zeros = zeros + 1 if b == 0 else 0
    bits = "".join(f"{b:08b}" for b in rbsp)
    pos = 0

    def u(n):
        nonlocal pos
        v = int(bits[pos:pos + n], 2)
        pos += n
        return v

    def ue():
        nonlocal pos
        z = 0
        while bits[pos] == "0":
            z += 1
            pos += 1
        pos += 1  # the 1 that ends the zeros
        suffix = int(bits[pos:pos + z], 2) if z else 0
        pos += z
        return (1 << z) - 1 + suffix

    profile = u(8)
    u(16)  # constraint flags + level
    ue()  # sps id
    if profile in (100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135):
        if ue() == 3:  # chroma_format_idc
            u(1)
        ue(), ue(), u(1)  # bit depths, qpprime_y_zero_transform_bypass
        if u(1):  # seq_scaling_matrix_present: x264 never writes one with default settings
            return {"sps_max_num_ref_frames": None, "error": "scaling matrix present (not parsed)"}
    ue()  # log2_max_frame_num_minus4
    poc_type = ue()
    if poc_type == 0:
        ue()
    elif poc_type == 1:
        return {"sps_max_num_ref_frames": None, "error": "pic_order_cnt_type 1 (not parsed)"}
    return {"sps_max_num_ref_frames": ue(), "sps_profile_idc": profile, "sps_pic_order_cnt_type": poc_type}


def _x264_settings(path: Path) -> dict:
    """x264 writes its full settings as an SEI string near the start of the stream."""
    with open(path, "rb") as f:
        head = f.read(1 << 20)
    m = re.search(rb"x264 - core (\d+).*?options: ([^\x00]*)", head, re.S)
    if not m:
        return {}
    opts = dict(kv.split("=", 1) for kv in m.group(2).decode("ascii", "replace").split() if "=" in kv)
    opts["core"] = m.group(1).decode()
    return opts


def _packet_order(path: Path) -> dict:
    import av

    with av.open(str(path)) as c:
        pk = [(p.pts, p.dts, p.is_keyframe) for p in c.demux(c.streams.video[0]) if p.pts is not None]
    pts = np.array([p[0] for p in pk])
    dts = np.array([p[1] for p in pk])
    return {"n_packets": len(pk), "pts_increasing_in_file_order": bool(np.all(np.diff(pts) > 0)),
            "pts_equals_dts": bool(np.array_equal(pts, dts)), "n_keyframe_packets": int(sum(p[2] for p in pk))}


def _frames(path: Path):
    """Yield (pts seconds, luma uint8) for every frame, presentation order."""
    import av

    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        for fr in c.decode(s):
            yield float(fr.pts * s.time_base), fr.to_ndarray(format="gray")


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return float(10 * np.log10(255.0 ** 2 / mse)) if mse > 0 else 99.0


def _mc_error(cur: np.ndarray, ref: np.ndarray, mv: dict, f: int, use_motion: bool = True) -> float:
    """Mean |cur - ref| over frame f's list-0 blocks, each block taken from ref at its vector (rounded to whole px)."""
    s = slice(mv["frame_offsets"][f], mv["frame_offsets"][f + 1])
    H, W = cur.shape
    err, n = 0.0, 0
    for w, h, x, y, mx, my, sc, src in zip(mv["w"][s], mv["h"][s], mv["dst_x"][s], mv["dst_y"][s],
                                          mv["motion_x"][s], mv["motion_y"][s], mv["motion_scale"][s],
                                          mv["source"][s]):
        if src != -1:
            continue
        x0, y0 = int(x) - int(w) // 2, int(y) - int(h) // 2
        dx, dy = (int(round(mx / sc)), int(round(my / sc))) if use_motion else (0, 0)
        rx, ry = x0 + dx, y0 + dy
        if x0 < 0 or y0 < 0 or x0 + w > W or y0 + h > H or rx < 0 or ry < 0 or rx + w > W or ry + h > H:
            continue
        a = cur[y0:y0 + h, x0:x0 + w].astype(np.int16)
        b = ref[ry:ry + h, rx:rx + w].astype(np.int16)
        err += float(np.abs(a - b).sum())
        n += int(w) * int(h)
    return err / n if n else float("nan")


def validate(src: Path, geom: Path, mv: dict, n_frames_geom: int) -> tuple[dict, dict]:
    """Checks 1-5 (module docstring). Returns (summary dict, per-frame arrays)."""
    so, sg = _ffprobe_stream(src), _ffprobe_stream(geom)
    x264 = _x264_settings(geom)
    sps, sps_orig = _sps_ref_info(geom), _sps_ref_info(src)
    order = _packet_order(geom)
    types = mv["pict_type"].astype(str)

    mc_frames = set(np.linspace(2, n_frames_geom - 1, min(MC_SAMPLES, max(n_frames_geom - 2, 0)))
                    .round().astype(int).tolist())
    from itertools import zip_longest

    pts_o, pts_g, psnr_same, psnr_prev, psnr_next = [], [], [], [], []
    oo_prev, oo_next = [], []  # original frame j vs original j-1 / j+1 (to recognise duplicated source frames)
    mc = []  # (frame, err with ref t-1, err with ref t-2, err with ref t-1 and zero motion)
    o_buf, g_buf = {}, {}  # frame index -> luma, last 3 frames of each video
    n_o = n_g = 0

    def score(j):  # geometry frame j against original frames j-1, j, j+1
        g = g_buf[j]
        psnr_same.append(_psnr(g, o_buf[j]))
        psnr_prev.append(_psnr(g, o_buf[j - 1]) if j - 1 in o_buf else np.nan)
        psnr_next.append(_psnr(g, o_buf[j + 1]) if j + 1 in o_buf else np.nan)
        oo_prev.append(_psnr(o_buf[j], o_buf[j - 1]) if j - 1 in o_buf else np.nan)
        oo_next.append(_psnr(o_buf[j], o_buf[j + 1]) if j + 1 in o_buf else np.nan)

    i = -1
    for i, (o_item, g_item) in enumerate(zip_longest(_frames(src), _frames(geom))):
        if o_item is not None:
            pts_o.append(o_item[0])
            o_buf[i] = o_item[1]
            n_o += 1
        if g_item is not None:
            pts_g.append(g_item[0])
            g_buf[i] = g_item[1]
            n_g += 1
            if i in mc_frames and i - 1 in g_buf and i - 2 in g_buf and i < len(types):
                g = g_item[1]
                mc.append((i, _mc_error(g, g_buf[i - 1], mv, i), _mc_error(g, g_buf[i - 2], mv, i),
                           _mc_error(g, g_buf[i - 1], mv, i, use_motion=False)))
        if i - 1 in g_buf and i - 1 in o_buf:
            score(i - 1)
        o_buf.pop(i - 2, None)
        g_buf.pop(i - 2, None)
    if i in g_buf and i in o_buf:
        score(i)

    pts_o, pts_g = np.array(pts_o), np.array(pts_g)
    psnr_same, psnr_prev, psnr_next, oo_prev, oo_next = map(np.array, (psnr_same, psnr_prev, psnr_next,
                                                                       oo_prev, oo_next))
    mc = np.array(mc, dtype=np.float64).reshape(-1, 4)
    n = min(len(pts_o), len(pts_g))
    ts_diff = pts_g[:n] - pts_o[:n]
    best_is_same = (psnr_same > np.fmax(np.nan_to_num(psnr_prev, nan=-1), np.nan_to_num(psnr_next, nan=-1)))
    # A neighbour may tie only if it is a near-duplicate of original frame i: the two originals are closer to each
    # other than the encode is to the original, so no encode could tell them apart (seen at frame 1 of some ScanNet++
    # videos, whose first two frames differ by ~0.1 grey levels).
    tie_ok = np.ones_like(best_is_same)
    for nb, oo in ((psnr_prev, oo_prev), (psnr_next, oo_next)):
        contested = np.nan_to_num(nb, nan=-1) >= psnr_same
        tie_ok &= ~contested | (np.nan_to_num(oo, nan=-1) >= psnr_same)
    aligned = best_is_same | (~best_is_same & tie_ok)

    checks = {
        "frame_count": {"original": n_o, "geometry": n_g, "geometry_mv_frames": int(len(types)),
                        "ok": n_o == n_g == len(types)},
        "resolution": {"original": [int(so["width"]), int(so["height"])],
                       "geometry": [int(sg["width"]), int(sg["height"])],
                       "pix_fmt": [so.get("pix_fmt"), sg.get("pix_fmt")],
                       "ok": (so["width"], so["height"]) == (sg["width"], sg["height"])},
        "timestamps": {"max_abs_diff_sec": float(np.max(np.abs(ts_diff))) if n else None,
                       "original_time_base": so.get("time_base"), "geometry_time_base": sg.get("time_base"),
                       "ok": n == n_o == n_g and bool(np.all(np.abs(ts_diff) < TS_TOL_SEC))},
        "reference": {
            "pict_types": {t: int((types == t).sum()) for t in ("I", "P", "B")},
            "first_frame": types[0] if len(types) else None,
            "list1_vectors": int((mv["source"] == 1).sum()),
            **sps, "original_sps_max_num_ref_frames": sps_orig.get("sps_max_num_ref_frames"),
            "has_b_frames": int(sg.get("has_b_frames", -1)),
            **order,
            "x264": {k: x264.get(k) for k in ("core", "ref", "bframes", "keyint", "scenecut", "weightp", "crf")},
            "mc_frames": int(len(mc)),
            "mc_err_ref_t1_mean": float(np.nanmean(mc[:, 1])) if len(mc) else None,
            "mc_err_ref_t2_mean": float(np.nanmean(mc[:, 2])) if len(mc) else None,
            "mc_err_t1_zero_motion_mean": float(np.nanmean(mc[:, 3])) if len(mc) else None,
            "mc_t1_beats_t2_fraction": float(np.mean(mc[:, 1] < mc[:, 2])) if len(mc) else None,
        },
        "alignment": {"psnr_same_min": float(np.nanmin(psnr_same)), "psnr_same_mean": float(np.nanmean(psnr_same)),
                      "psnr_neighbour_mean": float(np.nanmean(np.r_[psnr_prev, psnr_next])),
                      "frames_best_matched_by_same_index": int(best_is_same.sum()), "frames": int(len(psnr_same)),
                      "near_duplicate_ties": [int(i) for i in np.flatnonzero(~best_is_same & tie_ok)],
                      "ok": bool(aligned.all()) and len(psnr_same) == n_o},
    }
    r = checks["reference"]
    r["ok"] = (r["first_frame"] == "I" and r["pict_types"]["I"] == 1 and r["pict_types"]["B"] == 0
               and r["list1_vectors"] == 0 and r["sps_max_num_ref_frames"] == 1 and r["has_b_frames"] == 0
               and r["pts_increasing_in_file_order"] and r["n_keyframe_packets"] == 1
               and r["x264"]["ref"] == "1" and r["x264"]["bframes"] == "0"
               and (r["mc_t1_beats_t2_fraction"] is None or r["mc_t1_beats_t2_fraction"] >= 0.95))
    checks["passed"] = all(c["ok"] for c in checks.values() if isinstance(c, dict) and "ok" in c)
    arrays = {"pts_original": pts_o, "pts_geometry": pts_g, "psnr_same": psnr_same, "psnr_prev": psnr_prev,
              "psnr_next": psnr_next, "psnr_original_prev": oo_prev, "psnr_original_next": oo_next, "mc": mc}
    return checks, arrays


# ------------------------------------------------------------------------------------------------------- build
def build(dataset: str, scene: str, root: Path = GEOM_ROOT, threads: int = 0) -> tuple[Path, dict]:
    final = out_dir(dataset, scene, root)
    if is_complete(final):
        return final, json.loads((final / "geometry_info.json").read_text())
    final.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(final.parent / f".{scene}.lock"), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.lockf(fd, fcntl.LOCK_EX)
        if not is_complete(final):
            _build_locked(dataset, scene, final, threads)
    finally:
        os.close(fd)
    return final, json.loads((final / "geometry_info.json").read_text())


def _build_locked(dataset: str, scene: str, final: Path, threads: int):
    import av

    src = vsibench.video_path({"dataset": dataset, "scene_name": scene})
    tmp = Path(tempfile.mkdtemp(dir=final.parent, prefix=f".tmp_{scene}_"))
    try:
        t0 = time.time()
        cmd = encode(src, tmp / "geometry.mp4", threads)
        t_enc = time.time() - t0

        t0 = time.time()
        per_frame, types, info = video_records._decode_motion_vectors(str(tmp / "geometry.mp4"))
        mv = video_records._pack_motion_vectors(per_frame, types, info["width"], info["height"])
        np.savez_compressed(tmp / "motion_vectors.npz", **mv)
        t_mv = time.time() - t0

        t0 = time.time()
        checks, arrays = validate(src, tmp / "geometry.mp4", mv, len(types))
        np.savez_compressed(tmp / "validation.npz", **arrays)
        t_val = time.time() - t0

        orig_mv = video_records.record_dir(dataset, scene) / "motion_vectors.npz"
        sizes = {"original_mp4": src.stat().st_size, "geometry_mp4": (tmp / "geometry.mp4").stat().st_size,
                 "geometry_motion_vectors_npz": (tmp / "motion_vectors.npz").stat().st_size,
                 "validation_npz": (tmp / "validation.npz").stat().st_size,
                 "original_motion_vectors_npz": orig_mv.stat().st_size if orig_mv.exists() else None}
        record = {
            "video_id": f"{dataset}/{scene}", "dataset": dataset, "scene": scene, "source": str(src),
            "geometry_version": GEOM_VERSION, "ffmpeg_cmd": cmd, "stream_info": info,
            "n_frames": len(types), "n_motion_vectors": int(mv["frame_offsets"][-1]),
            "validation": checks, "sizes_bytes": sizes,
            "timing_sec": {"encode": round(t_enc, 2), "motion_vectors": round(t_mv, 2),
                           "validation": round(t_val, 2)},
            "threads": threads, "mv_thread_type": video_records.MV_THREAD_TYPE, "pyav": av.__version__,
            "libavcodec": ".".join(map(str, av.library_versions["libavcodec"])),
            "ffmpeg": subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.split("\n")[0],
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        (tmp / "geometry_info.json").write_text(json.dumps(record, indent=2) + "\n")
        if not checks["passed"]:
            failed = final.parent / f"{scene}.failed"
            shutil.rmtree(failed, ignore_errors=True)
            os.rename(tmp, failed)
            raise RuntimeError(f"{dataset}/{scene}: validation failed, kept in {failed}")
        if final.exists():
            shutil.rmtree(final)
        os.rename(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _build_one(job):
    dataset, scene, root, threads = job
    t0 = time.time()
    try:
        path, rec = build(dataset, scene, root, threads)
    except Exception as exc:  # report and go on with the other videos
        return False, f"{dataset}/{scene}: FAILED {type(exc).__name__}: {exc}"
    v, s, t = rec["validation"], rec["sizes_bytes"], rec["timing_sec"]
    return True, (f"{dataset}/{scene}: {rec['n_frames']} frames, passed={v['passed']}, "
                  f"geometry.mp4 {s['geometry_mp4'] / 1e6:.1f} MB (orig {s['original_mp4'] / 1e6:.1f} MB), "
                  f"encode {t['encode']}s mv {t['motion_vectors']}s val {t['validation']}s, "
                  f"wall {time.time() - t0:.0f}s")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--videos", nargs="+", help="<dataset>/<scene> ...")
    g.add_argument("--videos-file", help="file with one <dataset>/<scene> per line (e.g. holdstill/splits/...)")
    g.add_argument("--questions", help="VSI-Bench config or question file; all its videos")
    p.add_argument("--ids-file", help="with --questions: keep only these question ids")
    p.add_argument("--out-root", type=Path, default=GEOM_ROOT)
    p.add_argument("--workers", type=int, default=1, help="videos processed in parallel")
    p.add_argument("--threads", type=int, default=0,
                   help="FFmpeg encode threads per video (default: CPUs available / workers)")
    args = p.parse_args()

    if args.questions:
        qs = vsibench.load_questions(args.questions, args.ids_file)
        videos = sorted({f"{q['dataset']}/{q['scene_name']}" for q in qs})
    else:
        videos = args.videos or [l.strip() for l in Path(args.videos_file).read_text().split("\n") if l.strip()]
    threads = args.threads or max(1, len(os.sched_getaffinity(0)) // args.workers)
    jobs = [(*v.split("/", 1), args.out_root, threads) for v in videos]
    todo = [j for j in jobs if not is_complete(out_dir(j[0], j[1], j[2]))]
    print(f"{len(jobs)} videos, {len(todo)} to build; {args.workers} worker(s) x {threads} encode threads",
          flush=True)
    t0 = time.time()
    ok_all = True
    if args.workers > 1 and len(todo) > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for n, (ok, line) in enumerate(pool.map(_build_one, todo), 1):
                ok_all &= ok
                print(f"[{n}/{len(todo)}] {line}", flush=True)
    else:
        for n, job in enumerate(todo, 1):
            ok, line = _build_one(job)
            ok_all &= ok
            print(f"[{n}/{len(todo)}] {line}", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)
    if not ok_all:
        sys.exit("some videos failed; see above")


if __name__ == "__main__":
    main()
