#!/usr/bin/env python
"""Per-video records that do not depend on the budget: run logging items 1-3 (see DESIGN.md).

For each video, written once and shared by every run, under results/per_video/<dataset>/<scene>/:

- video_info.json      item 1: dataset, resolution, frame rate, frame count, length, codec, B-frame use.
- bitcost_mb.npz       item 2: bit cost of every 16x16 macroblock of every frame, from Mage's own reader
                       (cv_reader_fast, the same numbers Mage scores H.264 by), plus each frame's type (I/P/B).
- motion_vectors.npz   item 3: every motion vector FFmpeg's H.264 decoder exports (flags2=+export_mvs), for every
                       frame, plus a per-macroblock intra map.

Frames are numbered in presentation order, 0..n_frames-1, the same numbering as Mage's frame ids (checked: the
I/P/B sequence from PyAV and from Mage's reader agree on every frame).

motion_vectors.npz layout (one row per exported vector; rows of frame i are frame_offsets[i]:frame_offsets[i+1]):
  source     int8   -1 = reference list 0 (normally a past frame), +1 = list 1 (normally a future frame, B-frames).
                    FFmpeg does not export which frame of the list is referenced (H.264 allows several).
  w, h       uint8  block size in pixels (16x16, 16x8, 8x16, 8x8, ...)
  dst_x, dst_y int16 block centre in the current frame (pixels)
  motion_x, motion_y int16, motion_scale uint16: displacement = motion / motion_scale pixels (quarter-pel for
                    H.264); the matching point in the reference frame is (dst_x + motion_x / motion_scale,
                    dst_y + motion_y / motion_scale).
  intra_mb   bool (n_frames, mb_rows, mb_cols): macroblock has no exported vector, i.e. intra-coded (all of an
             I-frame).
  pict_type  S1 (n_frames,): I, P or B.

The bit-cost grid is stored as Mage's reader returns it; for 640x480 that is 30 x 41 (one column more than 640/16).

Run as a script to precompute the records on CPU before evaluation (the evaluator also creates any that are missing):

    python scripts/evaluation/video_records.py --questions debiased
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import vsibench  # noqa: E402

RECORDS_ROOT = REPO / "results" / "per_video"
RECORDS_VERSION = 1
MV_THREAD_TYPE = "SLICE"
_decode_threads = 0
FILES =("video_info.json", "bitcost_mb.npz", "motion_vectors.npz")


def record_dir(dataset: str, scene: str, root: Path = RECORDS_ROOT) -> Path:
    return root / dataset / scene


def is_complete(path: Path) -> bool:
    return all((path / f).exists() for f in FILES)


def _decode_motion_vectors(video: str):
    """Decode every frame with FFmpeg's motion-vector export. Returns (vectors per frame, frame types, stream info)."""
    import av

    container = av.open(video)
    try:
        stream = container.streams.video[0]
        stream.codec_context.options = {"flags2": "+export_mvs"}
        # Not frame threading: with it the exported vectors change from run to run (3,296,049-3,296,350 vectors for
        # scene0011_00 over five runs). Slice threading and a single thread both give 3,295,988, identical every run.
        stream.thread_type = MV_THREAD_TYPE
        stream.thread_count = _decode_threads  # 0 = FFmpeg's choice; set per worker when building in parallel
        per_frame, types, pts = [], [], []
        for frame in container.decode(stream):
            side = frame.side_data.get("MOTION_VECTORS")
            per_frame.append(side.to_ndarray() if side is not None else None)
            types.append(av.video.frame.PictureType(frame.pict_type).name)
            pts.append(frame.pts)
        cc = stream.codec_context
        info = {
            "codec": cc.name,
            "profile": cc.profile,
            "width": int(cc.width),
            "height": int(cc.height),
            "fps": float(stream.average_rate) if stream.average_rate else None,
            "stream_frame_count": int(stream.frames),
            "stream_has_b_frames": int(cc.has_b_frames),
            "duration_sec": float(stream.duration * stream.time_base) if stream.duration else None,
        }
    finally:
        container.close()
    if any(b <= a for a, b in zip(pts, pts[1:])):
        raise RuntimeError(f"{video}: decoded frames are not in increasing presentation order")
    return per_frame, types, info


def _pack_motion_vectors(per_frame, types, width: int, height: int) -> dict:
    mb_rows, mb_cols = (height + 15) // 16, (width + 15) // 16
    offsets = np.zeros(len(per_frame) + 1, dtype=np.int64)
    intra = np.ones((len(per_frame), mb_rows, mb_cols), dtype=bool)
    chunks = []
    for i, arr in enumerate(per_frame):
        n = 0 if arr is None else len(arr)
        offsets[i + 1] = offsets[i] + n
        if n:
            chunks.append(arr)
            r = np.clip(arr["dst_y"].astype(np.int64) // 16, 0, mb_rows - 1)
            c = np.clip(arr["dst_x"].astype(np.int64) // 16, 0, mb_cols - 1)
            intra[i, r, c] = False
    allv = np.concatenate(chunks) if chunks else None

    def col(name, dtype):
        if allv is None:
            return np.zeros(0, dtype=dtype)
        values = allv[name]
        info = np.iinfo(dtype)
        if values.size and (values.min() < info.min or values.max() > info.max):
            raise OverflowError(f"motion vector field {name} does not fit in {np.dtype(dtype).name}")
        return values.astype(dtype)

    return {
        "frame_offsets": offsets,
        "source": col("source", np.int8),
        "w": col("w", np.uint8),
        "h": col("h", np.uint8),
        "dst_x": col("dst_x", np.int16),
        "dst_y": col("dst_y", np.int16),
        "motion_x": col("motion_x", np.int16),
        "motion_y": col("motion_y", np.int16),
        "motion_scale": col("motion_scale", np.uint16),
        "intra_mb": intra,
        "pict_type": np.array(types, dtype="S1"),
    }


def _fetch_bitcost(video: str, n_frames: int) -> dict:
    from codec_selector.codec_patch_gop.video_processor import cv_reader_fetch_bitcost

    items = cv_reader_fetch_bitcost(video, list(range(n_frames)), bitcost_grid="mb")
    if len(items) != n_frames or any("mb_bit_cost" not in it for it in items):
        raise RuntimeError(f"{video}: Mage's reader returned incomplete bit cost ({len(items)} of {n_frames} frames)")
    if any(int(it["frame_idx"]) != i for i, it in enumerate(items)):
        raise RuntimeError(f"{video}: bit-cost frame numbering does not match decode order")
    mb = np.stack([np.asarray(it["mb_bit_cost"]) for it in items])
    dtype = np.uint16 if mb.min() >= 0 and mb.max() <= np.iinfo(np.uint16).max else np.int32
    return {"mb_bit_cost": mb.astype(dtype), "pict_type": np.array([str(it.get("pict_type", "?"))[:1] for it in items],
                                                                    dtype="S1")}


def build(video: str, dataset: str, scene: str, root: Path = RECORDS_ROOT) -> Path:
    """Write the three records for one video and return the folder.

    Built in a temporary folder and renamed into place, under a per-video lock (POSIX lock: works across nodes on
    GPFS, released if the process dies). Under the lock: a complete folder is kept (another job finished it while we
    waited); an incomplete one (e.g. a file deleted later) is removed and replaced, since a rename cannot replace a
    non-empty folder.
    """
    import fcntl

    final = record_dir(dataset, scene, root)
    if is_complete(final):
        return final
    final.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(final.parent / f".{scene}.lock"), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.lockf(fd, fcntl.LOCK_EX)
        if not is_complete(final):
            _build_locked(video, dataset, scene, final)
    finally:
        os.close(fd)  # closing releases the lock
    return final


def _build_locked(video: str, dataset: str, scene: str, final: Path):
    import av

    tmp = Path(tempfile.mkdtemp(dir=final.parent, prefix=f".tmp_{scene}_"))
    try:
        t0 = time.time()
        per_frame, types, info = _decode_motion_vectors(video)
        mv = _pack_motion_vectors(per_frame, types, info["width"], info["height"])
        t_mv = time.time() - t0
        t0 = time.time()
        bc = _fetch_bitcost(video, len(types))
        t_bc = time.time() - t0
        if bc["pict_type"].tolist() != mv["pict_type"].tolist():
            raise RuntimeError(f"{video}: frame types from Mage's reader and from FFmpeg disagree")
        np.savez_compressed(tmp / "motion_vectors.npz", **mv)
        np.savez_compressed(tmp / "bitcost_mb.npz", **bc)
        counts = {t: int((mv["pict_type"] == t.encode()).sum()) for t in ("I", "P", "B")}
        video_info = {
            "video_id": f"{dataset}/{scene}", "dataset": dataset, "scene": scene, "path": str(video),
            "n_frames": len(types), **info, "pict_type_counts": counts, "uses_b_frames": counts["B"] > 0,
            "n_motion_vectors": int(mv["frame_offsets"][-1]),
            "bitcost_grid_hw": list(bc["mb_bit_cost"].shape[1:]), "intra_mb_grid_hw": list(mv["intra_mb"].shape[1:]),
            "timing_sec": {"motion_vectors": round(t_mv, 3), "bitcost": round(t_bc, 3)},
            "records_version": RECORDS_VERSION, "mv_thread_type": MV_THREAD_TYPE, "pyav": av.__version__,
            "libavcodec": ".".join(map(str, av.library_versions["libavcodec"])),
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        (tmp / "video_info.json").write_text(json.dumps(video_info, indent=2) + "\n")
        if final.exists():  # incomplete leftover (we hold the lock and checked it is not complete)
            print(f"video_records: replacing incomplete {final}", flush=True)
            shutil.rmtree(final)
        os.rename(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def ensure(question: dict, root: Path = RECORDS_ROOT) -> Path:
    return build(str(vsibench.video_path(question)), question["dataset"], question["scene_name"], root)


def _build_one(item):
    q, root = item
    t0 = time.time()
    path = ensure(q, root)
    info = json.loads((path / "video_info.json").read_text())
    return f"{q['dataset']}/{q['scene_name']}: {info['n_frames']} frames, {time.time() - t0:.1f}s"


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Accepts eval_mage_vl.py's whole argument list: options other than these are ignored, so a job "
               "script can pass both programs the same arguments.")
    p.add_argument("--questions", default="debiased", help="VSI-Bench config or question file (as eval_mage_vl.py)")
    p.add_argument("--ids-file")
    p.add_argument("--limit", type=int, help="only the videos of the first N questions (as eval_mage_vl.py)")
    p.add_argument("--video-records-dir", type=Path, default=RECORDS_ROOT)
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)),
                   help="videos built in parallel (default: $SLURM_CPUS_PER_TASK, else 1)")
    p.add_argument("--count-missing", action="store_true", help="only print how many videos lack records")
    args, ignored = p.parse_known_args()
    questions = vsibench.load_questions(args.questions, args.ids_file)
    questions.sort(key=lambda q: (q["dataset"], q["scene_name"], q["id"]))  # same order as eval_mage_vl.py
    if args.limit:
        questions = questions[: args.limit]
    videos = {(q["dataset"], q["scene_name"]): q for q in reversed(questions)}
    missing = [q for (d, s), q in sorted(videos.items()) if not is_complete(record_dir(d, s, args.video_records_dir))]
    if args.count_missing:
        print(len(missing))
        return
    print(f"{len(videos)} videos, {len(missing)} without records; {args.workers} worker(s); "
          f"ignored arguments: {' '.join(ignored) or 'none'}", flush=True)
    t0 = time.time()
    jobs = [(q, args.video_records_dir) for q in missing]
    if args.workers > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor

        global _decode_threads
        _decode_threads = max(1, len(os.sched_getaffinity(0)) // args.workers)  # inherited by the forked workers
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for n, line in enumerate(pool.map(_build_one, jobs), 1):
                print(f"[{n}/{len(jobs)}] {line}", flush=True)
    else:
        for n, job in enumerate(jobs, 1):
            print(f"[{n}/{len(jobs)}] {_build_one(job)}", flush=True)
    still = [q for q in missing if not is_complete(record_dir(q["dataset"], q["scene_name"], args.video_records_dir))]
    if still:
        sys.exit(f"{len(still)} videos still have no records")
    print(f"all {len(videos)} videos have records under {args.video_records_dir} ({time.time() - t0:.0f}s)",
          flush=True)


if __name__ == "__main__":
    main()
