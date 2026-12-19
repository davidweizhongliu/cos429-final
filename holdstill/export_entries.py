#!/usr/bin/env python
"""Write HoldStill's drop decisions as token-drop entries for Mage-VL's flexible-budget eval (format: entries.py).

For each video and target canvas: run the method (redundancy.run_selection, config.REDUNDANCY: sweep A, Step 2 +
Step 3; --step2-only leaves Step 3 out) on Mage's reader-fixed selection (results/mage_groups/), and write one entry

    <out>/holdstill/<tag>/<codec_cache_entry>/{epipen_homography.npz, epipen_homography.json, epipen_build.json}

where <codec_cache_entry> is the plain reader-fixed build's entry name recorded in the Mage group record. <out> mirrors
<codec cache root>/reader_fix/ on the machine that runs the eval: copy <out>/holdstill/ there unchanged.

Every entry is then checked offline with evaluation/token_drop.py: the canvases' patch positions from the score dump
go through TokenDrop._keep_mask exactly as in the eval, which checks the settings tag, the reader, and that every
in-between block on the canvases is a baseline pick; the blocks it drops must be the blocks HoldStill drops.

Run from the repo root with the mage env:
    python holdstill/export_entries.py --split heldout --workers 24                # sweep A
    python holdstill/export_entries.py --split heldout --workers 24 --step2-only   # its ablation, own tag
    python holdstill/export_entries.py --videos scannet/scene0030_02 --tcs 32      # one video
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one thread per worker (task limit)
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "holdstill"))
import config  # noqa: E402
import entries  # noqa: E402

OUT_ROOT = REPO / "results" / "holdstill_entries"
SPLITS = {s: REPO / "evaluation" / "splits" / f"{s}_videos.txt" for s in ("dev", "heldout")}


def block_any(m: np.ndarray) -> np.ndarray:
    """(..., hb, wb) patch mask -> (..., hb/2, wb/2) block mask."""
    hb, wb = m.shape[-2:]
    return m.reshape(*m.shape[:-2], hb // 2, 2, wb // 2, 2).any((-3, -1))


def video_timing(video: str) -> dict:
    """Per-video preprocessing cost from the caches' own records (shared by the three tcs)."""
    import geometry_encode
    import homography as hg

    dataset, scene = video.split("/")
    out = {}
    try:
        g = json.loads((geometry_encode.out_dir(dataset, scene) / "geometry_info.json").read_text())["timing_sec"]
        out["geometry_encode"] = g
    except (OSError, KeyError, ValueError):
        out["geometry_encode"] = None
    try:
        h = json.loads((hg.out_dir(dataset, scene) / "homography_info.json").read_text())["timing_sec"]
        out["homography_fit"] = h
    except (OSError, KeyError, ValueError):
        out["homography_fit"] = None
    return out


def build_entry(video: str, tc: int, frame_ids: list, kf: np.ndarray, drop: np.ndarray, t_decide: float,
                timing: dict, redundancy: config.RedundancyConfig = config.REDUNDANCY) -> tuple[str, dict, dict]:
    """(entry name, npz arrays, json summary) from one run_selection result (frame_ids, kf, drop)."""
    import redundancy as rd

    run = rd.RUNS[tc]
    j = json.loads((rd.MAGE_GROUPS / run / f"{video}.json").read_text())
    z = np.load(rd.MAGE_GROUPS / run / f"{video}.npz")
    sel = z["selected"].astype(bool)
    fids = [int(f) for f in z["frame_id"]]
    if frame_ids != fids:
        raise RuntimeError(f"{video} tc{tc}: the decisions are not in the dump's frame order")
    hb, wb = sel.shape[1:]
    if (drop & ~sel).any():
        raise RuntimeError(f"{video} tc{tc}: a dropped patch is not a Mage pick")
    demoted, base = block_any(drop), block_any(sel)
    b = drop.reshape(len(drop), hb // 2, 2, wb // 2, 2)
    if not np.array_equal(b.any((2, 4)), b.all((2, 4))):
        raise RuntimeError(f"{video} tc{tc}: a dropped unit is not a whole 2x2 block")
    if demoted[kf].any():
        raise RuntimeError(f"{video} tc{tc}: a keyframe block was dropped")
    s = entries.settings(redundancy)
    n_tok = j["tokens"]["total"]
    n_drop = int(demoted.sum())
    summary = {
        "tag": entries.settings_tag(s), "settings": s,
        "video": video, "target_canvas": tc, "codec_cache_entry": j["codec_cache_entry"],
        "mage_record": f"results/mage_groups/{run}/{video}",
        "decision": {"fallback": None, "threshold": None, "cutoff_grey": None, "method": "holdstill"},
        "counts": {"frames": len(fids), "tokens_total": n_tok,
                   "inbetween_tokens": j["tokens"]["n_inbetween_tokens"],
                   "baseline_selected_blocks": int(base[~kf].sum()), "demoted_blocks": n_drop,
                   "demoted_share_of_tokens": round(n_drop / n_tok, 6) if n_tok else None},
        # cost of producing the decision (token_drop records this file's timing_sec with every eval record);
        # geometry_encode and homography_fit are per video, shared by the three tcs
        "timing_sec": {"decisions": round(t_decide, 3), **timing},
    }
    arrays = {"group": np.asarray(z["group"], np.int16), "frame_id": np.asarray(fids, np.int32),
              "is_keyframe": kf, "demoted": demoted, "baseline_selected": base,
              "settings": np.asarray(entries.settings_json(s))}
    return j["codec_cache_entry"], arrays, summary


def write_entry(out_root: Path, name: str, arrays: dict, summary: dict) -> Path:
    dest = out_root / entries.FOLDER / summary["tag"] / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{name}.", dir=dest.parent))
    np.savez_compressed(tmp / entries.NPZ_FILE, **arrays)
    (tmp / entries.JSON_FILE).write_text(json.dumps(summary, indent=1) + "\n")
    # build_wall_sec: eval_mage_vl.py adds the source entry's cost to every flexible record (decisions, this tc)
    (tmp / entries.BUILD_FILE).write_text(json.dumps({"reader_fix": True, "source": "holdstill/export_entries.py",
                                                      "build_wall_sec": summary["timing_sec"]["decisions"]}) + "\n")
    if dest.exists():
        shutil.rmtree(dest)
    tmp.rename(dest)
    return dest


def write_index(out_root: Path, tag: str, results: list):
    """<out>/holdstill/<tag>/index.json: {"tc32": {video: entry name}, ...}, merged with earlier exports. Mage's entry
    names hash the video's absolute path, so on another machine the eval wrapper finds an entry by (tc, video)."""
    path = out_root / entries.FOLDER / tag / entries.INDEX_FILE
    index = json.loads(path.read_text()) if path.exists() else {}
    for r in results:
        index.setdefault(f"tc{r['tc']}", {})[r["video"]] = Path(r["entry"]).name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index, indent=1, sort_keys=True) + "\n")


def check_entry(entry: Path, video: str, tc: int, expected_drop: int,
                redundancy: config.RedundancyConfig = config.REDUNDANCY) -> dict:
    """Run TokenDrop._keep_mask on the canvases recorded in the score dump. Returns counts."""
    sys.path.insert(0, str(REPO / "evaluation"))
    import redundancy as rd
    import token_drop

    entries.register(token_drop)  # this process only, as the eval wrapper does
    run = rd.RUNS[tc]
    j = json.loads((rd.MAGE_GROUPS / run / f"{video}.json").read_text())
    z = np.load(rd.MAGE_GROUPS / run / f"{video}.npz")
    gh, gw = z["selected"].shape[1:]
    pos = np.asarray(z["src_patch_position"])
    n_canvas = len(pos) // (gh * gw)
    if n_canvas * gh * gw != len(pos) or n_canvas != j["canvases"]["in_input"]:
        raise RuntimeError(f"{video} tc{tc}: canvases do not fill {gh}x{gw} grids")
    tag = entry.parent.name
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)  # stands in for <codec cache root>/reader_fix/: the plain build + our folder beside it
        plain = root / entry.name
        plain.mkdir()
        (plain / entries.BUILD_FILE).write_text(json.dumps({"reader_fix": True}))
        (root / entries.FOLDER / tag).mkdir(parents=True)
        (root / entries.FOLDER / tag / entry.name).symlink_to(entry)
        t = object.__new__(token_drop.TokenDrop)  # no processor: only the drop rule is exercised
        t.source_tag, t.source_folder = tag, token_drop.source_folder(tag)
        t.expected_settings, t.patch = entries.settings(redundancy), rd.MAGE_PATCH
        meta = {"padded_hw": [gh * rd.MAGE_PATCH, gw * rd.MAGE_PATCH],
                "groups": [{"frame_ids": g["frame_ids"]} for g in j["groups"]]}
        t._call = {"video": video, "out_dir": plain, "meta": meta}
        keep = t._keep_mask(pos, n_canvas)
    dropped = int((~keep).sum())
    if dropped % 4 or dropped // 4 != expected_drop:
        raise RuntimeError(f"{video} tc{tc}: token_drop drops {dropped} patches, HoldStill {expected_drop} blocks")
    return {"canvas_tokens": keep.size // 4, "dropped_tokens": dropped // 4}


def run_video(job) -> list:
    video, tcs, out_root, check, step2_only = job
    cfg = config.redundancy(step2_only)
    import cv2

    cv2.setNumThreads(1)
    import geometry_encode
    import homography as hg
    import redundancy as rd

    assert geometry_encode.GEOM_VERSION == entries.GEOMETRY_VERSION, "entries.GEOMETRY_VERSION is stale"
    assert hg.HOMOGRAPHY_VERSION == entries.HOMOGRAPHY_VERSION, "entries.HOMOGRAPHY_VERSION is stale"
    dataset, scene = video.split("/")
    if not hg.is_complete(dataset, scene):
        raise RuntimeError(f"{video}: no valid homography cache (run holdstill/homography.py first)")
    t0 = time.time()
    rec, mv, frames = rd.load_inputs(video, tcs)
    t_load = time.time() - t0
    timing = video_timing(video)
    out = []
    for tc in tcs:
        t1 = time.time()
        decisions = rd.run_selection(video, tc, rec, mv, frames, cfg)  # F is fitted anew for each tc
        t_dec = time.time() - t1 + t_load / len(tcs)  # decode/load shared evenly across the tcs
        name, arrays, summary = build_entry(video, tc, *decisions, t_dec, timing, cfg)
        entry = write_entry(out_root, name, arrays, summary)
        res = {"video": video, "tc": tc, "entry": str(entry), **summary["counts"],
               "decisions_sec": summary["timing_sec"]["decisions"]}
        if check:
            res["check"] = check_entry(entry, video, tc, summary["counts"]["demoted_blocks"], cfg)
        out.append(res)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=tuple(SPLITS), default="dev")
    p.add_argument("--videos", nargs="+", help="these videos (dataset/scene) instead of a split")
    p.add_argument("--tcs", type=int, nargs="+", default=[32, 16, 8])
    p.add_argument("--out", type=Path, default=OUT_ROOT, help="mirrors <codec cache root>/reader_fix/")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--no-check", action="store_true", help="skip the offline token_drop check")
    p.add_argument("--step2-only", action="store_true", help="sweep A without Step 3 (the ablation); own tag")
    args = p.parse_args()
    cfg = config.redundancy(args.step2_only)
    videos = args.videos or SPLITS[args.split].read_text().split()
    jobs = [(v, args.tcs, args.out, not args.no_check, args.step2_only) for v in videos]
    t0 = time.time()
    results, failed = [], []
    if args.workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
            futs = {pool.submit(run_video, j): j[0] for j in jobs}
            for f in as_completed(futs):
                try:
                    results += f.result()
                    print(f"[{len(results) // len(args.tcs)}/{len(jobs)}] {futs[f]}", flush=True)
                except Exception as e:  # noqa: BLE001  report every failure, then exit non-zero
                    failed.append((futs[f], repr(e)))
                    print(f"FAILED {futs[f]}: {e!r}", flush=True)
    else:
        for j in jobs:
            try:
                results += run_video(j)
                print(f"[{len(results) // len(args.tcs)}/{len(jobs)}] {j[0]}", flush=True)
            except Exception as e:  # noqa: BLE001
                failed.append((j[0], repr(e)))
                print(f"FAILED {j[0]}: {e!r}", flush=True)
    tag = entries.tag(cfg)
    report = {"tag": tag, "settings": entries.settings(cfg), "step2_only": args.step2_only,
              "split": None if args.videos else args.split, "tcs": args.tcs, "videos": len(videos), "failed": failed, "wall_sec": round(time.time() - t0, 1),
              "per_tc": {}, "entries": sorted(results, key=lambda r: (r["tc"], r["video"]))}
    for tc in args.tcs:
        rs = [r for r in results if r["tc"] == tc]
        tot, drop = sum(r["tokens_total"] for r in rs), sum(r["demoted_blocks"] for r in rs)
        report["per_tc"][f"tc{tc}"] = {"videos": len(rs), "tokens": tot, "dropped": drop,
                                      "dropped_share": round(drop / tot, 5) if tot else None,
                                      "checked": sum("check" in r for r in rs)}
        print(f"tc{tc}: {len(rs)} videos, dropped {drop} / {tot} tokens ({100 * drop / max(tot, 1):.2f}%), "
              f"token_drop check passed on {report['per_tc'][f'tc{tc}']['checked']}")
    write_index(args.out, tag, results)
    name = "_".join(["export", args.split if not args.videos else "videos", tag])
    (args.out / f"{name}.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"tag {tag}; {len(failed)} failed; report {args.out / (name + '.json')}; {report['wall_sec']} s")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
