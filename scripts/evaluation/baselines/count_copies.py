#!/usr/bin/env python
"""Count the frames Mage's reader copied (the bug behind --reader-fix; see reader_fix.py) in finished runs.

Reads each video's score dump (results/<run>/videos/<dataset>/<scene>.npz) and reports, per run:
  - dense check (the evidence): sampled frames whose block scores do not match their own frame in our full-video
    bit-cost read (results/per_video/.../bitcost_mb.npz), and how many of those are another sampled frame's;
  - within-group heuristic: frames identical to an earlier frame of their group, and the share of in-between patches
    selected from them (what the patch counts in DESIGN.md use). Finds copies but cannot show a frame is correct.
A --reader-fix run should show 0 wrong frames. --no-dense skips the dense check (it loads ~25 MB per video).

    python scripts/evaluation/baselines/count_copies.py results/mage_vl_codec_hevc_tc32_debiased
    python scripts/evaluation/baselines/count_copies.py results/mage_vl_codec_*_debiased --json copies.json
    # ask the reader directly, for the frames one video sampled in a run:
    python scripts/evaluation/baselines/count_copies.py results/mage_vl_codec_hevc_tc32_debiased \\
        --reader-check scannetpp/09c1414f1b
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reader_fix import dense_check, dump_summary, reader_check  # noqa: E402

REPO = Path(__file__).resolve().parents[3]


def run_summary(run: Path, dense: bool) -> dict:
    videos = sorted((run / "videos").glob("*/*.npz"))
    if not videos:
        raise SystemExit(f"{run}: no video score dumps (results/<run>/videos/*/*.npz)")
    settings = json.loads((run / "run.json").read_text())["settings"]
    patch = int(settings.get("patch", 16))
    dense = dense and settings.get("codec_engine") == "hevc"  # DCVC-RT scores are not H.264 bit costs
    per_video = {}
    for path in videos:
        with np.load(path) as dump:
            entry = dump_summary(dump)
            if dense:
                records = Path(json.loads(path.with_suffix(".json").read_text())["per_video_records"])
                with np.load(records / "bitcost_mb.npz") as full:
                    entry.update({f"dense_{k}": v for k, v in dense_check(dump, full["mb_bit_cost"], patch).items()
                                  if k != "frames"})
        per_video[f"{path.parent.name}/{path.stem}"] = entry
    total = {k: sum(v[k] for v in per_video.values()) for k in next(iter(per_video.values()))}
    total.update(videos=len(per_video), videos_with_copies=sum(v["copied_frames"] > 0 for v in per_video.values()))
    if dense:
        total["videos_with_wrong_frames"] = sum(v["dense_wrong"] > 0 for v in per_video.values())
    return {"run": run.name, "dense_checked": dense, "total": total, "per_video": per_video}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path, help="results folders of codec runs")
    p.add_argument("--json", type=Path, help="also write every run's per-video counts here")
    p.add_argument("--no-dense", action="store_true", help="skip the check against the full-video bit-cost read")
    p.add_argument("--reader-check", metavar="DATASET/SCENE",
                   help="read that video's sampled frames (from the first run) with target-only on and off")
    args = p.parse_args()

    summaries = []
    for run in args.runs:
        s = run_summary(run, dense=not args.no_dense)
        t = s["total"]
        summaries.append(s)
        if not s["dense_checked"]:
            print(f"{s['run']}: dense check skipped" + ("" if args.no_dense else " (not an hevc run)"))
        else:
            print(f"{s['run']}: dense check: {t['dense_wrong']}/{t['frames']} sampled frames do not match their own "
                  f"frame ({t['dense_wrong'] / max(1, t['frames']):.1%}), {t['dense_copies_of_other_sampled_frames']}"
                  f" of them another sampled frame's; videos affected {t['videos_with_wrong_frames']}/{t['videos']}")
        print(f"{s['run']}: within-group: {t['copied_frames']}/{t['frames']} sampled frames are copies "
              f"({t['copied_frames'] / max(1, t['frames']):.1%}); in-between patches from copies "
              f"{t['inbetween_patches_from_copies']}/{t['inbetween_patches']} "
              f"({t['inbetween_patches_from_copies'] / max(1, t['inbetween_patches']):.1%}); "
              f"videos with copies {t['videos_with_copies']}/{t['videos']}")
    if args.json:
        args.json.write_text(json.dumps(summaries, indent=1) + "\n")
        print(f"per-video counts: {args.json}")

    if args.reader_check:
        dataset, scene = args.reader_check.split("/")
        record = json.loads((args.runs[0] / "videos" / dataset / f"{scene}.json").read_text())
        with np.load(args.runs[0] / "videos" / dataset / f"{scene}.npz") as dump:
            frame_ids = sorted(int(f) for f in dump["frame_id"])
        video = REPO / "VSI-Bench" / dataset / f"{scene}.mp4"
        print(f"reader check, {args.reader_check} ({len(frame_ids)} frames sampled in {args.runs[0].name}, "
              f"engine {record.get('engine')}):")
        print(json.dumps(reader_check(str(video), frame_ids), indent=2))


if __name__ == "__main__":
    main()
