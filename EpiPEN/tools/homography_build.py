#!/usr/bin/env python
"""Build Mage-VL codec cache entries without the model (CPU only), so the GPU evaluation jobs don't spend time on it.

Loads only Mage's processor and calls it exactly as eval_mage_vl.py does (hevc engine, reader fix on), so the cache
entry is the one an evaluation run would use. For each build it records the processor's actual visual-token and
canvas counts and, for method builds, the demotion's summary.

Modes: none (plain reader-fixed build, the baseline; the method builds are checked against it), demote (Step 2,
homography demotion), epipen (Step 2 + Step 3). Both methods with the frozen settings of EpiPEN/hyperparameters.yaml.

Videos: dataset/scene names, and/or `--videos-file` (one dataset/scene per line, e.g.
evaluation/splits/heldout_videos.txt). `--num-shards N` (with `--shard i`, default $SLURM_ARRAY_TASK_ID) deals the
videos round-robin over a job array. `--check` runs homography_check.py (and epipen_check.py) on each method entry.

    python EpiPEN/tools/homography_build.py --mode epipen --videos scannet/scene0208_00 --tc 32
    python EpiPEN/tools/homography_build.py --mode demote --videos-file evaluation/splits/heldout_videos.txt \
        --tc 32 16 8 --check --num-shards 30 --shard 0

Writes one line per build to results/homography_builds/<mode or tag>[.shard<i>of<N>].jsonl (appended).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", "/scratch/gpfs/KARTHIKN/dl3533/hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("ONLINE_CODEC_CACHE_DIR", str(REPO / "cache" / "online_codec"))
# cv-preinfer lives next to this interpreter (the conda env's bin/), on PATH only when the env is activated.
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
sys.path.insert(0, str(REPO / "evaluation"))

import codec_logging  # noqa: E402
import vsibench  # noqa: E402
from eval_settings import EVALUATION as E  # noqa: E402

PROMPT = "Describe the video."  # the prompt does not affect the codec build or the visual-token count


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=("none", "demote", "epipen"), required=True)
    p.add_argument("--log-dir", type=Path, default=REPO / "results" / "homography_builds",
                   help="where the per-build jsonl goes (use a scratch folder for tests)")
    p.add_argument("--videos", nargs="+", default=[], help="dataset/scene names")
    p.add_argument("--videos-file", type=Path, help="one dataset/scene per line")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard", type=int)
    p.add_argument("--check", action="store_true", help="check each method entry against its baseline")
    p.add_argument("--tc", type=int, nargs="+", default=[E["target_canvases"][0]], help="target canvas values (Mage's tc)")
    p.add_argument("--model", default=E["model"])
    p.add_argument("--max-pixels", type=int, default=E["max_pixels_codec"])
    p.add_argument("--patch", type=int, default=E["patch"])
    args = p.parse_args()
    args.homography = None
    if args.mode == "epipen":
        ep = codec_logging.epipen_module()
        args.homography = ep.normalize_settings(ep.FROZEN_EPIPEN)
    elif args.mode == "demote":
        hd = codec_logging.homography_module()
        args.homography = hd.normalize_settings(hd.FROZEN_DEMOTE)
    names = list(args.videos)
    if args.videos_file:
        names += [ln.strip() for ln in args.videos_file.read_text().splitlines() if ln.strip()]
    if not names:
        p.error("no videos: give --videos and/or --videos-file")
    videos = list(dict.fromkeys(tuple(v.split("/")) for v in names))
    if args.shard is None:
        args.shard = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    if not 0 <= args.shard < args.num_shards:
        p.error(f"--shard must be in 0..{args.num_shards - 1}")
    args.video_list = videos[args.shard::args.num_shards]
    if args.check and args.homography is None:
        p.error("--check applies to method builds (--mode demote or epipen)")
    return args


def main():
    args = parse_args()
    from eval_mage_vl import resolve_model_revision
    from transformers import AutoProcessor

    revision = resolve_model_revision(args.model)
    pin = {} if Path(args.model).is_dir() else {"revision": revision}
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True, **pin)
    log = codec_logging.install(processor, reader_fix=True, homography=args.homography)
    tok = processor.tokenizer
    pad_id = tok.convert_tokens_to_ids("<|image_pad|>")
    messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": PROMPT}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    name = args.mode if args.homography is None else codec_logging.method_module(args.homography).settings_tag(args.homography)
    shard = f".shard{args.shard}of{args.num_shards}" if args.num_shards > 1 else ""  # one file per shard: no
    out = args.log_dir / f"{name}{shard}.jsonl"                                      # concurrent appends
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(args.video_list)} video(s) x tc {args.tc}, mode {args.mode}, shard {args.shard}/{args.num_shards}"
          f" -> {out}", flush=True)
    if args.check:
        codec_logging.homography_tools()
        import homography_check
    n_err = 0
    for dataset, scene in args.video_list:
        video = str(vsibench.VSIBENCH_DIR / dataset / f"{scene}.mp4")
        for tc in args.tc:
            rec = {"video_id": f"{dataset}/{scene}", "tc": tc, "mode": args.mode, "model_revision": revision}
            t0 = time.time()
            try:
                inputs = processor(text=[text], videos=[video], video_backend="codec", max_pixels=args.max_pixels,
                                   codec_config={"engine": "hevc", "target_canvas": tc, "patch": args.patch},
                                   return_tensors="pt", padding=True)
                entry = log.last["out_dir"]
                meta = json.loads((entry / "meta.json").read_text())
                rec.update(entry=str(entry.relative_to(REPO)) if entry.is_relative_to(REPO) else str(entry),
                           built=log.last["built"], wall_sec=round(time.time() - t0, 2),
                           visual_tokens=int((inputs["input_ids"] == pad_id).sum()),
                           canvases_in_input=int(inputs["video_grid_thw"].shape[0])
                           if "video_grid_thw" in inputs else None,
                           canvases_in_entry=meta.get("total_images"), num_groups=meta.get("num_groups"),
                           build_wall_sec=json.loads((entry / codec_logging.BUILD_FILE).read_text())["build_wall_sec"])
                if args.homography is not None:
                    hd = codec_logging.homography_module()
                    h = json.loads((entry / hd.JSON_FILE).read_text())
                    rec["homography"] = {k: h[k] for k in ("decision", "counts", "timing_sec", "align_diff_max")}
                    if args.mode == "epipen":
                        ep = codec_logging.epipen_module()
                        e = json.loads((entry / ep.EPI_JSON_FILE).read_text())
                        rec["epipolar"] = {k: e[k] for k in ("counts", "search_R_px", "positions_per_block",
                                                             "timing_sec")}
                    if args.check:
                        problems = homography_check.check(entry)
                        if args.mode == "epipen":
                            import epipen_check

                            problems += epipen_check.check(entry)
                        rec["check"] = "ok" if not problems else problems
                        if problems:
                            n_err += 1
            except Exception as exc:
                n_err += 1
                rec["error"] = f"{type(exc).__name__}: {exc}"
            with out.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            brief = {k: rec.get(k) for k in ("video_id", "tc", "built", "wall_sec", "visual_tokens", "num_groups",
                                             "check", "error") if rec.get(k) is not None}
            if "homography" in rec:
                c = rec["homography"]["counts"]
                brief.update({k: c[k] for k in ("eligible_blocks", "demoted_blocks", "removed_from_baseline")})
                brief["status"] = {k: v for k, v in c["status"].items() if v}
            if "epipolar" in rec:
                ce = rec["epipolar"]["counts"]
                brief.update(step3_demoted=ce["step3_demoted"], search_R_px=rec["epipolar"]["search_R_px"],
                             epipolar_sec=rec["epipolar"]["timing_sec"].get("epipolar_sec"))
            print(json.dumps(brief), flush=True)
    if n_err:
        sys.exit(f"{n_err} build(s) failed; see {out}")


if __name__ == "__main__":
    main()
