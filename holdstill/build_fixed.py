#!/usr/bin/env python
"""Build HoldStill's fixed-budget codec cache entries without the model (CPU only), as the partner's
EpiPEN/tools/homography_build.py does for theirs: Mage's processor is called exactly as in
eval_mage_vl.py (hevc, reader fix on), with HoldStill's demotion (holdstill/fixed.py) inside the build. Each entry is
then checked with the partner's homography_check.py against the plain build of the same video and tc.

Needs HoldStill's exported entries for the same settings (holdstill/export_entries.py [--step2-only]).

    python holdstill/build_fixed.py --videos-file evaluation/splits/heldout_videos.txt --tc 32 16 8 \\
        --num-shards 10 [--step2-only]          # shard from $SLURM_ARRAY_TASK_ID

Writes one line per build to results/holdstill_fixed_builds/<tag>[.shard<i>of<N>].jsonl (appended). Rerunning is
safe: built entries are reused.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for k, v in (("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1"), ("USE_HUB_KERNELS", "NO"),
             ("ONLINE_CODEC_CACHE_DIR", str(REPO / "cache" / "online_codec"))):
    os.environ.setdefault(k, v)
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")  # cv-preinfer
sys.path[:0] = [str(REPO / "holdstill"), str(REPO / "evaluation")]

import codec_logging  # noqa: E402
import config  # noqa: E402
import eval_settings  # noqa: E402
import fixed  # noqa: E402
import vsibench  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos", nargs="+", default=[])
    p.add_argument("--videos-file", type=Path)
    p.add_argument("--tc", type=int, nargs="+", default=[32, 16, 8])
    p.add_argument("--step2-only", action="store_true", help="sweep A without Step 3 (the ablation)")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard", type=int)
    p.add_argument("--no-check", action="store_true")
    p.add_argument("--log-dir", type=Path, default=REPO / "results" / "holdstill_fixed_builds")
    args = p.parse_args()
    names = list(args.videos) + ([ln.strip() for ln in args.videos_file.read_text().splitlines() if ln.strip()]
                                 if args.videos_file else [])
    if not names:
        p.error("no videos")
    shard = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)) if args.shard is None else args.shard
    mine = list(dict.fromkeys(names))[shard::args.num_shards]

    s = fixed.normalize_settings(fixed.settings(config.redundancy(args.step2_only)))
    tag = fixed.settings_tag(s)
    fixed.register(codec_logging)

    from eval_mage_vl import resolve_model_revision
    from transformers import AutoProcessor

    model = eval_settings.EVALUATION["model"]
    revision = resolve_model_revision(model)
    processor = AutoProcessor.from_pretrained(model, trust_remote_code=True, revision=revision)
    log = codec_logging.install(processor, reader_fix=True, homography=s)
    messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "Describe the video."}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    pad_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    codec_logging.homography_tools()
    import homography_check

    sfx = f".shard{shard}of{args.num_shards}" if args.num_shards > 1 else ""
    out = args.log_dir / f"{tag}{sfx}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(mine)} video(s) x tc {args.tc}, {tag} (source {s['source_tag']}), shard {shard}/{args.num_shards}"
          f" -> {out}", flush=True)
    n_err = 0
    for vid in mine:
        dataset, scene = vid.split("/")
        video = str(vsibench.VSIBENCH_DIR / dataset / f"{scene}.mp4")
        for tc in args.tc:
            rec = {"video_id": vid, "tc": tc, "tag": tag, "source_tag": s["source_tag"]}
            t0 = time.time()
            try:
                inputs = processor(text=[text], videos=[video], video_backend="codec",
                                   max_pixels=eval_settings.EVALUATION["max_pixels_codec"],
                                   codec_config={"engine": "hevc", "target_canvas": tc,
                                                 "patch": eval_settings.EVALUATION["patch"]},
                                   return_tensors="pt", padding=True)
                entry = log.last["out_dir"]
                h = json.loads((entry / fixed.JSON_FILE).read_text())
                rec.update(entry=str(entry), built=log.last["built"], wall_sec=round(time.time() - t0, 2),
                           visual_tokens=int((inputs["input_ids"] == pad_id).sum()),
                           source_tc=h["decision"]["source_tc"],
                           counts={k: h["counts"][k] for k in ("demoted_blocks", "baseline_selected_blocks",
                                                                "removed_from_baseline", "replacements",
                                                                "demoted_still_selected")})
                if f"tc{tc}" != rec["source_tc"]:
                    raise RuntimeError(f"matched the exported {rec['source_tc']} entry for a tc{tc} build")
                if not args.no_check:
                    problems = homography_check.check(entry)
                    rec["check"] = "ok" if not problems else problems
                    n_err += bool(problems)
            except Exception as exc:  # noqa: BLE001  report and go on
                n_err += 1
                rec["error"] = f"{type(exc).__name__}: {exc}"
            with out.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps({k: rec.get(k) for k in ("video_id", "tc", "built", "wall_sec", "visual_tokens",
                                                     "counts", "check", "error") if k in rec}), flush=True)
    if n_err:
        sys.exit(f"{n_err} build(s) failed; see {out}")


if __name__ == "__main__":
    main()
