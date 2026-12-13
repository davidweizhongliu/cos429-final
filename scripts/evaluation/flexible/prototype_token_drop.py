#!/usr/bin/env python
"""Prototype check of token_drop.py on a few development videos (local GPU, no Slurm).

Per video, on the reader-fixed baseline canvases:
  1. plumbing: the drop path with nothing dropped gives the same prompt, pixels, positions and vision embeddings as
     Mage's own path (grid rows [1, 2, 2k] instead of [1, h, w]);
  2. dropping the demoted picks (frozen Step 2 rule, from the measure entries): token, pixel-row and grid counts agree;
  3. embedding shift: cosine similarity of each kept token's vision embedding with and without the drop (kept tokens
     attend to fewer neighbours on their canvas);
  4. vision-encoder time with and without the drop, and the model's raw answers to a few questions (not scored).

Only development videos (holdstill/splits/dev_videos.txt) whose reader-fixed and measure entries exist are used.
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import eval_mage_vl as ev  # noqa: E402
import token_drop  # noqa: E402
import vsibench  # noqa: E402

REPO = ev.REPO


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos", nargs="*", help="dataset/scene names (default: first of each source in the dev split)")
    p.add_argument("--target-canvas", type=int, default=32)
    p.add_argument("--questions-per-video", type=int, default=2)
    p.add_argument("--repeats", type=int, default=3, help="vision-encoder timing repeats")
    p.add_argument("--out", type=Path, default=REPO / "results" / "flexible_prototype")
    a = p.parse_args()
    if os.environ.get("ONLINE_CODEC_CACHE_DIR") != str(REPO / "cache" / "online_codec"):
        sys.exit(f"set ONLINE_CODEC_CACHE_DIR={REPO / 'cache' / 'online_codec'} (as eval_mage_vl.slurm does)")

    E = ev.hp.EVALUATION
    args = argparse.Namespace(model=E["model"], backend="codec", codec_engine=E["codec_engine"],
                              target_canvas=a.target_canvas, patch=E["patch"], max_pixels=E["max_pixels_codec"],
                              reader_fix=True, homography_settings=None, flexible_settings=None,
                              max_new_tokens=E["max_new_tokens"], num_frames=E["num_frames"])
    args.model_revision = ev.resolve_model_revision(args.model)

    dev_ids = REPO / "holdstill" / "splits" / "dev_ids.txt"
    qs = vsibench.load_questions("debiased", ids_file=str(dev_ids))
    by_video = defaultdict(list)
    for q in qs:
        by_video["/".join(ev.video_key(q))].append(q)
    if a.videos:
        videos = a.videos
    else:
        dev = (REPO / "holdstill" / "splits" / "dev_videos.txt").read_text().split()
        videos, seen = [], set()
        for v in dev:
            if v.split("/")[0] not in seen and v in by_video:
                seen.add(v.split("/")[0])
                videos.append(v)

    model = ev.MageVL(args)
    torch = model.torch
    td = token_drop.install(model.processor, token_drop.measure_tag(), patch=args.patch,
                            expected_settings=token_drop.hd.normalize_settings({"mode": "measure"}))
    inner = model.model.model  # MageVLModel

    def embed(inputs):
        with torch.inference_mode():
            e = inner.get_image_features(inputs["pixel_values"], inputs["image_grid_thw"],
                                         patch_positions=inputs["patch_positions"])
        return torch.cat(list(e) if isinstance(e, (list, tuple)) else [e], dim=0).float()

    def time_vision(inputs):
        embed(inputs)  # warm-up
        ts = []
        for _ in range(a.repeats):
            model.sync()
            t0 = time.perf_counter()
            embed(inputs)
            model.sync()
            ts.append(time.perf_counter() - t0)
        return min(ts)

    results = []
    for v in videos:
        q0 = by_video[v][0]
        video = str(vsibench.video_path(q0))
        prompt = vsibench.build_prompt(q0)
        r = {"video": v}

        td.enabled = False
        full = model.prepare(video, prompt)
        td.enabled, td.force_keep_all = True, True
        keep_all = model.prepare(video, prompt)
        td.force_keep_all = False
        drop = model.prepare(video, prompt)
        r["drop"] = dict(td.last)

        # 1. plumbing
        same = {k: bool(torch.equal(full[k], keep_all[k])) for k in ("input_ids", "pixel_values", "patch_positions")}
        e_full, e_keep = embed(full), embed(keep_all)
        same["vision_embeddings"] = bool(torch.equal(e_full, e_keep))
        r["plumbing_identical"] = same

        # 2. counts
        n_full, n_drop = model.count_visual_tokens(full), model.count_visual_tokens(drop)
        rows = drop["pixel_values"].shape[0]
        grid_patches = int(drop["image_grid_thw"].prod(-1).sum())
        r["counts"] = {"visual_tokens_full": n_full, "visual_tokens_drop": n_drop,
                       "expected_drop": r["drop"]["tokens_dropped"],
                       "pixel_rows": rows, "grid_patches": grid_patches,
                       "ok": (n_full - n_drop == r["drop"]["tokens_dropped"] and rows == grid_patches == 4 * n_drop
                              and drop["patch_positions"].shape[0] == rows),
                       "split": model.token_split(drop)}

        # 3. embedding shift of kept tokens
        e_drop = embed(drop)
        kept = torch.from_numpy(td_keep_tokens(full, drop)).to(e_full.device)
        cos = torch.nn.functional.cosine_similarity(e_drop, e_full[kept], dim=-1).cpu()
        q = torch.quantile(cos, torch.tensor([0.0, 0.01, 0.05, 0.5]))
        r["kept_token_cosine"] = {"min": float(q[0]), "p1": float(q[1]), "p5": float(q[2]), "median": float(q[3]),
                                  "mean": float(cos.mean())}
        r["vision_sec"] = {"full": round(time_vision(full), 4), "drop": round(time_vision(drop), 4)}

        # 4. answers (raw, not scored)
        r["answers"] = []
        for q in by_video[v][:a.questions_per_video]:
            pr = vsibench.build_prompt(q)
            td.enabled = False
            ans_full = model.generate(model.prepare(video, pr))
            td.enabled = True
            ans_drop = model.generate(model.prepare(video, pr))
            r["answers"].append({"id": q["id"], "full": ans_full, "drop": ans_drop})
        print(json.dumps(r, indent=1), flush=True)
        results.append(r)

    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / f"prototype_tc{a.target_canvas}.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"wrote {out}")


def td_keep_tokens(full: dict, drop: dict):
    """Indices of the full input's visual tokens that the dropped input keeps, matched by patch position."""
    import numpy as np

    pf = full["patch_positions"].cpu().numpy().reshape(-1, 4, 3)[:, 0]
    pd = drop["patch_positions"].cpu().numpy().reshape(-1, 4, 3)[:, 0]
    index = {tuple(x): i for i, x in enumerate(pf.tolist())}
    if len(index) != len(pf):
        raise RuntimeError("two tokens share a position")
    return np.array([index[tuple(x)] for x in pd.tolist()], np.int64)


if __name__ == "__main__":
    main()
