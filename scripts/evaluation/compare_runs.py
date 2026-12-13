#!/usr/bin/env python
"""Paired comparison of two runs on the questions both answered (DESIGN.md: compare every method with a paired
bootstrap over videos).

    python scripts/evaluation/compare_runs.py results/<run A> results/<run B> [--ids-file F] [--json OUT]

Reports, for A, B and B - A: the official overall score and per task, mean visual tokens, and a paired bootstrap over
videos (all of a resampled video's questions go together; 1,000 resamples, seed 0, 95% percentile interval) of the
overall difference, also per source dataset. Also counts questions whose score changed.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # hyperparameters.py
import vsibench  # noqa: E402
import hyperparameters as hp  # noqa: E402

ST = hp.STATISTICS


def load(run: Path) -> dict:
    preds, errors = vsibench.read_predictions([run / "predictions.jsonl"])
    if errors:
        sys.exit(f"{run}: {len(errors)} errored questions")
    return preds


def bootstrap(a: list[dict], b: list[dict], n: int, seed: int) -> dict:
    by_video = defaultdict(list)
    for ra, rb in zip(a, b):
        by_video[ra["video_id"]].append((ra, rb))
    videos = sorted(by_video)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        pick = rng.integers(0, len(videos), len(videos))
        qa, qb = [], []
        for i in pick:
            for ra, rb in by_video[videos[i]]:
                qa.append(ra)
                qb.append(rb)
        diffs.append(vsibench.aggregate(qb)["overall"] - vsibench.aggregate(qa)["overall"])
    d = vsibench.aggregate(b)["overall"] - vsibench.aggregate(a)["overall"]
    lo, hi = np.percentile(diffs, list(ST["interval"]))
    return {"diff": round(d, 2), "ci95": [round(float(lo), 2), round(float(hi), 2)], "n_videos": len(videos),
            "n_questions": len(a)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_a", type=Path)
    p.add_argument("run_b", type=Path)
    p.add_argument("--ids-file", help="only these question ids (default: all ids both runs answered)")
    p.add_argument("--resamples", type=int, default=ST["bootstrap_resamples"])
    p.add_argument("--seed", type=int, default=ST["bootstrap_seed"])
    p.add_argument("--json", type=Path, help="also write the result here")
    args = p.parse_args()

    A, B = load(args.run_a), load(args.run_b)
    ids = sorted(set(A) & set(B))
    if args.ids_file:
        keep = {int(x) for x in Path(args.ids_file).read_text().split()}
        ids = [i for i in ids if i in keep]
        missing = keep - set(A) | keep - set(B)
        if missing:
            sys.exit(f"{len(missing)} ids from {args.ids_file} are missing in a run")
    a, b = [A[i] for i in ids], [B[i] for i in ids]

    sa, sb = vsibench.aggregate(a), vsibench.aggregate(b)
    out = {"run_a": args.run_a.name, "run_b": args.run_b.name, "n_questions": len(ids),
           "scores": {t: {"a": round(sa[t], 2), "b": round(sb[t], 2), "b_minus_a": round(sb[t] - sa[t], 2)}
                      for t in sa},
           "mean_visual_tokens": {"a": round(float(np.mean([r["n_visual_tokens"] for r in a])), 1),
                                  "b": round(float(np.mean([r["n_visual_tokens"] for r in b])), 1)},
           "questions_changed": sum(ra["score"] != rb["score"] for ra, rb in zip(a, b)),
           "bootstrap_overall": bootstrap(a, b, args.resamples, args.seed),
           "by_source": {}}
    for src in sorted({r["dataset"] for r in a}):
        idx = [k for k, r in enumerate(a) if r["dataset"] == src]
        out["by_source"][src] = bootstrap([a[k] for k in idx], [b[k] for k in idx], args.resamples, args.seed)
    text = json.dumps(out, indent=1)
    print(text)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text)


if __name__ == "__main__":
    main()
