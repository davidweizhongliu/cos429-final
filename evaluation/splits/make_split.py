"""Split the VSI-Bench debiased videos into development and held-out sets, by video.

Development videos are for looking at, the Step 1b premise check and tuning; held-out videos are only for the final
evaluation (Step 4). A video's questions all go to the same side. The split is random within each source dataset
(arkitscenes, scannet, scannetpp), so each source appears on both sides in proportion, and it is fixed by --seed:
rerunning the script rewrites the same files.

Run from the repo root with the mage env (needs pandas + pyarrow):
    python evaluation/splits/make_split.py

Writes evaluation/splits/:
    dev_videos.txt, heldout_videos.txt   one "<dataset>/<scene_name>" per line, sorted
    dev_ids.txt, heldout_ids.txt         question ids, one per line; pass to eval_mage_vl.py / vsibench.py --ids-file
    split.json                           settings and counts
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--questions", default=str(REPO / "VSI-Bench/test_debiased.parquet"))
    p.add_argument("--dev-fraction", type=float, default=0.2, help="fraction of each source's videos in dev")
    p.add_argument("--seed", type=int, default=429)
    p.add_argument("--out-dir", default=str(REPO / "evaluation/splits"))
    args = p.parse_args()

    q = pd.read_parquet(args.questions)
    q["video"] = q["dataset"] + "/" + q["scene_name"]
    rng = np.random.default_rng(args.seed)

    dev = set()
    per_source = {}
    for dataset in sorted(q["dataset"].unique()):
        videos = sorted(q.loc[q["dataset"] == dataset, "video"].unique())  # sorted: same input order every run
        n_dev = round(args.dev_fraction * len(videos))
        dev.update(rng.choice(videos, size=n_dev, replace=False).tolist())
        per_source[dataset] = {"videos": len(videos), "dev_videos": n_dev, "heldout_videos": len(videos) - n_dev}

    q["split"] = np.where(q["video"].isin(dev), "dev", "heldout")
    assert q.groupby("video")["split"].nunique().max() == 1  # no video on both sides

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in ("dev", "heldout"):
        part = q[q["split"] == split]
        videos = sorted(part["video"].unique())
        ids = sorted(int(i) for i in part["id"])
        (out / f"{split}_videos.txt").write_text("\n".join(videos) + "\n")
        (out / f"{split}_ids.txt").write_text("\n".join(map(str, ids)) + "\n")
        counts[split] = {"videos": len(videos), "questions": len(ids),
                         "questions_by_type": part["question_type"].value_counts().sort_index().to_dict()}
        for dataset in per_source:
            per_source[dataset][f"{split}_questions"] = int((part["dataset"] == dataset).sum())

    summary = {
        "questions_file": str(Path(args.questions).relative_to(REPO)),
        "unit": "video (all of a video's questions on one side)",
        "stratified_by": "dataset",
        "dev_fraction": args.dev_fraction,
        "seed": args.seed,
        "rng": "numpy.random.default_rng(seed).choice per dataset, datasets and videos in sorted order",
        "counts": counts,
        "per_source": per_source,
    }
    (out / "split.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: {s: v for s, v in c.items() if s != "questions_by_type"} for k, c in counts.items()}))
    print(json.dumps(per_source, indent=1))


if __name__ == "__main__":
    main()
