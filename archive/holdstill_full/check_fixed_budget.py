"""Motion consistency vs pixel similarity at a fixed token budget (tc32, relaxed, codec geometry; dev videos).

Arms (match_budget.py): both = B5-0 (agg_b50_f), pixel = motion check off with max_photometric_mae bisected to the same
budget, motion = pixel checks off with max_motion_residual bisected. For each arm: tokens, overlap of dropped patches
with the other arms, why B5-0 keeps the patches only this arm drops, and the other family's measurement on them.
Writes results/redundancy/_checks/fixed_budget.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parent
CHECKS = REPO / "results" / "redundancy" / "_checks"
KEY = "tc32_relaxed"
REASONS = ("not_seen", "mixed_sources", "looks_different", "local_change", "color_change", "brightness_change",
           "detail_lost", "motion_unknown", "moved_independently")


def load(tag):
    d = np.load(CHECKS / f"redundancy_{tag}_patches.npz")
    a = {k[len(KEY) + 1:]: d[k] for k in d.files if k.startswith(KEY + "/")}
    rep = json.loads((CHECKS / f"redundancy_{tag}.json").read_text())["report"]["runs"][KEY]["tokens"]
    return a, rep


def main():
    mb = json.loads((CHECKS / "match_budget.json").read_text())
    tags = {"both": "agg_b50_f", "pixel": mb["pixel"]["best"]["tag"], "motion": mb["motion"]["best"]["tag"]}
    runs = {k: load(t) for k, t in tags.items()}
    ref = runs["both"][0]
    for k, (a, _) in runs.items():
        for f in ("video", "frame", "row", "col"):
            if not np.array_equal(a[f], ref[f]):
                raise SystemExit(f"{k}: patch lists differ ({f})")
    drop = {k: a["dropped"].astype(bool) for k, (a, _) in runs.items()}
    out = {"tags": tags, "tokens_dropped_share_of_all": {k: r["dropped_share_of_all"] for k, (_, r) in runs.items()},
           "dropped_patches": {k: int(v.sum()) for k, v in drop.items()}, "overlap": {}}
    for x in drop:
        for y in drop:
            if x < y:
                inter = (drop[x] & drop[y]).sum()
                out["overlap"][f"{x}&{y}"] = {"jaccard": float(inter / (drop[x] | drop[y]).sum()),
                                             f"share_of_{x}": float(inter / drop[x].sum()),
                                             f"share_of_{y}": float(inter / drop[y].sum())}
    # B5-0's (first) failure reason for the patches only one single-family arm drops
    fails = {r: ref[f"fail_{r}"].astype(bool) for r in REASONS if f"fail_{r}" in ref}
    for arm in ("pixel", "motion"):
        only = drop[arm] & ~drop["both"]
        why = {r: float((m & only).sum() / max(only.sum(), 1)) for r, m in fails.items()}
        a = runs[arm][0]
        o = {"n_patches": int(only.sum()), "share_of_arm_drops": float(only.sum() / drop[arm].sum()),
             "why_b50_keeps_them": {k: v for k, v in sorted(why.items(), key=lambda kv: -kv[1]) if v > 0}}
        if arm == "motion":  # how different motion-only drops look (photometric numbers are still measured)
            for k in ("mae", "cell_mae", "chroma_mae", "detail_ratio"):
                v = a[k][drop[arm]]
                v = v[np.isfinite(v)]
                if len(v):
                    o[f"{k}_of_all_its_drops"] = {"median": float(np.median(v)), "p90": float(np.percentile(v, 90))}
            mae = a["mae"][drop[arm]]
            o["its_drops_with_mae_over_12"] = float(np.mean(mae[np.isfinite(mae)] > 12))
            o["its_drops_with_mae_over_7.42"] = float(np.mean(mae[np.isfinite(mae)] > 7.4206))
            o["its_drops_with_detail_ratio_under_0.5"] = float(np.nanmean(a["detail_ratio"][drop[arm]] < 0.5))
        out[f"only_{arm}"] = o
    for arm in ("both", "pixel", "motion"):
        m = runs[arm][0]["mae"][drop[arm]]
        out.setdefault("mae_of_drops_median", {})[arm] = float(np.nanmedian(m))
    (CHECKS / "fixed_budget.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
