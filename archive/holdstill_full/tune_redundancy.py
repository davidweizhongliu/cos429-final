#!/usr/bin/env python
"""Offline threshold sweep for holdstill/redundancy.py (v2), from a saved check_redundancy.py run (dev only).

Needs a run with --set short_circuit=false, so every metric was computed for every patch that had a candidate source:
    python holdstill/check_redundancy.py --workers 16 --tag v2_all --modes relaxed --set short_circuit=false \
        --review 0 --examples-file ''
    python holdstill/tune_redundancy.py --tag v2_all

Re-applies the photometric and motion conditions to the saved metrics with other thresholds and recounts dropped
blocks (one token each) as a share of ALL visual tokens (keyframes included), in seconds. Approximate (confirm a
chosen setting with an exact re-run of check_redundancy.py, which also gives its review sheets):
  - a drop changes what enters the seen map (dropped blocks are not added), which can change later decisions;
  - the metrics are those of each patch's first candidate source (or of the one that made it redundant), so a
    patch that fails with its first source but would pass with a later one is missed;
  - settings that change the metrics themselves (chain_mode, max_source_age, fallback, min_seen_fraction,
    photometric_max_shift, photometric_mean, max_moving_share, motion_reference, min_mv_coverage) need a re-run.

Swept: max_photometric_mae, max_cell_mae, max_chroma_mae, max_local_mean_difference, min_detail_ratio, max_motion_residual x
max_bad_steps (0-2), min_known_steps: one at a time around the run's setting, plus the grid mae x motion x bad steps.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "holdstill"))
import check_homography as ch  # noqa: E402  (plot style)
import check_redundancy as cr  # noqa: E402

SWEEP = {"max_photometric_mae": [4, 6, 8, 10, 12, 16, 20],
         "max_cell_mae": [8, 12, 16, 20, 24, 32, np.inf],
         "max_chroma_mae": [2, 3, 4, 6, 8, 12, np.inf],
         "max_local_mean_difference": [2, 4, 6, 8, 12, 20],
         "min_detail_ratio": [0.0, 0.5, 0.6, 0.7, 0.8, 0.9],
         "max_motion_residual": [0.05, 0.1, 0.15, 0.2, 0.3, 0.5],
         "max_bad_steps": [0, 1, 2],
         "min_known_steps": [0.5, 0.65, 0.8, 0.9, 1.0]}


class Run:
    def __init__(self, P, total_tokens):
        self.P, self.total = P, total_tokens
        block = (P["video"].astype(np.int64) * 10 ** 12 + P["frame"].astype(np.int64) * 10 ** 4
                 + (P["row"].astype(np.int64) // 2) * 100 + P["col"].astype(np.int64) // 2)
        self.order = np.argsort(block, kind="stable")
        self.starts = np.flatnonzero(np.r_[True, np.diff(block[self.order]) != 0])
        self.has = P["n_candidates"] > 0

    def redundant(self, s):
        P = self.P
        base_level = s["min_detail_level"]
        sc = P["step_scores"]
        b = int(s["max_bad_steps"])
        with np.errstate(invalid="ignore"):
            photo = (P["mae"] <= s["max_photometric_mae"]) & (P["cell_mae"] <= s["max_cell_mae"]) & \
                    (P["chroma_mae"] <= s["max_chroma_mae"]) & \
                    (np.abs(P["mean_resid"]) <= s["max_local_mean_difference"]) & \
                    ((P["detail_cur"] < base_level) | (P["detail_ratio"] >= s["min_detail_ratio"]))
            motion = (P["known_frac"] >= s["min_known_steps"]) & \
                     ((sc[:, b] <= s["max_motion_residual"]) if b < sc.shape[1] else True)
        return self.has & photo & motion

    def evaluate(self, s):
        red = self.redundant(s)
        dropped = int(np.minimum.reduceat(red[self.order].astype(np.int8), self.starts).sum())
        return {"patch_redundant_share": float(red.mean()), "dropped_tokens": dropped,
                "dropped_share_of_all": dropped / max(self.total, 1)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="v2_all", help="the check_redundancy.py run to read (short_circuit=false)")
    args = p.parse_args()
    j = json.loads((cr.OUT / f"redundancy_{args.tag}.json").read_text())
    rep = j["report"]
    mode = rep["modes"][0]
    base_cfg = rep["configs"][mode]
    if base_cfg["short_circuit"]:
        sys.exit("this run used short_circuit=true: metrics after the first failure are missing. Re-run with "
                 "--set short_circuit=false")
    base = {k: base_cfg[k] for k in SWEEP}
    base["min_detail_level"] = base_cfg["min_detail_level"]
    z = np.load(cr.OUT / f"redundancy_{args.tag}_patches.npz")
    out = {"tag": args.tag, "n_videos": rep["n_videos"], "run_config": base_cfg, "runs": {}}
    for key in rep["runs"]:
        P = {f[len(key) + 1:]: z[f] for f in z.files if f.startswith(key + "/")}
        run = Run(P, rep["runs"][key]["tokens"]["visual_tokens"])
        res = {"base": {**base, **run.evaluate(base)}, "one_at_a_time": {}, "grid": []}
        for name, vals in SWEEP.items():
            res["one_at_a_time"][name] = [{name: v, **run.evaluate({**base, name: v})} for v in vals]
        for m, r, b in itertools.product(SWEEP["max_photometric_mae"], SWEEP["max_motion_residual"],
                                         SWEEP["max_bad_steps"]):
            s = {**base, "max_photometric_mae": m, "max_motion_residual": r, "max_bad_steps": b}
            res["grid"].append({"max_photometric_mae": m, "max_motion_residual": r, "max_bad_steps": b,
                                **run.evaluate(s)})
        out["runs"][key] = res
    path = cr.OUT / f"tune_{args.tag}.json"
    path.write_text(json.dumps(out, indent=1, default=lambda x: None if x == np.inf else float(x)))

    # figure: one panel per threshold, tokens freed (share of all) vs the threshold, one line per tc
    plt = ch._mpl()
    names = [n for n in SWEEP if n != "max_bad_steps"]
    fig, ax = plt.subplots(1, len(names), figsize=(3.3 * len(names), 3.6), squeeze=False)
    colors = [ch.C1, ch.C2, ch.C3]
    for a, name in zip(ax[0], names):
        for c, tc in zip(colors, rep["tcs"]):
            key = f"tc{tc}_{mode}"
            rows = out["runs"][key]["one_at_a_time"][name]
            xs = [min(r[name], 1e9) for r in rows]
            fin = [x for x in xs if x < 1e9]
            xs = [x if x < 1e9 else max(fin) * 1.25 for x in xs]
            a.plot(xs, [r["dropped_share_of_all"] for r in rows], marker="o", ms=4, lw=2, color=c, label=f"tc{tc}")
            if name == "max_motion_residual":
                for b, ls in ((1, "--"), (2, ":")):
                    ys = [run_["dropped_share_of_all"] for run_ in out["runs"][key]["grid"]
                          if run_["max_bad_steps"] == b and run_["max_photometric_mae"] == base["max_photometric_mae"]]
                    a.plot(SWEEP[name], ys, ls=ls, lw=1.2, color=c)
        bx = base[name] if base[name] != np.inf else None
        if bx is not None:
            a.axvline(bx, color=ch.INK2, ls="--", lw=0.8)
        a.set_title(name + ("\n(solid: 0 bad steps; dashed 1; dotted 2)" if name == "max_motion_residual" else
                            ("\n(rightmost point: no limit)" if np.inf in SWEEP[name] else "")), fontsize=8.5)
        a.set_ylim(0, None)
        a.tick_params(labelsize=7.5)
    ax[0, 0].set_ylabel("tokens freed (share of all visual tokens)", fontsize=8.5)
    ax[0, 0].legend(fontsize=7.5)
    fig.suptitle(f"Offline sweep, one threshold at a time ({args.tag}, {mode} chains, {rep['n_videos']} dev videos; "
                 f"dashed vertical: the run's setting). Upper bounds on what is safe: check drops by eye.",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(cr.FIG / f"tune_{args.tag}.png", dpi=130)
    plt.close(fig)

    print(f"{'run':14s} {'mae':>4s} {'motion':>6s} {'bad':>3s}  tokens freed (share of all)")
    for key, res in out["runs"].items():
        print(f"{key:14s} base {res['base']['dropped_share_of_all']:.2%}")
        for x in res["grid"]:
            if x["max_photometric_mae"] in (6, 8, 12) and x["max_motion_residual"] in (0.1, 0.2, 0.3):
                print(f"{'':14s} {x['max_photometric_mae']:4.0f} {x['max_motion_residual']:6.2f} {x['max_bad_steps']:3d}"
                      f"  {x['dropped_share_of_all']:.2%}")
    print(f"\nwrote {path} and {cr.FIG / f'tune_{args.tag}.png'}")


if __name__ == "__main__":
    main()
