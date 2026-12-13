"""Motion consistency vs pixel similarity at a fixed token budget (experiment; dev videos only).

Arms (Step 2 only, relaxed chains, codec geometry, B5-0 otherwise):
  both:   B5-0 as is (pixel checks and the motion check)
  pixel:  motion check off (max_motion_residual huge, min_known_steps 0); knob max_photometric_mae
  motion: pixel checks off (all photometric / chroma / local-mean thresholds huge, detail ratio 0); knob
          max_motion_residual
Each knob is bisected until the arm drops the target share of all visual tokens at tc32 (default: B5-0's 3.80%).
Runs check_redundancy.py (tc32, relaxed) per probe; prints and writes results/redundancy/_checks/match_budget.json.
"""
import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CHECKS = REPO / "results" / "redundancy" / "_checks"
B50 = {"max_photometric_mae": 12, "min_detail_ratio": 0.5, "max_motion_residual": 0.3, "max_bad_steps": 0,
       "min_known_steps": 0.5}
OFF = 1e9
ARMS = {
    "pixel": ({**B50, "max_motion_residual": OFF, "min_known_steps": 0.0}, "max_photometric_mae"),
    "motion": ({**B50, "max_photometric_mae": OFF, "max_cell_mae": OFF, "max_chroma_mae": OFF,
                "max_local_mean_difference": OFF, "min_detail_ratio": 0.0}, "max_motion_residual"),
}


def run(tag, sets, review=0, workers=24, tcs="32"):
    args = [sys.executable, str(REPO / "holdstill" / "check_redundancy.py"), "--tag", tag, "--tcs", tcs,
            "--modes", "relaxed", "--review", str(review), "--examples-file", "", "--workers", str(workers)]
    for k, v in sets.items():
        args += ["--set", f"{k}={v}"]
    log = REPO / "logs" / f"redundancy_{tag}.log"
    with open(log, "w") as fh:
        subprocess.run(["nice", "-n", "10", *args], check=True, stdout=fh, stderr=subprocess.STDOUT, cwd=REPO)
    rep = json.loads((CHECKS / f"redundancy_{tag}.json").read_text())["report"]["runs"]
    return rep["tc32_relaxed"]["tokens"]["dropped_share_of_all"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", choices=list(ARMS), required=True)
    p.add_argument("--target", type=float, default=0.03798)
    p.add_argument("--lo", type=float, required=True)
    p.add_argument("--hi", type=float, required=True)
    p.add_argument("--tol", type=float, default=0.0005, help="stop within this share of the target")
    p.add_argument("--probes", type=int, default=6)
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    base, knob = ARMS[a.arm]
    lo, hi, hist = a.lo, a.hi, []
    for _ in range(a.probes):
        x = round(math.sqrt(lo * hi), 4)  # geometric bisection (thresholds act multiplicatively)
        tag = f"e3_{a.arm}_{x:g}"
        share = run(tag, {**base, knob: x}, workers=a.workers)
        hist.append({"tag": tag, knob: x, "dropped_share_of_all": share})
        print(f"{a.arm}: {knob}={x:g} -> {100 * share:.2f}%", flush=True)
        if abs(share - a.target) <= a.tol:
            break
        lo, hi = (x, hi) if share < a.target else (lo, x)
    best = min(hist, key=lambda h: abs(h["dropped_share_of_all"] - a.target))
    out = CHECKS / "match_budget.json"
    d = json.loads(out.read_text()) if out.exists() else {}
    d[a.arm] = {"target": a.target, "knob": knob, "base": base, "probes": hist, "best": best}
    out.write_text(json.dumps(d, indent=2) + "\n")
    print("best", best)


if __name__ == "__main__":
    main()
