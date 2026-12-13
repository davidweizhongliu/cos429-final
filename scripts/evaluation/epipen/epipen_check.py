#!/usr/bin/env python
"""Check an EpiPEN build's own invariants (DESIGN.md, Plan "Step 3"). codec_logging runs it after
homography_check.py, which compares the entry with its reader-fixed baseline as for any Step 2 build.

Checked, from the written files alone: both files carry the same EpiPEN settings; Step 2's `demoted` is
step2_demoted OR step3_demoted; step2_demoted is exactly Step 2's frozen rule recomputed from the stored D and the
video's decision; Step 3 demoted only eligible, non-keyframe blocks that Step 2 left, each searched, with min D at
or below the video's cutoff; no Step 3 demotion when Step 2 fell back; searched frames have a finite F.

    python scripts/evaluation/epipen/epipen_check.py cache/online_codec/reader_fix/epipen/<tag>/<entry>
"""

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "homography"))
sys.path.append(str(REPO / "EpiPEN"))  # at the end: EpiPEN/ also holds the course's generic utils.py
import homography_cutoff as cutoff  # noqa: E402
import epipen_settings as es  # noqa: E402


def check(entry: Path) -> list[str]:
    entry = Path(entry)
    problems = []

    def expect(ok, what):
        if not ok:
            problems.append(what)

    for f in (es.NPZ_FILE, es.JSON_FILE, es.EPI_NPZ_FILE, es.EPI_JSON_FILE):
        if not (entry / f).exists():
            return [f"EpiPEN: {f} missing"]
    z = dict(np.load(entry / es.NPZ_FILE))
    e = dict(np.load(entry / es.EPI_NPZ_FILE))
    s = json.loads(str(z["settings"]))
    expect(s.get("mode") == es.MODE, f"EpiPEN: settings mode is {s.get('mode')!r}")
    expect(str(e["settings"]) == str(z["settings"]), "EpiPEN: the two files carry different settings")
    expect(np.array_equal(e["frame_id"], z["frame_id"]) and np.array_equal(e["group"], z["group"]),
           "EpiPEN: frame order differs between the two files")
    if problems:
        return problems
    s2, s3 = e["step2_demoted"], e["step3_demoted"]
    expect(np.array_equal(z["demoted"], s2 | s3), "EpiPEN: demoted is not step2_demoted OR step3_demoted")

    decision = json.loads((entry / es.JSON_FILE).read_text())["decision"]
    if decision.get("fallback") is None:
        t = decision["threshold"]
        with np.errstate(invalid="ignore"):
            rule2 = z["eligible"] & (cutoff.transform(z["D"], s["transform"]) <= t)
            below = cutoff.transform(e["e_min_d"], s["transform"]) <= t
        expect(np.array_equal(s2, rule2), "EpiPEN: step2_demoted differs from Step 2's rule recomputed")
        expect(not (s3 & ~below).any(), "EpiPEN: a Step 3 demotion has min D above the cutoff")
    else:
        expect(not s2.any() and not s3.any(), "EpiPEN: demotions despite Step 2's fallback")
    expect(not (s3 & ~z["eligible"]).any(), "EpiPEN: Step 3 demoted an ineligible block")
    expect(not (s3 & s2).any(), "EpiPEN: Step 3 demoted a block Step 2 had already demoted")
    expect(not s3[z["is_keyframe"]].any(), "EpiPEN: Step 3 demoted a keyframe block")
    expect(not (s3 & (e["e_n_pos"] == 0)).any(), "EpiPEN: Step 3 demoted a block it did not search")
    ok = e["e_status"] == es.STATUS.index("ok")
    expect(np.isfinite(e["F_grid"][ok]).all(), "EpiPEN: a searched frame has no finite F")
    expect(not s3[~ok].any(), "EpiPEN: Step 3 demotion in a frame it did not search")
    return problems


def main():
    bad = 0
    for p in sys.argv[1:]:
        problems = check(Path(p))
        print(("OK  " if not problems else "BAD ") + p + "".join(f"\n    {x}" for x in problems))
        bad += bool(problems)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
