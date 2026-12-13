#!/usr/bin/env python
"""Check a homography (or EpiPEN) build against the plain build of the same video and settings (DESIGN.md, Decisions
2026-12-12, "Step 2, second Codex review": invariants).

The two entries have the same folder name (Mage's cache key ignores our flags): the method's under
<cache>/reader_fix/<method>/<tag>/ with the baseline under <cache>/reader_fix/ (reader-fixed runs), or under
<cache>/<method>/<tag>/ with the baseline under <cache>/ (released-reader runs, 2026-12-13).

Checked: the same reader mode in both builds; same sampled frames, groups (group_specs exact except its float statistics, rtol 1e-5) and keyframes, same canvas count and number of non-padding canvases; the score
dump's frame order and good mask identical, original scores equal up to float rounding between machines (1e-3); the demotion's baseline replay equals the baseline
build's actual selection; keyframes never demoted, scores unchanged outside the demotion mask; measure mode:
identical selection (src_patch_position).

    python scripts/evaluation/homography/homography_check.py cache/online_codec/reader_fix/homography/<tag>/<entry>
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "homography"))  # the method: <repo>/homography/
import homography_demotion as hd  # noqa: E402

SCORE_ATOL = 1e-3  # as baselines/reader_fix.py's dense check
SPEC_RTOL = 1e-5  # float statistics in group_specs (score sums/means): same rounding between machines


def same_specs(a, b) -> bool:
    """group_specs equal: everything exactly, except floats (readiness score sums and means), which differ by float
    rounding between machines (344693.22 vs 344693.19 seen 2026-12-12). Ints, strings, frame lists stay exact."""
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and bool(
            np.isclose(a, b, rtol=SPEC_RTOL, atol=0))
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same_specs(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(same_specs(x, y) for x, y in zip(a, b))
    return a == b


def check(entry: Path) -> list[str]:
    entry = Path(entry)
    # <cache>/reader_fix/<entry> for reader-fixed builds; <cache>/<entry> (Mage as released) for released-reader builds
    base = entry.parents[2] / entry.name
    if not (base / "meta.json").exists():
        return [f"no baseline entry at {base} (build it with --mode none, or the plain evaluation run)"]
    problems = []

    def expect(ok, what):
        if not ok:
            problems.append(what)

    rf = [json.loads((e / "epipen_build.json").read_text()).get("reader_fix", False)
          if (e / "epipen_build.json").exists() else None for e in (entry, base)]
    expect(rf[0] is not None and rf[0] == rf[1], f"reader mode differs from the baseline entry's (reader_fix {rf})")

    mh, mb = (json.loads((e / "meta.json").read_text()) for e in (entry, base))
    expect(mh["sampled_frames"] == mb["sampled_frames"], "sampled frames differ")
    expect(same_specs(mh["group_specs"], mb["group_specs"]), "group specs differ")
    expect([g["frame_ids"] for g in mh["groups"]] == [g["frame_ids"] for g in mb["groups"]],
           "group frames or keyframes differ")
    expect(mh["total_images"] == mb["total_images"], "canvas counts differ")
    sh, sb = (np.load(e / "src_patch_position.npy") for e in (entry, base))
    per_canvas = mh["hb_wb"][0] * mh["hb_wb"][1]
    n_real = lambda s: int((s[:, 0] >= 0).reshape(-1, per_canvas).any(axis=1).sum())  # noqa: E731
    expect(n_real(sh) == n_real(sb), f"non-padding canvases differ ({n_real(sh)} vs {n_real(sb)})")
    expect(int((sh[:, 0] >= 0).sum()) == int((sb[:, 0] >= 0).sum()), "number of selected patches differs")

    dh, db = (dict(np.load(e / "epipen_scores.npz")) for e in (entry, base))
    for k in ("group", "frame_id", "is_keyframe", "good", "group_block_budget"):
        expect(np.array_equal(dh[k], db[k]), f"score dump field {k} differs")
    # Original scores: equal up to float rounding. Builds on different machines differ by a few float32 ulps
    # (up to 2.4e-4 on block scores of up to ~1000; identical on one machine, checked 2026-12-12); the baseline
    # replay below shows whether that ever changes a selection.
    for k in ("patch_scores", "block_scores"):
        if dh[k].shape != db[k].shape:
            problems.append(f"score dump field {k} has another shape")
        else:
            diff = float(np.abs(dh[k] - db[k]).max()) if dh[k].size else 0.0
            expect(diff <= SCORE_ATOL, f"original {k} differ by {diff:.2g} (> {SCORE_ATOL})")

    z = dict(np.load(entry / hd.NPZ_FILE))
    settings = json.loads(str(z["settings"]))
    expect(not z["demoted"][z["is_keyframe"]].any(), "a keyframe block is demoted")
    changed = z["score_used"] != z["score_original"]
    expect(not (changed & ~z["demoted"]).any(), "a score changed outside the demotion mask")
    # The replay of Mage's top-k on the original scores must be the baseline build's actual selection.
    row = {(int(g), int(f)): i for i, (g, f) in enumerate(zip(db["group"], db["frame_id"]))}
    nby, nbx = z["demoted"].shape[1:]
    for i, (g, f) in enumerate(zip(z["group"], z["frame_id"])):
        j = row.get((int(g), int(f)))
        if j is None:
            problems.append(f"frame {f} of group {g} is not in the baseline dump")
            continue
        base_sel = db["selected"][j].reshape(nby, 2, nbx, 2).any(axis=(1, 3))
        if not np.array_equal(base_sel, z["baseline_selected"][i]):
            problems.append(f"baseline replay differs from the baseline build at frame {f}")
            break
    if settings["mode"] == "measure":
        expect(np.array_equal(sh, sb), "measure mode: selection differs from the baseline")
        expect(np.array_equal(z["selected"], z["baseline_selected"]), "measure mode: selected != baseline")
    return problems


def main():
    bad = 0
    for e in sys.argv[1:]:
        problems = check(Path(e))
        print(f"{'OK ' if not problems else 'FAIL'} {e}" + "".join(f"\n     - {p}" for p in problems))
        bad += bool(problems)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
