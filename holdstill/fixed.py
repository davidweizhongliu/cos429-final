"""HoldStill at a fixed budget: HoldStill's dropped blocks are demoted inside Mage's hevc build, and Mage's top-k fills
the freed slots with the next blocks by bit cost (the partner's "fixed" budget, same token count as the baseline).

Mechanism: the partner's Step 2 demotion machinery (EpiPEN/homography/homography_demotion.py), unchanged, with one
state class swapped in. `HoldStillDemotion.on_groups` does the partner's step 1 (groups, keyframes, Mage's grid) but, instead
of SIFT geometry and the Otsu cutoff, takes each frame's `demoted` mask from HoldStill's exported flexible entry for
this video and tc (holdstill/export_entries.py; the decisions made on the reader-fixed baseline picks). The partner's
selector (demoted blocks ranked below every other block, Mage's top-k unchanged), final checks, output files and
`homography_check.py` (against the plain build) then run as for their own methods.

Wiring, without changing the shared harness: `register(codec_logging)` makes codec_logging.method_module return this
module for mode "holdstill_fixed", and (in the evaluating process) sends the codec build through
holdstill/fixed_launcher.py, which registers the same in the build subprocess and then runs codec_logging's own main.
Entries: <codec cache root>/reader_fix/holdstill_fixed/<tag>/<plain build's entry name>/ (Mage's canvases with the
demotion, plus epipen_homography.{json,npz} in the partner's format).

The exported entries are read from $HOLDSTILL_ENTRIES (default <repo>/results/holdstill_entries).
"""
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "holdstill"), str(REPO / "evaluation")]
import config  # noqa: E402
import entries  # noqa: E402

MODE = "holdstill_fixed"
VERSION = 1
CACHE_DIR = "holdstill_fixed"  # under <codec cache root>/reader_fix/, next to the partner's homography/ and epipen/
NPZ_FILE = entries.NPZ_FILE  # = homography_settings.NPZ_FILE / JSON_FILE (the partner's tools read these names)
JSON_FILE = entries.JSON_FILE
LAUNCHER = REPO / "holdstill" / "fixed_launcher.py"
ENTRIES_ROOT = Path(os.environ.get("HOLDSTILL_ENTRIES", REPO / "results" / "holdstill_entries"))


def settings(redundancy: config.RedundancyConfig = config.REDUNDANCY) -> dict:
    """The fixed-budget settings: HoldStill's decision settings (whose tag names the exported entries) + the budget."""
    src = entries.settings(redundancy)
    return json.loads(json.dumps({"mode": MODE, "version": VERSION, "budget": "fixed: demoted below every other "
                                  "block, Mage's top-k refills", "source_tag": entries.settings_tag(src),
                                  "source": src}))


def normalize_settings(s: dict) -> dict:
    s = dict(s or {})
    if s.get("mode") != MODE or set(s) != {"mode", "version", "budget", "source_tag", "source"}:
        raise ValueError(f"holdstill fixed: unexpected settings {sorted(s)}")
    if entries.settings_tag(s["source"]) != s["source_tag"]:
        raise ValueError("holdstill fixed: source_tag does not match the source settings")
    return s


def settings_json(s: dict) -> str:
    return entries.settings_json(s)


def settings_tag(s: dict) -> str:
    return entries.settings_tag(s)  # "holdstill_fixed-<hash>"


# ------------------------------------------------------------------------------------------------ build side
def _video_id(video: str) -> str:
    p = Path(video)
    return f"{p.parent.name}/{p.stem}"  # VSI-Bench/<dataset>/<scene>.mp4


def load_decisions(source_tag: str, video: str, frame_ids: set):
    """HoldStill's exported entry for this video whose frames are exactly this build's: {frame_id: (demoted,
    baseline_selected, is_keyframe)} and the entry's path. The tc is recognised by its sampled frames."""
    import numpy as np

    root = ENTRIES_ROOT / entries.FOLDER / source_tag
    index = json.loads((root / entries.INDEX_FILE).read_text())
    vid = _video_id(video)
    found = []
    for tc, by_video in index.items():
        if vid not in by_video:
            continue
        e = root / by_video[vid]
        z = np.load(e / entries.NPZ_FILE)
        if set(int(f) for f in z["frame_id"]) == frame_ids:
            found.append((tc, e, z))
    if len(found) != 1:
        raise RuntimeError(f"holdstill fixed: {len(found)} exported entries of {vid} ({source_tag}) match this "
                           f"build's {len(frame_ids)} frames (run holdstill/export_entries.py with these settings)")
    tc, e, z = found[0]
    info = json.loads((e / entries.JSON_FILE).read_text())
    if info["tag"] != source_tag:
        raise RuntimeError(f"holdstill fixed: {e} has tag {info['tag']}, not {source_tag}")
    by_fid = {int(f): (z["demoted"][i].astype(bool), z["baseline_selected"][i].astype(bool), bool(z["is_keyframe"][i]))
              for i, f in enumerate(z["frame_id"])}
    return by_fid, e, tc


def _state_class():
    import codec_logging

    hd = codec_logging.homography_module()
    import homography_frames as frames_step
    import homography_geometry as geometry
    import homography_selection as selection
    import numpy as np

    class HoldStillDemotion(hd.Demotion):
        """The partner's Demotion with step 1 kept and steps 2-4 replaced by HoldStill's stored decisions."""

        def on_groups(self, frame_ids, specs, probe_video):
            import time

            if self.rows is not None:
                raise RuntimeError("holdstill fixed: groups were built twice in one build")
            if self.frames is None:
                raise RuntimeError("holdstill fixed: groups were built before the frames were prepared")
            t_start = time.perf_counter()
            from codec_selector.codec_patch_gop.frame_utils import frame_is_bad

            frame_ids = [int(x) for x in frame_ids]
            layout = frames_step.grid_layout(self.frames, self.geom, self.patch)
            meta = probe_video(self.video)
            native_hw = (int(meta.height), int(meta.width))
            good_all = [not frame_is_bad(f) for f in self.frames]
            self.groups, rows, processed = frames_step.group_rows(frame_ids, specs, good_all)
            geometry.empty_measurements(rows, layout["blocks_hw"])  # no geometry: fields stay "not measured"
            by_fid, self.source_entry, self.source_tc = load_decisions(
                self.s["source_tag"], self.video, {r["frame_id"] for r in rows})
            for r in rows:
                dem, base, is_key = by_fid[r["frame_id"]]
                if dem.shape != tuple(layout["blocks_hw"]):
                    raise RuntimeError(f"holdstill fixed: entry grid {dem.shape} != Mage's {layout['blocks_hw']}")
                if is_key != r["is_keyframe"]:
                    raise RuntimeError(f"holdstill fixed: frame {r['frame_id']}: keyframe differs from the entry's")
                r["demoted"] = dem.copy()
                r["eligible"] = dem.copy()  # the blocks HoldStill decided on and dropped (no D, no in-view here)
                r["_holdstill_base"] = base
            selection.empty_selection(rows, layout["blocks_hw"])
            self.decision = {"mode": MODE, "fallback": None, "threshold": None, "cutoff_grey": None,
                             "source_tag": self.s["source_tag"], "source_entry": str(self.source_entry),
                             "source_tc": self.source_tc}
            self.rows = rows
            self.row_of = {(r["group"], r["frame_id"]): r for r in rows}
            self.grid = layout["blocks_hw"]
            self.video_info = {"video": self.video, "native_hw": list(native_hw), "grid_hw": list(layout["grid_hw"]),
                               "patch": self.patch, "block_px": layout["block_px"], "blocks_hw": list(self.grid),
                               "n_groups": len(specs), "n_groups_processed": len(processed)}
            self.timing["on_groups_total_sec"] = time.perf_counter() - t_start

        def finish(self, out_dir: str):
            # HoldStill decided on the baseline picks: this build's replay of them must be the entry's, and every
            # demoted block one of them (a keyframe is never demoted; checked again by the partner's check_rows).
            for r in self.rows:
                if r["is_keyframe"]:
                    continue
                if not np.array_equal(r["baseline_selected"], r["_holdstill_base"]):
                    raise RuntimeError(f"holdstill fixed: frame {r['frame_id']}: baseline replay differs from the "
                                       f"picks HoldStill decided on")
                if (r["demoted"] & ~r["baseline_selected"]).any():
                    raise RuntimeError(f"holdstill fixed: frame {r['frame_id']}: a demoted block is not a baseline pick")
            for r in self.rows:
                r.pop("_holdstill_base", None)
            super().finish(out_dir)

    return HoldStillDemotion, hd


def install(P, s: dict, video: str, patch: int):
    state_cls, hd = _state_class()
    return hd.install(P, s, video=video, patch=patch, state_cls=state_cls, normalize=normalize_settings)


def register(codec_logging, launcher: bool = True):
    """codec_logging.method_module returns this module for mode holdstill_fixed; launcher: codec builds run through
    holdstill/fixed_launcher.py (in the evaluating process; the launcher itself registers with launcher=False)."""
    if getattr(codec_logging, "_holdstill_fixed", False):
        return
    original = codec_logging.method_module
    this = sys.modules[__name__]

    def method_module(s):
        return this if (s or {}).get("mode") == MODE else original(s)

    codec_logging.method_module = method_module
    if launcher:
        codec_logging.THIS = str(LAUNCHER)
    codec_logging._holdstill_fixed = True
