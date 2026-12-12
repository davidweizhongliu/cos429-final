#!/usr/bin/env python
"""Dump Mage-VL's patch scores (run logging item 4) without changing what Mage selects.

Mage builds each video's canvases in a subprocess: `cv-preinfer` for the hevc engine, the bundled
`neural_codec/dcvc_readiness_gen.py` for dcvc-rt. Both end in a per-group selector (`process_group_topk_2x2` /
`process_group`) that keeps the group's first good frame whole (the keyframe) and fills the remaining canvases with
the top-scoring 2x2 patch blocks of the other frames. Mage computes those scores but does not save them.

Evaluator side (`install`): Mage's codec module gets a `subprocess` stand-in that runs the same command through
this file instead (`python codec_logging.py hevc <cv-preinfer args>` or `... dcvc-rt <generator> <args>`). Nothing
else changes: same interpreter, same arguments, same environment. `process_codec_video` is wrapped so that a cache
entry without both logging files is rebuilt, and the entry used for the last video is remembered for the per-video
record.

Launcher side (`__main__`): wraps the selector, runs Mage's own entry point, then writes `epipen_scores.npz` and
`epipen_build.json` (the subprocess's wall time) into the entry's output folder before Mage renames it into the
cache, so the cache entry and its logging files appear together or not at all. For every sampled frame that reaches the selector,
in group order (keyframe first, after Mage's swap of a bad first frame):

  group, frame_id        int16 / int32
  is_keyframe, good      bool   (bad frames are skipped by the selector)
  patch_scores           float32 (n, hb, wb): the selector's score map averaged per patch
  block_scores           float32 (n, hb/2, wb/2): what the selector ranks (2x2 blocks of patches)
  selected               uint8  (n, hb, wb): the selector's keep mask
  group_block_budget     int32 per group; per_frame_cap_ratio (dcvc-rt only; 0 = plain top-k)
"""

import inspect
import json
import os
import runpy
import socket
import subprocess as _subprocess
import sys
import time
from pathlib import Path

_T_START = time.time()  # launcher start, for the build timing
SCORES_FILE = "epipen_scores.npz"
BUILD_FILE = "epipen_build.json"
DUMP_VERSION = 1
THIS = str(Path(__file__).resolve())


# ============================================================== evaluator side

def is_logged(entry: Path) -> bool:
    """Both logging files exist. They are written inside Mage's temporary build folder, so they are published together
    with the cache entry; an entry without them was built before logging (or outside this code) and is rebuilt."""
    return (entry / SCORES_FILE).exists() and (entry / BUILD_FILE).exists()


class _SubprocessProxy:
    """Stands in for the `subprocess` module inside Mage's codec module; only `run` of the codec commands changes."""

    def __getattr__(self, name):
        return getattr(_subprocess, name)

    @staticmethod
    def run(cmd, *args, **kwargs):
        return _subprocess.run(reroute(cmd), *args, **kwargs)


def reroute(cmd):
    cmd = [str(c) for c in cmd]
    if len(cmd) >= 2 and cmd[1].endswith("dcvc_readiness_gen.py"):
        return [cmd[0], THIS, "dcvc-rt", *cmd[1:]]
    if Path(cmd[0]).name.startswith("cv-preinfer") or cmd[0] == os.environ.get("CV_PREINFER_BIN"):
        return [sys.executable, THIS, "hevc", *cmd[1:]]
    raise RuntimeError(f"codec_logging: unexpected codec command, refusing to run it unlogged: {cmd[:3]}")


class CodecLog:
    """Installed on a loaded processor; remembers the cache entry of the last video prepared."""

    def __init__(self, processor):
        import importlib

        pkg = type(processor).__module__.rsplit(".", 1)[0]
        self.mod = importlib.import_module(f"{pkg}.codec_video_processing_mage_vl")
        self.mod.subprocess = _SubprocessProxy()
        self._original = self.mod.process_codec_video
        self.mod.process_codec_video = self._process_codec_video
        self.last = None  # {"video", "out_dir", "built"}

    def _process_codec_video(self, video_url, cfg):
        cfg.validate()
        out_dir = self.mod._cache_dir_for(video_url, cfg)
        if (out_dir / "meta.json").exists() and not is_logged(out_dir):
            self._remove_unlogged_entry(out_dir, cfg)
        built = not (out_dir / "meta.json").exists()
        payload = self._original(video_url, cfg)
        out_dir = Path(payload["out_dir"])
        if not is_logged(out_dir):
            raise RuntimeError(f"codec cache entry {out_dir} lacks {SCORES_FILE} or {BUILD_FILE}; logging did not run")
        self.last = {"video": video_url, "out_dir": out_dir, "built": built}
        return payload

    def _remove_unlogged_entry(self, out_dir: Path, cfg):
        """An entry from before logging: delete it (under Mage's own lock for that entry) so it is rebuilt."""
        import fcntl
        import shutil

        lock_fd = os.open(str(cfg.cache_root / f".{out_dir.name}.lock"), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            if (out_dir / "meta.json").exists() and not is_logged(out_dir):
                print(f"codec_logging: rebuilding {out_dir.name} (cached without the logging files)", flush=True)
                shutil.rmtree(out_dir)
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)


def install(processor) -> CodecLog:
    return CodecLog(processor)


# ============================================================== launcher side

_GROUPS = []


def _wrap_selector(module, name: str, score_fns, frame_is_bad):
    import numpy as np

    original = getattr(module, name)
    signature = inspect.signature(original)
    score_map_to_patch_scores, patch_scores_to_block_scores = score_fns

    def selector(*args, **kwargs):
        result = original(*args, **kwargs)  # mutates its list arguments in place when it swaps a bad first frame
        a = signature.bind(*args, **kwargs).arguments
        frame_ids = [int(x) for x in a["group_frame_ids"]]
        frames, scores, patch = a["group_frames_bgr"], a["group_scores"], int(a["patch"])
        block_size = int(a.get("block_size", 2))
        good = a.get("good_mask")
        good = list(good) if good is not None else [not frame_is_bad(f) for f in frames]
        patch_scores = np.stack([np.asarray(score_map_to_patch_scores(np.asarray(s, np.float32), patch=patch),
                                            np.float32) for s in scores])
        given = a.get("group_block_scores")
        if given is not None:
            hb, wb = patch_scores.shape[1:]
            block_scores = np.stack([np.asarray(b, np.float32).reshape(hb // block_size, wb // block_size)
                                     for b in given])
        else:
            block_scores = np.stack([np.asarray(patch_scores_to_block_scores(ps), np.float32) for ps in patch_scores])
        meta = result[0]
        if [int(x) for x in meta["frame_ids"]] != frame_ids:
            raise RuntimeError("codec_logging: selector frame order differs from its recorded frame_ids")
        s_full = patch_scores.shape[1] * patch_scores.shape[2]
        _GROUPS.append({
            "group": int(a["group_idx"]), "frame_ids": frame_ids, "good": good,
            "patch_scores": patch_scores, "block_scores": block_scores,
            "selected": np.asarray(result[1], np.uint8),
            "block_budget": max(0, (int(a["images_per_group"]) * s_full - s_full) // (block_size * block_size)),
        })
        return result

    setattr(module, name, selector)


def _write_dump(out_dir: str, engine: str, cap_ratio: float):
    import numpy as np

    if not _GROUPS:
        raise RuntimeError("codec_logging: the selector never ran, nothing to dump")
    rows = {k: [] for k in ("group", "frame_id", "is_keyframe", "good")}
    for g in _GROUPS:
        n = len(g["frame_ids"])
        rows["group"] += [g["group"]] * n
        rows["frame_id"] += g["frame_ids"]
        rows["is_keyframe"] += [True] + [False] * (n - 1)
        rows["good"] += g["good"]
    np.savez_compressed(
        Path(out_dir) / SCORES_FILE,
        group=np.asarray(rows["group"], np.int16), frame_id=np.asarray(rows["frame_id"], np.int32),
        is_keyframe=np.asarray(rows["is_keyframe"], bool), good=np.asarray(rows["good"], bool),
        patch_scores=np.concatenate([g["patch_scores"] for g in _GROUPS]),
        block_scores=np.concatenate([g["block_scores"] for g in _GROUPS]),
        selected=np.concatenate([g["selected"] for g in _GROUPS]),
        group_index=np.asarray([g["group"] for g in _GROUPS], np.int16),
        group_block_budget=np.asarray([g["block_budget"] for g in _GROUPS], np.int32),
        engine=np.asarray(engine), per_frame_cap_ratio=np.asarray(float(cap_ratio), np.float32),
        dump_version=np.asarray(DUMP_VERSION, np.int32),
    )


def _arg(argv, flag):
    return argv[argv.index(flag) + 1]


def _run_hevc(argv):
    """Same as running `cv-preinfer <argv>`, with the selector wrapped."""
    import codec_selector.core.pipeline as P
    from codec_selector.codec_patch_gop.frame_utils import frame_is_bad
    from codec_selector.codec_patch_gop.scoring import patch_scores_to_block_scores, score_map_to_patch_scores
    from codec_video_prep.cli import main as cv_preinfer_main

    _wrap_selector(P, "process_group_topk_2x2", (score_map_to_patch_scores, patch_scores_to_block_scores),
                   frame_is_bad)
    sys.argv = ["cv-preinfer", *argv]
    cv_preinfer_main()
    _write_dump(_arg(argv, "--out_dir"), "hevc", 0.0)
    _write_build_info(_arg(argv, "--out_dir"), "hevc")


def _run_dcvc(generator, argv):
    """Same as running `python <generator> <argv>`, with the selector wrapped before the generator imports it."""
    pkg = os.path.dirname(os.path.abspath(generator))
    codec_tools = os.path.join(pkg, "codec_tools")
    # The generator's pipeline imports the selector as `pipeline.process_video_bitcost_mv_mask_collage` with these
    # folders on sys.path; import it under that same name first so the pipeline picks up the wrapped selector.
    for path in (pkg, codec_tools):
        if path not in sys.path:
            sys.path.insert(0, path)
    import importlib

    M = importlib.import_module("pipeline.process_video_bitcost_mv_mask_collage")
    _wrap_selector(M, "process_group", (M.score_map_to_patch_scores, M.patch_scores_to_block_scores),
                   M.frame_is_bad)
    cap = float(M._dc.get("per_frame_cap_ratio")) if hasattr(M, "_dc") else 0.0
    sys.argv = [generator, *argv]
    sys.path.insert(0, pkg)  # as when the generator is run directly
    runpy.run_path(generator, run_name="__main__")
    _write_dump(_arg(argv, "--out_dir"), "dcvc-rt", cap)
    _write_build_info(_arg(argv, "--out_dir"), "dcvc-rt")


def _write_build_info(out_dir: str, engine: str):
    """Build timing (logging item 8), written into the build folder so Mage publishes it with the cache entry."""
    info = {"build_wall_sec": round(time.time() - _T_START, 3), "engine": engine, "host": socket.gethostname(),
            "built": time.strftime("%Y-%m-%d %H:%M:%S"),
            "note": "wall time of the codec subprocess, from this launcher's start to the end of the score dump"}
    (Path(out_dir) / BUILD_FILE).write_text(json.dumps(info, indent=2) + "\n")


def main():
    here = str(Path(__file__).resolve().parent)
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != here]  # don't let this folder shadow modules
    engine, rest = sys.argv[1], sys.argv[2:]
    if engine == "hevc":
        _run_hevc(rest)
    elif engine == "dcvc-rt":
        _run_dcvc(rest[0], rest[1:])
    else:
        sys.exit(f"codec_logging: unknown engine {engine!r}")


if __name__ == "__main__":
    main()
