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

Reader fix (`install(processor, reader_fix=True)`, eval_mage_vl.py --reader-fix; see baselines/reader_fix.py): the
cv-preinfer command also gets `--disable_target_only`, and entries are built under `<cache root>/reader_fix/`,
because Mage's cache key does not include that flag. The launcher sets the reader's CVR_DISABLE_TARGET_ONLY from the
flag alone (an inherited value is removed), so `reader_fix` in `epipen_build.json` describes the build (missing =
False, from before the option existed); an entry whose value differs from the run's is refused.

Homography demotion (`install(processor, reader_fix=True, homography=settings)`, EpiPEN Step 2; see
<repo>/homography/homography_demotion.py): the launcher gets `--epipen-homography <settings json>` and installs the
demotion inside Mage's pipeline before the score dump wraps the selector (so the dump keeps Mage's original
scores). Entries go under `<cache root>/reader_fix/homography/<mode>-<settings hash>/`; they also need the
demotion's own files, and an entry whose recorded settings differ from the run's is refused. Before an entry is
used (built now or reused), homography/homography_check.py compares it with the reader-fixed entry of the same video
and settings (same frames, groups, keyframes, canvases, original scores; baseline replay = that build's selection);
an entry that fails is refused, so the question errors instead of being answered from it.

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
READER_FIX_FLAG = "--disable_target_only"  # Mage's own cv-preinfer switch; see baselines/reader_fix.py
READER_FIX_ENV = "CVR_DISABLE_TARGET_ONLY"  # what the flag sets for the reader; the launcher sets it from the flag
READER_FIX_CACHE = "reader_fix"  # subfolder of the codec cache root for --reader-fix builds
HOMOGRAPHY_FLAG = "--epipen-homography"  # launcher option (not cv-preinfer's): settings json for the demotion


HOMOGRAPHY_METHOD_DIR = Path(__file__).resolve().parents[2] / "homography"  # the method (repo-root homography/)
HOMOGRAPHY_TOOLS_DIR = Path(__file__).resolve().parent / "homography"  # its evaluation tools (check, build, inspect)
EPIPEN_METHOD_DIR = Path(__file__).resolve().parents[2] / "EpiPEN"  # Step 2 + Step 3 (repo-root EpiPEN/)
EPIPEN_TOOLS_DIR = Path(__file__).resolve().parent / "epipen"  # its evaluation tools (check)


def _on_path(folder: Path):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


def homography_module():
    """<repo>/homography/homography_demotion.py, imported from its folder (names there are prefixed, so nothing
    shadows)."""
    _on_path(HOMOGRAPHY_METHOD_DIR)
    import homography_demotion

    return homography_demotion


def epipen_module():
    """<repo>/EpiPEN/epipen_demotion.py (Step 2 + Step 3). EpiPEN/ goes at the END of sys.path: it also holds the
    course's panorama.py and utils.py, and a generic name like `utils` must never shadow another module."""
    _on_path(HOMOGRAPHY_METHOD_DIR)
    if str(EPIPEN_METHOD_DIR) not in sys.path:
        sys.path.append(str(EPIPEN_METHOD_DIR))
    import epipen_demotion

    return epipen_demotion


def method_module(settings: dict | None):
    """The demotion module for these settings: EpiPEN for mode "epipen", else Step 2 (measure, demote)."""
    return epipen_module() if (settings or {}).get("mode") == "epipen" else homography_module()


def homography_tools():
    """Puts scripts/evaluation/homography/ (homography_check, homography_inspect) and the method on sys.path."""
    homography_module()
    _on_path(HOMOGRAPHY_TOOLS_DIR)


# ============================================================== evaluator side

def is_logged(entry: Path, homography=None) -> bool:
    """Both logging files exist (and the demotion's two, for a homography build). They are written inside Mage's
    temporary build folder, so they are published together with the cache entry; an entry without them was built
    before logging (or outside this code) and is rebuilt."""
    files = [SCORES_FILE, BUILD_FILE]
    if homography:  # settings dict (or True: a Step 2 build)
        hd = method_module(homography if isinstance(homography, dict) else None)
        files += [hd.NPZ_FILE, hd.JSON_FILE]
        if isinstance(homography, dict) and homography.get("mode") == "epipen":
            files += [hd.EPI_NPZ_FILE, hd.EPI_JSON_FILE]
    return all((entry / f).exists() for f in files)


class _SubprocessProxy:
    """Stands in for the `subprocess` module inside Mage's codec module; only `run` of the codec commands changes."""

    def __init__(self, reader_fix: bool, homography: dict | None = None):
        self.reader_fix = reader_fix
        self.homography = homography

    def __getattr__(self, name):
        return getattr(_subprocess, name)

    def run(self, cmd, *args, **kwargs):
        return _subprocess.run(reroute(cmd, self.reader_fix, self.homography), *args, **kwargs)


def reroute(cmd, reader_fix: bool = False, homography: dict | None = None):
    cmd = [str(c) for c in cmd]
    if len(cmd) >= 2 and cmd[1].endswith("dcvc_readiness_gen.py"):
        if reader_fix or homography:
            raise RuntimeError("codec_logging: the reader fix and the homography demotion apply only to hevc")
        return [cmd[0], THIS, "dcvc-rt", *cmd[1:]]
    if Path(cmd[0]).name.startswith("cv-preinfer") or cmd[0] == os.environ.get("CV_PREINFER_BIN"):
        rest = cmd[1:]
        if reader_fix and READER_FIX_FLAG not in rest:
            rest.append(READER_FIX_FLAG)
        extra = [HOMOGRAPHY_FLAG, method_module(homography).settings_json(homography)] if homography else []
        return [sys.executable, THIS, "hevc", *extra, *rest]
    raise RuntimeError(f"codec_logging: unexpected codec command, refusing to run it unlogged: {cmd[:3]}")


def entry_reader_fix(entry: Path) -> bool:
    """Whether a logged cache entry was built with the reader fix (entries from before the option: False)."""
    return bool(json.loads((entry / BUILD_FILE).read_text()).get("reader_fix", False))


def entry_homography(entry: Path) -> dict | None:
    """The homography settings a logged cache entry was built with (None: no demotion)."""
    return json.loads((entry / BUILD_FILE).read_text()).get("homography")


class CodecLog:
    """Installed on a loaded processor; remembers the cache entry of the last video prepared."""

    def __init__(self, processor, reader_fix: bool = False, homography: dict | None = None):
        import importlib

        pkg = type(processor).__module__.rsplit(".", 1)[0]
        self.mod = importlib.import_module(f"{pkg}.codec_video_processing_mage_vl")
        self.reader_fix = bool(reader_fix)
        self.homography = None
        self.cache_subdir = Path(READER_FIX_CACHE) if self.reader_fix else None
        if homography:
            hd = method_module(homography)
            self.homography = hd.normalize_settings(homography)
            # Reader-fixed: <root>/reader_fix/<method>/<tag>/; released reader: <root>/<method>/<tag>/. Either way the
            # baseline entry the check compares with is two levels up (homography_check.py).
            base = Path(READER_FIX_CACHE) if self.reader_fix else Path()
            self.cache_subdir = base / hd.CACHE_DIR / hd.settings_tag(self.homography)
        self.mod.subprocess = _SubprocessProxy(self.reader_fix, self.homography)
        self._checked = set()  # homography entries that passed the baseline check in this process
        self._original = self.mod.process_codec_video
        self.mod.process_codec_video = self._process_codec_video
        self.last = None  # {"video", "out_dir", "built"}

    def _process_codec_video(self, video_url, cfg):
        cfg.validate()
        if self.cache_subdir is not None and not str(cfg.cache_root).endswith(str(self.cache_subdir)):
            # Mage's cache key ignores our flags: keep fixed (and demoted) builds apart from the released ones.
            cfg.cache_root = Path(cfg.cache_root) / self.cache_subdir
        out_dir = self.mod._cache_dir_for(video_url, cfg)
        h = self.homography
        if (out_dir / "meta.json").exists() and not is_logged(out_dir, h):
            self._remove_unlogged_entry(out_dir, cfg)
        built = not (out_dir / "meta.json").exists()
        payload = self._original(video_url, cfg)
        out_dir = Path(payload["out_dir"])
        if not is_logged(out_dir, h):
            raise RuntimeError(f"codec cache entry {out_dir} lacks its logging files; logging did not run")
        if entry_reader_fix(out_dir) != self.reader_fix:
            raise RuntimeError(f"codec cache entry {out_dir} was built with reader_fix={entry_reader_fix(out_dir)}, "
                               f"this run has reader_fix={self.reader_fix}")
        if entry_homography(out_dir) != self.homography:
            raise RuntimeError(f"codec cache entry {out_dir} was built with other homography settings than this run's")
        if self.homography is not None and out_dir not in self._checked:
            homography_tools()
            import homography_check

            problems = homography_check.check(out_dir)
            if self.homography["mode"] == "epipen":
                _on_path(EPIPEN_TOOLS_DIR)
                import epipen_check

                problems += epipen_check.check(out_dir)
            if problems:
                raise RuntimeError(f"codec cache entry {out_dir} fails the check against its baseline entry: "
                                   + "; ".join(problems))
            self._checked.add(out_dir)
        self.last = {"video": video_url, "out_dir": out_dir, "built": built}
        return payload

    def _remove_unlogged_entry(self, out_dir: Path, cfg):
        """An entry from before logging: delete it (under Mage's own lock for that entry) so it is rebuilt."""
        import fcntl
        import shutil

        lock_fd = os.open(str(cfg.cache_root / f".{out_dir.name}.lock"), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            if (out_dir / "meta.json").exists() and not is_logged(out_dir, self.homography):
                print(f"codec_logging: rebuilding {out_dir.name} (cached without the logging files)", flush=True)
                shutil.rmtree(out_dir)
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)


def install(processor, reader_fix: bool = False, homography: dict | None = None) -> CodecLog:
    return CodecLog(processor, reader_fix, homography)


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


def _run_hevc(argv, homography: dict | None = None):
    """Same as running `cv-preinfer <argv>`, with the selector wrapped (and the homography demotion installed)."""
    import codec_selector.core.pipeline as P
    from codec_selector.codec_patch_gop.frame_utils import frame_is_bad
    from codec_selector.codec_patch_gop.scoring import patch_scores_to_block_scores, score_map_to_patch_scores
    from codec_video_prep.cli import main as cv_preinfer_main

    # The reader obeys CVR_DISABLE_TARGET_ONLY, which cv-preinfer sets for the flag but never clears. Set it from the
    # flag alone, so an inherited value can't make a build differ from what its build file records.
    reader_fix = READER_FIX_FLAG in argv
    os.environ.pop(READER_FIX_ENV, None)
    if reader_fix:
        os.environ[READER_FIX_ENV] = "1"
    demotion = None
    if homography is not None:
        hd = method_module(homography)
        homography = hd.normalize_settings(homography)
        # Installed first, so the score dump below wraps the demotion and records Mage's original scores.
        demotion = hd.install(P, homography, video=_arg(argv, "--video"), patch=int(_arg(argv, "--patch")))
    _wrap_selector(P, "process_group_topk_2x2", (score_map_to_patch_scores, patch_scores_to_block_scores),
                   frame_is_bad)
    sys.argv = ["cv-preinfer", *argv]
    cv_preinfer_main()
    _write_dump(_arg(argv, "--out_dir"), "hevc", 0.0)
    if demotion is not None:
        demotion.finish(_arg(argv, "--out_dir"))
    _write_build_info(_arg(argv, "--out_dir"), "hevc", reader_fix=reader_fix, homography=homography)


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


def _write_build_info(out_dir: str, engine: str, reader_fix: bool = False, homography: dict | None = None):
    """Build timing (logging item 8), the reader-fix setting and the homography settings, written into the build
    folder so Mage publishes them with the cache entry."""
    info = {"build_wall_sec": round(time.time() - _T_START, 3), "engine": engine, "reader_fix": bool(reader_fix),
            "homography": homography,
            "host": socket.gethostname(),
            "built": time.strftime("%Y-%m-%d %H:%M:%S"),
            "note": "wall time of the codec subprocess, from this launcher's start to the end of the score dump"}
    (Path(out_dir) / BUILD_FILE).write_text(json.dumps(info, indent=2) + "\n")


def main():
    here = str(Path(__file__).resolve().parent)
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != here]  # don't let this folder shadow modules
    engine, rest = sys.argv[1], sys.argv[2:]
    homography = None
    if rest[:1] == [HOMOGRAPHY_FLAG]:
        homography, rest = json.loads(rest[1]), rest[2:]
        if engine != "hevc":
            sys.exit("codec_logging: the homography demotion applies only to hevc")
        # With or without the reader fix: without it (Mage as released), the method reads Mage's whole sampled list
        # so its frames carry Mage's copies (homography_demotion.on_groups).
    if engine == "hevc":
        _run_hevc(rest, homography)
    elif engine == "dcvc-rt":
        _run_dcvc(rest[0], rest[1:])
    else:
        sys.exit(f"codec_logging: unknown engine {engine!r}")


if __name__ == "__main__":
    main()
