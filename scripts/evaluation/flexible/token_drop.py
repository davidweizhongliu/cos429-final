#!/usr/bin/env python
"""Flexible budget: drop demoted 2x2 blocks before Mage-VL's vision encoder (prototype).

DESIGN.md, Plan "Step 4" (flexible budget) and Journal 2026-12-12 "Flexible budget looked into" (option c).

The model needs no change. Each codec canvas is one image (`image_grid_thw` row [1, h, w]); vision attention runs per
canvas (`_build_cu_seqlens`), RoPE comes from each patch's explicit (frame, row, col), the merger takes 4 consecutive
patches (one aligned 2x2 block from one frame), and the language model uses 1D positions. So a canvas with k kept
tokens is passed as grid row [1, 2, 2k] with only its kept patches: attention windows, the per-image split and the
<|image_pad|> count all follow.

`install(processor, ...)` wraps four helpers of Mage's codec processor module, which the processor's __call__ imports
at call time:

  process_codec_video            remembers the video and codec config of this call
  drop_padding_canvases          after Mage's own padding check: the keep mask per canvas patch (raster order)
  codec_image_processor_outputs  keeps only the kept patches' pixel rows (block order); grid rows [1, 2, 2k];
                                 a canvas with nothing kept is left out
  codec_positions_for_processor  Mage's block-order positions, filtered the same way; the prompt's timestamp runs and
                                 <|image_pad|> counts are then written from them by Mage's own code

Which blocks are dropped: the baseline's (reader-fixed) picks that the method demotes. The demotion comes from the
method's entry of the same video (same entry name under <reader_fix cache>/<folder>/<tag>/, the folder chosen by the
tag's mode, SOURCE_FOLDERS): a demote entry's stored `demoted` (Step 2), an epipen entry's stored `demoted` (Step 2 OR
Step 3; the same file and format), or, for a measure entry, the frozen rule (`homography_demotion.FROZEN_DEMOTE`)
recomputed from its stored D. Keyframe tokens (each group's first frame in the canvases' meta.json) are never
dropped. Before use, every in-between token on the canvases must be a baseline pick in that entry
(`baseline_selected`), else the call fails.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "homography"))  # the method: <repo>/homography/
import homography_demotion as hd  # noqa: E402

MERGE = 2
# Cache subfolder (under <reader_fix cache>/) of each source mode; a tag is "<mode>-<hash>". Step 2's builds live in
# homography/ (homography_settings.CACHE_DIR), EpiPEN's in epipen/ (EpiPEN/epipen_settings.CACHE_DIR).
SOURCE_FOLDERS = {"measure": "homography", "demote": "homography", "epipen": "epipen"}


def source_folder(source_tag: str) -> str:
    mode = source_tag.split("-", 1)[0]
    if mode not in SOURCE_FOLDERS:
        raise ValueError(f"token_drop: unknown source tag {source_tag!r} (mode {mode!r})")
    return SOURCE_FOLDERS[mode]


def raster_to_block(a: np.ndarray, gh: int, gw: int) -> np.ndarray:
    """(gh*gw, ...) raster patch order -> Qwen2VL 2x2 block order (as Mage's convert_positions_to_block_layout)."""
    rest = a.shape[1:]
    return (a.reshape(gh // MERGE, MERGE, gw // MERGE, MERGE, *rest)
            .swapaxes(1, 2).reshape(gh * gw, *rest))


def input_order_positions(z) -> np.ndarray:
    """The (frame, row, col) of every patch the model received, in the model's input order, from a flexible run's
    video .npz (any run, including those uploaded before this helper existed).

    f_kept_positions cannot be reordered directly: it is filtered, so it no longer fills each canvas's grid. Instead:
    take the full raster positions of every canvas (src_patch_position), rebuild the keep mask (a patch is kept
    unless it is in f_dropped_positions), reorder both per canvas into 2x2 block order, then filter."""
    pos = np.asarray(z["src_patch_position"])
    gh, gw = z["patch_scores"].shape[1:]  # every canvas has the frame's patch grid
    n = gh * gw
    if len(pos) % n:
        raise ValueError(f"{len(pos)} positions do not fill canvases of {gh}x{gw}")
    dropped = {tuple(p) for p in np.asarray(z["f_dropped_positions"]).tolist()}
    keep = np.array([tuple(p) not in dropped for p in pos.tolist()])
    if len(pos) - keep.sum() != len(dropped) or keep.sum() != len(z["f_kept_positions"]):
        raise ValueError("kept/dropped positions do not match the canvases")
    out = [raster_to_block(pos[i:i + n], gh, gw)[raster_to_block(keep[i:i + n], gh, gw)]
           for i in range(0, len(pos), n)]
    return np.concatenate(out)


def check_source(entry: Path, info: dict, z, source_tag: str, expected: dict | None):
    """The entry must hold what its folder name promises: recorded settings (JSON and .npz) whose tag is the folder's
    tag, and, if given, exactly the expected settings. Raises otherwise."""
    rec = info.get("settings")
    problems = []
    if rec is None or hd.settings_tag(rec) != source_tag:
        problems.append(f"recorded settings have tag {hd.settings_tag(rec) if rec else None}, folder is {source_tag}")
    if info.get("tag") != source_tag:
        problems.append(f"recorded tag {info.get('tag')!r} is not {source_tag}")
    if "settings" not in z.files or str(z["settings"]) != hd.settings_json(rec or {}):
        problems.append(".npz settings differ from the JSON's")
    if expected is not None and rec != expected:
        problems.append("recorded settings differ from this run's")
    if problems:
        raise RuntimeError(f"token_drop: homography entry {entry}: " + "; ".join(problems))


def demotion_by_frame(entry: Path, source_tag: str, expected: dict | None = None) -> tuple[dict, dict]:
    """frame_id -> (demoted, baseline_selected) block masks from a homography entry, and the decision used. The
    entry's recorded settings are checked first (check_source)."""
    z = np.load(entry / hd.NPZ_FILE)
    import json

    info = json.loads((entry / hd.JSON_FILE).read_text())
    check_source(entry, info, z, source_tag, expected)
    mode = info["settings"]["mode"]
    if mode in ("demote", "epipen"):  # epipen: `demoted` is Step 2 OR Step 3 (EpiPEN/epipen_demotion.py)
        demoted = z["demoted"]
        decision = info["decision"]
    else:  # measure: apply the frozen rule to the stored D, exactly as the demote build does
        s = hd.normalize_settings(hd.FROZEN_DEMOTE)
        eligible, D = z["eligible"], z["D"]
        decision = hd.decide(D[eligible], s)
        demoted = np.zeros_like(eligible)
        if decision["fallback"] is None:
            with np.errstate(invalid="ignore"):
                demoted = eligible & (hd.transform(D, s["transform"]) <= decision["threshold"])
    fids = z["frame_id"].tolist()
    if len(set(fids)) != len(fids):
        raise RuntimeError(f"token_drop: {entry} has a frame in two groups")
    by_frame = {f: (demoted[i], z["baseline_selected"][i]) for i, f in enumerate(fids)}
    return by_frame, {"entry_mode": mode, **{k: decision.get(k) for k in ("fallback", "threshold", "cutoff_grey")}}


class TokenDrop:
    def __init__(self, processor, source_tag: str, patch: int = 16, expected_settings: dict | None = None):
        import importlib

        pkg = type(processor).__module__.rsplit(".", 1)[0]
        self.mod = importlib.import_module(f"{pkg}.codec_video_processing_mage_vl")
        self.source_tag = source_tag  # cache subfolder of the source entries, e.g. demote-08ad25174a, epipen-...
        self.source_folder = source_folder(source_tag)  # homography/ or epipen/
        self.expected_settings = expected_settings  # if given, every source entry must have recorded exactly these
        if expected_settings is not None and hd.settings_tag(expected_settings) != source_tag:
            raise ValueError(f"token_drop: settings tag {hd.settings_tag(expected_settings)} is not {source_tag}")
        self.patch = patch
        self.enabled = True
        self.force_keep_all = False  # plumbing check: go through the drop path but keep every token
        self._call = None
        self.last = None
        m = self.mod
        self._orig = {n: getattr(m, n) for n in ("process_codec_video", "drop_padding_canvases",
                                                 "codec_image_processor_outputs", "codec_positions_for_processor")}
        m.process_codec_video = self._process_codec_video
        m.drop_padding_canvases = self._drop_padding_canvases
        m.codec_image_processor_outputs = self._image_outputs
        m.codec_positions_for_processor = self._positions

    # ---------------------------------------------------------------- wrappers

    def _process_codec_video(self, video_url, cfg):
        payload = self._orig["process_codec_video"](video_url, cfg)
        self._call = {"video": video_url, "out_dir": Path(payload["out_dir"]), "meta": payload["meta"]} \
            if self.enabled else None
        return payload

    def _drop_padding_canvases(self, images, src_positions):
        imgs, pos, dropped = self._orig["drop_padding_canvases"](images, src_positions)
        if self._call is not None and imgs:
            self._call["keep_raster"] = self._keep_mask(pos, len(imgs))
            self._call["positions"] = np.asarray(pos)
        return imgs, pos, dropped

    def _image_outputs(self, image_processor, images, max_pixels):
        data = self._orig["codec_image_processor_outputs"](image_processor, images, max_pixels)
        c = self._call
        if c is None or "keep_raster" not in c:
            return data
        grid = data["image_grid_thw"]
        if not (grid[:, 0] == 1).all():
            raise RuntimeError("token_drop: expected one image per canvas (grid t = 1)")
        keep_block, rows, new_grid = [], [], []
        off = 0
        for ci, (t, gh, gw) in enumerate(grid.tolist()):
            n = t * gh * gw
            kb = raster_to_block(c["keep_raster"][ci].reshape(gh * gw), gh, gw)
            if not (kb.reshape(-1, MERGE * MERGE) == kb.reshape(-1, MERGE * MERGE)[:, :1]).all():
                raise RuntimeError("token_drop: a merge unit is partly kept")
            keep_block.append(kb)
            k = int(kb.sum()) // (MERGE * MERGE)
            if k:
                rows.append(off + np.flatnonzero(kb))
                new_grid.append([1, MERGE, MERGE * k])
            off += n
        import torch

        idx = torch.from_numpy(np.concatenate(rows) if rows else np.zeros(0, np.int64))
        c["keep_block"] = np.concatenate(keep_block)
        c["full_grid"] = grid.clone()
        data["pixel_values"] = data["pixel_values"][idx]
        data["image_grid_thw"] = torch.tensor(new_grid, dtype=grid.dtype)
        n_tok = int(c["keep_block"].size) // 4
        kept = int(c["keep_block"].sum()) // 4
        self.last = {"video": c["video"], "entry": str(c["out_dir"]), "source_tag": self.source_tag,
                     "source_entry": str(c["source_entry"]) if c.get("source_entry") else None,
                     "decision": c.get("decision"),
                     "tokens_before": n_tok, "tokens_after": kept, "tokens_dropped": n_tok - kept,
                     "canvases_before": int(grid.shape[0]), "canvases_after": len(new_grid)}
        # (frame, row, col) of every kept and dropped patch, in the canvases' RASTER order (canvas by canvas, row by
        # row). This is NOT the model's input order: the model gets each canvas's patches in 2x2 block order. Since
        # the lists are filtered, they cannot be reordered directly; input_order_positions() rebuilds the input order
        # from src_patch_position. Kept in this format for the uploaded runs.
        pos = c["positions"].reshape(-1, 3)
        keep_flat = c["keep_raster"].reshape(-1)
        self.last_positions = {"kept": pos[keep_flat], "dropped": pos[~keep_flat]}
        return data

    def _positions(self, src_positions, image_grid_thw, device):
        c = self._call
        if c is None or "keep_block" not in c:
            return self._orig["codec_positions_for_processor"](src_positions, image_grid_thw, device)
        full = self._orig["codec_positions_for_processor"](src_positions, c["full_grid"], device)
        import torch

        keep = torch.from_numpy(c["keep_block"]).to(full.device)
        self._call = None
        return full[keep]

    # ---------------------------------------------------------------- drop rule

    def _keep_mask(self, src_positions: np.ndarray, n_canvas: int) -> np.ndarray:
        c = self._call
        meta = c["meta"]
        gh, gw = (s // self.patch for s in meta["padded_hw"])
        pos = src_positions.reshape(n_canvas, gh, gw, 3)
        keep = np.ones((n_canvas, gh, gw), bool)
        if self.force_keep_all:
            c["decision"] = {"forced": "keep_all"}
            return keep
        entry = c["out_dir"].parent / self.source_folder / self.source_tag / c["out_dir"].name
        if not (entry / hd.NPZ_FILE).exists():
            raise FileNotFoundError(f"token_drop: no {self.source_folder} entry {entry}")
        # The source entry sits beside the plain build (reader-fixed or released); both must use the same reader.
        rf = [json.loads((e / "epipen_build.json").read_text()).get("reader_fix", False)
              if (e / "epipen_build.json").exists() else None for e in (entry, c["out_dir"])]
        if rf[0] is None or rf[0] != rf[1]:
            raise RuntimeError(f"token_drop: {entry} and {c['out_dir']} were built with different readers ({rf})")
        by_frame, decision = demotion_by_frame(entry, self.source_tag, self.expected_settings)
        c["decision"] = decision
        c["source_entry"] = entry
        keyframes = {g["frame_ids"][0] for g in meta["groups"]}
        f, r, col = pos[..., 0], pos[..., 1], pos[..., 2]
        between = (f >= 0) & ~np.isin(f, list(keyframes))
        n_canvas_blocks = int(between.sum()) // (MERGE * MERGE)
        n_baseline = sum(int(base.sum()) for fid, (_, base) in by_frame.items() if fid not in keyframes)
        if n_canvas_blocks != n_baseline:
            raise RuntimeError(f"token_drop: {n_canvas_blocks} in-between blocks on the canvases but {n_baseline} "
                               f"baseline picks in {entry}")
        for ci in range(n_canvas):
            for i in range(gh):
                for j in range(gw):
                    fid = int(f[ci, i, j])
                    if fid < 0 or fid in keyframes:
                        continue
                    if fid not in by_frame:
                        raise RuntimeError(f"token_drop: frame {fid} on the canvases is not in {entry}")
                    dem, base = by_frame[fid]
                    bi, bj = int(r[ci, i, j]) // MERGE, int(col[ci, i, j]) // MERGE
                    if not base[bi, bj]:
                        raise RuntimeError(f"token_drop: block ({fid}, {bi}, {bj}) on the canvases is not a baseline "
                                           f"pick in {entry}")
                    if dem[bi, bj]:
                        keep[ci, i, j] = False
        return keep


def install(processor, source_tag: str, patch: int = 16, expected_settings: dict | None = None) -> TokenDrop:
    return TokenDrop(processor, source_tag, patch, expected_settings)


def measure_tag() -> str:
    return hd.settings_tag(hd.normalize_settings({"mode": "measure"}))


def demote_tag() -> str:
    return hd.settings_tag(hd.normalize_settings(hd.FROZEN_DEMOTE))
