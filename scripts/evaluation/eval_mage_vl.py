#!/usr/bin/env python
"""Evaluate Mage-VL on a list of VSI-Bench questions.

Loads the model once, answers each question with greedy decoding and the official VSI-Bench prompt, and writes one
JSON line per question (prediction, score, visual-token count, timings).

Sharding: --num-shards N splits the videos round-robin into N shards; --shard i (or SLURM_ARRAY_TASK_ID) picks one.
Shards are independent jobs that can run concurrently. Each writes its own file under <out>/shards/.

Rerunning is safe: the same command skips every question already answered (by any shard, under any shard count),
retries questions that errored, and drops a line cut off by a killed job. When the last question of the run is
answered, the shard that finishes it merges all shard files into <out>/predictions.jsonl and <out>/summary.json.
--merge-only reports progress (and merges if complete) without loading the model.

Examples (on a GPU node, from the repo root):

    python scripts/evaluation/eval_mage_vl.py --questions debiased --target-canvas 32
    python scripts/evaluation/eval_mage_vl.py --questions debiased --num-shards 8 --shard 3
    python scripts/evaluation/eval_mage_vl.py --questions debiased --num-shards 8 --merge-only
"""

import argparse
import fcntl
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "Mage" / "mage_vl"))
sys.path.insert(0, str(REPO))  # hyperparameters.py

import codec_logging  # noqa: E402
import video_records  # noqa: E402
import vsibench  # noqa: E402
import hyperparameters as hp  # noqa: E402

# Settings that change what a run produces. A results folder holds one combination; reusing it with different
# values is refused so records from different settings never mix. run_settings() adds a hash of the selected
# questions' content and the resolved model revision, so edited question files or a new model snapshot are caught.
OUTPUT_SETTINGS = ("questions", "ids_file", "limit", "backend", "max_pixels", "max_new_tokens", "model")
# Version of what each run records (DESIGN.md, "Run logging requirements"); part of run.json's settings, so a folder
# started with older records is never continued with newer ones.
LOGGING_VERSION = 1
FRAMES_PROCESSOR_MAX_PIXELS = hp.EVALUATION["max_pixels_frames"]  # Mage-VL preprocessor_config.json (frames path)
E = hp.EVALUATION
CODEC_SETTINGS = ("codec_engine", "target_canvas", "patch")
FRAMES_SETTINGS = ("num_frames",)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--questions", default=E["questions"],
                   help="VSI-Bench config (full, debiased, pruned) or a .jsonl/.parquet question file")
    p.add_argument("--ids-file", help="text file of question ids to keep (one per line)")
    p.add_argument("--limit", type=int, help="only the first N questions (after sorting by video)")
    p.add_argument("--backend", choices=("codec", "frames"), default=E["backend"])
    p.add_argument("--codec-engine", choices=("hevc", "dcvc-rt"), default=E["codec_engine"],
                   help="codec backend: hevc = Mage default (bit cost from the H.264/HEVC stream); "
                        "dcvc-rt = Mage's neural-codec option (checkpoints bundled in the model snapshot)")
    p.add_argument("--target-canvas", type=int, default=E["target_canvases"][0],
                   help="codec backend: number of canvases (tc32/tc16/tc8); must be a multiple of 4")
    p.add_argument("--num-frames", type=int, default=E["num_frames"], help="frames backend: uniformly sampled frames")
    p.add_argument("--max-pixels", type=int,
                   help="pixel budget per canvas (codec) or frame (frames). Default as in Mage's inference_base.py: "
                        "150000 for codec; for frames, the processor's own 4000000 (VSI-Bench's 640x480 frames are "
                        "then not downscaled)")
    p.add_argument("--patch", type=int, default=E["patch"], help="codec patch size (Mage's inference_base.py passes 16)")
    p.add_argument("--reader-fix", action="store_true",
                   help="hevc engine: the 'frame reading corrected' baseline. Mage's reader is run with its own "
                        "--disable_target_only switch, so no sampled frame is replaced by a copy of an earlier one "
                        "(see baselines/reader_fix.py)")
    p.add_argument("--homography", choices=("measure", "demote", "epipen"),
                   help="EpiPEN Step 2 (<repo>/homography/homography_demotion.py; hevc; normally with --reader-fix, without it on Mage's released reader). demote: the frozen "
                        "Phase B settings (homography_demotion.FROZEN_DEMOTE); measure: geometry and cutoffs logged, "
                        "Mage's selection unchanged; epipen: full EpiPEN, Step 2 + Step 3 (<repo>/EpiPEN/, frozen "
                        "settings of hyperparameters.yaml)")
    p.add_argument("--flexible", nargs="?", const="homography", choices=("homography", "epipen"),
                   help="flexible budget (flexible/token_drop.py; hevc, not with --homography): the plain build's picks "
                        "(reader-fixed with --reader-fix, else Mage as released), minus the demoted ones, dropped as whole 2x2 blocks before "
                        "the vision encoder. The demotion is read from the video's existing entry of the same tc: "
                        "homography (the default; Step 2, built by the --homography demote run) or epipen (Step 2 + "
                        "Step 3, built by the --homography epipen run)")
    p.add_argument("--max-new-tokens", type=int, default=E["max_new_tokens"], help="official VSI-Bench setting")
    p.add_argument("--model", default=E["model"])
    p.add_argument("--out-dir", type=Path, help="default: results/<run name>")
    p.add_argument("--run-name", help="default: built from the settings")
    p.add_argument("--num-shards", type=int, default=1, help="split the videos into this many shards")
    p.add_argument("--shard", type=int,
                   help="this job's shard index, 0..num-shards-1 (default: $SLURM_ARRAY_TASK_ID, else 0)")
    p.add_argument("--video-records-dir", type=Path, default=video_records.RECORDS_ROOT,
                   help="shared per-video records (logging items 1-3), built on first use; "
                        "precompute on CPU with video_records.py")
    p.add_argument("--merge-only", action="store_true",
                   help="don't evaluate: report progress per shard, and merge if every question is answered")
    args = p.parse_args()
    # Greedy decoding is assumed by every results folder (run.json does not record it, so a changed value would mix
    # sampled and greedy answers in one run on resume). Refuse anything else rather than record it.
    if E["do_sample"] is not False:
        p.error("hyperparameters.yaml: evaluation.do_sample must be false (greedy decoding; run.json assumes it)")
    if args.target_canvas <= 0 or args.target_canvas % 4:  # Mage's CodecConfig.validate, checked before any job runs
        p.error(f"--target-canvas must be a positive multiple of 4 (got {args.target_canvas})")
    if args.reader_fix and (args.backend != "codec" or args.codec_engine != "hevc"):
        p.error("--reader-fix applies only to --backend codec --codec-engine hevc (DCVC-RT has no copied frames)")
    args.homography_settings = None
    if args.homography:
        if args.backend != "codec" or args.codec_engine != "hevc":
            p.error("--homography applies only to --backend codec --codec-engine hevc")
        # Normally with --reader-fix (the method's runs); without it, on Mage's released reader, for the comparison
        # with Mage as released (DESIGN.md, "Released-reader runs").
        hd = codec_logging.homography_module()
        if args.homography == "demote" and hd.FROZEN_DEMOTE is None:
            p.error("--homography demote: the settings are not frozen yet (homography_demotion.FROZEN_DEMOTE)")
        if args.homography == "epipen":
            ep = codec_logging.epipen_module()
            args.homography_settings = ep.normalize_settings(ep.FROZEN_EPIPEN)
        else:
            args.homography_settings = hd.normalize_settings(
                hd.FROZEN_DEMOTE if args.homography == "demote" else {"mode": "measure"})
    args.flexible_settings = None
    if args.flexible:
        if args.backend != "codec" or args.codec_engine != "hevc" or args.homography:
            p.error("--flexible applies only to --backend codec --codec-engine hevc and is not combined with "
                    "--homography (it drops from the plain build's canvases: reader-fixed with --reader-fix, else "
                    "Mage's released build)")
        hd = codec_logging.homography_module()
        if hd.FROZEN_DEMOTE is None:
            p.error("--flexible: the Step 2 settings are not frozen yet (homography_demotion.FROZEN_DEMOTE)")
        if args.flexible == "epipen":  # Step 2 + Step 3: the entries of the --homography epipen run
            ep = codec_logging.epipen_module()
            source = ep.normalize_settings(ep.FROZEN_EPIPEN)
        else:  # Step 2 only; these settings (and so run.json) are those of the runs before epipen existed
            source = hd.normalize_settings(hd.FROZEN_DEMOTE)
        args.flexible_settings = {"drop": "demoted baseline picks, before the vision encoder",
                                  "source_tag": hd.settings_tag(source), "homography": source}
    if args.max_pixels is None:
        args.max_pixels = E["max_pixels_codec"] if args.backend == "codec" else FRAMES_PROCESSOR_MAX_PIXELS

    array_task = os.environ.get("SLURM_ARRAY_TASK_ID")
    if args.shard is None:
        args.shard = int(array_task) if array_task is not None else 0
    if array_task is not None and args.num_shards == 1 and not args.merge_only:
        p.error("this is a Slurm array job: pass --num-shards (the number of shards, e.g. 8 for --array=0-7)")
    if args.num_shards < 1 or not 0 <= args.shard < args.num_shards:
        p.error(f"--shard must be in 0..{args.num_shards - 1} (got {args.shard})")
    return args


def default_run_name(args) -> str:
    source = Path(args.questions).stem if args.questions not in vsibench.CONFIG_FILES else args.questions
    if args.ids_file:  # e.g. debiased_heldout_ids (runs without an ids file keep their names)
        source += f"_{Path(args.ids_file).stem}"
    engine = args.codec_engine.replace("-", "") + ("_readerfix" if args.reader_fix else "")
    if args.homography:
        engine += {"demote": "_homography", "measure": "_homographymeasure", "epipen": "_epipen"}[args.homography]
    if args.flexible:
        engine += "_epipen_flexible" if args.flexible == "epipen" else "_flexible"
    setting = f"codec_{engine}_tc{args.target_canvas}" if args.backend == "codec" else f"frames{args.num_frames}"
    return f"mage_vl_{setting}_{source}"


def load_all_questions(args) -> list[dict]:
    """Every question of the run, in a fixed order (grouped by video so caches are reused)."""
    questions = vsibench.load_questions(args.questions, args.ids_file)
    questions.sort(key=lambda q: (q["dataset"], q["scene_name"], q["id"]))
    if args.limit:
        questions = questions[: args.limit]
    return questions


def video_key(q: dict) -> tuple[str, str]:
    return q["dataset"], q["scene_name"]


def shard_of(questions: list[dict], num_shards: int) -> dict[tuple[str, str], int]:
    """Deterministic video -> shard map: sorted videos dealt round-robin, so a video's questions stay together."""
    videos = sorted({video_key(q) for q in questions})
    return {v: i % num_shards for i, v in enumerate(videos)}


LOCAL_MODEL_SKIP_DIRS = {".git", "__pycache__"}


def local_model_fingerprint(folder: Path) -> str:
    """md5 over every file's relative path, size and modification time (symlinks followed) in a local model folder.

    A hub snapshot is pinned by its commit; a local folder has no commit, so this stands in for one: editing, adding
    or removing any file changes it, and a resumed run then refuses to mix records. Stat-based rather than hashing the
    weights' contents, which would take minutes per job. Copying the folder (new mtimes) also changes it.
    """
    entries = []
    for root, dirs, files in os.walk(folder, followlinks=True):
        dirs[:] = sorted(d for d in dirs if d not in LOCAL_MODEL_SKIP_DIRS)
        for name in sorted(files):
            path = Path(root) / name
            st = path.stat()
            entries.append(f"{path.relative_to(folder)}\t{st.st_size}\t{st.st_mtime_ns}")
    return hashlib.md5("\n".join(entries).encode()).hexdigest()


def resolve_model_revision(model: str) -> str:
    """Hub model: the commit of the locally cached snapshot; loading is pinned to it.

    Local model folder: its resolved path plus a fingerprint of its files (see local_model_fingerprint).
    """
    if Path(model).is_dir():
        folder = Path(model).resolve()
        return f"{folder}@files-md5:{local_model_fingerprint(folder)}"
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, local_files_only=True)).name


def run_settings(args, questions: list[dict]) -> dict:
    keys = OUTPUT_SETTINGS + (CODEC_SETTINGS if args.backend == "codec" else FRAMES_SETTINGS)
    settings = {k: (str(getattr(args, k)) if isinstance(getattr(args, k), Path) else getattr(args, k)) for k in keys}
    if args.reader_fix:  # recorded only when on, so the run.json of runs from before the option still matches
        settings["reader_fix"] = True
    if args.homography_settings:  # likewise only when on
        settings["homography"] = args.homography_settings
    if args.flexible_settings:  # likewise only when on
        settings["flexible"] = args.flexible_settings
    # Hash what is actually evaluated (ids, questions, options, answers), not file names, so a question file edited
    # in place is detected on resume.
    content = json.dumps(questions, sort_keys=True, default=str).encode()
    settings["questions_md5"] = hashlib.md5(content).hexdigest()
    settings["model_revision"] = args.model_revision
    settings["logging_version"] = LOGGING_VERSION
    return settings


def atomic_write(path: Path, text: str):
    """Write via a temporary file and rename, so a killed job never leaves a half-written file."""
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def check_run_file(out_dir: Path, args, questions: list[dict]):
    """Create <out>/run.json on first use; refuse to continue if this folder was started with other settings.

    Check-and-create runs under an exclusive lock, so two jobs launched at once with different settings can't both
    claim a new folder: the second waits, then sees the first one's run.json.
    """
    settings = run_settings(args, questions)
    path = out_dir / "run.json"
    fd = os.open(str(out_dir / ".run.json.lock"), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.lockf(fd, fcntl.LOCK_EX)
        if path.exists():
            previous = json.loads(path.read_text())["settings"]
            if previous != settings:
                diff = {k: (previous.get(k), settings.get(k)) for k in previous.keys() | settings.keys()
                        if previous.get(k) != settings.get(k)}
                sys.exit(f"{out_dir} was started with different settings (was, now): {diff}\n"
                         f"Use a different --run-name or --out-dir.")
        else:
            atomic_write(path, json.dumps({"settings": settings, "n_questions": len(questions),
                                           "created": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2) + "\n")
    finally:
        os.close(fd)  # closing releases the lock


def shard_files(out_dir: Path) -> list[Path]:
    return sorted((out_dir / "shards").glob("predictions.shard*.jsonl"))


def lock_shard(path: Path):
    """Hold an exclusive lock for this shard so a duplicate submission exits instead of doing the work twice.

    POSIX (fcntl) locks work across nodes on GPFS and are released automatically when the process dies.
    """
    fd = os.open(str(path.with_name(path.name + ".lock")), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    return fd


class MageVL:
    def __init__(self, args):
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        self.args = args
        self.torch = torch
        # Pin loading to the revision recorded in run.json.
        pin = {} if Path(args.model).is_dir() else {"revision": args.model_revision}
        self.processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True, **pin)
        self.model = AutoModelForCausalLM.from_pretrained(
            args.model, trust_remote_code=True, torch_dtype="auto", device_map="auto", **pin
        ).eval()
        if args.backend == "frames":
            # The frames path takes no per-call pixel budget. Pre-decoded frames are resized by the shared
            # Qwen2VLImageProcessor, whose budget is size["longest_edge"] (4,000,000 as shipped). Setting the video
            # processor's own max_pixels has no effect on them. Only the frames backend changes it; the codec path
            # passes its budget per call.
            self.processor.image_processor.size["longest_edge"] = args.max_pixels
        tok = self.processor.tokenizer
        self.visual_token_ids = [i for i in (tok.convert_tokens_to_ids("<|image_pad|>"),
                                             tok.convert_tokens_to_ids("<|video_pad|>"))
                                 if i is not None and i != tok.unk_token_id]
        self._frames_cache = (None, None)  # (video path, sampled frames) for the frames backend
        self.codec_config = {"engine": args.codec_engine, "target_canvas": args.target_canvas, "patch": args.patch}
        if args.codec_engine == "dcvc-rt":
            # transformers copies only the .py files into its module cache, so Mage can't find the bundled
            # neural_codec/ package (generator, DCVC source, checkpoints); point it at the model snapshot. A local
            # model folder is its own snapshot (snapshot_download rejects a path as a repo id).
            if Path(args.model).is_dir():
                snapshot = str(Path(args.model).resolve())
            else:
                from huggingface_hub import snapshot_download

                snapshot = snapshot_download(args.model, revision=args.model_revision, local_files_only=True)
            pkg_dir = os.path.join(snapshot, "neural_codec")
            if not os.path.isdir(pkg_dir):
                raise FileNotFoundError(f"--codec-engine dcvc-rt needs {pkg_dir} (bundled with microsoft/Mage-VL)")
            self.codec_config["dcvc"] = {"pkg_dir": pkg_dir}
        # Score dump (logging item 4) for every codec cache entry this run uses.
        self.codec_log = (codec_logging.install(self.processor, reader_fix=args.reader_fix,
                                                homography=args.homography_settings)
                          if args.backend == "codec" else None)
        # Flexible budget: installed after the codec log, so it wraps (and sees) the logged entry.
        self.token_drop = None
        if args.flexible_settings:
            sys.path.insert(0, str(Path(__file__).resolve().parent / "flexible"))
            import token_drop

            self.token_drop = token_drop.install(self.processor, args.flexible_settings["source_tag"], args.patch,
                                                 expected_settings=args.flexible_settings["homography"])
        # Vision-encoder time (logging item 8): every forward of the vision tower, GPU-synchronised.
        self.t_vision = 0.0
        visual = self.model.model.visual
        visual.register_forward_pre_hook(self._vision_start)
        visual.register_forward_hook(self._vision_end)

    def _vision_start(self, module, args):
        self.sync()
        self._t_vision_start = time.perf_counter()

    def _vision_end(self, module, args, output):
        self.sync()
        self.t_vision += time.perf_counter() - self._t_vision_start

    def _frames(self, video: str):
        from inference_base import sample_video

        if self._frames_cache[0] != video:
            self._frames_cache = (video, sample_video(video, self.args.num_frames))
        return self._frames_cache[1]

    def prepare(self, video: str, prompt: str) -> dict:
        messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if self.args.backend == "codec":
            inputs = self.processor(text=[text], videos=[video], video_backend="codec",
                                    max_pixels=self.args.max_pixels, codec_config=self.codec_config,
                                    return_tensors="pt", padding=True)
        else:
            inputs = self.processor(text=[text], videos=[self._frames(video)], return_tensors="pt", padding=True)
        inputs = {k: (v.to(self.model.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.model.dtype)
        return inputs

    def count_visual_tokens(self, inputs: dict) -> int:
        ids = inputs["input_ids"][0]
        return int(sum((ids == i).sum().item() for i in self.visual_token_ids))

    def token_split(self, inputs: dict) -> dict:
        """Canvas count and visual tokens split into keyframe and in-between tokens (logging item 7).

        Codec inputs carry each patch's source (frame, row, col), -1 for padding; 2x2 patches merge into one token.
        Keyframes are each group's first frame in the codec cache entry's meta.json.
        """
        out = {"n_canvases": int(inputs["image_grid_thw"].shape[0]) if "image_grid_thw" in inputs else None}
        if self.codec_log is None or "patch_positions" not in inputs:
            return out
        meta = json.loads((self.codec_log.last["out_dir"] / "meta.json").read_text())
        keyframes = self.torch.tensor([g["frame_ids"][0] for g in meta["groups"]])
        frames = inputs["patch_positions"][:, 0].cpu()
        key = int(self.torch.isin(frames, keyframes).sum()) // 4
        between = int(((frames >= 0) & ~self.torch.isin(frames, keyframes)).sum()) // 4
        out.update({"n_keyframe_tokens": key, "n_inbetween_tokens": between})
        return out

    def generate(self, inputs: dict) -> str:
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=self.args.max_new_tokens,
                                         do_sample=E["do_sample"])
        return self.processor.tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def sync(self):
        if self.torch.cuda.is_available():
            self.torch.cuda.synchronize()


def video_record_path(out_dir: Path, q: dict) -> Path:
    return out_dir / "videos" / q["dataset"] / f"{q['scene_name']}.json"


def write_video_record(out_dir: Path, q: dict, model: MageVL, inputs: dict, records_dir: Path, t_records: float):
    """This run's record for one video (logging items 1 and 4-8; items 2-3 are in records_dir, shared by all runs).

    <out>/videos/<dataset>/<scene>.json: video info, cache entry, groups and keyframes, canvas and token counts,
    codec timing. Codec backend also: <scene>.npz with the score dump (every sampled frame's patch and block
    scores, good flags, keep masks), src_patch_position and a table of the selected patches with their scores.
    """
    import numpy as np

    path = video_record_path(out_dir, q)
    path.parent.mkdir(parents=True, exist_ok=True)
    split = model.token_split(inputs)
    record = {
        "video_id": f"{q['dataset']}/{q['scene_name']}", "dataset": q["dataset"], "scene": q["scene_name"],
        "backend": model.args.backend,
        "per_video_records": str(records_dir),
        "video_info": json.loads((records_dir / "video_info.json").read_text()),
        "tokens": {"total": model.count_visual_tokens(inputs),
                   **{k: v for k, v in split.items() if k != "n_canvases"}},
        "canvases": {"in_input": split["n_canvases"]},
        "timing_sec": {"per_video_records_this_job": round(t_records, 3)},
    }
    if model.codec_log is not None:
        entry = model.codec_log.last["out_dir"]
        meta = json.loads((entry / "meta.json").read_text())
        build = entry / codec_logging.BUILD_FILE
        record.update({
            "engine": model.args.codec_engine, "target_canvas": model.args.target_canvas,
            "reader_fix": codec_logging.entry_reader_fix(entry),
            "homography": codec_logging.entry_homography(entry),
            "codec_cache_entry": entry.name,
            "sampled_frames": meta.get("sampled_frames"), "num_groups": meta.get("num_groups"),
            "groups": [{"group": g["group_idx"], "keyframe": g["frame_ids"][0], "frame_ids": g["frame_ids"],
                        "num_canvases": g["num_canvases"], "stop_reason": g.get("group_stop_reason"),
                        "selected_blocks_per_frame": g.get("selected_blocks_per_frame")} for g in meta["groups"]],
        })
        f_arrays = {}
        if model.token_drop is not None:
            # Flexible budget: what was dropped before the vision encoder (summary here, positions in the .npz).
            td = model.token_drop.last
            record["flexible"] = {k: td[k] for k in ("source_tag", "decision", "tokens_before", "tokens_after",
                                                     "tokens_dropped", "canvases_before", "canvases_after")}
            f_arrays = {"f_kept_positions": model.token_drop.last_positions["kept"],
                        "f_dropped_positions": model.token_drop.last_positions["dropped"]}
        in_input_before_drop = (model.token_drop.last["canvases_before"] if model.token_drop is not None
                                else split["n_canvases"] or 0)
        record["canvases"].update({"in_cache_entry": meta.get("total_images"),
                                   "dropped_padding": meta.get("total_images", 0) - in_input_before_drop})
        record["timing_sec"].update({
            "codec_build_wall": json.loads(build.read_text())["build_wall_sec"] if build.exists() else None,
            "codec_steps": meta.get("timing_sec"),  # hevc only: Mage's own per-step timing (reading, scoring, ...)
            "codec_built_this_job": model.codec_log.last["built"],
        })
        if model.token_drop is not None and model.token_drop.last.get("source_entry"):
            # The demotion was computed when its source entry was built (by the --homography demote or epipen run),
            # not in this run: add its cost here, so the flexible run's total cost includes that preprocessing. For
            # an EpiPEN source, homography_steps includes Step 3 (epipolar_sec; on_groups_total_sec covers both).
            hd = codec_logging.homography_module()
            src_entry = Path(model.token_drop.last["source_entry"])
            src_build = src_entry / codec_logging.BUILD_FILE
            record["timing_sec"]["homography_source"] = {
                "entry": src_entry.name,
                "build_wall": json.loads(src_build.read_text())["build_wall_sec"] if src_build.exists() else None,
                "homography_steps": json.loads((src_entry / hd.JSON_FILE).read_text())["timing_sec"],
            }
        dump = dict(np.load(entry / codec_logging.SCORES_FILE))
        h_arrays = {}
        if model.args.homography_settings:
            # EpiPEN Step 2: the demotion's summary into the record, its arrays (prefixed h_) into the .npz.
            hd = codec_logging.homography_module()
            h = json.loads((entry / hd.JSON_FILE).read_text())
            record["homography_result"] = {k: h[k] for k in ("tag", "decision", "counts", "groups", "timing_sec",
                                                             "align_diff_max", "versions")}
            h_arrays = {f"h_{k}": v for k, v in np.load(entry / hd.NPZ_FILE).items()}
            if model.args.homography_settings["mode"] == "epipen":
                # EpiPEN Step 3: its summary into the record, its arrays (prefixed e_) into the .npz.
                ep = codec_logging.epipen_module()
                e = json.loads((entry / ep.EPI_JSON_FILE).read_text())
                record["epipolar_result"] = {k: e[k] for k in ("tag", "step2_fallback", "counts", "search_R_px",
                                                               "positions_per_block", "timing_sec")}
                h_arrays.update({f"e_{k}" if not k.startswith("e_") else k: v
                                 for k, v in np.load(entry / ep.EPI_NPZ_FILE).items()})
        src = np.load(entry / "src_patch_position.npy")
        kept = src[src[:, 0] >= 0]
        row_of = {int(f): i for i, f in enumerate(dump["frame_id"])}
        if len(row_of) != len(dump["frame_id"]):
            raise RuntimeError(f"{entry.name}: a frame id appears twice in the score dump")
        rows = np.array([row_of[int(f)] for f in kept[:, 0]], dtype=np.int64)
        tmp = path.with_name(f".{path.stem}.tmp{os.getpid()}.npz")
        np.savez_compressed(
            tmp, **dump, **h_arrays, **f_arrays, src_patch_position=src,
            selected_frame=kept[:, 0], selected_row=kept[:, 1], selected_col=kept[:, 2],
            selected_is_keyframe=dump["is_keyframe"][rows],
            selected_patch_score=dump["patch_scores"][rows, kept[:, 1], kept[:, 2]],
            selected_block_score=dump["block_scores"][rows, kept[:, 1] // 2, kept[:, 2] // 2],
        )
        os.replace(tmp, path.with_suffix(".npz"))
    atomic_write(path, json.dumps(record, indent=2) + "\n")


def log_job(out_dir: Path, args, model: MageVL, n_mine: int, n_todo: int):
    """Append one line per job to <out>/shards/jobs.jsonl: what ran where, with which versions."""
    import torch
    import transformers

    entry = {
        "shard": args.shard, "num_shards": args.num_shards,
        "slurm_job": os.environ.get("SLURM_JOB_ID"), "slurm_array_job": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "host": platform.node(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"), "n_shard_questions": n_mine, "n_todo": n_todo,
        "model_revision": args.model_revision,  # what loading is pinned to (config._commit_hash is None in transformers 5)
        "torch": torch.__version__, "transformers": transformers.__version__,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }
    with (out_dir / "shards" / "jobs.jsonl").open("a") as f:
        f.write(json.dumps(entry) + "\n")


def missing_video_artifacts(out_dir: Path, q: dict, args) -> list[str]:
    """Which of a video's logging files are missing: this run's .json (and .npz for codec), the shared records."""
    path = video_record_path(out_dir, q)
    missing = [] if path.exists() else [path.name]
    if args.backend == "codec" and not path.with_suffix(".npz").exists():
        missing.append(path.with_suffix(".npz").name)
    if not video_records.is_complete(video_records.record_dir(q["dataset"], q["scene_name"], args.video_records_dir)):
        missing.append("per_video records")
    return missing


def merge(out_dir: Path, questions: list[dict], args) -> bool:
    """Report progress. Complete = every question answered and every video's logging files present; then write
    <out>/predictions.jsonl and <out>/summary.json."""
    num_shards = args.num_shards
    answered, failed = vsibench.read_predictions(shard_files(out_dir))
    shards = shard_of(questions, num_shards)
    missing = [q for q in questions if q["id"] not in answered]
    print(f"progress: {len(questions) - len(missing)}/{len(questions)} answered, "
          f"{sum(q['id'] in failed for q in missing)} of the rest errored", flush=True)
    answered_videos = {video_key(q): q for q in questions if q["id"] in answered}
    incomplete = {v: m for v, q in answered_videos.items() if (m := missing_video_artifacts(out_dir, q, args))}
    print(f"video records: {len(answered_videos) - len(incomplete)}/{len(answered_videos)} videos with answered "
          f"questions have all their logging files"
          + (f"; incomplete: {dict(list(incomplete.items())[:3])}" if incomplete else ""), flush=True)
    if missing or incomplete:
        per_shard = {}
        for q in missing:
            per_shard[shards[video_key(q)]] = per_shard.get(shards[video_key(q)], 0) + 1
        for v in incomplete:
            per_shard.setdefault(shards[v], 0)
        print(f"shards with work left (of {num_shards}; unanswered questions): "
              + ", ".join(f"{s}: {n}" for s, n in sorted(per_shard.items()))
              + ". Rerun the same command: it answers what is missing and rebuilds missing video records.",
              flush=True)
        return False
    records = [answered[q["id"]] for q in sorted(questions, key=lambda q: q["id"])]
    atomic_write(out_dir / "predictions.jsonl", "".join(json.dumps(r) + "\n" for r in records))
    summary = vsibench.summarize(out_dir / "predictions.jsonl")
    summary["shard_files"] = [f.name for f in shard_files(out_dir)]
    atomic_write(out_dir / "summary.json", json.dumps(summary, indent=2) + "\n")
    print(f"complete: merged into {out_dir / 'predictions.jsonl'}", flush=True)
    print(json.dumps(summary["scores"], indent=2), flush=True)
    return True


def main():
    args = parse_args()
    run_name = args.run_name or default_run_name(args)
    out_dir = args.out_dir or REPO / "results" / run_name
    (out_dir / "shards").mkdir(parents=True, exist_ok=True)

    questions = load_all_questions(args)
    args.model_revision = resolve_model_revision(args.model)
    check_run_file(out_dir, args, questions)
    if args.merge_only:
        merge(out_dir, questions, args)
        return

    shards = shard_of(questions, args.num_shards)
    mine = [q for q in questions if shards[video_key(q)] == args.shard]
    out_path = out_dir / "shards" / f"predictions.shard{args.shard}of{args.num_shards}.jsonl"
    lock = lock_shard(out_path)
    if lock is None:
        sys.exit(f"shard {args.shard} of {args.num_shards} is already running for {out_dir}; not starting a second copy")

    # Rewrite this shard's file with only its answered questions: drops old error records (they are retried below)
    # and any line cut off when a previous job was killed, so appending starts on a clean line.
    if out_path.exists():
        answered_here, _ = vsibench.read_predictions([out_path])
        atomic_write(out_path, "".join(json.dumps(r) + "\n" for r in answered_here.values()))
    # Skip questions answered in any shard file, so changing --num-shards between runs never repeats work.
    done, _ = vsibench.read_predictions(shard_files(out_dir))
    todo = [q for q in mine if q["id"] not in done]
    # Videos whose questions are all answered but whose logging files are missing (e.g. deleted, or a job killed
    # between answering and writing): rebuild their records without answering again.
    todo_videos = {video_key(q) for q in todo}
    first_of_video = {}
    for q in mine:
        first_of_video.setdefault(video_key(q), q)
    repair = [q for v, q in first_of_video.items()
              if v not in todo_videos and missing_video_artifacts(out_dir, q, args)]
    print(f"{run_name}: shard {args.shard}/{args.num_shards}: {len(mine)} questions, "
          f"{len(mine) - len(todo)} already done, {len(todo)} to run, {len(repair)} video record(s) to rebuild "
          f"-> {out_path}", flush=True)

    n_errors = 0
    if todo or repair:
        t0 = time.time()
        model = MageVL(args)
        print(f"model loaded in {time.time() - t0:.1f}s", flush=True)
        log_job(out_dir, args, model, len(mine), len(todo))

        for q in repair:
            try:
                tr = time.time()
                records_dir = video_records.ensure(q, args.video_records_dir)
                t_records = time.time() - tr
                inputs = model.prepare(str(vsibench.video_path(q)), vsibench.build_prompt(q))
                write_video_record(out_dir, q, model, inputs, records_dir, t_records)
                print(f"rebuilt the video record of {q['dataset']}/{q['scene_name']}", flush=True)
            except Exception as exc:
                n_errors += 1
                print(f"could not rebuild the video record of {q['dataset']}/{q['scene_name']}: "
                      f"{type(exc).__name__}: {exc}", flush=True)

        with out_path.open("a") as out:
            for n, q in enumerate(todo, 1):
                record = {k: q[k] for k in ("id", "dataset", "scene_name", "question_type", "ground_truth")}
                record["video_id"] = f"{q['dataset']}/{q['scene_name']}"
                video = str(vsibench.video_path(q))
                try:
                    # Logging items 1-3, once per video for all runs (only built the first time a video is met).
                    tr = time.time()
                    records_dir = video_records.ensure(q, args.video_records_dir)
                    t_records = time.time() - tr
                    model.sync()
                    t1 = time.time()
                    inputs = model.prepare(video, vsibench.build_prompt(q))
                    model.sync()
                    t2 = time.time()
                    if missing_video_artifacts(out_dir, q, args):
                        write_video_record(out_dir, q, model, inputs, records_dir, t_records)
                    model.t_vision = 0.0
                    t3 = time.time()
                    prediction = model.generate(inputs)
                    model.sync()
                    t4 = time.time()
                    record.update({
                        "prediction": prediction,
                        "parsed_answer": vsibench.fuzzy_matching(prediction),
                        "score": vsibench.score_answer(q, prediction),
                        "n_visual_tokens": model.count_visual_tokens(inputs),
                        **model.token_split(inputs),
                        "n_input_tokens": int(inputs["input_ids"].shape[1]),
                        **({"n_flexible_dropped_tokens": model.token_drop.last["tokens_dropped"]}
                           if model.token_drop is not None else {}),
                        "t_prepare": round(t2 - t1, 3),
                        "t_generate": round(t4 - t3, 3),
                        "t_vision": round(model.t_vision, 3),
                        "t_language_model": round(t4 - t3 - model.t_vision, 3),
                    })
                except Exception as exc:  # keep going; errored questions are retried on the next run
                    n_errors += 1
                    record.update({"error": f"{type(exc).__name__}: {exc}",
                                   "traceback": traceback.format_exc(limit=3), "video": video})
                out.write(json.dumps(record) + "\n")
                out.flush()
                if n % 25 == 0 or n == len(todo):
                    elapsed = time.time() - t0
                    print(f"[{n}/{len(todo)}] {elapsed / 60:.1f} min elapsed, last: id={q['id']} "
                          f"{record.get('prediction', record.get('error'))!r}", flush=True)

        summary = vsibench.summarize(out_path)
        atomic_write(out_path.with_name(f"summary.shard{args.shard}of{args.num_shards}.json"),
                     json.dumps(summary, indent=2) + "\n")

    merge(out_dir, questions, args)
    if n_errors:
        sys.exit(f"{n_errors} question(s) or video record(s) errored in this shard; rerun the same command to retry")


if __name__ == "__main__":
    main()
