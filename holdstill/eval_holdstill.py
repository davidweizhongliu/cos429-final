#!/usr/bin/env python
"""Mage-VL eval with HoldStill's token drop: evaluation/eval_mage_vl.py run with HoldStill as the method.

Same arguments as eval_mage_vl.py except --flexible / --homography (set here); --reader-fix is required (HoldStill
decided on the reader-fixed picks). Settings: sweep A (config.REDUNDANCY), or with --step2-only its ablation without
Step 3. Budgets, as for the partner's methods:
  --budget flexible (default): the dropped blocks' tokens are removed before the vision encoder. Runs
    eval_mage_vl.py's own main() with --flexible, its source being HoldStill's entries (entries.register teaches
    token_drop.py to read them). Each video's entry is found by (tc, video) in the exported index and linked into the
    codec cache beside the plain build (<cache>/reader_fix/holdstill/<tag>/<build name> ->
    <entries>/holdstill/<tag>/<exported name>), because Mage's build names hash the video's absolute path and so
    differ between machines. token_drop then checks, as for the partner's runs, the settings, the reader, and that
    every in-between block on the canvases is a baseline pick.
  --budget fixed (holdstill/fixed.py): the dropped blocks are demoted inside Mage's build and the freed slots
    refilled (same tokens as the baseline).
Run names: mage_vl_codec_hevc_readerfix_holdstill-sweepA[-step2][_fixed]_tc<tc>_<questions>[_<ids file>].

Entries: python holdstill/export_entries.py (default <repo>/results/holdstill_entries; another folder with
--holdstill-entries DIR). Submit (ionic):
    sbatch --array=0-7 holdstill/slurm/eval_holdstill.slurm --num-shards 8 --questions debiased \\
        --ids-file evaluation/splits/heldout_ids.txt --reader-fix --target-canvas 32 [--budget fixed] [--step2-only]
Progress / merge without a GPU: the same arguments with --merge-only.
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "holdstill"), str(REPO / "evaluation")]
import config  # noqa: E402
import entries  # noqa: E402

DEFAULT_ENTRIES = REPO / "results" / "holdstill_entries"
# Run label, and the overrides recorded in run.json: sweep A was first run as an override of an earlier default (all
# picked patches of a block redundant). Recorded the same way still, so those runs can be resumed and merged.
SWEEP_A = ("sweepA", ["min_block_redundant_share=0.75"])
SWEEP_A_STEP2 = ("sweepA-step2", ["step3=false", "min_block_redundant_share=0.75"])


def split_argv(argv: list) -> tuple[argparse.Namespace, list]:
    """This wrapper's own options, and the arguments passed on to eval_mage_vl.py."""
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--step2-only", action="store_true")
    p.add_argument("--budget", choices=("flexible", "fixed"), default="flexible")
    p.add_argument("--holdstill-entries", type=Path, default=DEFAULT_ENTRIES)
    own, rest = p.parse_known_args(argv)
    for a in rest:
        if a.split("=", 1)[0] in ("--flexible", "--homography"):
            sys.exit(f"eval_holdstill.py: {a} is set by this wrapper")
    return own, rest


def install_linker(token_drop, root: Path, tag: str, tc: int):
    """Before token_drop reads a video's entry, link it from the exported entries if it is not there yet."""
    import vsibench

    src = root / entries.FOLDER / tag
    index_file = src / entries.INDEX_FILE
    if not index_file.exists():
        sys.exit(f"eval_holdstill.py: no {index_file} (run holdstill/export_entries.py with these settings first)")
    index = json.loads(index_file.read_text()).get(f"tc{tc}", {})
    by_path = {}
    for vid, name in index.items():
        dataset, scene = vid.split("/")
        by_path[str(vsibench.video_path({"dataset": dataset, "scene_name": scene}).resolve())] = name
    original = token_drop.TokenDrop._keep_mask

    def _keep_mask(self, src_positions, n_canvas):
        c = self._call
        link = c["out_dir"].parent / self.source_folder / self.source_tag / c["out_dir"].name
        if not link.exists():
            name = by_path.get(str(Path(c["video"]).resolve()))
            if name is None:
                raise FileNotFoundError(f"holdstill: no exported tc{tc} entry for {c['video']} in {index_file}")
            link.parent.mkdir(parents=True, exist_ok=True)
            tmp = link.with_name(f".{link.name}.{os.getpid()}")
            tmp.symlink_to(src / name)
            os.replace(tmp, link)  # atomic; concurrent shards never share a video
        return original(self, src_positions, n_canvas)

    token_drop.TokenDrop._keep_mask = _keep_mask


def main():
    own, argv = split_argv(sys.argv[1:])
    root, cfg = own.holdstill_entries.resolve(), config.redundancy(own.step2_only)
    label, overrides = SWEEP_A_STEP2 if own.step2_only else SWEEP_A
    if own.budget == "fixed":
        return main_fixed(argv, root, cfg, label)
    import token_drop

    entries.register(token_drop)
    import eval_mage_vl as E

    parse_original, name_original = E.parse_args, E.default_run_name

    def parse_args():
        sys.argv = [sys.argv[0], *argv, "--flexible", "homography"]  # eval_mage_vl.py's checks for --flexible run first
        args = parse_original()
        if not args.reader_fix:
            sys.exit("eval_holdstill.py: pass --reader-fix (HoldStill's entries hold the reader-fixed picks)")
        tag = entries.tag(cfg)
        args.flexible = "holdstill"
        args.flexible_settings = {"drop": "HoldStill-dropped baseline picks (holdstill/export_entries.py), "
                                          "before the vision encoder",
                                  "source_tag": tag, "homography": entries.settings(cfg),
                                  "overrides": overrides, "label": label}
        install_linker(token_drop, root, tag, args.target_canvas)
        return args

    def default_run_name(args):
        name = name_original(args)  # ..._readerfix_flexible_tc32_...
        if "_flexible_tc" not in name:
            raise RuntimeError(f"unexpected run name {name}")
        return name.replace("_flexible_tc", f"_holdstill-{label}_tc")

    E.parse_args, E.default_run_name = parse_args, default_run_name
    E.main()


def main_fixed(argv: list, root: Path, cfg, label: str):
    """Fixed budget (holdstill/fixed.py): HoldStill's dropped blocks demoted inside Mage's build, freed slots refilled
    by Mage's top-k; eval_mage_vl.py with that build as the method (like the partner's --homography demote)."""
    os.environ["HOLDSTILL_ENTRIES"] = str(root)  # read by fixed.py here and in the build subprocesses
    import codec_logging
    import fixed

    fixed.register(codec_logging)
    import eval_mage_vl as E

    parse_original, name_original = E.parse_args, E.default_run_name

    def parse_args():
        sys.argv = [sys.argv[0], *argv]
        args = parse_original()
        if not args.reader_fix:
            sys.exit("eval_holdstill.py: pass --reader-fix (HoldStill decided on the reader-fixed picks)")
        if args.backend != "codec" or args.codec_engine != "hevc":
            sys.exit("eval_holdstill.py: --budget fixed applies only to --backend codec --codec-engine hevc")
        args.homography_settings = fixed.normalize_settings(fixed.settings(cfg))
        return args

    def default_run_name(args):
        name = name_original(args)  # ..._readerfix_tc32_... (args.homography stays None)
        if "_readerfix_tc" not in name:
            raise RuntimeError(f"unexpected run name {name}")
        return name.replace("_readerfix_tc", f"_readerfix_holdstill-{label}_fixed_tc")

    E.parse_args, E.default_run_name = parse_args, default_run_name
    E.main()


if __name__ == "__main__":
    main()
