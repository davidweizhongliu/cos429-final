#!/usr/bin/env python
"""Mage-VL eval with HoldStill's token drop: the partner's scripts/evaluation/eval_mage_vl.py, unchanged, run with a
`holdstill` flexible-budget source.

Same arguments as eval_mage_vl.py except --flexible / --homography (set here); --reader-fix is required (the entries
hold reader-fixed picks). It runs eval_mage_vl.py's own main() with:
  - --flexible, its source being HoldStill's entries (tag entries.tag(), settings entries.settings(); the run.json
    records them), instead of the partner's homography/epipen entries;
  - token_drop.py taught the holdstill mode (entries.register: read the stored `demoted`);
  - each video's entry found by (tc, video) in the exported index and linked into the codec cache beside the plain
    build (<cache>/reader_fix/holdstill/<tag>/<build name> -> <entries>/holdstill/<tag>/<exported name>), because
    Mage's build names hash the video's absolute path and so differ between machines. token_drop then checks, as for
    the partner's runs, the settings, the reader, and that every in-between block on the canvases is a baseline pick.
Run names: mage_vl_codec_hevc_readerfix_holdstill_tc<tc>_<questions>[_<ids file>].

Entries: python holdstill/export_entries.py (default <repo>/results/holdstill_entries; another folder with
--holdstill-entries DIR). Submit (ionic):
    sbatch --array=0-7 holdstill/slurm/eval_holdstill.slurm --num-shards 8 --questions debiased \\
        --ids-file holdstill/splits/dev_ids.txt --reader-fix --target-canvas 32
Progress / merge without a GPU: the same arguments with --merge-only.
"""
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EVAL = REPO / "scripts" / "evaluation"
sys.path[:0] = [str(REPO / "holdstill"), str(EVAL / "flexible"), str(EVAL)]
import entries  # noqa: E402

DEFAULT_ENTRIES = REPO / "results" / "holdstill_entries"


def split_argv(argv: list) -> tuple[list, Path]:
    rest, root = [], DEFAULT_ENTRIES
    it = iter(argv)
    for a in it:
        if a == "--holdstill-entries":
            root = Path(next(it))
        elif a.startswith("--holdstill-entries="):
            root = Path(a.split("=", 1)[1])
        elif a.split("=", 1)[0] in ("--flexible", "--homography"):
            sys.exit(f"eval_holdstill.py: {a} is set by this wrapper")
        else:
            rest.append(a)
    return rest, root.resolve()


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
        if not self.force_keep_all:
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
    argv, root = split_argv(sys.argv[1:])
    import token_drop

    entries.register(token_drop)
    import eval_mage_vl as E

    parse_original, name_original = E.parse_args, E.default_run_name

    def parse_args():
        sys.argv = [sys.argv[0], *argv, "--flexible", "homography"]  # the partner's checks for --flexible run first
        args = parse_original()
        if not args.reader_fix:
            sys.exit("eval_holdstill.py: pass --reader-fix (HoldStill's entries hold the reader-fixed picks)")
        tag = entries.tag()
        args.flexible = "holdstill"
        args.flexible_settings = {"drop": "HoldStill-dropped baseline picks (holdstill/export_entries.py), "
                                          "before the vision encoder",
                                  "source_tag": tag, "homography": entries.settings()}
        install_linker(token_drop, root, tag, args.target_canvas)
        return args

    def default_run_name(args):
        name = name_original(args)  # ..._readerfix_flexible_tc32_...
        if "_flexible_tc" not in name:
            raise RuntimeError(f"unexpected run name {name}")
        return name.replace("_flexible_tc", "_holdstill_tc")

    E.parse_args, E.default_run_name = parse_args, default_run_name
    E.main()


if __name__ == "__main__":
    main()
