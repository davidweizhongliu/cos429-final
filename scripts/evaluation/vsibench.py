#!/usr/bin/env python
"""VSI-Bench questions, prompts and scoring.

Prompts and metrics follow the official lmms-eval task
(github.com/vision-x-nyu/thinking-in-space, lmms_eval/tasks/vsibench), so scores are comparable with published ones.

As a script, scores a predictions file written by eval_mage_vl.py:

    python scripts/evaluation/vsibench.py results/<run>/predictions.jsonl [--subset debiased]
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

VSIBENCH_DIR = Path(__file__).resolve().parents[2] / "VSI-Bench"

MCA_QUESTION_TYPES = [
    "object_rel_direction_easy",
    "object_rel_direction_medium",
    "object_rel_direction_hard",
    "object_rel_distance",
    "route_planning",
    "obj_appearance_order",
]
NA_QUESTION_TYPES = [
    "object_abs_distance",
    "object_counting",
    "object_size_estimation",
    "room_size_estimation",
]
# Reporting order of the official aggregate (the three relative-direction levels are averaged into one task).
TASKS = [
    "object_counting",
    "object_abs_distance",
    "object_size_estimation",
    "room_size_estimation",
    "object_rel_distance",
    "object_rel_direction",
    "route_planning",
    "obj_appearance_order",
]

PRE_PROMPT = "These are frames of a video."
NA_POST_PROMPT = "Please answer the question using a single word or phrase."
MCA_POST_PROMPT = "Answer with the option's letter from the given choices directly."

CONFIG_FILES = {
    "full": "test.jsonl",
    "debiased": "test_debiased.parquet",
    "pruned": "test_pruned.parquet",
}


# ----------------------------------------------------------------------------- questions

def load_questions(source: str, ids_file: str | None = None) -> list[dict]:
    """Load questions from a VSI-Bench config name (full, debiased, pruned) or a .jsonl/.parquet file.

    ids_file, if given, is a text file with one question id per line; only those questions are kept.
    """
    path = VSIBENCH_DIR / CONFIG_FILES[source] if source in CONFIG_FILES else Path(source)
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    elif path.suffix == ".parquet":
        import pandas as pd

        rows = pd.read_parquet(path).to_dict(orient="records")
    else:
        raise ValueError(f"questions must be a config name ({', '.join(CONFIG_FILES)}) or a .jsonl/.parquet file")
    for row in rows:
        row["id"] = int(row["id"])
        options = row.get("options")
        row["options"] = None if options is None else [str(o) for o in options]
    if ids_file:
        keep = {int(x) for x in Path(ids_file).read_text().split()}
        rows = [r for r in rows if r["id"] in keep]
    return rows


def video_path(question: dict) -> Path:
    return VSIBENCH_DIR / question["dataset"] / f"{question['scene_name']}.mp4"


def build_prompt(question: dict) -> str:
    """The official VSI-Bench prompt for open-source models (paper Table 10)."""
    if question["question_type"] in NA_QUESTION_TYPES:
        return PRE_PROMPT + "\n" + question["question"] + "\n" + NA_POST_PROMPT
    if question["question_type"] in MCA_QUESTION_TYPES:
        options = "Options:\n" + "\n".join(question["options"])
        return "\n".join([PRE_PROMPT, question["question"], options, MCA_POST_PROMPT])
    raise ValueError(f"unknown question type: {question['question_type']}")


# ----------------------------------------------------------------------------- scoring

def fuzzy_matching(pred: str) -> str:
    return pred.split(" ")[0].rstrip(".").strip()


def to_float(text: str):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def mean_relative_accuracy(pred: float, target: float, start=0.5, end=0.95, interval=0.05) -> float:
    num_pts = int((end - start) / interval + 2)
    thresholds = [start + i * (end - start) / (num_pts - 1) for i in range(num_pts)]
    rel_err = abs(pred - target) / target
    return sum(rel_err <= 1 - t for t in thresholds) / num_pts


def score_answer(question: dict, prediction: str) -> float:
    """Exact match on the option letter (multiple choice) or mean relative accuracy (numerical), in [0, 1]."""
    answer = fuzzy_matching(prediction)
    if question["question_type"] in MCA_QUESTION_TYPES:
        return 1.0 if answer.lower() == str(question["ground_truth"]).lower() else 0.0
    pred, target = to_float(answer), to_float(question["ground_truth"])
    if pred is None or target is None or math.isnan(pred):
        return 0.0
    return mean_relative_accuracy(pred, target)


def aggregate(records: list[dict]) -> dict:
    """Official aggregate: mean score per question type, relative direction averaged over its three levels,
    then the unweighted mean over the eight tasks. Returned in percent.

    On a partial subset (a shard, a dev set) a relative-direction level may be absent. The official code has no rule
    for that; we average the levels present, so such a subset still gets a relative-direction score. With all three
    levels present, which includes every complete VSI-Bench config, this is exactly the official number."""
    by_type = defaultdict(list)
    for r in records:
        by_type[r["question_type"]].append(r["score"])
    per_type = {t: sum(v) / len(v) for t, v in by_type.items()}
    tasks = {t: per_type[t] for t in TASKS if t in per_type}
    levels = [per_type[f"object_rel_direction_{x}"] for x in ("easy", "medium", "hard")
              if f"object_rel_direction_{x}" in per_type]
    if levels:
        tasks["object_rel_direction"] = sum(levels) / len(levels)
    tasks = {t: tasks[t] for t in TASKS if t in tasks}
    out = {"overall": 100 * sum(tasks.values()) / len(tasks) if tasks else float("nan")}
    out.update({t: 100 * v for t, v in tasks.items()})
    return out


def read_predictions(paths) -> tuple[dict, dict]:
    """Read prediction files written by eval_mage_vl.py, tolerating what an interrupted job can leave behind.

    Returns (answered, failed): id -> record. Later records for the same id win, a successful record beats any error
    for that id, and unparsable lines (a line cut off when a job was killed mid-write) are skipped.
    """
    answered, failed = {}, {}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict) or "id" not in record:
                continue
            (failed if "error" in record else answered)[record["id"]] = record
    failed = {i: r for i, r in failed.items() if i not in answered}
    return answered, failed


def summarize(predictions_path: Path, subset: str | None = None) -> dict:
    answered, failed = read_predictions([predictions_path])
    records, errors = list(answered.values()), list(failed.values())
    if subset:
        keep = {q["id"] for q in load_questions(subset)}
        records = [r for r in records if r["id"] in keep]
    summary = {"predictions": str(predictions_path), "subset": subset or "all", "n_questions": len(records),
               "n_errors": len(errors), "scores": aggregate(records)}
    if records:
        mean = lambda key: sum(r[key] for r in records) / len(records)
        summary["mean_visual_tokens"] = mean("n_visual_tokens")
        summary["mean_seconds"] = {"prepare": mean("t_prepare"), "generate": mean("t_generate")}
    return summary


def main():
    parser = argparse.ArgumentParser(description="Score a predictions file with the official VSI-Bench metrics.")
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--subset", choices=list(CONFIG_FILES), help="only score questions in this VSI-Bench config")
    args = parser.parse_args()
    summary = summarize(args.predictions, args.subset)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
