"""Loader for eval_settings.yaml, the settings every evaluation run shares (edit values there, not here)."""

from pathlib import Path

import yaml

_S = yaml.safe_load((Path(__file__).resolve().parent / "eval_settings.yaml").read_text())

EVALUATION = _S["evaluation"]
STATISTICS = _S["statistics"]
