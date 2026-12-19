#!/usr/bin/env python
"""Codec build subprocess for HoldStill's fixed budget: the evaluation/codec_logging.py launcher
with mode "holdstill_fixed" registered (holdstill/fixed.py). Same command line as codec_logging.py's own
(`<engine> [--epipen-homography <settings json>] <cv-preinfer arguments>`); codec_logging.reroute starts it in place of
codec_logging.py once fixed.register has run in the evaluating process.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "holdstill"), str(REPO / "evaluation")]

import codec_logging  # noqa: E402
import fixed  # noqa: E402

if __name__ == "__main__":
    fixed.register(codec_logging, launcher=False)
    codec_logging.main()
