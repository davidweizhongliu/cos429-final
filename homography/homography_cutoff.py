"""Homography demotion, step 4: the video's cutoff and which blocks are demoted.

Eligible blocks: in view, of a frame with a valid homography, with a finite D. Per video: Otsu over the eligible
blocks' D (or log1p D), the demote-nothing fallbacks (too few blocks, no spread, low separation), and the optional
ceiling in grey levels. Demoted = eligible and at or below the cutoff (compared in the transformed space).
"""

import numpy as np

from homography_settings import TRANSFORMS


def transform(values, name: str):
    values = np.asarray(values, np.float64)
    return np.log1p(values) if name == "log1p" else values


def untransform(value: float, name: str) -> float:
    return float(np.expm1(value)) if name == "log1p" else float(value)


def otsu(d_values, name: str) -> dict:
    """Otsu on D (grey levels) or log1p(D). threshold is in the transformed space, cutoff_grey in grey levels."""
    from skimage.filters import threshold_otsu

    x = transform(d_values, name)
    out = {"transform": name, "n": int(x.size)}
    if x.size == 0:
        return {**out, "reason": "no_blocks"}
    if float(np.ptp(x)) == 0.0:
        return {**out, "reason": "constant"}
    t = float(threshold_otsu(x, nbins=256))
    low = x <= t
    w0 = float(low.mean())
    sep = 0.0 if w0 in (0.0, 1.0) else w0 * (1 - w0) * (x[low].mean() - x[~low].mean()) ** 2 / x.var()
    return {**out, "threshold": t, "cutoff_grey": untransform(t, name), "separation": float(sep),
            "n_low": int(low.sum())}


def decide(d_eligible: np.ndarray, s: dict) -> dict:
    """The frozen demotion rule for one video: Otsu, fallbacks, optional ceiling. Returns the decision, including
    `threshold` (transformed space) when blocks are to be demoted, else `fallback`."""
    o = otsu(d_eligible, s["transform"])
    dec = {"otsu": o, "min_separation": s["min_separation"], "min_blocks": s["min_blocks"], "ceiling": s["ceiling"]}
    if o["n"] < s["min_blocks"]:
        return {**dec, "fallback": "few_blocks"}
    if "reason" in o:
        return {**dec, "fallback": o["reason"]}
    if o["separation"] < s["min_separation"]:
        return {**dec, "fallback": "low_separation"}
    t = o["threshold"]
    capped = False
    if s["ceiling"] is not None:
        tc = float(transform(s["ceiling"], s["transform"]))
        capped = tc < t
        t = min(t, tc)
    return {**dec, "fallback": None, "threshold": t, "cutoff_grey": untransform(t, s["transform"]),
            "ceiling_applied": capped}


def mark_eligible(rows: list, blocks_hw) -> np.ndarray:
    """Sets every row's `eligible` mask and an empty `demoted` mask; returns the eligible blocks' D values."""
    for r in rows:
        r["eligible"] = (r["status"] == "ok") & r["in_view"] & np.isfinite(r["D"])
        r["demoted"] = np.zeros(blocks_hw, bool)
    return np.concatenate([r["D"][r["eligible"]] for r in rows]) if rows else np.zeros(0, np.float32)


def demote(rows: list, d_eligible: np.ndarray, s: dict) -> dict:
    """Step 4 for one video. measure: Otsu on both transforms, logged only, nothing demoted. demote: the frozen rule;
    unless it falls back, each row's `demoted` = eligible and at or below the cutoff. Returns the decision."""
    if s["mode"] == "measure":
        return {"mode": "measure", "otsu": {name: otsu(d_eligible, name) for name in TRANSFORMS}}
    decision = {"mode": "demote", **decide(d_eligible, s)}
    if decision["fallback"] is None:
        t = decision["threshold"]
        for r in rows:
            with np.errstate(invalid="ignore"):
                r["demoted"] = r["eligible"] & (transform(r["D"], s["transform"]) <= t)
    return decision
