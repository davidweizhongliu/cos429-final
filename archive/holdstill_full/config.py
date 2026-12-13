"""Settings for HoldStill's Step 2 (homography fitting, trust, and the redundancy test) and Step 3 (epipole).

Fitting and trust are separate on purpose: results/homography/ caches depend only on FitConfig (and the source
geometry they were fitted from); TrustConfig is applied when results are loaded, so changing a trust threshold never
requires refitting.

Values marked PLACEHOLDER are starting points, to be tuned on dev videos only (holdstill/splits/dev_videos.txt),
never on held-out ones.
"""
import os
from dataclasses import asdict, dataclass


def _plain(d: dict) -> dict:
    return {k: list(v) if isinstance(v, tuple) else v for k, v in d.items()}


@dataclass(frozen=True)
class FitConfig:
    """How homographies are fitted (holdstill/homography.py). Changing any of these invalidates cached fits."""
    ransac_threshold_px: float = 2.0  # PLACEHOLDER. Max reprojection error (original-video pixels) for an inlier.
    ransac_max_iters: int = 2000
    ransac_confidence: float = 0.999
    method: str = "ransac"  # "ransac" (cv2.RANSAC) or "magsac" (cv2.USAC_MAGSAC, MAGSAC++); see homography.py
    min_points: int = 16  # fewer correspondences (8x8 sub-blocks) than this: don't fit at all
    coverage_grid: tuple = (4, 4)  # (rows, cols) cells for inlier_cell_coverage (a recorded metric, so fit-side)
    cell_min_mb_fraction: float = 0.25  # a cell counts as covered if this share of its macroblocks holds an inlier

    def to_dict(self) -> dict:
        return _plain(asdict(self))


@dataclass(frozen=True)
class TrustConfig:
    """Whether a fitted per-frame homography, and a chain of them, is trusted. Applied at load time."""
    # --- per frame (homography.trust_failures / is_trusted) ---
    min_inliers: int = 100  # PLACEHOLDER. Inlier sub-blocks (8x8 px each).
    min_inlier_ratio: float = 0.5  # PLACEHOLDER. Inliers / correspondences.
    min_cell_coverage: float = 0.5  # PLACEHOLDER. Share of coverage-grid cells covered ("matches from all over").
    min_inlier_coverage: float = 0.3  # PLACEHOLDER. Share of all macroblocks holding an inlier.
    max_median_error_px: float = 2.0  # PLACEHOLDER. Median reprojection error over all correspondences.
    max_median_inlier_error_px: float = 1.0  # PLACEHOLDER. Median reprojection error over inliers.
    det_range: tuple = (0.67, 1.5)  # PLACEHOLDER. Area scale between consecutive frames.
    max_perspective: float = 0.1  # PLACEHOLDER. Max |w - 1| at the frame corners (projective distortion).
    # --- chained transforms (homography.chain_homographies) ---
    chain_det_range: tuple = (0.1, 10.0)  # area scale of the whole chain
    chain_max_cond: float = 1e6  # condition number of the 3x3 matrix in coordinates normalised to [-1, 1]
    chain_max_perspective: float = 0.5  # max |w - 1| at the frame corners; corners must also keep w > 0

    def to_dict(self) -> dict:
        return _plain(asdict(self))


@dataclass(frozen=True)
class RedundancyConfig:
    """When a patch Mage-VL picked counts as already seen (holdstill/redundancy.py). Nothing is cached from these.

    Distances are in fractions of a Mage patch width (so they do not depend on the video resolution); photometric
    errors are in grey levels of the original video (Y, Cr, Cb, 0-255).
    """
    # --- seen map ---
    chain_mode: str = "relaxed"  # "strict": every consecutive-frame step trusted; "relaxed": steps only need to be valid
    across_groups: bool = True  # what the model saw in earlier groups counts as seen (Mage's token order is in time)
    max_sources: int = 64  # most recent seen frames considered (newest first)
    max_source_age: int = 90  # PLACEHOLDER. Frames; older sources are forgotten (limits drift). 0 = no limit.
    seen_geometry: str = "chain"  # experiment: "chain" (codec steps chained, as above) or "direct_sift" (each source
    # mapped straight to the frame by SIFT matches between the two frames, partner-style; sift_geometry.py settings)
    fallback: str = "none"  # "orb_magsac": when the codec-vector step fails, try ORB + MAGSAC between the two frames
    # (c) + (d) already in view and already shown to the model, by ONE source (all checks use that same source)
    min_seen_fraction: float = 0.95  # PLACEHOLDER. Share of the patch's pixels covered by that source.
    max_candidates: int = 3  # sources tried per patch (newest first); the first that passes every check is used
    # (b) looks the same, against the same source, at the same (best) small shift
    photometric_anchor: str = "homography"  # where the patch is compared: "homography" (the source warped by its
    #                                         homography) or "codec" (Step 3: tracked back along the codec vectors, so
    #                                         static content off the homography's plane is compared where it really was)
    max_compensation: float = 1.0  # codec anchor: larger offsets from the homography's position are not used (patches)
    photometric_max_shift: float = 0.1  # PLACEHOLDER. Patches; same tolerance as the motion check
    photometric_mean: str = "global"  # exposure: remove the frame-level offset ("global", robust median over the
    #                                   source's whole overlap), the patch's own mean ("patch", v1), or nothing
    max_photometric_mae: float = 8.0  # PLACEHOLDER. Mean |dY| over the patch
    max_cell_mae: float = 16.0  # PLACEHOLDER. Mean |dY| in each of 3x3 cells of the patch (a small local change)
    max_chroma_mae: float = 6.0  # PLACEHOLDER. Mean |dCr| and |dCb| (a colour change of equal brightness)
    max_local_mean_difference: float = 6.0  # PLACEHOLDER. |mean dY| left after the global offset (a local light)
    min_detail_ratio: float = 0.7  # PLACEHOLDER. Seen pixels' mean |luma gradient| / the patch's: lower = the seen
    #                                copy is blurrier (lost detail) -> "detail_lost"
    min_detail_level: float = 3.0  # PLACEHOLDER. Patches with a mean |luma gradient| below this are flat: not checked
    max_global_offset: float = 30.0  # larger frame-level offsets are not corrected
    # (a) moved the way the camera moved, on every consecutive-frame step from that source to the patch
    min_mv_coverage: float = 0.5  # a step is "known" if this share of the patch's sample points has an inter vector
    min_known_steps: float = 0.8  # PLACEHOLDER. Share of steps that must be known (missing vectors = unknown, not 0)
    max_motion_residual: float = 0.1  # PLACEHOLDER. |vector - homography|, in patches, for a point to count as still
    motion_rule: str = "any_step_share"  # "any_step_share": a step is bad if more than max_moving_share of the
    #                                      patch's points moved; at most max_bad_steps bad steps.
    #                                      "median_quantile" (v1): per-step median, motion_step_quantile over steps
    motion_reference: str = "homography"  # "local": relative to the median residual of the surrounding cells;
    #                                       "epipolar+local": epipolar where the frame has a valid epipole, else local;
    #                                       "epipolar" (Step 3, Ablation 2): only the part off the epipolar line,
    #                                       on frames with a valid epipole (holdstill/epipolar.py); Step 2 elsewhere
    #                                       "fundamental" (alternative Step 3, lazy only): Sampson distance to the
    #                                       frame's codec-fitted F (MAGSAC++), on frames with a valid F; Step 2 elsewhere
    motion_window: int = 7  # cells (8 px) per side of the "local" neighbourhood
    epipole_fit: str = "eager"  # "eager": every frame's epipole up front (cached per video); "lazy" ("epipolar"
    #                             reference only): first the homography motion check; only patches that fail it
    #                             (with enough known steps) are re-checked, at their bad steps, fitting those frames'
    #                             epipoles on demand. Same decisions: the epipolar residual is never above Step 2's
    #                             (same vectors), so the homography pass already decides every patch that passes it
    max_moving_share: float = 0.25  # PLACEHOLDER
    max_bad_steps: int = 0  # PLACEHOLDER
    motion_step_quantile: float = 0.9  # median_quantile rule only
    # --- decision ---
    unit: str = "block"  # what is dropped: Mage's 2x2 "block" (one token; only if all its patches are redundant)
    short_circuit: bool = True  # stop at the first failed condition (False: evaluate all, for diagnostics)

    def to_dict(self) -> dict:
        return _plain(asdict(self))


@dataclass(frozen=True)
class EpipolarConfig:
    """Step 3 (holdstill/epipolar.py): per-frame epipole from the homography's residual vectors (plane + parallax).
    Changing any of these invalidates cached fits (results/epipolar/)."""
    # which residuals are parallax evidence
    min_residual_px: float = 3.0  # PLACEHOLDER. Below this the homography explains the vector (its RANSAC threshold is 2;
    #                               3 px: residual directions less noisy, 17% vs 13% frames usable on 5 dev videos)
    max_residual_px: float = 24.0  # PLACEHOLDER. About one patch per frame: larger residuals are gross errors/fast objects
    coherence_px: float = 1.0  # PLACEHOLDER. A residual must agree with the median residual of its 3x3 neighbours
    min_neighbours: int = 4  # ... computed from at least this many neighbouring 8x8 cells with a vector
    # RANSAC on residual lines (two lines meet at a candidate epipole)
    ransac_iters: int = 500
    max_angle_deg: float = 10.0  # PLACEHOLDER. Inlier: the residual is within this angle of the line to the epipole
    seed: int = 0
    # whether this frame's epipole is used (otherwise: Step 2 alone)
    min_outliers: int = 40  # PLACEHOLDER. Fewer coherent outliers: not enough parallax evidence
    min_inlier_ratio: float = 0.6  # PLACEHOLDER. Inliers / coherent outliers
    coverage_grid: tuple = (4, 4)
    min_cell_points: int = 3  # a cell is covered with at least this many inliers
    min_cell_coverage: float = 0.375  # PLACEHOLDER. Share of cells covered ("lines from all over the frame")
    max_median_angle_deg: float = 4.0  # PLACEHOLDER. Median inlier angle
    min_line_spread: float = 0.02  # PLACEHOLDER. 2nd / 1st singular value of the (normalised) inlier lines: all
    #                                lines alike means any point on them fits (degenerate)
    # use of a valid epipole
    near_epipole_px: float = 16.0  # closer than this to a finite epipole the line direction is undefined: use |r|

    def to_dict(self) -> dict:
        return _plain(asdict(self))


@dataclass
class FundamentalConfig:
    """Alternative Step 3 (holdstill/epipolar.py, fit_fundamental): F from all of a frame's codec correspondences
    (frame t-1 -> t) with OpenCV USAC_MAGSAC, independent of Step 2's homography; Sampson distance as the motion
    residual. Compared with the residual-line epipole (EpipolarConfig) by check_fundamental.py."""
    threshold_px: float = 1.0  # PLACEHOLDER. MAGSAC++ threshold (codec vectors are quarter-pel; H's RANSAC uses 2)
    confidence: float = 0.999
    max_iters: int = 2000
    min_points: int = 40  # fewer correspondences: no fit
    # parallax evidence among the F-inliers: Step 2's homography residual in the same band as the epipole estimator
    min_parallax_px: float = 3.0  # PLACEHOLDER
    max_parallax_px: float = 24.0  # PLACEHOLDER
    min_parallax_inliers: int = 40  # PLACEHOLDER. Fewer: plane or pure rotation, F undetermined (degenerate)
    coherent_parallax: bool = True  # evidence must agree with its 3x3 neighbours (EpipolarConfig.coherence_px)
    coverage_grid: tuple = (4, 4)
    min_cell_points: int = 3
    min_cell_coverage: float = 0.375  # PLACEHOLDER. Parallax inliers from all over the frame (not one object)

    def to_dict(self) -> dict:
        return _plain(asdict(self))


HOMOGRAPHY_FIT = FitConfig(method=os.environ.get("HOLDSTILL_HOMOGRAPHY_METHOD", "ransac"),
                           ransac_threshold_px=float(os.environ.get("HOLDSTILL_HOMOGRAPHY_THRESHOLD", 2.0)))
HOMOGRAPHY_TRUST = TrustConfig()
REDUNDANCY = RedundancyConfig()
EPIPOLAR = EpipolarConfig()
FUNDAMENTAL = FundamentalConfig()
