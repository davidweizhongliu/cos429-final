"""Settings for HoldStill: Step 2 (codec-vector homographies, trust, the redundancy test) and Step 3 (F refinement).

Fitting and trust are separate on purpose: results/homography/ caches depend only on FitConfig (and the source
geometry they were fitted from); TrustConfig is applied when results are loaded, so changing a trust threshold never
requires refitting.

All values were chosen on the 55 dev videos only (evaluation/splits/dev_videos.txt), never on held-out ones. This is
the evaluated setting "sweep A": a 2x2 block is dropped when at least 3 of its 4 patches are redundant.
"""
from dataclasses import asdict, dataclass, replace


def _plain(d: dict) -> dict:
    return {k: list(v) if isinstance(v, tuple) else v for k, v in d.items()}


@dataclass(frozen=True)
class FitConfig:
    """How per-frame homographies are fitted (holdstill/homography.py, OpenCV RANSAC). Changing any of these
    invalidates cached fits."""
    ransac_threshold_px: float = 2.0  # max reprojection error (original-video pixels) for an inlier
    ransac_max_iters: int = 2000
    ransac_confidence: float = 0.999
    min_points: int = 16  # fewer correspondences (8x8 sub-blocks) than this: don't fit at all
    coverage_grid: tuple = (4, 4)  # (rows, cols) cells for inlier_cell_coverage (a recorded metric, so fit-side)
    cell_min_mb_fraction: float = 0.25  # a cell counts as covered if this share of its macroblocks holds an inlier

    def to_dict(self) -> dict:
        return _plain(asdict(self))


@dataclass(frozen=True)
class TrustConfig:
    """Per-frame trust of a fitted homography (recorded, reported) and the checks on chained transforms (used)."""
    # --- per frame (homography.trust_failures / is_trusted) ---
    min_inliers: int = 100  # inlier sub-blocks (8x8 px each)
    min_inlier_ratio: float = 0.5  # inliers / correspondences
    min_cell_coverage: float = 0.5  # share of coverage-grid cells covered ("matches from all over")
    min_inlier_coverage: float = 0.3  # share of all macroblocks holding an inlier
    max_median_error_px: float = 2.0  # median reprojection error over all correspondences
    max_median_inlier_error_px: float = 1.0  # median reprojection error over inliers
    det_range: tuple = (0.67, 1.5)  # area scale between consecutive frames
    max_perspective: float = 0.1  # max |w - 1| at the frame corners (projective distortion)
    # --- chained transforms (homography.chain_homographies, check_transform) ---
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
    # --- seen map (sources carried with chained codec homographies; a step only needs to be valid, not trusted) ---
    max_sources: int = 64  # most recent seen frames considered (newest first)
    max_source_age: int = 90  # frames; older sources are forgotten (limits drift)
    # (c) + (d) already in view and already shown to the model, by ONE source (all checks use that same source)
    min_seen_fraction: float = 0.95  # share of the patch's pixels covered by that source
    max_candidates: int = 3  # sources tried per patch (newest first); the first that passes every check is used
    # (b) looks the same, against the same source, at the same (best) small shift, after removing the frame-level
    #     exposure offset between the two frames
    photometric_max_shift: float = 0.1  # patches
    max_photometric_mae: float = 12.0  # mean |dY| over the patch
    max_cell_mae: float = 16.0  # mean |dY| in each of 3x3 cells of the patch (a small local change)
    max_chroma_mae: float = 6.0  # mean |dCr| and |dCb| (a colour change of equal brightness)
    max_local_mean_difference: float = 6.0  # |mean dY| left after the global offset (a local light)
    min_detail_ratio: float = 0.5  # seen pixels' mean |luma gradient| / the patch's: lower = the seen copy is
    #                                blurrier (lost detail) -> "detail_lost"
    min_detail_level: float = 3.0  # patches with a mean |luma gradient| below this are flat: not checked
    max_global_offset: float = 30.0  # larger frame-level offsets are not corrected
    # (a) moved the way the camera moved, on every consecutive-frame step from that source to the patch
    min_mv_coverage: float = 0.5  # a step is "known" if this share of the patch's sample points has an inter vector
    min_known_steps: float = 0.5  # share of steps that must be known (missing vectors = unknown, not 0)
    max_motion_residual: float = 0.3  # |vector - camera motion|, in patches, for a point to count as still
    max_moving_share: float = 0.25  # a step is bad if more than this share of the patch's points moved
    max_bad_steps: int = 0  # bad steps allowed (0: a single bad step keeps the patch)
    # Step 3: where the homography motion check fails, re-check those steps against the frame's codec-fitted F
    # (holdstill/fundamental.py), fitted lazily; False = Step 2 alone (the ablation)
    step3: bool = True
    # the dropped unit is Mage's 2x2 block (one token): dropped if at least this share of its picked patches is
    # redundant (0.75: 3 of 4; the block's other patch is dropped with it)
    min_block_redundant_share: float = 0.75

    def to_dict(self) -> dict:
        return _plain(asdict(self))


@dataclass(frozen=True)
class FundamentalConfig:
    """Step 3 (holdstill/fundamental.py): F from all of a frame's codec correspondences (frame t-1 -> t) with OpenCV
    USAC_MAGSAC (MAGSAC++), independent of Step 2's homography; Sampson distance as the motion residual."""
    threshold_px: float = 1.0  # MAGSAC++ threshold (codec vectors are quarter-pel; H's RANSAC uses 2)
    confidence: float = 0.999
    max_iters: int = 2000
    min_points: int = 40  # fewer correspondences: no fit
    # parallax evidence: Step 2's homography residual in [min_parallax_px, max_parallax_px]; the same band is the only
    # one where the Sampson distance replaces the homography residual
    min_parallax_px: float = 3.0  # below: the homography explains the vector (its RANSAC threshold is 2)
    max_parallax_px: float = 24.0  # above (about one patch per frame): gross errors / fast objects
    min_parallax_inliers: int = 40  # fewer: plane or pure rotation, F undetermined (degenerate)
    # evidence must agree with its 3x3 neighbours: isolated codec noise does not constrain F
    coherence_px: float = 1.0  # max distance from the median residual of the neighbouring 8x8 cells
    min_neighbours: int = 4  # ... computed from at least this many neighbouring cells with a vector
    coverage_grid: tuple = (4, 4)
    min_cell_points: int = 3
    min_cell_coverage: float = 0.375  # parallax inliers from all over the frame (not one object)

    def to_dict(self) -> dict:
        return _plain(asdict(self))


HOMOGRAPHY_FIT = FitConfig()
HOMOGRAPHY_TRUST = TrustConfig()
REDUNDANCY = RedundancyConfig()
FUNDAMENTAL = FundamentalConfig()


def redundancy(step2_only: bool = False) -> RedundancyConfig:
    """The evaluated settings: sweep A (Step 2 + Step 3), or its ablation without Step 3."""
    return replace(REDUNDANCY, step3=False) if step2_only else REDUNDANCY
