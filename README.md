# Camera-Motion-Aware Token Reuse for Codec-Based Video LMs

COS 429 final project.

## Problem

Codec-based video language models save compute by reusing what the video codec already knows. Motion vectors and residuals show which parts of a frame changed since the last keyframe, so only those parts need new visual tokens.

Camera motion breaks this. In egocentric video, the camera is always moving. Every motion vector is nonzero and residuals are large across the whole frame, even when nothing in the scene has changed. The model then re-encodes content it has already seen, and the codec saves almost nothing.

## Idea

Most of the motion in such a frame is the camera's own motion. We estimate it with a single global homography, remove it, and then check which patches still differ.

- **Unchanged after compensation:** the content was already seen. Reuse the cached tokens.
- **Newly revealed:** the patch maps outside the keyframe. Encode it.
- **Still different after compensation:** something in the scene actually moved or changed. Encode it.

This sits before token computation. Methods like Matryoshka-style token compression shrink tokens after they've been computed; here we decide whether to compute them at all.

## Pipeline

1. **Keyframe.** Encode keyframe 1 with the vision encoder and cache its patch tokens.
2. **Codec signals.** Get motion vectors and residuals from the compressed stream for keyframe 1 → frame *t*.
3. **Global motion.** Treat motion vectors as point correspondences. Fit a homography *H* with RANSAC, which repeatedly samples minimal 4-point sets and refits on the vectors that agree.
4. **Compensate.** Warp the keyframe into frame *t* with *H*. Then label each patch of frame *t*:
   - *unseen*: it maps outside the keyframe bounds
   - *changed*: its absolute pixel difference from the warped keyframe exceeds a threshold
   - *static*: everything else
5. **Encode selectively.** Compute tokens only for unseen and changed patches. Reuse cached tokens for static patches.

## Open questions

- **Parallax.** A homography is exact only for pure camera rotation or a flat scene. When the camera translates, as it does in walking egocentric video, nearby objects shift relative to the background and leave residuals that look like real change. Options: a tuned threshold, several local homographies, or accepting the extra tokens.
- **Noisy motion vectors.** Codecs choose motion vectors to save bits, not to track true motion, so they're unreliable in flat or repetitive texture. RANSAC handles outliers; blocks with high residuals can also be filtered out before fitting.
- **Mapping tokens across frames.** After warping, a static patch in frame *t* usually covers a non-integer offset, and possibly a different scale, on the keyframe's patch grid. Options:
  - snap to the nearest cached patch
  - interpolate between cached tokens
  - keep all tokens in keyframe coordinates (a growing panorama) and position-encode new patches there
- **Contextual tokens.** ViT tokens depend on neighbouring patches through attention, so a cached token is only an approximation once its neighbours change.
- **Keyframe refresh.** Chained homographies drift and keyframe overlap shrinks. Start a new keyframe when the reused fraction falls below a threshold.

## Evaluation (planned)

- **Efficiency:** the fraction of patches or tokens skipped, overall and on clips with heavy camera motion.
- **Accuracy:** downstream egocentric video QA (e.g. EgoSchema, Ego4D) at a matched token budget.
- **Baselines:**
  - encode every frame in full
  - codec-based gating without motion compensation (CoPE-VideoLM / Gated Residual Tokenization style)

## Related work

- MageVL
- CoPE-VideoLM
- Gated Residual Tokenization / DIVE-Bench
- Matryoshka-style token compression
