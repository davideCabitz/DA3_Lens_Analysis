"""Enhancement #9, zoom_tto (docs/ZOOM_TTO.md): per-scene test-time optimisation of a coarse, bounded, edge-clamped
log-depth residual on each zoomed photo's grid, fitted by census + early DINOv2-feature reprojection into the other
frames' full-resolution photos (min over neighbours, TV regulariser, optional per-neighbour pose refinement), then
transferred into the source frame's level-1 depth. Training-free; no zoomed photo (or iters = 0) = level 1 exactly.
The virtual control runs the same optimisation from a zoom view rendered from the frame's level-1 pixels.
Prior art: test-time depth / multi-view photometric refinement (e.g. CVD, Luo et al. SIGGRAPH 2020; census in stereo
matching) - the claim, if any, is the real-vs-virtual zoom test, not the operator.
"""

from .spec import ARMS, PROTOCOL_INPUT, ZoomTTOSpec
from .tto import TTOConfig, census, optimize, project, so3_exp

__all__ = ["ARMS", "PROTOCOL_INPUT", "TTOConfig", "ZoomTTOSpec", "census", "optimize", "project", "so3_exp"]
