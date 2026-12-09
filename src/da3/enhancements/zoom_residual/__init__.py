"""Enhancement #7, zoom_residual (docs/ZOOM_RESIDUAL.md): the released DA3 frozen, plus a small trained head that
reads a zoomed view (its pixels and frozen DINOv2 features) together with the wide pass and predicts a bounded,
gated log-depth residual on the zoom view's grid, tapered to zero at the zoom view's edge.

Zero-initialised output: an untrained head, or a scene with no zoomed photo, gives the released output
bit-identically. The control arm `*_virtual` trains and runs the same head on zoom views rendered from the wide
image (same field of view and tokens, no real extra pixels): a gain must be Real > Virtual > Wide.

Bound to keep in mind (#5, ZOOMNEST.md §14): a second frozen DA3 pass on the zoom view had no extra detail on its own
pixels (1.005 [0.958, 1.063]); the head is the first place in this project where the zoomed pixels are read by
something trained to use them. Prior art: guided depth super-resolution / RGB-guided refinement (e.g. PatchFusion,
Boosting monocular depth) - the novelty claimed is the real-vs-virtual zoom test inside a multi-view model, not the
operator.
"""

from .head import ResidualHead, taper
from .loss import zoom_loss
from .model import ZoomResidual, apply_delta, log_focal_ratio, sample_delta, zoom_grid_coords
from .spec import ARMS, PROTOCOL_INPUT, ZoomResidualSpec

__all__ = ["ARMS", "PROTOCOL_INPUT", "ResidualHead", "ZoomResidual", "ZoomResidualSpec", "apply_delta",
           "log_focal_ratio", "sample_delta", "taper", "zoom_grid_coords", "zoom_loss"]
