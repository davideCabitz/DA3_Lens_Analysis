"""Enhancement #5: ZoomNest, the photographer's zoom as a 3D fovea (docs/ZOOMNEST.md).

Measured starting point (#4, plan v3): DA3's depth detail follows the tokens spent on an object, not
pixel sharpness, and a pass is self-consistent only at one angular resolution (F1). ZoomNest,
training-free: where the photographer zoomed, run DA3 a second time on that region only, over every
photo that sees it, all at ONE angular resolution (virtual zoom cameras rendered from the full-resolution
photos), and nest that reconstruction into the released one through the cameras the two levels share.
With no zoomed photo it returns the released output bit-identically.
"""

from .fusion import frame_depth, fused_points, level2_entries
from .geometry import depth_along_rays, fixed_focal_view, project, rotated_view, unproject, zoom_w2c
from .nest import block_nest, view_nest
from .protocol import load_plan, make_zoomed, norm_key, scene_for
from .roi import ROI, merge_rois, roi_from_zoomed
from .spec import ARMS, LEVEL2_ARMS, PROTOCOL_INPUT, ZoomNestSpec
from .views import L2View, plan_level2, render_level2, source_valid, tile_offsets

__all__ = [
    "ARMS", "LEVEL2_ARMS", "PROTOCOL_INPUT", "ROI", "L2View", "ZoomNestSpec", "block_nest", "depth_along_rays",
    "fixed_focal_view", "frame_depth", "fused_points", "level2_entries", "load_plan", "make_zoomed", "merge_rois",
    "norm_key", "plan_level2", "project", "render_level2", "roi_from_zoomed", "rotated_view", "scene_for",
    "source_valid", "tile_offsets", "unproject", "view_nest", "zoom_w2c",
]
