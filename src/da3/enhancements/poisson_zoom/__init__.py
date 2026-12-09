"""Enhancement #6: poisson_zoom, gradient-domain transfer of the zoomed detail (docs/POISSON_ZOOM.md).

Measured starting point (#5, ZOOMNEST.md §14): replacing a frame's depth by the nested level-2 depth lost fine
structure, 60% of the extra error at the level-2 / level-1 borders, and DA3 read the level-2 focal short. #6 keeps #5's
level-1 and level-2 passes and transfers only the level-2 depth *differences* into the frame with a screened Poisson
solve, the level-1 depth fixed on the boundary (training-free). The same diagnostic also measured that the level-2
pass carries no extra detail on its own pixels (1.005 [0.958, 1.063]), which bounds the gain near zero: gate P0 tests
the method on #5's stored setting before anything else runs. The idea of Poisson fusion of high-resolution depth
gradients is published (Dai et al., AAAI 2023); #6 is an application to real zoomed photos in a multi-view setting.
With no zoomed photo it returns the released output bit-identically.
"""

from .adapter import PoissonZoomAPI, virtual_photo
from .fuse import FrameFusion, fuse_frame, guidance, poisson_depth_at, upsample_factor
from .solver import screened_poisson
from .spec import ARMS, BASE_ARM, PROTOCOL_INPUT, PoissonZoomSpec

__all__ = ["ARMS", "BASE_ARM", "PROTOCOL_INPUT", "FrameFusion", "PoissonZoomAPI", "PoissonZoomSpec", "fuse_frame",
           "guidance", "poisson_depth_at", "screened_poisson", "upsample_factor", "virtual_photo"]
