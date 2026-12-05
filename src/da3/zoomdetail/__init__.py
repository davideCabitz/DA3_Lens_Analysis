"""Zoom-detail demos (docs/ZOOM_DETAIL.md), after enhancement #5 (ZoomNest) failed its gate Z1.

#5 showed that DA3 itself turns no extra pixels into finer depth. These demos test whether the zoomed photos add
detail *outside* DA3, with DA3 as the starting point:

* 3a  3D Gaussian Splatting (gsplat) started from DA3's cameras and points, trained with / without the zoomed photos,
      next to the same training started from COLMAP (`gs.py`). Scored on the held-out 2x photos (PSNR / SSIM / LPIPS).
* 3b  COLMAP multi-view stereo on the full-resolution photos, with / without the zoomed photos, next to DA3's own point
      cloud (`colmap_io.py`). Scored GT-free: the held-out 2x photos are re-predicted by warping other photos through
      each arm's geometry (`warp.py`).

* 3c  A new capture (docs/FAR_ZOOM.md): far photos + 2x / 5x photos of details + close-range reference photos. 3DGS,
      MVS and DA3 with / without the zoomed photos and with virtual zoom views; held-out zoomed photos and geometry
      against the reference (`refgeom.py`).

None is an enhancement of DA3 (the methods are published; docs/ZOOM_DETAIL.md §6): they are demos, reported as such.
Modules: `photos` (photo set, EXIF intrinsics, hold-out; flat and far + zoom layouts), `geom` (cameras, Sim(3), paths,
SE(3) deltas), `da3pass` (DA3 cameras and point cloud), `colmap_io` (pycolmap SfM with fixed EXIF intrinsics, dense
MVS), `gs` (gsplat training, test-view pose refinement, PLY export), `imagemetrics` (PSNR / SSIM / LPIPS), `warp`
(point splatting, the GT-free warp test), `refgeom` (detail regions, scores against the reference, sign tests).
"""
