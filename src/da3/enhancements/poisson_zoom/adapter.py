"""Benchmark adapter of enhancement #6 (poisson_zoom, docs/POISSON_ZOOM.md) on the released Sec. 6 harness.

Level 1 and level 2 are enhancement #5's pipeline, unchanged (`ZoomNestAPI`, the +zoom protocol and its frozen plans;
arm `zoomnest_gtcam` for pz_gtcam*, `zoomnest` for pz*). What #6 changes:

* the virtual-zoom control (arms *_virtual): the level-2 views are rendered from every photo degraded to the wide
  frames' angular resolution at level 1 (area-downsampled to its level-1 size / its zoom factor, bicubic back to its
  full size). Same views, same tokens, same level 1; only the real extra pixels are gone;
* the frames' depth: export="level1" gives the harness the level-1 depth (gate P0 fuses post hoc from the meta file,
  so one inference serves every lambda); export="poisson" gives it the gradient-domain fusion (fuse.py).

Cameras are level 1's in every arm, so pose metrics equal those of #5's arm. With no zoomed photo the output is the
released adapter's, bit-identical (inherited from ZoomNestAPI; tests and `poisson_zoom_eval.py parity`).
"""

from __future__ import annotations

import numpy as np

from da3.enhancements.zoomnest.adapter import ZoomNestAPI
from da3.enhancements.zoomnest.metrics import l2_entries_from_meta, rois_from_meta
from da3.enhancements.zoomnest.spec import ZoomNestSpec

from .fuse import fuse_frame
from .spec import PoissonZoomSpec


def virtual_photo(photo, hw1, zoom: float):
    """The photo with only the angular resolution of the wide frames at level 1: area-downsample to hw1 / zoom
    (hw1 = its level-1 processed size), then bicubic back to its full size."""
    import cv2

    H, W = photo.shape[:2]
    h = max(1, int(round(int(hw1[0]) / max(float(zoom), 1.0))))
    w = max(1, int(round(int(hw1[1]) / max(float(zoom), 1.0))))
    if h >= H and w >= W:
        return photo
    small = cv2.resize(photo, (w, h), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)


class PoissonZoomAPI(ZoomNestAPI):
    def __init__(self, model, device="cuda", spec: PoissonZoomSpec | None = None, use_ray_pose: bool = False,
                 amp: bool = True, skip_existing: bool = False):
        spec = spec or PoissonZoomSpec()
        super().__init__(model, device, spec=ZoomNestSpec(arm=spec.base_arm, plan=spec.plan, res=spec.res),
                         use_ray_pose=use_ray_pose, amp=amp, skip_existing=skip_existing)
        self.pz = spec

    def level2_photos(self, photos, zooms, hw1):
        if not self.pz.virtual:
            return photos
        return [virtual_photo(p, hw1[i], zooms[i]) for i, p in enumerate(photos)]

    def run_photos(self, photos, zooms, n_export: int, ref_view_strategy: str = "first", gt=None) -> dict:
        r = super().run_photos(photos, zooms, n_export, ref_view_strategy, gt=gt)
        meta = r["meta"]
        meta["pz_spec"] = self.pz.to_text()
        if "depth1" not in meta:                     # no zoomed photo: the released output, untouched
            return r
        depth1 = np.asarray(meta["depth1"], np.float32)
        out = [depth1[i] for i in range(n_export)]
        if self.pz.export == "poisson" and "l2_src" in meta:
            rois = rois_from_meta(meta)
            infos = {}
            for i in range(n_export):
                own = l2_entries_from_meta(meta, src=i, exact=self.pz.cameras == "exact")
                fus = fuse_frame(depth1[i], meta["K1"][i], meta["w2c1"][i], rois, own, lam=self.pz.lam,
                                 tau=self.pz.tau, max_upsample=self.pz.max_upsample,
                                 max_unknowns=self.pz.max_unknowns, direct_max=self.pz.direct_max)
                if fus is not None:
                    out[i] = fus.export(depth1[i])
                    infos[i] = fus.info
            meta["pz_info"] = repr(infos)
        r["pred"]["depth"] = np.stack(out).astype(np.float32)
        return r


__all__ = ["PoissonZoomAPI", "virtual_photo"]
