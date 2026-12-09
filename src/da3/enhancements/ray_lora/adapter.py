"""Benchmark adapter of enhancement #8 (ray_lora, docs/RAY_LORA.md §7) on #5's "+zoom" protocol.

One released-style pass over frames + zoomed photos (#5's level 1, no level 2) with the trained adapter switched on
and the ray embedding given each photo's KNOWN intrinsics (the plan's GT intrinsics of the frames and the exact
telephoto intrinsics of the zoomed photos, mapped to the processed pixels). *_virtual: the zoomed photos are replaced
by #6's virtual-zoom control before anything else. With no zoomed photo (or no adapter) the adapter is switched off:
the released output bit-identically.
"""

from __future__ import annotations

import numpy as np

from da3.enhancements.lens.geometry import transform_K
from da3.enhancements.lens.inference import released_batch
from da3.enhancements.poisson_zoom.adapter import virtual_photo
from da3.enhancements.zoom_residual.adapter import _Level1Spec
from da3.enhancements.zoomnest.adapter import ZoomNestAPI

from .attach import enabled, is_attached, load_adapter, set_rays
from .spec import RayLoraSpec


class RayLoraAPI(ZoomNestAPI):
    def __init__(self, model, device="cuda", spec: RayLoraSpec | None = None, use_ray_pose: bool = False,
                 amp: bool = True, skip_existing: bool = False):
        spec = spec or RayLoraSpec()
        base = _Level1Spec(arm="zoomnest_gtcam" if spec.gtcam else "released", plan=spec.plan, res=spec.res,
                           zoom_threshold=spec.zoom_threshold)
        super().__init__(model, device, spec=base, use_ray_pose=use_ray_pose, amp=amp, skip_existing=skip_existing)
        self.rl = spec
        self.adapter_info = None
        if spec.ckpt:
            st = load_adapter(model, spec.ckpt)
            self.adapter_info = {"preset": st.get("preset"), "meta": st.get("meta")}
            model.to(device)
        if is_attached(model):
            enabled(model, False)

    def run_photos(self, photos, zooms, n_export, ref_view_strategy="first", gt=None):
        zooms_a = np.asarray(zooms, np.float64)
        on = bool(self.rl.ckpt) and gt is not None and bool((zooms_a >= self.rl.zoom_threshold).any())
        if not on:
            r = super().run_photos(photos, zooms, n_export, ref_view_strategy, gt=gt)
            r["meta"]["rl_spec"] = self.rl.to_text()
            r["meta"]["rl_on"] = False
            return r
        if ref_view_strategy != "first":
            raise ValueError("ray_lora adds the ray embedding in the input view order: ref_view_strategy must be 'first'")
        photos = list(photos)
        batch, affs = released_batch(photos, self.rl.res)
        hw = batch.shape[1:3]
        if self.rl.virtual:
            photos = [virtual_photo(p, hw, z) if z >= self.rl.zoom_threshold else p for p, z in zip(photos, zooms_a)]
        import torch

        K = np.stack([transform_K(np.asarray(k, np.float64), a) for k, a in zip(gt["K"], affs)])
        set_rays(self.model, torch.tensor(K, dtype=torch.float32)[None], hw)
        enabled(self.model, True)
        try:
            r = super().run_photos(photos, zooms, n_export, ref_view_strategy, gt=gt)
        finally:
            enabled(self.model, False)
            set_rays(self.model, None)
        r["meta"]["rl_spec"] = self.rl.to_text()
        r["meta"]["rl_on"] = True
        return r


__all__ = ["RayLoraAPI"]
