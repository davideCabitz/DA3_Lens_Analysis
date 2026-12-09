"""Benchmark adapter of enhancement #7 (zoom_residual, docs/ZOOM_RESIDUAL.md §6) on #5's "+zoom" protocol.

Level 1 = the released DA3 on frames + zoomed photos (#5's `released` / `zoomnest_gtcam` level 1, via ZoomNestAPI with
no level-2 pass). Then, for every zoomed photo of the plan and its source frame (the protocol's zoomed photos are exact
virtual telephotos taken from the frame's position):

* the zoom view = the zoomed photo at the head's grid (longest side `res`), or, for *_virtual, the same view
  rendered from the source frame's level-1 image (the wide pixels only);
* the zoom -> frame map comes from the KNOWN intrinsics (the plan's camera of the frame and the telephoto's rotation
  and intrinsics), never from DA3's cameras;
* one frozen wide pass with features (`frozen.wide_pass`, the released forward) and the zoom's backbone features
  feed the trained head; the frame's depth becomes D1 * exp(delta) where the zoom view sees it.

Cameras are level 1's. With no zoomed photo (or no trained head: delta = 0) the output is the released adapter's,
bit-identical. The meta file stores each residual map and its frame -> zoom map for the evaluation at GT resolution.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch

from da3.enhancements.lens.inference import released_batch
from da3.enhancements.zoomnest.adapter import ZoomNestAPI
from da3.enhancements.zoomnest.protocol import make_zoomed, norm_key, scene_for
from da3.enhancements.zoomnest.spec import ZoomNestSpec
from da3.zoomtrain.pairs import scale_K

from .frozen import wide_pass
from .model import ZoomResidual, apply_delta
from .spec import ZoomResidualSpec


def head_size(hw, res: int) -> tuple[int, int]:
    """Zoom view size: longest side `res`, both sides multiples of 14."""
    h, w = int(hw[0]), int(hw[1])
    s = res / float(max(h, w))
    return max(28, 14 * int(round(h * s / 14.0))), max(28, 14 * int(round(w * s / 14.0)))


class _Level1Spec(ZoomNestSpec):
    """#5's spec with the level-2 pass switched off: zoomnest_gtcam then gives level 1 with the GT cameras
    (scale-aligned depth), the reference of the *_gtcam arms."""

    @property
    def level2(self) -> bool:
        return False


class ZoomResidualAPI(ZoomNestAPI):
    def __init__(self, model, device="cuda", spec: ZoomResidualSpec | None = None, use_ray_pose: bool = False,
                 amp: bool = True, skip_existing: bool = False):
        spec = spec or ZoomResidualSpec()
        base = _Level1Spec(arm="zoomnest_gtcam" if spec.gtcam else "released", plan=spec.plan, res=spec.res)
        super().__init__(model, device, spec=base, use_ray_pose=use_ray_pose, amp=amp, skip_existing=skip_existing)
        self.zr = spec
        self.net = ZoomResidual(model, delta_max=spec.delta_max, taper_px=spec.taper_px).to(device)
        if spec.ckpt:
            st = torch.load(spec.ckpt, map_location="cpu", weights_only=False)
            self.net.head.load_state_dict(st.get("head", st))
        self.net.head.eval()

    def run(self, image_files, originals, ref_view_strategy: str = "first") -> dict:
        r = super().run(image_files, originals, ref_view_strategy)
        meta = r["meta"]
        meta["zr_spec"] = self.zr.to_text()
        if "depth1" not in meta or not self.zr.ckpt or self.plan is None:
            return r                                  # nothing zoomed (or an untrained head): level 1 as is
        _, entry = scene_for(self.plan, image_files)
        zoomed = make_zoomed(entry, originals, [norm_key(f) for f in image_files])
        n = int(meta["n_export"])
        photos = list(originals) + [z["image"] for z in zoomed]
        batch, affs = released_batch(photos, self.zr.res)          # level 1's input, exactly
        dev = torch.device(self.device)
        wide01 = torch.from_numpy(batch).to(dev).permute(0, 3, 1, 2)[None].float() / 255.0
        wp = wide_pass(self.net.frozen, wide01, amp=self.amp)
        depth = np.asarray(r["pred"]["depth"], np.float32).copy()
        srcs, hms, deltas = [], [], []
        for z in zoomed:
            s = int(z["src"])
            zh, zw = z["image"].shape[:2]
            hz = head_size((zh, zw), self.zr.res)
            K_head = scale_K(z["K"], hz[1] / float(zw), hz[0] / float(zh))
            K_src = np.asarray(entry["gt_K"][s], np.float64)        # the frame's known intrinsics (full res)
            # zoom px -> frame px (full res: x_src ~ K_src R_v K_zoom^-1 x_zoom) -> level-1 px of the frame
            z2f = affs[s].matrix() @ K_src @ np.asarray(z["R_v"], np.float64) @ np.linalg.inv(K_head)
            if self.zr.virtual:
                img = cv2.warpPerspective(batch[s], z2f, (hz[1], hz[0]), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                                          borderMode=cv2.BORDER_REPLICATE)
            else:
                img = cv2.resize(z["image"], (hz[1], hz[0]), interpolation=cv2.INTER_AREA)
            one = {k: v[:, s:s + 1] for k, v in wp.items() if k in ("depth", "conf", "feat")}
            zoom01 = torch.from_numpy(np.ascontiguousarray(img)).to(dev).permute(2, 0, 1)[None].float() / 255.0
            with torch.no_grad():
                out = self.net(wide01[:, s:s + 1], zoom01, torch.from_numpy(z2f[None]).to(dev), amp=self.amp, wide=one)
            delta = out["delta"][0, 0].float().cpu().numpy()
            f2z = np.linalg.inv(z2f)
            if s < n:
                rr, cc = np.mgrid[0:depth.shape[1], 0:depth.shape[2]]
                pts = np.stack([cc.ravel() + 0.5, rr.ravel() + 0.5], 1)
                depth[s] = apply_delta(depth[s].ravel(), delta, f2z, pts).reshape(depth[s].shape).astype(np.float32)
            srcs.append(s)
            hms.append(f2z)
            deltas.append(delta)
        r["pred"]["depth"] = depth
        meta.update(zr_src=np.asarray(srcs, np.int32), zr_frame_to_zoom=np.stack(hms),
                    zr_delta=np.stack(deltas).astype(np.float32))
        return r


__all__ = ["ZoomResidualAPI", "head_size"]
