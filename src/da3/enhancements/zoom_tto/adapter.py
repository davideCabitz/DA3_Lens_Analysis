"""Benchmark adapter of enhancement #9 (zoom_tto, docs/ZOOM_TTO.md §5) on #5's "+zoom" protocol.

Level 1 exactly as #7 (the released pass on frames + zoomed photos; *_gtcam: GT cameras, scale-aligned depth). Then
for every zoomed photo of the plan and its source frame s (the protocol's zoomed photos are exact telephotos from s):

* zoom view: the zoomed photo at longest side `res` (real), or #7's virtual view rendered from s's level-1 image;
* zoom -> frame map from the KNOWN intrinsics (the frame's GT K, the telephoto's R_v and K), as #7; each zoom pixel's
  ray in s's level-1 camera; D_init = s's level-1 depth along it;
* neighbours: the other frames, their own photos at `nbr_res`, level-1 cameras (or GT), the `n_nbr` that see most of
  the zoom view at D_init;
* tto.optimize -> delta on the zoom grid; s's export depth becomes D1 * exp(delta) where the zoom view sees it.

With no zoomed photo the output is the released adapter's, bit-identically; with iters=0, level 1 exactly. The meta file
keeps zt_src / zt_frame_to_zoom / zt_delta / zt_info for the post-hoc evaluation (scripts/zoom_views_eval.py).
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import torch

from da3.enhancements.foveated.zoom import sample
from da3.enhancements.lens.inference import released_batch
from da3.enhancements.zoom_residual.adapter import _Level1Spec, head_size
from da3.enhancements.zoom_residual.model import apply_delta
from da3.enhancements.zoomnest.adapter import ZoomNestAPI
from da3.enhancements.zoomnest.geometry import to44
from da3.enhancements.zoomnest.protocol import make_zoomed, norm_key, scene_for
from da3.zoomtrain.pairs import scale_K

from .features import early_features, fit_patch
from .spec import ZoomTTOSpec
from .tto import optimize, project


def zoom_rays(z2f, K1, hw):
    """Frame-camera rays (z = 1) of the zoom grid's pixel centres, and their frame (level-1) pixels."""
    Hz, Wz = hw
    yy, xx = np.mgrid[0:Hz, 0:Wz]
    p = np.stack([xx.ravel() + 0.5, yy.ravel() + 0.5, np.ones(Hz * Wz)], 1)
    q = p @ np.asarray(z2f, np.float64).T
    xf = q[:, :2] / q[:, 2:3]
    r = np.c_[xf, np.ones(len(xf))] @ np.linalg.inv(np.asarray(K1, np.float64)).T
    return (r / r[:, 2:3]).reshape(Hz, Wz, 3), xf


class ZoomTTOAPI(ZoomNestAPI):
    def __init__(self, model, device="cuda", spec: ZoomTTOSpec | None = None, use_ray_pose: bool = False,
                 amp: bool = True, skip_existing: bool = False):
        spec = spec or ZoomTTOSpec()
        base = _Level1Spec(arm="zoomnest_gtcam" if spec.gtcam else "released", plan=spec.plan, res=spec.res,
                           zoom_threshold=spec.zoom_threshold)
        super().__init__(model, device, spec=base, use_ray_pose=use_ray_pose, amp=amp, skip_existing=skip_existing)
        self.zt = spec

    def run(self, image_files, originals, ref_view_strategy: str = "first") -> dict:
        r = super().run(image_files, originals, ref_view_strategy)
        meta = r["meta"]
        meta["zt_spec"] = self.zt.to_text()
        if "depth1" not in meta or self.plan is None:
            return r
        _, entry = scene_for(self.plan, image_files)
        zoomed = make_zoomed(entry, originals, [norm_key(f) for f in image_files])
        n = int(meta["n_export"])
        photos = list(originals) + [z["image"] for z in zoomed]
        batch, affs = released_batch(photos, self.zt.res)
        dev = torch.device(self.device)
        K1, w2c1, K_full = (np.asarray(meta[k], np.float64) for k in ("K1", "w2c1", "K_full"))
        depth1 = np.asarray(meta["depth1"], np.float32)
        depth = np.asarray(r["pred"]["depth"], np.float32).copy()
        cfg = self.zt.tto()
        feats = {}

        def nbr(j):
            if j not in feats:
                img = np.asarray(originals[j])
                hw = fit_patch(img.shape[:2], min(self.zt.nbr_res, max(img.shape[:2])))
                small = cv2.resize(img, (hw[1], hw[0]), interpolation=cv2.INTER_AREA)
                K = scale_K(K_full[j], hw[1] / float(img.shape[1]), hw[0] / float(img.shape[0]))
                f = early_features(self.model, small, self.zt.feat_blocks) if cfg.w_feat > 0 else None
                feats[j] = {"img": torch.from_numpy(small).to(dev).permute(2, 0, 1).float() / 255.0,
                            "K": torch.tensor(K, dtype=torch.float32, device=dev),
                            "w2c": torch.tensor(to44(w2c1[j]), dtype=torch.float32, device=dev), "feat": f}
            return feats[j]

        srcs, hms, deltas, infos = [], [], [], []
        for z in zoomed:
            s = int(z["src"])
            if s >= n:
                continue
            zh, zw = z["image"].shape[:2]
            hz = head_size((zh, zw), self.zt.res)
            K_head = scale_K(z["K"], hz[1] / float(zw), hz[0] / float(zh))
            K_src = np.asarray(entry["gt_K"][s], np.float64)
            z2f = affs[s].matrix() @ K_src @ np.asarray(z["R_v"], np.float64) @ np.linalg.inv(K_head)
            if self.zt.virtual:
                img = cv2.warpPerspective(batch[s], z2f, (hz[1], hz[0]), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                                          borderMode=cv2.BORDER_REPLICATE)
            else:
                img = cv2.resize(z["image"], (hz[1], hz[0]), interpolation=cv2.INTER_AREA)
            rays, xf = zoom_rays(z2f, K1[s], hz)
            d_init = sample(np.where(depth1[s] > 0, depth1[s], np.nan).astype(np.float64), xf).reshape(hz)
            c2w = np.linalg.inv(to44(w2c1[s]))
            # neighbours: frames that see most of the zoom view at D_init
            X = (rays.reshape(-1, 3) * np.nan_to_num(d_init.reshape(-1, 1), nan=0.0)) @ c2w[:3, :3].T + c2w[:3, 3]
            ok = np.isfinite(d_init.reshape(-1)) & (d_init.reshape(-1) > 0)
            cand = []
            for j in range(n):
                if j == s or not ok.any():
                    continue
                nb = nbr(j)
                H, W = nb["img"].shape[-2:]
                uv, zc = project(torch.tensor(X[ok], dtype=torch.float32, device=dev), nb["K"], nb["w2c"])
                vis = ((zc > 0) & (uv[:, 0] > 0) & (uv[:, 1] > 0) & (uv[:, 0] < W) & (uv[:, 1] < H)).float().mean()
                cand.append((float(vis), j))
            chosen = [j for v, j in sorted(cand, reverse=True)[: self.zt.n_nbr] if v > 0.05]
            info = {"src": s, "zoom_id": int(z["id"]), "nbrs": chosen, "vis": [round(v, 3) for v, _ in
                                                                               sorted(cand, reverse=True)[:6]]}
            delta = np.zeros(hz, np.float32)
            if chosen:
                zf = early_features(self.model, img, self.zt.feat_blocks) if cfg.w_feat > 0 else None
                with torch.enable_grad():
                    dt, oinfo = optimize(torch.from_numpy(np.ascontiguousarray(img)).to(dev).permute(2, 0, 1).float() / 255.0,
                                         torch.tensor(d_init, dtype=torch.float32, device=dev),
                                         torch.tensor(rays, dtype=torch.float32, device=dev),
                                         torch.tensor(c2w, dtype=torch.float32, device=dev),
                                         [nbr(j) for j in chosen], cfg, zoom_feat=zf)
                delta = dt.cpu().numpy().astype(np.float32)
                info.update(oinfo)
            f2z = np.linalg.inv(z2f)
            rr, cc = np.mgrid[0:depth.shape[1], 0:depth.shape[2]]
            pts = np.stack([cc.ravel() + 0.5, rr.ravel() + 0.5], 1)
            depth[s] = apply_delta(depth[s].ravel(), delta, f2z, pts).reshape(depth[s].shape).astype(np.float32)
            srcs.append(s)
            hms.append(f2z)
            deltas.append(delta)
            infos.append(info)
        feats.clear()
        if srcs:
            r["pred"]["depth"] = depth
            hmax = max(d.shape[0] for d in deltas), max(d.shape[1] for d in deltas)
            pad = [np.pad(d, ((0, hmax[0] - d.shape[0]), (0, hmax[1] - d.shape[1]))) for d in deltas]
            meta.update(zt_src=np.asarray(srcs, np.int32), zt_frame_to_zoom=np.stack(hms),
                        zt_delta=np.stack(pad).astype(np.float32),
                        zt_delta_hw=np.asarray([d.shape for d in deltas], np.int32))
        meta["zt_info"] = json.dumps(infos)
        return r


__all__ = ["ZoomTTOAPI", "zoom_rays"]
