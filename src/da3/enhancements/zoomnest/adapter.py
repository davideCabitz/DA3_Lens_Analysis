"""Benchmark adapter of enhancement #5 (ZoomNest, docs/ZOOMNEST.md) on the released Sec. 6 harness.

The harness hands the adapter the scene's sampled frames and scores what comes back for THOSE frames
against the unchanged ground truth. `ZoomNestAPI` adds the protocol's zoomed photos inside the adapter
(protocol.make_zoomed, from the frozen plan), runs one arm, and returns the frames' predictions:

* level 1 = the released DA3 on frames + zoomed photos (released preprocessing, one pass). Its cameras
  are the frames' final cameras in every arm (construction check Z0);
* level-2 arms: ROI per zoomed photo (roi.py), level-2 views at one angular resolution (views.py), one
  extra pass per ROI, nesting (nest.py), and each frame's depth replaced inside the ROI by its own
  level-2 views (fusion.frame_depth);
* `released_hi`: the released DA3 on frames + zoomed photos at one uniform resolution with the same
  total tokens as `zoomnest` (level 1 + its planned level-2 views);
* `released_1x`: the paper protocol (no zoomed photos), identical to the original adapter.

With no zoomed photo every arm returns the released output bit-identically (tests, `zoomnest_eval.py
parity`). Unposed only. Per scene, `<export_dir>/exports/zoomnest_meta.npz` stores everything the
evaluation needs beyond the harness export: level 1 of every photo, the ROIs, the nested level-2 views.
`run_photos` is the same pipeline on any photo list with known zoom factors (the photo demo).
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch

from da3.eval.bench_adapter import OursAsOfficialAPI, _loads
from da3.eval.metrics import align_sim3_ransac
from da3.io_utils import read_rgb

from ..lens.geometry import transform_K
from ..lens.inference import forward_views, released_batch
from .fusion import frame_depth, level2_entries
from .geometry import to44, zoom_w2c
from .nest import block_nest, view_nest
from .protocol import load_plan, make_zoomed, norm_key, scene_for
from .roi import merge_rois, roi_from_zoomed
from .spec import ZoomNestSpec
from .views import plan_level2, render_level2, source_valid

META_FILE = "zoomnest_meta.npz"


def patch_tokens(hws, patch: int = 14) -> int:
    return int(sum((int(h) // patch) * (int(w) // patch) for h, w in hws))


def uniform_res(res: int, t1: int, t2: int, cap: int) -> int:
    """released_hi: the uniform longest side whose token count matches t1 + t2 (multiple of 14, <= cap)."""
    if t2 <= 0:
        return int(res)
    r = res * np.sqrt((t1 + t2) / float(t1))
    return int(min(cap, max(res, 14 * int(round(r / 14.0)))))


class ZoomNestAPI(OursAsOfficialAPI):
    def __init__(self, model, device="cuda", spec: ZoomNestSpec | None = None, use_ray_pose: bool = False,
                 amp: bool = True, skip_existing: bool = False):
        spec = spec or ZoomNestSpec()
        super().__init__(model, device, use_ray_pose=use_ray_pose, process_res=spec.res, amp=amp,
                         skip_existing=skip_existing)
        self.spec = spec
        self.plan = load_plan(spec.plan) if spec.plan else None
        self.stats, self._meta = [], None
        self.keep_level2_images = False     # photo demo: also return the rendered level-2 views (meta "l2_image")

    def _existing(self, image_files, export_dir: str, posed: bool):
        if _loads(os.path.join(export_dir, "exports", META_FILE)) is None:
            return None
        return super()._existing(image_files, export_dir, posed)

    # -- benchmark scene: frames from the harness + the plan's zoomed photos
    def run(self, image_files, originals, ref_view_strategy: str = "first") -> dict:
        zoomed, scene, entry = [], None, None
        if self.spec.arm != "released_1x" and self.plan is not None:
            scene, entry = scene_for(self.plan, image_files)
            if entry is not None:
                zoomed = make_zoomed(entry, originals, [norm_key(f) for f in image_files])
        n = len(originals)
        photos = list(originals) + [z["image"] for z in zoomed]
        zooms = [1.0] * n + [z["zoom"] for z in zoomed]
        gt = None
        if entry is not None:
            gw = [to44(np.asarray(w, np.float64)) for w in entry["gt_w2c"]]
            gk = [np.asarray(k, np.float64) for k in entry["gt_K"]]
            gt = {"w2c": gw + [zoom_w2c(gw[z["src"]], z["R_v"]) for z in zoomed],
                  "K": gk + [np.asarray(z["K"], np.float64) for z in zoomed]}
        r = self.run_photos(photos, zooms, n, ref_view_strategy, gt=gt)
        r["meta"]["scene"] = scene or ""
        r["meta"]["zoom_src"] = np.asarray([z["src"] for z in zoomed], np.int32)
        r["meta"]["zoom_id"] = np.asarray([z["id"] for z in zoomed], np.int32)
        return r

    # -- the pixels the level-2 views are rendered from (hook; ZoomNest: the photos themselves)
    def level2_photos(self, photos, zooms, hw1):
        """Images the level-2 views are rendered from, one per photo at its full size. ZoomNest: the photos.
        A subclass may degrade them (enhancement #6's virtual-zoom control); level 1 never sees this."""
        return photos

    # -- the pipeline on any photo list (zooms: per-photo focal ratio to the dominant lens)
    @torch.no_grad()
    def run_photos(self, photos, zooms, n_export: int, ref_view_strategy: str = "first", gt=None) -> dict:
        spec = self.spec
        kw = dict(ref_strategy=ref_view_strategy, amp=self.amp, use_ray_pose=self.use_ray_pose)
        zooms = np.asarray(zooms, np.float64)
        hw_full = [tuple(int(t) for t in p.shape[:2]) for p in photos]
        batch, affs = released_batch(photos, spec.res)
        out1 = forward_views(self.model, batch, self.device, **kw)
        time_s, passes = float(out1["time_s"]), 1
        hw1 = [tuple(int(t) for t in h) for h in out1["hw"]]
        t1 = patch_tokens(hw1)
        zoomed_idx = [i for i in range(len(photos)) if zooms[i] >= spec.zoom_threshold]
        normal_idx = [i for i in range(len(photos)) if zooms[i] < spec.zoom_threshold]

        def released_pred(o, b, k_out=None, w_out=None):
            return {"depth": np.stack(o["depth"][:n_export]).astype(np.float32),
                    "conf": np.stack(o["conf"][:n_export]).astype(np.float32),
                    "extrinsics": np.asarray(o["w2c"] if w_out is None else w_out, np.float32)[:n_export, :3, :4],
                    "intrinsics": np.asarray(o["K"] if k_out is None else k_out, np.float32)[:n_export],
                    "images": b[:n_export]}

        meta = {"arm": spec.arm, "spec": spec.to_text(), "zooms": zooms, "n_export": int(n_export),
                "hw_full": np.asarray(hw_full, np.int32), "hw1": np.asarray(hw1, np.int32)}
        if spec.arm == "released_1x" or not zoomed_idx or not normal_idx:
            # no zoomed photo (or nothing to anchor it): the released output, bit-identical
            meta.update(passes=passes, tokens=t1, time_s=time_s, n_rois=0, n_level2=0, info=json.dumps({}))
            return {"pred": released_pred(out1, batch), "meta": meta}

        depth1 = [np.asarray(d, np.float32) for d in out1["depth"]]
        conf1 = [np.asarray(c, np.float32) for c in out1["conf"]]
        K1 = np.asarray(out1["K"], np.float64)
        w2c1 = np.stack([to44(w) for w in out1["w2c"]])
        info = {"gtcam_scale": None, "rois": []}
        if spec.arm == "zoomnest_gtcam":
            if gt is None:
                raise ValueError("zoomnest_gtcam needs the plan's GT cameras")
            gw = np.stack(gt["w2c"])
            _, _, s, _ = align_sim3_ransac(gw, w2c1, ransac=len(photos) >= 10, seed=42)
            depth1 = [d * np.float32(s) for d in depth1]
            w2c1 = gw
            K1 = np.stack([transform_K(k, a) for k, a in zip(gt["K"], affs)])
            info["gtcam_scale"] = float(s)
        K_full = np.stack([transform_K(k, a.inverse()) for k, a in zip(K1, affs)])

        raw = [roi_from_zoomed(z, depth1, K1, w2c1, normal_idx, hw1, lo_pct=spec.roi_lo_pct, hi_pct=spec.roi_hi_pct,
                               margin=spec.roi_margin, zoom=float(zooms[z])) for z in zoomed_idx]
        rois = merge_rois(raw, spec.merge_iou)
        f_ref = float(np.median([0.5 * (K1[i, 0, 0] + K1[i, 1, 1]) for i in normal_idx]))
        side, tok_tile = int(spec.res), (int(spec.res) // 14) ** 2
        l2, t2, views_meta = [], 0, []
        src_l2 = None                       # level2_photos(), built once on the first level-2 pass
        for ri, roi in enumerate(rois):
            f2 = spec.eff_lam * roi.zoom * f_ref
            override = None
            if spec.arm == "zoomnest_mixed":
                fn = 0.5 * (K_full[:, 0, 0] + K_full[:, 1, 1])
                override = np.clip(fn, f2 / spec.max_upscale, f2 * spec.max_upscale)
            views, pinfo = plan_level2(roi, hw_full, K_full, w2c1, depth1, K1, f2, side, spec.cap,
                                       visibility_min=spec.visibility_min, max_upscale=spec.max_upscale,
                                       min_roi_px=spec.min_roi_px, overlap=spec.tile_overlap, margin=0.0,
                                       token_budget=t1, focal_override=override)
            rm = {"roi": ri, "zoomed": [int(z) for z in roi.zoomed], "zoom": roi.zoom, "f2": f2,
                  "n_views": len(views), "sources": sorted({int(v.src) for v in views}), "nest": "", "fallback": "",
                  "candidates": pinfo["candidates"]}
            info["rois"].append(rm)
            if len(views) < 2:
                rm["fallback"] = "fewer than 2 level-2 views: level 1 kept"
                continue
            t2 += len(views) * tok_tile
            if not spec.level2:
                continue
            if src_l2 is None:
                src_l2 = self.level2_photos(photos, zooms, hw1)
            imgs2 = render_level2(views, src_l2, K_full)
            valid2 = [source_valid(v, K_full[v.src], hw_full[v.src]) for v in views]
            if spec.arm == "zoomnest_mono":
                outs = [forward_views(self.model, imgs2[k:k + 1], self.device, **kw) for k in range(len(views))]
                depth2 = [o["depth"][0] for o in outs]
                conf2 = [o["conf"][0] for o in outs]
                K2p = [np.asarray(o["K"][0], np.float64) for o in outs]
                w2c2 = None
                time_s += float(sum(o["time_s"] for o in outs))
                passes += len(outs)
            else:
                o2 = forward_views(self.model, imgs2, self.device, **kw)
                depth2, conf2 = o2["depth"], o2["conf"]
                K2p, w2c2 = [np.asarray(k, np.float64) for k in o2["K"]], o2["w2c"]
                time_s += float(o2["time_s"])
                passes += 1
            depth2 = [np.where(valid2[k], np.asarray(depth2[k], np.float32), 0.0).astype(np.float32)
                      for k in range(len(views))]
            nested = None
            if spec.eff_nest == "block" and w2c2 is not None:
                b = block_nest(views, w2c1, w2c2, depth2, roi.radius, spec.block_residual_max)
                rm["residual"] = b["residual"]
                if b["ok"]:
                    nested = {"ok": [True] * len(views), "depth": b["depth"], "K": K2p, "w2c": b["w2c"]}
                    rm.update(nest="block", s=b["s"])
                else:
                    rm["fallback"] = "block -> view: " + b["reason"]
            if nested is None:
                nested = view_nest(views, depth2, depth1, K1, w2c1, valid2=valid2, inliers_min=spec.view_inliers_min)
                rm.update(nest="view", view_ok=[bool(x) for x in nested["ok"]],
                          view_a=[float(f["a"]) for f in nested["fits"]])
            ents = level2_entries(nested, views, valid2, ri)
            l2 += ents
            for k, v in enumerate(views):
                views_meta.append({"roi": ri, "src": int(v.src), "tile": int(v.tile), "R_v": v.zv.R_v, "K_true": v.zv.K,
                                   "K": np.asarray(nested["K"][k], np.float64), "w2c": to44(nested["w2c"][k]),
                                   "depth": np.asarray(nested["depth"][k], np.float32),
                                   "conf": np.asarray(conf2[k], np.float32), "valid": valid2[k],
                                   "ok": bool(nested["ok"][k]), "upscale": float(v.upscale),
                                   "image": imgs2[k] if self.keep_level2_images else None})

        # ---- outputs for the harness frames
        if spec.arm == "released_hi":
            r_hi = uniform_res(spec.res, t1, t2, spec.max_res_hi)
            info["res_hi"] = r_hi
            if r_hi == spec.res:
                pred = released_pred(out1, batch)
            else:
                b_hi, _ = released_batch(photos, r_hi)
                o_hi = forward_views(self.model, b_hi, self.device, **kw)
                time_s += float(o_hi["time_s"])
                passes += 1
                pred = released_pred(o_hi, b_hi)
                t1 = patch_tokens(o_hi["hw"])
                # its fused reconstruction is the high-resolution pass of every photo
                depth1 = [np.asarray(d, np.float32) for d in o_hi["depth"]]
                conf1 = [np.asarray(c, np.float32) for c in o_hi["conf"]]
                K1 = np.asarray(o_hi["K"], np.float64)
                w2c1 = np.stack([to44(w) for w in o_hi["w2c"]])
                meta["hw1"] = np.asarray([tuple(int(t) for t in h) for h in o_hi["hw"]], np.int32)
            tokens = t1
        else:
            depth_out = []
            for i in range(n_export):
                own = [e for e in l2 if e[5] == i]
                depth_out.append(frame_depth(depth1[i], K1[i], w2c1[i], rois, own, spec.blend_band) if own else depth1[i])
            pred = {"depth": np.stack(depth_out).astype(np.float32),
                    "conf": np.stack(conf1[:n_export]).astype(np.float32),
                    "extrinsics": w2c1[:n_export, :3, :4].astype(np.float32),
                    "intrinsics": K1[:n_export].astype(np.float32), "images": batch[:n_export]}
            tokens = t1 + (t2 if spec.level2 else 0)
        meta.update(passes=passes, tokens=int(tokens), tokens_level2_planned=int(t2), time_s=time_s,
                    n_rois=len(rois), n_level2=len(views_meta), info=json.dumps(info, default=_jsonable),
                    depth1=np.stack(depth1).astype(np.float32), conf1=np.stack(conf1).astype(np.float32),
                    K1=K1.astype(np.float64), w2c1=w2c1.astype(np.float64), K_full=K_full.astype(np.float64),
                    roi_R=np.stack([r.R for r in rois]) if rois else np.zeros((0, 3, 3)),
                    roi_t=np.stack([r.t for r in rois]) if rois else np.zeros((0, 3)),
                    roi_lo=np.stack([r.lo for r in rois]) if rois else np.zeros((0, 3)),
                    roi_hi=np.stack([r.hi for r in rois]) if rois else np.zeros((0, 3)),
                    roi_zoom=np.asarray([r.zoom for r in rois], np.float64))
        if views_meta:
            for key in ("roi", "src", "tile", "ok", "upscale"):
                meta[f"l2_{key}"] = np.asarray([v[key] for v in views_meta])
            for key in ("R_v", "K_true", "K", "w2c", "depth", "conf", "valid"):
                meta[f"l2_{key}"] = np.stack([v[key] for v in views_meta])
            if self.keep_level2_images:
                meta["l2_image"] = np.stack([np.asarray(v["image"], np.uint8) for v in views_meta])
        return {"pred": pred, "meta": meta}

    # -- harness interface
    def predict(self, image_files, extrinsics=None, intrinsics=None, ref_view_strategy="first"):
        if extrinsics is not None:
            raise NotImplementedError("ZoomNest's +zoom protocol is unposed only (modes pose, recon_unposed)")
        r = self.run(image_files, [read_rgb(f) for f in image_files], ref_view_strategy)
        self.timings.append((len(image_files), r["meta"]["time_s"]))
        self._meta = r["meta"]
        self.stats.append({"passes": r["meta"]["passes"], "tokens": r["meta"]["tokens"], "time_s": r["meta"]["time_s"],
                           "n_zoom": int((np.asarray(r["meta"]["zooms"]) >= self.spec.zoom_threshold).sum()),
                           "n_rois": r["meta"]["n_rois"], "n_level2": r["meta"]["n_level2"]})
        return r["pred"]

    def inference(self, image, extrinsics=None, intrinsics=None, export_dir=None, **kw):
        pred = super().inference(image, extrinsics, intrinsics, export_dir=export_dir, **kw)
        if export_dir is not None and self._meta is not None:
            path = os.path.join(export_dir, "exports", META_FILE)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path[:-4] + ".partial.npz"
            np.savez_compressed(tmp, **{k: np.asarray(v) for k, v in self._meta.items()})
            os.replace(tmp, path)
        self._meta = None
        return pred

    def summary(self) -> dict:
        if not self.stats:
            return {}
        out = {k: float(np.mean([s[k] for s in self.stats])) for k in self.stats[0]}
        out["scenes"] = len(self.stats)
        return out


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)
