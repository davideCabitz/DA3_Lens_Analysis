"""Step 5a of ZoomNest: fitting the level-2 reconstruction into level 1 (docs/ZOOMNEST.md §3).

* Block nesting (primary): level 2 is one self-consistent reconstruction. Every level-2 view has a
  known level-1 camera (its source camera rotated by R_v), so ONE Sim(3) maps the level-2 cameras onto
  those targets (robust Umeyama over the camera centres, `align_sim3_ransac`). Depth scales by s and
  every view keeps DA3's own level-2 camera, mapped into the level-1 world: the ROI keeps its internal
  consistency. Requires >= 3 distinct, non-collinear source photos; falls back to per-view nesting when
  the median camera-centre residual exceeds block_residual_max x the ROI radius.
* Per-view nesting (ablation / fallback, D1-style): each view's depth is aligned to its source's
  level-1 depth along the exact rays (robust scale and shift, paper Eq. 8, `fit_scale_shift`); its
  camera is the exact virtual camera of the source.
"""

from __future__ import annotations

import numpy as np

from da3.enhancements.lens.detail import apply_scale_shift, fit_scale_shift
from da3.eval.metrics import align_sim3_ransac

from .geometry import center, depth_along_rays, pixel_grid, to44, zoom_w2c


def target_w2c(views, w2c1) -> np.ndarray:
    """(N2, 4, 4) level-1 cameras of the level-2 views."""
    return np.stack([zoom_w2c(w2c1[v.src], v.zv.R_v) for v in views])


def block_nest(views, w2c1, w2c2, depth2, roi_radius: float, residual_max: float = 0.10, seed: int = 42) -> dict:
    """One Sim(3) level 2 -> level 1. Returns {"ok", "reason", "s", "R", "t", "residual", "w2c" (N2, 4, 4) mapped
    level-2 cameras, "depth" [N2 maps x s]}."""
    srcs = sorted({v.src for v in views})
    tgt = target_w2c(views, w2c1)
    C = np.stack([center(tgt[k]) for k in range(len(views))])
    Cs = np.stack([C[[k for k, v in enumerate(views) if v.src == s][0]] for s in srcs])
    out = {"ok": False, "reason": "", "s": float("nan"), "R": np.eye(3), "t": np.zeros(3), "residual": float("nan"),
           "n_sources": len(srcs)}
    if len(srcs) < 3:
        out["reason"] = "fewer than 3 source photos"
        return out
    sv = np.linalg.svd(Cs - Cs.mean(0), compute_uv=False)
    if sv[0] <= 0 or sv[1] < 1e-3 * sv[0]:
        out["reason"] = "source photos collinear"
        return out
    w2c2 = np.stack([to44(w) for w in w2c2])
    R, t, s, aligned = align_sim3_ransac(tgt, w2c2, ransac=len(views) >= 4, seed=seed)
    Ca = np.stack([center(a) for a in aligned])
    res = float(np.median(np.linalg.norm(Ca - C, axis=1)) / max(roi_radius, 1e-12))
    out.update(s=float(s), R=R, t=t, residual=res)
    if not np.isfinite(s) or s <= 0:
        out["reason"] = "degenerate scale"
        return out
    if res > residual_max:
        out["reason"] = f"residual {res:.3f} > {residual_max}"
        return out
    out.update(ok=True, w2c=np.stack([to44(a) for a in aligned]),
               depth=[np.where(np.asarray(d) > 0, np.asarray(d, np.float64) * s, 0.0).astype(np.float32) for d in depth2])
    return out


def coarse_in_view(view, depth1_src, K1_src, w2c1_src) -> np.ndarray:
    """The source's level-1 depth seen through the virtual view: z-depth in the view's camera at each of its
    pixels (0 where the level-1 map has no value)."""
    pts, _ = pixel_grid(view.zv.hw)
    w2c_v = zoom_w2c(w2c1_src, view.zv.R_v)
    # depth_along_rays reads map "v" for the rays of camera "j": here j = the view, v = the source (same centre)
    z = depth_along_rays(depth1_src, K1_src, w2c1_src, view.zv.K, w2c_v, pts)
    return np.nan_to_num(z, nan=0.0).reshape(view.zv.hw).astype(np.float32)


def view_nest(views, depth2, depth1, K1, w2c1, valid2=None, inliers_min: float = 0.5) -> dict:
    """Per-view robust scale / shift of each level-2 depth onto its source's level-1 depth.
    Returns {"ok": [bool], "fits": [dict], "w2c" (N2, 4, 4) exact virtual cameras, "K" [view K], "depth" [maps]}."""
    oks, fits, depths = [], [], []
    for k, v in enumerate(views):
        coarse = coarse_in_view(v, depth1[v.src], K1[v.src], w2c1[v.src])
        valid = coarse > 0
        if valid2 is not None:
            valid &= valid2[k]
        fit = fit_scale_shift(depth2[k], coarse, valid=valid, seed=k)
        ok = bool(np.isfinite(fit["a"]) and fit["a"] > 0 and fit["inliers"] >= inliers_min)
        oks.append(ok)
        fits.append(fit)
        depths.append(apply_scale_shift(depth2[k], fit) if ok else np.zeros_like(np.asarray(depth2[k], np.float32)))
    return {"ok": oks, "fits": fits, "w2c": target_w2c(views, w2c1), "K": [v.zv.K for v in views], "depth": depths}
