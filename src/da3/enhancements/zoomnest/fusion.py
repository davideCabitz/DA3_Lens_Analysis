"""Step 5b of ZoomNest: putting the nested level-2 depth into the outputs (docs/ZOOMNEST.md §3).

Two outputs:
* `frame_depth`: the depth map of one benchmark frame on its export grid (what the released harness
  scores). Inside an ROI, pixels seen by the frame's OWN level-2 views take the level-2 depth (read
  along the frame's rays), blended over a band at the ROI border; everything else stays level 1.
  Frames are never thinned here: the harness fuses only the frames, so the zoomed photos' level-2
  points that would replace a coarse frame pixel are not in its fusion.
* `fused_points`: the reconstruction as one point cloud (all photos, level 1 and level 2), the object
  the local Chamfer metric and the photo demo use. Inside an ROI, level-1 points whose footprint is
  coarser than footprint_ratio x the level-2 footprint are dropped; level-2 points are all kept.
"""

from __future__ import annotations

import numpy as np

from .geometry import depth_along_rays, footprint, pixel_grid, unproject


def depth_at_pixels(pts, z1, K1, w2c1, rois, l2, blend_band: float = 0.05, info: dict | None = None) -> np.ndarray:
    """The frame's ZoomNest depth at continuous pixels `pts` (P, 2) of its level-1 frame, given its level-1 depth
    z1 (P,) there: inside an ROI, the frame's own level-2 views (read along its rays) replace it, blended over a
    band at the ROI border. The single rule behind the export (`frame_depth`) and the evaluation at GT resolution.
    info (diagnostic, the output is unchanged): filled with "w" (P,) the level-2 weight of each pixel (0 = level 1
    kept, 1 = replaced, between = blend band) and "tile" (P,) the index in `l2` of the view it was read from (-1)."""
    z1 = np.asarray(z1, np.float64)
    out = z1.copy()
    if info is not None:
        info["w"] = np.zeros(len(z1))
        info["tile"] = np.full(len(z1), -1, np.int64)
    if not l2:
        return out
    ok1 = np.isfinite(z1) & (z1 > 0)
    rays = np.c_[pts, np.ones(len(pts))] @ np.linalg.inv(np.asarray(K1, np.float64)).T
    from .geometry import to44

    T = to44(w2c1)
    X = np.full((len(pts), 3), np.nan)
    X[ok1] = (rays[ok1] * z1[ok1, None] - T[:3, 3]) @ T[:3, :3]
    for ri in sorted({e[0] for e in l2}):
        roi = rois[ri]
        inside = np.zeros(len(pts), bool)
        inside[ok1] = roi.contains(X[ok1])
        if not inside.any():
            continue
        idx = np.flatnonzero(inside)
        z2 = np.full(len(idx), np.nan)
        src = np.full(len(idx), -1, np.int64)
        for k, e in enumerate(l2):
            if e[0] != ri:
                continue
            dv = np.where(e[4], e[1], 0.0) if e[4] is not None else e[1]
            z = depth_along_rays(dv, e[2], e[3], K1, w2c1, pts[idx])
            fill = np.isnan(z2) & np.isfinite(z)
            z2[fill] = z[fill]
            src[fill] = k
        ok = np.isfinite(z2)
        if not ok.any():
            continue
        w = np.clip(roi.depth_inside(X[idx[ok]]) / max(blend_band, 1e-9), 0.0, 1.0)
        out[idx[ok]] = w * z2[ok] + (1.0 - w) * out[idx[ok]]
        if info is not None:
            info["w"][idx[ok]] = w
            info["tile"][idx[ok]] = src[ok]
    return out


def frame_depth(depth1, K1, w2c1, rois, l2, blend_band: float = 0.05) -> np.ndarray:
    """depth1 / K1 / w2c1: the frame's level-1 depth and camera (export grid). l2: list of (roi_index, depth, K,
    w2c, valid, ...) of the frame's own level-2 views (nested, level-1 world)."""
    d1 = np.asarray(depth1, np.float32)
    if not l2:
        return d1
    pts, (r, c) = pixel_grid(d1.shape)
    z = depth_at_pixels(pts, d1[r, c], K1, w2c1, rois, l2, blend_band)
    out = d1.astype(np.float64).copy()
    out[r, c] = z
    return out.astype(np.float32)


def fused_points(level1, rois, l2, footprint_ratio: float = 2.0, stride: int = 1, finest=None):
    """level1: list of (depth, K, w2c) per photo (processed frames); l2: list of (roi_index, depth, K, w2c, valid, ...).
    finest: optional per-ROI reference footprint (fuse_only: the zoomed photos' own level-1 footprint);
    default = median level-2 footprint of the ROI. Returns (points (P, 3), source tag (P,) = 1 level 1, 2 level 2)."""
    ref = {}
    l2pts = []
    for e in l2:
        ri, d, K, w2c, valid = e[:5]
        X, (r, c) = unproject(d, K, w2c, stride=stride, valid=valid)
        l2pts.append(X)
        fp = footprint(np.asarray(d, np.float64)[r, c], float(K[0, 0]))
        ref.setdefault(ri, []).append(fp)
    ref = {ri: float(np.median(np.concatenate(v))) for ri, v in ref.items() if len(np.concatenate(v))}
    if finest is not None:
        ref.update({ri: float(f) for ri, f in finest.items() if f is not None and np.isfinite(f)})
    l1pts = []
    for d, K, w2c in level1:
        X, (r, c) = unproject(d, K, w2c, stride=stride)
        if not len(X):
            continue
        keep = np.ones(len(X), bool)
        fp = footprint(np.asarray(d, np.float64)[r, c], float(K[0, 0]))
        for ri, roi in enumerate(rois):
            if ri not in ref:
                continue
            inside = roi.contains(X)
            # a point is coarse if its footprint, relative to the ROI's level-2 footprint at its own depth, is larger
            keep &= ~(inside & (fp > footprint_ratio * ref[ri]))
        l1pts.append(X[keep])
    P1 = np.concatenate(l1pts) if l1pts else np.zeros((0, 3))
    P2 = np.concatenate(l2pts) if l2pts else np.zeros((0, 3))
    return np.concatenate([P1, P2]), np.r_[np.ones(len(P1), np.int8), np.full(len(P2), 2, np.int8)]


def level2_entries(nested: dict, views, valid2, roi_index: int):
    """[(roi_index, depth, K, w2c, valid, src)] of one ROI's nested level-2 views (both nesting modes)."""
    out = []
    for k, v in enumerate(views):
        if not nested["ok"][k]:
            continue
        out.append((roi_index, nested["depth"][k], nested["K"][k], nested["w2c"][k],
                    None if valid2 is None else valid2[k], int(v.src)))
    return out


__all__ = ["frame_depth", "fused_points", "level2_entries", "pixel_grid"]
