"""Gradient-domain transfer of the level-2 depth into a frame (docs/POISSON_ZOOM.md §3).

For one frame of the +zoom protocol, with its own nested level-2 views (enhancement #5's pipeline, unchanged):

1. Fine grid: the frame's export-grid pixels whose level-1 point lies in an ROI, plus one pixel around them, refined
   by a factor u = min(round(f_level2 / f_frame), max_upsample) so that the level-2 sampling is not thrown away.
2. D_wide = the level-1 depth, bilinear on the fine grid. D_zoom = the level-2 depth read along the frame's rays
   (each pixel from the first of the frame's views of its ROI that sees it, the rule of #5's export), through the
   views' exact virtual cameras by default: DA3's own level-2 focal is not used (it reads 0.78x on HiRoom, #5 §14).
3. Omega = fine pixels with D_wide and D_zoom, minus the grid's outer ring.
4. Guidance on every 4-neighbour edge: the level-2 difference where both ends are in Omega, come from the SAME
   level-2 view and the jump is below tau (relative depth per fine pixel); else the level-1 difference (occlusion
   edges, seams between views, the boundary).
5. Screened Poisson solve (solver.py) with D = D_wide fixed outside Omega. Only the level-2 *differences* enter;
   its absolute depth and offset do not, so the border step that cost #5 60% of its extra error cannot appear.

The result is a residual r = D - D_wide on the fine grid (0 outside Omega). The fused depth at any point of the
frame is the level-1 depth there plus the bilinear residual: pixels away from Omega are bit-identical to level 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from da3.enhancements.foveated.zoom import sample
from da3.enhancements.zoomnest.geometry import depth_along_rays, to44

from .solver import screened_poisson


@dataclass
class FrameFusion:
    x0: int                          # export-grid column / row of the fine grid's corner
    y0: int
    u: int                           # fine pixels per export pixel
    residual: np.ndarray             # (hf, wf) D - D_wide, 0 outside Omega
    omega: np.ndarray                # (hf, wf) bool
    info: dict = field(default_factory=dict)

    def residual_at(self, pts) -> np.ndarray:
        """Bilinear residual at continuous export-grid coordinates (P, 2); 0 off the fine grid."""
        fine = (np.asarray(pts, np.float64) - np.array([self.x0, self.y0], np.float64)) * self.u
        return np.nan_to_num(sample(self.residual, fine), nan=0.0)

    def depth_at(self, pts, z1) -> np.ndarray:
        """Fused depth at continuous export-grid points given the level-1 depth z1 there."""
        return np.asarray(z1, np.float64) + self.residual_at(pts)

    def export(self, depth1) -> np.ndarray:
        """The fused depth on the export grid: level 1 plus the residual averaged over each export pixel."""
        d = np.asarray(depth1, np.float32).copy()
        hf, wf = self.residual.shape
        hb, wb = hf // self.u, wf // self.u
        r = self.residual.reshape(hb, self.u, wb, self.u).mean(axis=(1, 3))
        sub = d[self.y0:self.y0 + hb, self.x0:self.x0 + wb]
        ok = np.isfinite(sub) & (sub > 0)
        sub[ok] = (sub[ok].astype(np.float64) + r[ok]).astype(np.float32)
        return d


def _world(pts, z, K, w2c):
    T = to44(w2c)
    rays = np.c_[pts, np.ones(len(pts))] @ np.linalg.inv(np.asarray(K, np.float64)).T
    return (rays * z[:, None] - T[:3, 3]) @ T[:3, :3]


def upsample_factor(l2, K1, max_upsample: int) -> int:
    f_l2 = float(np.median([float(np.asarray(e[2])[0, 0]) for e in l2]))
    return int(np.clip(np.round(f_l2 / float(np.asarray(K1)[0, 0])), 1, max_upsample))


def guidance(d_wide, d_zoom, tile, omega, tau: float):
    """(gx, gy, counts): the level-2 difference on edges inside Omega within one view and below the jump tau, else
    the level-1 difference."""
    out, counts = [], {"zoom": 0, "occlusion": 0, "seam": 0}
    for ax in (1, 0):
        def pair(a):
            return (a[:, :-1], a[:, 1:]) if ax == 1 else (a[:-1, :], a[1:, :])
        (wa, wb), (za, zb), (ta, tb), (oa, ob) = pair(d_wide), pair(d_zoom), pair(tile), pair(omega)
        gw, gz = wb - wa, zb - za
        inside = oa & ob
        same = inside & (ta == tb)
        with np.errstate(invalid="ignore"):
            small = np.abs(gz) <= tau * np.minimum(za, zb)
        use = same & small
        counts["zoom"] += int(use.sum())
        counts["occlusion"] += int((same & ~small).sum())
        counts["seam"] += int((inside & (ta != tb)).sum())
        out.append(np.where(use, gz, gw))
    gx, gy = out
    return gx, gy, counts


def fuse_frame(depth1, K1, w2c1, rois, l2, lam: float = 0.01, tau: float = 0.05, max_upsample: int = 4,
               max_unknowns: int = 1_500_000, direct_max: int = 300_000):
    """depth1 / K1 / w2c1: the frame's level-1 depth and camera on its export grid; rois: #5's ROIs; l2: the frame's
    own nested level-2 views [(roi_index, depth, K, w2c, valid, src)] (zoomnest.metrics.l2_entries_from_meta).
    Returns a FrameFusion, or None when nothing of the frame is in an ROI seen by its views."""
    if not l2:
        return None
    d1 = np.asarray(depth1, np.float64)
    h1, w1 = d1.shape
    ok1 = np.isfinite(d1) & (d1 > 0)
    used = sorted({int(e[0]) for e in l2})
    # 1. the frame's export pixels inside an ROI -> bounding box (+1 pixel)
    rr, cc = np.nonzero(ok1)
    X = _world(np.stack([cc + 0.5, rr + 0.5], 1), d1[rr, cc], K1, w2c1)
    ins = np.zeros(len(X), bool)
    for ri in used:
        ins |= rois[ri].contains(X)
    if not ins.any():
        return None
    y0, y1 = max(int(rr[ins].min()) - 1, 0), min(int(rr[ins].max()) + 2, h1)
    x0, x1 = max(int(cc[ins].min()) - 1, 0), min(int(cc[ins].max()) + 2, w1)
    hb, wb = y1 - y0, x1 - x0
    u = upsample_factor(l2, K1, max_upsample)
    while u > 1 and hb * wb * u * u > max_unknowns:
        u -= 1
    hf, wf = hb * u, wb * u
    xs, ys = x0 + (np.arange(wf) + 0.5) / u, y0 + (np.arange(hf) + 0.5) / u
    xx, yy = np.meshgrid(xs, ys)
    pts = np.stack([xx.ravel(), yy.ravel()], 1)
    # 2. D_wide and D_zoom on the fine grid
    dw = sample(np.where(ok1, d1, np.nan), pts)
    okw = np.isfinite(dw) & (dw > 0)
    Xf = np.full((len(pts), 3), np.nan)
    Xf[okw] = _world(pts[okw], dw[okw], K1, w2c1)
    dz = np.full(len(pts), np.nan)
    tile = np.full(len(pts), -1, np.int64)
    for ri in used:
        inside = np.zeros(len(pts), bool)
        inside[okw] = rois[ri].contains(Xf[okw])
        idx = np.flatnonzero(inside)
        if not len(idx):
            continue
        for k, e in enumerate(l2):
            if int(e[0]) != ri:
                continue
            dv = np.where(e[4], e[1], 0.0) if e[4] is not None else e[1]
            z = depth_along_rays(dv, e[2], e[3], K1, w2c1, pts[idx])
            fill = np.isnan(dz[idx]) & np.isfinite(z)
            dz[idx[fill]] = z[fill]
            tile[idx[fill]] = k
    dw, dz, tile = dw.reshape(hf, wf), dz.reshape(hf, wf), tile.reshape(hf, wf)
    # 3. Omega
    omega = np.isfinite(dz) & (dz > 0) & np.isfinite(dw) & (dw > 0)
    omega[0], omega[-1], omega[:, 0], omega[:, -1] = False, False, False, False
    info = {"u": u, "grid": [hf, wf], "n_omega": int(omega.sum()), "lam": float(lam), "tau": float(tau)}
    if not omega.any():
        return None
    # 4. guidance, 5. solve
    gx, gy, counts = guidance(dw, dz, tile, omega, tau)
    x, sinfo = screened_poisson(np.where(okw.reshape(hf, wf), dw, np.nan), gx, gy, omega, lam=lam,
                                direct_max=direct_max)
    residual = np.where(omega, x - dw, 0.0)
    info.update(edges=counts, solver=sinfo,
                rel_change=float(np.median(np.abs(residual[omega]) / dw[omega])))
    return FrameFusion(x0=x0, y0=y0, u=u, residual=residual, omega=omega, info=info)


def poisson_depth_at(pts_full, hw_full, depth1, fusion: FrameFusion | None) -> np.ndarray:
    """A frame's fused depth at full-resolution continuous pixels (the evaluation's grid): the level-1 depth
    bilinear from the export grid (as zoomnest.metrics.predicted_depth_at) plus the fusion's residual."""
    d = np.asarray(depth1, np.float64)
    h, w = d.shape
    pts = np.asarray(pts_full, np.float64) * np.array([w / float(hw_full[1]), h / float(hw_full[0])])
    z1 = sample(np.where(d > 0, d, np.nan), pts)
    return z1 if fusion is None else fusion.depth_at(pts, z1)


__all__ = ["FrameFusion", "fuse_frame", "guidance", "poisson_depth_at", "upsample_factor"]
