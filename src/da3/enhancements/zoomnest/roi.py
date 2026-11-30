"""Step 3 of ZoomNest: the 3D region of interest of a zoomed photo (docs/ZOOMNEST.md §3).

The ROI is the level-1 surface inside the zoomed photo's frustum: the first-surface level-1 points
of the NON-zoomed views that project inside the zoomed photo. It uses the zoomed photo's viewing rays,
not its own depth, so it survives a zoomed photo that level 1 placed too close ("zoom = moving
closer", #4). The box is axis-aligned in the zoomed camera's frame (it follows the frustum).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import inside, project, to44, unproject


@dataclass
class ROI:
    R: np.ndarray            # (3, 3) world -> box frame rotation (the zoomed camera's)
    t: np.ndarray            # (3,)
    lo: np.ndarray           # (3,) box corners in the box frame
    hi: np.ndarray
    points: np.ndarray       # (P, 3) world points of the region surface (subsampled)
    zoomed: list = field(default_factory=list)   # photo indices of the zoomed photos behind it
    zoom: float = 1.0        # largest zoom among them

    def to_box(self, X) -> np.ndarray:
        return np.asarray(X, np.float64) @ self.R.T + self.t

    def contains(self, X, margin: float = 0.0) -> np.ndarray:
        Xb = self.to_box(X)
        ext = (self.hi - self.lo) * margin
        return np.all((Xb >= self.lo - ext) & (Xb <= self.hi + ext), axis=1)

    def depth_inside(self, X) -> np.ndarray:
        """How deep inside the box each point is, as a fraction of the box size along the nearest face
        (0 on the boundary, < 0 outside). Used for the blend band."""
        Xb = self.to_box(X)
        size = np.maximum(self.hi - self.lo, 1e-12)
        return np.min(np.minimum(Xb - self.lo, self.hi - Xb) / size, axis=1)

    @property
    def center_world(self) -> np.ndarray:
        return ((self.lo + self.hi) / 2.0 - self.t) @ self.R

    @property
    def radius(self) -> float:
        return float(np.linalg.norm(self.hi - self.lo) / 2.0)

    def corners_world(self) -> np.ndarray:
        c = np.array([[x, y, z] for x in (self.lo[0], self.hi[0]) for y in (self.lo[1], self.hi[1])
                      for z in (self.lo[2], self.hi[2])])
        return (c - self.t) @ self.R

    def volume(self) -> float:
        return float(np.prod(np.maximum(self.hi - self.lo, 0.0)))

    def to_dict(self) -> dict:
        return {"R": self.R, "t": self.t, "lo": self.lo, "hi": self.hi, "zoomed": np.asarray(self.zoomed, np.int32),
                "zoom": float(self.zoom)}


def roi_from_zoomed(z: int, depths, Ks, w2cs, normal, hws, stride: int = 4, lo_pct: float = 5.0,
                    hi_pct: float = 95.0, margin: float = 0.10, bins: int = 32, tol: float = 0.03,
                    min_points: int = 50, max_points: int = 20000, zoom: float = 1.0, seed: int = 0):
    """ROI of zoomed photo z from the level-1 prediction (depths / Ks / w2cs per photo, in each photo's
    processed frame; hws its size). `normal`: indices of the non-zoomed photos. None if too few points."""
    Kz, Tz, hwz = np.asarray(Ks[z], np.float64), to44(w2cs[z]), hws[z]
    pts = []
    for j in normal:
        X, _ = unproject(depths[j], Ks[j], w2cs[j], stride=stride)
        if not len(X):
            continue
        uv, zc = project(X, Kz, Tz)
        ok = inside(uv, hwz) & (zc > 0)
        pts.append((X[ok], uv[ok], zc[ok]))
    if not pts:
        return None
    X = np.concatenate([p[0] for p in pts])
    uv = np.concatenate([p[1] for p in pts])
    zc = np.concatenate([p[2] for p in pts])
    if len(X) < min_points:
        return None
    # first surface: per coarse bin of the zoomed image, keep points within tol of the nearest one
    bx = np.clip((uv[:, 0] / hwz[1] * bins).astype(int), 0, bins - 1)
    by = np.clip((uv[:, 1] / hwz[0] * bins).astype(int), 0, bins - 1)
    b = by * bins + bx
    zmin = np.full(bins * bins, np.inf)
    np.minimum.at(zmin, b, zc)
    keep = zc <= zmin[b] * (1.0 + tol)
    X, zc = X[keep], zc[keep]
    if len(X) < min_points:
        return None
    Xb = X @ Tz[:3, :3].T + Tz[:3, 3]
    lo, hi = np.percentile(Xb, lo_pct, axis=0), np.percentile(Xb, hi_pct, axis=0)
    # margin per axis, at least margin x the largest extent (a flat region still gets a thickness)
    ext = np.maximum((hi - lo) * margin, margin * float((hi - lo).max()))
    lo, hi = lo - ext, hi + ext
    sel = np.all((Xb >= lo) & (Xb <= hi), axis=1)
    X = X[sel]
    if len(X) > max_points:
        X = X[np.random.default_rng(seed).choice(len(X), max_points, replace=False)]
    return ROI(R=Tz[:3, :3].copy(), t=Tz[:3, 3].copy(), lo=lo, hi=hi, points=X, zoomed=[int(z)], zoom=float(zoom))


def box_iou(a: ROI, b: ROI, n: int = 4000, seed: int = 0) -> float:
    """IoU of two boxes in different frames, by Monte Carlo sampling of each box."""
    rng = np.random.default_rng(seed)

    def frac_in(src: ROI, dst: ROI) -> float:
        u = rng.random((n, 3))
        Xb = src.lo + u * (src.hi - src.lo)
        Xw = (Xb - src.t) @ src.R
        return float(dst.contains(Xw).mean())

    va, vb = a.volume(), b.volume()
    if va <= 0 or vb <= 0:
        return 0.0
    inter = 0.5 * (frac_in(a, b) * va + frac_in(b, a) * vb)
    return float(inter / max(va + vb - inter, 1e-12))


def merge(a: ROI, b: ROI) -> ROI:
    """Union of two ROIs, in the frame of the one with the larger zoom (its box grows to hold both)."""
    base, other = (a, b) if a.zoom >= b.zoom else (b, a)
    Xb = base.to_box(np.concatenate([base.corners_world(), other.corners_world()]))
    return ROI(R=base.R, t=base.t, lo=Xb.min(0), hi=Xb.max(0), points=np.concatenate([base.points, other.points]),
               zoomed=sorted(set(base.zoomed) | set(other.zoomed)), zoom=max(a.zoom, b.zoom))


def merge_rois(rois, iou: float = 0.30) -> list:
    """Greedy merging of overlapping ROIs (IoU > iou), largest zoom first."""
    out = []
    for r in sorted([r for r in rois if r is not None], key=lambda r: -r.zoom):
        for i, o in enumerate(out):
            if box_iou(r, o) > iou:
                out[i] = merge(o, r)
                break
        else:
            out.append(r)
    return out
