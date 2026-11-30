"""Camera geometry of ZoomNest (docs/ZOOMNEST.md §3).

Conventions (as da3.geometry and foveated/zoom.py): w2c maps world to camera, X_c = R X_w + t;
continuous pixel coordinates with pixel centres at +0.5; a centred principal point is at (W/2, H/2).
A virtual zoom view is a pure rotation R_v of a source camera (X_src = R_v X_zoom) with its own
pinhole intrinsics, so its pixels map exactly onto source rays for any scene depth.
"""

from __future__ import annotations

import numpy as np

from da3.enhancements.foveated.zoom import ZoomView


def to44(w2c) -> np.ndarray:
    w2c = np.asarray(w2c, np.float64)
    if w2c.shape[-2:] == (4, 4):
        return w2c.copy()
    out = np.eye(4)
    out[:3, :4] = w2c[:3, :4]
    return out


def center(w2c) -> np.ndarray:
    T = to44(w2c)
    return -T[:3, :3].T @ T[:3, 3]


def pixel_grid(hw, stride: int = 1):
    """(P, 2) continuous coordinates of pixel centres (every `stride`-th pixel) and their (row, col) indices."""
    H, W = int(hw[0]), int(hw[1])
    ys, xs = np.arange(0, H, stride), np.arange(0, W, stride)
    xx, yy = np.meshgrid(xs, ys)
    return np.stack([xx.ravel() + 0.5, yy.ravel() + 0.5], 1), (yy.ravel(), xx.ravel())


def unproject(depth, K, w2c, stride: int = 1, valid=None):
    """World points of a z-depth map (invalid <= 0). Returns (X (P, 3), (rows, cols))."""
    d = np.asarray(depth, np.float64)
    pts, (r, c) = pixel_grid(d.shape, stride)
    z = d[r, c]
    ok = np.isfinite(z) & (z > 0)
    if valid is not None:
        ok &= np.asarray(valid, bool)[r, c]
    pts, z, r, c = pts[ok], z[ok], r[ok], c[ok]
    rays = np.c_[pts, np.ones(len(pts))] @ np.linalg.inv(np.asarray(K, np.float64)).T
    Xc = rays * z[:, None]
    T = to44(w2c)
    Xw = (Xc - T[:3, 3]) @ T[:3, :3]
    return Xw, (r, c)


def project(X, K, w2c):
    """(uv (P, 2) continuous, z (P,)) of world points."""
    T = to44(w2c)
    Xc = np.asarray(X, np.float64) @ T[:3, :3].T + T[:3, 3]
    z = Xc[:, 2]
    q = Xc @ np.asarray(K, np.float64).T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = q[:, :2] / q[:, 2:3]
    return uv, z


def inside(uv, hw) -> np.ndarray:
    return (uv[:, 0] >= 0) & (uv[:, 0] < hw[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < hw[0])


def lookat_rotation(direction) -> np.ndarray:
    """R_v (zoom -> source) whose optical axis is `direction` (source-camera coordinates) with minimal
    roll w.r.t. the source camera (the construction of foveated.zoom.zoom_view)."""
    z = np.asarray(direction, np.float64)
    z = z / np.linalg.norm(z)
    x = np.array([1.0, 0.0, 0.0]) - z[0] * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


def fixed_focal_view(K0, center_xy, focal: float, hw) -> ZoomView:
    """Virtual camera of the source camera K0 looking at source pixel `center_xy`, with focal length
    `focal` (pixels per radian at the view size hw) and a centred principal point."""
    K0 = np.asarray(K0, np.float64)
    d = np.linalg.inv(K0) @ np.array([float(center_xy[0]), float(center_xy[1]), 1.0])
    R_v = lookat_rotation(d)
    H, W = int(hw[0]), int(hw[1])
    K = np.array([[float(focal), 0.0, W / 2.0], [0.0, float(focal), H / 2.0], [0.0, 0.0, 1.0]])
    return ZoomView(R_v=R_v, K=K, hw=(H, W), box=(0, 0, 0, 0))


def rotated_view(zv: ZoomView, offset_xy, hw=None) -> ZoomView:
    """A tile of `zv`: same centre and focal, optical axis through the zv image point at `offset_xy`
    pixels from its principal point (exact pinhole tiling by rotation)."""
    f = float(zv.K[0, 0])
    d_zoom = np.array([float(offset_xy[0]) / f, float(offset_xy[1]) / f, 1.0])
    R_v = lookat_rotation(zv.R_v @ d_zoom)
    H, W = (zv.hw if hw is None else (int(hw[0]), int(hw[1])))
    K = np.array([[f, 0.0, W / 2.0], [0.0, f, H / 2.0], [0.0, 0.0, 1.0]])
    return ZoomView(R_v=R_v, K=K, hw=(H, W), box=zv.box)


def zoom_w2c(w2c_src, R_v) -> np.ndarray:
    """World-to-camera (4, 4) of a virtual view of a source camera: X_zoom = R_v^T X_src."""
    T = to44(w2c_src)
    Rz = np.eye(4)
    Rz[:3, :3] = np.asarray(R_v, np.float64).T
    return Rz @ T


def depth_along_rays(depth_v, K_v, w2c_v, K_j, w2c_j, pts_j) -> np.ndarray:
    """z-depth in camera j at its continuous pixels `pts_j`, read from view v's depth map by treating the
    two cameras as sharing their centre (exact for a virtual view of camera j; a close approximation
    when v was re-placed by the block Sim(3)). NaN where v does not see the ray."""
    from da3.enhancements.foveated.zoom import sample

    Tj, Tv = to44(w2c_j), to44(w2c_v)
    d_j = np.c_[pts_j, np.ones(len(pts_j))] @ np.linalg.inv(np.asarray(K_j, np.float64)).T   # unit z in camera j
    d_v = d_j @ (Tv[:3, :3] @ Tj[:3, :3].T).T                                              # same rays in camera v
    with np.errstate(divide="ignore", invalid="ignore"):
        q = d_v @ np.asarray(K_v, np.float64).T
        uv = q[:, :2] / q[:, 2:3]
        z_v = sample(np.where(np.asarray(depth_v) > 0, depth_v, np.nan), uv)
        t = z_v / d_v[:, 2]
    return np.where((d_v[:, 2] > 1e-9) & np.isfinite(t) & (t > 0), t, np.nan)


def footprint(depth, focal: float) -> np.ndarray:
    """Metres (scene units) per pixel of a z-depth map predicted at focal length `focal` (pixels)."""
    return np.asarray(depth, np.float64) / float(focal)
