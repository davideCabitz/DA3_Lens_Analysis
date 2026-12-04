"""GT-free geometry test of demo 3b (docs/ZOOM_DETAIL.md §4): how well does an arm's 3D point cloud re-predict a
held-out photo?

1. The cloud is rendered into the held-out photo's camera as a depth map: z-buffered squares at least as wide as the
   cloud's point spacing in pixels, so neighbouring points close the gaps between them and every cloud renders as a
   solid surface wherever it has points, whatever its density (`fill_ratio` checks it).
2. Every pixel with a depth is projected into a source photo (another photo of the set, used only for its colours),
   kept if the source sees it (the same cloud rendered into the source, depth test) and coloured from the source.
3. Error = 1 - SSIM (grey, 7 x 7 box) between the held-out photo and the warped source, over the pixels whose whole
   window is valid. Better geometry = the warped photo lines up = higher SSIM. Fine structure (edges of carvings) is
   exactly what a wrong depth misplaces.
All in one common frame (COLMAP on all photos, the evaluation model) so every arm is scored with the same cameras.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .imagemetrics import grey, ssim_map


def project(X, w2c, K):
    """Points (N, 3) -> pixel coordinates u, v (pixel centres at +0.5) and depth z."""
    Xc = X @ w2c[:3, :3].T + w2c[:3, 3]
    z = Xc[:, 2]
    zs = torch.where(z.abs() < 1e-12, torch.full_like(z, 1e-12), z)
    return K[0, 0] * Xc[:, 0] / zs + K[0, 2], K[1, 1] * Xc[:, 1] / zs + K[1, 2], z


def splat(X, w2c, K, hw, spacing: float, colors=None, r_max: int = 4):
    """Z-buffer render of points: depth (H, W) (inf = empty) and, with `colors` (N, 3) float, the colour of the
    nearest point per pixel (H, W, 3).

    Each point is drawn as a square of side 2r + 1 >= its footprint (`spacing` in pixels at its depth), i.e.
    r = ceil((footprint - 1) / 2), at most `r_max`: neighbouring points close the gap between them, the z-buffer keeps
    the nearest surface. (Until 2026-12-04 r = floor(footprint / 2): a footprint in [1, 2) px gave 1 px squares with
    holes between them, so a cloud just below 2 px spacing rendered as a speckle; ZOOM_DETAIL.md §8, 3b.)"""
    H, W = int(hw[0]), int(hw[1])
    u, v, z = project(X, w2c, K)
    ok = (z > 1e-6) & torch.isfinite(u) & torch.isfinite(v) & (u > -r_max) & (u < W + r_max) & (v > -r_max) & (v < H + r_max)
    u, v, z = u[ok], v[ok], z[ok]
    col, row = torch.floor(u).long(), torch.floor(v).long()
    foot = spacing * float(K[0, 0]) / z.clamp_min(1e-9)
    rad = torch.clamp(torch.ceil((foot - 1.0) / 2.0), 0, r_max).long()
    cols = colors[ok] if colors is not None else None
    buf = torch.full((H * W,), float("inf"), device=X.device, dtype=z.dtype)

    def offsets():
        for dy in range(-r_max, r_max + 1):
            for dx in range(-r_max, r_max + 1):
                m = rad >= max(abs(dx), abs(dy))
                if not bool(m.any()):
                    continue
                rr, cc = row[m] + dy, col[m] + dx
                ins = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
                yield m, ins, rr[ins] * W + cc[ins]

    for m, ins, idx in offsets():
        buf.scatter_reduce_(0, idx, z[m][ins], reduce="amin", include_self=True)
    rgb = None
    if cols is not None:
        rgb = torch.zeros((H * W, cols.shape[1]), device=X.device, dtype=cols.dtype)
        for m, ins, idx in offsets():
            zz = z[m][ins]
            win = zz <= buf[idx] * (1 + 1e-6)
            rgb[idx[win]] = cols[m][ins][win]
        rgb = rgb.view(H, W, -1)
    return buf.view(H, W), rgb


def fill_ratio(depth, win: int = 7) -> float:
    """How solid a rendered depth map is where it has points: covered pixels / pixels of the covered region after a
    morphological closing with a win x win square (holes up to win - 1 px wide count as inside the region). 1 = solid;
    a speckle of isolated 1 px points spaced 2 px apart gives about 0.25. nan if nothing is covered."""
    m = torch.isfinite(depth).float()[None, None]
    if not bool(m.any()):
        return float("nan")
    p = win // 2
    dil = F.max_pool2d(F.pad(m, (p,) * 4, value=0.0), win, stride=1)
    closed = -F.max_pool2d(F.pad(-dil, (p,) * 4, value=-1.0), win, stride=1)     # erosion; outside counts as covered
    return float(m.sum() / closed.sum().clamp_min(1.0))


def backward_warp(depth_t, K_t, w2c_t, img_s, depth_s, K_s, w2c_s, tol: float = 0.03):
    """Colour every pixel of the target that has a depth from the source photo. img_s (h, w, 3) float in [0, 1],
    depth_s (h, w) the same cloud rendered in the source (visibility). Returns warped (H, W, 3), valid (H, W)."""
    H, W = depth_t.shape
    h, w = depth_s.shape
    dev = depth_t.device
    vv, uu = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    z = depth_t
    has = torch.isfinite(z)
    zf = torch.where(has, z, torch.zeros_like(z))
    Xc = torch.stack([(uu + 0.5 - K_t[0, 2]) / K_t[0, 0] * zf, (vv + 0.5 - K_t[1, 2]) / K_t[1, 1] * zf, zf], -1).view(-1, 3)
    Xw = (Xc - w2c_t[:3, 3]) @ w2c_t[:3, :3]                 # c2w: R^T (x - t)
    us, vs, zs = project(Xw, w2c_s, K_s)
    inside = (us >= 0) & (us < w) & (vs >= 0) & (vs < h) & (zs > 1e-6)
    ui = torch.clamp(torch.floor(us).long(), 0, w - 1)
    vi = torch.clamp(torch.floor(vs).long(), 0, h - 1)
    ds = depth_s[vi, ui]
    visible = torch.isfinite(ds) & (zs <= ds * (1 + tol))
    grid = torch.stack([us / w * 2 - 1, vs / h * 2 - 1], -1).view(1, H, W, 2)
    warped = F.grid_sample(img_s.permute(2, 0, 1)[None], grid.to(img_s.dtype), mode="bilinear",
                           padding_mode="border", align_corners=False)[0].permute(1, 2, 0)
    valid = has & (inside & visible).view(H, W)
    return warped * valid[..., None], valid


def warp_error(target, warped, valid, win: int = 7):
    """1 - SSIM (grey, win x win box) over the target pixels whose whole window is valid. Returns (error, pixels)."""
    if not bool(valid.any()):
        return float("nan"), 0
    g_t = grey(target.permute(2, 0, 1)[None])
    g_w = grey(warped.permute(2, 0, 1)[None])
    s = ssim_map(g_t, g_w, win=win, gaussian=False)[0, 0]
    full = F.avg_pool2d(F.pad(valid.float()[None, None], (win // 2,) * 4), win, stride=1)[0, 0] > 1 - 1e-6
    n = int(full.sum())
    return (float("nan"), 0) if n == 0 else (float(1.0 - s[full].mean()), n)


def median_spacing(P: np.ndarray, sample: int = 200_000, seed: int = 0, k: int = 1) -> float:
    """Median distance from a point to its k-th nearest neighbour (on a random sample of query points). k = 1: the
    usual density measure. k = 4: the gap between neighbouring surface samples, also for a cloud merged from several
    overlapping views, whose nearest neighbour is often a near-duplicate from another view (the splat size of the warp
    test; on a regular grid both are the grid step)."""
    from scipy.spatial import cKDTree

    if len(P) < k + 1:
        return float("nan")
    rng = np.random.default_rng(seed)
    q = P[rng.choice(len(P), min(sample, len(P)), replace=False)]
    d, _ = cKDTree(P).query(q, k=k + 1)
    return float(np.median(d[:, k]))


def roi_box(xyz: np.ndarray, lo_q: float = 5, hi_q: float = 95, margin: float = 0.1):
    """Robust 3D box of points: per-axis percentiles widened by `margin` of the extent."""
    lo, hi = np.percentile(xyz, lo_q, axis=0), np.percentile(xyz, hi_q, axis=0)
    ext = hi - lo
    return lo - margin * ext, hi + margin * ext


def in_box(P: np.ndarray, box) -> np.ndarray:
    lo, hi = box
    return np.all((P >= lo) & (P <= hi), axis=1)
