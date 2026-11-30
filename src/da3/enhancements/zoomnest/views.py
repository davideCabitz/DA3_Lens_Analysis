"""Step 4 of ZoomNest: the level-2 views of one ROI (docs/ZOOMNEST.md §3).

Every photo that sees the ROI gets virtual zoom views (exact rotations of its camera) at ONE shared
angular resolution f2 (pixels per radian at the tile size), rendered from its full-resolution original.
Tiles are square, `res` px, so the level-2 pass runs DA3's released code path on one stacked batch.

Eligibility (frozen config): >= visibility_min of the ROI points pass the level-1 depth test; native
angular resolution >= f2 / max_upscale; the ROI image at f2 at least min_roi_px. Order: the zoomed
photos behind the ROI first (they mark the region), then the others by native sampling density over
the ROI (focal / distance, pixels per scene unit), finest first. Whole photos (all their tiles) are
added until the cap (views for lam = 1, tiles for lam = 2) or the token budget is reached.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from da3.enhancements.foveated.zoom import ZoomView, render_zoom, zoom_to_source

from .geometry import fixed_focal_view, inside, lookat_rotation, project, rotated_view, to44


@dataclass
class L2View:
    src: int                 # photo index
    zv: ZoomView             # R_v (zoom -> source camera), K (focal f2, centred), hw
    tile: int
    focal_native: float      # source focal length at full resolution (pixels)
    upscale: float           # f2 / native angular resolution of the source (rendering scale)
    density: float           # native sampling density over the ROI (pixels per scene unit)


def _visible_fraction(P, depth, K, w2c, tol: float = 0.05) -> float:
    uv, z = project(P, K, w2c)
    hw = depth.shape
    ok = inside(uv, hw) & (z > 0)
    if not ok.any():
        return 0.0
    d = depth[np.clip(uv[ok, 1].astype(int), 0, hw[0] - 1), np.clip(uv[ok, 0].astype(int), 0, hw[1] - 1)]
    vis = (d > 0) & (z[ok] <= d * (1.0 + tol))
    return float(vis.sum()) / float(len(P))


def tile_offsets(w_req: float, h_req: float, side: int, overlap: float):
    """Tile centre offsets (pixels from the principal point) covering a w_req x h_req ROI image."""
    def axis(n_req):
        if n_req <= side:
            return [0.0]
        step = side * (1.0 - overlap)
        k = int(np.ceil((n_req - side) / step)) + 1
        span = (k - 1) * step
        return list(np.linspace(-span / 2.0, span / 2.0, k))
    return [(ox, oy) for oy in axis(h_req) for ox in axis(w_req)]


def plan_level2(roi, photos_hw, K_full, w2c, depth1, K1, f2: float, side: int, cap: int, *, visibility_min=0.5,
                max_upscale=2.0, min_roi_px=224, overlap=0.10, margin=0.0, token_budget=None, focal_override=None,
                max_points: int = 2000, seed: int = 0):
    """Level-2 views of one ROI. photos_hw / K_full: full-resolution sizes and intrinsics of every photo;
    w2c: level-1 cameras; depth1 / K1: level-1 depth and intrinsics in the processed frames.
    focal_override: optional per-photo focal (zoomnest_mixed: each view at its own resolution).
    margin: extra margin on the ROI image size; 0 by default, because the ROI box already carries the frozen
    10% margin (applying it twice made every lam = 1 view need two tiles; fixed 2026-11-30, ZOOMNEST.md §14).
    Returns (views, info) with info["candidates"] = per-photo diagnostics."""
    P = roi.points
    if len(P) > max_points:
        P = P[np.random.default_rng(seed).choice(len(P), max_points, replace=False)]
    zoomed = set(int(i) for i in roi.zoomed)
    cands, diag = [], []
    for i in range(len(photos_hw)):
        vis = _visible_fraction(P, np.asarray(depth1[i]), K1[i], w2c[i])
        fn = float(0.5 * (K_full[i][0, 0] + K_full[i][1, 1]))
        f_i = float(focal_override[i]) if focal_override is not None else float(f2)
        up = f_i / fn
        rec = {"photo": i, "visible": vis, "upscale": up, "eligible": False, "reason": ""}
        diag.append(rec)
        if vis < visibility_min:
            rec["reason"] = "not visible"
            continue
        if up > max_upscale:
            rec["reason"] = "too few pixels"
            continue
        # only the part of the ROI inside this photo sets the view centre and the tiles: ROI points outside
        # the photo made tiles that miss it entirely (empty render; fixed 2026-11-30, ZOOMNEST.md §14)
        hw_i = (int(photos_hw[i][0]), int(photos_hw[i][1]))
        uv, z = project(P, K_full[i], w2c[i])
        ok = (z > 0) & np.isfinite(uv).all(1)
        ok &= inside(np.where(np.isfinite(uv), uv, -1.0), hw_i)
        if ok.sum() < 10:
            rec["reason"] = "not in the photo"
            continue
        c_xy = np.median(uv[ok], axis=0)
        zv0 = fixed_focal_view(K_full[i], c_xy, f_i, (side, side))
        # ROI extent in the virtual camera at f_i
        T = to44(w2c[i])
        Xc = P[ok] @ T[:3, :3].T + T[:3, 3]
        Xz = Xc @ zv0.R_v                                  # zoom-camera coordinates (X_zoom = R_v^T X_src)
        front = Xz[:, 2] > 1e-9
        if front.sum() < 10:
            rec["reason"] = "behind"
            continue
        x, y = f_i * Xz[front, 0] / Xz[front, 2], f_i * Xz[front, 1] / Xz[front, 2]
        w_req = 2.0 * np.percentile(np.abs(x), 99) * (1.0 + margin)
        h_req = 2.0 * np.percentile(np.abs(y), 99) * (1.0 + margin)
        if max(w_req, h_req) < min_roi_px:
            rec["reason"] = "roi too small"
            continue
        offs = tile_offsets(w_req, h_req, side, overlap)
        tiles = [zv0] if len(offs) == 1 else [rotated_view(zv0, o, (side, side)) for o in offs]
        cover = [coverage(t, K_full[i], hw_i) for t in tiles]
        tiles = [t for t, c in zip(tiles, cover) if c > 0.0]      # a tile with no pixel of the photo has no content
        rec["coverage"] = cover
        if not tiles:
            rec["reason"] = "no tile in the photo"
            continue
        density = fn / float(np.median(Xc[:, 2][Xc[:, 2] > 0])) if (Xc[:, 2] > 0).any() else 0.0
        rec.update(eligible=True, tiles=len(tiles), density=density)
        cands.append((0 if i in zoomed else 1, -density, i, tiles, fn, up, density))
    cands.sort(key=lambda c: (c[0], c[1], c[2]))
    views, tokens_per_tile = [], (side // 14) ** 2
    for _, _, i, tiles, fn, up, dens in cands:
        if len(views) + len(tiles) > cap:
            continue
        if token_budget is not None and (len(views) + len(tiles)) * tokens_per_tile > token_budget:
            continue
        views += [L2View(src=i, zv=t, tile=k, focal_native=fn, upscale=up, density=dens) for k, t in enumerate(tiles)]
    return views, {"candidates": diag}


def render_level2(views, originals, K_full) -> np.ndarray:
    """(N2, side, side, 3) uint8 level-2 images rendered from the full-resolution originals."""
    return np.stack([render_zoom(np.asarray(originals[v.src]), K_full[v.src], v.zv) for v in views])


def _in_photo(zv: ZoomView, K_full_src, hw_full_src) -> np.ndarray:
    q = zoom_to_source(zv, K_full_src)
    H, W = int(hw_full_src[0]), int(hw_full_src[1])
    ok = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
    return ok.reshape(zv.hw)


def coverage(zv: ZoomView, K_full_src, hw_full_src) -> float:
    """Fraction of a virtual view's pixels whose source ray hits the source photo."""
    return float(_in_photo(zv, K_full_src, hw_full_src).mean())


def source_valid(view: L2View, K_full_src, hw_full_src) -> np.ndarray:
    """(side, side) bool: level-2 pixels whose source ray hits the source photo (render_zoom replicates the
    border elsewhere, so those pixels carry no real image content and are never used)."""
    return _in_photo(view.zv, K_full_src, hw_full_src)


def view_rotation_check(R_v) -> float:
    """Orthonormality error of a view rotation (diagnostic for tests)."""
    R = np.asarray(R_v, np.float64)
    return float(np.abs(R.T @ R - np.eye(3)).max())


__all__ = ["L2View", "coverage", "lookat_rotation", "plan_level2", "render_level2", "source_valid", "tile_offsets",
           "view_rotation_check"]
