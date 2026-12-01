"""ROI metrics of ZoomNest (docs/ZOOMNEST.md §6; constants in configs/zoomnest_analysis.yaml).

* Fine-structure error (ETH3D, HiRoom): in every (region, frame) pair of the plan, the frame's predicted depth
  at full GT resolution inside the region's GT footprint, per-pair median scale, then the log-depth gradient
  error (#4 v2 / v3) and AbsRel. Footprints larger than `max_px` are evaluated on a regular sub-grid (stride
  ceil(sqrt(px / max_px))), still far finer than any prediction.
* Local Chamfer distance (DTU, mm): the fused reconstruction (all photos, level 1 + level 2, footprint rule) moved
  to GT by the Sim(3) of its frame cameras onto the GT cameras, then refined per region by ICP with scale; inside
  the region box, accuracy = mean distance prediction -> GT STL, completeness = GT -> prediction (distances >=
  max_dist excluded, as the DTU evaluation does), local CD = their mean. Predictions downsampled on a 0.2 mm grid.
"""

from __future__ import annotations

import numpy as np

from da3.enhancements.foveated.zoom import sample

from .fusion import depth_at_pixels
from .geometry import depth_along_rays, zoom_w2c
from .roi import ROI


# ----------------------------------------------------------------------------- fine structure
def detail_on_grid(pred, gt, mask, min_px: int = 64) -> dict:
    """pred / gt / mask on one grid; per-pair median scale; AbsRel and log-depth gradient error on valid pixels."""
    pred = np.asarray(pred, np.float64)
    gt = np.asarray(gt, np.float64)
    ok = np.asarray(mask, bool) & np.isfinite(pred) & (pred > 0) & np.isfinite(gt) & (gt > 0)
    n = int(ok.sum())
    if n < min_px:
        return {"abs_rel": float("nan"), "grad": float("nan"), "n": n}
    s = float(np.median(gt[ok] / pred[ok]))
    ps = pred * s
    abs_rel = float(np.mean(np.abs(ps[ok] - gt[ok]) / gt[ok]))
    lp = np.log(np.where(ok, ps, 1.0))
    lg = np.log(np.where(ok, gt, 1.0))
    gx = ok[:, 1:] & ok[:, :-1]
    gy = ok[1:, :] & ok[:-1, :]
    e = np.concatenate([np.abs(np.diff(lp, axis=1) - np.diff(lg, axis=1))[gx],
                        np.abs(np.diff(lp, axis=0) - np.diff(lg, axis=0))[gy]])
    return {"abs_rel": abs_rel, "grad": float(e.mean()) if len(e) else float("nan"), "n": n}


def rois_from_meta(meta) -> list:
    out = []
    for k in range(len(np.asarray(meta.get("roi_lo", np.zeros((0, 3)))))):
        out.append(ROI(R=np.asarray(meta["roi_R"][k]), t=np.asarray(meta["roi_t"][k]), lo=np.asarray(meta["roi_lo"][k]),
                       hi=np.asarray(meta["roi_hi"][k]), points=np.zeros((0, 3)), zoom=float(meta["roi_zoom"][k])))
    return out


def l2_entries_from_meta(meta, src=None, exact: bool = False) -> list:
    """[(roi, depth, K, w2c, valid, src)] of the nested level-2 views in a meta file (only successful ones).
    exact (diagnostic): each view read through its exact virtual camera (K_true, the source's level-1 camera rotated
    by R_v) instead of the camera the nesting gave it (block nesting: DA3's own level-2 camera, mapped by the Sim(3);
    per-view nesting already uses the exact one)."""
    if "l2_src" not in meta:
        return []
    out = []
    for k in range(len(meta["l2_src"])):
        if not bool(meta["l2_ok"][k]) or (src is not None and int(meta["l2_src"][k]) != src):
            continue
        s = int(meta["l2_src"][k])
        if exact:
            K, w2c = np.asarray(meta["l2_K_true"][k]), zoom_w2c(meta["w2c1"][s], meta["l2_R_v"][k])
        else:
            K, w2c = np.asarray(meta["l2_K"][k]), np.asarray(meta["l2_w2c"][k])
        out.append((int(meta["l2_roi"][k]), np.asarray(meta["l2_depth"][k]), K, w2c, np.asarray(meta["l2_valid"][k]), s))
    return out


def predicted_depth_at(pts_full, j: int, hw_full, level1_depth, K1=None, w2c1=None, rois=None, l2=None,
                       blend_band: float = 0.05, info: dict | None = None) -> np.ndarray:
    """Frame j's predicted depth at full-resolution continuous pixels. level1_depth: its level-1 map on the
    processed / export grid (a pure resize of the photo: the +zoom photos keep the frames' aspect, so the released
    preprocessing never crops). With level-2 entries, the ZoomNest rule of the export (fusion.depth_at_pixels).
    info: see fusion.depth_at_pixels (diagnostic)."""
    d = np.asarray(level1_depth, np.float64)
    h, w = d.shape
    pts = np.asarray(pts_full, np.float64) * np.array([w / float(hw_full[1]), h / float(hw_full[0])])
    z1 = sample(np.where(d > 0, d, np.nan), pts)
    if not l2:
        if info is not None:
            info["w"], info["tile"] = np.zeros(len(z1)), np.full(len(z1), -1, np.int64)
        return z1
    return depth_at_pixels(pts, z1, K1, w2c1, rois, l2, blend_band, info=info)


def footprint_grid(mask_full, max_px: int = 4_000_000):
    """(rows, cols, stride, (y0, x0)) of the evaluation grid over the footprint's bounding box."""
    ys, xs = np.nonzero(mask_full)
    if not len(ys):
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    stride = max(1, int(np.ceil(np.sqrt((y1 - y0) * (x1 - x0) / float(max_px)))))
    rows, cols = np.arange(y0, y1, stride), np.arange(x0, x1, stride)
    return rows, cols, stride, (y0, x0)


def region_frame_metrics(gt_full, mask_full, depth_fn, max_px: int = 4_000_000) -> dict:
    """Fine-structure metrics of one (region, frame) pair. depth_fn(pts_full (P, 2)) -> predicted depth (P,)."""
    g = footprint_grid(mask_full, max_px)
    if g is None:
        return {"abs_rel": float("nan"), "grad": float("nan"), "n": 0, "stride": 0}
    rows, cols, stride, _ = g
    cc, rr = np.meshgrid(cols, rows)
    pts = np.stack([cc.ravel() + 0.5, rr.ravel() + 0.5], 1)
    pred = np.asarray(depth_fn(pts), np.float64).reshape(rr.shape)
    m = detail_on_grid(pred, gt_full[np.ix_(rows, cols)], mask_full[np.ix_(rows, cols)])
    m["stride"] = int(stride)
    return m


# ----------------------------------------------------------------------------- post-hoc diagnostic (descriptive)
# Defined 2026-12-02 after the HiRoom runs of gate Z1 (ZOOMNEST.md §14): with GT level-1 cameras, the frames whose
# depth level 2 replaced lost fine structure. These numbers explain where; they are no gate and change no arm.
GRAD_CLASSES = ("level1", "border", "level2", "seam")


def grad_error_classes(pred, ref, gt, mask, w, tile) -> dict:
    """Log-depth gradient error of `pred` (the arm) and `ref` (level 1) on the SAME neighbour pairs, split by what
    the arm did to the two pixels (w, tile: fusion.depth_at_pixels info): level1 = both kept level 1; level2 = both
    fully replaced from one level-2 view; seam = both fully replaced, from two views; border = the rest (blend band,
    a level-1 pixel next to a level-2 one). Returns per class {"n", "pred_sum", "ref_sum"} (sums pool over pairs)."""
    pred, ref, gt = (np.asarray(a, np.float64) for a in (pred, ref, gt))
    ok = (np.asarray(mask, bool) & np.isfinite(pred) & (pred > 0) & np.isfinite(ref) & (ref > 0)
          & np.isfinite(gt) & (gt > 0))
    lp, lr, lg = (np.log(np.where(ok, a, 1.0)) for a in (pred, ref, gt))
    w, tile = np.asarray(w, np.float64), np.asarray(tile)
    acc = {c: [0, 0.0, 0.0] for c in GRAD_CLASSES}
    for ax in (1, 0):
        def pair(a):
            return (a[:, 1:], a[:, :-1]) if ax == 1 else (a[1:, :], a[:-1, :])
        oa, ob = pair(ok)
        both = oa & ob
        ep = np.abs(np.diff(lp, axis=ax) - np.diff(lg, axis=ax))[both]
        er = np.abs(np.diff(lr, axis=ax) - np.diff(lg, axis=ax))[both]
        wa, wb = (x[both] for x in pair(w))
        ta, tb = (x[both] for x in pair(tile))
        full = (wa >= 1.0) & (wb >= 1.0)
        cls = {"level1": (wa <= 0.0) & (wb <= 0.0), "level2": full & (ta == tb), "seam": full & (ta != tb)}
        cls["border"] = ~(cls["level1"] | cls["level2"] | cls["seam"])
        for c, sel in cls.items():
            acc[c][0] += int(sel.sum())
            acc[c][1] += float(ep[sel].sum())
            acc[c][2] += float(er[sel].sum())
    return {c: {"n": n, "pred_sum": sp, "ref_sum": sr} for c, (n, sp, sr) in acc.items()}


def pair_diagnostic(gt_full, mask_full, arm_fn, l1_fn, exact_fn=None, max_px: int = 4_000_000) -> dict:
    """One (region, frame) pair whose frame has its own level-2 views, on the grid of region_frame_metrics:
    "l1" the frame's level-1 depth (what the released arm scores), "exactcam" the arm with every level-2 view read
    through its exact virtual camera, "classes" grad_error_classes(arm, level 1), "share" of footprint pixels the
    arm replaced / blended / kept. arm_fn(pts, info) and l1_fn(pts), exact_fn(pts) -> depth (P,)."""
    g = footprint_grid(mask_full, max_px)
    if g is None:
        return {}
    rows, cols, _, _ = g
    cc, rr = np.meshgrid(cols, rows)
    pts = np.stack([cc.ravel() + 0.5, rr.ravel() + 0.5], 1)
    info = {}
    z_arm = np.asarray(arm_fn(pts, info), np.float64).reshape(rr.shape)
    z_l1 = np.asarray(l1_fn(pts), np.float64).reshape(rr.shape)
    gt, m = gt_full[np.ix_(rows, cols)], np.asarray(mask_full, bool)[np.ix_(rows, cols)]
    w, tile = info["w"].reshape(rr.shape), info["tile"].reshape(rr.shape)
    out = {"l1": detail_on_grid(z_l1, gt, m), "classes": grad_error_classes(z_arm, z_l1, gt, m, w, tile)}
    if m.any():
        wm = w[m]
        out["share"] = {"level2": float((wm >= 1.0).mean()), "blend": float(((wm > 0.0) & (wm < 1.0)).mean()),
                        "level1": float((wm <= 0.0).mean())}
    if exact_fn is not None:
        out["exactcam"] = detail_on_grid(np.asarray(exact_fn(pts), np.float64).reshape(rr.shape), gt, m)
    return out


def own_grid_tile(l2_depth, l2_valid, K_tile, R_v, depth1_src, K1_src, w2c1_src, gt_src, K_full_src, hw_full_src,
                  roi, border: int = 28) -> dict:
    """One level-2 view scored on its OWN grid, before anything is transferred into a frame: its nested depth and
    the source's level-1 depth read along the same view rays (bilinear, as the frames are scored), both against the
    source's GT read along those rays (nearest GT pixel; the view pixel -> photo pixel map is the one the view was
    rendered with). Pixels: inside the ROI (level-1 point in the box, the frame rule) where all three exist.
    "*_inner": without a `border` px frame at the view's edges. Detail metrics as detail_on_grid."""
    from da3.enhancements.foveated.zoom import nearest

    from .geometry import pixel_grid, to44

    d2 = np.asarray(l2_depth, np.float64)
    hw = d2.shape
    pts, _ = pixel_grid(hw)
    K_tile, R_v = np.asarray(K_tile, np.float64), np.asarray(R_v, np.float64)
    T = to44(zoom_w2c(w2c1_src, R_v))
    z1 = depth_along_rays(depth1_src, K1_src, w2c1_src, K_tile, T, pts)
    d_t = np.c_[pts, np.ones(len(pts))] @ np.linalg.inv(K_tile).T          # view rays, unit z
    d_s = d_t @ R_v.T                                                       # the same rays in the source camera
    gt = np.asarray(gt_src)                     # ETH3D: 6048 x 4032, read in place (no float64 copy per view)
    Kg = np.diag([gt.shape[1] / float(hw_full_src[1]), gt.shape[0] / float(hw_full_src[0]), 1.0]) @ np.asarray(
        K_full_src, np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = d_s @ Kg.T
        uv = q[:, :2] / q[:, 2:3]
        ins = (d_s[:, 2] > 1e-9) & np.isfinite(uv).all(1) & (uv[:, 0] >= 0) & (uv[:, 0] < gt.shape[1]) \
            & (uv[:, 1] >= 0) & (uv[:, 1] < gt.shape[0])
        zs = np.where(ins, nearest(gt, np.where(np.isfinite(uv), uv, 0.0)), 0.0)
        zg = np.where(ins & (zs > 0), zs / d_s[:, 2], np.nan)
    X = (d_t * np.nan_to_num(z1)[:, None] - T[:3, 3]) @ T[:3, :3]
    in_roi = np.isfinite(z1) & (z1 > 0) & roi.contains(X)
    valid2 = np.asarray(l2_valid, bool).ravel() & (d2.ravel() > 0)
    m = (in_roi & valid2 & np.isfinite(zg)).reshape(hw)
    zg, z1 = zg.reshape(hw), z1.reshape(hw)
    l2 = np.where(valid2.reshape(hw), d2, np.nan)
    inner = np.zeros(hw, bool)
    b = int(border)
    inner[b:hw[0] - b, b:hw[1] - b] = True
    return {"l2": detail_on_grid(l2, zg, m), "l1": detail_on_grid(z1, zg, m),
            "l2_inner": detail_on_grid(l2, zg, m & inner), "l1_inner": detail_on_grid(z1, zg, m & inner),
            "n": int(m.sum())}


# ----------------------------------------------------------------------------- DTU local Chamfer
def voxel_down(P, voxel: float) -> np.ndarray:
    """First point of every occupied voxel, in input order (1-D voxel keys: same result as np.unique(axis=0), faster)."""
    if len(P) == 0 or voxel <= 0:
        return P
    key = np.floor(P / voxel).astype(np.int64)
    key -= key.min(0)
    n = key.max(0) + 1
    if float(n[0]) * float(n[1]) * float(n[2]) >= 2.0 ** 62:            # extent too large for one int64 key
        _, idx = np.unique(key, axis=0, return_index=True)
        return P[np.sort(idx)]
    flat = (key[:, 0] * n[1] + key[:, 1]) * n[2] + key[:, 2]
    _, idx = np.unique(flat, return_index=True)
    return P[np.sort(idx)]


def nn_dist(tree, Q, max_dist: float):
    """Nearest-neighbour distance and index of each query point; inf (index n) at max_dist or beyond.
    The upper bound prunes the tree search. Without it a query far from the cloud visits most of the tree: one DTU
    scene took hours in session 2 (2026-11-30). Every caller excludes distances >= max_dist, so the values used
    are unchanged."""
    return tree.query(np.asarray(Q, np.float64), k=1, distance_upper_bound=float(max_dist), workers=-1)


def icp_sim3(src, dst, iters: int = 20, max_dist: float = 20.0, tol: float = 1e-6):
    """Point-to-point ICP with scale (Umeyama on nearest-neighbour pairs closer than max_dist).
    Returns (s, R, t) with dst ≈ s R src + t, starting from the identity."""
    from scipy.spatial import cKDTree

    from da3.eval.metrics import umeyama

    tree = cKDTree(dst)
    s, R, t = 1.0, np.eye(3), np.zeros(3)
    prev = np.inf
    for _ in range(iters):
        cur = s * src @ R.T + t
        d, j = nn_dist(tree, cur, max_dist)
        keep = d < max_dist
        if keep.sum() < 10:
            break
        R, t, s = umeyama(src[keep], dst[j[keep]])
        err = float(d[keep].mean())
        if abs(prev - err) < tol * max(err, 1e-12):
            break
        prev = err
    return s, R, t


def _sample(X, n, rng):
    """At most n rows of X, a seeded uniform sample without replacement (all rows when n is None or len(X) <= n)."""
    if n is None or len(X) <= n:
        return X
    return X[np.sort(rng.choice(len(X), int(n), replace=False))]


def local_chamfer(pred, gt, lo, hi, max_dist: float = 20.0, down: float = 0.2, icp_margin: float = 0.10,
                  icp_iters: int = 20, icp_points: int | None = 20_000, eval_points: int | None = 200_000,
                  seed: int = 0) -> dict:
    """Local CD of predicted points (already in GT units and frame) inside the box [lo, hi], after a per-region ICP.

    Cost (session 2, 2026-12-01): a region holds ~10^6 predicted points a few mm off a GT surface sampled every
    0.2 mm, so each nearest-neighbour query visits hundreds of GT points; 20 ICP iterations over all of them took
    1-3 h per DTU scene. ICP therefore uses a seeded sample of `icp_points` predicted points (it only estimates a
    7-parameter similarity), and accuracy / completeness are the means over seeded samples of `eval_points` points
    (standard error ~ sd / sqrt(2e5), below 0.01 mm here). None = all points (the definition)."""
    from scipy.spatial import cKDTree

    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    ext = (hi - lo) * icp_margin
    rng = np.random.default_rng(seed)

    def in_box(P, a, b):
        return P[np.all((P >= a) & (P <= b), axis=1)]

    G = in_box(np.asarray(gt, np.float64), lo, hi)
    P_wide = voxel_down(in_box(np.asarray(pred, np.float64), lo - ext, hi + ext), down)
    out = {"acc": float("nan"), "comp": float("nan"), "local_cd": float("nan"), "n_pred": int(len(P_wide)),
           "n_gt": int(len(G)), "icp_scale": float("nan")}
    if len(G) < 50 or len(P_wide) < 50:
        return out
    s, R, t = icp_sim3(_sample(P_wide, icp_points, rng), in_box(np.asarray(gt, np.float64), lo - ext, hi + ext),
                       icp_iters, max_dist)
    P = in_box(s * P_wide @ R.T + t, lo, hi)
    if len(P) < 50:
        return out
    d_pg, _ = nn_dist(cKDTree(G), _sample(P, eval_points, rng), max_dist)
    d_gp, _ = nn_dist(cKDTree(P), _sample(G, eval_points, rng), max_dist)
    acc = float(d_pg[d_pg < max_dist].mean()) if (d_pg < max_dist).any() else float("nan")
    comp = float(d_gp[d_gp < max_dist].mean()) if (d_gp < max_dist).any() else float("nan")
    out.update(acc=acc, comp=comp, local_cd=0.5 * (acc + comp), n_pred=int(len(P)), icp_scale=float(s))
    return out
