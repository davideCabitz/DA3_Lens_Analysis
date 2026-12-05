"""Scores and decision rules of demo 3c (docs/FAR_ZOOM.md §6-7): every arm's point cloud against the close-range
reference inside each detail region, and the paired sign tests of the 3DGS arms.

* Region of a detail: the sparse points of the evaluation model (COLMAP on all photos) seen by >= 2 of the detail's
  zoomed photos, in a frame facing those cameras (x right, y down, z away from them: like a photo of the detail);
  box = 5-95 percentiles per axis, widened by 10% of its largest side.
* Reference: COLMAP PatchMatch on the detail's close-range photos only (sources: the same detail's reference photos),
  cameras from the evaluation model, so it is in the evaluation frame by construction.
* Scores inside the box, both clouds thinned on one voxel grid (VOXEL = 0.25% of the box diagonal, so density does not
  count): precision / recall / F-score at 0.5 / 1 / 2% of the diagonal (primary: 1%, after ICP); accuracy /
  completeness = mean distances below 5% of the diagonal, relative to it. `aligned`: the arm as its cameras put it
  (Sim(3) on the shared cameras); `icp`: after a coarse-to-fine ICP with scale on the region (its shape only).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np

TAUS = (0.005, 0.01, 0.02)     # F-score thresholds, fractions of the region diagonal
PRIMARY_TAU = 0.01
VOXEL = 0.0025                 # common thinning grid, fraction of the diagonal
CAP = 0.05                     # accuracy / completeness ignore distances beyond this fraction of the diagonal


def tau_key(t: float) -> str:
    return f"{100 * t:g}%"


@dataclass
class Region:
    """A box around one detail. R: rows = the region's x (right), y (down), z (away from the zoomed cameras) in
    world coordinates; lo / hi: the box in region coordinates around `centre`."""
    name: str
    R: np.ndarray
    centre: np.ndarray
    lo: np.ndarray
    hi: np.ndarray

    def local(self, X) -> np.ndarray:
        return (np.asarray(X, np.float64) - self.centre) @ self.R.T

    def contains(self, X, margin: float = 0.0) -> np.ndarray:
        """Inside the box widened by `margin` x its largest side."""
        X = np.asarray(X, np.float64)
        if not len(X):
            return np.zeros(0, bool)
        q = self.local(X)
        ext = margin * float((self.hi - self.lo).max())
        return np.all((q >= self.lo - ext) & (q <= self.hi + ext), axis=1)

    @property
    def diag(self) -> float:
        return float(np.linalg.norm(self.hi - self.lo))

    def to_json(self) -> dict:
        return {"name": self.name, "R": self.R.tolist(), "centre": self.centre.tolist(), "lo": self.lo.tolist(),
                "hi": self.hi.tolist(), "diag": self.diag}

    @classmethod
    def from_json(cls, d: dict) -> "Region":
        return cls(d["name"], np.asarray(d["R"], np.float64), np.asarray(d["centre"], np.float64),
                   np.asarray(d["lo"], np.float64), np.asarray(d["hi"], np.float64))


def camera_centres(w2c) -> np.ndarray:
    W = np.asarray(w2c, np.float64).reshape(-1, 4, 4)
    return -(np.swapaxes(W[:, :3, :3], 1, 2) @ W[:, :3, 3:4])[..., 0]


def region_from_points(name: str, xyz, cams_w2c, lo_q: float = 5, hi_q: float = 95, margin: float = 0.1) -> Region:
    """The box of a detail from its sparse points, facing the cameras that zoomed on it (their mean viewing
    direction = z, their mean down direction = y)."""
    xyz = np.asarray(xyz, np.float64)
    W = np.asarray(cams_w2c, np.float64).reshape(-1, 4, 4)
    c = np.median(xyz, 0)
    f = c - camera_centres(W).mean(0)
    f /= np.linalg.norm(f)
    down = W[:, 1, :3].mean(0)                         # each camera's y axis (down) in world coordinates
    y = down - (down @ f) * f
    if np.linalg.norm(y) < 1e-6:                       # looking straight down: any perpendicular will do
        y = np.cross(f, [1.0, 0.0, 0.0] if abs(f[0]) < 0.9 else [0.0, 1.0, 0.0])
    y /= np.linalg.norm(y)
    R = np.stack([np.cross(y, f), y, f])               # right-handed, like an OpenCV camera
    q = (xyz - c) @ R.T
    lo, hi = np.percentile(q, lo_q, axis=0), np.percentile(q, hi_q, axis=0)
    ext = margin * float((hi - lo).max())
    return Region(name, R, c, lo - ext, hi + ext)


def pixel_footprint(w2c, K, hw, X) -> float | None:
    """Size of one pixel at the world point X (world units) for a camera that has X in its image, else None."""
    w2c, K = np.asarray(w2c, np.float64), np.asarray(K, np.float64)
    Xc = w2c[:3, :3] @ np.asarray(X, np.float64) + w2c[:3, 3]
    if Xc[2] <= 0:
        return None
    u, v = K[0, 0] * Xc[0] / Xc[2] + K[0, 2], K[1, 1] * Xc[1] / Xc[2] + K[1, 2]
    if not (0 <= u < hw[1] and 0 <= v < hw[0]):
        return None
    return float(Xc[2] / K[0, 0])


# ----------------------------------------------------------------------------- scores
def _sample(X, n, rng):
    return X if n is None or len(X) <= n else X[np.sort(rng.choice(len(X), int(n), replace=False))]


def thinned_count(X, region: Region, voxel: float = VOXEL) -> int:
    """Points of X inside the region after the common thinning (occupied voxels of `voxel` x the diagonal)."""
    from da3.enhancements.zoomnest.metrics import voxel_down

    X = np.asarray(X, np.float64)
    return int(len(voxel_down(X[region.contains(X)], voxel * region.diag)))


def score_cloud(pred, ref, region: Region, taus=TAUS, voxel: float = VOXEL, cap: float = CAP,
                max_eval: int | None = 300_000, min_ref: int = 100, seed: int = 0) -> dict:
    """Precision / recall / F-score at each tau and accuracy / completeness of `pred` against `ref` inside the region
    (both thinned on one voxel grid). Distances of points near the box edge are taken to the other cloud in a box
    widened by `cap` (a surface just outside the box is not a miss). Distances relative to the diagonal."""
    from scipy.spatial import cKDTree

    from da3.enhancements.zoomnest.metrics import nn_dist, voxel_down

    d = region.diag
    pad = cap * d / float((region.hi - region.lo).max())
    pred, ref = np.asarray(pred, np.float64), np.asarray(ref, np.float64)
    P_in, G_in = voxel_down(pred[region.contains(pred)], voxel * d), voxel_down(ref[region.contains(ref)], voxel * d)
    out = {"n_pred": int(len(P_in)), "n_ref": int(len(G_in)), "acc": float("nan"), "comp": float("nan"),
           "chamfer": float("nan"), "precision": {}, "recall": {}, "fscore": {}}
    for t in taus:
        out["precision"][tau_key(t)] = out["recall"][tau_key(t)] = out["fscore"][tau_key(t)] = float("nan")
    if len(G_in) < min_ref:
        return out
    if len(P_in) == 0:
        for t in taus:
            out["precision"][tau_key(t)], out["recall"][tau_key(t)], out["fscore"][tau_key(t)] = float("nan"), 0.0, 0.0
        return out
    P_wide = voxel_down(pred[region.contains(pred, pad)], voxel * d)
    G_wide = voxel_down(ref[region.contains(ref, pad)], voxel * d)
    rng = np.random.default_rng(seed)
    bound = max(cap, max(taus)) * d
    d_pg, _ = nn_dist(cKDTree(G_wide), _sample(P_in, max_eval, rng), bound)
    d_gp, _ = nn_dist(cKDTree(P_wide), _sample(G_in, max_eval, rng), bound)
    for t in taus:
        p, r = float(np.mean(d_pg < t * d)), float(np.mean(d_gp < t * d))
        out["precision"][tau_key(t)], out["recall"][tau_key(t)] = p, r
        out["fscore"][tau_key(t)] = 2 * p * r / (p + r) if p + r > 0 else 0.0
    a, c = d_pg[d_pg < cap * d], d_gp[d_gp < cap * d]
    out["acc"] = float(a.mean() / d) if len(a) else float("nan")
    out["comp"] = float(c.mean() / d) if len(c) else float("nan")
    out["chamfer"] = 0.5 * (out["acc"] + out["comp"])
    return out


def icp_region(pred, ref, region: Region, steps=(0.25, 0.10, 0.04, 0.015), margin: float = 0.25, points: int = 20_000,
               iters: int = 20, seed: int = 0):
    """Coarse-to-fine ICP with scale of the arm's points near the region (box + `margin` x its largest side) onto the
    reference (box + margin + the first step), max pair distance `steps` x the diagonal, one ICP each: the first step
    catches a detail that the cameras put up to about a quarter of the diagonal off. Returns (s, R, t) with
    ref ~ s R pred + t, and what it moved (scale, rotation, shift of the region centre relative to the diagonal)."""
    from da3.enhancements.zoomnest.metrics import icp_sim3, voxel_down

    from .geom import rotation_angle_deg

    d = region.diag
    pred, ref = np.asarray(pred, np.float64), np.asarray(ref, np.float64)
    src = voxel_down(pred[region.contains(pred, margin)], VOXEL * d)
    dst = voxel_down(ref[region.contains(ref, margin + max(steps))], VOXEL * d)
    s, R, t = 1.0, np.eye(3), np.zeros(3)
    if len(src) < 50 or len(dst) < 50:
        return s, R, t, {"ok": False, "scale": 1.0, "rot_deg": 0.0, "shift_rel": 0.0}
    src = _sample(src, points, np.random.default_rng(seed))
    for md in steps:
        s2, R2, t2 = icp_sim3(s * src @ R.T + t, dst, iters, md * d)
        s, R, t = s2 * s, R2 @ R, s2 * R2 @ t + t2
    moved = s * R @ region.centre + t - region.centre
    return s, R, t, {"ok": True, "scale": float(s), "rot_deg": rotation_angle_deg(R, np.eye(3)),
                     "shift_rel": float(np.linalg.norm(moved) / d)}


def apply_sim3(P, s, R, t) -> np.ndarray:
    return float(s) * np.asarray(P, np.float64) @ np.asarray(R).T + np.asarray(t)


# ----------------------------------------------------------------------------- pictures of a region
def ortho_image(P, C, region: Region, width: int = 480, fill: int = 2):
    """Orthographic view of the points inside the region, seen from the zoomed cameras' side: colour (H, W, 3)
    uint8 and depth along z (H, W; nan = empty; the nearest point per pixel). Small holes filled `fill` times."""
    import cv2

    lo, hi = region.lo, region.hi
    H = max(1, round(width * (hi[1] - lo[1]) / max(hi[0] - lo[0], 1e-12)))
    img = np.zeros((H, width, 3), np.uint8)
    dep = np.full((H, width), np.nan)
    keep = region.contains(P)
    if keep.any():
        q, col = region.local(np.asarray(P)[keep]), np.asarray(C)[keep]
        u = np.clip(((q[:, 0] - lo[0]) / (hi[0] - lo[0]) * width).astype(int), 0, width - 1)
        v = np.clip(((q[:, 1] - lo[1]) / (hi[1] - lo[1]) * H).astype(int), 0, H - 1)
        order = np.argsort(-q[:, 2])                     # far first: the nearest point is written last
        img[v[order], u[order]] = col[order]
        dep[v[order], u[order]] = q[order, 2]
    k = np.ones((3, 3), np.uint8)
    for _ in range(fill):                                # close pinholes for viewing (never scored)
        empty = ~np.isfinite(dep)
        d_near = -cv2.dilate(np.where(empty, -np.inf, -dep).astype(np.float32), k)      # nearest neighbour depth
        grown = cv2.dilate(img, k)
        fillable = empty & np.isfinite(d_near)
        img[fillable] = grown[fillable]
        dep[fillable] = d_near[fillable]
    return img, dep


def relief(dep, light=(-0.5, -0.6, -0.62)) -> np.ndarray:
    """Grey shading of an ortho depth map (its surface normals lit from the upper left): shows the geometry's
    fine structure without its colours. Empty pixels black."""
    d = np.asarray(dep, np.float64)
    ok = np.isfinite(d)
    if ok.sum() < 4:
        return np.zeros(d.shape + (3,), np.uint8)
    z = np.where(ok, d, np.nanmedian(d[ok]))
    span = float(np.nanpercentile(d[ok], 98) - np.nanpercentile(d[ok], 2)) or 1.0
    gy, gx = np.gradient(z / span * 0.25 * max(d.shape))
    n = np.stack([-gx, -gy, -np.ones_like(z)], -1)      # z points away from the viewer
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    L = np.asarray(light, np.float64) / np.linalg.norm(light)
    g = np.clip((n @ L) * 255, 0, 255).astype(np.uint8)
    g[~ok] = 0
    return np.repeat(g[..., None], 3, axis=2)


# ----------------------------------------------------------------------------- decision rules (FAR_ZOOM.md §7)
def sign_test(wins: int, losses: int) -> dict:
    """Exact one-sided sign test (ties excluded): p_gain = P(X >= wins), p_loss = P(X >= losses), X ~ Bin(n, 1/2)."""
    n = int(wins) + int(losses)
    tail = lambda k: sum(comb(n, i) for i in range(int(k), n + 1)) / 2.0 ** n if n else 1.0
    return {"wins": int(wins), "losses": int(losses), "n": n, "p_gain": tail(wins), "p_loss": tail(losses)}


def min_wins(n: int, alpha: float = 0.05) -> int | None:
    """Fewest wins out of n with p_gain <= alpha (None if even n / n is not enough)."""
    for k in range(n + 1):
        if sign_test(k, n - k)["p_gain"] <= alpha:
            return k
    return None


def paired_sign(x, y, lower_is_better: bool) -> dict:
    """Sign test of paired values (x = the arm under test, y = its control); non-finite pairs and ties dropped."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    ok = np.isfinite(x) & np.isfinite(y) & (x != y)
    better = (x < y) if lower_is_better else (x > y)
    st = sign_test(int((better & ok).sum()), int((~better & ok).sum()))
    st["ties_or_missing"] = int(len(x) - ok.sum())
    st["need"] = min_wins(st["n"])
    return st


def verdict_sign(st: dict, alpha: float = 0.05) -> str:
    if st["n"] and st["p_gain"] <= alpha:
        return "gain"
    if st["n"] and st["p_loss"] <= alpha:
        return "loss"
    return "no clear difference"


def verdict_units(x: dict, y: dict, min_units: int = 4) -> dict:
    """Geometry rule (FAR_ZOOM.md §7, G3 / G4): x and y = {detail: score, higher better}. "gain" = x higher in every
    scorable detail (>= min_units), "loss" = lower in every one, "no gain" = higher in at most half, else
    "undecided"; fewer than min_units scorable details: "too few details (descriptive)"."""
    units = [u for u in x if u in y and np.isfinite(x[u]) and np.isfinite(y[u])]
    wins = sum(x[u] > y[u] for u in units)
    losses = sum(x[u] < y[u] for u in units)
    n = len(units)
    if n < min_units:
        v = "too few details (descriptive)"
    elif wins == n:
        v = "gain"
    elif losses == n:
        v = "loss"
    elif wins <= n / 2:
        v = "no gain"
    else:
        v = "undecided"
    return {"verdict": v, "wins": int(wins), "losses": int(losses), "n": n, "units": units,
            "diff": {u: float(x[u] - y[u]) for u in units}}
