"""Synthetic wide + zoom training groups from dense-depth scenes (shared by enhancements #7 and #8).

A group is drawn from one canonical scene (`da3.data.canonical`, e.g. TartanAir / vKitti2 converted by
scripts/prepare_*.py):

* **wide views**: n_wide frames of a window of the scene, each resized as a whole to about `wide_area` pixels
  (aspect kept, sides multiples of 14): what the wide DA3 pass sees;
* **zoom view** of the first wide frame: a square box of side H_native / zoom in that frame's NATIVE image (the
  prepared resolution), rendered at `zoom_side` px (a multiple of 14 and 8). Its pixels exist at native resolution,
  so the zoom view carries up to H_native / H_wide times the detail of the wide view of the same region;
* **virtual zoom** (the token-matched control): the same box cut from the WIDE image (bicubic), at the same size,
  so the same field of view and the same tokens, with only the wide view's pixels;
* GT depth at both grids (nearest), intrinsics of both, and the exact zoom -> wide pixel map (a crop + scale of the
  same camera: x_wide = K_wide K_zoom^-1 x_zoom).

Integer boxes on the native image keep the geometry exact. Sampling is a pure function of (seed, index), so a
resumed or distributed run draws the same groups.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import cv2
import numpy as np

from da3.data.canonical import CanonicalScene


@dataclass(frozen=True)
class PairConfig:
    wide_area: int = 252 * 252          # wide view pixels (aspect kept, sides multiples of 14)
    zoom_side: int = 504                # zoom view side (square; multiple of 14 and 8)
    zoom_min: float = 2.0               # zoom factor = native height / box side, log-uniform in [min, max]
    zoom_max: float = 5.0
    n_wide_min: int = 2
    n_wide_max: int = 4
    max_frame_gap: int = 4              # wide views from a window of n_wide * gap frames
    min_valid: float = 0.5              # share of valid GT depth inside the zoom box
    max_depth: float | None = None      # deeper GT is invalid (sky)
    tries: int = 12
    zoom_like_wide: bool = False        # True (#8): the zoom box has the frame's aspect and is rendered at the wide
                                        # views' size (one batch, like a zoomed photo processed by the released model)


def fit14(h: int, w: int, area: int) -> tuple[int, int]:
    """(h, w) with about `area` pixels, the aspect of (h, w), both multiples of 14 (>= 28)."""
    s = math.sqrt(area / float(h * w))
    return max(28, 14 * int(round(h * s / 14.0))), max(28, 14 * int(round(w * s / 14.0)))


def scale_K(K, sx: float, sy: float) -> np.ndarray:
    """Intrinsics after a resize by (sx, sy) (pixel centres at +0.5: a pure scale of continuous coordinates)."""
    K = np.asarray(K, np.float64).copy()
    K[0] *= sx
    K[1] *= sy
    return K


def crop_K(K, box, out_hw) -> np.ndarray:
    """Intrinsics of the box (x0, y0, bw, bh) of an image rendered at out_hw (h, w)."""
    x0, y0, bw, bh = box
    K = np.asarray(K, np.float64).copy()
    K[0, 2] -= x0
    K[1, 2] -= y0
    return scale_K(K, out_hw[1] / float(bw), out_hw[0] / float(bh))


def resize(img, hw, interp=None):
    h, w = img.shape[:2]
    if interp is None:
        interp = cv2.INTER_AREA if (hw[0] < h or hw[1] < w) else cv2.INTER_CUBIC
    return cv2.resize(img, (int(hw[1]), int(hw[0])), interpolation=interp)


def nearest(img, hw):
    """Nearest-neighbour resize with exact pixel centres (cv2's INTER_NEAREST is off by half a pixel): output
    pixel u reads input pixel floor((u + 0.5) * w_in / w_out)."""
    h, w = img.shape[:2]
    ys = np.minimum(((np.arange(int(hw[0])) + 0.5) * h / float(hw[0])).astype(np.int64), h - 1)
    xs = np.minimum(((np.arange(int(hw[1])) + 0.5) * w / float(hw[1])).astype(np.int64), w - 1)
    return img[ys][:, xs]


def render_box(img, box, out_hw, interp=cv2.INTER_CUBIC):
    """The continuous box (x0, y0, bw, bh) of `img` rendered at out_hw by an exact affine resampling."""
    x0, y0, bw, bh = (float(v) for v in box)
    sx, sy = bw / out_hw[1], bh / out_hw[0]
    # dst pixel centre (u + 0.5) -> src continuous x0 + (u + 0.5) sx -> src index (- 0.5)
    M = np.array([[sx, 0.0, x0 + 0.5 * sx - 0.5], [0.0, sy, y0 + 0.5 * sy - 0.5]])
    return cv2.warpAffine(img, M, (int(out_hw[1]), int(out_hw[0])), flags=interp | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def zoom_box(gt, zoom: float, rng: random.Random, min_valid: float, tries: int, aspect: bool = False):
    """Integer box (x0, y0, bw, bh) with >= min_valid valid GT, or None: square of side H / zoom, or (aspect=True)
    H / zoom x W / zoom (the frame's aspect, rounded to integers)."""
    H, W = gt.shape
    bh = min(max(8, int(round(H / zoom))), H, W)
    bw = min(max(8, int(round(W / zoom))), W) if aspect else bh
    valid = np.isfinite(gt) & (gt > 0)
    for _ in range(tries):
        x0, y0 = rng.randint(0, W - bw), rng.randint(0, H - bh)
        if valid[y0:y0 + bh, x0:x0 + bw].mean() >= min_valid:
            return (x0, y0, bw, bh)
    return None


def make_group(scene: CanonicalScene, frame_ids, cfg: PairConfig, rng: random.Random, zoom: float):
    """One group (numpy) or None when no box with enough valid GT was found."""
    rgbs, gts = [], []
    for i in frame_ids:
        rgb, d = scene.load(i)
        if cfg.max_depth is not None:
            d = np.where(d < cfg.max_depth, d, 0.0)
        rgbs.append(rgb)
        gts.append(np.where(np.isfinite(d) & (d > 0), d, 0.0).astype(np.float32))
    H, W = rgbs[0].shape[:2]
    box = zoom_box(gts[0], zoom, rng, cfg.min_valid, cfg.tries, aspect=cfg.zoom_like_wide)
    if box is None:
        return None
    hw = fit14(H, W, cfg.wide_area)
    sx, sy = hw[1] / float(W), hw[0] / float(H)
    wide = np.stack([resize(r, hw) for r in rgbs])
    wide_gt = np.stack([nearest(g, hw) for g in gts])
    K_nat = scene.K[list(frame_ids)]
    K_wide = np.stack([scale_K(k, sx, sy) for k in K_nat])
    zhw = hw if cfg.zoom_like_wide else (cfg.zoom_side, cfg.zoom_side)
    x0, y0, bw, bh = box
    real = resize(rgbs[0][y0:y0 + bh, x0:x0 + bw], zhw)
    virtual = render_box(wide[0], (x0 * sx, y0 * sy, bw * sx, bh * sy), zhw)
    zgt = nearest(gts[0][y0:y0 + bh, x0:x0 + bw], zhw)
    K_zoom = crop_K(K_nat[0], box, zhw)
    return {
        "wide": wide, "wide_gt": wide_gt, "wide_K": K_wide, "wide_c2w": scene.c2w[list(frame_ids)],
        "zoom_real": real, "zoom_virtual": virtual, "zoom_gt": zgt.astype(np.float32), "zoom_K": K_zoom,
        "zoom_to_wide": K_wide[0] @ np.linalg.inv(K_zoom),          # homography: zoom px -> wide px of view 0
        "zoom": float(H) / bh, "native_over_wide": 1.0 / sy, "box": np.asarray(box, np.int64),
    }


def split_scenes(paths, val_fraction: float, seed: int):
    """Scene-level train / validation split (seeded; a scene is in exactly one)."""
    paths = sorted(str(p) for p in paths)
    rng = random.Random(seed)
    order = paths[:]
    rng.shuffle(order)
    n_val = max(1, int(round(val_fraction * len(order)))) if len(order) > 1 else 0
    val = set(order[:n_val])
    return [p for p in paths if p not in val], [p for p in paths if p in val]


class ZoomPairSampler:
    """group(index) for a fixed list of scenes: a pure function of (seed, index). `weights`: per-scene draw
    weights; `names`: per-scene source name (kept in the group as "source")."""

    @classmethod
    def from_sources(cls, sources, cfg: PairConfig, split: str, val_fraction: float, split_seed: int, seed: int):
        """Sampler over the train or val scenes of several sources ({"name", "root", "weight"}); each source gets
        its weight in total, shared by its scenes; the split is per source and seeded."""
        from da3.data.canonical import list_scenes

        paths, weights, names = [], [], []
        for src in sources:
            tr, va = split_scenes(list_scenes(src["root"]), val_fraction, split_seed)
            sel = tr if split == "train" else va
            for p in sel:
                paths.append(p)
                weights.append(float(src.get("weight", 1.0)) / max(1, len(sel)))
                names.append(src["name"])
        return cls(paths, cfg, seed=seed, weights=weights, names=names)

    def __init__(self, scenes, cfg: PairConfig, seed: int = 0, weights=None, names=None):
        scenes = [s if isinstance(s, CanonicalScene) else CanonicalScene(s) for s in scenes]
        names = ["" for _ in scenes] if names is None else list(names)
        weights = np.ones(len(scenes)) if weights is None else np.asarray(weights, np.float64)
        keep = [i for i, s in enumerate(scenes) if len(s) >= cfg.n_wide_min]
        if not keep:
            raise ValueError("no scene with enough frames")
        self.scenes = [scenes[i] for i in keep]
        self.names = [names[i] for i in keep]
        self.cfg, self.seed = cfg, int(seed)
        w = weights[keep]
        self.cum = np.cumsum(w / w.sum())

    def group(self, index: int, max_resample: int = 8) -> dict:
        for attempt in range(max_resample):
            rng = random.Random(f"{self.seed}/{index}/{attempt}")
            si = min(int(np.searchsorted(self.cum, rng.random())), len(self.scenes) - 1)
            sc = self.scenes[si]
            n = rng.randint(self.cfg.n_wide_min, min(self.cfg.n_wide_max, len(sc)))
            span = min(len(sc), max(n, n * self.cfg.max_frame_gap))
            start = rng.randint(0, len(sc) - span)
            ids = rng.sample(range(start, start + span), n)
            zoom = math.exp(rng.uniform(math.log(self.cfg.zoom_min), math.log(self.cfg.zoom_max)))
            g = make_group(sc, ids, self.cfg, rng, zoom)
            if g is not None:
                g.update(scene=str(sc.path), source=self.names[si], frames=np.asarray(ids), index=int(index))
                return g
        raise RuntimeError(f"no valid zoom box for group {index} after {max_resample} draws")


__all__ = ["PairConfig", "ZoomPairSampler", "crop_K", "fit14", "make_group", "nearest", "render_box", "resize", "scale_K",
           "split_scenes", "zoom_box"]
