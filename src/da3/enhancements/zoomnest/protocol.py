"""The "+zoom" benchmark protocol of ZoomNest (docs/ZOOMNEST.md §5).

The paper's frames stay unchanged; a few zoomed photos are ADDED per scene. Each one is an exact virtual
telephoto taken from where a frame was ("1x, then zoom"): a region of 1/z of the frame's side, chosen
by a fixed selector, seen by a pure rotation of the frame's GT camera with a centred principal point,
rendered from the full-resolution original with an area pre-filter (sharp, like a real telephoto).

The plan (JSON, written once per dataset by `scripts/zoomnest_eval.py protocol`, before any arm runs)
fixes everything that is not the method: which frames, which regions, the GT intrinsics used to
render, and the evaluation footprints. Every arm reads the same plan.

    {"version": 1, "config_sha256": ..., "scenes": {"<data>/<scene>": {
        "frames": [key, ...],                         # the harness' sampled frames, in order
        "gt_K": [[3x3], ...], "gt_w2c": [[3x4], ...],  # GT cameras of those frames (full resolution)
        "zooms": [{"id", "source": key, "zoom", "box": [x0, y0, w, h], "selector"}, ...],
        "eval": [{"zoom_id", "frames": [key, ...]}, ...]}}}

Keys are image paths relative to the benchmark root ("eth3d/<scene>/images/dslr_images/X.JPG").
"""

from __future__ import annotations

import json

import numpy as np

from da3.enhancements.foveated.zoom import render_zoom, zoom_view


def norm_key(path: str) -> str:
    """Image path relative to the benchmark root (independent of where the data is mounted)."""
    p = str(path).replace("\\", "/")
    for marker in ("benchmark_dataset/", "da3bench/"):
        if marker in p:
            return p.split(marker, 1)[1]
    parts = [s for s in p.split("/") if s]
    for data in ("eth3d", "dtu64", "dtu", "hiroom", "7scenes", "scannetpp"):
        if data in parts:
            return "/".join(parts[parts.index(data):])
    return "/".join(parts[-4:])


def load_plan(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def scene_for(plan: dict, image_files):
    """(scene name, entry) of the plan whose frames are exactly these image files (in order), or (None, None)."""
    keys = [norm_key(f) for f in image_files]
    for name, entry in plan.get("scenes", {}).items():
        if entry["frames"] == keys:
            return name, entry
    kset = set(keys)
    for name, entry in plan.get("scenes", {}).items():   # same frames in another order: refuse, it would misalign
        if set(entry["frames"]) == kset:
            raise ValueError(f"plan scene {name}: same frames in a different order than the harness passed")
    return None, None


def zoom_render_hw(box, aspect_hw):
    """Rendered size of a zoomed photo: the region's native pixel size, at the source's aspect ratio (no
    upscaling, so the released preprocessing never centre-crops it away)."""
    x0, y0, w, h = (float(v) for v in box)
    H, W = float(aspect_hw[0]), float(aspect_hw[1])
    s = max(w / W, h / H)
    return max(14, int(round(H * s))), max(14, int(round(W * s)))


def make_zoomed(entry: dict, originals, keys):
    """The zoomed photos of one scene. Returns a list of dicts {"image", "src", "zoom", "K" (rendered-image
    intrinsics), "R_v", "id"}; the GT camera of a zoomed photo is zoom_w2c(gt_w2c[src], R_v)."""
    out = []
    for z in entry.get("zooms", []):
        s = keys.index(z["source"])
        K0 = np.asarray(entry["gt_K"][s], np.float64)
        img = np.asarray(originals[s])
        hw = zoom_render_hw(z["box"], img.shape[:2])
        zv = zoom_view(K0, z["box"], hw)
        rendered = render_zoom(img, K0, zv)
        kz = zv.K[0, 0] / max(zv.hw)
        k0 = K0[0, 0] / max(img.shape[:2])
        out.append({"image": rendered, "src": s, "zoom": float(kz / k0), "K": zv.K, "R_v": zv.R_v, "id": int(z["id"]),
                    "nominal_zoom": float(z["zoom"])})
    return out


def pick_sources(n_frames: int, k: int, seed: int) -> list:
    """k distinct source frames, seeded."""
    rng = np.random.default_rng(seed)
    return sorted(int(i) for i in rng.choice(n_frames, size=min(k, n_frames), replace=False))


def region_points(gt_depth, K0, w2c0, box, stride: int = 4):
    """World points of the GT surface inside a region of a frame (full-resolution GT depth)."""
    from .geometry import unproject

    x0, y0, w, h = (int(v) for v in box)
    m = np.zeros(gt_depth.shape, bool)
    m[y0:y0 + h, x0:x0 + w] = True
    X, _ = unproject(gt_depth, K0, w2c0, stride=stride, valid=m)
    return X


def region_box(X, lo_pct: float = 1.0, hi_pct: float = 99.0, margin: float = 0.02):
    """World-axis box (lo, hi) of a region's GT points (evaluation footprint)."""
    lo, hi = np.percentile(X, lo_pct, axis=0), np.percentile(X, hi_pct, axis=0)
    ext = np.maximum((hi - lo) * margin, margin * float((hi - lo).max()))
    return lo - ext, hi + ext


def footprint_mask(gt_depth, K, w2c, lo, hi, stride: int = 1):
    """Pixels of a frame whose GT 3D point lies in the region box (the evaluation footprint)."""
    from .geometry import unproject

    X, (r, c) = unproject(gt_depth, K, w2c, stride=stride)
    m = np.zeros(gt_depth.shape, bool)
    ok = np.all((X >= lo) & (X <= hi), axis=1)
    m[r[ok], c[ok]] = True
    return m
