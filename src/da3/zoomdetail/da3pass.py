"""DA3 as the starting point of the demos: one released-DA3 pass over a photo subset, its cameras in working-image
pixels and its confidence-filtered point cloud.

Default: DA3-Large, every photo at 504 px with its native aspect ratio (`orient`, LENS.md §12): on these fountain
photos released Large had the most accurate cameras (centre error 1.6% of the scene radius) and the right focal length
for every lens (1.01-1.05); P1 (`lens`) made its 0.5x / 2x cameras worse. `--mode lens` runs P1 instead (EXIF zoom).
"""

from __future__ import annotations

import time

import numpy as np


def load_model(weights: str, device):
    import torch

    from da3.checkpoint_io import official_model
    from da3.model import DA3

    if weights.startswith("official:"):
        m, _ = official_model(weights.split(":", 1)[1])
        return m.eval().to(device), "official"
    state = torch.load(weights, map_location="cpu", weights_only=False)
    m = DA3(state["config"]["model"])
    m.load_state_dict(state["model"])
    return m.eval().to(device), "reduced-scale"


def run_pass(model, images, K_work, device, mode: str = "orient", res: int = 504, deadband: float = 0.15) -> dict:
    """One forward pass. images: uint8 RGB working copies; K_work: their EXIF intrinsics (only the zoom is used,
    for `lens`). Returns w2c (N, 4, 4), K (N, 3, 3) in working pixels (DA3's camera head), depth / conf / processed
    images at the processed resolution, K_proc."""
    from da3.enhancements.lens import canonical_resolutions
    from da3.enhancements.lens.inference import forward_views
    from da3.io_utils import preprocess_like_official, scale_intrinsics

    from .geom import to44

    hw_work = [tuple(int(v) for v in im.shape[:2]) for im in images]
    if mode == "lens":
        kappa = np.array([0.5 * (K[0, 0] + K[1, 1]) / max(hw) for K, hw in zip(K_work, hw_work)])
        res_list = canonical_resolutions(kappa, res, "median", deadband, 112, 1008)
    elif mode == "orient":
        res_list = [int(res)] * len(images)
    else:
        raise ValueError(f"mode must be orient or lens, got {mode!r}")
    proc = [preprocess_like_official(im, r) for im, r in zip(images, res_list)]
    ref = "saddle_balanced" if getattr(model.cfg, "ray_head", "") == "released" else "first"
    t0 = time.time()
    out = forward_views(model, proc, device, ref_strategy=ref, keep_ray=False)
    K_proc = np.asarray(out["K"], np.float64)
    K = np.stack([scale_intrinsics(K_proc[i], out["hw"][i], hw_work[i]) for i in range(len(images))])
    return {"w2c": to44(np.asarray(out["w2c"], np.float64)), "K": K, "K_proc": K_proc, "depth": out["depth"],
            "conf": out["conf"], "proc": proc, "hw_proc": [list(h) for h in out["hw"]], "res_list": res_list,
            "time_s": time.time() - t0, "mixed": bool(out["mixed"])}


def point_cloud(res: dict, conf_percentile: float = 50.0, edge_rtol: float = 0.05, max_points: int = 3_000_000,
                seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Confidence- and edge-filtered points (N, 3) and colours (N, 3) uint8 of a pass, in DA3's world frame.
    The 50th percentile removes the cloudy sky DA3 (no sky head) puts around the subject (#4's photo demo)."""
    from da3.export import depth_edge_mask

    depth, conf, proc = res["depth"], res["conf"], res["proc"]
    edges = [depth_edge_mask(d, edge_rtol) if edge_rtol > 0 else np.zeros(d.shape, bool) for d in depth]
    thr = np.percentile(np.concatenate([c[~e].ravel() for c, e in zip(conf, edges)]), conf_percentile) \
        if conf_percentile > 0 else -np.inf
    P, C = [], []
    for i, d in enumerate(depth):
        keep = (~edges[i]) & (conf[i] >= thr) & np.isfinite(d) & (d > 0)
        vv, uu = np.nonzero(keep)
        z = d[vv, uu].astype(np.float64)
        K = res["K_proc"][i]
        Xc = np.stack([(uu + 0.5 - K[0, 2]) / K[0, 0] * z, (vv + 0.5 - K[1, 2]) / K[1, 1] * z, z], 1)
        w2c = res["w2c"][i]
        P.append((Xc - w2c[:3, 3]) @ w2c[:3, :3])        # c2w: R^T (x - t)
        C.append(proc[i][vv, uu])
    P, C = np.concatenate(P), np.concatenate(C)
    if len(P) > max_points:
        sel = np.random.default_rng(seed).choice(len(P), max_points, replace=False)
        P, C = P[sel], C[sel]
    return P.astype(np.float32), C.astype(np.uint8)
