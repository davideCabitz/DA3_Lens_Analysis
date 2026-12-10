"""One synthetic group through DA3 for enhancement #8: forward, loss terms and the per-arm metrics (docs/RAY_LORA.md
§4-5).

A group (da3.zoomtrain.pairs with zoom_like_wide=True) has n wide views and one zoom view of view 0, all of one size.
The pass sees [wide_0 .. wide_{n-1}, zoom]; ref_strategy is always "first" (the ray embedding is added in the original
view order, which the released reference reordering would permute otherwise).

Scale: DA3's depth has a free scale per pass. One shared scale s per pass (median of GT / prediction over the WIDE
views' valid pixels, no gradient) brings the GT to the pass; the zoom view is then measured at that scale, so a zoom
view at the wrong scale (#4: zoom^0.92) shows in its l1. `grad` (multi-scale L1 of the log-depth gradient error) is
scale-free.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from da3.enhancements.zoom_residual.loss import _grad_l1
from da3.enhancements.zoom_residual.model import zoom_grid_coords
from da3.model import normalize_images

from .attach import released, set_rays

ARMS = ("wide", "joint", "joint_c0", "real", "virtual", "real_on_virtual", "virtual_on_real")


def tensors(g: dict, kind: str, device) -> dict:
    """kind: "wide" (wide views only), "real" / "virtual" (wide views + that zoom view, last)."""
    dev = torch.device(device)
    imgs = list(g["wide"]) + ([] if kind == "wide" else [g["zoom_real"] if kind == "real" else g["zoom_virtual"]])
    x = torch.from_numpy(np.ascontiguousarray(np.stack(imgs))).to(dev).permute(0, 3, 1, 2)[None].float() / 255.0
    K = list(g["wide_K"]) + ([] if kind == "wide" else [g["zoom_K"]])
    c2w = list(g["wide_c2w"]) + ([] if kind == "wide" else [g["wide_c2w"][0]])
    return {"x": normalize_images(x), "K": torch.tensor(np.stack(K), dtype=torch.float32, device=dev)[None],
            "w2c": torch.linalg.inv(torch.tensor(np.stack(c2w), dtype=torch.float32, device=dev))[None],
            "gt_wide": torch.from_numpy(np.asarray(g["wide_gt"], np.float32)).to(dev),
            "gt_zoom": torch.from_numpy(np.asarray(g["zoom_gt"], np.float32)).to(dev),
            "z2w": torch.from_numpy(np.asarray(g["zoom_to_wide"], np.float64)[None]).to(dev)}


def forward(model, t: dict, rays: bool, posed: bool = False, amp: bool = True) -> torch.Tensor:
    """Depth (S, H, W) float32 of one group pass. rays: give the known intrinsics to the embedding."""
    H, W = t["x"].shape[-2:]
    # The rays stay set after the pass, until the next set_rays (the embedding itself is added outside the block's
    # gradient checkpoint, attach._wrap_run_block, so the backward pass does not depend on them).
    set_rays(model, t["K"] if rays else None, (H, W))
    dev = t["x"].device.type
    with torch.autocast(dev, dtype=torch.float16, enabled=amp and dev == "cuda"):
        out = model(t["x"], w2c=t["w2c"] if posed else None, K=t["K"] if posed else None, ref_strategy="first")
    return out["depth"][0].float()


def terms(depth: torch.Tensor, t: dict, n_wide: int, has_zoom: bool, alpha: float = 1.0) -> dict:
    """Loss / metric terms of one pass (tensors). depth (S, H, W). Without a zoom view the zoom grid reads view 0's
    depth through the exact zoom -> wide map (the wide reference)."""
    gw = t["gt_wide"]
    mw = torch.isfinite(gw) & (gw > 0) & torch.isfinite(depth[:n_wide]) & (depth[:n_wide] > 0)
    out = {"n": int(mw.sum())}
    if not mw.any():
        return out
    with torch.no_grad():
        s = (gw[mw] / depth[:n_wide][mw]).median()
    lw = torch.where(mw, torch.log(depth[:n_wide].clamp_min(1e-6)) - torch.log(torch.where(mw, gw / s, 1.0)), 0.0)
    out["wide_l1"] = lw.abs()[mw].mean()
    out["wide_grad"] = torch.stack([_grad_l1(lw[i][None, None], mw[i][None, None]) for i in range(n_wide)]).mean()
    gz = t["gt_zoom"]
    if has_zoom:
        dz = depth[n_wide]
        inside = torch.ones_like(dz, dtype=torch.bool)
    else:
        Hz, Wz = gz.shape
        grid = zoom_grid_coords(t["z2w"], (Hz, Wz), depth.shape[-2:]).float()
        dz = F.grid_sample(depth[:1, None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]
        inside = (grid[0].abs() <= 1).all(-1)
    mz = inside & torch.isfinite(gz) & (gz > 0) & torch.isfinite(dz) & (dz > 0)
    out["n_zoom"] = int(mz.sum())
    if mz.any():
        lz = torch.where(mz, torch.log(dz.clamp_min(1e-6)) - torch.log(torch.where(mz, gz / s, 1.0)), 0.0)
        out["zoom_l1"] = lz.abs()[mz].mean()
        out["zoom_grad"] = _grad_l1(lz[None, None], mz[None, None])
    out["scale"] = float(s)
    return out


def loss(tr: dict, alpha: float = 1.0, w_zoom: float = 1.0) -> torch.Tensor:
    tot = tr["wide_l1"] + alpha * tr["wide_grad"]
    if "zoom_l1" in tr:
        tot = tot + w_zoom * (tr["zoom_l1"] + alpha * tr["zoom_grad"])
    return tot


def _row(tr: dict) -> dict:
    f = lambda k: float(tr[k]) if k in tr else float("nan")       # noqa: E731
    return {"grad": f("zoom_grad"), "l1": f("zoom_l1"), "wide_l1": f("wide_l1"), "wide_grad": f("wide_grad"),
            "n": int(tr.get("n_zoom", 0))}


@torch.no_grad()
def evaluate(model, sampler, n: int, device, adapters: dict | None = None, amp: bool = True) -> list:
    """Per-group metrics of every arm on groups 0..n-1. adapters: {"real": state, "virtual": state} trainable states
    (da3.enhancements.ray_lora.attach.load_trainable); without them only the released arms are run."""
    from .attach import enabled, load_trainable

    model.eval()
    rows = []
    for i in range(n):
        g = sampler.group(i)
        n_wide = len(g["wide"])
        row = {"index": i, "scene": g["scene"], "source": g["source"], "zoom": g["zoom"],
               "native_over_wide": g["native_over_wide"], "n_wide": n_wide}
        tw, tr_, tv = tensors(g, "wide", device), tensors(g, "real", device), tensors(g, "virtual", device)
        with released(model):
            row["wide"] = _row(terms(forward(model, tw, False, amp=amp), tw, n_wide, False))
            row["joint"] = _row(terms(forward(model, tr_, False, amp=amp), tr_, n_wide, True))
            row["joint_c0"] = _row(terms(forward(model, tr_, False, posed=True, amp=amp), tr_, n_wide, True))
        if adapters:
            enabled(model, True)
            for name, (state, t) in {"real": ("real", tr_), "virtual": ("virtual", tv),
                                     "real_on_virtual": ("real", tv), "virtual_on_real": ("virtual", tr_)}.items():
                if state in adapters:
                    load_trainable(model, adapters[state])
                    row[name] = _row(terms(forward(model, t, True, amp=amp), t, n_wide, True))
        rows.append(row)
    return rows


def summarise(rows: list) -> dict:
    arms = [a for a in ARMS if rows and a in rows[0]]
    return {a: {m: float(np.nanmean([r[a][m] for r in rows if r[a]["n"] > 0] or [np.nan]))
                for m in ("grad", "l1", "wide_l1")} for a in arms}


__all__ = ["ARMS", "evaluate", "forward", "loss", "summarise", "tensors", "terms"]
