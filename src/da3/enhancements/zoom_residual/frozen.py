"""The frozen DA3 passes of enhancement #7 (docs/ZOOM_RESIDUAL.md §3), with the patch features kept.

`wide_pass`: the released forward (DA3.forward without camera tokens) on the wide views, returning depth, confidence,
the camera-head pose and the last DPT-level patch features (B, S, C, h, w). `zoom_features`: the backbone alone on
the zoom view (monocular), last-level patch features (B, C, h, w). No gradient reaches DA3.
"""

from __future__ import annotations

import torch

from da3.model import normalize_images


def _grid(f, h: int, w: int):
    """(B, S, h*w, C) -> (B, S, C, h, w)."""
    B, S, _, C = f.shape
    return f.reshape(B, S, h, w, C).permute(0, 1, 4, 2, 3).contiguous()


@torch.no_grad()
def wide_pass(model, img01, amp: bool = True, ref_strategy: str = "first") -> dict:
    """img01: (B, S, 3, H, W) in [0, 1]. Returns depth / conf (B, S, H, W) float32, pose_enc, feat (B, S, C, h, w)."""
    x = normalize_images(img01)
    H, W = x.shape[-2:]
    p = model.cfg.patch_size
    dev = x.device.type
    with torch.autocast(dev, dtype=torch.float16, enabled=amp and dev == "cuda"):
        feats, cam_feats, ref = model.backbone(x, cam_token=None, ref_strategy=ref_strategy)
    with torch.autocast(dev, enabled=False):
        out = model.head([f.float() for f in feats], H, W)
        if model.cam_head is not None:
            out["pose_enc"] = model.cam_head(cam_feats[-1].float())
    return {"depth": out["depth"].float(), "conf": out["depth_conf"].float(), "pose_enc": out.get("pose_enc"),
            "feat": _grid(feats[-1].float(), H // p, W // p), "ref_index": ref}


@torch.no_grad()
def zoom_features(model, img01, amp: bool = True) -> torch.Tensor:
    """img01: (B, 3, H, W) in [0, 1], one zoom view per item (monocular). Returns (B, C, H/14, W/14)."""
    x = normalize_images(img01)[:, None]
    H, W = x.shape[-2:]
    p = model.cfg.patch_size
    dev = x.device.type
    with torch.autocast(dev, dtype=torch.float16, enabled=amp and dev == "cuda"):
        feats, _, _ = model.backbone(x, cam_token=None, ref_strategy="first")
    return _grid(feats[-1].float(), H // p, W // p)[:, 0]


def freeze(model):
    model.eval()
    for q in model.parameters():
        q.requires_grad_(False)
    return model


__all__ = ["freeze", "wide_pass", "zoom_features"]
