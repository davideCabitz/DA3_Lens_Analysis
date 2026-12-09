"""Early DINOv2 features of the frozen DA3 backbone for enhancement #9's reprojection loss: patch embedding + position
embedding + the first `blocks` blocks (within-view; before RoPE / QK-norm start in the released Small / Base), unit
norm over channels. Images are resized to multiples of the patch size."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from da3.model import normalize_images


def fit_patch(hw, longest: int, patch: int = 14) -> tuple:
    h, w = int(hw[0]), int(hw[1])
    s = longest / float(max(h, w))
    return max(patch, patch * int(round(h * s / patch))), max(patch, patch * int(round(w * s / patch)))


@torch.no_grad()
def early_features(model, img_u8: np.ndarray, blocks: int, longest: int | None = None) -> torch.Tensor:
    """uint8 (H, W, 3) -> (C, h, w) unit-norm features on the model's device."""
    bb = model.backbone
    p = bb.patch_size
    H, W = img_u8.shape[:2]
    hw = fit_patch((H, W), longest or max(H, W), p)
    if (H, W) != hw:
        img_u8 = cv2.resize(img_u8, (hw[1], hw[0]), interpolation=cv2.INTER_AREA)
    dev = next(model.parameters()).device
    x = normalize_images(torch.from_numpy(np.ascontiguousarray(img_u8)).to(dev).permute(2, 0, 1)[None].float() / 255.0)
    gh, gw = hw[0] // p, hw[1] // p
    t = bb.patch_embed(x)
    t = torch.cat([bb.cls_token.expand(1, -1, -1), t], 1) + bb.interpolate_pos_embed(gh, gw)
    for i in range(min(int(blocks), bb.alt_start)):
        pos = None
        if bb.rope is not None and i >= bb.rope_start:
            raise ValueError("early features must stay before the RoPE blocks")
        t = bb.blocks[i](t, pos)
    f = t[:, 1:].reshape(1, gh, gw, -1).permute(0, 3, 1, 2)[0].float()
    return F.normalize(f, dim=0)


__all__ = ["early_features", "fit_patch"]
