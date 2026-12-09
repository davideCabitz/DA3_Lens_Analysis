"""Enhancement #7's model: frozen DA3 + the trainable residual head (docs/ZOOM_RESIDUAL.md §3).

    D_final = D_wide * exp(delta)   on the zoom view's grid (a log-depth residual: DA3's depth has a free scale),

with D_wide the wide pass's depth of the zoom's source view read through the exact zoom -> wide map. Only the head
trains; DA3 is frozen and its state is never saved with the head. Outside the zoom view (and where delta = 0, as at
initialisation) the wide depth is returned unchanged.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .frozen import freeze, wide_pass, zoom_features
from .head import ResidualHead


def zoom_grid_coords(Hm: torch.Tensor, zoom_hw, wide_hw) -> torch.Tensor:
    """grid_sample coordinates (B, Hz, Wz, 2) of every zoom pixel centre mapped by the homography Hm (B, 3, 3)
    (zoom px -> wide px, continuous, centres at +0.5) onto a wide image of size wide_hw (align_corners=False)."""
    Hz, Wz = zoom_hw
    ys, xs = torch.meshgrid(torch.arange(Hz, device=Hm.device, dtype=Hm.dtype) + 0.5,
                            torch.arange(Wz, device=Hm.device, dtype=Hm.dtype) + 0.5, indexing="ij")
    p = torch.stack([xs, ys, torch.ones_like(xs)], -1).reshape(-1, 3)
    q = torch.einsum("bij,nj->bni", Hm, p)
    uv = q[..., :2] / q[..., 2:3]
    g = torch.stack([2.0 * uv[..., 0] / wide_hw[1] - 1.0, 2.0 * uv[..., 1] / wide_hw[0] - 1.0], -1)
    return g.reshape(-1, Hz, Wz, 2)


def log_focal_ratio(Hm: torch.Tensor) -> torch.Tensor:
    """log(f_zoom / f_wide) of a zoom -> wide homography (local scale at the zoom centre; exact for crop + scale)."""
    Hn = Hm / Hm[:, 2:3, 2:3]
    return -0.5 * torch.log(torch.abs(torch.det(Hn[:, :2, :2])).clamp_min(1e-12))


class ZoomResidual(nn.Module):
    def __init__(self, da3, delta_max: float = 0.1, taper_px: int = 32, proj: int = 32, widths=(32, 64, 128, 128)):
        super().__init__()
        self.da3 = [freeze(da3)]                   # a list: not a sub-module (not trained, not in the state dict)
        self.head = ResidualHead(da3.backbone.out_dim, widths=widths, proj=proj, delta_max=delta_max,
                                 taper_px=taper_px)

    @property
    def frozen(self):
        return self.da3[0]

    def inputs(self, wide01, zoom01, zoom_to_wide, amp: bool = True, wide=None):
        """The frozen part: wide pass (or a given one), zoom features, everything on the zoom grid (no gradient)."""
        with torch.no_grad():
            wp = wide if wide is not None else wide_pass(self.frozen, wide01, amp=amp)
            fz = zoom_features(self.frozen, zoom01, amp=amp)
            Hz, Wz = zoom01.shape[-2:]
            H, W = wide01.shape[-2:]
            g = zoom_grid_coords(zoom_to_wide.double(), (Hz, Wz), (H, W)).float()
            d = F.grid_sample(wp["depth"][:, :1], g, mode="bilinear", padding_mode="zeros", align_corners=False)
            c = F.grid_sample(wp["conf"][:, :1], g, mode="bilinear", padding_mode="border", align_corners=False)
            fw = F.grid_sample(wp["feat"][:, 0], g, mode="bilinear", padding_mode="border", align_corners=False)
            inside = ((g.abs() <= 1).all(-1))[:, None]
            valid = inside & torch.isfinite(d) & (d > 0)
            logd = torch.log(d.clamp_min(1e-6))
            med = torch.stack([logd[b][valid[b]].median() if valid[b].any() else logd.new_zeros(())
                               for b in range(len(logd))]).view(-1, 1, 1, 1)
            logd = torch.where(valid, logd - med, torch.zeros_like(logd))
            logc = torch.log(c.clamp_min(1e-6))
        return {"wide": wp, "d_wide": torch.where(valid, d, torch.zeros_like(d)), "valid": valid, "logd": logd,
                "logc": logc, "f_zoom": fz, "f_wide": fw, "logf": log_focal_ratio(zoom_to_wide.double()).float()}

    def forward(self, wide01, zoom01, zoom_to_wide, amp: bool = True, wide=None) -> dict:
        x = self.inputs(wide01, zoom01, zoom_to_wide, amp=amp, wide=wide)
        delta = self.head(zoom01, x["logd"], x["logc"], x["f_zoom"], x["f_wide"], x["logf"])
        delta = torch.where(x["valid"], delta, torch.zeros_like(delta))
        x.update(delta=delta, d_final=x["d_wide"] * torch.exp(delta))
        return x

    def head_state(self) -> dict:
        return self.head.state_dict()


def sample_delta(delta, frame_to_zoom, pts) -> np.ndarray:
    """delta (Hz, Wz) at continuous frame points pts (P, 2) mapped by the homography frame px -> zoom px; 0 where
    the zoom view does not see them (bilinear)."""
    from da3.enhancements.foveated.zoom import sample

    q = np.c_[pts, np.ones(len(pts))] @ np.asarray(frame_to_zoom, np.float64).T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = q[:, :2] / q[:, 2:3]
    ok = (q[:, 2] > 0) & np.isfinite(uv).all(1)
    out = np.zeros(len(pts))
    out[ok] = np.nan_to_num(sample(np.asarray(delta, np.float64), uv[ok]), nan=0.0)
    return out


def apply_delta(z1, delta, frame_to_zoom, pts) -> np.ndarray:
    """Frame depth with the residual: z1 * exp(delta) where the zoom view sees the point, z1 bit-identically elsewhere."""
    d = sample_delta(delta, frame_to_zoom, pts)
    z1 = np.asarray(z1, np.float64)
    return np.where(d != 0.0, z1 * np.exp(d), z1)


__all__ = ["ZoomResidual", "apply_delta", "log_focal_ratio", "sample_delta", "zoom_grid_coords"]
