"""Residual head of enhancement #7 (docs/ZOOM_RESIDUAL.md §3): a small U-Net on the zoom view's grid.

Inputs per zoom pixel (all warped into the zoom grid with the exact zoom -> wide map):
  zoom RGB (3, the real or the virtual pixels), wide log-depth relative to its median (1), wide log-confidence (1),
  frozen DINOv2 features of the zoom view (C -> 32 by 1x1), frozen features of the wide view (C -> 32 by 1x1),
  log(f_zoom / f_wide) (1).
Output: a log-depth residual  delta = delta_max * tanh(h) * sigmoid(g) * taper,  where `taper` ramps 0 -> 1 over the
zoom view's outer `taper_px` pixels (no step can appear where the zoom view ends: #5 lost 60% at such borders).
The last convolution is zero-initialised: at step 0 delta = 0 exactly, D_final = D_wide bit-identically.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU())


def taper(h: int, w: int, px: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """(h, w) window: 0 at the outer edge, raised cosine to 1 over `px` pixels."""
    if px <= 0:
        return torch.ones(h, w, device=device, dtype=dtype)

    def ramp(n):
        i = torch.arange(n, device=device, dtype=dtype) + 0.5
        d = torch.minimum(i, n - i) / px
        return torch.where(d >= 1, torch.ones_like(d), 0.5 - 0.5 * torch.cos(torch.pi * d.clamp(0, 1)))

    return ramp(h)[:, None] * ramp(w)[None, :]


class ResidualHead(nn.Module):
    def __init__(self, feat_dim: int, widths=(32, 64, 128, 128), proj: int = 32, delta_max: float = 0.1,
                 taper_px: int = 32):
        super().__init__()
        self.delta_max, self.taper_px = float(delta_max), int(taper_px)
        self.proj_zoom = nn.Conv2d(feat_dim, proj, 1)
        self.proj_wide = nn.Conv2d(feat_dim, proj, 1)
        cin = 3 + 1 + 1 + 2 * proj + 1
        w0, w1, w2, w3 = widths
        self.e0, self.e1, self.e2, self.e3 = _block(cin, w0), _block(w0, w1), _block(w1, w2), _block(w2, w3)
        self.d2, self.d1, self.d0 = _block(w3 + w2, w2), _block(w2 + w1, w1), _block(w1 + w0, w0)
        self.out = nn.Conv2d(w0, 2, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, rgb, logd, logc, f_zoom, f_wide, logf):
        """rgb (B,3,H,W) in [0,1]; logd / logc (B,1,H,W); f_zoom / f_wide (B,C,h,w) any h, w; logf (B,). H, W: the
        zoom grid (padded internally to a multiple of 8). Returns delta (B,1,H,W)."""
        B, _, H, W = rgb.shape
        fz = F.interpolate(self.proj_zoom(f_zoom), size=(H, W), mode="bilinear", align_corners=False)
        fw = F.interpolate(self.proj_wide(f_wide), size=(H, W), mode="bilinear", align_corners=False)
        x = torch.cat([rgb, logd, logc, fz, fw, logf.view(B, 1, 1, 1).expand(B, 1, H, W)], 1)
        ph, pw = (-H) % 8, (-W) % 8
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        x0 = self.e0(x)
        x1 = self.e1(F.avg_pool2d(x0, 2))
        x2 = self.e2(F.avg_pool2d(x1, 2))
        x3 = self.e3(F.avg_pool2d(x2, 2))
        y = self.d2(torch.cat([F.interpolate(x3, size=x2.shape[-2:], mode="bilinear", align_corners=False), x2], 1))
        y = self.d1(torch.cat([F.interpolate(y, size=x1.shape[-2:], mode="bilinear", align_corners=False), x1], 1))
        y = self.d0(torch.cat([F.interpolate(y, size=x0.shape[-2:], mode="bilinear", align_corners=False), x0], 1))
        o = self.out(y)[:, :, :H, :W]
        h, g = o[:, :1], o[:, 1:2]
        win = taper(H, W, self.taper_px, device=rgb.device, dtype=o.dtype)
        return self.delta_max * torch.tanh(h) * torch.sigmoid(g) * win


__all__ = ["ResidualHead", "taper"]
