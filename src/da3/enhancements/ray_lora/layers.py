"""Trainable parts of enhancement #8 (docs/RAY_LORA.md §3), all zero-initialised: switched on but untrained, the model
is the released DA3 bit-identically.

* `RayEmbed`: per-patch ray-angle embedding from KNOWN intrinsics. For a view with intrinsics K and patch size p, each
  patch centre gets the angles (atan x, atan y) of its ray K^-1 [u, v, 1], Fourier features of them, and the log of
  the patch's angular size p / f (what a zoom changes). A 2-layer MLP with a zero last layer maps them to the token
  width; the result is added to the patch tokens at the input of block `alt_start` (the first L_g block), so the
  within-view blocks L_s compute exactly as released.
* `LoRAConv1x1`: the LoRA of da3.lora for the Dual-DPT head's 1x1 convolutions (the reassemble projections and the
  depth fusion outputs): y = conv(x) + (alpha / r) * (B A) x, B = 0 at init.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RayEmbed(nn.Module):
    def __init__(self, dim: int, n_freq: int = 6, hidden: int = 128):
        super().__init__()
        self.n_freq = int(n_freq)
        cin = 4 * self.n_freq + 3
        self.fc1 = nn.Linear(cin, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def features(self, K: torch.Tensor, hw, patch: int) -> torch.Tensor:
        """K (..., 3, 3) in pixels of a view of size hw -> (..., h*w, 4 n_freq + 3)."""
        H, W = int(hw[0]), int(hw[1])
        h, w = H // patch, W // patch
        K = K.float()
        ys, xs = torch.meshgrid((torch.arange(h, device=K.device, dtype=torch.float32) + 0.5) * patch,
                                (torch.arange(w, device=K.device, dtype=torch.float32) + 0.5) * patch, indexing="ij")
        fx, fy = K[..., 0, 0, None], K[..., 1, 1, None]
        cx, cy = K[..., 0, 2, None], K[..., 1, 2, None]
        x = (xs.reshape(-1) - cx) / fx                                  # skew ignored (0 in every K here)
        y = (ys.reshape(-1) - cy) / fy
        ax, ay = torch.atan(x), torch.atan(y)
        freqs = (2.0 ** torch.arange(self.n_freq, device=K.device, dtype=torch.float32)) * math.pi
        ang = torch.stack([ax, ay], -1)[..., None] * freqs                # (..., N, 2, F)
        size = torch.log(patch / (0.5 * (fx + fy))).expand_as(ax) + 3.0   # log angular patch size, ~0 at f ~ 280
        return torch.cat([ang.sin().flatten(-2), ang.cos().flatten(-2), ax[..., None], ay[..., None], size[..., None]], -1)

    def forward(self, K: torch.Tensor, hw, patch: int) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(self.features(K, hw, patch))))


class LoRAConv1x1(nn.Conv2d):
    """nn.Conv2d (1x1) with a switchable low-rank residual; shares the base layer's Parameters (same state keys)."""

    def __init__(self, base: nn.Conv2d, rank: int, alpha: float, generator: torch.Generator | None = None):
        nn.Module.__init__(self)
        if base.kernel_size != (1, 1) or base.groups != 1:
            raise TypeError("LoRAConv1x1 needs a dense 1x1 convolution")
        for k in ("in_channels", "out_channels", "kernel_size", "stride", "padding", "dilation", "groups",
                  "padding_mode", "transposed", "output_padding", "_reversed_padding_repeated_twice"):
            setattr(self, k, getattr(base, k))
        self.weight, self.bias = base.weight, base.bias
        self.rank, self.alpha, self.scale = int(rank), float(alpha), float(alpha) / rank
        dev, dt = base.weight.device, base.weight.dtype
        bound = 1.0 / math.sqrt(self.in_channels)
        a = torch.empty(rank, self.in_channels).uniform_(-bound, bound, generator=generator)
        self.lora_A = nn.Parameter(a.to(dev, dt))
        self.lora_B = nn.Parameter(torch.zeros(self.out_channels, rank, device=dev, dtype=dt))
        self.lora_enabled = True

    def forward(self, x):
        y = F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        if not self.lora_enabled:
            return y
        dw = (self.lora_B @ self.lora_A)[:, :, None, None].to(x.dtype)
        return y + self.scale * F.conv2d(x, dw)


__all__ = ["LoRAConv1x1", "RayEmbed"]
