"""Image metrics of the demos (torch): PSNR, SSIM (Gaussian 11 x 11 for the 3DGS loss and the novel-view scores; box
7 x 7 on grey for the warp test, as ZoomNest's R1), LPIPS (AlexNet, `pip install lpips`; NaN when missing)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _gauss_window(win: int, sigma: float, channels: int, device, dtype):
    x = torch.arange(win, dtype=dtype, device=device) - (win - 1) / 2.0
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    g = (g / g.sum())[:, None] @ (g / g.sum())[None, :]
    return g.expand(channels, 1, win, win).contiguous()


def ssim_map(x, y, win: int = 11, sigma: float = 1.5, gaussian: bool = True):
    """Per-pixel SSIM of images (B, C, H, W) in [0, 1], averaged over channels -> (B, 1, H, W)."""
    C = x.shape[1]
    pad = win // 2
    if gaussian:
        w = _gauss_window(win, sigma, C, x.device, x.dtype)
        f = lambda t: F.conv2d(F.pad(t, (pad,) * 4, mode="reflect"), w, groups=C)
    else:
        f = lambda t: F.avg_pool2d(F.pad(t, (pad,) * 4, mode="reflect"), win, stride=1)
    mx, my = f(x), f(y)
    sxx = f(x * x) - mx * mx
    syy = f(y * y) - my * my
    sxy = f(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return s.mean(1, keepdim=True)


def ssim(x, y, win: int = 11, sigma: float = 1.5):
    """Mean SSIM (scalar tensor, differentiable) of (B, C, H, W) images in [0, 1]."""
    return ssim_map(x, y, win, sigma).mean()


def psnr(x, y, mask=None) -> float:
    """PSNR (dB) of images (…, H, W) in [0, 1] (e.g. (1, 3, H, W)); `mask` (H, W) bool restricts the pixels."""
    d = (x - y).pow(2).reshape(-1, *x.shape[-2:])
    if mask is not None:
        if not bool(mask.any()):
            return float("nan")
        d = d[:, mask]
    mse = float(d.mean())
    return float("inf") if mse <= 0 else -10.0 * math.log10(mse)


def to_chw(img_hw3):
    """(H, W, 3) uint8 / float tensor -> (1, 3, H, W) float in [0, 1]."""
    t = img_hw3.float()
    if t.max() > 1.5:
        t = t / 255.0
    return t.permute(2, 0, 1)[None]


class Lpips:
    """LPIPS (AlexNet), lazy. `available` is False if the package or its weights cannot be loaded."""

    def __init__(self, device):
        self.device, self.net, self.available = device, None, True

    def __call__(self, x, y) -> float:
        if self.net is None and self.available:
            try:
                import lpips

                self.net = lpips.LPIPS(net="alex", verbose=False).to(self.device).eval()
            except Exception as e:      # no package / no internet for the weights: the other metrics still run
                print(f"[lpips] unavailable ({e!r}): LPIPS reported as NaN")
                self.available = False
        if not self.available:
            return float("nan")
        with torch.no_grad():
            return float(self.net(x.to(self.device) * 2 - 1, y.to(self.device) * 2 - 1).mean())


def grey(img):
    """(…, 3, H, W) or (H, W, 3) -> luminance with the channel dimension kept where it was."""
    if img.shape[-1] == 3 and img.dim() == 3:
        return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    return (0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3])
