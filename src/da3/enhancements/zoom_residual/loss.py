"""Training loss of enhancement #7 (docs/ZOOM_RESIDUAL.md §4), on the zoom view's grid.

DA3's depth carries a free scale, so the GT is first brought to the wide depth's scale (per item, the median of
GT / D_wide over valid pixels, no gradient). Then, on log depth inside the valid mask:

    L = mean |log D_final - log(GT / s)|  +  alpha * sum over 4 scales of mean |grad(log D_final - log(GT / s))|

(the paper's L1 depth term and its multi-scale gradient term L_grad, alpha = 1; Sec. 3.3, Eq. 3). The same terms at
delta = 0 (the frozen wide depth) are returned as the reference.
"""

from __future__ import annotations

import torch


def _grad_l1(r, m, scales: int = 4):
    tot, n = r.new_zeros(()), 0
    for k in range(scales):
        s = 2 ** k
        rr, mm = r[..., ::s, ::s], m[..., ::s, ::s]
        mx = mm[..., :, 1:] & mm[..., :, :-1]
        my = mm[..., 1:, :] & mm[..., :-1, :]
        gx = (rr[..., :, 1:] - rr[..., :, :-1]).abs()[mx]
        gy = (rr[..., 1:, :] - rr[..., :-1, :]).abs()[my]
        if gx.numel() + gy.numel():
            tot = tot + torch.cat([gx, gy]).mean()
            n += 1
    return tot / max(n, 1)


def zoom_loss(d_final, d_wide, gt, valid, alpha: float = 1.0) -> dict:
    """d_final / d_wide (B, 1, H, W); gt (B, H, W) (0 = invalid); valid (B, 1, H, W) bool (wide depth exists)."""
    gt = gt[:, None]
    m = valid & torch.isfinite(gt) & (gt > 0)
    out = {"loss": (d_final * 0).sum(), "l1": 0.0, "grad": 0.0, "l1_wide": 0.0, "grad_wide": 0.0, "n": int(m.sum())}
    if not m.any():
        return out
    with torch.no_grad():
        s = torch.stack([(gt[b][m[b]] / d_wide[b][m[b]]).median() if m[b].any() else gt.new_ones(())
                         for b in range(len(gt))]).view(-1, 1, 1, 1)
        t = torch.log(torch.where(m, gt / s, torch.ones_like(gt)))
    r = torch.where(m, torch.log(d_final.clamp_min(1e-6)) - t, torch.zeros_like(t))
    l1, lg = r.abs()[m].mean(), _grad_l1(r, m)
    with torch.no_grad():
        r0 = torch.where(m, torch.log(d_wide.clamp_min(1e-6)) - t, torch.zeros_like(t))
        out.update(l1_wide=float(r0.abs()[m].mean()), grad_wide=float(_grad_l1(r0, m)))
    out.update(loss=l1 + alpha * lg, l1=float(l1.detach()), grad=float(lg.detach()))
    return out


__all__ = ["zoom_loss"]
