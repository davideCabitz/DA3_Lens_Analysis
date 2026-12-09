"""Test-time optimisation of enhancement #9 (docs/ZOOM_TTO.md §3), for one zoomed view of one frame.

Unknown: a coarse log-depth residual grid c (zoom grid / `grid`), zero at start. On the zoom grid
    delta = delta_max * tanh(upsample(c)) * taper,     D = D_init * exp(delta),
with `taper` 0 on the zoom view's edge (boundary clamp: the frame keeps level 1 where the zoom view ends) and D_init the
frame's level-1 z-depth read along each zoom pixel's ray. Every zoom pixel is a 3D point X = D * r (r: its ray in the
frame camera, z = 1), projected into the neighbour frames (their own full-resolution photos, cameras of level 1 or GT).
Per pixel and neighbour, a cost = census distance (soft 7x7 census of the grey images) + w_feat * (1 - cosine) of
early DINOv2 features (frozen DA3 backbone, first `feat_blocks` blocks); per pixel the minimum over the neighbours that
see it (occlusion-robust, as Monodepth2's min reprojection). Loss = mean cost + tv * TV(delta) (+ pose_reg * |xi|^2
with per-neighbour SE(3) corrections xi when pose refinement is on). Adam, `iters` steps.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from da3.enhancements.zoom_residual.head import taper


@dataclass(frozen=True)
class TTOConfig:
    grid: int = 4                 # residual grid = zoom grid / 4
    iters: int = 60
    lr: float = 0.05
    delta_max: float = 0.1
    taper_px: int = 32
    tv: float = 0.05
    census_r: int = 3             # 7 x 7 census
    census_eps: float = 0.02
    w_feat: float = 0.5
    pose_refine: bool = False
    pose_reg: float = 10.0
    lr_pose: float = 1e-3


def gray(img):
    """(3, H, W) [0, 1] -> (1, H, W)."""
    return (0.299 * img[0:1] + 0.587 * img[1:2] + 0.114 * img[2:3])


def census(g, r: int, eps: float):
    """Soft census of a grey image (1, H, W): tanh((I(p + o) - I(p)) / eps) for the (2r+1)^2 - 1 offsets o."""
    k = 2 * r + 1
    pat = F.unfold(F.pad(g[None], (r, r, r, r), mode="replicate"), k)[0]          # (k*k, H*W)
    c = pat[(k * k) // 2]
    pat = torch.cat([pat[: (k * k) // 2], pat[(k * k) // 2 + 1:]])
    return torch.tanh((pat - c) / eps).reshape(-1, *g.shape[-2:])


def skew(w):
    z = torch.zeros_like(w[..., 0])
    return torch.stack([torch.stack([z, -w[..., 2], w[..., 1]], -1), torch.stack([w[..., 2], z, -w[..., 0]], -1),
                        torch.stack([-w[..., 1], w[..., 0], z], -1)], -2)


def so3_exp(w):
    t2 = (w * w).sum(-1, keepdim=True)[..., None] + 1e-12
    t = torch.sqrt(t2)
    W = skew(w)
    eye = torch.eye(3, dtype=w.dtype, device=w.device).expand_as(W)
    return eye + torch.sin(t) / t * W + (1 - torch.cos(t)) / t2 * (W @ W)


def project(X, K, w2c):
    """World points (N, 3) -> pixel coordinates (N, 2) and camera z (N,)."""
    Xc = X @ w2c[:3, :3].T + w2c[:3, 3]
    z = Xc[:, 2]
    uv = (Xc @ K.T)[:, :2] / z.clamp_min(1e-6)[:, None]
    return uv, z


def _sample(img, uv, hw):
    """img (C, H, W) at continuous pixel coordinates uv (N, 2) (centres at +0.5) -> (C, N), bilinear."""
    H, W = hw
    g = torch.stack([2 * uv[:, 0] / W - 1, 2 * uv[:, 1] / H - 1], -1)[None, None]
    return F.grid_sample(img[None], g, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0]


def optimize(zoom_img, d_init, rays, c2w, nbrs, cfg: TTOConfig, zoom_feat=None) -> tuple:
    """zoom_img (3, Hz, Wz) in [0, 1]; d_init (Hz, Wz) frame z-depth (<= 0 / non-finite = unknown); rays (Hz, Wz, 3)
    frame-camera rays (z = 1); c2w (4, 4) frame camera -> world; nbrs: [{"img" (3, H, W), "K" (3, 3), "w2c" (4, 4),
    "feat" (C, h, w) or None}]; zoom_feat (C, h', w') or None (features unit-normalised over C).
    Returns (delta (Hz, Wz) detached, info)."""
    dev = zoom_img.device
    Hz, Wz = d_init.shape
    ok0 = torch.isfinite(d_init) & (d_init > 0)
    d0 = torch.where(ok0, d_init, torch.ones_like(d_init))
    c = torch.zeros(1, 1, max(1, Hz // cfg.grid), max(1, Wz // cfg.grid), device=dev, requires_grad=True)
    win = taper(Hz, Wz, cfg.taper_px, device=dev)
    win[0], win[-1], win[:, 0], win[:, -1] = 0.0, 0.0, 0.0, 0.0       # boundary clamp: exactly 0 on the edge
    xi = torch.zeros(len(nbrs), 6, device=dev, requires_grad=cfg.pose_refine)
    params = [{"params": [c], "lr": cfg.lr}] + ([{"params": [xi], "lr": cfg.lr_pose}] if cfg.pose_refine else [])
    opt = torch.optim.Adam(params)
    cz = census(gray(zoom_img), cfg.census_r, cfg.census_eps)                     # (O, Hz, Wz)
    fz = None
    if zoom_feat is not None and cfg.w_feat > 0:
        fz = F.normalize(F.interpolate(zoom_feat[None], size=(Hz, Wz), mode="bilinear", align_corners=False)[0], dim=0)
    scale = float(d0[ok0].median()) if ok0.any() else 1.0
    R0, t0 = c2w[:3, :3], c2w[:3, 3]
    flat_rays = rays.reshape(-1, 3)

    def cost(delta):
        D = (d0 * torch.exp(delta)).reshape(-1)
        X = (flat_rays * D[:, None]) @ R0.T + t0
        per, valid = [], []
        for j, nb in enumerate(nbrs):
            w2c = nb["w2c"]
            if cfg.pose_refine:
                Rj = so3_exp(xi[j, :3]) @ w2c[:3, :3]
                tj = so3_exp(xi[j, :3]) @ w2c[:3, 3] + xi[j, 3:] * scale
                w2c = torch.cat([torch.cat([Rj, tj[:, None]], 1), w2c[3:]], 0)
            H, W = nb["img"].shape[-2:]
            uv, z = project(X, nb["K"], w2c)
            inside = (z > 0) & (uv[:, 0] > 0) & (uv[:, 1] > 0) & (uv[:, 0] < W) & (uv[:, 1] < H)
            warped = _sample(nb["img"], uv, (H, W)).reshape(3, Hz, Wz)
            cw = census(gray(warped), cfg.census_r, cfg.census_eps)
            e = 0.5 * (cw - cz).abs().mean(0)
            if fz is not None and nb.get("feat") is not None:
                fh, fw = nb["feat"].shape[-2:]
                fj = _sample(nb["feat"], uv * torch.tensor([fw / W, fh / H], device=dev), (fh, fw))
                e = e + cfg.w_feat * (1 - (F.normalize(fj, dim=0) * fz.reshape(fz.shape[0], -1)).sum(0)).reshape(Hz, Wz)
            per.append(e)
            valid.append(inside.reshape(Hz, Wz) & ok0)
        E, V = torch.stack(per), torch.stack(valid)
        E = torch.where(V, E, torch.full_like(E, 1e6))
        best, _ = E.min(0)
        m = V.any(0)
        return best, m

    with torch.no_grad():
        b0, m0 = cost(torch.zeros(Hz, Wz, device=dev))
        cost0 = float(b0[m0].mean()) if m0.any() else float("nan")
    hist = []
    for _ in range(int(cfg.iters) if m0.any() else 0):
        up = F.interpolate(c, size=(Hz, Wz), mode="bilinear", align_corners=False)[0, 0]
        delta = cfg.delta_max * torch.tanh(up) * win
        best, m = cost(delta)
        data = best[m].mean()
        tv = (delta[:, 1:] - delta[:, :-1]).abs().mean() + (delta[1:] - delta[:-1]).abs().mean()
        loss = data + cfg.tv * tv
        if cfg.pose_refine:
            loss = loss + cfg.pose_reg * (xi * xi).sum() / max(1, len(nbrs))
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(float(data.detach()))
    with torch.no_grad():
        up = F.interpolate(c, size=(Hz, Wz), mode="bilinear", align_corners=False)[0, 0]
        delta = torch.where(ok0, cfg.delta_max * torch.tanh(up) * win, torch.zeros_like(up))
        b1, m1 = cost(delta)
    info = {"cost0": cost0, "cost1": float(b1[m1].mean()) if m1.any() else float("nan"),
            "covered": float(m0.float().mean()), "iters": len(hist), "delta_abs": float(delta.abs().mean()),
            "pose_xi": xi.detach().cpu().tolist() if cfg.pose_refine else None, "n_nbrs": len(nbrs)}
    return delta.detach(), info


__all__ = ["TTOConfig", "census", "gray", "optimize", "project", "so3_exp"]
