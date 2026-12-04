"""Demo 3a: 3D Gaussian Splatting with gsplat (docs/ZOOM_DETAIL.md §3), started from DA3 or from COLMAP.

Standard recipe (gsplat's simple_trainer defaults, 3DGS paper): Gaussians at the start points (scale = mean distance to
3 neighbours, opacity 0.1, SH degree up to 3 in steps of 1000 iterations), L = 0.8 L1 + 0.2 (1 - SSIM), Adam with the
reference learning rates (means scaled by the scene size and decayed 100x), gsplat's DefaultStrategy for densification
(until half of the iterations). Two choices for this photo set:
* `rasterize_mode="antialiased"` (Mip-Splatting-style 2D filter): the set mixes 0.5x / 1x / 2x photos, i.e. three
  sampling rates of the same surfaces;
* camera refinement: one SE(3) delta per training photo (camera frame), optimised with the Gaussians. DA3's cameras
  are good but not pixel-exact; the same refinement runs for the COLMAP start, so both are treated alike.
Test views: the Gaussians are frozen and only the held-out photo's camera is refined photometrically (coarse to fine),
as pose-free novel-view benchmarks do; then PSNR / SSIM / LPIPS.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .geom import apply_delta, centres, to44
from .imagemetrics import ssim

SH_C0 = 0.28209479177387814
PARAM_KEYS = ("means", "scales", "quats", "opacities", "sh0", "shN")


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def scene_scale(w2c) -> float:
    """1.1 x the largest distance of a camera centre from their mean (simple_trainer)."""
    C = centres(to44(w2c))
    return 1.1 * max(float(np.linalg.norm(C - C.mean(0), axis=1).max()), 1e-6)


def init_splats(xyz, rgb, sh_degree: int = 3, opacity: float = 0.1, max_points: int = 600_000,
                seed: int = 0) -> dict:
    """Start Gaussians (numpy) from points (N, 3) and colours (N, 3) uint8 or [0, 1]."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    xyz = np.asarray(xyz, np.float64)
    rgb = np.asarray(rgb, np.float64)
    if rgb.max() > 1.5:
        rgb = rgb / 255.0
    if len(xyz) > max_points:
        sel = rng.choice(len(xyz), max_points, replace=False)
        xyz, rgb = xyz[sel], rgb[sel]
    n = len(xyz)
    d, _ = cKDTree(xyz).query(xyz, k=min(4, n))
    d = d.reshape(n, -1)
    dist = np.sqrt((d[:, 1:] ** 2).mean(1)) if d.shape[1] > 1 else np.ones(n)
    dist = np.maximum(np.nan_to_num(dist, nan=1e-6, posinf=1e-6), 1e-7)
    q = rng.random((n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    k = (sh_degree + 1) ** 2
    return {"means": xyz.astype(np.float32),
            "scales": np.repeat(np.log(dist)[:, None], 3, 1).astype(np.float32),
            "quats": q.astype(np.float32),
            "opacities": np.full(n, logit(opacity), np.float32),
            "sh0": ((rgb - 0.5) / SH_C0)[:, None, :].astype(np.float32),
            "shN": np.zeros((n, k - 1, 3), np.float32)}


def to_params(splats: dict, device) -> torch.nn.ParameterDict:
    return torch.nn.ParameterDict({k: torch.nn.Parameter(torch.as_tensor(np.asarray(splats[k]), dtype=torch.float32,
                                                                          device=device)) for k in PARAM_KEYS})


def to_numpy(params) -> dict:
    return {k: params[k].detach().float().cpu().numpy() for k in PARAM_KEYS}


def render(params, viewmat, K, hw, sh_degree: int, mode: str = "antialiased"):
    """RGB (H, W, 3), alpha (H, W) and gsplat's meta of one camera."""
    from gsplat import rasterization

    H, W = int(hw[0]), int(hw[1])
    colors = torch.cat([params["sh0"], params["shN"]], 1)
    sh = min(int(sh_degree), int(math.isqrt(colors.shape[1]) - 1))
    rgb, alpha, info = rasterization(
        means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
        opacities=torch.sigmoid(params["opacities"]), colors=colors, viewmats=viewmat[None], Ks=K[None],
        width=W, height=H, sh_degree=sh, packed=False, rasterize_mode=mode)
    return rgb[0], alpha[0, ..., 0], info


def train(images, Ks, w2cs, xyz, rgb, device, steps: int = 15000, sh_degree: int = 3, ssim_lambda: float = 0.2,
          pose_opt: bool = True, pose_lr: float = 2e-5, init_opacity: float = 0.1, max_init: int = 600_000,
          refine_stop: int | None = None, mode: str = "antialiased", max_minutes: float = 0.0, seed: int = 0,
          pose_lr_final: float | None = None, pose_per_camera: bool = False, log=print) -> dict:
    """Train Gaussians on uint8 RGB images with intrinsics Ks (N, 3, 3) and start cameras w2cs (N, 4, 4).
    steps = 0: no training (the start Gaussians as they are). Returns params (numpy), refined w2c, history.
    Camera refinement: one SE(3) delta per photo, lr `pose_lr` decaying exponentially to `pose_lr_final` (default
    pose_lr / 10). Default: one Adam over all deltas (gsplat's recipe; unsampled cameras keep moving on momentum).
    `pose_per_camera`: one Adam per photo, stepped only when that photo is drawn (coarse starts with a high lr,
    ZOOM_DETAIL.md §5b)."""
    from gsplat.strategy import DefaultStrategy

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_img = len(images)
    ss = scene_scale(w2cs)
    params = to_params(init_splats(xyz, rgb, sh_degree, init_opacity, max_init, seed), device)
    W2C = torch.as_tensor(to44(w2cs), dtype=torch.float32, device=device)
    KK = torch.as_tensor(np.asarray(Ks), dtype=torch.float32, device=device)
    hist = {"step": [], "loss": [], "psnr": [], "gaussians": [], "elapsed_s": []}
    delta = torch.zeros((n_img, 6), device=device)
    deltas = None                       # per-photo deltas (pose_per_camera)
    t0 = time.time()
    if steps > 0:
        imgs = [torch.as_tensor(np.ascontiguousarray(im), device=device) for im in images]
        lrs = {"means": 1.6e-4 * ss, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3,
               "shN": 2.5e-3 / 20}
        optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15)
                      for k, lr in lrs.items()}
        schedulers = [torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / steps))]
        ratio = 0.1 if pose_lr_final is None else float(pose_lr_final) / float(pose_lr)
        cam_optims, pose_optim = None, None
        if pose_opt and pose_per_camera:
            deltas = [torch.nn.Parameter(torch.zeros(6, device=device)) for _ in range(n_img)]
            cam_optims = [torch.optim.Adam([d], lr=pose_lr) for d in deltas]
        else:
            delta = torch.nn.Parameter(delta)
            pose_optim = torch.optim.Adam([delta], lr=pose_lr) if pose_opt else None
        if pose_optim is not None:
            schedulers.append(torch.optim.lr_scheduler.ExponentialLR(pose_optim, gamma=ratio ** (1.0 / steps)))
        strategy = DefaultStrategy(refine_start_iter=500, refine_stop_iter=int(refine_stop or min(15000, steps // 2)),
                                   reset_every=3000, refine_every=100, verbose=False)
        strategy.check_sanity(params, optimizers)
        state = strategy.initialize_state(scene_scale=ss)
        run_loss, run_psnr = 0.0, 0.0
        for step in range(steps):
            i = int(rng.integers(n_img))
            gt = imgs[i].float() / 255.0
            H, W = gt.shape[:2]
            if cam_optims is not None:
                vm = apply_delta(W2C[i], deltas[i], ss)
            else:
                vm = apply_delta(W2C[i], delta[i], ss) if pose_optim is not None else W2C[i]
            pred, _, info = render(params, vm, KK[i], (H, W), min(step // 1000, sh_degree), mode)
            l1 = (pred - gt).abs().mean()
            loss = (1 - ssim_lambda) * l1 + ssim_lambda * (1 - ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))
            strategy.step_pre_backward(params=params, optimizers=optimizers, state=state, step=step, info=info)
            loss.backward()
            for opt in optimizers.values():
                opt.step()
                opt.zero_grad(set_to_none=True)
            if pose_optim is not None:
                pose_optim.step()
                pose_optim.zero_grad(set_to_none=True)
            if cam_optims is not None:
                cam_optims[i].param_groups[0]["lr"] = pose_lr * ratio ** (step / steps)
                cam_optims[i].step()
                cam_optims[i].zero_grad(set_to_none=True)
            for sch in schedulers:
                sch.step()
            strategy.step_post_backward(params=params, optimizers=optimizers, state=state, step=step, info=info,
                                        packed=False)
            with torch.no_grad():
                mse = float(((pred.clamp(0, 1) - gt) ** 2).mean())
            run_loss += float(loss)
            run_psnr += -10 * math.log10(max(mse, 1e-10))
            last = step == steps - 1
            budget = max_minutes > 0 and (time.time() - t0) > 60 * max_minutes
            if (step + 1) % 500 == 0 or last or budget:
                k = (step % 500) + 1
                hist["step"].append(step + 1)
                hist["loss"].append(run_loss / k)
                hist["psnr"].append(run_psnr / k)
                hist["gaussians"].append(int(params["means"].shape[0]))
                hist["elapsed_s"].append(round(time.time() - t0, 1))
                log(f"[gs] step {step + 1}/{steps}: loss {run_loss / k:.4f}, train PSNR {run_psnr / k:.2f}, "
                    f"{params['means'].shape[0]} Gaussians, {(step + 1) / (time.time() - t0):.1f} it/s, "
                    f"{torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0:.1f} GB peak")
                run_loss, run_psnr = 0.0, 0.0
            if budget:
                log(f"[gs] stopped at step {step + 1}: time budget of {max_minutes} min reached")
                break
    with torch.no_grad():
        if steps > 0 and pose_opt:
            dd = torch.stack([d.detach() for d in deltas]) if deltas is not None else delta.detach()
            refined = np.stack([apply_delta(W2C[i], dd[i], ss).cpu().numpy() for i in range(n_img)])
        else:
            refined = to44(w2cs)
    return {"params": to_numpy(params), "w2c": refined.astype(np.float64), "scene_scale": ss, "history": hist,
            "steps_done": hist["step"][-1] if hist["step"] else 0, "train_s": round(time.time() - t0, 1)}


def refine_pose(params, w2c0, K, gt, scale: float, steps=(300, 200), lr: float = 1e-3, sh_degree: int = 3,
                mode: str = "antialiased"):
    """Photometric refinement of one test camera with frozen Gaussians: L1 at half resolution, then full resolution.
    params: tensors (no grad), w2c0 (4, 4) / K (3, 3) tensors, gt (H, W, 3) float in [0, 1]. Returns (w2c numpy,
    {"rot_deg", "trans_rel", "l1_start", "l1_end"})."""
    from .geom import rotation_angle_deg

    P = {k: v.detach() for k, v in params.items()}
    dev = gt.device
    delta = torch.zeros(6, device=dev, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    H, W = gt.shape[:2]
    gt_chw = gt.permute(2, 0, 1)[None]
    l1_start, best = None, (float("inf"), torch.zeros(6, device=dev))
    for stage, (n, f) in enumerate(zip(steps, (0.5, 1.0))):
        h, w = max(8, round(H * f)), max(8, round(W * f))
        Kf = K.clone()
        Kf[0] *= w / W
        Kf[1] *= h / H
        g = F.interpolate(gt_chw, size=(h, w), mode="area")[0].permute(1, 2, 0) if (h, w) != (H, W) else gt
        for it in range(int(n)):
            vm = apply_delta(w2c0, delta, scale)
            img, _, _ = render(P, vm, Kf, (h, w), sh_degree, mode)
            loss = (img - g).abs().mean()
            if l1_start is None and stage == len(steps) - 1 and it == 0:
                l1_start = float(loss)
            if stage == len(steps) - 1 and float(loss) < best[0]:
                best = (float(loss), delta.detach().clone())
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        w2c = apply_delta(w2c0, best[1], scale).cpu().numpy().astype(np.float64)
    w0 = w2c0.detach().cpu().numpy().astype(np.float64)
    c0, c1 = centres(w0), centres(w2c)
    return w2c, {"rot_deg": rotation_angle_deg(w0[:3, :3], w2c[:3, :3]),
                 "trans_rel": float(np.linalg.norm(c1 - c0) / scale), "l1_start": l1_start, "l1_end": best[0]}


def read_ply(path) -> dict:
    """Inverse of `write_ply` (numpy parameters, the raw / pre-activation values)."""
    with open(path, "rb") as f:
        names, n = [], 0
        while True:
            line = f.readline().decode("ascii").strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property float"):
                names.append(line.split()[-1])
            elif line == "end_header" or not line:
                break
        data = np.frombuffer(f.read(n * len(names) * 4), dtype="<f4").reshape(n, len(names))
    col = {nm: i for i, nm in enumerate(names)}
    rest = sorted((nm for nm in names if nm.startswith("f_rest_")), key=lambda s: int(s.rsplit("_", 1)[1]))
    k1 = len(rest) // 3
    shN = data[:, [col[r] for r in rest]].reshape(n, 3, k1).transpose(0, 2, 1) if k1 else np.zeros((n, 0, 3), np.float32)
    pick = lambda keys: data[:, [col[k] for k in keys]]
    return {"means": pick(["x", "y", "z"]), "scales": pick([f"scale_{i}" for i in range(3)]),
            "quats": pick([f"rot_{i}" for i in range(4)]), "opacities": data[:, col["opacity"]].copy(),
            "sh0": pick([f"f_dc_{i}" for i in range(3)])[:, None, :], "shN": np.ascontiguousarray(shN)}


def load(path, device) -> dict:
    """Gaussians of a PLY as float32 tensors on `device` (for rendering / evaluation)."""
    return {k: torch.as_tensor(np.ascontiguousarray(v), dtype=torch.float32, device=device)
            for k, v in read_ply(path).items()}


def write_ply(path, p: dict):
    """Standard 3DGS PLY (the INRIA layout read by SuperSplat, the Blender 3DGS add-ons and most viewers)."""
    means = np.asarray(p["means"], np.float32)
    n = len(means)
    f_dc = np.asarray(p["sh0"], np.float32).reshape(n, 3)
    shN = np.asarray(p["shN"], np.float32)                          # (n, k, 3); k = 0 for SH degree 0
    f_rest = shN.transpose(0, 2, 1).reshape(n, 3 * shN.shape[1])    # explicit size: reshape(n, -1) fails for k = 0
    cols = [means, np.zeros((n, 3), np.float32), f_dc, f_rest, np.asarray(p["opacities"], np.float32).reshape(n, 1),
            np.asarray(p["scales"], np.float32), np.asarray(p["quats"], np.float32)]
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"] + \
        [f"f_rest_{i}" for i in range(f_rest.shape[1])] + ["opacity", "scale_0", "scale_1", "scale_2"] + \
        [f"rot_{i}" for i in range(4)]
    data = np.concatenate(cols, 1).astype("<f4")
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n" + \
        "".join(f"property float {nm}\n" for nm in names) + "end_header\n"
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())
    return len(names)
