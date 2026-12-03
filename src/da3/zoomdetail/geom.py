"""Camera helpers of the zoom-detail demos: OpenCV world-to-camera matrices, Sim(3) between frames, camera paths for
the videos, and the SE(3) pose deltas optimised by the 3DGS training (torch)."""

from __future__ import annotations

import numpy as np


# ----------------------------------------------------------------------------- numpy
def to44(T) -> np.ndarray:
    T = np.asarray(T, np.float64)
    if T.shape[-2:] == (4, 4):
        return T.copy()
    out = np.tile(np.eye(4), T.shape[:-2] + (1, 1))
    out[..., :3, :4] = T
    return out


def inv44(T) -> np.ndarray:
    """Inverse of rigid 4x4 transforms (batched)."""
    T = to44(T)
    R, t = T[..., :3, :3], T[..., :3, 3]
    out = np.tile(np.eye(4), T.shape[:-2] + (1, 1))
    Rt = np.swapaxes(R, -1, -2)
    out[..., :3, :3] = Rt
    out[..., :3, 3] = -(Rt @ t[..., None])[..., 0]
    return out


def centres(w2c) -> np.ndarray:
    return inv44(w2c)[..., :3, 3]


def sim3_points(X, R, t, s) -> np.ndarray:
    """x -> s R x + t for points (N, 3)."""
    return float(s) * np.asarray(X, np.float64) @ np.asarray(R).T + np.asarray(t)


def sim3_cameras(w2c, R, t, s) -> np.ndarray:
    """The same cameras after the world moved by x -> s R x + t (orientation rotated, centre mapped)."""
    c2w = inv44(w2c)
    c2w[..., :3, :3] = np.asarray(R) @ c2w[..., :3, :3]
    c2w[..., :3, 3] = float(s) * c2w[..., :3, 3] @ np.asarray(R).T + np.asarray(t)
    return inv44(c2w)


def align_frames(src_w2c, dst_w2c, ransac: bool = True):
    """Sim(3) (R, t, s) mapping the src frame onto the dst frame from the camera centres of the same photos
    (robust Umeyama, the harness' alignment `align_sim3_ransac`). Also returns the median centre residual relative
    to the dst camera spread."""
    from da3.eval.metrics import align_sim3_ransac

    src, dst = to44(src_w2c), to44(dst_w2c)
    if len(src) < 3:
        raise ValueError("a Sim(3) needs at least 3 shared cameras")
    R, t, s, _ = align_sim3_ransac(dst, src, ransac=ransac and len(src) >= 10, seed=42)
    Cs, Cd = centres(src), centres(dst)
    res = np.linalg.norm(sim3_points(Cs, R, t, s) - Cd, axis=1)
    spread = float(np.linalg.norm(Cd - Cd.mean(0), axis=1).max()) or 1.0
    return np.asarray(R), np.asarray(t), float(s), float(np.median(res) / spread)


def rotation_angle_deg(Ra, Rb) -> float:
    c = (np.trace(np.asarray(Ra).T @ np.asarray(Rb)) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def interp_path(w2c_list, fnorm_list, steps: int) -> list[tuple[np.ndarray, float]]:
    """Smooth path through key cameras: `steps` frames per segment (slerp of the orientation, linear centre,
    log-linear normalised focal length f / image width). Returns [(w2c 4x4, f / width)]."""
    from scipy.spatial.transform import Rotation, Slerp

    c2w = inv44(np.asarray(w2c_list))
    f = np.asarray(fnorm_list, np.float64)
    out = []
    for a in range(len(c2w) - 1):
        sl = Slerp([0.0, 1.0], Rotation.from_matrix(c2w[[a, a + 1], :3, :3]))
        for k in range(steps):
            u = k / steps
            T = np.eye(4)
            T[:3, :3] = sl(u).as_matrix()
            T[:3, 3] = (1 - u) * c2w[a, :3, 3] + u * c2w[a + 1, :3, 3]
            out.append((inv44(T), float(np.exp((1 - u) * np.log(f[a]) + u * np.log(f[a + 1])))))
    out.append((to44(w2c_list[-1]), float(f[-1])))
    return out


# ----------------------------------------------------------------------------- torch (pose deltas)
def skew(w):
    import torch

    z = torch.zeros_like(w[..., 0])
    return torch.stack([torch.stack([z, -w[..., 2], w[..., 1]], -1),
                        torch.stack([w[..., 2], z, -w[..., 0]], -1),
                        torch.stack([-w[..., 1], w[..., 0], z], -1)], -2)


def so3_exp(w):
    """Rodrigues' formula for axis-angle vectors (..., 3); exact gradient at 0 (series branch)."""
    import torch

    th2 = (w * w).sum(-1, keepdim=True)
    th = torch.sqrt(th2 + 1e-24)
    small = th2 < 1e-8
    A = torch.where(small, 1.0 - th2 / 6.0, torch.sin(th) / th)
    B = torch.where(small, 0.5 - th2 / 24.0, (1.0 - torch.cos(th)) / th2.clamp_min(1e-24))
    Wx = skew(w)
    eye = torch.eye(3, dtype=w.dtype, device=w.device).expand(Wx.shape)
    return eye + A[..., None] * Wx + B[..., None] * (Wx @ Wx)


def apply_delta(w2c, delta, trans_scale: float = 1.0):
    """Perturb a camera in its own frame: c2w' = c2w @ [exp(delta[:3]) | trans_scale * delta[3:]].
    w2c: (4, 4) tensor, delta: (6,) tensor. Returns the new (4, 4) world-to-camera (differentiable in delta)."""
    import torch

    R = so3_exp(delta[:3])
    t = delta[3:] * trans_scale
    Rw, tw = w2c[:3, :3], w2c[:3, 3]
    Rn = R.transpose(0, 1) @ Rw
    tn = R.transpose(0, 1) @ (tw - t)
    bottom = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=w2c.dtype, device=w2c.device)
    return torch.cat([torch.cat([Rn, tn[:, None]], 1), bottom], 0)
