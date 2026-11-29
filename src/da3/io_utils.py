"""Image loading / preprocessing shared by inference, parity and evaluation scripts."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")


def list_images(folder: str | Path) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXTS)


def find_image_folder(folder: str | Path, min_images: int = 2) -> Path:
    """`folder` if it holds at least `min_images` readable images (IMG_EXTS), else its only sub-folder (any depth)
    that does: Kaggle and Drive put an uploaded folder or zip one level down. Otherwise FileNotFoundError with an
    inventory of what is there (folders with images, file types, HEIC hint). Hidden / __MACOSX folders are ignored."""
    from collections import Counter

    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"photo folder not found: {root}")
    if len(list_images(root)) >= min_images:
        return root
    visible = lambda p: not any(part.startswith((".", "__MACOSX")) for part in p.relative_to(root).parts)
    dirs = [d for d in sorted(root.rglob("*")) if d.is_dir() and visible(d) and len(list_images(d)) >= min_images]
    if len(dirs) == 1:
        return dirs[0]
    kinds = Counter(p.suffix.lower() or "(no extension)" for p in root.rglob("*") if p.is_file() and visible(p))
    if dirs:
        msg = [f"several folders with photos under {root}; use one of them:"]
        msg += [f"  {d} ({len(list_images(d))} photos)" for d in dirs[:10]]
    else:
        msg = [f"no folder with >= {min_images} readable photos ({', '.join(IMG_EXTS)}) under {root}"]
    msg.append("files found: " + (", ".join(f"{k} x {v}" for k, v in kinds.most_common(8)) if kinds else "none (empty)"))
    if kinds.get(".heic") or kinds.get(".heif"):
        msg.append("HEIC / HEIF photos cannot be read: export them as JPG with EXIF (iPhone: Settings > Photos > "
                   "Transfer to Mac or PC > Automatic, then copy by cable; or Settings > Camera > Formats > Most "
                   "Compatible for new photos). Photos sent through messaging apps lose the EXIF focal length")
    raise FileNotFoundError("\n".join(msg))


def read_rgb(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _nearest_multiple(x: int, p: int) -> int:
    down = (x // p) * p
    return max(p, down + p if abs(down + p - x) <= abs(x - down) else down)


def target_size(h: int, w: int, process_res: int = 504, patch: int = 14) -> tuple[int, int]:
    """Final size of the released API default ('upper_bound_resize')."""
    s = process_res / max(h, w)
    nh, nw = (h, w) if max(h, w) == process_res else (max(1, round(h * s)), max(1, round(w * s)))
    return _nearest_multiple(nh, patch), _nearest_multiple(nw, patch)


def preprocess_like_official(img: np.ndarray, process_res: int = 504, patch: int = 14) -> np.ndarray:
    """Two-step resize identical to the released InputProcessor ('upper_bound_resize'):
    longest side -> process_res, then each side to the nearest multiple of 14 (ties up)."""
    h, w = img.shape[:2]
    if max(h, w) != process_res:
        s = process_res / max(h, w)
        nh, nw = max(1, round(h * s)), max(1, round(w * s))
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    h, w = img.shape[:2]
    nh, nw = _nearest_multiple(h, patch), _nearest_multiple(w, patch)
    if (nh, nw) != (h, w):
        up = nh > h or nw > w
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_CUBIC if up else cv2.INTER_AREA)
    return img


def resize_rgb(img: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    h, w = img.shape[:2]
    interp = cv2.INTER_AREA if hw[0] * hw[1] < h * w else cv2.INTER_CUBIC
    return cv2.resize(img, (hw[1], hw[0]), interpolation=interp)


def scale_intrinsics(K: np.ndarray, src_hw, dst_hw) -> np.ndarray:
    K = np.array(K, dtype=np.float64, copy=True)
    sy, sx = dst_hw[0] / src_hw[0], dst_hw[1] / src_hw[1]
    K[..., 0, :] *= sx
    K[..., 1, :] *= sy
    return K


def load_views(paths, process_res: int = 504, hw: tuple[int, int] | None = None):
    """Load N images and bring them to one common size. Default: official preprocessing, then
    center-crop to the smallest size if the images had different aspect ratios (as released).
    Returns (uint8 (N,H,W,3), original sizes)."""
    imgs = [read_rgb(p) for p in paths]
    sizes = [im.shape[:2] for im in imgs]
    if hw is not None:
        return np.stack([resize_rgb(im, hw) for im in imgs]), sizes
    out = [preprocess_like_official(im, process_res) for im in imgs]
    mh, mw = min(o.shape[0] for o in out), min(o.shape[1] for o in out)
    # same offsets as torchvision CenterCrop
    out = [o[int(round((o.shape[0] - mh) / 2.0)) :][:mh, int(round((o.shape[1] - mw) / 2.0)) :][:, :mw]
           for o in out]
    return np.stack(out), sizes


def to_model_input(rgb_uint8: np.ndarray) -> torch.Tensor:
    """(N, H, W, 3) uint8 -> (1, N, 3, H, W) ImageNet-normalized float tensor."""
    from da3.model import normalize_images

    x = torch.from_numpy(rgb_uint8).float().div(255.0).permute(0, 3, 1, 2)
    return normalize_images(x)[None]
