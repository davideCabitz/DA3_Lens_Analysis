"""The photo set of the zoom-detail demos (docs/ZOOM_DETAIL.md §2): oriented working copies, EXIF intrinsics, the
lens of every photo, the fixed hold-out and the arms' photo subsets.

Working copies: every photo with its EXIF orientation applied (OpenCV, as DA3's pipeline), downscaled so that its
longest side is at most `max_size`, saved as PNG (lossless: they are also the ground truth of the test views).
Intrinsics: pinhole, focal length from EXIF FocalLengthIn35mmFilm (f = f35 / 43.27 mm x image diagonal; #4 found the
EXIF focal lengths right and COLMAP's free 2x focal length 30% too long), principal point at the image centre.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

# Fixed 2026-11-30 before any run (docs/ZOOMNEST.md §8): the 2nd and 5th 2x photo of Fountain_Zoom and their same-spot
# 0.5x partners. No arm ever trains on them; the 2x ones are the test views.
HOLDOUT = ("IMG_4877", "IMG_4883", "IMG_4878", "IMG_4884")
TARGETS = ("IMG_4877", "IMG_4883")
ZOOMED = 1.5                       # zoomed = focal length >= 1.5x the dominant lens (ZOOMNEST.md §3, step 1)
FULL_FRAME_DIAGONAL_MM = 43.2666   # 36 x 24 mm


def dominant_focal(f35, tol: float = 0.1) -> float:
    """35-mm focal length of the most common lens: photos within `tol` (relative) share a lens; the median of the
    largest group (ties: the shorter lens)."""
    f = np.asarray([x for x in f35 if x is not None and np.isfinite(x) and x > 0], np.float64)
    if not len(f):
        raise ValueError("no valid focal length")
    best, best_n = None, -1
    for c in np.unique(np.round(f, 3)):
        n = int((np.abs(np.log(f / c)) < np.log1p(tol)).sum())
        if n > best_n:
            best, best_n = c, n
    return float(np.median(f[np.abs(np.log(f / best)) < np.log1p(tol)]))


def photo_subsets(stems, zoom, holdout=HOLDOUT, targets=TARGETS) -> dict:
    """The arms' photo lists: `all` (evaluation cameras only), `train` (all but the hold-out), `nozoom` (`train`
    without the zoomed photos), `targets` (the held-out test views present in the set)."""
    hold = set(holdout)
    stems = list(stems)
    return {"all": stems,
            "train": [s for s in stems if s not in hold],
            "nozoom": [s for s, z in zip(stems, zoom) if s not in hold and z < ZOOMED],
            "holdout": [s for s in stems if s in hold],
            "targets": [t for t in targets if t in stems]}


def prepare(photos, out, max_size: int = 1600, holdout=HOLDOUT, targets=TARGETS) -> dict:
    """Write <out>/images/<stem>.png and <out>/photos.json. Stops if a photo has no EXIF focal length or a test
    view is missing."""
    from da3.enhancements.lens import exif_focal_px
    from da3.io_utils import find_image_folder, list_images, read_rgb

    folder = find_image_folder(photos)
    paths = list_images(folder)
    stems = [p.stem for p in paths]
    if len(set(stems)) != len(stems):
        raise SystemExit(f"two photos share a file name (different extensions?) in {folder}")
    missing = [t for t in targets if t not in stems]
    if missing:
        raise SystemExit(f"the held-out test photos {missing} are not in {folder}: set --targets / --holdout")
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for p in paths:
        im = read_rgb(p)                                  # EXIF orientation applied by OpenCV
        H, W = im.shape[:2]
        f = exif_focal_px(p, (H, W))
        if f is None:
            raise SystemExit(f"{p.name}: no EXIF FocalLengthIn35mmFilm. Use the original files (not sent through a "
                             "messaging app); HEIC must be exported as JPG with EXIF")
        s = min(1.0, float(max_size) / max(H, W))
        w, h = max(1, round(W * s)), max(1, round(H * s))
        small = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA) if (w, h) != (W, H) else im
        cv2.imwrite(str(out / "images" / f"{p.stem}.png"), cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
        K = [[f * w / W, 0.0, w / 2.0], [0.0, f * h / H, h / 2.0], [0.0, 0.0, 1.0]]
        rows.append({"stem": p.stem, "source": p.name, "hw_full": [H, W], "hw": [h, w], "f_full_px": float(f),
                     "f35": float(f * FULL_FRAME_DIAGONAL_MM / np.hypot(H, W)), "K": K})
    f_dom = dominant_focal([r["f35"] for r in rows])
    for r in rows:
        r["zoom"] = r["f35"] / f_dom
        r["lens"] = f"{r['zoom']:.1f}x"
        r["zoomed"] = bool(r["zoom"] >= ZOOMED)
    meta = {"source": str(folder), "max_size": int(max_size), "dominant_f35": f_dom, "zoomed_threshold": ZOOMED,
            "subsets": photo_subsets(stems, [r["zoom"] for r in rows], holdout, targets), "photos": rows}
    (out / "photos.json").write_text(json.dumps(meta, indent=1))
    return meta


def plan_lines(meta: dict) -> list[str]:
    """Human-readable summary of the set: lenses, subsets, hold-out."""
    from collections import Counter

    sub = meta["subsets"]
    lenses = Counter(r["lens"] for r in meta["photos"])
    n_zoomed = sum(r["zoomed"] for r in meta["photos"] if r["stem"] in sub["train"])
    return [f"{len(meta['photos'])} photos from {meta['source']} (working copies <= {meta['max_size']} px)",
            "lenses (zoom vs the dominant lens, EXIF): " + ", ".join(f"{k} x {v}" for k, v in sorted(lenses.items())),
            f"held out (never trained on): {', '.join(sub['holdout'])}; test views: {', '.join(sub['targets'])}",
            f"train: {len(sub['train'])} photos ({n_zoomed} zoomed); nozoom: {len(sub['nozoom'])} photos"]


class PhotoSet:
    """Read access to a prepared work folder."""

    def __init__(self, work):
        self.work = Path(work)
        self.meta = json.loads((self.work / "photos.json").read_text())
        self.by_stem = {r["stem"]: r for r in self.meta["photos"]}

    def subset(self, name: str) -> list[str]:
        if name not in self.meta["subsets"]:
            raise KeyError(f"unknown subset {name!r}: {sorted(self.meta['subsets'])}")
        return list(self.meta["subsets"][name])

    @property
    def targets(self) -> list[str]:
        return list(self.meta["subsets"]["targets"])

    @property
    def holdout(self) -> list[str]:
        return list(self.meta["subsets"]["holdout"])

    def file(self, stem: str) -> Path:
        return self.work / "images" / f"{stem}.png"

    def image(self, stem: str) -> np.ndarray:
        im = cv2.imread(str(self.file(stem)), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(self.file(stem))
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    def K(self, stem: str) -> np.ndarray:
        return np.asarray(self.by_stem[stem]["K"], np.float64)

    def hw(self, stem: str) -> tuple[int, int]:
        h, w = self.by_stem[stem]["hw"]
        return int(h), int(w)

    def zoom(self, stem: str) -> float:
        return float(self.by_stem[stem]["zoom"])
