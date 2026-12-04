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
WIDE = 1.0 / ZOOMED                # wide = focal length <= 1 / 1.5 of the dominant lens (the 0.5x photos)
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
    without the zoomed photos), `targets` (the held-out test views present in the set). Exploratory (ZOOM_DETAIL.md
    §5c): `1x` (`train` with the dominant lens only: no zoomed, no wide photo) and `1x2x` (`1x` + the zoomed ones);
    `1xv2x` is added by `add_virtual_zooms`."""
    hold = set(holdout)
    stems = list(stems)
    main = [s for s, z in zip(stems, zoom) if s not in hold and WIDE < z < ZOOMED]
    return {"all": stems,
            "train": [s for s in stems if s not in hold],
            "nozoom": [s for s, z in zip(stems, zoom) if s not in hold and z < ZOOMED],
            "1x": main,
            "1x2x": main + [s for s, z in zip(stems, zoom) if s not in hold and z >= ZOOMED],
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
            f"train: {len(sub['train'])} photos ({n_zoomed} zoomed); nozoom: {len(sub['nozoom'])} photos; "
            f"1x: {len(sub.get('1x', []))}; 1x2x: {len(sub.get('1x2x', []))}"]


# ----------------------------------------------------------------------------- virtual 2x views (§5c control)
def look_at(centre, target, x_hint) -> np.ndarray:
    """World-to-camera rotation (OpenCV: x right, y down, z forward) of a camera at `centre` looking at `target`,
    with its x axis as close as possible to `x_hint` (keeps the roll of a reference camera)."""
    z = np.asarray(target, np.float64) - np.asarray(centre, np.float64)
    z /= np.linalg.norm(z)
    x = np.asarray(x_hint, np.float64) - (np.asarray(x_hint, np.float64) @ z) * z
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def virtual_view(src, K_src, R_src, K_v, R_v, hw_v) -> tuple[np.ndarray, float, float]:
    """The image a camera with intrinsics K_v and world-to-camera rotation R_v would take from the centre of the source
    camera (K_src, R_src): an exact homography (pure rotation + focal change), x_src ~ K_src R_src R_v^T K_v^-1 x_v.
    Intrinsics in the pixel-edge convention of this package (pixel (u, v) has its centre at (u + 0.5, v + 0.5)).
    The source is pre-shrunk (area filter) if the view would sample it below its resolution.
    Returns (image uint8, fraction of the view inside the source, source pixels per view pixel)."""
    K_src = np.asarray(K_src, np.float64).copy()
    scale = float(np.sqrt(abs(np.linalg.det(K_src[:2, :2])) / abs(np.linalg.det(np.asarray(K_v, np.float64)[:2, :2]))))
    if scale > 1.0:                       # the view is coarser than the source: area-filter the source first
        h, w = src.shape[:2]
        nw, nh = max(1, round(w / scale)), max(1, round(h / scale))
        src = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_AREA)
        K_src[0] *= nw / w
        K_src[1] *= nh / h
    M = K_src @ np.asarray(R_src, np.float64) @ np.asarray(R_v, np.float64).T @ np.linalg.inv(np.asarray(K_v, np.float64))
    S = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
    M_idx = np.linalg.inv(S) @ M @ S      # pixel indices (OpenCV) -> pixel indices
    h_v, w_v = int(hw_v[0]), int(hw_v[1])
    out = cv2.warpPerspective(src, M_idx, (w_v, h_v), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    inside = cv2.warpPerspective(np.ones(src.shape[:2], np.uint8), M_idx, (w_v, h_v),
                                 flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=0)
    return out, float(inside.mean()), scale


def add_virtual_zooms(work, sfm_dir, min_coverage: float = 0.98, log=print) -> dict:
    """§5c control: for every zoomed training photo, a *virtual* zoomed view from its same-spot wide partner.
    Partner: the wide training photo whose SfM centre is nearest. View: from the partner's centre, aimed at the point
    the real zoomed photo looks at (its optical axis at the median depth of its sparse points), the real photo's roll
    and its EXIF intrinsics; pixels warped from the partner's full-resolution original. Same framing and count as the
    real zoomed photos, but only the detail a wide photo carries. Writes images/<stem>_v.png, adds the rows and the
    subset `1xv2x` (= `1x` + the virtual views) to photos.json (re-run after every `prepare`)."""
    from da3.io_utils import read_rgb

    from .colmap_io import load_sfm

    work = Path(work)
    meta = json.loads((work / "photos.json").read_text())
    meta["photos"] = [r for r in meta["photos"] if not r.get("virtual")]       # idempotent
    by = {r["stem"]: r for r in meta["photos"]}
    sub = meta["subsets"]
    m = load_sfm(sfm_dir)
    train = [s for s in sub["train"] if s in m["w2c"]]
    zoomed = [s for s in train if by[s]["zoom"] >= ZOOMED]
    wide = [s for s in train if by[s]["zoom"] <= WIDE]
    if not zoomed or not wide:
        raise SystemExit(f"[virtual] needs zoomed and wide training photos in {sfm_dir}: {len(zoomed)} / {len(wide)}")
    C = {s: -m["w2c"][s][:3, :3].T @ m["w2c"][s][:3, 3] for s in train}
    xyz = np.asarray(m["xyz"], np.float64)
    pairs, rows, used = [], [], set()
    for z in zoomed:
        cands = [s for s in wide if s not in used]
        if not cands:
            raise SystemExit(f"[virtual] {z}: no wide training photo left to pair with")
        w = min(cands, key=lambda s: np.linalg.norm(C[s] - C[z]))
        used.add(w)
        Rz, tz = m["w2c"][z][:3, :3], m["w2c"][z][:3, 3]
        seen = np.array([z in tr for tr in m["tracks"]], bool)
        depth = (xyz[seen] @ Rz.T + tz)[:, 2]
        depth = depth[depth > 0]
        if len(depth) < 20:
            raise SystemExit(f"[virtual] {z}: only {len(depth)} sparse points to aim at")
        D = float(np.median(depth))
        target = C[z] + D * Rz[2]                                   # on the optical axis at the median depth
        Rv = look_at(C[w], target, Rz[0])
        rw = by[w]
        H, W = rw["hw_full"]
        K_full = np.array([[rw["f_full_px"], 0.0, W / 2.0], [0.0, rw["f_full_px"], H / 2.0], [0.0, 0.0, 1.0]])
        src = read_rgb(Path(meta["source"]) / rw["source"])         # EXIF orientation applied, as in `prepare`
        if src.shape[:2] != (H, W):
            raise SystemExit(f"[virtual] {rw['source']}: {src.shape[:2]} != the prepared {H}x{W}")
        Kz = np.asarray(by[z]["K"], np.float64)
        img, cover, scale = virtual_view(src, K_full, m["w2c"][w][:3, :3], Kz, Rv, by[z]["hw"])
        if cover < min_coverage:
            raise SystemExit(f"[virtual] {z} from {w}: only {cover:.1%} of the view inside the wide photo")
        stem = f"{z}_v"
        cv2.imwrite(str(work / "images" / f"{stem}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        base = float(np.linalg.norm(C[w] - C[z]))
        aim = float(np.degrees(np.arccos(np.clip((np.trace(Rv @ Rz.T) - 1) / 2, -1, 1))))
        info = {"zoomed": z, "wide": w, "baseline_rel": base / D, "aim_change_deg": aim, "coverage": cover,
                "upsampling": 1.0 / scale}
        pairs.append(info)
        rows.append({**{k: by[z][k] for k in ("hw", "K", "f35", "zoom")}, "stem": stem, "source": rw["source"],
                     "hw_full": rw["hw_full"], "f_full_px": None, "lens": by[z]["lens"] + " virtual",
                     "zoomed": True, "virtual": True, "virtual_of": z, "from": w})
        log(f"[virtual] {stem}: from {w} (wide), centres {base / D:.1%} of the depth apart, re-aimed {aim:.1f} deg, "
            f"{cover:.1%} inside, upsampled {1.0 / scale:.2f}x")
    meta["photos"] += rows
    sub["1xv2x"] = list(sub["1x"]) + [r["stem"] for r in rows]
    (work / "photos.json").write_text(json.dumps(meta, indent=1))
    return {"sfm": str(sfm_dir), "pairs": pairs, "subset_1xv2x": sub["1xv2x"]}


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
