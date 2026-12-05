"""The photo set of the zoom-detail demos (docs/ZOOM_DETAIL.md §2, docs/FAR_ZOOM.md §4): oriented working copies,
EXIF intrinsics, the lens of every photo, the hold-out and the arms' photo subsets.

Working copies: every photo with its EXIF orientation applied (OpenCV, as DA3's pipeline), downscaled so that its
longest side is at most `max_size`, saved as PNG (lossless: they are also the ground truth of the test views).
Intrinsics: pinhole, focal length from EXIF FocalLengthIn35mmFilm (f = f35 / 43.27 mm x image diagonal; #4 found the
EXIF focal lengths right and COLMAP's free 2x focal length 30% too long), principal point at the image centre.

Two layouts:
* flat (Fountain_Zoom, demos 3a / 3b): one folder of photos, the fixed hold-out HOLDOUT / TARGETS.
* far + zoom (demo 3c, FAR_ZOOM.md): `far/` (1x photos from far away), `zoom/<detail>/` (at each spot a 1x "ladder"
  photo, then 2x and 5x of the detail without moving), `reference/<detail>/` (close-range photos of the detail: the
  pseudo ground truth, never trained on). Roles from the folder, checked against the EXIF zoom; hold-out by rule.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np

# Fixed 2026-11-30 before any run (docs/ZOOMNEST.md §8): the 2nd and 5th 2x photo of Fountain_Zoom and their same-spot
# 0.5x partners. No arm ever trains on them; the 2x ones are the test views.
HOLDOUT = ("IMG_4877", "IMG_4883", "IMG_4878", "IMG_4884")
TARGETS = ("IMG_4877", "IMG_4883")
ZOOMED = 1.5                       # zoomed = focal length >= 1.5x the dominant lens (ZOOMNEST.md §3, step 1)
WIDE = 1.0 / ZOOMED                # wide = focal length <= 1 / 1.5 of the dominant lens (the 0.5x photos)
TELE = 3.5                         # zoom >= 3.5: the telephoto level (5x on the iPhone 16 Pro), FAR_ZOOM.md §7 V5
FULL_FRAME_DIAGONAL_MM = 43.2666   # 36 x 24 mm
FAR_ZOOM_DIRS = ("far", "zoom", "reference")
DA3_VIEWS_WARN = 70                # FAR_ZOOM.md §3: DA3-Large on a 16 GB T4, all views in one pass (rough limit)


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


def _write_json(path, obj):
    """Write JSON atomically (a temporary file, then a rename): jobs started meanwhile never read half a file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def _working_copy(p: Path, images_dir: Path, max_size: int) -> dict:
    """One photo -> images_dir/<stem>.png (oriented, longest side <= max_size) and its row (EXIF intrinsics)."""
    from da3.enhancements.lens import exif_focal_px
    from da3.io_utils import read_rgb

    im = read_rgb(p)                                      # EXIF orientation applied by OpenCV
    H, W = im.shape[:2]
    f = exif_focal_px(p, (H, W))
    if f is None:
        raise SystemExit(f"{p.name}: no EXIF FocalLengthIn35mmFilm. Use the original files (not sent through a "
                         "messaging app); HEIC must be exported as JPG with EXIF")
    s = min(1.0, float(max_size) / max(H, W))
    w, h = max(1, round(W * s)), max(1, round(H * s))
    small = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA) if (w, h) != (W, H) else im
    cv2.imwrite(str(images_dir / f"{p.stem}.png"), cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    K = [[f * w / W, 0.0, w / 2.0], [0.0, f * h / H, h / 2.0], [0.0, 0.0, 1.0]]
    return {"stem": p.stem, "source": p.name, "hw_full": [H, W], "hw": [h, w], "f_full_px": float(f),
            "f35": float(f * FULL_FRAME_DIAGONAL_MM / np.hypot(H, W)), "K": K}


def prepare(photos, out, max_size: int = 1600, holdout=None, targets=None, max_size_reference=None) -> dict:
    """Write <out>/images/<stem>.png and <out>/photos.json. A folder with far/ and zoom/ sub-folders is the far + zoom
    layout (`prepare_far_zoom`); anything else the flat layout (default hold-out: Fountain_Zoom's HOLDOUT / TARGETS).
    Stops if a photo has no EXIF focal length or a test view is missing."""
    from da3.io_utils import find_image_folder, list_images

    root = far_zoom_root(photos)
    if root is not None:
        return prepare_far_zoom(root, out, max_size, max_size_reference, holdout, targets)
    holdout = tuple(HOLDOUT if holdout is None else holdout)
    targets = tuple(TARGETS if targets is None else targets)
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
    rows = [_working_copy(p, out / "images", max_size) for p in paths]
    f_dom = dominant_focal([r["f35"] for r in rows])
    for r in rows:
        r["zoom"] = r["f35"] / f_dom
        r["lens"] = f"{r['zoom']:.1f}x"
        r["zoomed"] = bool(r["zoom"] >= ZOOMED)
    meta = {"source": str(folder), "max_size": int(max_size), "dominant_f35": f_dom, "zoomed_threshold": ZOOMED,
            "subsets": photo_subsets(stems, [r["zoom"] for r in rows], holdout, targets), "photos": rows}
    _write_json(out / "photos.json", meta)
    return meta


# ----------------------------------------------------------------------------- far + zoom layout (demo 3c)
def _visible(p: Path) -> bool:
    return not p.name.startswith((".", "__MACOSX"))


def far_zoom_root(photos) -> Path | None:
    """The folder holding far/ and zoom/ (the given folder or the only such folder below it, e.g. one level down on
    Kaggle); None = the flat layout."""
    root = Path(photos)
    if not root.is_dir():
        raise FileNotFoundError(f"photo folder not found: {root}")
    if (root / "far").is_dir() and (root / "zoom").is_dir():
        return root
    hits = sorted({p.parent for p in root.rglob("far") if p.is_dir() and (p.parent / "zoom").is_dir()
                   and all(_visible(Path(x)) for x in p.relative_to(root).parts)})
    if len(hits) > 1:
        raise SystemExit("several far/ + zoom/ photo sets under " + str(root) + ": " + ", ".join(map(str, hits)))
    return hits[0] if hits else None


def far_zoom_files(root) -> list[tuple[Path, str, str | None]]:
    """(path, folder, detail) of every photo of a far + zoom set: far/*, zoom/<detail>/*, reference/<detail>/*."""
    from da3.io_utils import list_images

    root = Path(root)
    files = [(p, "far", None) for p in list_images(root / "far")]
    for folder in ("zoom", "reference"):
        base = root / folder
        if not base.is_dir():
            continue
        loose = list_images(base)
        if loose:
            raise SystemExit(f"{len(loose)} photos directly in {folder}/ (e.g. {loose[0].name}): put each detail's "
                             f"photos in {folder}/<detail>/ (FAR_ZOOM.md §4)")
        for d in sorted(x for x in base.iterdir() if x.is_dir() and _visible(x)):
            files += [(p, folder, d.name) for p in list_images(d)]
    return files


def lens_level(zoom: float) -> str:
    """The lens a photo was taken with, as the phone names it: 0.5x / 1x / 2x / 5x (the nearest whole zoom)."""
    if zoom <= WIDE:
        return "0.5x"
    if zoom < ZOOMED:
        return "1x"
    return f"{max(2, round(zoom))}x"


def exif_lens(path) -> tuple[str | None, float | None]:
    """EXIF LensModel and physical FocalLength in mm (None when missing). On an iPhone the lens model names the
    camera module: a 5x photo with the main camera's focal length is a digital crop, not the telephoto."""
    try:
        from PIL import Image

        with Image.open(path) as im:
            exif = im.getexif()
            ifd = exif.get_ifd(0x8769)
        model, f = ifd.get(0xA434) or exif.get(0xA434), ifd.get(0x920A) or exif.get(0x920A)
    except Exception:
        return None, None
    try:
        f = float(f) if f is not None else None
    except (TypeError, ValueError, ZeroDivisionError):
        f = None
    model = str(model).strip("\x00 ").strip() if model else ""
    return model or None, f


def assign_roles(rows) -> list[str]:
    """Role of every row from its folder and EXIF zoom (in place): far/ -> "far" (must be 1x); zoom/<d>/ -> "zoom"
    (zoomed) or "ladder" (the 1x photo of a ladder spot); reference/<d>/ -> "reference" (any lens). Returns the
    photos in the wrong folder (empty = all fine)."""
    errors = []
    for r in rows:
        z, folder = r["zoom"], r["folder"]
        if folder == "far":
            role = "far" if WIDE < z < ZOOMED else None
        elif folder == "zoom":
            role = "zoom" if z >= ZOOMED else "ladder" if z > WIDE else None
        else:
            role = "reference"
        if role is None:
            errors.append(f"{r['source']}: {lens_level(z)} (f35 {r['f35']:.0f} mm) does not belong in {folder}/")
        r["role"] = role
    return errors


def far_zoom_holdout(rows) -> tuple[list[str], list[str], list[str]]:
    """FAR_ZOOM.md §4 hold-out rule (stated before the capture): per detail and zoomed lens, of its photos sorted by
    name the middle one (index n // 2; none if n < 3) -> the test views; of the far/ photos sorted by name the ones at
    n // 3 and 2n // 3 (none if n < 10) -> the far check. Ladder and reference photos are never held out.
    Returns (test views, held-out far photos, warnings)."""
    groups, warn = {}, []
    for r in rows:
        if r["role"] == "zoom":
            groups.setdefault((r["detail"], r["level"]), []).append(r["stem"])
    targets = []
    for (d, lev), stems in sorted(groups.items()):
        stems = sorted(stems)
        if len(stems) >= 3:
            targets.append(stems[len(stems) // 2])
        else:
            warn.append(f"detail {d}, {lev}: only {len(stems)} photos, none held out (needs >= 3)")
    far = sorted(r["stem"] for r in rows if r["role"] == "far")
    if len(far) >= 10:
        far_hold = sorted({far[len(far) // 3], far[(2 * len(far)) // 3]})
    else:
        far_hold = []
        warn.append(f"only {len(far)} photos in far/: no far photo held out (needs >= 10)")
    return targets, far_hold, warn


def far_zoom_subsets(rows, holdout, targets) -> dict:
    """The arms' photo lists of the far + zoom layout: `far` (far/ + ladder photos, not held out), `farzoom` (`far` +
    the zoomed training photos; also `train`), `reference` (pseudo ground truth only), `all` (evaluation model),
    `holdout`, `targets` (held-out zoomed photos = test views), `far_targets` (held-out far photos). The virtual
    subsets `farvzoom` / `farczoom` are added by `add_virtual_zooms`."""
    hold = set(holdout)
    stems = [r["stem"] for r in rows]
    pick = lambda *roles: [r["stem"] for r in rows if r["role"] in roles and r["stem"] not in hold]
    far, zoom = pick("far", "ladder"), pick("zoom")
    return {"all": stems, "far": far, "farzoom": far + zoom, "train": far + zoom,
            "reference": [r["stem"] for r in rows if r["role"] == "reference"],
            "holdout": [s for s in stems if s in hold],
            "targets": [t for t in targets if t in set(stems)],
            "far_targets": [r["stem"] for r in rows if r["stem"] in hold and r["role"] in ("far", "ladder")]}


def prepare_far_zoom(root, out, max_size: int = 1600, max_size_reference=None, holdout=None, targets=None) -> dict:
    """Working copies and photos.json of a far + zoom set (FAR_ZOOM.md §4). The reference photos may get larger
    working copies (`max_size_reference`: a finer pseudo ground truth). Lenses relative to the far/ photos' lens.
    Stops on a photo in the wrong folder, a duplicate name, or a reference detail without zoomed photos."""
    root, out = Path(root), Path(out)
    files = far_zoom_files(root)
    if not any(f == "far" for _, f, _ in files):
        raise SystemExit(f"no photo in {root / 'far'}")
    stems = [p.stem for p, _, _ in files]
    dup = sorted({s for s in stems if stems.count(s) > 1})
    if dup:
        raise SystemExit(f"photos with the same name in several folders: {dup[:10]}")
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for p, folder, detail in files:
        size = int(max_size_reference or max_size) if folder == "reference" else int(max_size)
        r = _working_copy(p, out / "images", size)
        r.update(source=p.relative_to(root).as_posix(), folder=folder, detail=detail)
        r["lens_model"], r["focal_mm"] = exif_lens(p)
        rows.append(r)
    f_dom = dominant_focal([r["f35"] for r in rows if r["folder"] == "far"])
    for r in rows:
        r["zoom"] = r["f35"] / f_dom
        r["lens"] = f"{r['zoom']:.1f}x"
        r["level"] = lens_level(r["zoom"])
        r["zoomed"] = bool(r["zoom"] >= ZOOMED)
    errors = assign_roles(rows)
    if errors:
        raise SystemExit("photos in the wrong folder (EXIF zoom vs folder; FAR_ZOOM.md §4):\n  " + "\n  ".join(errors))
    main_mm = [r["focal_mm"] for r in rows if r["role"] == "far" and r["focal_mm"]]
    main_mm = float(np.median(main_mm)) if main_mm else None
    for r in rows:      # V5: a "5x" photo taken by the main camera (low light) is a digital crop, not the telephoto
        r["main_camera_crop"] = bool(r["role"] == "zoom" and r["zoom"] >= TELE and main_mm and r["focal_mm"]
                                     and abs(r["focal_mm"] / main_mm - 1.0) < 0.1)
    rows.sort(key=lambda r: r["stem"])
    warn = []
    if holdout is None:
        rule_targets, far_hold, warn = far_zoom_holdout(rows)
        holdout = rule_targets + far_hold
        targets = rule_targets if targets is None else list(targets)
    else:
        role = {r["stem"]: r["role"] for r in rows}
        targets = list(targets) if targets is not None else [s for s in holdout if role.get(s) == "zoom"]
    missing = [s for s in list(holdout) + list(targets) if s not in set(stems)]
    if missing:
        raise SystemExit(f"held-out photos {missing} are not in the set")
    bad = [r["stem"] for r in rows if r["stem"] in set(holdout) and r["role"] in ("reference", "ladder")]
    if bad:
        raise SystemExit(f"reference / ladder photos cannot be held out: {bad}")
    details: dict[str, dict[str, list[str]]] = {}
    for r in rows:
        if r["detail"]:
            details.setdefault(r["detail"], {"zoom": [], "ladder": [], "reference": []})[r["role"]].append(r["stem"])
    no_zoom = sorted(d for d, v in details.items() if not v["zoom"])
    if no_zoom:
        raise SystemExit(f"details without zoomed photos (zoom/<detail>/ missing or only 1x): {no_zoom}")
    warn += [f"detail {d}: no reference photos, its geometry cannot be scored" for d, v in details.items()
             if not v["reference"]]
    sub = far_zoom_subsets(rows, holdout, targets)
    if len(sub["farzoom"]) > DA3_VIEWS_WARN:
        warn.append(f"farzoom has {len(sub['farzoom'])} photos: DA3-Large may run out of memory on a T4 "
                    f"(about {DA3_VIEWS_WARN} views; FAR_ZOOM.md §3)")
    crops = [r for r in rows if r["role"] == "zoom" and r["zoom"] >= TELE]
    n_crop = sum(r["main_camera_crop"] for r in crops)
    if crops and n_crop > 0.25 * len(crops):
        warn.append(f"{n_crop} of {len(crops)} tele photos are digital crops of the main camera (V5 fails)")
    meta = {"layout": "farzoom", "source": str(root), "max_size": int(max_size),
            "max_size_reference": int(max_size_reference or max_size), "dominant_f35": f_dom,
            "zoomed_threshold": ZOOMED, "main_focal_mm": main_mm, "subsets": sub, "details": details,
            "warnings": warn, "photos": rows}
    _write_json(out / "photos.json", meta)
    return meta


def plan_lines(meta: dict) -> list[str]:
    """Human-readable summary of the set: lenses, subsets, hold-out."""
    from collections import Counter

    sub = meta["subsets"]
    lenses = Counter(r["lens"] for r in meta["photos"])
    if meta.get("layout") == "farzoom":
        rows = [r for r in meta["photos"] if not r.get("virtual")]
        by_role = Counter((r["role"], r["level"]) for r in rows)
        models = Counter((r["level"], r.get("lens_model") or "?") for r in rows)
        out = [f"{len(rows)} photos from {meta['source']} (far + zoom layout; working copies <= {meta['max_size']} px, "
               f"reference <= {meta['max_size_reference']} px)",
               "roles: " + ", ".join(f"{role} {lev} x {n}" for (role, lev), n in sorted(by_role.items())),
               "EXIF lens models: " + "; ".join(f"{lev}: {m} x {n}" for (lev, m), n in sorted(models.items()))]
        for d, v in sorted(meta["details"].items()):
            lv = Counter(next(r["level"] for r in rows if r["stem"] == s) for s in v["zoom"])
            out.append(f"detail {d}: zoomed " + ", ".join(f"{k} x {n}" for k, n in sorted(lv.items()))
                       + f"; ladder 1x x {len(v['ladder'])}; reference x {len(v['reference'])}")
        crops = [r["stem"] for r in rows if r.get("main_camera_crop")]
        if crops:
            out.append(f"tele photos taken by the main camera (digital crops): {', '.join(crops)}")
        out += [f"test views (held out): {', '.join(sub['targets']) or 'none'}; held-out far photos: "
                f"{', '.join(sub['far_targets']) or 'none'}",
                f"far: {len(sub['far'])} photos; farzoom: {len(sub['farzoom'])}; reference: {len(sub['reference'])}; "
                f"all: {len(sub['all'])}"]
        out += [f"WARNING: {w}" for w in meta.get("warnings", [])]
        return out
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


# Far + zoom layout (FAR_ZOOM.md §5): two controls with the real zoomed photos' cameras, count and framing.
VIRTUAL_KINDS = {
    "v": {"source": "work", "subset": "farvzoom",
          "what": "enlarged far photo (its working copy): no detail the far arm does not already have"},
    "c": {"source": "full", "subset": "farczoom",
          "what": "crop of the far photo's full-resolution original: the detail it has before downscaling"},
}


def add_virtual_zooms(work, sfm_dir, min_coverage: float = 0.98, log=print, kind: str = "v",
                      max_candidates: int = 5) -> dict:
    """A *virtual* zoomed view for every zoomed training photo, from a partner photo's centre: aimed at the point the
    real zoomed photo looks at (its optical axis at the median depth of its sparse points), with the real photo's roll
    and EXIF intrinsics; an exact homography of the partner (pure rotation + focal change). Same framing and count as
    the real zoomed photos, but only the detail the partner carries. Partner: the nearest training photo (SfM centres)
    whose image covers the view (>= min_coverage; nearest `max_candidates` tried).

    * flat layout (ZOOM_DETAIL.md §5c): partners = the wide (0.5x) training photos, each used once; pixels from the
      full-resolution original; images/<stem>_v.png; subset `1xv2x` = `1x` + the views.
    * far + zoom layout (FAR_ZOOM.md §5): partners = the far training photos (the ladder photo of the same spot comes
      first), reused; kind "v" = from the partner's working copy (subset `farvzoom` = `far` + views), kind "c" =
      from its full-resolution original (subset `farczoom`); images/<stem>_<kind>.png.
    Adds the rows and the subset to photos.json (re-run after every `prepare`; idempotent per kind)."""
    from da3.io_utils import read_rgb

    from .colmap_io import load_sfm

    work = Path(work)
    meta = json.loads((work / "photos.json").read_text())
    farzoom = meta.get("layout") == "farzoom"
    if farzoom:
        if kind not in VIRTUAL_KINDS:
            raise SystemExit(f"[virtual] kind must be one of {sorted(VIRTUAL_KINDS)}, got {kind!r}")
        source, subset, base_subset, unique = VIRTUAL_KINDS[kind]["source"], VIRTUAL_KINDS[kind]["subset"], "far", False
    else:
        if kind != "v":
            raise SystemExit("[virtual] the flat layout has only the §5c virtual 2x views (kind v)")
        source, subset, base_subset, unique = "full", "1xv2x", "1x", True
    suffix = f"_{kind}"
    meta["photos"] = [r for r in meta["photos"] if not (r.get("virtual") and r["stem"].endswith(suffix))]
    by = {r["stem"]: r for r in meta["photos"]}
    sub = meta["subsets"]
    m = load_sfm(sfm_dir)
    train = [s for s in sub["train"] if s in m["w2c"]]
    zoomed = [s for s in train if by[s]["zoom"] >= ZOOMED]
    if farzoom:
        partners = [s for s in sub["far"] if s in m["w2c"]]
    else:
        partners = [s for s in train if by[s]["zoom"] <= WIDE]
    if not zoomed or not partners:
        raise SystemExit(f"[virtual] needs zoomed and partner training photos in {sfm_dir}: "
                         f"{len(zoomed)} / {len(partners)}")
    C = {s: -m["w2c"][s][:3, :3].T @ m["w2c"][s][:3, 3] for s in set(train) | set(partners)}
    xyz = np.asarray(m["xyz"], np.float64)
    pairs, rows, used = [], [], set()

    def partner_image(w):
        rw = by[w]
        if source == "work":
            return cv2.cvtColor(cv2.imread(str(work / "images" / f"{w}.png"), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), \
                np.asarray(rw["K"], np.float64)
        H, W = rw["hw_full"]
        src = read_rgb(Path(meta["source"]) / rw["source"])         # EXIF orientation applied, as in `prepare`
        if src.shape[:2] != (H, W):
            raise SystemExit(f"[virtual] {rw['source']}: {src.shape[:2]} != the prepared {H}x{W}")
        return src, np.array([[rw["f_full_px"], 0.0, W / 2.0], [0.0, rw["f_full_px"], H / 2.0], [0.0, 0.0, 1.0]])

    for z in zoomed:
        cands = sorted((s for s in partners if not (unique and s in used)), key=lambda s: np.linalg.norm(C[s] - C[z]))
        if not cands:
            raise SystemExit(f"[virtual] {z}: no partner photo left to pair with")
        Rz, tz = m["w2c"][z][:3, :3], m["w2c"][z][:3, 3]
        seen = np.array([z in tr for tr in m["tracks"]], bool)
        depth = (xyz[seen] @ Rz.T + tz)[:, 2]
        depth = depth[depth > 0]
        if len(depth) < 20:
            raise SystemExit(f"[virtual] {z}: only {len(depth)} sparse points to aim at")
        D = float(np.median(depth))
        target = C[z] + D * Rz[2]                                   # on the optical axis at the median depth
        Kz = np.asarray(by[z]["K"], np.float64)
        tried = []
        for w in cands[:max_candidates]:
            Rv = look_at(C[w], target, Rz[0])
            src, K_src = partner_image(w)
            img, cover, scale = virtual_view(src, K_src, m["w2c"][w][:3, :3], Kz, Rv, by[z]["hw"])
            tried.append(f"{w} {cover:.1%}")
            if cover >= min_coverage:
                break
        else:
            raise SystemExit(f"[virtual] {z}: no partner covers the view (inside: {', '.join(tried)})")
        used.add(w)
        rw = by[w]
        stem = f"{z}{suffix}"
        cv2.imwrite(str(work / "images" / f"{stem}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        base = float(np.linalg.norm(C[w] - C[z]))
        aim = float(np.degrees(np.arccos(np.clip((np.trace(Rv @ Rz.T) - 1) / 2, -1, 1))))
        info = {"zoomed": z, "wide": w, "partner": w, "baseline_rel": base / D, "aim_change_deg": aim,
                "coverage": cover, "upsampling": 1.0 / scale, "partners_tried": len(tried)}
        pairs.append(info)
        row = {**{k: by[z][k] for k in ("hw", "K", "f35", "zoom")}, "stem": stem, "source": rw["source"],
               "hw_full": rw["hw_full"] if source == "full" else rw["hw"], "f_full_px": None,
               "lens": by[z]["lens"] + " virtual", "zoomed": True, "virtual": True, "virtual_of": z, "from": w}
        if farzoom:
            row.update(role="virtual", folder=None, detail=by[z].get("detail"), level=by[z].get("level"),
                       virtual_kind=kind, virtual_source=source)
        rows.append(row)
        log(f"[virtual] {stem}: from {w} ({'working copy' if source == 'work' else 'full resolution'}), centres "
            f"{base / D:.1%} of the depth apart, re-aimed {aim:.1f} deg, {cover:.1%} inside, upsampled "
            f"{1.0 / scale:.2f}x")
    meta["photos"] += rows
    sub[subset] = list(sub[base_subset]) + [r["stem"] for r in rows]
    _write_json(work / "photos.json", meta)
    return {"sfm": str(sfm_dir), "kind": kind, "source": source, "pairs": pairs, f"subset_{subset}": sub[subset]}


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

    @property
    def layout(self) -> str:
        return self.meta.get("layout", "flat")

    def role(self, stem: str) -> str:
        """far / ladder / zoom / reference / virtual (far + zoom layout); "photo" in the flat layout."""
        return self.by_stem[stem].get("role") or ("virtual" if self.by_stem[stem].get("virtual") else "photo")

    def detail(self, stem: str) -> str | None:
        return self.by_stem[stem].get("detail")

    def level(self, stem: str) -> str:
        """0.5x / 1x / 2x / 5x."""
        return self.by_stem[stem].get("level") or lens_level(self.zoom(stem))
