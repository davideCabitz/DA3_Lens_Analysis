"""COLMAP through pycolmap: SfM with the EXIF intrinsics held fixed, dense multi-view stereo, model reading.

* SfM: SIFT, exhaustive matching, incremental mapping. Every photo gets a PINHOLE camera with its EXIF focal length
  (`photos.prepare`); bundle adjustment does not refine intrinsics (#4: COLMAP's free 2x focal length came out
  about 30% too long). The focal lengths are checked against EXIF after mapping (`focal_ratio`).
* Dense (needs a CUDA build: `pip install pycolmap-cuda12`): undistortion (a copy for PINHOLE), PatchMatch stereo with
  geometric consistency, stereo fusion -> fused.ply, Poisson mesh when available.

pycolmap renamed several functions / options across versions; every call here goes through small compatibility
helpers and the outputs are plain JSON / NPZ, so the rest of the code never touches pycolmap objects.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np


def _pycolmap():
    import pycolmap

    return pycolmap


def has_cuda() -> bool:
    try:
        return bool(getattr(_pycolmap(), "has_cuda", False))
    except ImportError:
        return False


def _accepts(fn, name: str) -> bool:
    """Does a pybind11 function take keyword `name`? (pybind11 writes the signature into __doc__.)"""
    doc = getattr(fn, "__doc__", "") or ""
    return f"{name}:" in doc or f"{name}=" in doc


def _call(fn, *args, **kwargs):
    return fn(*args, **{k: v for k, v in kwargs.items() if _accepts(fn, k)})


def _set(obj, **kw) -> list[str]:
    """Set the options this pycolmap version has; returns the names it does not have."""
    missing = []
    for k, v in kw.items():
        if hasattr(obj, k):
            setattr(obj, k, v)
        else:
            missing.append(k)
    return missing


def _link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy(src, dst)


def _cam_from_world(img) -> np.ndarray:
    """World-to-camera (4, 4) of a pycolmap image, across versions."""
    if hasattr(img, "cam_from_world"):
        cfw = img.cam_from_world
        cfw = cfw() if callable(cfw) else cfw
        M = np.asarray(cfw.matrix(), np.float64)[:3, :4]
    else:                                                   # pycolmap < 0.5
        M = np.concatenate([np.asarray(img.rotation_matrix(), np.float64), np.asarray(img.tvec, np.float64)[:, None]], 1)
    out = np.eye(4)
    out[:3, :4] = M
    return out


def _registered_ids(rec) -> list[int]:
    if hasattr(rec, "reg_image_ids"):
        return [int(i) for i in rec.reg_image_ids()]

    def posed(im):
        for k in ("has_pose", "registered"):
            v = getattr(im, k, None)
            if v is not None:
                return bool(v() if callable(v) else v)
        return True

    return [int(i) for i, im in rec.images.items() if posed(im)]


# ----------------------------------------------------------------------------- SfM
def sfm(photoset, stems, out, fix_intrinsics: bool = True, log=print) -> dict:
    """SfM of the photos `stems` of a PhotoSet into `out`: model/ (COLMAP binary), model.json (cameras by stem, focal
    check, the photo folder), points.npz (sparse points + tracks). COLMAP reads the PhotoSet's own image folder (the
    database holds only `stems`), so nothing in `out` points to /tmp: a resumed session only re-runs `prepare`."""
    pycolmap = _pycolmap()
    out = Path(out)
    t0 = time.time()
    img_dir = Path(photoset.file(stems[0])).parent.resolve()
    assert all(Path(photoset.file(s)).parent.resolve() == img_dir for s in stems), "photos in several folders"
    db, sparse = out / "database.db", out / "sparse"
    for p in (sparse, out / "groups", out / "images"):
        if p.exists():
            shutil.rmtree(p)
    if db.exists():
        db.unlink()
    sparse.mkdir(parents=True)
    groups: dict[tuple, list[str]] = {}
    for s in stems:
        K, (h, w) = photoset.K(s), photoset.hw(s)
        key = (w, h, round(K[0, 0], 4), round(K[1, 1], 4), round(K[0, 2], 4), round(K[1, 2], 4))
        groups.setdefault(key, []).append(s)
    # one extraction per intrinsics group: every image its own PINHOLE camera with the EXIF parameters
    for gi, (key, members) in enumerate(groups.items()):
        gdir = out / "groups" / str(gi)
        for s in members:
            _link(photoset.file(s), gdir / f"{s}.png")
        ro = pycolmap.ImageReaderOptions()
        w, h, fx, fy, cx, cy = key
        miss = _set(ro, camera_model="PINHOLE", camera_params=f"{fx},{fy},{cx},{cy}")
        if miss:        # PNGs carry no EXIF: without these options COLMAP would guess (and then fix) a wrong focal
            raise SystemExit(f"this pycolmap's ImageReaderOptions has no {miss}: cannot set the EXIF intrinsics")
        _call(pycolmap.extract_features, str(db), str(gdir), camera_mode=pycolmap.CameraMode.PER_IMAGE,
              camera_model="PINHOLE", reader_options=ro)
    shutil.rmtree(out / "groups", ignore_errors=True)
    pycolmap.match_exhaustive(str(db))
    opts = pycolmap.IncrementalPipelineOptions() if hasattr(pycolmap, "IncrementalPipelineOptions") \
        else pycolmap.IncrementalMapperOptions()
    missing = _set(opts, ba_refine_focal_length=not fix_intrinsics, ba_refine_principal_point=False,
                   ba_refine_extra_params=False)
    if missing:
        log(f"[sfm] this pycolmap has no options {missing}: intrinsics may be refined (checked below)")
    maps = pycolmap.incremental_mapping(str(db), str(img_dir), str(sparse), options=opts)
    if not maps:
        raise SystemExit("COLMAP registered no model")
    rec = max(maps.values(), key=lambda r: len(_registered_ids(r)))
    model_dir = out / "model"
    if model_dir.exists():
        shutil.rmtree(model_dir)
    model_dir.mkdir()
    rec.write(str(model_dir))
    res = summarise(rec, photoset, stems)
    res.update(time_s=round(time.time() - t0, 1), fix_intrinsics=fix_intrinsics, image_dir=str(img_dir),
               pycolmap=getattr(pycolmap, "__version__", "?"), cuda=has_cuda())
    (out / "model.json").write_text(json.dumps(res, indent=1))
    write_points(rec, out / "points.npz")
    ratios = [v for v in res["focal_ratio"].values() if np.isfinite(v)]
    log(f"[sfm] {out.name}: registered {res['registered']} / {res['total']} photos in {res['time_s']:.0f} s; "
        f"COLMAP focal / EXIF focal: {min(ratios):.4f}-{max(ratios):.4f}; {res['points']} sparse points")
    if fix_intrinsics and max(abs(r - 1) for r in ratios) > 1e-3:
        raise SystemExit("[sfm] the focal lengths are not the EXIF ones although they were to be held fixed: "
                         "this pycolmap ignored the camera options (see model.json, focal_ratio)")
    return res


def summarise(rec, photoset, stems) -> dict:
    images = {}
    for iid in _registered_ids(rec):
        im = rec.images[iid]
        stem = Path(im.name).stem
        cam = rec.cameras[im.camera_id]
        K = np.asarray(cam.calibration_matrix(), np.float64)
        images[stem] = {"K": K.tolist(), "w2c": _cam_from_world(im).tolist(), "hw": [int(cam.height), int(cam.width)]}
    ratio = {s: float(np.asarray(images[s]["K"])[0, 0] / photoset.K(s)[0, 0]) for s in images}
    return {"images": images, "registered": len(images), "total": len(stems),
            "unregistered": sorted(set(stems) - set(images)), "focal_ratio": ratio,
            "points": int(len(rec.points3D))}


def write_points(rec, path):
    """Sparse points (xyz, rgb) and their tracks as CSR arrays over image stems."""
    names = {iid: Path(im.name).stem for iid, im in rec.images.items()}
    stems = sorted(set(names.values()))
    index = {s: k for k, s in enumerate(stems)}
    xyz, rgb, ptr, ids = [], [], [0], []
    for _, p in rec.points3D.items():
        xyz.append(np.asarray(p.xyz, np.float64))
        rgb.append(np.asarray(p.color, np.uint8))
        tr = sorted({index[names[int(e.image_id)]] for e in p.track.elements if int(e.image_id) in names})
        ids.extend(tr)
        ptr.append(len(ids))
    np.savez_compressed(path, xyz=np.asarray(xyz, np.float32).reshape(-1, 3), rgb=np.asarray(rgb, np.uint8).reshape(-1, 3),
                        track_ptr=np.asarray(ptr, np.int64), track_ids=np.asarray(ids, np.int32),
                        stems=np.asarray(stems))


def load_sfm(folder) -> dict:
    """model.json + points.npz of `sfm` as numpy: {"w2c": {stem: 4x4}, "K": {stem: 3x3}, "hw", "xyz", "rgb",
    "tracks": [set of stems per point]}."""
    folder = Path(folder)
    m = json.loads((folder / "model.json").read_text())
    z = np.load(folder / "points.npz", allow_pickle=False)
    stems = [str(s) for s in z["stems"]]
    ptr, ids = z["track_ptr"], z["track_ids"]
    tracks = [{stems[i] for i in ids[ptr[k]:ptr[k + 1]]} for k in range(len(ptr) - 1)]
    return {"w2c": {s: np.asarray(v["w2c"], np.float64) for s, v in m["images"].items()},
            "K": {s: np.asarray(v["K"], np.float64) for s, v in m["images"].items()},
            "hw": {s: tuple(v["hw"]) for s, v in m["images"].items()},
            "xyz": z["xyz"].astype(np.float64), "rgb": z["rgb"], "tracks": tracks, "meta": m}


# ----------------------------------------------------------------------------- dense MVS
def write_stereo_config(stereo_dir, refs, sources=None) -> list[str]:
    """Restrict a COLMAP stereo workspace to depth maps of the images `refs` (names as in the workspace, e.g.
    IMG_1.png): stereo/patch-match.cfg lists each with its explicit source images (`sources[name]`, other names) or
    COLMAP's automatic choice ("__auto__, 20"); stereo/fusion.cfg fuses only `refs`. Names not in the workspace's
    images/ folder are dropped (from the sources too). Returns the reference names kept."""
    stereo_dir = Path(stereo_dir)
    have = {p.name for p in (stereo_dir.parent / "images").iterdir()} if (stereo_dir.parent / "images").is_dir() else None
    keep = [r for r in refs if have is None or r in have]
    lines = []
    for r in keep:
        src = [s for s in (sources or {}).get(r, []) if s != r and (have is None or s in have)]
        lines += [r, ", ".join(src) if src else "__auto__, 20"]
    stereo_dir.mkdir(parents=True, exist_ok=True)
    (stereo_dir / "patch-match.cfg").write_text("\n".join(lines) + "\n")
    (stereo_dir / "fusion.cfg").write_text("\n".join(keep) + "\n")
    return keep


def dense(sfm_dir, out, workspace=None, max_image_size: int = -1, poisson: bool = False, images=None,
          only=None, sources=None, log=print) -> dict:
    """PatchMatch stereo + fusion of an `sfm` folder (CUDA build of pycolmap required) -> <out>/fused.ply, dense.json
    (+ a Poisson mesh with `poisson`: CPU, slow on millions of points). The workspace (image copies, depth maps:
    ~1-2 GB) goes to `workspace` (default <out>/mvs) and is deleted at the end. `images`: the photo folder (default:
    the one the SfM read, model.json). `only` (stems): depth maps and fusion of these photos only, each matched
    against `sources[stem]` (stems) or COLMAP's automatic choice (FAR_ZOOM.md §6: the close-range reference photos of
    a detail, matched only with each other, cameras from the evaluation model)."""
    pycolmap = _pycolmap()
    if not has_cuda():
        raise SystemExit("this pycolmap has no CUDA: PatchMatch stereo needs `pip install pycolmap-cuda12`")
    sfm_dir, out = Path(sfm_dir), Path(out)
    images = Path(images or json.loads((sfm_dir / "model.json").read_text())["image_dir"])
    if not images.is_dir():
        raise SystemExit(f"photo folder {images} not found: run `prepare` first (same --work as the SfM)")
    mvs = Path(workspace) if workspace else out / "mvs"
    if mvs.exists():
        shutil.rmtree(mvs)
    mvs.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pycolmap.undistort_images(str(mvs), str(sfm_dir / "model"), str(images))
    refs = None
    if only is not None:
        name = lambda s: f"{s}.png"                         # image names in the model (`sfm` links <stem>.png)
        refs = write_stereo_config(mvs / "stereo", [name(s) for s in only],
                                   {name(s): [name(x) for x in v] for s, v in (sources or {}).items()})
        if not refs:
            raise SystemExit(f"[dense] none of the {len(only)} photos to reconstruct is registered in {sfm_dir}")
        log(f"[dense] {out.name}: depth maps of {len(refs)} / {len(only)} photos only"
            + (", each matched with its own source photos" if sources else ""))
    t_und = time.time()
    po = pycolmap.PatchMatchOptions()
    _set(po, max_image_size=int(max_image_size), geom_consistency=True, gpu_index="0")
    _call(pycolmap.patch_match_stereo, str(mvs), options=po)
    t_pm = time.time()
    fo = pycolmap.StereoFusionOptions()
    fused = out / "fused.ply"
    if fused.is_dir():          # a binary model written there by an older call
        shutil.rmtree(fused)
    elif fused.exists():
        fused.unlink()
    # Recent pycolmap (4.2.1 on Kaggle) writes a binary model into an existing *directory* by default (output_type
    # "bin": the first 13 run failed there, 2026-12-04); "ply" writes the point cloud (+ .vis). Versions without
    # the output_type argument (dropped by _call) write a PLY when the path is not a directory.
    rec = _call(pycolmap.stereo_fusion, str(fused), str(mvs), options=fo, output_type="ply")
    if not (fused.exists() and fused.stat().st_size > 0):    # no PLY written: export the returned fused points
        if rec is None or not hasattr(rec, "export_PLY"):
            raise SystemExit(f"[dense] stereo fusion wrote no {fused} and returned no reconstruction")
        rec.export_PLY(str(fused))
        log(f"[dense] {out.name}: fused points exported from the returned reconstruction")
    fused.with_name(fused.name + ".vis").unlink(missing_ok=True)   # per-point visibility: not used, tens of MB
    t_fu = time.time()
    mesh = None
    if poisson and hasattr(pycolmap, "poisson_meshing"):
        try:
            pycolmap.poisson_meshing(str(fused), str(out / "meshed-poisson.ply"))
            mesh = "meshed-poisson.ply"
        except Exception as e:      # meshing is a convenience for Blender, never needed by the metrics
            log(f"[dense] Poisson meshing failed ({e!r}); the point cloud is still complete")
    shutil.rmtree(mvs, ignore_errors=True)
    P, _ = read_ply_points(fused)
    res = {"sfm_dir": str(sfm_dir), "fused": str(fused), "points": int(len(P)), "mesh": mesh,
           "only": [Path(r).stem for r in refs] if refs is not None else None,
           "max_image_size": int(max_image_size), "time_s": {"undistort": round(t_und - t0, 1),
                                                           "patch_match": round(t_pm - t_und, 1),
                                                           "fusion": round(t_fu - t_pm, 1)}}
    (out / "dense.json").write_text(json.dumps(res, indent=1))
    log(f"[dense] {out.name}: {len(P)} fused points; PatchMatch {res['time_s']['patch_match']:.0f} s, fusion "
        f"{res['time_s']['fusion']:.0f} s")
    return res


def read_ply_points(path) -> tuple[np.ndarray, np.ndarray]:
    """xyz (N, 3) float64 and rgb (N, 3) uint8 of a PLY point cloud (COLMAP fused.ply or ours)."""
    from plyfile import PlyData

    v = PlyData.read(str(path))["vertex"].data
    P = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    names = v.dtype.names
    if all(c in names for c in ("red", "green", "blue")):
        C = np.stack([v["red"], v["green"], v["blue"]], 1).astype(np.uint8)
    else:
        C = np.full((len(P), 3), 200, np.uint8)
    return P, C
