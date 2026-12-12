"""scripts/zoomnest_photos.py (photo reconstructions, no benchmark) and scripts/make_gifs.py: CPU, random-init model."""

import json
import sys
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
from helpers import tiny_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def _photos(folder, n=4, h=120, w=160):
    rng = np.random.default_rng(0)
    base = cv2.resize(rng.integers(0, 255, (30, 40, 3), dtype=np.uint8), (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    paths = []
    for i in range(n):                                   # overlapping crops of one textured "scene"
        img = base[20:20 + h, 10 + 25 * i:10 + 25 * i + w].copy()
        p = folder / f"{i:03d}.png"
        cv2.imwrite(str(p), img)
        paths.append(p)
    z = cv2.resize(base[50:110, 60:140], (w, h), interpolation=cv2.INTER_CUBIC)   # a 2x "zoomed" photo
    p = folder / "zoom.png"
    cv2.imwrite(str(p), z)
    return paths + [p]


def _args(tmp_path):
    return Namespace(res=98, zoom_threshold=1.5, conf_percentile=40.0, edge_rtol=0.05, mesh="none",
                     turntable_crop=None, device="cpu", min_roi_px=14)


def test_exif_zooms_without_exif_are_1x(tmp_path):
    import zoomnest_photos as zp

    paths = _photos(tmp_path)
    zooms, f35, ref, warn = zp.exif_zooms(paths, [(120, 160)] * len(paths))
    assert zooms == [1.0] * len(paths) and ref is None and len(warn) == len(paths) + 1
    zooms, _, ref, _ = zp.exif_zooms(paths, [(120, 160)] * len(paths), reference_f35=26.0)
    assert zooms == [1.0] * len(paths) and ref == 26.0


def test_level2_points_from_meta():
    import zoomnest_photos as zp

    d = np.full((1, 14, 14), 2.0, np.float32)
    w2c = np.eye(4)[None]
    K = np.array([[[20.0, 0, 7], [0, 20.0, 7], [0, 0, 1]]])
    meta = {"l2_depth": d, "l2_conf": np.ones_like(d), "l2_valid": np.ones(d.shape, bool), "l2_ok": np.array([True]),
            "l2_w2c": w2c, "l2_K": K, "l2_image": np.full((1, 14, 14, 3), 7, np.uint8)}
    P, C = zp.level2_points(meta, conf_percentile=0.0, edge_rtol=0.05)
    assert P.shape == (196, 3) and np.allclose(P[:, 2], 2.0) and (C == 7).all()
    meta["l2_ok"] = np.array([False])
    assert len(zp.level2_points(meta, 0.0, 0.05)[0]) == 0
    assert len(zp.level2_points({}, 0.0, 0.05)[0]) == 0


def test_run_model_writes_both_folders_with_the_same_cameras(tmp_path):
    import zoomnest_photos as zp

    from da3.io_utils import read_rgb

    (tmp_path / "photos").mkdir()
    paths = _photos(tmp_path / "photos")
    originals = [read_rgb(p) for p in paths]
    zooms = [1.0] * (len(paths) - 1) + [2.0]
    out = tmp_path / "out" / "da3-small"
    m = tiny_model("da3-small")
    res = zp.run_model(paths, originals, zooms, out, m, "official", "official:da3-small", _args(tmp_path))

    for arm in ("released", "zoomnest"):
        d = out / arm
        for f in ("cameras.json", "points.ply", "summary.json", "blender_import.py", "blender_turntable.py",
                  "transforms.json", "preview.png"):
            assert (d / f).exists(), (arm, f)
        assert len(list((d / "ray").glob("*.npy"))) == len(paths) and (out / f"{arm}.zip").exists()
    assert (out / "zoomnest" / "zoomnest_info.json").exists()
    cr = json.loads((out / "released" / "cameras.json").read_text())["frames"]
    cz = json.loads((out / "zoomnest" / "cameras.json").read_text())["frames"]
    assert [f["file"] for f in cr] == [f["file"] for f in cz]
    for a, b in zip(cr, cz):                              # level 1 = the released pass: the same cameras
        assert np.allclose(a["used"]["w2c"], b["used"]["w2c"], atol=1e-4)
        assert np.allclose(a["used"]["K"], b["used"]["K"], atol=1e-3)
    if res["zoomnest"]["n_level2"] == 0:                  # nothing refined: the same depth as released
        for p in paths:
            a, b = np.load(out / "released" / "depth" / f"{p.stem}.npy"), np.load(out / "zoomnest" / "depth" / f"{p.stem}.npy")
            assert np.allclose(a, b, rtol=1e-4, atol=1e-5)


def test_make_gifs_grid_and_gif(tmp_path):
    import make_gifs as mg

    fr = [np.full((20, 30, 3), v, np.uint8) for v in (0, 100, 200)]
    g = mg.grid({("da3-small", "released"): fr, ("da3-small", "zoomnest"): fr[:2],
                 ("da3-large", "released"): fr}, ["da3-large", "da3-small"], 30)
    assert len(g) == 2 and g[0].shape == (40, 60, 3)
    mg.save_gif(g, tmp_path / "c.gif", 15)
    assert (tmp_path / "c.gif").stat().st_size > 0
    (tmp_path / "m" / "released").mkdir(parents=True)
    for f in ("cameras.json", "blender_import.py"):
        (tmp_path / "m" / "released" / f).write_text("{}")
    assert mg.folders(tmp_path, None) == [tmp_path / "m" / "released"]


def test_level2_images_are_kept_only_on_request_and_give_points(tmp_path):
    """The photo demo's level-2 points, on #5's toy benchmark scene with GT cameras (a random model finds no ROI
    with its own cameras); without keep_level2_images the meta has no images (the benchmark is unchanged)."""
    import zoomnest_photos as zp
    from test_zoomnest import _plan, _write_images

    from da3.enhancements.zoomnest import ZoomNestSpec
    from da3.enhancements.zoomnest.adapter import META_FILE, ZoomNestAPI

    files = _write_images(tmp_path)
    plan = _plan(tmp_path, files)
    m = tiny_model("da3-small")
    metas = {}
    for keep in (False, True):
        api = ZoomNestAPI(m, "cpu", spec=ZoomNestSpec(arm="zoomnest_gtcam", res=98, plan=plan, min_roi_px=14))
        api.keep_level2_images = keep
        api.inference(files, export_dir=str(tmp_path / f"k{keep}"))
        metas[keep] = dict(np.load(tmp_path / f"k{keep}" / "exports" / META_FILE))
    assert int(metas[True]["n_level2"]) > 0 and "l2_image" not in metas[False]
    assert metas[True]["l2_image"].shape[:1] == metas[True]["l2_depth"].shape[:1]
    assert np.array_equal(metas[True]["depth1"], metas[False]["depth1"])
    P, C = zp.level2_points(metas[True], 40.0, 0.05)
    assert len(P) > 0 and np.isfinite(P).all() and C.dtype == np.uint8


def test_official_reference_blender_folder(tmp_path):
    """scripts/official_reference.py --> <out>/blender: the official (e.g. Giant) prediction as an infer.py-style
    folder that blender_import.py / make_gifs.py read (here with a fake official Prediction)."""
    from types import SimpleNamespace

    import make_gifs as mg
    import official_reference as orf

    n, h, w = 3, 28, 42
    yy, xx = np.mgrid[0:h, 0:w]
    depth = np.stack([2.0 + 0.01 * xx + 0.1 * i for i in range(n)]).astype(np.float32)
    K = np.array([[30.0, 0, w / 2], [0, 30.0, h / 2], [0, 0, 1]])
    ext = np.stack([np.c_[np.eye(3), [0.1 * i, 0, 0]] for i in range(n)])
    pred = SimpleNamespace(depth=depth, conf=np.ones_like(depth), extrinsics=ext, intrinsics=np.stack([K] * n),
                           processed_images=np.full((n, h, w, 3), 120, np.uint8))
    paths = []
    for i in range(n):
        p = tmp_path / f"p{i}.jpg"
        cv2.imwrite(str(p), np.full((h, w, 3), 120, np.uint8))
        paths.append(str(p))
    args = Namespace(model="depth-anything/DA3NESTED-GIANT-LARGE-1.1", edge_rtol=0.05, conf_percentile=40.0,
                     mesh="depth", turntable_crop=1.0, process_res=42)
    orf.blender_folder(pred, paths, tmp_path / "out" / "blender", args)
    d = tmp_path / "out" / "blender"
    for f in ("cameras.json", "points.ply", "transforms.json", "blender_import.py", "blender_turntable.py",
              "turntable.json", "mesh.glb", "preview.png"):
        assert (d / f).exists(), f
    assert (tmp_path / "out" / "blender.zip").exists() and (tmp_path / "out" / "make_gifs.py").exists()
    cams = json.loads((d / "cameras.json").read_text())["frames"]
    assert [c["file"] for c in cams] == ["p0.jpg", "p1.jpg", "p2.jpg"]
    assert np.allclose(np.asarray(cams[1]["used"]["w2c"])[:3], ext[1])
    assert mg.folders(tmp_path / "out", "blender") == [d]
