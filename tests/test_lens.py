"""Enhancement #4 (lens-consistent DA3): exact geometry, plans, adapter parity, metrics, records."""

import numpy as np
import pytest

from da3.enhancements.lens import (
    KIND_NORMAL,
    KIND_PORTRAIT,
    KIND_ZOOM,
    AxisAffine,
    LensSpec,
    assign_kinds,
    canonical_resolutions,
    captures_for,
    kappa_from_captures,
    portrait_capture,
    transform_K,
    warp_to,
    zoom_capture,
)
from helpers import tiny_model


def _K(f=500.0, w=640, h=480):
    return np.array([[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]])


def _project(K, X):
    x = X @ K.T
    return x[:, 0] / x[:, 2], x[:, 1] / x[:, 2]


# ----------------------------------------------------------------------------- geometry
def test_affine_compose_and_inverse():
    a = AxisAffine(2.0, 3.0, 0.5, -1.0)
    b = AxisAffine.crop(10, 20).then(AxisAffine.resize((100, 200), (50, 400)))
    c = a.then(b)
    u, v = np.array([1.0, 7.5]), np.array([2.0, -3.0])
    assert np.allclose(c.apply(u, v), b.apply(*a.apply(u, v)))
    assert np.allclose(c.inverse().apply(*c.apply(u, v)), (u, v))
    assert a.then(a.inverse()).is_identity()
    assert np.allclose(c.matrix() @ np.array([1.0, 2.0, 1.0]), [*c.apply(1.0, 2.0), 1.0])


@pytest.mark.parametrize("z", [1.5, 2.0, 3.0])
def test_zoom_capture_intrinsics_are_exact(z):
    rng = np.random.default_rng(0)
    K = _K()
    cap = zoom_capture((480, 640), z)
    X = np.c_[rng.uniform(-0.3, 0.3, (50, 2)), rng.uniform(2.0, 5.0, 50)]
    u, v = _project(K, X)
    uz, vz = cap.affine().apply(u, v)                # where each point lands in the zoomed photo
    Kz = transform_K(K, cap.affine())
    assert np.allclose((uz, vz), _project(Kz, X))
    assert np.isclose(Kz[0, 0] / K[0, 0], cap.zoom, rtol=1e-12) and abs(cap.zoom - z) < 0.01
    assert np.allclose(Kz[:2, 2], [320.0, 240.0])     # exactly centred crop: principal point unchanged
    assert cap.size == (480, 640) and cap.kind == KIND_ZOOM


def test_capture_apply_sizes_and_identity():
    img = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    z = zoom_capture((480, 640), 2.0)
    assert z.box == (160, 120, 320, 240) and z.apply(img).shape == (480, 640, 3)
    p = portrait_capture((480, 640))
    assert p.box == (140, 0, 360, 480) and p.apply(img).shape == (480, 360, 3) and p.kind == KIND_PORTRAIT
    assert np.isclose(p.zoom, 1.0)
    spec = LensSpec(arm="unzoomed", fraction=0.3)
    caps = captures_for(spec, [(480, 640)] * 10)
    assert all(c.is_identity() for c in caps) and caps[0].apply(img) is img


def test_warp_back_places_a_zoomed_view_in_the_centre():
    cap = zoom_capture((480, 640), 2.0)
    export = proc = (378, 504)
    A = AxisAffine.resize(export, (480, 640)).then(cap.affine()).then(AxisAffine.resize((480, 640), proc))
    out = warp_to(np.ones(proc, np.float32), A, export)
    ys, xs = np.nonzero(out)
    assert abs(xs.min() - 504 / 4) <= 1 and abs(xs.max() + 1 - 3 * 504 / 4) <= 1
    assert abs(ys.min() - 378 / 4) <= 1 and abs(ys.max() + 1 - 3 * 378 / 4) <= 1
    # values: a ramp over processed columns comes back at the expected positions (nearest neighbour)
    ramp = np.tile(np.arange(proc[1], dtype=np.float32) + 1.0, (proc[0], 1))
    back = warp_to(ramp, A, export)
    xe = np.arange(export[1])
    expect = np.floor(A.ax * (xe + 0.5) + A.bx) + 1.0          # 1-based processed column under each pixel
    row = back[189]
    valid = row > 0
    assert np.abs(row[valid] - expect[valid]).max() <= 1.0
    # intrinsics: a centred processed camera maps back to a centred export camera with focal / zoom
    Kp = np.array([[400.0, 0.0, 252.0], [0.0, 400.0, 189.0], [0.0, 0.0, 1.0]])
    Ke = transform_K(Kp, A.inverse())
    assert np.allclose(Ke[:2, 2], [252.0, 189.0]) and np.isclose(Ke[0, 0], 400.0 / A.ax) and np.isclose(A.ax, 2.0)


def test_warp_identity_returns_the_map_and_content_mask_zeroes_padding():
    m = np.random.default_rng(1).random((7, 9)).astype(np.float32)
    assert warp_to(m, AxisAffine(), (7, 9)) is m
    content = np.zeros((7, 9), np.float32)
    content[2:5, 3:6] = 1
    out = warp_to(m, AxisAffine(), (7, 9), content=content)
    assert np.array_equal(out[2:5, 3:6], m[2:5, 3:6]) and out.sum() == pytest.approx(m[2:5, 3:6].sum())


# ----------------------------------------------------------------------------- plans
def test_assign_kinds():
    k = assign_kinds(10, 0.3)
    assert k[0] == KIND_NORMAL and list(np.flatnonzero(k == KIND_ZOOM)) == [1, 5, 9]
    assert (assign_kinds(10, 0.0) == KIND_NORMAL).all() and (assign_kinds(1, 0.5) == KIND_NORMAL).all()
    kp = assign_kinds(10, 0.3, portrait=0.2)
    assert (kp == KIND_PORTRAIT).sum() == 2 and kp[0] == KIND_NORMAL and not ((kp == KIND_ZOOM) & (kp == KIND_PORTRAIT)).any()


def test_canonical_resolutions():
    assert canonical_resolutions([1, 1, 1], 504) == [504, 504, 504]
    assert canonical_resolutions([1, 2, 1, 2, 1], 504) == [504, 252, 504, 252, 504]
    assert canonical_resolutions([1, 1.1, 0.95, 2.0], 504, deadband=0.15) == [504, 504, 504, 252]
    assert canonical_resolutions([1, 1, 1, 0.5], 504, max_res=900)[3] == 900     # wide view, clipped
    assert canonical_resolutions([1, 3.0, 1], 504, min_res=200)[1] == 200
    with pytest.raises(ValueError):
        canonical_resolutions([1, -1], 504)


def test_oracle_kappa_follows_the_zoom():
    caps = captures_for(LensSpec(arm="canon_oracle", zoom=2.0, fraction=0.3), [(480, 640)] * 10)
    k = kappa_from_captures(caps)
    zi = [i for i, c in enumerate(caps) if c.kind == KIND_ZOOM]
    assert np.allclose(k[zi] / k[0], 2.0)
    assert canonical_resolutions(k, 504) == [252 if i in zi else 504 for i in range(10)]


def test_spec_parse_names_roundtrip():
    s = LensSpec.parse("arm=canon_self,zoom=2,fraction=0.3")
    assert s.arm == "canon_self" and s.protocol_id == "z2_f30" and s.protocol_input == "lens:zoom=2,fraction=0.3"
    assert LensSpec.parse("zoom=1.5,fraction=0.3").protocol_id == "z1p5_f30"
    assert LensSpec.parse(s.to_text()) == s
    for bad in ("arm=nope", "zoom=1", "fraction=1.2", "foo=1"):
        with pytest.raises(ValueError):
            LensSpec.parse(bad)


# ----------------------------------------------------------------------------- adapter
def _write_images(folder, n=5, h=120, w=160):
    import cv2

    rng = np.random.default_rng(0)
    files = []
    for i in range(n):
        p = folder / f"{i:03d}.png"
        cv2.imwrite(str(p), rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
        files.append(str(p))
    return files


@pytest.mark.parametrize("arm", ["unzoomed", "native", "canon_oracle", "canonpad_oracle", "canon_self", "nest_oracle",
                                 "nestlow_oracle"])
def test_no_zoomed_view_is_bit_identical_to_the_original_adapter(tmp_path, arm):
    from da3.enhancements.lens.adapter import LensAPI
    from da3.eval.bench_adapter import OursAsOfficialAPI

    files = _write_images(tmp_path)
    m = tiny_model("da3-small")
    ref = OursAsOfficialAPI(m, "cpu", process_res=98).predict(files)
    # canon_self: a random model's focal lengths differ wildly between views; a wide dead band
    # isolates the no-op path (the released model is checked on the GPU by lens_eval.py parity)
    spec = LensSpec(arm=arm, fraction=0.0, res=98, deadband=float("inf") if arm == "canon_self" else 0.15)
    pred = LensAPI(m, "cpu", spec=spec).predict(files)
    for k in ("depth", "conf", "extrinsics", "intrinsics"):
        assert np.array_equal(ref[k], pred[k]), k


def test_zoomed_views_export_and_meta(tmp_path):
    from da3.enhancements.lens.adapter import META_FILE, LensAPI

    files = _write_images(tmp_path, n=6)
    m = tiny_model("da3-small")
    for arm in ("native", "canon_oracle", "canonpad_oracle"):
        api = LensAPI(m, "cpu", spec=LensSpec(arm=arm, zoom=2.0, fraction=0.5, res=98, min_res=28))
        exp = tmp_path / f"exp_{arm}"
        pred = api.inference(files, export_dir=str(exp))
        assert pred["depth"].shape == (6, 70, 98) and pred["conf"].shape == (6, 70, 98)
        meta = np.load(exp / "exports" / META_FILE)
        z = meta["kinds"] == KIND_ZOOM
        assert z.sum() == 3 and not z[0]
        d = pred["depth"]
        assert np.all(d[z][:, :8] == 0) and np.all(d[z][:, :, :12] == 0)     # outside the central crop
        assert np.all(d[z][:, 30:40, 40:58] > 0) and np.all(d[~z] > 0)
        assert np.allclose(pred["intrinsics"][:, 0, 2], 49.0) and np.allclose(pred["intrinsics"][:, 1, 2], 35.0)
        hw = meta["view_hw"]
        if arm == "canon_oracle":
            assert np.all(hw[z].prod(1) < hw[~z].prod(1).min())             # zoomed views on a smaller grid
        else:
            assert len({tuple(h) for h in hw}) == 1                          # one grid for every view
        assert (exp / "exports" / "mini_npz" / "results.npz").exists()
    assert api.summary()["scenes"] == 1


def test_padded_arm_with_zoomed_majority_shrinks_into_the_canvas(tmp_path):
    """Plan v2 runs the padded arm on z2_f70: the widest view is the reference, so nothing has to grow."""
    from da3.enhancements.lens.adapter import META_FILE, LensAPI

    files = _write_images(tmp_path, n=6)
    api = LensAPI(tiny_model("da3-small"), "cpu", spec=LensSpec(arm="canonpad_oracle", zoom=2.0, fraction=0.7, res=98, min_res=28))
    exp = tmp_path / "exp"
    pred = api.inference(files, export_dir=str(exp))
    meta = np.load(exp / "exports" / META_FILE)
    z = meta["kinds"] == KIND_ZOOM
    assert z.sum() == 4 and pred["depth"].shape == (6, 70, 98)
    assert np.all(meta["res"][~z] == 98) and np.all(meta["res"][z] == 49)          # normal views define the canvas


def test_fit_scale_shift_recovers_scale_and_shift_with_outliers():
    from da3.enhancements.lens import apply_scale_shift, fit_scale_shift

    rng = np.random.default_rng(0)
    src = rng.uniform(0.5, 3.0, (60, 80)).astype(np.float32)
    outlier = rng.random(src.shape) < 0.2                                              # 20% far-off pixels
    ref = np.where(outlier, rng.uniform(20.0, 30.0, src.shape), 1.9 * src.astype(np.float64) + 0.3)
    valid = np.ones_like(src, bool)
    valid[:, :5] = False
    fit = fit_scale_shift(src, ref, valid=valid)
    assert fit["mode"] == "scale_shift" and abs(fit["a"] - 1.9) < 1e-3 and abs(fit["b"] - 0.3) < 1e-3
    assert 0.7 < fit["inliers"] <= 1.0
    out = apply_scale_shift(np.where(valid, src, 0.0), fit)
    assert np.all(out[:, :5] == 0) and np.allclose(out[:, 5:], 1.9 * src[:, 5:] + 0.3, rtol=1e-4)
    assert fit_scale_shift(src[:2, :2], ref[:2, :2])["mode"] == "too_few"


def test_nested_detail_arm_keeps_padded_cameras_and_exports_more_pixels(tmp_path):
    from da3.enhancements.lens.adapter import META_FILE, LensAPI

    files = _write_images(tmp_path, n=6)
    m = tiny_model("da3-small")
    pad = LensAPI(m, "cpu", spec=LensSpec(arm="canonpad_oracle", zoom=2.0, fraction=0.5, res=98, min_res=28)).predict(files)
    api = LensAPI(m, "cpu", spec=LensSpec(arm="nest_oracle", zoom=2.0, fraction=0.5, res=98, min_res=28))
    exp = tmp_path / "exp"
    pred = api.inference(files, export_dir=str(exp))
    meta = np.load(exp / "exports" / META_FILE)
    z = meta["kinds"] == KIND_ZOOM
    assert np.array_equal(pred["extrinsics"], pad["extrinsics"])                  # cameras: the padded pass's
    h, w = pred["depth"].shape[1:]
    assert max(h, w) > 98 and max(h, w) <= 160 + 14                               # res x zoom, capped at the original
    assert int(meta["passes"]) == 2 and np.isfinite(meta["detail_a"][z]).all() and np.isnan(meta["detail_a"][~z]).all()
    d = pred["depth"]
    assert np.all(d[z][:, : h // 8] == 0) and np.all(d[z][:, :, : w // 8] == 0)  # zoomed views: only their crop
    assert np.all(d[z][:, 3 * h // 8: 5 * h // 8, 3 * w // 8: 5 * w // 8] > 0) and np.all(d[~z] > 0)
    # intrinsics follow the export size: the same cameras as the padded arm, rescaled
    sx = w / pad["depth"].shape[2]
    assert np.allclose(pred["intrinsics"][:, 0, 0], pad["intrinsics"][:, 0, 0] * sx, rtol=0.03)


def test_lowres_copy_keeps_the_size_and_drops_the_fine_detail():
    import cv2

    from da3.enhancements.lens.inference import lowres_copy
    from da3.io_utils import preprocess_like_official

    photo = np.random.default_rng(0).integers(0, 255, (120, 160, 3), dtype=np.uint8)
    low = lowres_copy(photo, 56)
    assert low.shape == photo.shape and low.dtype == np.uint8
    expected = cv2.resize(preprocess_like_official(photo, 56), (160, 120), interpolation=cv2.INTER_CUBIC)
    assert np.array_equal(low, expected)                                            # exactly the padded pass's pixels
    hf = lambda im: np.abs(np.diff(im.astype(np.float64), axis=1)).mean()
    assert hf(low) < 0.5 * hf(photo)                                                # fine detail gone


def test_detail_control_arm_differs_from_d1_only_in_the_zoomed_views(tmp_path):
    """Plan v3: nestlow_oracle = nest_oracle with the zoomed views' detail input reduced to the padded pixels."""
    from da3.enhancements.lens.adapter import LensAPI
    from da3.io_utils import read_rgb

    files = _write_images(tmp_path, n=6)
    originals = [read_rgb(f) for f in files]
    m = tiny_model("da3-small")
    kw = dict(zoom=2.0, fraction=0.5, res=98, min_res=28)
    pad = LensAPI(m, "cpu", spec=LensSpec(arm="canonpad_oracle", **kw)).run(originals)
    nest = LensAPI(m, "cpu", spec=LensSpec(arm="nest_oracle", **kw)).run(originals)
    low = LensAPI(m, "cpu", spec=LensSpec(arm="nestlow_oracle", **kw)).run(originals)
    z = low["meta"]["kinds"] == KIND_ZOOM
    assert z.sum() == 3
    assert np.array_equal(low["pred"]["extrinsics"], pad["pred"]["extrinsics"])            # the padded cameras
    assert np.array_equal(low["pred"]["intrinsics"], nest["pred"]["intrinsics"])           # same export as D1
    assert low["pred"]["depth"].shape == nest["pred"]["depth"].shape
    assert np.array_equal(low["pred"]["depth"][~z], nest["pred"]["depth"][~z])             # normal views unchanged
    assert not np.array_equal(low["pred"]["depth"][z], nest["pred"]["depth"][z])           # other detail input
    assert low["meta"]["tokens"] == nest["meta"]["tokens"] and low["meta"]["passes"] == 2  # same tokens
    assert np.isfinite(low["meta"]["detail_a"][z]).all()


def test_nest_into_aligns_the_detail_depth_and_keeps_the_base_cameras():
    """Photo demo D1: base (P1) gives cameras and scale; detail views take the finer depth, rescaled."""
    from da3.enhancements.lens import nest_into

    blocks = 3.0 + np.random.default_rng(0).uniform(0.0, 2.0, (20, 30))
    fine = np.kron(blocks, np.ones((2, 2))).astype(np.float32)                     # 2x2 blocks: exact nearest resample
    coarse = blocks.astype(np.float32)                                              # base: half resolution
    K_b = np.array([[30.0, 0.0, 15.0], [0.0, 30.0, 10.0], [0.0, 0.0, 1.0]])
    w2c = np.tile(np.eye(4)[:3], (2, 1, 1))
    base = {"depth": [coarse, coarse], "conf": [np.ones_like(coarse)] * 2, "ray": None, "w2c": w2c,
            "K": np.stack([K_b, K_b]), "hw": [(20, 30), (20, 30)], "time_s": 1.0, "mixed": False}
    detail = {"depth": [(fine - 0.4) / 1.7, (fine - 0.4) / 1.7], "conf": [2 * np.ones_like(fine)] * 2,
              "hw": [(40, 60), (40, 60)], "time_s": 2.0}
    out, fits = nest_into(base, detail, [1])
    assert set(fits) == {1} and abs(fits[1]["a"] - 1.7) < 1e-3 and abs(fits[1]["b"] - 0.4) < 1e-3
    assert out["depth"][1].shape == (40, 60) and np.allclose(out["depth"][1], fine, rtol=1e-4)
    assert np.all(out["conf"][1] == 2.0)                                            # the detail pass's confidence
    assert out["depth"][0] is coarse and out["hw"] == [(20, 30), (40, 60)]          # view 0 untouched
    assert np.allclose(out["K"][1], [[60.0, 0.0, 30.0], [0.0, 60.0, 20.0], [0.0, 0.0, 1.0]])
    assert np.allclose(out["K"][0], K_b) and out["w2c"] is w2c and out["time_s"] == 3.0
    assert base["hw"] == [(20, 30), (20, 30)] and base["depth"][1] is coarse      # inputs not modified


def test_upward_only_plan_enlarges_wide_photos_and_never_shrinks_zoomed_ones():
    """lens_up on the fountain's lenses: 14 / 24 / 48 mm with the 24 mm photos as the reference."""
    from da3.enhancements.lens import upward_only

    kappa = np.array([14.0, 24.0, 24.0, 48.0, 24.0]) / 43.27                       # f35 / diagonal, up to a constant
    plan = canonical_resolutions(kappa, 504, "median", 0.15, 112, 1008)
    assert plan == [864, 504, 504, 252, 504]                                        # P1 as the demo ran it
    assert upward_only(plan, 504) == [864, 504, 504, 504, 504]                       # 2x photo stays at 504
    assert upward_only([504, 504], 504) == [504, 504]                                # single lens: released / orient


def test_exif_consistent_intrinsics_fix_the_focal_the_head_gets_wrong():
    """Fountain-like: P1 views at 864 / 504 / 252 px; the head gives every view the 1x field of view."""
    from da3.enhancements.lens import exif_consistent_intrinsics

    hws = [(864, 648), (504, 378), (504, 378), (252, 189)]                         # 0.5x, 1x, 1x, 2x (portrait)
    kappa = np.array([14.0, 24.0, 24.0, 48.0]) / 43.27
    fov = 0.80                                                                       # head: f / L = 0.80 for all
    K = np.stack([np.array([[fov * max(hw), 0.0, hw[1] / 2], [0.0, 1.02 * fov * max(hw), hw[0] / 2], [0, 0, 1.0]])
                  for hw in hws])
    K[2, 0, 0] *= 1.10                                                               # one 1x view slightly off
    K_new, s = exif_consistent_intrinsics(K, hws, kappa, ref_views=[1, 2])
    f_over_L = np.array([0.5 * (k[0, 0] + k[1, 1]) / max(hw) for k, hw in zip(K_new, hws)])
    assert np.allclose(f_over_L / kappa, s)                                          # every view follows EXIF
    assert np.isclose(f_over_L[3] / f_over_L[1], 2.0) and np.isclose(f_over_L[0] / f_over_L[1], 14 / 24)
    assert np.isclose(s, np.median([0.5 * (K[i, 0, 0] + K[i, 1, 1]) / 504 / kappa[i] for i in (1, 2)]))
    assert np.allclose(K_new[:, :, 2], K[:, :, 2])                                   # principal points kept
    assert np.allclose(K_new[:, 1, 1] / K_new[:, 0, 0], K[:, 1, 1] / K[:, 0, 0])     # fx / fy ratio kept
    with pytest.raises(ValueError):
        exif_consistent_intrinsics(K, hws, kappa, ref_views=[])


def test_find_image_folder_descends_into_the_upload_folder_and_explains_failures(tmp_path):
    from da3.io_utils import find_image_folder

    up = tmp_path / "dataset" / "FountainZoom"                                     # Kaggle: upload one level down
    up.mkdir(parents=True)
    for i in range(3):
        (up / f"IMG_{i}.JPG").write_bytes(b"x")
    (tmp_path / "dataset" / "__MACOSX").mkdir()
    (tmp_path / "dataset" / "__MACOSX" / "._IMG_0.JPG").write_bytes(b"x")
    (tmp_path / "dataset" / "__MACOSX" / "._IMG_1.JPG").write_bytes(b"x")
    assert find_image_folder(tmp_path / "dataset") == up
    assert find_image_folder(up) == up
    heic = tmp_path / "heic"
    heic.mkdir()
    for i in range(3):
        (heic / f"IMG_{i}.HEIC").write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match="HEIC"):
        find_image_folder(heic)
    two = tmp_path / "two"
    for sub in ("a", "b"):
        (two / sub).mkdir(parents=True)
        for i in range(2):
            (two / sub / f"{i}.jpg").write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match="several folders"):
        find_image_folder(two)
    with pytest.raises(FileNotFoundError, match="not found"):
        find_image_folder(tmp_path / "missing")


def test_plan_v3_gates_separate_pixels_from_tokens():
    import importlib.util
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("lens_eval", repo / "scripts" / "lens_eval.py")
    le = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(le)
    plan = le.load_plan(repo / "configs" / "lens_analysis_v3.yaml")
    rng = np.random.default_rng(0)

    def tabs(nest_grad):
        t = {a: {} for a in ("canonpad_oracle", "nest_oracle", "nestlow_oracle")}
        for s in range(30):
            k, e = ("hiroom", f"s{s}"), rng.normal(0, 1e-4)
            auc = float(rng.uniform(40, 80))
            for a, g in (("canonpad_oracle", 0.0050), ("nestlow_oracle", 0.0036), ("nest_oracle", nest_grad)):
                t[a][k] = {"detail_grad_zoom": g + e, "detail_abs_rel_zoom": 0.06 + e, "auc30": auc, "detail_real": True}
        return t

    g = le.plan_v3_gates("z2_f30", tabs(0.0024), plan)
    c1 = next(v for n, v in g.items() if n.startswith("C1"))
    assert c1["result"] == "PASS"
    assert next(v for n, v in g.items() if n.startswith("C2"))["result"] == "PASS"
    assert next(v for n, v in g.items() if n.startswith("C3"))["result"] == "PASS"
    share = next(v for n, v in g.items() if "share" in n)["value"]
    assert share.startswith("0.4")                                                   # (0.0036-0.0024)/(0.0050-0.0024)
    assert le.plan_v3_decisions({"da3-small|z2_f30": {"gates": g}}, plan)["da3-small"] == {
        "real zoom pixels add detail (C1 and C2 PASS, C3 holds)": "PASS"}
    g0 = le.plan_v3_gates("z2_f30", tabs(0.0036), plan)                              # pixels add nothing
    assert next(v for n, v in g0.items() if n.startswith("C1"))["result"] in ("FAIL", "INCONCLUSIVE")
    assert le.plan_v3_gates("z3_f30", tabs(0.0024), plan) == {}                      # not a v3 protocol


def test_detail_metrics_are_scale_free_and_see_lost_detail():
    import cv2

    from da3.enhancements.lens.metrics import detail_metrics

    yy, xx = np.mgrid[0:120, 0:160]
    gt = (2.0 + 0.5 * np.sin(xx / 3.0) * np.cos(yy / 4.0)).astype(np.float32)      # fine structure
    same = detail_metrics(3.0 * gt, gt)
    assert same["abs_rel"] < 1e-6 and same["grad"] < 1e-6 and same["n"] > 1000
    coarse = cv2.resize(cv2.resize(gt, (40, 30), interpolation=cv2.INTER_AREA), (160, 120), interpolation=cv2.INTER_NEAREST)
    lost = detail_metrics(coarse, gt)
    assert lost["grad"] > 10 * max(same["grad"], 1e-6) and lost["abs_rel"] > 0
    fp = np.zeros_like(gt, bool)
    fp[40:80, 50:110] = True
    assert detail_metrics(3.0 * gt, gt, footprint=fp)["n"] <= fp.sum()


def test_spec_export_res_roundtrip():
    s = LensSpec.parse("arm=nest_oracle,zoom=3,fraction=0.3,export_res=1200")
    assert s.export_res == 1200 and LensSpec.parse(s.to_text()) == s and s.protocol_id == "z3_f30"
    with pytest.raises(ValueError):
        LensSpec.parse("arm=nest_oracle,export_res=-1")


def test_posed_mode_is_rejected(tmp_path):
    from da3.enhancements.lens.adapter import LensAPI

    files = _write_images(tmp_path, n=3)
    with pytest.raises(NotImplementedError):
        LensAPI(tiny_model("da3-small"), "cpu", spec=LensSpec(res=98)).predict(files, np.zeros((3, 3, 4)), np.zeros((3, 3, 3)))


# ----------------------------------------------------------------------------- metrics
def _cams(n=6, seed=0):
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(seed)
    w2c = np.zeros((n, 3, 4))
    for i in range(n):
        R = Rotation.from_euler("y", rng.uniform(-20, 20), degrees=True).as_matrix()
        C = np.array([rng.uniform(-1, 1), 0.0, -4.0 + rng.uniform(-0.5, 0.5)])
        w2c[i, :, :3] = R
        w2c[i, :, 3] = -R @ C
    return w2c


def test_scene_view_metrics_scale_ratio_and_focal():
    from da3.enhancements.lens.metrics import scene_view_metrics

    n, hw = 6, (30, 40)
    w2c = _cams(n)
    K = np.stack([_K(50.0, 40, 30)] * n)
    gt = [np.full(hw, 3.0, np.float32) for _ in range(n)]
    kinds = np.array([0, 1, 0, 1, 0, 0])
    depth = np.stack([g / (1.6 if k == 1 else 1.0) for g, k in zip(gt, kinds)])   # zoomed views 1.6x too close
    meta = {"kinds": kinds, "export_hw": np.array(hw), "orig_hw": np.array([hw] * n), "zoom": np.where(kinds == 1, 2.0, 1.0),
            "z_est": np.where(kinds == 1, 1.8, 1.0)}
    row = scene_view_metrics({"depth": depth, "extrinsics": w2c, "intrinsics": K}, w2c, K, meta, gt)
    assert row["scale_ratio"] == pytest.approx(1.6)
    assert row["auc"]["all"]["auc30"] == pytest.approx(1.0) and row["auc"]["cross"]["pairs"] == 8
    assert row["focal_ratio_zoom"] == pytest.approx(1.0) and row["z_err_zoom"] == pytest.approx(0.1)


def test_reprojection_consistency():
    from da3.enhancements.lens.metrics import reprojection_consistency

    # two cameras looking at a fronto-parallel plane z = 5 (world), shifted sideways
    K = _K(40.0, 40, 30)
    w2c = np.zeros((2, 3, 4))
    w2c[:, :, :3] = np.eye(3)
    w2c[1, 0, 3] = -0.2
    depth = [np.full((30, 40), 5.0), np.full((30, 40), 5.0)]
    good = reprojection_consistency(depth, np.stack([K, K]), w2c, stride=2)
    assert good["median_pct"] < 1e-6 and good["within_1pct"] == pytest.approx(1.0)
    bad = reprojection_consistency([depth[0], depth[1] * 1.1], np.stack([K, K]), w2c, stride=2)
    assert bad["median_pct"] == pytest.approx(100 * np.log(1.1), rel=1e-3)


# ----------------------------------------------------------------------------- records, exporters
def test_lens_records_form_their_own_protocol_group():
    from da3.compare import make_record, protocol, protocol_key

    base = make_record(enhancement="baseline", variant="head", tag="a", setting="official", weights="official:da3-small",
                       protocol=protocol(["hiroom"], "all", 100, ["pose"], "first"))
    lens = make_record(enhancement="baseline", variant="head", tag="b", setting="official", weights="official:da3-small",
                       protocol=protocol(["hiroom"], "all", 100, ["pose"], "first", input="lens:zoom=2,fraction=0.3"))
    assert "input" not in base["protocol"] and protocol_key(base) != protocol_key(lens)
    assert protocol_key(base)[-1] is None


def test_depth_mesh_accepts_views_of_different_sizes():
    from da3.export import depth_mesh

    rng = np.random.default_rng(0)
    pts = []
    for h, w in ((6, 8), (8, 6)):
        xx, yy = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
        pts.append(np.dstack([0.01 * xx, 0.01 * yy, np.full((h, w), 5.0)]))
    rgb = [rng.integers(0, 255, p.shape, dtype=np.uint8) for p in pts]
    conf = [np.ones(p.shape[:2]) for p in pts]
    v, f, c = depth_mesh(pts, rgb, conf, 40.0, step=1)
    assert len(v) == 6 * 8 * 2 and len(f) > 0
    vs, fs, cs = depth_mesh(np.stack([pts[0], pts[0]]), np.stack([rgb[0], rgb[0]]), np.stack([conf[0]] * 2), 40.0, step=1)
    v2, f2, c2 = depth_mesh([pts[0], pts[0]], [rgb[0], rgb[0]], [conf[0]] * 2, 40.0, step=1)
    assert np.array_equal(vs, v2) and np.array_equal(fs, f2)
