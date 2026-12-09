"""Enhancement #6 (poisson_zoom): screened Poisson solver, gradient-domain frame fusion, virtual-zoom control,
adapter no-op, gate P0 logic."""

import json

import numpy as np
import pytest

from da3.enhancements.poisson_zoom import (
    ARMS,
    PoissonZoomSpec,
    fuse_frame,
    guidance,
    poisson_depth_at,
    screened_poisson,
    virtual_photo,
)
from da3.enhancements.zoomnest import fixed_focal_view, frame_depth, roi_from_zoomed, unproject, zoom_w2c
from da3.enhancements.zoomnest.geometry import pixel_grid
from helpers import tiny_model
from test_zoomnest import _K, _plan, _plane_depth, _plane_scene, _w2c, _write_images


def _bump(h, w, cx, cy, s=6.0, a=0.3):
    yy, xx = np.mgrid[0:h, 0:w]
    return a * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))


def _grads(f):
    return f[:, 1:] - f[:, :-1], f[1:, :] - f[:-1, :]


def _disk(h, w, cx, cy, r):
    yy, xx = np.mgrid[0:h, 0:w]
    return (xx - cx) ** 2 + (yy - cy) ** 2 < r * r


# ----------------------------------------------------------------------------- spec
def test_spec_roundtrip_and_arms():
    s = PoissonZoomSpec.parse("arm=pz_gtcam_virtual,plan=/x/plan.json,lam=0.1")
    assert s.virtual and s.base_arm == "zoomnest_gtcam" and s.lam == 0.1
    assert PoissonZoomSpec.parse(s.to_text()) == s
    assert PoissonZoomSpec(arm="pz").base_arm == "zoomnest" and not PoissonZoomSpec(arm="pz").virtual
    assert PoissonZoomSpec().to_text() == "arm=pz_gtcam"
    for bad in ("arm=nope", "nope=1", "cameras=other", "export=other", "lam=-1"):
        with pytest.raises(ValueError):
            PoissonZoomSpec.parse(bad)


# ----------------------------------------------------------------------------- solver
@pytest.mark.parametrize("lam", [0.0, 0.01, 0.1])
def test_outside_omega_is_bit_identical_and_the_boundary_is_clamped(lam):
    """D = D_wide exactly outside Omega (the Dirichlet values the solve is clamped to), whatever the guidance."""
    rng = np.random.default_rng(0)
    h, w = 40, 50
    wide = 3.0 + rng.random((h, w))
    om = _disk(h, w, 25, 20, 12)
    gx, gy = rng.normal(size=(h, w - 1)), rng.normal(size=(h - 1, w))
    x, info = screened_poisson(wide, gx, gy, om, lam=lam)
    assert np.array_equal(x[~om], wide[~om]) and info["n"] == om.sum() and info["residual"] < 1e-8
    ring = ~om & (np.roll(om, 1, 0) | np.roll(om, -1, 0) | np.roll(om, 1, 1) | np.roll(om, -1, 1))
    assert np.array_equal(x[ring], wide[ring])            # the boundary pixels themselves keep D_wide


@pytest.mark.parametrize("lam", [0.0, 0.01, 0.1])
def test_guidance_equal_to_the_wide_gradients_returns_the_wide_depth(lam):
    rng = np.random.default_rng(1)
    wide = 2.0 + rng.random((30, 36))
    om = _disk(30, 36, 18, 15, 10)
    x, _ = screened_poisson(wide, *_grads(wide), om, lam=lam)
    assert np.allclose(x, wide, atol=1e-10)


def test_lambda_zero_recovers_the_detail_from_its_gradients_alone():
    """Synthetic gradient recovery: the wide depth lacks a bump, the guidance carries only the bump's gradients
    (plus an offset and scale error on the absolute values, which gradients do not see): lambda = 0 restores it."""
    h, w = 48, 48
    base = 4.0 + 0.01 * np.mgrid[0:h, 0:w][1]
    truth = base + _bump(h, w, 24, 24)
    om = _disk(h, w, 24, 24, 20)                         # the bump is ~0 at the disk border (exp(-5.6) * 0.3)
    zoom = truth + 0.7                                   # a level-2 depth with the wrong offset
    x, _ = screened_poisson(base, *_grads(zoom), om, lam=0.0)
    assert np.abs(x - truth)[om].max() < 2e-3
    assert np.abs(base - truth)[om].max() > 0.25         # the wide depth missed it


def test_lambda_pulls_towards_the_wide_depth_and_large_lambda_keeps_it():
    h, w = 40, 40
    base = np.full((h, w), 5.0)
    om = _disk(h, w, 20, 20, 15)
    gz = _grads(base + _bump(h, w, 20, 20))
    err = []
    for lam in (0.0, 0.01, 0.1, 1e6):
        x, _ = screened_poisson(base, *gz, om, lam=lam)
        err.append(np.abs(x - base)[om].max())
    assert err[0] > err[1] > err[2] > err[3] and err[3] < 1e-5


def test_cg_matches_the_direct_solve():
    rng = np.random.default_rng(2)
    wide = 3.0 + rng.random((40, 40))
    om = _disk(40, 40, 20, 20, 15)
    g = _grads(wide + _bump(40, 40, 20, 20))
    a, ia = screened_poisson(wide, *g, om, lam=0.01, direct_max=10 ** 9)
    b, ib = screened_poisson(wide, *g, om, lam=0.01, direct_max=0)
    assert ia["method"] == "direct" and ib["method"] == "cg" and ib["converged"]
    assert np.allclose(a, b, atol=1e-7)


def test_omega_on_the_outer_ring_and_nonfinite_fixed_values():
    wide = np.full((10, 10), 2.0)
    om = np.zeros((10, 10), bool)
    om[0, 3] = True
    with pytest.raises(ValueError):
        screened_poisson(wide, *_grads(wide), om)
    wide[3, 3] = np.nan                                  # a fixed pixel without depth: its edges are dropped
    om = np.zeros((10, 10), bool)
    om[4:7, 4:7] = True
    x, info = screened_poisson(wide, *_grads(np.full((10, 10), 2.0)), om)
    assert np.allclose(x[om], 2.0) and np.isnan(x[3, 3])


# ----------------------------------------------------------------------------- guidance rules
def test_guidance_keeps_the_wide_gradient_at_occlusions_and_seams():
    h, w = 6, 8
    dw = np.full((h, w), 4.0)
    dz = np.full((h, w), 4.0) + 0.01 * np.arange(w)[None]
    dz[:, 5:] += 1.0                                     # a 25% jump between columns 4 and 5: occlusion edge
    tile = np.zeros((h, w), int)
    tile[3:, :] = 1                                      # a seam between rows 2 and 3
    om = np.ones((h, w), bool)
    gx, gy, counts = guidance(dw, dz, tile, om, tau=0.05)
    assert np.allclose(gx[:, :4], 0.01) and np.allclose(gx[:, 4], 0.0)   # occlusion -> wide (0)
    assert np.allclose(gy[2], 0.0)                                         # seam -> wide
    assert counts["occlusion"] == h and counts["seam"] == w


# ----------------------------------------------------------------------------- frame fusion
def _frame_with_view(detail=None, scale=1.1):
    """#5's plane scene: the middle frame and its own level-2 view (2x), whose depth is the plane x scale (a wrong
    absolute level, as #5's nesting left it) plus an optional detail on the view's grid."""
    depths, Ks, w2cs, hws = _plane_scene()
    roi = roi_from_zoomed(3, depths, Ks, w2cs, [0, 1, 2], hws, stride=1, zoom=2.0)
    i = 1
    zv = fixed_focal_view(Ks[i], (40.0, 30.0), 200.0, (56, 56))
    w2c_v = zoom_w2c(w2cs[i], zv.R_v)
    d_v = scale * _plane_depth(zv.K, w2c_v, zv.hw)
    if detail is not None:
        d_v = d_v + detail
    return depths[i], Ks[i], w2cs[i], roi, [(0, d_v, zv.K, w2c_v, None, i)]


def test_fusion_has_no_border_step_where_the_replacement_has_one():
    """#5's failure mode: the level-2 depth 10% off in absolute level. The replacement steps by 10% at the ROI
    border; the gradient transfer of a flat plane changes nothing (its gradients equal level 1's up to the scale)."""
    d1, K1, w2c1, roi, l2 = _frame_with_view()
    rep = frame_depth(d1, K1, w2c1, [roi], l2, blend_band=0.05)
    assert np.nanmax(np.abs(rep / d1 - 1)) > 0.09
    fus = fuse_frame(d1, K1, w2c1, [roi], l2, lam=0.0)
    assert fus is not None and fus.u == 2 and fus.info["solver"]["residual"] < 1e-8
    out = fus.export(d1)
    assert np.nanmax(np.abs(out / d1 - 1)) < 0.01       # a z = const plane scaled by 1.1 has 1.1x its (zero) gradients


def test_fusion_transfers_the_detail_and_leaves_other_pixels_bit_identical():
    d1, K1, w2c1, roi, l2 = _frame_with_view(detail=_bump(56, 56, 28, 28, s=4.0, a=0.2), scale=1.0)
    fus = fuse_frame(d1, K1, w2c1, [roi], l2, lam=0.0)
    out = fus.export(d1)
    X, (r, c) = unproject(d1, K1, w2c1)
    outside = ~roi.contains(X)
    assert np.array_equal(out[r[outside], c[outside]], d1[r[outside], c[outside]])
    # the frame's centre (where the view looks) carries the bump, the corners do not
    assert out[30, 40] - d1[30, 40] > 0.05
    # the evaluation path (a 10x full-resolution grid): level 1 exactly where the residual is 0, the bump at the centre
    pts, _ = pixel_grid(d1.shape)
    z = poisson_depth_at(pts * 10.0, (600, 800), d1, fus)
    z1 = poisson_depth_at(pts * 10.0, (600, 800), d1, None)
    zero = fus.residual_at(pts) == 0
    assert zero.sum() > 0.5 * len(pts) and np.array_equal(z[zero], z1[zero])
    centre = np.argmin(np.abs(pts - [40.0, 30.0]).sum(1))
    assert z[centre] - z1[centre] > 0.05


def test_no_own_view_means_no_fusion():
    from da3.enhancements.zoomnest.metrics import predicted_depth_at

    d1, K1, w2c1, roi, _ = _frame_with_view()
    assert fuse_frame(d1, K1, w2c1, [roi], []) is None
    pts = np.random.default_rng(0).uniform(0, 600, (200, 2))
    # without a fusion the score reads exactly #5's level-1 path (what gate Z1's `released` arm scored)
    assert np.array_equal(poisson_depth_at(pts, (600, 800), d1, None), predicted_depth_at(pts, 0, (600, 800), d1))


# ----------------------------------------------------------------------------- virtual-zoom control
def test_virtual_photo_keeps_only_the_wide_angular_resolution():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    v = virtual_photo(img, (60, 80), 1.0)                   # a frame processed at half size
    assert v.shape == img.shape and v.dtype == img.dtype and not np.array_equal(v, img)
    hf = lambda a: np.abs(np.diff(a.astype(float), axis=1)).mean()     # noqa: E731
    assert hf(v) < 0.6 * hf(img)
    vz = virtual_photo(img, (120, 160), 2.0)                # a 2x photo processed at full size -> half its pixels
    assert hf(vz) < 0.6 * hf(img)
    assert np.array_equal(virtual_photo(img, (240, 320), 1.0), img)   # never upsampled


# ----------------------------------------------------------------------------- adapter
@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("export", ["level1", "poisson"])
def test_no_zoomed_photo_is_bit_identical_to_the_original_adapter(tmp_path, arm, export):
    from da3.enhancements.poisson_zoom import PoissonZoomAPI
    from da3.eval.bench_adapter import OursAsOfficialAPI

    files = _write_images(tmp_path)
    m = tiny_model("da3-small")
    ref = OursAsOfficialAPI(m, "cpu", process_res=98).predict(files)
    pred = PoissonZoomAPI(m, "cpu", spec=PoissonZoomSpec(arm=arm, res=98, export=export)).predict(files)
    for k in ("depth", "conf", "extrinsics", "intrinsics"):
        assert np.array_equal(ref[k], pred[k]), k


def test_zoomed_scene_real_and_virtual_share_level1_and_cameras(tmp_path):
    from da3.enhancements.poisson_zoom import PoissonZoomAPI
    from da3.enhancements.zoomnest import ZoomNestSpec
    from da3.enhancements.zoomnest.adapter import META_FILE, ZoomNestAPI

    files = _write_images(tmp_path)
    plan = _plan(tmp_path, files)
    m = tiny_model("da3-small")
    zn = ZoomNestAPI(m, "cpu", spec=ZoomNestSpec(arm="zoomnest_gtcam", res=98, plan=plan, min_roi_px=14))
    ref = zn.inference(files, export_dir=str(tmp_path / "zn"))
    ref_meta = np.load(tmp_path / "zn" / "exports" / META_FILE)
    metas, preds = {}, {}
    for arm in ("pz_gtcam", "pz_gtcam_virtual"):
        for export in ("level1", "poisson"):
            api = PoissonZoomAPI(m, "cpu", spec=PoissonZoomSpec(arm=arm, res=98, plan=plan, export=export))
            api.spec = ZoomNestSpec(arm="zoomnest_gtcam", res=98, plan=plan, min_roi_px=14)   # the toy needs small ROIs
            exp = tmp_path / f"{arm}_{export}"
            preds[(arm, export)] = api.inference(files, export_dir=str(exp))
            metas[(arm, export)] = dict(np.load(exp / "exports" / META_FILE))
    for key, p in preds.items():
        assert np.array_equal(p["extrinsics"], ref["extrinsics"]) and np.array_equal(p["intrinsics"], ref["intrinsics"])
        assert np.array_equal(metas[key]["depth1"], ref_meta["depth1"]), key
        assert np.isfinite(p["depth"]).all() and str(metas[key]["pz_spec"]).startswith(f"arm={key[0]}")
        if key[1] == "level1":
            assert np.array_equal(p["depth"], ref_meta["depth1"][:4])
    # the toy reaches level 2: the control renders other pixels, and the Poisson export moves the frames it owns
    real, virt = metas[("pz_gtcam", "level1")], metas[("pz_gtcam_virtual", "level1")]
    assert "l2_src" in real and not np.array_equal(real["l2_depth"], virt["l2_depth"])
    own = sorted({int(s) for s in real["l2_src"] if int(s) < 4})
    moved = [i for i in range(4) if not np.array_equal(preds[("pz_gtcam", "poisson")]["depth"][i], real["depth1"][i])]
    assert own and moved and set(moved) <= set(own)


# ----------------------------------------------------------------------------- gate P0 logic
def _views(arm, vals, own=True):
    """vals: {(data, scene): (level1, poisson, abs_l1, abs_pz)} -> one views file content."""
    rows = []
    for (d, s), (l1, pz, a1, a2) in vals.items():
        v = {"level1": {"grad": l1, "abs_rel": a1}}
        if own:
            v["poisson_l0.01"] = {"grad": pz, "abs_rel": a2}
        rows.append({"data": d, "scene": s, "pairs": [{"zoom_id": 0, "frame": 0, "zoom": 2.0, "own_level2": own,
                                                        "variants": v}]})
    return {"tag": f"t_{arm}", "weights": "official:da3-small", "arm": arm, "dataset": "x", "rows": rows}


def _analyse(tmp_path, real, virt, z1=""):
    import argparse
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import poisson_zoom_eval as pze

    for name, v in (("real", real), ("virt", virt)):
        (tmp_path / f"views_{name}.json").write_text(json.dumps(v))
    pze.cmd_analyse(argparse.Namespace(out_dir=str(tmp_path), config=str(pze.CONFIG), z1_dir="", z1_analysis=z1))
    return json.load(open(tmp_path / "p0_analysis.json"))["results"]["da3-small"]["P0"]


def test_p0_passes_only_with_gain_control_order_and_absrel(tmp_path):
    rng = np.random.default_rng(0)
    keys = [("hiroom", f"s{i}") for i in range(12)] + [("eth3d", f"e{i}") for i in range(6)]
    base = {k: 1.0 + 0.1 * rng.random() for k in keys}
    good = _views("pz_gtcam", {k: (b, 0.8 * b, 0.04, 0.041) for k, b in base.items()})
    ctrl = _views("pz_gtcam_virtual", {k: (b, 0.95 * b, 0.04, 0.04) for k, b in base.items()})
    p0 = _analyse(tmp_path, good, ctrl)
    assert p0["a"]["decision"] == "PASS" and p0["b"]["decision"] == "PASS" and p0["c"]["holds"]
    assert p0["d"]["decision"] == "PASS" and p0["decision"] == "PASS"

    null = _views("pz_gtcam", {k: (b, 1.0 * b, 0.04, 0.04) for k, b in base.items()})   # what #5's bound predicts
    (tmp_path / "x").mkdir()
    p0 = _analyse(tmp_path / "x", null, ctrl)
    assert p0["a"]["decision"] == "FAIL" and p0["decision"] == "FAIL"

    as_good = _views("pz_gtcam_virtual", {k: (b, 0.8 * b, 0.04, 0.04) for k, b in base.items()})   # control as good
    (tmp_path / "y").mkdir()
    p0 = _analyse(tmp_path / "y", good, as_good)
    assert p0["a"]["decision"] == "PASS" and p0["b"]["decision"] != "PASS" and p0["decision"] == "not passed"


def test_z1_reproduction_falls_back_to_the_committed_means(tmp_path):
    """Without #5's views files, level 1 is compared with Z1's committed per-dataset mean of `released`."""
    keys = [("hiroom", f"s{i}") for i in range(4)] + [("eth3d", f"e{i}") for i in range(3)]
    real = _views("pz_gtcam", {k: (2.0 if k[0] == "hiroom" else 1.0, 1.0, 0.04, 0.04) for k in keys})
    virt = _views("pz_gtcam_virtual", {k: (2.0 if k[0] == "hiroom" else 1.0, 1.0, 0.04, 0.04) for k in keys})
    z1 = tmp_path / "z1.json"
    z1.write_text(json.dumps({"results": {"da3-small": {"table": {"released": {"roi_fine_hiroom": 2.0,
                                                                                 "roi_fine_eth3d": 1.1}}}}}))
    _analyse(tmp_path, real, virt, z1=str(z1))
    rep = json.load(open(tmp_path / "p0_analysis.json"))["results"]["da3-small"]["z1_reproduction"]
    assert rep["level1 vs Z1 released (hiroom mean)"]["max_rel_diff"] < 1e-12
    assert abs(rep["level1 vs Z1 released (eth3d mean)"]["max_rel_diff"] - 0.1 / 1.1) < 1e-9
