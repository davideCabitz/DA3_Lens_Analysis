"""Enhancement #5 (ZoomNest): geometry, ROI, level-2 planning, nesting, fusion, protocol, adapter no-op."""

import json

import numpy as np
import pytest

from da3.enhancements.zoomnest import (
    ARMS,
    ROI,
    L2View,
    ZoomNestSpec,
    block_nest,
    depth_along_rays,
    fixed_focal_view,
    frame_depth,
    merge_rois,
    norm_key,
    project,
    roi_from_zoomed,
    rotated_view,
    tile_offsets,
    unproject,
    view_nest,
    zoom_w2c,
)
from da3.enhancements.zoomnest.geometry import center, pixel_grid, to44
from da3.enhancements.zoomnest.nest import coarse_in_view
from helpers import tiny_model


def _K(f, h, w):
    return np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]])


def _w2c(R, C):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = -np.asarray(R) @ np.asarray(C, np.float64)
    return T


def _rot(axis, deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _plane_depth(K, w2c, hw, n=(0.0, 0.0, 1.0), d0=5.0):
    """z-depth of the plane n . X = d0 seen by a pinhole camera (0 where it is behind)."""
    n = np.asarray(n, np.float64)
    pts, _ = pixel_grid(hw)
    rays = np.c_[pts, np.ones(len(pts))] @ np.linalg.inv(K).T
    T = to44(w2c)
    rw = rays @ T[:3, :3]
    t = (d0 - n @ center(T)) / (rw @ n)
    return np.where(t > 0, t, 0.0).reshape(hw)


# ----------------------------------------------------------------------------- spec
def test_spec_roundtrip_and_arm_settings():
    s = ZoomNestSpec.parse("arm=zoomnest_x2,plan=/x/plan.json,res=98")
    assert s.eff_lam == 2.0 and s.cap == s.max_tiles and s.level2
    assert ZoomNestSpec.parse(s.to_text()) == s
    assert ZoomNestSpec(arm="zoomnest_mono").eff_nest == "view"
    assert ZoomNestSpec(arm="zoomnest").eff_nest == "block" and ZoomNestSpec(arm="zoomnest").cap == 16
    assert ZoomNestSpec(arm="released_1x").protocol_input is None
    assert ZoomNestSpec(arm="released").protocol_input == "zoomnest:+zoom"
    for bad in ("arm=nope", "nope=1", "nest=other"):
        with pytest.raises(ValueError):
            ZoomNestSpec.parse(bad)


# ----------------------------------------------------------------------------- geometry
def test_fixed_focal_view_looks_at_the_pixel_and_tiles_share_the_centre():
    K0 = _K(300.0, 240, 320)
    zv = fixed_focal_view(K0, (250.0, 60.0), 900.0, (98, 98))
    d = np.linalg.inv(K0) @ np.array([250.0, 60.0, 1.0])
    uv, _ = project((zv.R_v.T @ d)[None], zv.K, np.eye(4))     # the source ray in zoom coordinates
    assert np.allclose(uv[0], [49.0, 49.0], atol=1e-9)
    assert np.allclose(zv.R_v.T @ zv.R_v, np.eye(3), atol=1e-12)
    t = rotated_view(zv, (30.0, -20.0))
    d_tile = zv.R_v @ np.array([30.0 / 900.0, -20.0 / 900.0, 1.0])
    uv2, _ = project((t.R_v.T @ d_tile)[None], t.K, np.eye(4))
    assert np.allclose(uv2[0], [49.0, 49.0], atol=1e-9) and np.isclose(t.K[0, 0], 900.0)


def test_depth_along_rays_is_exact_for_a_virtual_view():
    hw_s, K_s = (60, 80), _K(70.0, 60, 80)
    w2c_s = _w2c(_rot("y", 10.0), [0.3, -0.2, 0.0])
    n = np.array([0.2, 0.1, 1.0]) / np.linalg.norm([0.2, 0.1, 1.0])
    zv = fixed_focal_view(K_s, (50.0, 25.0), 140.0, (42, 42))
    w2c_v = zoom_w2c(w2c_s, zv.R_v)
    dv = _plane_depth(zv.K, w2c_v, zv.hw, n=n)
    ds = _plane_depth(K_s, w2c_s, hw_s, n=n)
    pts, (r, c) = pixel_grid(hw_s)
    got = depth_along_rays(dv, zv.K, w2c_v, K_s, w2c_s, pts)
    ok = np.isfinite(got)
    assert ok.sum() > 100
    assert np.allclose(got[ok], ds[r[ok], c[ok]], rtol=2e-3)


def test_unproject_project_roundtrip():
    K, w2c = _K(80.0, 50, 60), _w2c(_rot("x", 5.0), [0.1, 0.2, -0.3])
    d = _plane_depth(K, w2c, (50, 60))
    X, (r, c) = unproject(d, K, w2c)
    uv, z = project(X, K, w2c)
    assert np.allclose(uv, np.stack([c + 0.5, r + 0.5], 1), atol=1e-8) and np.allclose(z, d[r, c])


# ----------------------------------------------------------------------------- ROI
def _plane_scene(f_zoom=200.0):
    hw = (60, 80)
    Ks, w2cs, depths = [], [], []
    for x in (-1.0, 0.0, 1.0):                       # three normal photos
        K, T = _K(100.0, *hw), _w2c(np.eye(3), [x, 0.0, 0.0])
        Ks.append(K), w2cs.append(T), depths.append(_plane_depth(K, T, hw))
    K, T = _K(f_zoom, *hw), _w2c(np.eye(3), [0.0, 0.0, 0.0])   # zoomed photo (2x) from the middle position
    Ks.append(K), w2cs.append(T), depths.append(_plane_depth(K, T, hw))
    return depths, np.stack(Ks), np.stack(w2cs), [hw] * 4


def test_roi_follows_the_zoomed_frustum():
    depths, Ks, w2cs, hws = _plane_scene()
    roi = roi_from_zoomed(3, depths, Ks, w2cs, [0, 1, 2], hws, stride=1, zoom=2.0)
    assert roi is not None and roi.zoomed == [3] and roi.zoom == 2.0
    # the zoomed photo sees x in [-1, 1], y in [-0.75, 0.75] on the plane z = 5
    assert -1.3 < roi.lo[0] < -0.8 and 0.8 < roi.hi[0] < 1.3
    assert roi.lo[2] < 5.0 < roi.hi[2]
    assert roi.contains(np.array([[0.0, 0.0, 5.0]]))[0] and not roi.contains(np.array([[2.5, 0.0, 5.0]]))[0]
    again = merge_rois([roi, roi_from_zoomed(3, depths, Ks, w2cs, [0, 1, 2], hws, stride=1, zoom=2.0)])
    assert len(again) == 1
    far = ROI(R=roi.R, t=roi.t + np.array([10.0, 0, 0]), lo=roi.lo, hi=roi.hi, points=roi.points, zoomed=[9], zoom=2.0)
    assert len(merge_rois([roi, far])) == 2


def test_tile_offsets_cover_the_roi():
    assert tile_offsets(300, 200, 504, 0.1) == [(0.0, 0.0)]
    offs = tile_offsets(1000, 400, 504, 0.1)
    xs = sorted({o[0] for o in offs})
    assert len(xs) == 3 and xs[0] - 252 <= -500 and xs[-1] + 252 >= 500


def test_level2_tiles_stay_inside_the_source_photo():
    """Regression (session 2, ETH3D, 2026-11-30): ROI points outside a source photo set the view centre and the
    tile extent, so tiles missed the photo entirely and render_zoom divided by zero on the empty patch."""
    from da3.enhancements.zoomnest import plan_level2, render_level2, source_valid

    hw = (60, 80)
    K, T = _K(100.0, *hw), np.eye(4)
    depth = _plane_depth(K, T, hw)                     # plane z = 5: the photo sees x in [-2, 2], y in [-1.5, 1.5]
    rng = np.random.default_rng(0)
    n_in, n_out = 600, 400                             # 60% of the ROI inside the photo, 40% far to the right
    x = np.r_[rng.uniform(-1.5, 1.9, n_in), rng.uniform(8.0, 12.0, n_out)]
    P = np.c_[x, rng.uniform(-1.0, 1.0, n_in + n_out), np.full(n_in + n_out, 5.0)]
    roi = ROI(R=np.eye(3), t=np.zeros(3), lo=P.min(0), hi=P.max(0), points=P, zoomed=[9], zoom=2.0)
    views, info = plan_level2(roi, [hw], K[None], T[None], [depth], K[None], 50.0, 28, 16, min_roi_px=10)
    cand = info["candidates"][0]
    assert cand["eligible"] and len(views) >= 1 and all(c > 0.25 for c in cand["coverage"])
    for v in views:
        assert source_valid(v, K, hw).mean() > 0.25
    imgs = render_level2(views, [np.zeros((*hw, 3), np.uint8)], K[None])    # rendered at 0.5x: the crashing path
    assert imgs.shape == (len(views), 28, 28, 3)


# ----------------------------------------------------------------------------- nesting
def _view(src, R_v=None, f=50.0, side=28):
    from da3.enhancements.foveated.zoom import ZoomView
    return L2View(src=src, zv=ZoomView(R_v=np.eye(3) if R_v is None else R_v, K=_K(f, side, side), hw=(side, side),
                                       box=(0, 0, 0, 0)), tile=0, focal_native=f, upscale=1.0, density=1.0)


def test_block_nest_recovers_the_similarity():
    C1 = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.0, 1.0, 0], [1.0, 1.0, 0.5]])
    w2c1 = np.stack([_w2c(_rot("y", 5 * i), c) for i, c in enumerate(C1)])
    s0, R0, t0 = 2.5, _rot("x", 20.0), np.array([0.3, -1.0, 2.0])         # world2 -> world1: X1 = s0 R0 X2 + t0
    w2c2 = []
    for T in w2c1:
        C2 = R0.T @ (center(T) - t0) / s0
        w2c2.append(_w2c(T[:3, :3] @ R0, C2))
    views = [_view(i) for i in range(4)]
    depth2 = [np.full((28, 28), 1.0) for _ in range(4)]
    b = block_nest(views, w2c1, np.stack(w2c2), depth2, roi_radius=1.0)
    assert b["ok"], b["reason"]
    assert np.isclose(b["s"], s0, rtol=1e-6) and b["residual"] < 1e-6
    assert np.allclose(b["depth"][0], s0)
    assert np.allclose(b["w2c"][2], w2c1[2], atol=1e-6)
    few = block_nest(views[:2], w2c1, np.stack(w2c2)[:2], depth2[:2], roi_radius=1.0)
    assert not few["ok"] and "fewer than 3" in few["reason"]


def test_view_nest_aligns_to_the_source_depth_along_exact_rays():
    hw_s, K_s = (40, 56), _K(50.0, 40, 56)
    w2c_s = _w2c(np.eye(3), [0.0, 0.0, 0.0])
    n = np.array([0.1, 0.0, 1.0]) / np.linalg.norm([0.1, 0.0, 1.0])
    d_s = _plane_depth(K_s, w2c_s, hw_s, n=n)
    zv = fixed_focal_view(K_s, (30.0, 18.0), 100.0, (28, 28))
    v = L2View(src=0, zv=zv, tile=0, focal_native=50.0, upscale=2.0, density=1.0)
    true_v = _plane_depth(zv.K, zoom_w2c(w2c_s, zv.R_v), zv.hw, n=n)
    coarse = coarse_in_view(v, d_s, K_s, w2c_s)
    ok = coarse > 0
    assert ok.mean() > 0.8 and np.allclose(coarse[ok], true_v[ok], rtol=0.02)
    out = view_nest([v], [0.5 * true_v + 0.1], [d_s], np.stack([K_s]), np.stack([w2c_s]))
    assert out["ok"][0]
    assert np.allclose(out["depth"][0][ok], true_v[ok], rtol=0.03)


# ----------------------------------------------------------------------------- fusion
def test_frame_depth_replaces_only_inside_the_roi():
    depths, Ks, w2cs, hws = _plane_scene()
    roi = roi_from_zoomed(3, depths, Ks, w2cs, [0, 1, 2], hws, stride=1, zoom=2.0)
    i = 1                                            # the middle frame; its own level-2 view sees the plane 10% farther
    zv = fixed_focal_view(Ks[i], (40.0, 30.0), 200.0, (56, 56))
    w2c_v = zoom_w2c(w2cs[i], zv.R_v)
    d_v = 1.1 * _plane_depth(zv.K, w2c_v, zv.hw)
    out = frame_depth(depths[i], Ks[i], w2cs[i], [roi], [(0, d_v, zv.K, w2c_v, None, i)], blend_band=0.05)
    X, (r, c) = unproject(depths[i], Ks[i], w2cs[i])
    covered = (np.abs(X[:, 0]) < 0.6) & (np.abs(X[:, 1]) < 0.6)     # the level-2 view sees |x|, |y| < 0.7 on the plane
    deep = (roi.depth_inside(X) > 0.06) & covered
    outside = ~roi.contains(X)
    assert deep.any() and outside.any()
    assert np.allclose(out[r[deep], c[deep]], 1.1 * depths[i][r[deep], c[deep]], rtol=1e-3)
    assert np.array_equal(out[r[outside], c[outside]], depths[i][r[outside], c[outside]])
    assert np.array_equal(frame_depth(depths[i], Ks[i], w2cs[i], [roi], []), depths[i].astype(np.float32))


# ----------------------------------------------------------------------------- protocol
def test_norm_key_is_mount_independent():
    a = norm_key("workspace/benchmark_dataset/eth3d/courtyard/images/dslr_images/DSC_1.JPG")
    b = norm_key("/tmp/da3bench/eth3d/courtyard/images/dslr_images/DSC_1.JPG")
    assert a == b == "eth3d/courtyard/images/dslr_images/DSC_1.JPG"


def _write_images(folder, n=4, h=120, w=160):
    import cv2

    rng = np.random.default_rng(0)
    files = []
    for i in range(n):
        p = folder / f"{i:03d}.png"
        img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        cv2.imwrite(str(p), img)
        files.append(str(p))
    return files


def _plan(tmp_path, files, h=120, w=160):
    keys = [norm_key(f) for f in files]
    K = _K(150.0, h, w).tolist()
    plan = {"version": 1, "scenes": {"toy/scene": {
        "frames": keys, "gt_K": [K] * len(files),
        "gt_w2c": [_w2c(np.eye(3), [0.4 * i, 0.0, 0.0])[:3].tolist() for i in range(len(files))],
        "zooms": [{"id": 0, "source": keys[1], "zoom": 2.0, "box": [40, 30, 80, 60], "selector": "texture"}],
        "eval": []}}}
    p = tmp_path / "plan.json"
    p.write_text(json.dumps(plan))
    return str(p)


def test_make_zoomed_renders_a_sharp_two_times_zoom(tmp_path):
    from da3.enhancements.zoomnest import load_plan, make_zoomed
    from da3.io_utils import read_rgb

    files = _write_images(tmp_path)
    plan = load_plan(_plan(tmp_path, files))
    entry = plan["scenes"]["toy/scene"]
    z = make_zoomed(entry, [read_rgb(f) for f in files], entry["frames"])
    assert len(z) == 1 and z[0]["src"] == 1
    assert z[0]["image"].shape[:2] == (60, 80)                  # native region size: no upscaling
    assert abs(z[0]["zoom"] - 2.0) < 0.05


# ----------------------------------------------------------------------------- adapter
@pytest.mark.parametrize("arm", ARMS)
def test_no_zoomed_photo_is_bit_identical_to_the_original_adapter(tmp_path, arm):
    from da3.enhancements.zoomnest.adapter import ZoomNestAPI
    from da3.eval.bench_adapter import OursAsOfficialAPI

    files = _write_images(tmp_path)
    m = tiny_model("da3-small")
    ref = OursAsOfficialAPI(m, "cpu", process_res=98).predict(files)
    pred = ZoomNestAPI(m, "cpu", spec=ZoomNestSpec(arm=arm, res=98)).predict(files)
    for k in ("depth", "conf", "extrinsics", "intrinsics"):
        assert np.array_equal(ref[k], pred[k]), k


def test_zoomed_scene_keeps_the_level1_cameras_in_every_arm(tmp_path):
    """Construction check (gate Z0): with zoomed photos, every arm except released_hi / gtcam exports the
    level-1 cameras of the released pass on frames + zoomed photos."""
    from da3.enhancements.zoomnest.adapter import META_FILE, ZoomNestAPI

    files = _write_images(tmp_path)
    plan = _plan(tmp_path, files)
    m = tiny_model("da3-small")
    preds = {}
    for arm in ("released", "fuse_only", "zoomnest", "zoomnest_view", "zoomnest_mono", "zoomnest_mixed",
                "zoomnest_x2", "released_hi", "zoomnest_gtcam"):
        api = ZoomNestAPI(m, "cpu", spec=ZoomNestSpec(arm=arm, res=98, plan=plan, min_roi_px=14))
        exp = tmp_path / f"exp_{arm}"
        preds[arm] = api.inference(files, export_dir=str(exp))
        meta = np.load(exp / "exports" / META_FILE)
        assert int(meta["n_export"]) == 4 and meta["zooms"].shape == (5,)
        assert str(meta["scene"]) == "toy/scene" and list(meta["zoom_src"]) == [1]
        assert preds[arm]["depth"].shape[0] == 4 and np.isfinite(preds[arm]["depth"]).all()
    for arm in ("fuse_only", "zoomnest", "zoomnest_view", "zoomnest_mono", "zoomnest_mixed", "zoomnest_x2"):
        assert np.array_equal(preds[arm]["extrinsics"], preds["released"]["extrinsics"]), arm
        assert np.array_equal(preds[arm]["intrinsics"], preds["released"]["intrinsics"]), arm
    assert np.array_equal(preds["fuse_only"]["depth"], preds["released"]["depth"])
    gt = json.load(open(plan))["scenes"]["toy/scene"]["gt_w2c"]
    assert np.allclose(preds["zoomnest_gtcam"]["extrinsics"], np.asarray(gt, np.float32), atol=1e-5)


def test_uniform_res_matches_the_token_budget():
    from da3.enhancements.zoomnest.adapter import uniform_res

    assert uniform_res(504, 1000, 0, 1008) == 504
    r = uniform_res(504, 1000, 1000, 1008)
    assert r % 14 == 0 and 700 <= r <= 714
    assert uniform_res(504, 100, 10000, 1008) == 1008


# ----------------------------------------------------------------------------- metrics and gates
def test_depth_at_pixels_is_the_rule_behind_the_export():
    from da3.enhancements.zoomnest.fusion import depth_at_pixels

    depths, Ks, w2cs, hws = _plane_scene()
    roi = roi_from_zoomed(3, depths, Ks, w2cs, [0, 1, 2], hws, stride=1, zoom=2.0)
    zv = fixed_focal_view(Ks[1], (40.0, 30.0), 200.0, (56, 56))
    w2c_v = zoom_w2c(w2cs[1], zv.R_v)
    l2 = [(0, 1.1 * _plane_depth(zv.K, w2c_v, zv.hw), zv.K, w2c_v, None, 1)]
    grid = frame_depth(depths[1], Ks[1], w2cs[1], [roi], l2)
    pts, (r, c) = pixel_grid(depths[1].shape)
    z = depth_at_pixels(pts, depths[1][r, c], Ks[1], w2cs[1], [roi], l2)
    assert np.allclose(grid[r, c], z, rtol=1e-6)


def test_detail_on_grid_is_scale_free_and_sees_blur():
    import cv2

    from da3.enhancements.zoomnest.metrics import detail_on_grid

    yy, xx = np.mgrid[0:96, 0:96]
    gt = 3.0 + 0.2 * np.sin(xx / 3.0) * np.cos(yy / 4.0)
    mask = np.ones_like(gt, bool)
    exact = detail_on_grid(2.0 * gt, gt, mask)
    assert exact["abs_rel"] < 1e-12 and exact["grad"] < 1e-12
    blurred = cv2.GaussianBlur(gt, (0, 0), 3.0)
    assert detail_on_grid(blurred, gt, mask)["grad"] > 10 * exact["grad"] + 1e-4


def test_predicted_depth_at_maps_full_resolution_onto_the_export_grid():
    from da3.enhancements.zoomnest.metrics import predicted_depth_at

    exp = np.tile(np.arange(1, 51, dtype=np.float64), (40, 1))          # depth = column index + 1 on a 40 x 50 grid
    pts_full = np.array([[100.0, 80.0], [250.0, 10.0]])                 # full resolution 400 x 500 (10x)
    z = predicted_depth_at(pts_full, 0, (400, 500), exp)
    assert np.allclose(z, [10.5, 25.5])


def test_local_chamfer_is_small_after_icp_and_large_for_a_wrong_shape():
    from da3.enhancements.zoomnest.metrics import local_chamfer

    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 40, (20000, 2))
    gt = np.c_[xy, 600 + 2.0 * np.sin(xy[:, 0] / 4.0)]                  # a bumpy surface 600 mm away
    R, t, s = _rot("y", 0.2), np.array([0.3, -0.2, 0.4]), 1.002      # a few mm off at 600 mm: inside ICP's basin
    pred = (gt - t) @ R / s + rng.normal(0, 0.05, gt.shape)             # slightly misplaced copy, 0.05 mm noise
    lo, hi = np.array([5.0, 5.0, 590.0]), np.array([35.0, 35.0, 610.0])
    good = local_chamfer(pred, gt, lo, hi)
    flat = np.c_[xy, np.full(len(xy), 600.0)]
    bad = local_chamfer(flat, gt, lo, hi)
    assert good["local_cd"] < 0.3 and bad["local_cd"] > 3 * good["local_cd"]
    full = local_chamfer(pred, gt, lo, hi, icp_points=None, eval_points=None)    # the definition: every point
    fast = local_chamfer(pred, gt, lo, hi, icp_points=2000, eval_points=5000)    # seeded samples (speed fix 8)
    assert abs(fast["local_cd"] - full["local_cd"]) < 0.05 * full["local_cd"] + 0.01


def test_bounded_nearest_neighbours_and_voxel_keys_change_no_value_used():
    """Speed fix of session 2 (DTU local CD took hours per scene): the bounded search returns every distance below
    the cut exactly (the rest is excluded anyway), and the 1-D voxel keys pick the same points as np.unique(axis=0)."""
    from scipy.spatial import cKDTree

    from da3.enhancements.zoomnest.metrics import nn_dist, voxel_down

    rng = np.random.default_rng(1)
    tree = cKDTree(rng.uniform(0, 10, (2000, 3)))
    Q = rng.uniform(-30, 40, (500, 3))
    d0, j0 = tree.query(Q, k=1)
    d1, j1 = nn_dist(tree, Q, 5.0)
    near = d0 < 5.0
    assert near.any() and (~near).any()
    assert np.array_equal(d1[near], d0[near]) and np.array_equal(j1[near], j0[near]) and np.all(np.isinf(d1[~near]))
    P = rng.normal(0, 1, (5000, 3))
    _, idx = np.unique(np.floor(P / 0.3).astype(np.int64), axis=0, return_index=True)
    assert np.array_equal(voxel_down(P, 0.3), P[np.sort(idx)])


# ----------------------------------------------------------------------------- post-hoc diagnostic (2026-12-02)
def _tilted_frame():
    """One frame looking at a tilted plane, its exact depth, a level-1 depth with a 5% ripple, an ROI box around the
    centre and one exact level-2 view (2x angular resolution) of the frame."""
    hw, K, T = (60, 80), _K(100.0, 60, 80), np.eye(4)
    n = np.array([0.2, 0.1, 1.0]) / np.linalg.norm([0.2, 0.1, 1.0])
    true = _plane_depth(K, T, hw, n=n)
    xx = np.mgrid[0:hw[0], 0:hw[1]][1]
    level1 = true * (1.0 + 0.05 * np.sin(xx / 1.5))
    X, _ = unproject(true, K, T)
    c = np.median(X, 0)
    roi = ROI(R=np.eye(3), t=np.zeros(3), lo=c - [0.8, 0.6, 1.0], hi=c + [0.8, 0.6, 1.0], points=X, zoomed=[9], zoom=2.0)
    zv = fixed_focal_view(K, (40.0, 30.0), 200.0, (56, 56))
    w2c_v = zoom_w2c(T, zv.R_v)
    return hw, K, T, n, true, level1, roi, zv, w2c_v


def test_depth_at_pixels_info_labels_pixels_and_changes_nothing():
    from da3.enhancements.zoomnest.fusion import depth_at_pixels

    hw, K, T, n, true, level1, roi, zv, w2c_v = _tilted_frame()
    l2 = [(0, _plane_depth(zv.K, w2c_v, zv.hw, n=n), zv.K, w2c_v, None, 0)]
    pts, (r, c) = pixel_grid(hw)
    info = {}
    a = depth_at_pixels(pts, level1[r, c], K, T, [roi], l2, 0.05)
    b = depth_at_pixels(pts, level1[r, c], K, T, [roi], l2, 0.05, info=info)
    assert np.array_equal(a, b)
    X, _ = unproject(level1, K, T)
    out = ~roi.contains(X, margin=0.02)                       # clearly outside (no rounding at the box faces)
    assert out.any() and np.all(info["w"][out] == 0) and np.all(info["tile"][out] == -1)
    full = info["w"] >= 1.0
    assert full.sum() > 100 and np.all(info["tile"][full] == 0) and ((info["w"] > 0) & (info["w"] < 1)).any()


def test_grad_error_classes_split_the_total_error():
    from da3.enhancements.zoomnest.metrics import GRAD_CLASSES, detail_on_grid, grad_error_classes

    yy, xx = np.mgrid[0:64, 0:64]
    gt = 4.0 + 0.3 * np.sin(xx / 5.0) + 0.2 * np.cos(yy / 7.0)
    ref = gt * (1.0 + 0.03 * np.sin(xx / 1.3))                 # level 1: rippled
    w = np.zeros_like(gt)
    w[8:56, 8:56] = 0.5                                        # blend band
    w[12:52, 12:52] = 1.0                                      # replaced
    tile = np.where(w > 0, np.where(xx < 32, 0, 1), -1)        # two level-2 views, seam at column 32
    pred = np.where(w >= 1, gt * np.where(xx < 32, 1.0, 1.1), ref)   # exact views, the second one 10% off in scale
    mask = np.ones_like(gt, bool)
    cl = grad_error_classes(pred, ref, gt, mask, w, tile)
    N = sum(cl[c]["n"] for c in GRAD_CLASSES)
    assert N == 2 * 64 * 63
    assert np.isclose(sum(cl[c]["pred_sum"] for c in GRAD_CLASSES) / N, detail_on_grid(pred, gt, mask)["grad"])
    assert np.isclose(sum(cl[c]["ref_sum"] for c in GRAD_CLASSES) / N, detail_on_grid(ref, gt, mask)["grad"])
    assert np.isclose(cl["level1"]["pred_sum"], cl["level1"]["ref_sum"])          # untouched pixels: no change
    assert cl["seam"]["n"] == 40 and cl["seam"]["pred_sum"] / 40 > 0.09            # one step of log(1.1) per row
    assert cl["level2"]["pred_sum"] < 1e-9 and cl["level2"]["ref_sum"] > 0          # exact inside each view


def test_pair_diagnostic_separates_the_level2_camera_from_the_depth():
    from da3.enhancements.zoomnest.metrics import l2_entries_from_meta, pair_diagnostic, predicted_depth_at

    hw, K, T, n, true, level1, roi, zv, w2c_v = _tilted_frame()
    d2 = _plane_depth(zv.K, w2c_v, zv.hw, n=n)                 # an exact level-2 depth
    K_bad = zv.K.copy()
    K_bad[0, 0] *= 1.3                                         # read through a camera with a 30% wrong focal
    K_bad[1, 1] *= 1.3
    meta = {"l2_src": np.array([0]), "l2_ok": np.array([True]), "l2_roi": np.array([0]), "l2_depth": d2[None],
            "l2_K": K_bad[None], "l2_w2c": w2c_v[None], "l2_valid": np.ones((1, *zv.hw), bool),
            "l2_K_true": zv.K[None], "l2_R_v": zv.R_v[None], "w2c1": T[None]}
    bad, exact = l2_entries_from_meta(meta), l2_entries_from_meta(meta, exact=True)
    assert np.allclose(bad[0][2], K_bad) and np.allclose(exact[0][2], zv.K) and np.allclose(exact[0][3], w2c_v)
    X, (r, c) = unproject(true, K, T)
    mask = np.zeros(hw, bool)
    mask[r, c] = roi.contains(X)

    def arm(pts, info):
        return predicted_depth_at(pts, 0, hw, level1, K, T, [roi], bad, 0.05, info=info)

    d = pair_diagnostic(true, mask, arm, lambda pts: predicted_depth_at(pts, 0, hw, level1),
                        lambda pts: predicted_depth_at(pts, 0, hw, level1, K, T, [roi], exact, 0.05))
    from da3.enhancements.zoomnest.metrics import region_frame_metrics
    arm_m = region_frame_metrics(true, mask, lambda pts: arm(pts, {}))
    assert d["share"]["level2"] > 0.3
    assert d["exactcam"]["grad"] < 0.5 * d["l1"]["grad"]                  # exact level 2 removes the ripple
    assert d["exactcam"]["grad"] < arm_m["grad"]                          # the wrong focal costs detail
    assert d["classes"]["level2"]["pred_sum"] < d["classes"]["level2"]["ref_sum"]


def test_own_grid_tile_scores_the_level2_view_on_its_pixels():
    from da3.enhancements.zoomnest.metrics import own_grid_tile

    hw, K1, T, n, _, _, roi, _, _ = _tilted_frame()
    hw_full = (120, 160)
    K_full = np.diag([2.0, 2.0, 1.0]) @ K1                     # the photo at 2x the level-1 grid
    gt_full = _plane_depth(K_full, T, hw_full, n=n)
    xx = np.mgrid[0:hw[0], 0:hw[1]][1]
    level1 = _plane_depth(K1, T, hw, n=n) * (1.0 + 0.05 * np.sin(xx / 1.5))
    zv = fixed_focal_view(K_full, (80.0, 60.0), 200.0, (56, 56))
    w2c_v = zoom_w2c(T, zv.R_v)
    d2 = _plane_depth(zv.K, w2c_v, zv.hw, n=n)
    o = own_grid_tile(d2, np.ones(zv.hw, bool), zv.K, zv.R_v, level1, K1, T, gt_full, K_full, hw_full, roi, border=4)
    assert o["n"] > 500
    assert o["l2"]["abs_rel"] < 5e-3 and o["l2"]["grad"] < 0.3 * o["l1"]["grad"]
    assert o["l2_inner"]["n"] < o["l2"]["n"]


def test_diagnose_pools_frames_classes_and_views(tmp_path):
    import argparse
    import importlib.util
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("zoomnest_eval", repo / "scripts" / "zoomnest_eval.py")
    ze = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ze)
    cls = {"level1": {"n": 60, "pred_sum": 6.0, "ref_sum": 6.0}, "border": {"n": 10, "pred_sum": 3.0, "ref_sum": 1.0},
           "level2": {"n": 25, "pred_sum": 2.0, "ref_sum": 2.5}, "seam": {"n": 5, "pred_sum": 2.0, "ref_sum": 0.5}}
    for data, nsc in (("hiroom", 4), ("eth3d", 3)):
        rows = []
        for i in range(nsc):
            g = 0.01 * (i + 1)
            pairs = [{"grad": 1.2 * g, "abs_rel": 0.06, "own_level2": True,
                      "diag": {"l1": {"grad": g, "abs_rel": 0.05}, "exactcam": {"grad": 1.1 * g}, "classes": cls,
                               "share": {"level2": 0.5, "blend": 0.1, "level1": 0.4}}},
                     {"grad": g, "abs_rel": 0.05, "own_level2": False}]
            tiles = [{"nest": "block", "f_ratio": 0.8, "l2": {"grad": 0.9 * g}, "l1": {"grad": g},
                      "l2_inner": {"grad": 0.8 * g}, "l1_inner": {"grad": g}}]
            rows.append({"data": data, "scene": f"s{i}", "pairs": pairs, "diag_tiles": tiles})
        (tmp_path / f"views_{data}.json").write_text(json.dumps(
            {"weights": "official:da3-small", "arm": "zoomnest_gtcam", "dataset": data, "rows": rows}))
    ze.cmd_diagnose(argparse.Namespace(out_dir=str(tmp_path), config=str(repo / "configs" / "zoomnest_analysis.yaml")))
    out = json.loads((tmp_path / "diagnostic.json").read_text())["da3-small/zoomnest_gtcam"]["all"]
    assert np.isclose(out["frames"]["ratio"], 1.2) and np.allclose(out["frames"]["ci"], 1.2)
    assert np.isclose(out["exactcam"]["ratio"], 1.1) and np.isclose(out["own_grid"]["ratio"], 0.9)
    assert np.isclose(out["own_grid_inner"]["ratio"], 0.8) and out["pairs_better"] == [0, 7]
    assert np.isclose(sum(v["contribution"] for v in out["classes"].values()), (13.0 - 10.0) / 100)
    assert np.isclose(out["classes"]["seam"]["arm"], 0.4) and np.isclose(out["f_ratio_block"][1], 0.8)
    assert (tmp_path / "diagnostic.md").exists()


def test_analysis_decisions_are_three_way():
    import importlib.util
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("zoomnest_eval", repo / "scripts" / "zoomnest_eval.py")
    ze = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ze)
    assert ze.decide(-0.3, -0.1, "below", 0.0) == "PASS"
    assert ze.decide(0.1, 0.3, "below", 0.0) == "FAIL"
    assert ze.decide(-0.1, 0.1, "below", 0.0) == "INCONCLUSIVE"
    assert ze.decide(0.7, 0.85, "ratio_at_most", 0.90) == "PASS"
    assert ze.decide(0.95, 1.1, "ratio_at_most", 0.90) == "FAIL"
    assert ze.decide(-0.5, 0.4, "at_least", -1.0) == "PASS"
    assert ze.decide(float("nan"), 1.0, "below", 0.0) == "n.a."
    cfg, sha = ze.load_config(repo / "configs" / "zoomnest_analysis.yaml")
    assert cfg["status"] == "frozen" and cfg["gates"]["Z1"]["threshold"] == 0.90
    # stratified bootstrap: a constant 20% improvement in every scene gives ratio 0.8 with a zero-width CI
    keys = [("eth3d", f"s{i}") for i in range(5)] + [("hiroom", f"h{i}") for i in range(8)]
    ref = {k: 1.0 + 0.1 * i for i, k in enumerate(keys)}
    test = {k: 0.8 * v for k, v in ref.items()}
    est, lo, hi, n = ze._boot(test, ref, keys, lambda a, b: float(a.sum() / b.sum()), 200, 0, 0.95)
    assert n == 13 and np.isclose(est, 0.8) and np.isclose(lo, 0.8) and np.isclose(hi, 0.8)
