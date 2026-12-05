"""Unit tests of the zoom-detail demos (src/da3/zoomdetail, docs/ZOOM_DETAIL.md, docs/FAR_ZOOM.md).

CPU tests for every pure function; one GPU test runs a short gsplat training end to end (skipped without a GPU or
gsplat, i.e. it runs in notebooks 12 / 14 after gsplat is compiled). pycolmap is exercised by the notebooks themselves.
"""

import json

import numpy as np
import pytest
import torch

from da3.zoomdetail import geom, gs, photos, refgeom, warp
from da3.zoomdetail.imagemetrics import psnr, ssim


def _rot(rng):
    from scipy.spatial.transform import Rotation

    q = rng.normal(size=4)                                # uniform random rotation (no SciPy RNG keyword)
    return Rotation.from_quat(q / np.linalg.norm(q)).as_matrix()


def _cams(n, rng):
    out = []
    for _ in range(n):
        T = np.eye(4)
        T[:3, :3] = _rot(rng)
        T[:3, 3] = rng.normal(size=3)
        out.append(T)
    return np.stack(out)


# ----------------------------------------------------------------------------- photo set
def test_dominant_focal_and_subsets():
    f35 = [24] * 10 + [48] * 3 + [14] * 3
    assert photos.dominant_focal(f35) == pytest.approx(24)
    stems = [f"IMG_{i}" for i in range(16)]
    zoom = [f / 24 for f in f35]
    sub = photos.photo_subsets(stems, zoom, holdout=("IMG_10", "IMG_13"), targets=("IMG_10",))
    assert "IMG_10" not in sub["train"] and "IMG_13" not in sub["train"]
    assert len(sub["train"]) == 14 and len(sub["nozoom"]) == 12          # minus the 2 remaining 2x photos
    assert set(sub["nozoom"]) < set(sub["train"])
    assert all(zoom[stems.index(s)] < photos.ZOOMED for s in sub["nozoom"])
    assert sub["targets"] == ["IMG_10"] and sub["holdout"] == ["IMG_10", "IMG_13"]
    # exploratory subsets (§5c): the dominant lens only, and + the zoomed photos (no wide photo in either)
    assert sub["1x"] == stems[:10] and sub["1x2x"] == stems[:10] + ["IMG_11", "IMG_12"]


def test_look_at_and_virtual_view_geometry():
    """The virtual view is the exact rotation + focal-change homography of the source, in the pixel-edge convention:
    checked against a smooth analytic image."""
    def field(x, y):                                     # value at continuous pixel-edge coordinates
        return 128 + 60 * np.sin(x / 23.0) + 60 * np.cos(y / 31.0)

    Hs, Ws = 400, 600
    yy, xx = np.mgrid[0:Hs, 0:Ws] + 0.5                  # pixel centres
    src = np.repeat(np.round(field(xx, yy)).astype(np.uint8)[..., None], 3, axis=2)
    K_src = np.array([[300.0, 0, 300], [0, 300, 200], [0, 0, 1]])
    R_src = photos.look_at([0, 0, 0], [0.1, -0.05, 1.0], [1, 0, 0])
    R_v = photos.look_at([0, 0, 0], [0.2, 0.05, 1.0], [1, 0.05, 0])
    assert np.allclose(R_v @ R_v.T, np.eye(3)) and np.linalg.det(R_v) == pytest.approx(1)
    z = np.array([0.2, 0.05, 1.0]) / np.linalg.norm([0.2, 0.05, 1.0])
    assert np.allclose(R_v[2], z)                        # looks at the target
    K_v = np.array([[700.0, 0, 160], [0, 700, 120], [0, 0, 1]])
    out, cover, scale = photos.virtual_view(src, K_src, R_src, K_v, R_v, (240, 320))
    assert out.shape == (240, 320, 3) and cover == 1.0 and scale == pytest.approx(300 / 700)
    v, u = np.mgrid[0:240, 0:320]
    p = np.stack([u + 0.5, v + 0.5, np.ones_like(u, float)], -1) @ np.linalg.inv(K_v).T @ R_v @ R_src.T @ K_src.T
    want = field(p[..., 0] / p[..., 2], p[..., 1] / p[..., 2])
    err = np.abs(out[..., 0].astype(float) - want)[5:-5, 5:-5]
    assert np.median(err) < 1.0 and err.max() < 4.0
    # a view coarser than the source is area-filtered first (no aliasing) and still covers the right region
    small, cover2, scale2 = photos.virtual_view(src, K_src, R_src, K_src * [[0.5], [0.5], [1]], R_src, (200, 300))
    assert scale2 == pytest.approx(2.0) and cover2 == 1.0 and abs(float(small.mean()) - float(src.mean())) < 3


def test_prepare_reads_exif_and_writes_working_copies(tmp_path):
    from PIL import Image

    src = tmp_path / "photos"
    src.mkdir()
    spec = {"IMG_1": 24, "IMG_2": 24, "IMG_3": 24, "IMG_4": 48, "IMG_5": 14}
    rng = np.random.default_rng(0)
    for stem, f35 in spec.items():
        ex = Image.Exif()
        ex[41989] = f35                                   # FocalLengthIn35mmFilm
        Image.fromarray((rng.random((60, 80, 3)) * 255).astype(np.uint8)).save(src / f"{stem}.jpg", exif=ex)
    photos.prepare(src, tmp_path / "work", max_size=40, holdout=("IMG_4",), targets=("IMG_4",))
    ps = photos.PhotoSet(tmp_path / "work")
    assert ps.hw("IMG_1") == (30, 40) and ps.image("IMG_2").shape == (30, 40, 3)
    f_full = 48 / photos.FULL_FRAME_DIAGONAL_MM * np.hypot(60, 80)
    K = ps.K("IMG_4")
    assert K[0, 0] == pytest.approx(f_full * 40 / 80) and K[0, 2] == 20 and K[1, 2] == 15
    assert ps.zoom("IMG_4") == pytest.approx(2.0, rel=1e-6) and ps.by_stem["IMG_5"]["lens"] == "0.6x"
    assert ps.subset("nozoom") == ["IMG_1", "IMG_2", "IMG_3", "IMG_5"] and ps.targets == ["IMG_4"]


# ----------------------------------------------------------------------------- cameras
def test_sim3_moves_cameras_with_the_world_and_align_recovers_it():
    rng = np.random.default_rng(0)
    W = _cams(8, rng)
    assert np.allclose(geom.inv44(W) @ W, np.eye(4), atol=1e-10)
    R, t, s = _rot(rng), rng.normal(size=3), 2.5
    W2 = geom.sim3_cameras(W, R, t, s)
    assert np.allclose(geom.centres(W2), geom.sim3_points(geom.centres(W), R, t, s))
    X = rng.normal(size=3)                                # a world point keeps its pixel, depth x s
    x1 = W[0, :3, :3] @ X + W[0, :3, 3]
    x2 = W2[0, :3, :3] @ geom.sim3_points(X[None], R, t, s)[0] + W2[0, :3, 3]
    assert np.allclose(x2, s * x1)
    Rf, tf, sf, res = geom.align_frames(W, W2, ransac=False)
    assert sf == pytest.approx(s) and np.allclose(Rf, R, atol=1e-8) and np.allclose(tf, t, atol=1e-8) and res < 1e-8


def test_so3_exp_and_pose_delta_in_the_camera_frame():
    from scipy.spatial.transform import Rotation

    w = torch.tensor([0.3, -0.2, 0.5], dtype=torch.float64)
    assert np.allclose(geom.so3_exp(w).numpy(), Rotation.from_rotvec(w.numpy()).as_matrix(), atol=1e-12)
    assert np.allclose(geom.so3_exp(torch.zeros(3, dtype=torch.float64)).numpy(), np.eye(3))
    W = torch.as_tensor(_cams(1, np.random.default_rng(1))[0])
    d = torch.tensor([0.1, 0.0, -0.05, 0.2, -0.1, 0.3], dtype=torch.float64)
    D = np.eye(4)
    D[:3, :3] = Rotation.from_rotvec(d[:3].numpy()).as_matrix()
    D[:3, 3] = 2.0 * d[3:].numpy()
    assert np.allclose(np.linalg.inv(geom.apply_delta(W, d, 2.0).numpy()), np.linalg.inv(W.numpy()) @ D, atol=1e-10)
    z = torch.zeros(6, dtype=torch.float64, requires_grad=True)
    geom.apply_delta(W, z).sum().backward()
    assert torch.isfinite(z.grad).all()


def test_interp_path_passes_through_the_key_cameras():
    W = _cams(3, np.random.default_rng(2))
    path = geom.interp_path(W, [0.8, 1.0, 1.6], steps=4)
    assert len(path) == 9
    assert np.allclose(path[0][0], W[0]) and np.allclose(path[4][0], W[1], atol=1e-9) and np.allclose(path[-1][0], W[2])
    assert path[4][1] == pytest.approx(1.0) and path[2][1] == pytest.approx(np.sqrt(0.8))


# ----------------------------------------------------------------------------- metrics, splatting, warp test
def test_ssim_and_psnr():
    x = torch.rand(1, 3, 32, 32, generator=torch.Generator().manual_seed(0))
    assert float(ssim(x, x)) == pytest.approx(1.0, abs=1e-5) and psnr(x, x) == float("inf")
    y = (x + 0.1).clamp(0, 1)
    assert 10 < psnr(x, y) < 30 and float(ssim(x, y)) < 1
    m = torch.zeros(32, 32, dtype=torch.bool)
    m[:8] = True
    assert psnr(x, y, m) == pytest.approx(psnr(x[..., :8, :], y[..., :8, :]))


def test_splat_keeps_the_nearest_surface():
    K = torch.tensor([[50.0, 0, 32], [0, 50, 24], [0, 0, 1]])
    Y, X = torch.meshgrid(torch.arange(-2.0, 2.0, 0.02), torch.arange(-2.6, 2.6, 0.02), indexing="ij")
    plane = torch.stack([X.flatten(), Y.flatten(), torch.full((X.numel(),), 4.0)], 1)     # z = 4, fills the view
    pts = torch.cat([plane, torch.tensor([[0.0, 0.0, 2.0]])])                             # one point in front
    cols = torch.cat([torch.zeros(len(plane), 3), torch.ones(1, 3)])
    d, rgb = warp.splat(pts, torch.eye(4), K, (48, 64), spacing=0.02, colors=cols)
    assert torch.isfinite(d).all()
    assert float(d[24, 32]) == pytest.approx(2.0) and float(rgb[24, 32].sum()) == pytest.approx(3.0)
    assert float((d == 4.0).float().mean()) > 0.99 and float(rgb[0, 0].sum()) == 0.0


@pytest.mark.parametrize("foot", [1.3, 1.7, 1.95, 2.4, 3.5])
def test_splat_renders_a_sampled_plane_solid(foot):
    """A plane sampled every `foot` px renders without holes (2026-12-04 fix: a footprint in [1, 2) px used to give
    1 px squares with gaps, i.e. a speckle; ZOOM_DETAIL.md §8, 3b)."""
    f, z = 100.0, 4.0
    K = torch.tensor([[f, 0, 40], [0, f, 30], [0, 0, 1]])
    step = foot * z / f
    Y, X = torch.meshgrid(torch.arange(-1.6, 1.6, step), torch.arange(-2.0, 2.0, step), indexing="ij")
    pts = torch.stack([X.flatten(), Y.flatten(), torch.full((X.numel(),), z)], 1)
    d, _ = warp.splat(pts, torch.eye(4), K, (60, 80), spacing=step)
    assert torch.isfinite(d).all() and warp.fill_ratio(d) == pytest.approx(1.0)


def test_fill_ratio_tells_a_speckle_from_a_surface():
    solid = torch.full((40, 60), 2.0)
    assert warp.fill_ratio(solid) == pytest.approx(1.0)
    speckle = torch.full((40, 60), float("inf"))
    speckle[::2, ::2] = 2.0                                          # 1 px points, 2 px apart
    assert warp.fill_ratio(speckle) == pytest.approx(0.25, abs=0.02)
    part = torch.full((40, 60), float("inf"))
    part[10:30, 10:50] = 2.0                                         # solid, but only part of the view
    assert warp.fill_ratio(part) == pytest.approx(1.0)
    assert np.isnan(warp.fill_ratio(torch.full((8, 8), float("inf"))))


def test_spacing_of_a_cloud_merged_from_two_views():
    """Two copies of the same surface sampling (two overlapping views): the nearest neighbour is the near-duplicate,
    the 4th nearest is the sampling step (the splat size of the warp test)."""
    g = np.stack(np.meshgrid(np.arange(40.0), np.arange(40.0), indexing="ij"), -1).reshape(-1, 2) * 0.1
    a = np.c_[g, np.zeros(len(g))]
    P = np.concatenate([a, a + [0.003, 0.002, 0.0]])
    assert warp.median_spacing(P) < 0.01
    assert warp.median_spacing(P, k=4) == pytest.approx(0.1, rel=0.05)


def test_warp_test_rewards_the_right_depth():
    H, W = 60, 80
    K = torch.tensor([[60.0, 0, 40], [0, 60, 30], [0, 0, 1]], dtype=torch.float64)
    w_t = torch.eye(4, dtype=torch.float64)
    w_s = torch.eye(4, dtype=torch.float64)
    w_s[0, 3] = -0.3                                      # source camera 0.3 to the right

    def view(cx):                                         # a textured plane z = 3 seen from (cx, 0, 0)
        vv, uu = torch.meshgrid(torch.arange(H, dtype=torch.float64), torch.arange(W, dtype=torch.float64), indexing="ij")
        x, y = cx + 3 * (uu + 0.5 - 40) / 60, 3 * (vv + 0.5 - 30) / 60
        return 0.5 + 0.5 * torch.sin(7 * x[..., None] + torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64)) * \
            torch.cos(5 * y[..., None])

    img_t, img_s = view(0.0), view(0.3)
    depth = torch.full((H, W), 3.0, dtype=torch.float64)
    warped, valid = warp.backward_warp(depth, K, w_t, img_s, depth, K, w_s)
    assert 0.85 < float(valid.float().mean()) < 0.95                     # 6 columns have no source pixel
    err, n = warp.warp_error(img_t, warped, valid)
    assert n > 2000 and err < 0.01
    warped2, valid2 = warp.backward_warp(depth * 1.5, K, w_t, img_s, depth * 1.5, K, w_s)   # 2 px misplaced
    err2, _ = warp.warp_error(img_t, warped2, valid2)
    assert err2 > 0.02 and err2 > 5 * err


def test_roi_and_spacing():
    rng = np.random.default_rng(3)
    P = rng.uniform(0, 1, (5000, 3))
    box = warp.roi_box(P, 5, 95, 0.0)
    assert np.allclose(box[0], 0.05, atol=0.02) and np.allclose(box[1], 0.95, atol=0.02)
    assert 0.69 < warp.in_box(P, box).mean() < 0.77                    # 0.9 per axis -> 0.729
    g = np.stack(np.meshgrid(*[np.arange(10.0)] * 3, indexing="ij"), -1).reshape(-1, 3) * 0.1
    assert warp.median_spacing(g) == pytest.approx(0.1)


# ----------------------------------------------------------------------------- Gaussians
def test_init_splats_and_ply_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    xyz = rng.normal(size=(500, 3))
    rgb = rng.integers(0, 256, (500, 3)).astype(np.uint8)
    sp = gs.init_splats(xyz, rgb, sh_degree=3, opacity=0.1, max_points=300)
    assert sp["means"].shape == (300, 3) and sp["shN"].shape == (300, 15, 3)
    assert np.isfinite(sp["scales"]).all() and np.allclose(np.linalg.norm(sp["quats"], axis=1), 1, atol=1e-5)
    c = sp["sh0"][:, 0].astype(np.float64) * gs.SH_C0 + 0.5      # back to RGB (float32 storage: ~1e-7 off)
    assert c.min() >= -1e-6 and c.max() <= 1 + 1e-6
    assert float(torch.sigmoid(torch.tensor(sp["opacities"][0]))) == pytest.approx(0.1, rel=1e-5)
    sp["shN"][:, 2, 1] = 7.0
    n = gs.write_ply(tmp_path / "g.ply", sp)
    assert n == 3 + 3 + 3 + 45 + 1 + 3 + 4
    from plyfile import PlyData

    v = PlyData.read(str(tmp_path / "g.ply"))["vertex"]
    assert len(v.data) == 300 and np.allclose(v["f_rest_17"], 7.0)       # INRIA: channel-major (green, coeff. 2)
    back = gs.read_ply(tmp_path / "g.ply")
    for k in gs.PARAM_KEYS:
        assert np.allclose(back[k], sp[k]), k
    sp0 = gs.init_splats(xyz, rgb, sh_degree=0, max_points=50)
    gs.write_ply(tmp_path / "g0.ply", sp0)
    assert gs.read_ply(tmp_path / "g0.ply")["shN"].shape == (50, 0, 3)


def test_scene_scale():
    W = np.stack([np.eye(4)] * 3)
    W[1, 0, 3], W[2, 0, 3] = -1.0, 1.0                   # centres at x = 0, 1, -1
    assert gs.scene_scale(W) == pytest.approx(1.1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gsplat_training_and_test_camera_refinement_run():
    pytest.importorskip("gsplat")
    dev = torch.device("cuda")
    rng = np.random.default_rng(0)
    xyz = rng.uniform(-1, 1, (2000, 3)) * [1.0, 1.0, 0.2] + [0.0, 0.0, 4.0]
    rgb = rng.integers(0, 256, (2000, 3)).astype(np.uint8)
    K = np.array([[80.0, 0, 48], [0, 80, 32], [0, 0, 1]])
    w2c = np.stack([np.eye(4)] * 3)
    w2c[1, 0, 3], w2c[2, 1, 3] = 0.2, -0.2
    truth = gs.to_params(gs.init_splats(xyz, rgb, 0, 0.9, 10_000), dev)
    Kt = torch.as_tensor(K, dtype=torch.float32, device=dev)
    imgs = []
    with torch.no_grad():
        for w in w2c:
            im, _, _ = gs.render(truth, torch.as_tensor(w, dtype=torch.float32, device=dev), Kt, (64, 96), 0)
            imgs.append((im.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
    res = gs.train(imgs, np.stack([K] * 3), w2c, xyz + rng.normal(0, 0.02, xyz.shape), rgb, dev, steps=1000,
                   sh_degree=1, log=lambda m: None)
    h = res["history"]
    assert len(h["psnr"]) == 2 and h["psnr"][-1] > h["psnr"][0] and res["w2c"].shape == (3, 4, 4)
    params = {k: torch.as_tensor(v, device=dev) for k, v in res["params"].items()}
    w, info = gs.refine_pose(params, torch.as_tensor(res["w2c"][0], dtype=torch.float32, device=dev), Kt,
                             torch.as_tensor(imgs[0], device=dev).float() / 255, res["scene_scale"], steps=(20, 20),
                             sh_degree=1)
    assert np.isfinite(w).all() and info["l1_end"] <= info["l1_start"] + 1e-6
    # strong camera correction of the exploratory arms (ZOOM_DETAIL.md §5b): one Adam per photo, lr 1e-3 -> 1e-5
    res2 = gs.train(imgs, np.stack([K] * 3), w2c, xyz + rng.normal(0, 0.02, xyz.shape), rgb, dev, steps=300,
                    sh_degree=1, pose_lr=1e-3, pose_lr_final=1e-5, pose_per_camera=True, log=lambda m: None)
    moved = np.abs(res2["w2c"] - w2c).max()
    assert np.isfinite(res2["w2c"]).all() and res2["w2c"].shape == (3, 4, 4) and 0 < moved < 1
    assert len(res2["history"]["psnr"]) == 1 and res2["steps_done"] == 300


# ----------------------------------------------------------------------------- far + zoom layout (demo 3c)
def _jpg(path, f35, rng, focal_mm=None, lens=None, hw=(60, 80)):
    from PIL import Image

    ex = Image.Exif()
    ex[41989] = f35                                       # FocalLengthIn35mmFilm
    if focal_mm is not None:
        ex[0x920A] = focal_mm                             # FocalLength (physical, mm)
    if lens is not None:
        ex[0xA434] = lens                                 # LensModel
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((rng.random(tuple(hw) + (3,)) * 255).astype(np.uint8)).save(path, exif=ex)


def _far_zoom_photos(root, rng):
    """12 far photos; detail `shell`: 4 ladder spots (1x, 2x, 5x; the first 5x a main-camera crop) and 3 larger
    reference photos; detail `face`: 3 x 2x and 2 x 5x, no ladder photo, no reference."""
    for i in range(12):
        _jpg(root / "far" / f"IMG_{100 + i}.jpg", 24, rng, 6.765, "main")
    for k in range(4):
        n = 200 + 3 * k
        _jpg(root / "zoom" / "shell" / f"IMG_{n}.jpg", 24, rng, 6.765, "main")
        _jpg(root / "zoom" / "shell" / f"IMG_{n + 1}.jpg", 48, rng, 6.765, "main")
        _jpg(root / "zoom" / "shell" / f"IMG_{n + 2}.jpg", 120, rng, 6.765 if k == 0 else 15.66,
             "main" if k == 0 else "tele")
    for k in range(3):
        _jpg(root / "zoom" / "face" / f"IMG_{300 + k}.jpg", 48, rng, 6.765, "main")
    for k in range(2):
        _jpg(root / "zoom" / "face" / f"IMG_{310 + k}.jpg", 120, rng, 15.66, "tele")
    for k in range(3):
        _jpg(root / "reference" / "shell" / f"IMG_{400 + k}.jpg", 24, rng, 6.765, "main", hw=(120, 160))


def test_far_zoom_prepare_roles_holdout_and_subsets(tmp_path):
    rng = np.random.default_rng(0)
    _far_zoom_photos(tmp_path / "set" / "photos", rng)
    assert photos.far_zoom_root(tmp_path) == tmp_path / "set" / "photos"          # found one level down
    meta = photos.prepare(tmp_path, tmp_path / "work", max_size=40, max_size_reference=80)
    ps = photos.PhotoSet(tmp_path / "work")
    assert ps.layout == "farzoom"
    assert ps.role("IMG_100") == "far" and ps.role("IMG_200") == "ladder" and ps.role("IMG_201") == "zoom"
    assert ps.role("IMG_400") == "reference" and ps.detail("IMG_202") == "shell" and ps.detail("IMG_100") is None
    assert ps.level("IMG_201") == "2x" and ps.level("IMG_202") == "5x" and ps.zoom("IMG_311") == pytest.approx(5.0)
    assert ps.hw("IMG_400") == (60, 80) and ps.hw("IMG_100") == (30, 40)           # reference: larger copies
    assert ps.by_stem["IMG_202"]["main_camera_crop"] and not ps.by_stem["IMG_205"]["main_camera_crop"]
    assert ps.by_stem["IMG_205"]["lens_model"] == "tele" and ps.by_stem["IMG_205"]["focal_mm"] == pytest.approx(15.66)
    sub = meta["subsets"]
    # the rule: the middle photo (index n // 2 by name) per detail and zoomed lens; face's 5x has only 2 photos
    assert sub["targets"] == ["IMG_301", "IMG_207", "IMG_208"]
    assert sub["far_targets"] == ["IMG_104", "IMG_108"]
    assert set(sub["holdout"]) == {"IMG_301", "IMG_207", "IMG_208", "IMG_104", "IMG_108"}
    assert sub["far"] == [f"IMG_{i}" for i in (100, 101, 102, 103, 105, 106, 107, 109, 110, 111, 200, 203, 206, 209)]
    zoom_train = [f"IMG_{i}" for i in (201, 202, 204, 205, 210, 211, 300, 302, 310, 311)]
    assert sub["farzoom"] == sub["far"] + zoom_train and sub["train"] == sub["farzoom"]
    assert sub["reference"] == ["IMG_400", "IMG_401", "IMG_402"] and len(sub["all"]) == 12 + 12 + 5 + 3
    assert meta["details"]["shell"]["ladder"] == ["IMG_200", "IMG_203", "IMG_206", "IMG_209"]
    assert meta["details"]["face"]["reference"] == []
    assert any("face, 5x" in w for w in meta["warnings"]) and any("face: no reference" in w for w in meta["warnings"])
    assert any("detail shell" in line for line in photos.plan_lines(meta))


def test_far_zoom_prepare_stops_on_a_photo_in_the_wrong_folder(tmp_path):
    rng = np.random.default_rng(1)
    for i in range(3):
        _jpg(tmp_path / "far" / f"IMG_{i}.jpg", 24, rng)
    _jpg(tmp_path / "far" / "IMG_9.jpg", 48, rng)                    # a 2x photo among the far ones
    _jpg(tmp_path / "zoom" / "a" / "IMG_5.jpg", 48, rng)
    with pytest.raises(SystemExit, match="IMG_9.jpg: 2x"):
        photos.prepare(tmp_path, tmp_path / "work", max_size=40)


def test_far_zoom_virtual_views(tmp_path):
    """Both 3c controls: every zoomed training photo gets a view from the nearest far photo (the ladder photo of its
    spot) with its camera and size; subsets farvzoom / farczoom; re-running a kind replaces only its own views."""
    rng = np.random.default_rng(2)
    _far_zoom_photos(tmp_path / "photos", rng)
    photos.prepare(tmp_path / "photos", tmp_path / "work", max_size=40, max_size_reference=80)
    ps = photos.PhotoSet(tmp_path / "work")
    sub = ps.meta["subsets"]
    centre = {f"IMG_{100 + i}": (i - 20.0, 0.0, 0.0) for i in range(12)}        # far photos at x = -20 ... -9
    for k in range(4):                                                         # shell spots at x = 10 ... 13
        for j in range(3):
            centre[f"IMG_{200 + 3 * k + j}"] = (10.0 + k, 0.0, 0.0)
    for s in ("IMG_300", "IMG_301", "IMG_302", "IMG_310", "IMG_311"):
        centre[s] = centre["IMG_105"]                                          # face: from far photo IMG_105's spot
    stems = sorted(sub["farzoom"])
    images = {}
    for s in stems:
        T = np.eye(4)
        T[:3, 3] = -np.asarray(centre[s])                                      # every camera looks along +z
        images[s] = {"K": ps.K(s).tolist(), "w2c": T.tolist(), "hw": list(ps.hw(s))}
    sfm = tmp_path / "sfm"
    sfm.mkdir()
    (sfm / "model.json").write_text(json.dumps({"images": images}))
    g = np.stack(np.meshgrid(np.linspace(-30, 20, 26), np.linspace(-3, 3, 4), indexing="ij"), -1).reshape(-1, 2)
    xyz = np.c_[g, np.full(len(g), 10.0)]
    np.savez(sfm / "points.npz", xyz=xyz.astype(np.float32), rgb=np.zeros((len(xyz), 3), np.uint8),
             track_ptr=np.arange(len(xyz) + 1, dtype=np.int64) * len(stems),
             track_ids=np.tile(np.arange(len(stems), dtype=np.int32), len(xyz)), stems=np.asarray(stems))
    res = photos.add_virtual_zooms(tmp_path / "work", sfm, kind="v")
    zoomed = [s for s in sub["farzoom"] if ps.role(s) == "zoom"]
    assert [p["zoomed"] for p in res["pairs"]] == zoomed and res["source"] == "work"
    partner = {p["zoomed"]: p["partner"] for p in res["pairs"]}
    assert partner["IMG_201"] == partner["IMG_202"] == "IMG_200" and partner["IMG_311"] == "IMG_105"
    assert all(p["baseline_rel"] < 1e-9 and p["coverage"] == 1.0 and p["upsampling"] > 1 for p in res["pairs"])
    ps = photos.PhotoSet(tmp_path / "work")
    assert ps.subset("farvzoom") == ps.subset("far") + [f"{z}_v" for z in zoomed]
    assert ps.image("IMG_202_v").shape == (30, 40, 3) and ps.role("IMG_202_v") == "virtual"
    assert ps.detail("IMG_202_v") == "shell" and np.allclose(ps.K("IMG_202_v"), ps.K("IMG_202"))
    res_c = photos.add_virtual_zooms(tmp_path / "work", sfm, kind="c")
    assert res_c["source"] == "full" and all(p["coverage"] == 1.0 for p in res_c["pairs"])
    photos.add_virtual_zooms(tmp_path / "work", sfm, kind="v")                  # idempotent per kind
    ps = photos.PhotoSet(tmp_path / "work")
    assert sum(bool(r.get("virtual")) for r in ps.meta["photos"]) == 2 * len(zoomed)
    assert ps.subset("farczoom") == ps.subset("far") + [f"{z}_c" for z in zoomed]


def test_write_stereo_config(tmp_path):
    from da3.zoomdetail.colmap_io import write_stereo_config

    (tmp_path / "images").mkdir()
    for n in ("a.png", "b.png", "c.png"):
        (tmp_path / "images" / n).write_bytes(b"")
    keep = write_stereo_config(tmp_path / "stereo", ["a.png", "b.png", "x.png"],
                               {"a.png": ["b.png", "c.png", "x.png"], "b.png": []})
    assert keep == ["a.png", "b.png"]                                          # x.png is not in the workspace
    assert (tmp_path / "stereo" / "patch-match.cfg").read_text() == "a.png\nb.png, c.png\nb.png\n__auto__, 20\n"
    assert (tmp_path / "stereo" / "fusion.cfg").read_text() == "a.png\nb.png\n"


def test_region_scores_icp_and_pictures():
    from scipy.spatial.transform import Rotation

    g = np.stack(np.meshgrid(np.linspace(-0.5, 0.5, 200), np.linspace(-0.5, 0.5, 200), indexing="ij"), -1).reshape(-1, 2)
    ref = np.c_[g, 10 + 0.05 * np.sin(12 * g[:, 0]) * np.cos(9 * g[:, 1])]     # a bumpy patch at z ~ 10
    cams = []
    for x in (-0.5, 0.0, 0.5):                                                 # centres (x, 0, 0), looking along +z
        T = np.eye(4)
        T[0, 3] = -x
        cams.append(T)
    reg = refgeom.region_from_points("d", ref[::7], np.stack(cams))
    assert np.allclose(reg.R[2], [0, 0, 1]) and np.allclose(reg.R[1], [0, 1, 0]) and np.allclose(reg.R[0], [1, 0, 0])
    assert reg.contains(ref).mean() > 0.95
    assert refgeom.Region.from_json(reg.to_json()).diag == pytest.approx(reg.diag)
    s = refgeom.score_cloud(ref, ref, reg)
    assert all(v == pytest.approx(1.0) for v in s["fscore"].values()) and s["acc"] == pytest.approx(0.0, abs=1e-12)
    off = ref + [0.0, 0.0, 0.015 * reg.diag]                                   # 1.5% of the diagonal off the surface
    s2 = refgeom.score_cloud(off, ref, reg)
    assert s2["fscore"]["1%"] < 0.1 and s2["fscore"]["2%"] > 0.9
    assert refgeom.score_cloud(np.zeros((0, 3)), ref, reg)["recall"]["1%"] == 0.0
    # a small similarity is undone by the region ICP
    Rm = Rotation.from_rotvec([0.0, 0.03, 0.01]).as_matrix()
    moved = 1.02 * (ref - reg.centre) @ Rm.T + reg.centre + [0.0, 0.0, 0.04]   # 2.5-5.5 cm off the surface
    assert refgeom.score_cloud(moved, ref, reg)["fscore"]["0.5%"] < 0.2
    sc, R, t, info = refgeom.icp_region(moved, ref, reg)
    back = refgeom.apply_sim3(moved, sc, R, t)
    s3 = refgeom.score_cloud(back, ref, reg)
    assert info["ok"] and info["scale"] < 1.0 and s3["fscore"]["1%"] > 0.95 and s3["fscore"]["0.5%"] > 0.8
    assert refgeom.thinned_count(ref, reg) > 20_000
    img, dep = refgeom.ortho_image(ref, np.full((len(ref), 3), 200, np.uint8), reg, width=64)
    assert img.shape[1] == 64 and np.isfinite(dep).mean() > 0.9 and refgeom.relief(dep).shape == img.shape
    K = np.array([[100.0, 0, 50], [0, 100, 50], [0, 0, 1]])
    assert refgeom.pixel_footprint(np.eye(4), K, (100, 100), [0, 0, 10]) == pytest.approx(0.1)
    assert refgeom.pixel_footprint(np.eye(4), K, (100, 100), [0, 0, -1]) is None
    assert refgeom.pixel_footprint(np.eye(4), K, (100, 100), [8, 0, 10]) is None              # outside the image


def test_sign_tests_and_geometry_rule():
    st = refgeom.sign_test(7, 1)
    assert st["p_gain"] == pytest.approx(9 / 256) and st["p_loss"] == pytest.approx(255 / 256)
    assert refgeom.min_wins(8) == 7 and refgeom.min_wins(10) == 9 and refgeom.min_wins(4) is None
    p = refgeom.paired_sign([0.1, 0.2, 0.3, np.nan, 0.5], [0.2, 0.3, 0.3, 0.1, 0.4], lower_is_better=True)
    assert (p["wins"], p["losses"], p["ties_or_missing"]) == (2, 1, 2)
    assert refgeom.verdict_sign(refgeom.sign_test(8, 0)) == "gain"
    assert refgeom.verdict_sign(refgeom.sign_test(0, 8)) == "loss"
    assert refgeom.verdict_sign(refgeom.sign_test(5, 3)) == "no clear difference"
    x = {"a": 0.5, "b": 0.6, "c": 0.7, "d": 0.8}
    assert refgeom.verdict_units(x, {k: v - 0.1 for k, v in x.items()})["verdict"] == "gain"
    assert refgeom.verdict_units(x, {k: v + 0.1 for k, v in x.items()})["verdict"] == "loss"
    assert refgeom.verdict_units(x, {"a": 0.4, "b": 0.7, "c": 0.8, "d": 0.9})["verdict"] == "no gain"
    assert refgeom.verdict_units(x, {"a": 0.4, "b": 0.5, "c": 0.6, "d": 0.9})["verdict"] == "undecided"
    assert refgeom.verdict_units({"a": 1.0}, {"a": 0.0})["verdict"].startswith("too few")
