"""Enhancement #9 zoom_tto: CPU only, random-init models for the adapter; an analytic textured plane for the optimiser."""

import json

import numpy as np
import pytest
import torch
from helpers import tiny_model
from test_zoomnest import _plan, _write_images

from da3.enhancements.zoom_tto import ARMS, TTOConfig, ZoomTTOSpec, census, optimize, so3_exp


def _texture(x, y):
    """Smooth, rich texture on the world plane (values in [0, 1])."""
    v = (0.5 + 0.18 * np.sin(7.1 * x + 1.3) * np.cos(5.3 * y) + 0.14 * np.sin(17.0 * x - 11.0 * y)
         + 0.1 * np.cos(23.0 * y + 3.0 * x) + 0.06 * np.sin(41.0 * x + 29.0 * y))
    return np.clip(v, 0, 1)


def _render(K, w2c, hw, depth_plane=5.0):
    """Image of the plane Z = depth_plane (world) seen by a pinhole camera (rotation identity)."""
    H, W = hw
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.stack([xx + 0.5, yy + 0.5, np.ones_like(xx, dtype=float)], -1) @ np.linalg.inv(K).T
    C = -w2c[:3, 3]
    t = (depth_plane - C[2]) / r[..., 2]
    X, Y = C[0] + t * r[..., 0], C[1] + t * r[..., 1]
    g = _texture(X, Y)
    return np.repeat(g[..., None], 3, -1).astype(np.float32), t * r[..., 2]


def _K(f, hw):
    return np.array([[f, 0, hw[1] / 2.0], [0, f, hw[0] / 2.0], [0, 0, 1.0]])


def _w2c(cx):
    T = np.eye(4)
    T[0, 3] = -cx
    return T


def test_census_and_so3():
    g = torch.rand(1, 20, 24)
    c = census(g, 3, 0.02)
    assert c.shape == (48, 20, 24) and torch.equal(census(g, 3, 0.02), c)
    assert (census(g + 0.3, 3, 0.02) - c).abs().max() < 1e-5          # invariant to a brightness offset
    R = so3_exp(torch.tensor([0.1, -0.2, 0.3]))
    assert torch.allclose(R @ R.T, torch.eye(3), atol=1e-6) and torch.allclose(so3_exp(torch.zeros(3)), torch.eye(3))


def test_optimize_recovers_a_depth_bump_and_keeps_the_border():
    hz = (64, 80)
    Kz = _K(160.0, hz)
    img, d_true = _render(Kz, np.eye(4), hz)
    nbrs = []
    for cx in (-0.6, 0.6, 0.0):
        hw = (96, 120)
        K = _K(120.0, hw)
        T = _w2c(cx) if cx else np.array([[1, 0, 0, 0], [0, 1, 0, 0.5], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        im, _ = _render(K, T, hw)
        nbrs.append({"img": torch.from_numpy(im).permute(2, 0, 1), "K": torch.tensor(K, dtype=torch.float32),
                     "w2c": torch.tensor(T, dtype=torch.float32), "feat": None})
    yy, xx = np.mgrid[0:hz[0], 0:hz[1]]
    bump = 0.06 * np.exp(-(((xx - 40) / 14.0) ** 2 + ((yy - 32) / 12.0) ** 2))
    d_init = d_true * np.exp(bump)
    rays = np.stack([xx + 0.5, yy + 0.5, np.ones_like(xx, dtype=float)], -1) @ np.linalg.inv(Kz).T
    cfg = TTOConfig(grid=4, iters=80, lr=0.05, delta_max=0.1, taper_px=6, tv=0.01, w_feat=0.0)
    delta, info = optimize(torch.from_numpy(img).permute(2, 0, 1), torch.tensor(d_init, dtype=torch.float32),
                           torch.tensor(rays, dtype=torch.float32), torch.eye(4), nbrs, cfg)
    err0 = np.abs(bump).mean()
    err1 = np.abs(bump + delta.numpy()).mean()
    assert info["cost1"] < info["cost0"] and err1 < 0.6 * err0, (err0, err1, info)
    assert float(delta[0].abs().max()) < 1e-6 and float(delta[:, 0].abs().max()) < 1e-6     # boundary clamp
    d0, i0 = optimize(torch.from_numpy(img).permute(2, 0, 1), torch.tensor(d_init, dtype=torch.float32),
                      torch.tensor(rays, dtype=torch.float32), torch.eye(4), nbrs,
                      TTOConfig(iters=0, taper_px=6, w_feat=0.0))
    assert torch.count_nonzero(d0) == 0 and i0["iters"] == 0


def test_pose_refinement_runs_and_stays_small():
    hz = (48, 64)
    Kz = _K(120.0, hz)
    img, d = _render(Kz, np.eye(4), hz)
    K = _K(90.0, (72, 96))
    im, _ = _render(K, _w2c(0.5), (72, 96))
    nb = [{"img": torch.from_numpy(im).permute(2, 0, 1), "K": torch.tensor(K, dtype=torch.float32),
           "w2c": torch.tensor(_w2c(0.5), dtype=torch.float32), "feat": None}]
    yy, xx = np.mgrid[0:hz[0], 0:hz[1]]
    rays = np.stack([xx + 0.5, yy + 0.5, np.ones_like(xx, dtype=float)], -1) @ np.linalg.inv(Kz).T
    _, info = optimize(torch.from_numpy(img).permute(2, 0, 1), torch.tensor(d, dtype=torch.float32),
                       torch.tensor(rays, dtype=torch.float32), torch.eye(4), nb,
                       TTOConfig(iters=10, taper_px=4, w_feat=0.0, pose_refine=True))
    assert info["pose_xi"] is not None and np.abs(info["pose_xi"]).max() < 0.05


def test_spec():
    s = ZoomTTOSpec.parse("arm=zt_gtcam_virtual,plan=/p.json,iters=40")
    assert s.virtual and s.gtcam and ZoomTTOSpec.parse(s.to_text()) == s
    assert not s.tto().pose_refine and ZoomTTOSpec(arm="zt").tto().pose_refine
    assert ZoomTTOSpec(arm="zt", pose_refine=0).tto().pose_refine is False
    for bad in ("arm=x", "nope=1", "iters=-1"):
        with pytest.raises(ValueError):
            ZoomTTOSpec.parse(bad)


@pytest.mark.parametrize("arm", ARMS)
def test_no_zoomed_photo_is_bit_identical(tmp_path, arm):
    from da3.enhancements.zoom_tto.adapter import ZoomTTOAPI
    from da3.eval.bench_adapter import OursAsOfficialAPI

    files = _write_images(tmp_path)
    m = tiny_model("da3-small")
    ref = OursAsOfficialAPI(m, "cpu", process_res=98).predict(files)
    pred = ZoomTTOAPI(m, "cpu", spec=ZoomTTOSpec(arm=arm, res=98)).predict(files)
    for k in ("depth", "conf", "extrinsics", "intrinsics"):
        assert np.array_equal(ref[k], pred[k]), k


def test_zoomed_scene_moves_only_the_source_frame(tmp_path):
    from da3.enhancements.zoom_tto.adapter import ZoomTTOAPI
    from da3.enhancements.zoomnest.adapter import META_FILE

    files = _write_images(tmp_path)
    plan = _plan(tmp_path, files)
    m = tiny_model("da3-small")
    for arm in ("zt_gtcam", "zt_gtcam_virtual", "zt"):
        p0 = ZoomTTOAPI(m, "cpu", spec=ZoomTTOSpec(arm=arm, res=98, plan=plan, iters=0, nbr_res=140, taper_px=4)
                        ).inference(files, export_dir=str(tmp_path / f"{arm}_0"))
        meta0 = dict(np.load(tmp_path / f"{arm}_0" / "exports" / META_FILE))
        assert np.array_equal(p0["depth"], meta0["depth1"][:4])                     # iters = 0: level 1 exactly
        p = ZoomTTOAPI(m, "cpu", spec=ZoomTTOSpec(arm=arm, res=98, plan=plan, iters=5, lr=0.5, nbr_res=140,
                                                  taper_px=4)).inference(files, export_dir=str(tmp_path / arm))
        meta = dict(np.load(tmp_path / arm / "exports" / META_FILE))
        info = json.loads(str(meta["zt_info"]))
        assert list(meta["zt_src"]) == [1] and info[0]["src"] == 1
        if "gtcam" in arm:
            assert info[0]["nbrs"] and info[0]["iters"] == 5 and np.abs(meta["zt_delta"]).max() > 0
        elif not info[0]["nbrs"]:                    # random-model cameras: no neighbour sees it -> level 1 kept
            assert np.array_equal(p["depth"], meta["depth1"][:4])
        moved = [i for i in range(4) if not np.array_equal(p["depth"][i], meta["depth1"][i])]
        assert set(moved) <= {1} and np.abs(meta["zt_delta"]).max() <= 0.1 + 1e-6
        assert np.array_equal(p["extrinsics"], p0["extrinsics"])


def test_residual_depth_at_matches_the_export_and_t0_logic(tmp_path):
    import sys
    from pathlib import Path

    import yaml

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import zoom_views_eval as zv

    d1 = np.full((10, 12), 2.0, np.float32)
    f2z = np.array([[2.0, 0, -4.0], [0, 2.0, -4.0], [0, 0, 1]])           # export px 2..10 -> zoom px 0..16
    delta = np.full((16, 16), 0.05, np.float32)
    pts = np.array([[12.0, 12.0], [2.0, 2.0]])                            # full res (20 x 24) = export (6, 6), (1, 1)
    z = zv.residual_depth_at(pts, 0, (20, 24), d1, [0], [f2z], [np.pad(delta, ((0, 4), (0, 4)))], [(16, 16)])
    assert np.isclose(z[0], 2.0 * np.exp(0.05)) and np.isclose(z[1], 2.0)
    assert np.isclose(zv.residual_depth_at(pts, 1, (20, 24), d1, [0], [f2z], [delta])[0], 2.0)  # other frame
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "zoom_tto_analysis.yaml").read_text())
    rng = np.random.default_rng(0)

    def views(fac):
        rows = []
        for d in ("eth3d", "hiroom"):
            for i in range(8):
                l1 = 1.0 + 0.1 * rng.random()
                rows.append({"data": d, "scene": f"s{i}", "pairs": [
                    {"own": True, "variants": {"level1": {"grad": l1, "abs_rel": 0.1},
                                               "residual": {"grad": fac * l1, "abs_rel": 0.1}}}]})
        return [{"rows": rows}]

    real, virt = views(0.85), views(0.97)
    from da3.zoomtrain.gates import evaluate

    tabs = {"real": zv.scene_table(real, "residual", "grad"), "virtual": zv.scene_table(virt, "residual", "grad"),
            "level1": zv.scene_table(real, "level1", "grad")}
    res = evaluate(lambda arm, metric: tabs[arm] if metric == "grad" else zv.scene_table(
        real if arm != "virtual" else virt, "level1" if arm == "level1" else "residual", metric), cfg["gate"]["gates"], 200)
    assert res["decision"] == "PASS" and len(tabs["real"]) == 16
    import subprocess

    for name, v in (("r.json", real), ("v.json", virt)):
        (tmp_path / name).write_text(json.dumps(v[0]))
    out = subprocess.run([sys.executable, str(Path(zv.__file__)), "analyse", "--config",
                          str(Path(__file__).resolve().parents[1] / "configs" / "zoom_tto_analysis.yaml"),
                          "--real", str(tmp_path / "r.json"), "--virtual", str(tmp_path / "v.json"),
                          "--out-dir", str(tmp_path / "out")], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert json.loads((tmp_path / "out" / "gates.json").read_text()) == {"T0": "PASS"}
