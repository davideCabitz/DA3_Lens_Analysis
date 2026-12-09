"""Enhancement #7 zoom_residual and the shared zoom-training pieces (src/da3/zoomtrain): CPU only, random-init models."""

import json
import random

import cv2
import numpy as np
import pytest
import torch
from helpers import tiny_model
from test_zoomnest import _plan, _write_images

from da3.data.canonical import CanonicalScene, write_scene
from da3.enhancements.zoom_residual import (ARMS, ResidualHead, ZoomResidual, ZoomResidualSpec, apply_delta,
                                            log_focal_ratio, taper, zoom_grid_coords, zoom_loss)
from da3.zoomtrain import PairConfig, ZoomPairSampler, crop_K, fit14, make_group, split_scenes
from da3.zoomtrain.pairs import render_box

SMALL = PairConfig(wide_area=56 * 70, zoom_side=56, zoom_min=2.0, zoom_max=3.0, n_wide_min=2, n_wide_max=3,
                   max_frame_gap=2, min_valid=0.5)


def _texture(h, w, seed):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (h // 4, w // 4, 3), dtype=np.uint8)
    img = cv2.resize(base, (w, h), interpolation=cv2.INTER_NEAREST)
    return np.clip(img.astype(int) + rng.integers(-40, 40, (h, w, 3)), 0, 255).astype(np.uint8)


def _scene(root, name="s0", n=5, h=240, w=320, seed=0):
    K = np.array([[200.0, 0, w / 2], [0, 200.0, h / 2], [0, 0, 1]])
    frames = []
    for i in range(n):
        c2w = np.eye(4)
        c2w[0, 3] = 0.1 * i
        yy = np.arange(h, dtype=np.float32)[:, None]
        depth = np.broadcast_to(3.0 + yy / h + 0.2 * i, (h, w)).copy()
        frames.append({"name": f"{i:06d}", "rgb": _texture(h, w, seed + i), "depth": depth, "K": K, "c2w": c2w})
    write_scene(root / name, frames, depth_unit=0.001, max_side=None)
    return root / name


# ----------------------------------------------------------------------------- pairs
def test_fit14_and_K_maps():
    assert all(v % 14 == 0 for v in fit14(480, 640, 252 * 252))
    h, w = fit14(375, 1242, 63504)
    assert h % 14 == 0 and w % 14 == 0 and abs(h * w - 63504) / 63504 < 0.2
    K = np.array([[100.0, 0, 50], [0, 100.0, 40], [0, 0, 1]])
    Kc = crop_K(K, (10, 20, 30, 30), (60, 60))         # 2x zoom of a 30 px box
    assert np.allclose(Kc[0, 0], 200.0) and np.allclose(Kc[:2, 2], [(50 - 10) * 2, (40 - 20) * 2])


def test_group_geometry_is_exact(tmp_path):
    sc = CanonicalScene(_scene(tmp_path))
    g = make_group(sc, [0, 1], SMALL, random.Random(0), zoom=2.5)
    assert g is not None and g["wide"].shape[1:3] == g["wide_gt"].shape[1:]
    Hw, Ww = g["wide"].shape[1:3]
    x0, y0, bw, bh = g["box"]
    sx, sy = Ww / 320.0, Hw / 240.0
    Hm = g["zoom_to_wide"]
    corners = np.array([[0, 0, 1], [56, 56, 1]], np.float64) @ Hm.T
    assert np.allclose(corners[:, :2] / corners[:, 2:], [[x0 * sx, y0 * sy], [(x0 + bw) * sx, (y0 + bh) * sy]])
    # GT on the zoom grid = the native GT of the box (depth is constant along rows: compare rows)
    _, d = sc.load(0)
    zr = (np.arange(56) + 0.5) * bh / 56 + y0
    assert np.allclose(g["zoom_gt"][:, 0], d[np.floor(zr).astype(int), x0], atol=2e-3)
    assert np.isclose(g["zoom"], 240.0 / bh) and np.isclose(g["native_over_wide"], 1 / sy)
    # the virtual view is the wide image's box: rendering the whole wide image back gives the wide image
    full = render_box(g["wide"][0], (0, 0, Ww, Hh := Hw), (Hh, Ww))
    assert np.abs(full.astype(int) - g["wide"][0].astype(int)).max() <= 1


def test_virtual_zoom_has_less_detail_than_real(tmp_path):
    sc = CanonicalScene(_scene(tmp_path))
    g = make_group(sc, [0, 1], SMALL, random.Random(1), zoom=2.0)
    hf = lambda a: np.abs(np.diff(a.astype(float), axis=1)).mean()     # noqa: E731
    assert hf(g["zoom_virtual"]) < 0.8 * hf(g["zoom_real"])


def test_sampler_is_deterministic_and_split_disjoint(tmp_path):
    paths = [_scene(tmp_path, f"s{i}", seed=10 * i) for i in range(5)]
    tr, va = split_scenes(paths, 0.2, 0)
    assert len(va) == 1 and not set(tr) & set(va) and set(tr) | set(va) == {str(p) for p in paths}
    s = ZoomPairSampler(tr, SMALL, seed=3, names=["a"] * len(tr))
    g1, g2, g3 = s.group(7), s.group(7), s.group(8)
    assert np.array_equal(g1["zoom_real"], g2["zoom_real"]) and g1["scene"] == g2["scene"] and g1["source"] == "a"
    assert not (np.array_equal(g1["zoom_real"], g3["zoom_real"]) and g1["scene"] == g3["scene"])
    assert SMALL.zoom_min - 0.1 <= g1["zoom"] <= SMALL.zoom_max + 0.1


# ----------------------------------------------------------------------------- head / model
def test_taper_and_zero_init():
    t = taper(64, 64, 16)
    assert t[0, 0] < 0.01 and t[32, 32] == 1.0 and (t >= 0).all() and (t <= 1).all()
    h = ResidualHead(16, widths=(8, 8, 8, 8), proj=8)
    out = h(torch.rand(2, 3, 50, 60), torch.randn(2, 1, 50, 60), torch.randn(2, 1, 50, 60), torch.randn(2, 16, 4, 5),
            torch.randn(2, 16, 4, 5), torch.zeros(2))
    assert out.shape == (2, 1, 50, 60) and torch.count_nonzero(out) == 0
    torch.nn.init.normal_(h.out.weight, std=1.0)
    out = h(torch.rand(1, 3, 50, 60), torch.randn(1, 1, 50, 60), torch.zeros(1, 1, 50, 60), torch.randn(1, 16, 4, 5),
            torch.randn(1, 16, 4, 5), torch.zeros(1))
    assert out.abs().max() <= h.delta_max + 1e-6 and out.abs().max() > 0 and out[..., 0, 0].abs().max() < 1e-2


def test_grid_coords_and_focal_ratio():
    K = torch.tensor([[[100.0, 0, 40], [0, 100.0, 30], [0, 0, 1]]], dtype=torch.float64)
    Kz = torch.from_numpy(crop_K(K[0].numpy(), (20, 10, 40, 30), (60, 80)))[None]
    Hm = K @ torch.linalg.inv(Kz)
    assert torch.isclose(log_focal_ratio(Hm), torch.log(torch.tensor(2.0, dtype=torch.float64)), atol=1e-9).all()
    wide = torch.rand(1, 1, 60, 80, dtype=torch.float64)
    g = zoom_grid_coords(torch.eye(3, dtype=torch.float64)[None], (60, 80), (60, 80))
    back = torch.nn.functional.grid_sample(wide, g, mode="bilinear", align_corners=False)
    assert torch.allclose(back, wide, atol=1e-9)


def _toy_group(tmp_path):
    sc = CanonicalScene(_scene(tmp_path))
    return make_group(sc, [0, 1, 2], SMALL, random.Random(2), zoom=2.0)


def test_untrained_model_returns_the_wide_depth(tmp_path):
    from da3.enhancements.zoom_residual.trainer import to_tensors

    m = tiny_model("da3-small")
    net = ZoomResidual(m)
    t = to_tensors(_toy_group(tmp_path), "real", "cpu")
    out = net(t["wide"], t["zoom"], t["z2w"], amp=False)
    assert torch.count_nonzero(out["delta"]) == 0 and torch.equal(out["d_final"], out["d_wide"])
    assert out["valid"].float().mean() > 0.9
    assert not any(p.requires_grad for p in m.parameters())
    assert set(net.state_dict()) == {"head." + k for k in net.head.state_dict()}   # DA3 never saved with the head


def test_loss_is_scale_free_and_trains_the_head(tmp_path):
    d = torch.rand(1, 1, 20, 20) + 1.0
    gt = (3.0 * d)[:, 0]
    r = zoom_loss(d, d, gt, torch.ones_like(d, dtype=torch.bool))
    assert r["l1"] < 1e-6 and r["grad"] < 1e-6 and r["l1_wide"] < 1e-6
    from da3.enhancements.zoom_residual.trainer import group_loss

    torch.manual_seed(0)
    m = tiny_model("da3-small")
    net = ZoomResidual(m, widths=(8, 8, 8, 8), proj=8)
    g = _toy_group(tmp_path)
    opt = torch.optim.Adam(net.head.parameters(), lr=3e-3)
    first = None
    for _ in range(25):
        r = group_loss(net, g, "real", "cpu", amp=False, alpha=1.0)
        first = first if first is not None else float(r["loss"].detach())
        opt.zero_grad()
        r["loss"].backward()
        opt.step()
    assert float(r["loss"].detach()) < first and r["delta_abs"] > 0


def test_apply_delta_is_identity_where_the_zoom_does_not_see():
    z1 = np.full(100, 2.0)
    pts = np.stack(np.meshgrid(np.arange(10) + 0.5, np.arange(10) + 0.5), -1).reshape(-1, 2)
    delta = np.full((20, 20), 0.05)
    f2z = np.array([[4.0, 0, -20.0], [0, 4.0, -20.0], [0, 0, 1]])      # the zoom sees frame px 5..10
    out = apply_delta(z1, delta, f2z, pts)
    inside = (pts >= 5.5).all(1) & (pts <= 9.5).all(1)
    assert np.allclose(out[inside], 2.0 * np.exp(0.05)) and np.array_equal(out[(pts < 4).any(1)], z1[(pts < 4).any(1)])
    assert np.array_equal(apply_delta(z1, np.zeros((20, 20)), f2z, pts), z1)


# ----------------------------------------------------------------------------- spec
def test_spec_roundtrip():
    s = ZoomResidualSpec.parse("arm=zr_gtcam_virtual,plan=/p.json,ckpt=/h.pt,delta_max=0.05")
    assert s.virtual and s.gtcam and ZoomResidualSpec.parse(s.to_text()) == s
    assert not ZoomResidualSpec().virtual and set(ARMS) == {"zr", "zr_virtual", "zr_gtcam", "zr_gtcam_virtual"}
    for bad in ("arm=nope", "nope=1", "delta_max=0"):
        with pytest.raises(ValueError):
            ZoomResidualSpec.parse(bad)


# ----------------------------------------------------------------------------- adapter
@pytest.mark.parametrize("arm", ARMS)
def test_no_zoomed_photo_is_bit_identical_to_the_original_adapter(tmp_path, arm):
    from da3.enhancements.zoom_residual.adapter import ZoomResidualAPI
    from da3.eval.bench_adapter import OursAsOfficialAPI

    files = _write_images(tmp_path)
    m = tiny_model("da3-small")
    ref = OursAsOfficialAPI(m, "cpu", process_res=98).predict(files)
    pred = ZoomResidualAPI(m, "cpu", spec=ZoomResidualSpec(arm=arm, res=98)).predict(files)
    for k in ("depth", "conf", "extrinsics", "intrinsics"):
        assert np.array_equal(ref[k], pred[k]), k


def test_zoomed_scene_residual_moves_only_its_source_frame(tmp_path):
    from da3.enhancements.zoom_residual.adapter import ZoomResidualAPI
    from da3.enhancements.zoomnest import ZoomNestSpec
    from da3.enhancements.zoomnest.adapter import META_FILE, ZoomNestAPI

    files = _write_images(tmp_path)
    plan = _plan(tmp_path, files)
    m = tiny_model("da3-small")
    ref = {a: ZoomNestAPI(m, "cpu", spec=ZoomNestSpec(arm=b, res=98, plan=plan)).predict(files)
           for a, b in (("zr", "released"), ("zr_gtcam", "zoomnest_gtcam"))}
    # an untrained head: level 1 exactly (with GT cameras for *_gtcam), and no level-2 pass
    for arm in ARMS:
        api = ZoomResidualAPI(m, "cpu", spec=ZoomResidualSpec(arm=arm, res=98, plan=plan))
        p = api.inference(files, export_dir=str(tmp_path / f"u_{arm}"))
        meta = dict(np.load(tmp_path / f"u_{arm}" / "exports" / META_FILE))
        base = ref[arm.replace("_virtual", "")]
        assert "l2_src" not in meta and np.array_equal(p["extrinsics"], base["extrinsics"])
        assert np.array_equal(p["depth"], meta["depth1"][:4])
    # a head with a non-zero output: the zoom's source frame (1) changes, nothing else; real != virtual
    ck = tmp_path / "head.pt"
    h = ZoomResidual(m, delta_max=0.1, taper_px=4).head
    torch.manual_seed(1)
    torch.nn.init.normal_(h.out.weight, std=0.5)
    torch.nn.init.constant_(h.out.bias, 0.3)
    torch.save({"head": h.state_dict()}, ck)
    preds = {}
    for arm in ("zr", "zr_virtual"):
        api = ZoomResidualAPI(m, "cpu", spec=ZoomResidualSpec(arm=arm, res=98, plan=plan, ckpt=str(ck), taper_px=4))
        preds[arm] = api.inference(files, export_dir=str(tmp_path / arm))
        meta = dict(np.load(tmp_path / arm / "exports" / META_FILE))
        moved = [i for i in range(4) if not np.array_equal(preds[arm]["depth"][i], meta["depth1"][i])]
        assert moved == [1] and list(meta["zr_src"]) == [1] and np.abs(meta["zr_delta"]).max() <= 0.1 + 1e-6
        assert np.array_equal(preds[arm]["extrinsics"], ref["zr"]["extrinsics"])
    assert not np.array_equal(preds["zr"]["depth"][1], preds["zr_virtual"]["depth"][1])


# ----------------------------------------------------------------------------- trainer / runtime
def _train_cfg(tmp_path):
    for i in range(5):
        _scene(tmp_path / "data", f"s{i}", seed=10 * i)
    return {"experiment": "t", "seed": 0, "out_dir": str(tmp_path / "runs"), "model": {"preset": "da3-small"},
            "data": {"sources": [{"name": "toy", "root": str(tmp_path / "data"), "weight": 1.0}],
                     "val_fraction": 0.2, "split_seed": 0},
            "pairs": {k: getattr(SMALL, k) for k in SMALL.__dataclass_fields__},
            "head": {"delta_max": 0.1, "taper_px": 4, "proj": 8, "widths": [8, 8, 8, 8]}, "loss": {"alpha": 1.0},
            "train": {"steps": 3, "groups_per_step": 2, "lr": 1e-3, "warmup": 1, "min_lr_ratio": 0.1,
                      "weight_decay": 0.0, "grad_clip": 1.0, "amp": False, "budget_h": 1.0, "ckpt_every_min": 30,
                      "log_every": 1, "workers": 0},
            "val": {"groups": 4, "seed": 1, "every_min": 600}}


def test_train_saves_resumes_and_validates(tmp_path):
    from da3.enhancements.zoom_residual.trainer import evaluate, load_head, samplers, train

    cfg = _train_cfg(tmp_path)
    m = tiny_model("da3-small")
    run = tmp_path / "runs" / "real"
    # CPU test: pin the device, or on a GPU machine train() moves the shared tiny model to cuda and the
    # CPU evaluation below fails with an input / weight device mismatch
    res = train(cfg, "real", run, model=m, log=lambda *_: None, steps=2, device="cpu")
    assert res == {"step": 2, "steps": 2, "status": "done"} and (run / "head.pt").exists() and (run / "last.pt").exists()
    st = torch.load(run / "head.pt", weights_only=False)
    assert set(st["head"]) == set(ZoomResidual(m, proj=8, widths=(8, 8, 8, 8)).head.state_dict())
    res = train(cfg, "real", run, model=m, log=lambda *_: None, device="cpu")   # resumes at step 2, runs to 3
    assert res["step"] == 3 and len((run / "log.jsonl").read_text().splitlines()) == 3
    _, va = samplers(cfg, 0)
    net = ZoomResidual(m, delta_max=0.1, taper_px=4, proj=8, widths=(8, 8, 8, 8))
    zero = evaluate({"zero": (net, "real")}, va, 2, "cpu", amp=False)
    assert all(r["zero"]["grad"] == r["wide"]["grad"] and r["zero"]["l1"] == r["wide"]["l1"] for r in zero)
    load_head(net, run / "head.pt")
    rows = evaluate({"real": (net, "real"), "real_on_virtual": (net, "virtual")}, va, 2, "cpu", amp=False)
    assert all({"real", "real_on_virtual", "wide"} <= set(r) for r in rows)


def test_clock():
    from da3.zoomtrain import Clock

    c = Clock(budget_h=1.0, ckpt_every_min=30.0, t0=0.0)
    assert c.out_of_time() and Clock(0.0).out_of_time() is False


# ----------------------------------------------------------------------------- gate R0 logic
def _rows(vals, n_groups=2):
    """vals: {(source, scene): (wide, real, virtual)} grad values (l1 = grad / 10)."""
    rows = []
    for (src, sc), (w, r, v) in vals.items():
        for _ in range(n_groups):
            row = {"scene": sc, "source": src, "zoom": 2.5, "native_over_wide": 2.0}
            for k, x in (("wide", w), ("real", r), ("virtual", v)):
                row[k] = {"grad": x, "l1": x / 10, "delta_abs": 0.0 if k == "wide" else 0.01, "n": 100}
            rows.append(row)
    return rows


def test_gate_r0_logic():
    import sys
    from pathlib import Path

    import yaml

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import zoom_residual_eval as zr

    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "zoom_residual_analysis.yaml").read_text())
    cfg["bootstrap"]["n"] = 300
    rng = np.random.default_rng(0)
    good = {(s, f"{s}/{i}"): (1.0 + 0.1 * rng.random(), 0.8 + 0.02 * rng.random(), 0.95 + 0.02 * rng.random())
            for s in ("tartanair", "vkitti2") for i in range(8)}
    res = zr.r0(_rows(good), cfg, {"real": {"step": 5}, "virtual": {"step": 5}})
    assert res["a"]["decision"] == "PASS" and res["b"]["decision"] == "PASS" and res["c"]["holds"]
    assert res["decision"] == "PASS"
    assert zr.r0(_rows(good), cfg, {"real": {"step": 5}, "virtual": {"step": 4}})["decision"] == "INVALID"
    # the virtual control as good as the real head: b fails or is inconclusive, R0 is not PASS
    same = {k: (w, r, r) for k, (w, r, _) in good.items()}
    assert zr.r0(_rows(same), cfg)["decision"] != "PASS"
    worse = {k: (w, 1.2 * w, 1.1 * w) for k, (w, _, _) in good.items()}
    assert zr.r0(_rows(worse), cfg)["decision"] == "FAIL"
    assert json.dumps(zr.descriptive(_rows(good)))
