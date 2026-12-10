"""Enhancement #8 ray_lora: CPU only, random-init models (tests/helpers.tiny_model)."""

import random

import numpy as np
import pytest
import torch
from helpers import tiny_model
from test_zoom_residual import SMALL, _scene, _train_cfg
from test_zoomnest import _plan, _write_images

from da3.data.canonical import CanonicalScene
from da3.enhancements.ray_lora import (ARMS, LoRAConv1x1, RayEmbed, RayLoraConfig, RayLoraSpec, attach, enabled,
                                       load_adapter, released, save_adapter, set_rays, trainable)
from da3.enhancements.ray_lora import group as G
from da3.model import normalize_images
from da3.zoomtrain import make_group
from da3.zoomtrain.gates import decide, evaluate

LIKE = SMALL.__class__(**{**{k: getattr(SMALL, k) for k in SMALL.__dataclass_fields__}, "zoom_like_wide": True})


def _imgs(S=3, H=56, W=70, seed=0):
    g = torch.Generator().manual_seed(seed)
    return normalize_images(torch.rand(1, S, 3, H, W, generator=g))


def _K(S=3, H=56, W=70, f=60.0):
    K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    return K.expand(1, S, 3, 3).clone()


def _perturb(model, std=0.05):
    torch.manual_seed(3)
    with torch.no_grad():
        for n, p in trainable(model).items():
            if "lora_B" in n or "fc2" in n:
                p.normal_(0, std)


def test_ray_embed_features_and_zero_init():
    e = RayEmbed(32, n_freq=4)
    K1, K2 = _K(1, f=60.0)[0], _K(1, f=180.0)[0]
    f1, f2 = e.features(K1, (56, 70), 14), e.features(K2, (56, 70), 14)
    assert f1.shape == (1, 20, 19) and torch.count_nonzero(e(K1, (56, 70), 14)) == 0
    assert torch.allclose(f2[..., -1] - f1[..., -1], torch.full_like(f1[..., -1], -np.log(3.0)), atol=1e-5)
    assert f2[..., -3].abs().max() < f1[..., -3].abs().max()           # a 3x zoom sees 3x smaller angles


def test_conv_lora_zero_init_and_switch():
    base = torch.nn.Conv2d(8, 6, 1)
    x = torch.randn(2, 8, 5, 5)
    y0 = base(x)
    c = LoRAConv1x1(base, rank=4, alpha=4.0)
    assert torch.equal(c(x), y0)
    torch.nn.init.normal_(c.lora_B)
    assert not torch.allclose(c(x), y0)
    c.lora_enabled = False
    assert torch.equal(c(x), y0)


def test_attach_is_bit_identical_until_trained_and_switches_off():
    m = tiny_model("da3-small")
    x, K = _imgs(), _K()
    ref = m(x, ref_strategy="first")["depth"]
    info = attach(m, RayLoraConfig(rank=4, alpha=4.0))
    names = set(trainable(m))
    assert all((".lora_" in n) or n.startswith("ray_embed.") for n in names) and info["trainable"] > 0
    assert info["blocks"] == list(range(4, 12))
    set_rays(m, K, x.shape[-2:])
    assert torch.equal(m(x, ref_strategy="first")["depth"], ref)        # zero-initialised
    _perturb(m)
    on = m(x, ref_strategy="first")["depth"]
    assert not torch.allclose(on, ref)
    with released(m):
        assert torch.equal(m(x, ref_strategy="first")["depth"], ref)
    set_rays(m, None)                                                   # no intrinsics: LoRA only
    assert not torch.allclose(m(x, ref_strategy="first")["depth"], on)
    assert RayLoraConfig(blocks="cross").blocks == "cross"
    m2 = tiny_model("da3-small")
    assert attach(m2, RayLoraConfig(rank=2, blocks="cross"))["blocks"] == [5, 7, 9, 11]


def test_ray_embedding_reaches_the_tokens_and_trains():
    m = tiny_model("da3-small")
    attach(m, RayLoraConfig(rank=2, alpha=2.0))
    torch.nn.init.normal_(m.ray_embed.fc2.weight, std=0.1)
    x = _imgs()
    set_rays(m, _K(f=60.0), x.shape[-2:])
    a = m(x, ref_strategy="first")["depth"]
    set_rays(m, _K(f=180.0), x.shape[-2:])
    b = m(x, ref_strategy="first")["depth"]
    assert not torch.allclose(a, b)                                     # the intrinsics change the prediction
    b.mean().backward()
    assert m.ray_embed.fc1.weight.grad is not None and m.ray_embed.fc1.weight.grad.abs().sum() > 0
    assert all(p.grad is None for n, p in m.named_parameters() if not p.requires_grad)


def test_backward_with_gradient_checkpointing_in_train_mode():
    """Notebook 17's first run: the embedding was added by a pre-hook inside the block's checkpoint and the rays were
    cleared after the forward, so the recompute in backward differed (CheckpointError). It is now added outside."""
    m = tiny_model("da3-small", grad_checkpointing=True)
    attach(m, RayLoraConfig(rank=2, alpha=2.0))
    torch.nn.init.normal_(m.ray_embed.fc2.weight, std=0.1)
    m.train()
    x = _imgs()
    t = {"x": x, "K": _K(), "w2c": None}
    d = G.forward(m, t, rays=True, amp=False)
    d.mean().backward()
    assert m.ray_embed.fc1.weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in m.named_parameters() if "lora_B" in n)
    m.zero_grad()
    t2 = {"x": _imgs(seed=1), "K": _K(f=120.0), "w2c": None}
    d1, d2 = G.forward(m, t, rays=True, amp=False), G.forward(m, t2, rays=True, amp=False)
    set_rays(m, None)                                                   # cleared before backward: must still work
    (d1.mean() + d2.mean()).backward()                                  # two forwards, one backward (the anchor)
    assert m.ray_embed.fc1.weight.grad.abs().sum() > 0


def test_crashed_training_is_status_error(tmp_path):
    import json

    from da3.enhancements.ray_lora import trainer as T

    cfg = _cfg(tmp_path)
    run = tmp_path / "runs" / "crash"
    orig = T.step_loss
    T.step_loss = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    try:
        with pytest.raises(RuntimeError):
            T.train(cfg, "real", run, model=tiny_model("da3-small"), log=lambda *_: None, steps=2)
    finally:
        T.step_loss = orig
    assert json.loads((run / "status.json").read_text())["status"] == "error"


def test_adapter_file_roundtrip(tmp_path):
    m = tiny_model("da3-small")
    attach(m, RayLoraConfig(rank=2, alpha=2.0))
    _perturb(m)
    x, K = _imgs(), _K()
    set_rays(m, K, x.shape[-2:])
    out = m(x, ref_strategy="first")["depth"]
    p = save_adapter(tmp_path / "a.pt", m, "da3-small")
    m2 = tiny_model("da3-small")
    load_adapter(m2, p)
    set_rays(m2, K, x.shape[-2:])
    assert torch.equal(m2(x, ref_strategy="first")["depth"], out)


# ----------------------------------------------------------------------------- groups, terms, metrics
def _group(tmp_path, seed=2):
    return make_group(CanonicalScene(_scene(tmp_path)), [0, 1, 2], LIKE, random.Random(seed), zoom=2.0)


def test_like_wide_group_has_one_size(tmp_path):
    g = _group(tmp_path)
    assert g["zoom_real"].shape == g["wide"][0].shape and g["zoom_gt"].shape == g["wide_gt"][0].shape
    H, W = g["wide"].shape[1:3]
    x0, y0, bw, bh = g["box"]
    assert abs(bw / bh - 320 / 240) < 0.05 and (H, W) == g["zoom_gt"].shape
    assert np.isclose(g["zoom_K"][1, 1] / g["wide_K"][0][1, 1], 240.0 / bh, rtol=1e-6)


def test_terms_are_scale_free_and_the_wide_arm_warps_view0(tmp_path):
    g = _group(tmp_path)
    t = G.tensors(g, "real", "cpu")
    d = torch.cat([t["gt_wide"], t["gt_zoom"][None]]) * 3.0                    # perfect up to one scale
    r = G.terms(d, t, 3, True)
    assert float(r["wide_l1"]) < 1e-6 and float(r["zoom_l1"]) < 1e-6 and float(r["zoom_grad"]) < 1e-6
    d2 = d.clone()
    d2[3] *= 1.5                                                               # zoom view at the wrong scale
    r2 = G.terms(d2, t, 3, True)
    assert abs(float(r2["zoom_l1"]) - np.log(1.5)) < 1e-4 and float(r2["zoom_grad"]) < 1e-6
    tw = G.tensors(g, "wide", "cpu")
    r3 = G.terms(tw["gt_wide"] * 2.0, tw, 3, False)                            # GT wide view 0 read on the zoom grid
    assert r3["n_zoom"] > 0 and float(r3["zoom_l1"]) < 0.05


def test_evaluate_runs_every_arm_and_untrained_adapter_is_released(tmp_path):
    from da3.enhancements.ray_lora.attach import trainable_state
    from da3.enhancements.ray_lora.trainer import samplers

    cfg = _cfg(tmp_path)
    _, va = samplers(cfg, 0)
    m = tiny_model("da3-small")
    attach(m, RayLoraConfig(rank=2, alpha=2.0))
    zero = trainable_state(m)
    rows = G.evaluate(m, va, 2, "cpu", adapters={"real": zero, "virtual": zero}, amp=False)
    for r in rows:
        assert set(G.ARMS) <= set(r)
        assert r["real"]["grad"] == r["joint"]["grad"] and r["real"]["l1"] == r["joint"]["l1"]   # untrained = released
        assert np.isfinite(r["wide"]["grad"]) and np.isfinite(r["joint_c0"]["l1"])
    assert set(G.summarise(rows)) == set(G.ARMS)


# ----------------------------------------------------------------------------- trainer
def _cfg(tmp_path):
    cfg = _train_cfg(tmp_path)
    cfg["adapter"] = {"rank": 2, "alpha": 2.0, "hidden": 16, "n_freq": 2}
    cfg["loss"] = {"alpha": 1.0, "w_zoom": 1.0, "w_anchor": 0.1}
    return cfg


def test_train_saves_resumes_and_moves_the_adapter(tmp_path):
    from da3.enhancements.ray_lora.trainer import train

    cfg = _cfg(tmp_path)
    run = tmp_path / "runs" / "real"
    m = tiny_model("da3-small")
    res = train(cfg, "real", run, model=m, log=lambda *_: None, steps=2)
    assert res == {"step": 2, "steps": 2, "status": "done"} and (run / "adapter.pt").exists()
    st = torch.load(run / "adapter.pt", weights_only=False)
    assert any(float(v.abs().sum()) > 0 for k, v in st["tensors"].items() if "lora_B" in k or "fc2" in k)
    assert all(".lora_" in k or k.startswith("ray_embed.") for k in st["tensors"])
    res = train(cfg, "real", run, model=tiny_model("da3-small"), log=lambda *_: None)
    assert res["step"] == 3


# ----------------------------------------------------------------------------- spec / adapter
def test_spec_roundtrip():
    s = RayLoraSpec.parse("arm=rl_gtcam_virtual,plan=/p.json,ckpt=/a.pt")
    assert s.virtual and s.gtcam and RayLoraSpec.parse(s.to_text()) == s
    for bad in ("arm=x", "nope=1"):
        with pytest.raises(ValueError):
            RayLoraSpec.parse(bad)


@pytest.mark.parametrize("arm", ARMS)
def test_no_zoomed_photo_is_bit_identical(tmp_path, arm):
    from da3.enhancements.ray_lora.adapter import RayLoraAPI
    from da3.eval.bench_adapter import OursAsOfficialAPI

    files = _write_images(tmp_path)
    m = tiny_model("da3-small")
    ref = OursAsOfficialAPI(m, "cpu", process_res=98).predict(files)
    m2 = tiny_model("da3-small")
    attach(m2, RayLoraConfig(rank=2, alpha=2.0))
    _perturb(m2)
    ck = save_adapter(tmp_path / "a.pt", m2, "da3-small")
    pred = RayLoraAPI(tiny_model("da3-small"), "cpu", spec=RayLoraSpec(arm=arm, res=98, ckpt=str(ck))).predict(files)
    for k in ("depth", "conf", "extrinsics", "intrinsics"):
        assert np.array_equal(ref[k], pred[k]), k


def test_zoomed_scene_adapter_changes_the_pass_and_virtual_differs(tmp_path):
    from da3.enhancements.ray_lora.adapter import RayLoraAPI
    from da3.enhancements.zoomnest import ZoomNestSpec
    from da3.enhancements.zoomnest.adapter import ZoomNestAPI

    files = _write_images(tmp_path)
    plan = _plan(tmp_path, files)
    ref = ZoomNestAPI(tiny_model("da3-small"), "cpu", spec=ZoomNestSpec(arm="released", res=98, plan=plan)).predict(files)
    m2 = tiny_model("da3-small")
    attach(m2, RayLoraConfig(rank=2, alpha=2.0))
    _perturb(m2)
    ck = save_adapter(tmp_path / "a.pt", m2, "da3-small")
    zero = tiny_model("da3-small")
    attach(zero, RayLoraConfig(rank=2, alpha=2.0))
    ck0 = save_adapter(tmp_path / "zero.pt", zero, "da3-small")
    p0 = RayLoraAPI(tiny_model("da3-small"), "cpu", spec=RayLoraSpec(arm="rl", res=98, plan=plan, ckpt=str(ck0))).predict(files)
    assert np.array_equal(p0["depth"], ref["depth"])                      # untrained adapter on a zoomed scene
    preds = {a: RayLoraAPI(tiny_model("da3-small"), "cpu", spec=RayLoraSpec(arm=a, res=98, plan=plan, ckpt=str(ck))
                           ).predict(files) for a in ("rl", "rl_virtual")}
    assert not np.array_equal(preds["rl"]["depth"], ref["depth"])
    assert not np.array_equal(preds["rl"]["depth"], preds["rl_virtual"]["depth"])


# ----------------------------------------------------------------------------- shared gate logic
def test_gate_evaluate():
    rng = np.random.default_rng(0)
    keys = [(s, f"{s}/{i}") for s in ("a", "b") for i in range(8)]
    tab = {"real": {k: 0.8 + 0.01 * rng.random() for k in keys}, "virtual": {k: 0.95 + 0.01 * rng.random() for k in keys},
           "wide": {k: 1.0 + 0.01 * rng.random() for k in keys}}
    gates = {"a": {"test": "real", "reference": "wide", "metric": "grad", "stat": "ratio", "rule": "ratio_at_most",
                   "threshold": 0.95},
             "b": {"test": "real", "reference": "virtual", "metric": "grad", "stat": "ratio", "rule": "below",
                   "threshold": 1.0},
             "c": {"order": ["real", "virtual", "wide"], "metric": "grad"},
             "decision": "PASS iff all"}
    res = evaluate(lambda arm, metric: tab[arm], gates, n_boot=200)
    assert res["a"]["decision"] == "PASS" and res["c"]["holds"] and res["decision"] == "PASS"
    tab["virtual"] = dict(tab["real"])
    assert evaluate(lambda arm, metric: tab[arm], gates, n_boot=200)["decision"] == "FAIL"   # order fails
    assert decide(0.9, 1.1, "below", 1.0) == "INCONCLUSIVE" and decide(float("nan"), 1, "below", 1) == "n.a."


def test_rl0_analysis_logic():
    import sys
    from pathlib import Path

    import yaml

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import ray_lora_eval as rle

    acfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "ray_lora_analysis.yaml").read_text())
    acfg["bootstrap"]["n"] = 200
    rng = np.random.default_rng(1)
    rows = []
    for src in ("tartanair", "vkitti2"):
        for i in range(8):
            w = 1.0 + 0.05 * rng.random()
            vals = {"wide": (w, 0.10, 0.10), "joint": (1.1 * w, 0.30, 0.10), "joint_c0": (w, 0.15, 0.10),
                    "real": (0.8 * w, 0.09, 0.10), "virtual": (0.93 * w, 0.10, 0.10),
                    "real_on_virtual": (0.9 * w, 0.1, 0.1), "virtual_on_real": (0.93 * w, 0.1, 0.1)}
            for _ in range(2):
                rows.append({"scene": f"{src}/{i}", "source": src, "zoom": 2.5, "native_over_wide": 1.9, "n_wide": 3,
                             **{a: {"grad": g, "l1": l, "wide_l1": wl, "wide_grad": 0.0, "n": 50}
                                for a, (g, l, wl) in vals.items()}})
    res = rle.rl0(rows, acfg, {"real": {"step": 4}, "virtual": {"step": 4}})
    assert res["decision"] == "PASS", res
    assert rle.rl0(rows, acfg, {"real": {"step": 4}, "virtual": {"step": 3}})["decision"] == "INVALID"
    c0 = rle.c0_table(rows, acfg)
    assert c0["joint_c0/joint l1 diff"]["estimate"] < 0 and c0["joint/wide grad ratio"]["estimate"] > 1
    for r in rows:
        r["real"]["wide_l1"] = 0.2                                        # the adapter degrades the wide views
    assert rle.rl0(rows, acfg)["e"]["decision"] == "FAIL"
