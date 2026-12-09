"""Enhancement #8 (ray_lora, docs/RAY_LORA.md): zero-training check C0, parity, validation and gate RL0.

  c0       (GPU) released arms only (wide / joint / joint_c0) on the validation groups -> c0_rows.jsonl, c0.json;
           needs no training (may run first)
  parity   (GPU or CPU) the attached, untrained adapter leaves every output of the released model unchanged
  val      (GPU) every arm with both trained adapters -> val_rows.jsonl, val_meta.json
  analyse  (CPU) gate RL0 (+ C0, descriptive) from val_rows.jsonl -> rl0_analysis.json, gates.json, summary.md
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _cfg(p):
    return yaml.safe_load(Path(p).read_text())


def _device(arg):
    import torch

    return torch.device(arg or ("cuda" if torch.cuda.is_available() else "cpu"))


def _write_rows(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def cmd_c0(args):
    from da3.enhancements.ray_lora import group as G
    from da3.enhancements.ray_lora.trainer import build, samplers

    cfg, dev = _cfg(args.train_config), _device(args.device)
    _, va = samplers(cfg, cfg["seed"])
    model = build(cfg, dev, attach_adapter=False)
    n = int(args.n or _cfg(args.config)["c0"]["groups"])
    rows = G.evaluate(model, va, n, dev, adapters=None, amp=dev.type == "cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _write_rows(rows, out / "c0_rows.jsonl")
    res = c0_table(rows, _cfg(args.config))
    (out / "c0.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def cmd_parity(args):
    import torch

    from da3.enhancements.ray_lora import attach, set_rays
    from da3.enhancements.ray_lora import group as G
    from da3.enhancements.ray_lora.attach import RayLoraConfig
    from da3.enhancements.ray_lora.trainer import build, samplers

    cfg, dev = _cfg(args.train_config), _device(args.device)
    _, va = samplers(cfg, cfg["seed"])
    model = build(cfg, dev, attach_adapter=False).eval()
    outs = []
    with torch.no_grad():
        for i in range(int(args.n)):
            t = G.tensors(va.group(i), "real", dev)
            outs.append((t, {k: v for k, v in model(t["x"], ref_strategy="first").items() if torch.is_tensor(v)}))
        attach(model, RayLoraConfig.from_dict(cfg["adapter"]), seed=cfg["seed"])
        ok = True
        for t, ref in outs:
            set_rays(model, t["K"], t["x"].shape[-2:])
            new = model(t["x"], ref_strategy="first")
            set_rays(model, None)
            ok &= all(torch.equal(ref[k], new[k]) for k in ref)
    print(json.dumps({"groups": len(outs), "untrained_adapter_is_released": bool(ok)}))
    if not ok:
        raise SystemExit("parity FAILED: the attached, untrained adapter changes the released outputs")


def cmd_val(args):
    import torch

    from da3.enhancements.ray_lora import group as G
    from da3.enhancements.ray_lora.trainer import build, samplers

    cfg, dev = _cfg(args.train_config), _device(args.device)
    _, va = samplers(cfg, cfg["seed"])
    model = build(cfg, dev)
    ad, meta = {}, {}
    for arm, d in (("real", args.real), ("virtual", args.virtual)):
        st = torch.load(Path(d) / "adapter.pt", map_location="cpu", weights_only=False)
        ad[arm], meta[arm] = st["tensors"], st.get("meta", {})
    n = int(args.n or _cfg(args.config)["rl0"]["groups"])
    rows = G.evaluate(model, va, n, dev, adapters=ad, amp=dev.type == "cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _write_rows(rows, out / "val_rows.jsonl")
    meta.update(n=n, summary=G.summarise(rows), device=str(dev))
    (out / "val_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps(meta["summary"], indent=1))


def scene_table(rows, arm: str, metric: str) -> dict:
    acc = defaultdict(list)
    for r in rows:
        v = r.get(arm)
        if v and v.get("n", 0) > 0 and np.isfinite(v.get(metric, np.nan)):
            acc[(r["source"], r["scene"])].append(float(v[metric]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def c0_table(rows, acfg) -> dict:
    from da3.zoomtrain.gates import STATS, boot

    B = acfg["bootstrap"]
    out = {}
    for t, r in acfg["c0"]["compare"]:
        for metric in ("grad", "l1"):
            stat = "ratio" if metric == "grad" else "diff"
            est, lo, hi, n = boot(scene_table(rows, t, metric), scene_table(rows, r, metric), STATS[stat], B["n"],
                                  B["seed"], acfg["ci_level"])
            out[f"{t}/{r} {metric} {stat}"] = {"estimate": est, "ci": [lo, hi], "scenes": n}
    return out


def rl0(rows, acfg, meta=None) -> dict:
    from da3.zoomtrain.gates import evaluate

    B = acfg["bootstrap"]
    res = evaluate(lambda arm, metric: scene_table(rows, arm, metric), acfg["rl0"]["gates"], B["n"], B["seed"],
                   acfg["ci_level"])
    if acfg["rl0"].get("same_steps") and meta is not None:
        sr, sv = meta.get("real", {}).get("step"), meta.get("virtual", {}).get("step")
        res["steps"] = {"real": sr, "virtual": sv}
        if sr is not None and sv is not None and sr != sv:
            res["decision"] = "INVALID"
    return res


def cmd_analyse(args):
    import hashlib

    from da3.zoomtrain.gates import markdown

    raw = Path(args.config).read_bytes()
    acfg, sha = yaml.safe_load(raw), hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    rows = [json.loads(x) for x in Path(args.rows).read_text().splitlines() if x.strip()]
    mp = Path(args.rows).with_name("val_meta.json")
    meta = json.loads(mp.read_text()) if mp.exists() else None
    res, c0 = rl0(rows, acfg, meta), c0_table(rows, acfg)
    from da3.enhancements.ray_lora import group as G

    summ = G.summarise(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rl0_analysis.json").write_text(json.dumps({"config_sha256": sha, "status": acfg.get("status"), "RL0": res,
                                                       "C0": c0, "summary": summ, "groups": len(rows)}, indent=1))
    (out / "gates.json").write_text(json.dumps({"RL0": res["decision"]}))
    lines = [f"# Gate RL0, enhancement #8 ray_lora [official + LoRA], DA3-Small, synthetic validation scenes",
             f"config sha256 {sha[:12]} ({acfg.get('status')}), groups {len(rows)}", "", *markdown(res), "",
             f"**RL0 = {res['decision']}**", "", "C0 (zero-training check, descriptive):", ""]
    lines += [f"* {k}: {v['estimate']:.4g} [{v['ci'][0]:.4g}, {v['ci'][1]:.4g}] ({v['scenes']} scenes)" for k, v in c0.items()]
    lines += ["", "Scene means per arm:", "", "| arm | grad | l1 (zoom view) | wide_l1 |", "|---|---|---|---|"]
    lines += [f"| {a} | {v['grad']:.4g} | {v['l1']:.4g} | {v['wide_l1']:.4g} |" for a, v in summ.items()]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("c0", "parity", "val", "analyse"):
        p = sub.add_parser(name)
        p.add_argument("--config", default=str(ROOT / "configs/ray_lora_analysis.yaml"))
        p.add_argument("--train-config", default=str(ROOT / "configs/train/ray_lora_t4.yaml"))
        p.add_argument("--device", default=None)
        if name in ("c0", "val"):
            p.add_argument("--out", required=True)
            p.add_argument("--n", type=int, default=None)
        if name == "val":
            p.add_argument("--real", required=True)
            p.add_argument("--virtual", required=True)
        if name == "parity":
            p.add_argument("--n", type=int, default=8)
        if name == "analyse":
            p.add_argument("--rows", required=True)
            p.add_argument("--out", required=True)
    args = ap.parse_args()
    {"c0": cmd_c0, "parity": cmd_parity, "val": cmd_val, "analyse": cmd_analyse}[args.cmd](args)


if __name__ == "__main__":
    main()
