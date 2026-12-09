"""Enhancement #7 (zoom_residual, docs/ZOOM_RESIDUAL.md): validation and gate R0.

  val      (GPU, Kaggle) the trained real / virtual heads on the fixed validation groups -> val_rows.jsonl
           python scripts/zoom_residual_eval.py val --real RUN_REAL --virtual RUN_VIRTUAL --out OUT
  parity   (GPU or CPU) the untrained (zero) head returns the wide depth bit-identically on validation groups
  analyse  (CPU) gate R0 from val_rows.jsonl -> r0_analysis.json, gates.json, summary.md
           python scripts/zoom_residual_eval.py analyse --rows OUT/val_rows.jsonl --out OUT
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zoomnest_eval as zn  # noqa: E402  (bootstrap and decisions of #5, reused unchanged)

ROOT = Path(__file__).resolve().parents[1]


def _train_cfg(path):
    return yaml.safe_load(Path(path).read_text())


def cmd_val(args):
    import torch

    from da3.enhancements.zoom_residual import ZoomResidual
    from da3.enhancements.zoom_residual.trainer import build, evaluate, load_head, samplers, summarise

    cfg = _train_cfg(args.train_config)
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    _, va = samplers(cfg, cfg["seed"])
    real = build(cfg, dev)
    h = cfg["head"]
    virt = ZoomResidual(real.frozen, delta_max=h["delta_max"], taper_px=h["taper_px"], proj=h["proj"],
                        widths=tuple(h["widths"]))
    virt.head.to(dev)
    st_r = load_head(real, Path(args.real) / "head.pt")
    st_v = load_head(virt, Path(args.virtual) / "head.pt")
    nets = {"real": (real, "real"), "virtual": (virt, "virtual"), "real_on_virtual": (real, "virtual"),
            "virtual_on_real": (virt, "real")}
    n = int(args.n or yaml.safe_load(Path(args.config).read_text())["r0"]["groups"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = evaluate(nets, va, n, dev, amp=dev.type == "cuda", alpha=cfg["loss"]["alpha"])
    with open(out / "val_rows.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    meta = {"real": {k: st_r.get(k) for k in ("step", "steps", "status", "seed")},
            "virtual": {k: st_v.get(k) for k in ("step", "steps", "status", "seed")},
            "n": n, "summary": summarise(rows), "device": str(dev)}
    zn.jdump(meta, out / "val_meta.json")
    print(json.dumps(meta, indent=1))


def cmd_parity(args):
    import torch

    from da3.enhancements.zoom_residual.trainer import build, evaluate, samplers

    cfg = _train_cfg(args.train_config)
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    _, va = samplers(cfg, cfg["seed"])
    net = build(cfg, dev)                 # zero-initialised output layer
    rows = evaluate({"zero": (net, "real")}, va, int(args.n), dev, amp=dev.type == "cuda")
    ok = all(r["zero"]["l1"] == r["wide"]["l1"] and r["zero"]["grad"] == r["wide"]["grad"]
             and r["zero"]["delta_abs"] == 0.0 for r in rows)
    print(json.dumps({"groups": len(rows), "zero_head_is_wide": ok}))
    if not ok:
        raise SystemExit("parity FAILED: the untrained head changes the wide depth")


def scene_means(rows, arm: str, metric: str) -> dict:
    """{(source, scene): mean over its groups} of rows[arm][metric] (groups without valid pixels skipped)."""
    acc = defaultdict(list)
    for r in rows:
        v = r.get(arm)
        if v and v.get("n", 0) > 0 and np.isfinite(v[metric]):
            acc[(r["source"], r["scene"])].append(float(v[metric]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def r0(rows, cfg, meta=None) -> dict:
    R = cfg["r0"]
    G, B = R["gates"], cfg["bootstrap"]
    lvl = float(cfg["ci_level"])

    def boot(test, ref, metric, stat):
        t, r = scene_means(rows, test, metric), scene_means(rows, ref, metric)
        f = (lambda a, b: a.mean() / b.mean()) if stat == "ratio" else (lambda a, b: (a - b).mean())
        est, lo, hi, n = zn._boot(t, r, list(t), f, int(B["n"]), int(B["seed"]), lvl)
        return {"test": test, "reference": ref, "metric": metric, "stat": stat, "estimate": est, "ci": [lo, hi],
                "scenes": n}

    out = {}
    for key in ("a", "b", "d"):
        g = G[key]
        res = boot(g["test"], g["reference"], g["metric"], g["stat"])
        thr = float(g.get("threshold", g.get("margin")))
        res["rule"], res["threshold"] = g["rule"], thr
        res["decision"] = zn.decide(res["ci"][0], res["ci"][1], g["rule"], thr)
        out[key] = res
    means = {a: float(np.mean(list(scene_means(rows, a, "grad").values()) or [np.nan]))
             for a in ("real", "virtual", "wide")}
    out["c"] = {"means": means, "holds": bool(means["real"] < means["virtual"] < means["wide"])}
    decision = "PASS" if (all(out[k]["decision"] == "PASS" for k in "abd") and out["c"]["holds"]) else (
        "FAIL" if any(out[k]["decision"] == "FAIL" for k in "abd") or not out["c"]["holds"] else "INCONCLUSIVE")
    if R.get("same_steps") and meta is not None:
        sr, sv = meta.get("real", {}).get("step"), meta.get("virtual", {}).get("step")
        out["steps"] = {"real": sr, "virtual": sv}
        if sr is not None and sv is not None and sr != sv:
            decision = "INVALID"
    out["decision"] = decision
    return out


def descriptive(rows) -> dict:
    arms = [k for k in rows[0] if isinstance(rows[0][k], dict)] if rows else []
    d = {"all": {a: {m: float(np.mean(list(scene_means(rows, a, m).values()) or [np.nan])) for m in ("grad", "l1")}
                 for a in arms}}
    for name, sel in (("zoom_2_3", lambda r: r["zoom"] < 3.0), ("zoom_3_5", lambda r: r["zoom"] >= 3.0)):
        sub = [r for r in rows if sel(r)]
        d[name] = {a: float(np.mean(list(scene_means(sub, a, "grad").values()) or [np.nan])) for a in arms}
    for src in sorted({r["source"] for r in rows}):
        sub = [r for r in rows if r["source"] == src]
        d[f"source_{src}"] = {a: float(np.mean(list(scene_means(sub, a, "grad").values()) or [np.nan])) for a in arms}
    d["delta_abs"] = {a: float(np.mean([r[a]["delta_abs"] for r in rows])) for a in arms}
    d["native_over_wide"] = float(np.median([r["native_over_wide"] for r in rows])) if rows else float("nan")
    return d


def cmd_analyse(args):
    cfg, sha = zn.load_config(args.config)
    rows = [json.loads(line) for line in Path(args.rows).read_text().splitlines() if line.strip()]
    meta_p = Path(args.rows).with_name("val_meta.json")
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else None
    res = r0(rows, cfg, meta)
    desc = descriptive(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    zn.jdump({"config_sha256": sha, "config_status": cfg.get("status"), "R0": res, "descriptive": desc,
              "groups": len(rows)}, out / "r0_analysis.json")
    zn.jdump({"R0": res["decision"]}, out / "gates.json")
    lines = [f"# Gate R0, enhancement #7 zoom_residual [official + trained head], DA3-Small, synthetic val scenes",
             f"config sha256 {sha[:12]} ({cfg.get('status')}), groups {len(rows)}", ""]
    for k in ("a", "b", "d"):
        r = res[k]
        lines.append(f"* R0{k}: {r['test']} vs {r['reference']} {r['metric']} {r['stat']} {r['estimate']:.4f} "
                     f"[{r['ci'][0]:.4f}, {r['ci'][1]:.4f}] ({r['scenes']} scenes) -> {r['decision']}")
    lines.append(f"* R0c: order real < virtual < wide: {res['c']['holds']} ({json.dumps(res['c']['means'])})")
    lines += [f"* **R0 = {res['decision']}**", "", "Descriptive (scene means of grad / l1):", "",
              "```", json.dumps(desc, indent=1), "```"]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("val", "parity", "analyse"):
        p = sub.add_parser(name)
        p.add_argument("--config", default=str(ROOT / "configs/zoom_residual_analysis.yaml"))
        p.add_argument("--train-config", default=str(ROOT / "configs/train/zoom_residual_t4.yaml"))
        p.add_argument("--device", default=None)
        if name == "val":
            p.add_argument("--real", required=True)
            p.add_argument("--virtual", required=True)
            p.add_argument("--out", required=True)
            p.add_argument("--n", type=int, default=None)
        if name == "parity":
            p.add_argument("--n", type=int, default=8)
        if name == "analyse":
            p.add_argument("--rows", required=True)
            p.add_argument("--out", required=True)
    args = ap.parse_args()
    {"val": cmd_val, "parity": cmd_parity, "analyse": cmd_analyse}[args.cmd](args)


if __name__ == "__main__":
    main()
