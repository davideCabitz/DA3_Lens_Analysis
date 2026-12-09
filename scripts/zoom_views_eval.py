"""Benchmark evaluation of the residual zoom enhancements (#9 zoom_tto gate T0; #7 zoom_residual R1), on #5's "+zoom"
protocol at GT resolution, with #5's per-(region, frame) metrics (log-depth gradient error `grad`, `abs_rel`).

  views    (CPU) one benchmark run (eval_bench.py --zoom-tto / --zoom-residual, meta kept) -> per-pair metrics of
           `level1` (the run's own level-1 depth) and `residual` (level 1 * exp(delta) through each zoomed photo's
           frame -> zoom map; exactly the exported depth)
           python scripts/zoom_views_eval.py views --prefix zt --tag TAG --plan plan_hiroom.json <harness args> --out V.json
  analyse  (CPU) the pre-registered gate of a config (`gate:` block) from the real and the virtual run's views
           python scripts/zoom_views_eval.py analyse --config configs/zoom_tto_analysis.yaml --real V1.json ... \
               --virtual W1.json ... --out-dir OUT
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zoomnest_eval as zn  # noqa: E402  (harness, GT readers of #5, reused unchanged)

PREFIXES = {"zt": "zoom_tto", "zr": "zoom_residual"}


def residual_depth_at(pts_full, j: int, hw_full, depth1, srcs, f2zs, deltas, delta_hw=None) -> np.ndarray:
    """Frame j's depth at full-resolution pixels: level 1 (bilinear on the export grid) times exp(delta) of every
    zoomed photo whose source is j, where that zoom view sees the pixel (da3.enhancements.zoom_residual.apply_delta)."""
    from da3.enhancements.zoom_residual.model import apply_delta
    from da3.enhancements.zoomnest.metrics import predicted_depth_at

    z = predicted_depth_at(pts_full, j, hw_full, depth1)
    d1 = np.asarray(depth1)
    pts = np.asarray(pts_full, np.float64) * np.array([d1.shape[1] / float(hw_full[1]), d1.shape[0] / float(hw_full[0])])
    for k, s in enumerate(srcs):
        if int(s) != j:
            continue
        dl = deltas[k] if delta_hw is None else deltas[k][: int(delta_hw[k][0]), : int(delta_hw[k][1])]
        z = apply_delta(z, dl, f2zs[k], pts)
    return z


def cmd_views(args):
    from da3.enhancements.zoomnest import norm_key
    from da3.enhancements.zoomnest.adapter import META_FILE
    from da3.enhancements.zoomnest.geometry import to44
    from da3.enhancements.zoomnest.metrics import region_frame_metrics
    from da3.enhancements.zoomnest.protocol import footprint_mask
    from da3.eval.harness import evaluation_dir, load_scene_exports, unposed_scenes

    pre = args.prefix
    zn.absolutise(args, "out", "bench_root", "work_root", "official_src", "eth3d_zip", "plan")
    plan = json.load(open(args.plan))
    data = plan["dataset"]
    MV, work_root = zn.open_harness(args)
    ds = MV.get(data)()
    zipr = zn.ZipReader(args.eth3d_zip, "eth3d") if (data == "eth3d" and args.eth3d_zip) else None
    work_dir = evaluation_dir(work_root, args.tag)
    rows, spec_text = [], None
    for scene, exports in unposed_scenes(work_dir, data).items():
        t0 = time.time()
        if not (exports / META_FILE).exists():
            print(f"[views] {data}/{scene}: no {META_FILE}, skipped")
            continue
        sc = load_scene_exports(exports)
        meta = dict(np.load(exports / META_FILE))
        if f"{pre}_spec" not in meta:
            raise SystemExit(f"{exports}: not a {PREFIXES[pre]} run (no {pre}_spec in the meta)")
        spec_text = str(meta[f"{pre}_spec"])
        row = {"data": data, "scene": scene}
        entry = plan["scenes"].get(f"{data}/{scene}")
        if entry is None or "depth1" not in meta:
            rows.append(row)
            continue
        srcs = [int(s) for s in meta.get(f"{pre}_src", [])]
        f2zs, deltas = meta.get(f"{pre}_frame_to_zoom"), meta.get(f"{pre}_delta")
        dhw = meta.get(f"{pre}_delta_hw")
        keys = [norm_key(f) for f in sc["image_files"]]
        read = zn.gt_reader(data, ds.get_data(scene), zipr)
        gtK = [np.asarray(k, np.float64) for k in entry["gt_K"]]
        gtW = [to44(np.asarray(w, np.float64)) for w in entry["gt_w2c"]]
        zoom_of = {z["id"]: float(z["zoom"]) for z in entry["zooms"]}
        pairs, cache = [], {}
        for ev in entry["eval"]:
            for key in ev["frames"]:
                if key not in keys:
                    continue
                j = keys.index(key)
                if j not in cache:
                    cache = {j: read(sc["image_files"][j])}
                g = cache[j]
                if g is None:
                    continue
                mask = footprint_mask(g, gtK[j], gtW[j], np.asarray(ev["lo"]), np.asarray(ev["hi"]))
                d1 = meta["depth1"][j]
                v = {"level1": region_frame_metrics(g, mask, lambda p, j=j, d1=d1, g=g: zn_level1(p, j, g.shape, d1))}
                own = j in srcs
                if own:
                    v["residual"] = region_frame_metrics(g, mask, lambda p, j=j, d1=d1, g=g: residual_depth_at(
                        p, j, g.shape, d1, srcs, f2zs, deltas, dhw))
                pairs.append({"zoom_id": ev["zoom_id"], "zoom": zoom_of.get(ev["zoom_id"]), "frame": j, "own": own,
                              "variants": v})
        cache.clear()
        row.update(pairs=pairs, views_s=round(time.time() - t0, 1),
                   info=json.loads(str(meta[f"{pre}_info"])) if f"{pre}_info" in meta else None)
        rows.append(row)
        own_p = [p for p in pairs if p["own"]]
        txt = ", ".join(f"{k}={zn._finite_mean([p['variants'][k]['grad'] for p in own_p if k in p['variants']]):.4g}"
                        for k in ("level1", "residual"))
        print(f"[views] {args.tag} {data}/{scene}: {len(pairs)} pairs ({len(own_p)} own): {txt}", flush=True)
    if spec_text is None:
        raise SystemExit(f"no {PREFIXES[pre]} exports for tag {args.tag} in {work_dir}")
    zn.jdump({"tag": args.tag, "prefix": pre, "dataset": data, "spec": spec_text, "weights": args.weights,
              "plan_sha256": plan.get("config_sha256"), "rows": rows}, args.out)


def zn_level1(p, j, hw, d1):
    from da3.enhancements.zoomnest.metrics import predicted_depth_at

    return predicted_depth_at(p, j, hw, d1)


def scene_table(views: list, variant: str, metric: str) -> dict:
    """{(dataset, scene): mean over the scene's own pairs} of one variant's metric."""
    out = {}
    for v in views:
        for r in v["rows"]:
            vals = [p["variants"][variant][metric] for p in r.get("pairs", []) if p["own"] and variant in p["variants"]]
            vals = [x for x in vals if x is not None and np.isfinite(x)]
            if vals:
                out[(r["data"], r["scene"])] = float(np.mean(vals))
    return out


def cmd_analyse(args):
    import yaml

    from da3.zoomtrain.gates import evaluate, markdown

    raw = Path(args.config).read_bytes()
    cfg, sha = yaml.safe_load(raw), hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    real = [json.load(open(p)) for p in args.real]
    virt = [json.load(open(p)) for p in args.virtual]
    G = cfg["gate"]
    arms = {"real": (real, "residual"), "virtual": (virt, "residual"), "level1": (real, "level1"),
            "level1_virtual_run": (virt, "level1")}

    def tables(arm, metric):
        v, variant = arms[arm]
        return scene_table(v, variant, metric)

    B = cfg["bootstrap"]
    res = evaluate(tables, G["gates"], B["n"], B["seed"], cfg["ci_level"])
    l1r, l1v = tables("level1", "grad"), tables("level1_virtual_run", "grad")
    common = set(l1r) & set(l1v)
    res["level1_check"] = {"scenes": len(common),
                           "max_abs_diff": float(max((abs(l1r[k] - l1v[k]) for k in common), default=float("nan")))}
    by = {}
    for d in sorted({k[0] for k in tables("level1", "grad")}):
        by[d] = {a: float(np.mean([x for k, x in tables(a, "grad").items() if k[0] == d] or [np.nan]))
                 for a in ("real", "virtual", "level1")}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = G.get("name", "gate")
    zn.jdump({"config_sha256": sha, "status": cfg.get("status"), name: res, "by_dataset": by}, out / f"{name}_analysis.json")
    zn.jdump({name: res["decision"]}, out / "gates.json")
    lines = [f"# Gate {name}, {cfg.get('title', '')}", f"config sha256 {sha[:12]} ({cfg.get('status')})", "",
             *markdown(res), "", f"**{name} = {res['decision']}**", "",
             f"Level 1 identical in the real and the virtual run (must be 0): {res['level1_check']}", "",
             "Scene means of grad (own pairs) by dataset:", "", "```", json.dumps(by, indent=1), "```"]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("views")
    p.add_argument("--prefix", required=True, choices=sorted(PREFIXES))
    p.add_argument("--official-src", required=True)
    p.add_argument("--bench-root", required=True)
    p.add_argument("--work-root", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--plan", required=True)
    p.add_argument("--weights", default="official:da3-small")
    p.add_argument("--eth3d-zip", default="")
    p.add_argument("--out", required=True)
    p = sub.add_parser("analyse")
    p.add_argument("--config", required=True)
    p.add_argument("--real", nargs="+", required=True)
    p.add_argument("--virtual", nargs="+", required=True)
    p.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    {"views": cmd_views, "analyse": cmd_analyse}[args.cmd](args)


if __name__ == "__main__":
    main()
