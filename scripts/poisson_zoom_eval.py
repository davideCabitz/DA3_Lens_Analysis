"""Enhancement #6, poisson_zoom: gate P0 on #5's "+zoom" protocol (docs/POISSON_ZOOM.md).

Sub-commands, in the order notebook 15_poisson_zoom runs them:

  parity   GPU  construction checks with the released weights: no zoomed photo => every arm bit-identical to the
                released adapter; with one zoomed photo: level-1 depth and cameras identical in the real and virtual
                arms, the virtual level-2 views render other pixels, the Poisson export is finite and changes nothing
                outside the ROI's frames
  views    CPU  one inference run (eval_bench.py --poisson-zoom ... --infer-only, arm pz_gtcam or pz_gtcam_virtual):
                per (region, frame) pair of the frozen plan, at GT resolution, the fine-structure error and AbsRel
                of level 1, #5's replacement, and the Poisson fusion for every lambda (fused post hoc from the meta)
  analyse  CPU  gate P0 (configs/poisson_zoom_analysis.yaml), tables, summary.md, gates.json

Setting [official]: the released weights, network unchanged.

  python scripts/poisson_zoom_eval.py views --official-src /kaggle/working/Depth-Anything-3/src \
      --bench-root /tmp/da3bench --work-root /tmp/pz_work --tag pz_da3-small_hiroom__pz_gtcam \
      --plan /kaggle/working/poisson_zoom/plans/plan_hiroom.json --out /kaggle/working/poisson_zoom/views_....json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "poisson_zoom_analysis.yaml"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import zoomnest_eval as zn  # noqa: E402  (harness, GT readers, bootstrap and decisions of #5, reused unchanged)


def lam_key(lam: float) -> str:
    return f"poisson_l{lam:g}"


# ============================================================================= parity (GPU)
def cmd_parity(args):
    from da3.checkpoint_io import official_model
    from da3.enhancements.foveated.zoom import render_zoom, zoom_view
    from da3.enhancements.poisson_zoom import ARMS, PoissonZoomAPI, PoissonZoomSpec
    from da3.enhancements.zoomnest import ZoomNestSpec
    from da3.enhancements.zoomnest.adapter import ZoomNestAPI
    from da3.eval.bench_adapter import OursAsOfficialAPI
    from da3.io_utils import list_images, read_rgb

    device = torch.device(args.device)
    model, _ = official_model(args.weights.split(":", 1)[1])
    model = model.eval().to(device)
    files = [str(p) for p in list_images(args.images)[: args.views]]
    if len(files) < 4:
        raise SystemExit(f"need >= 4 images in {args.images}")
    ref = OursAsOfficialAPI(model, device, process_res=args.res).predict(files)
    checks = {}
    for arm in ARMS:
        for export in ("level1", "poisson"):
            pred = PoissonZoomAPI(model, device, spec=PoissonZoomSpec(arm=arm, res=args.res, export=export)).predict(files)
            exact = all(np.array_equal(ref[k], pred[k]) for k in ("depth", "conf", "extrinsics", "intrinsics"))
            checks[f"no zoomed photo, {arm} export={export}: bit-identical to the released adapter"] = {
                "pass": bool(exact), "construction": True}
            print(f"[parity] {arm} {export}: bit-identical={exact}", flush=True)

    # one zoomed photo: a 2x virtual telephoto of frame 1 with a nominal pinhole camera (as #5's parity)
    originals = [read_rgb(f) for f in files]
    H, W = originals[1].shape[:2]
    f0 = 0.8 * max(H, W)
    K0 = np.array([[f0, 0, W / 2.0], [0, f0, H / 2.0], [0, 0, 1.0]])
    zv = zoom_view(K0, (W // 4, H // 4, W // 2, H // 2), (H // 2, W // 2))
    photos, zooms = originals + [render_zoom(originals[1], K0, zv)], [1.0] * len(originals) + [2.0]
    n = len(originals)
    base = ZoomNestAPI(model, device, spec=ZoomNestSpec(arm="zoomnest", res=args.res)).run_photos(photos, zooms, n)
    outs = {}
    for arm in ("pz", "pz_virtual"):
        for export in ("level1", "poisson"):
            outs[(arm, export)] = PoissonZoomAPI(model, device, spec=PoissonZoomSpec(arm=arm, res=args.res, export=export)
                                                 ).run_photos(photos, zooms, n)
    real, virt = outs[("pz", "level1")]["meta"], outs[("pz_virtual", "level1")]["meta"]
    ran = "l2_depth" in real and int(real["n_level2"]) >= 2
    checks["zoom: level-1 depth identical in the real and virtual arms and #5's zoomnest"] = {
        "pass": bool(np.array_equal(real["depth1"], virt["depth1"]) and np.array_equal(real["depth1"], base["meta"]["depth1"])),
        "construction": True}
    cams = all(np.array_equal(o["pred"][k], base["pred"][k]) for o in outs.values() for k in ("extrinsics", "intrinsics"))
    checks["zoom: cameras identical to #5's zoomnest arm in every arm and export"] = {"pass": bool(cams), "construction": True}
    lvl1 = all(np.array_equal(outs[(a, "level1")]["pred"]["depth"], real["depth1"][:n]) for a in ("pz", "pz_virtual"))
    checks["zoom: export=level1 hands the harness the level-1 depth"] = {"pass": bool(lvl1), "construction": True}
    fin = all(np.isfinite(o["pred"]["depth"]).all() for o in outs.values())
    checks["zoom: exports finite"] = {"pass": bool(fin), "construction": True}
    # sanity (not construction): level 2 engaged; the virtual views see other pixels, so their depth differs
    differs = ran and "l2_depth" in virt and (virt["l2_depth"].shape != real["l2_depth"].shape
                                              or not np.array_equal(virt["l2_depth"], real["l2_depth"]))
    checks["zoom (sanity): level 2 ran and the virtual control changed the level-2 depth"] = {
        "pass": bool(differs), "construction": False, "n_level2": int(real.get("n_level2", 0))}
    pz = outs[("pz", "poisson")]["pred"]["depth"]
    changed = [i for i in range(n) if not np.array_equal(pz[i], real["depth1"][i])]
    own = sorted({int(s) for s in real.get("l2_src", []) if int(s) < n})
    checks["zoom (sanity): the Poisson export changes only frames with their own level-2 views"] = {
        "pass": bool(set(changed) <= set(own)), "construction": False, "changed": changed, "own": own}
    all_pass = all(c["pass"] for c in checks.values() if c["construction"])
    sanity = all(c["pass"] for c in checks.values() if not c["construction"])
    zn.jdump({"weights": args.weights, "device": str(device), "views": len(files), "res": args.res, "checks": checks,
              "all_pass": all_pass, "sanity_pass": sanity}, args.out)
    print(("[parity] construction PASS" if all_pass else "[parity] construction FAILED")
          + (" | sanity PASS" if sanity else " | sanity FAILED (see checks)"))


# ============================================================================= views (CPU)
def cmd_views(args):
    from da3.enhancements.poisson_zoom import PoissonZoomSpec, fuse_frame, poisson_depth_at
    from da3.enhancements.zoomnest import ZoomNestSpec, norm_key
    from da3.enhancements.zoomnest.adapter import META_FILE
    from da3.enhancements.zoomnest.geometry import to44
    from da3.enhancements.zoomnest.metrics import (l2_entries_from_meta, predicted_depth_at, region_frame_metrics,
                                                   rois_from_meta)
    from da3.enhancements.zoomnest.protocol import footprint_mask
    from da3.eval.harness import evaluation_dir, load_scene_exports, unposed_scenes

    cfg, sha = zn.load_config(args.config)
    M = cfg["method"]
    lams = [float(M["lam_primary"])] + [float(x) for x in M["lam_descriptive"]]
    zn.absolutise(args, "out", "bench_root", "work_root", "official_src", "eth3d_zip", "plan")
    plan = json.load(open(args.plan))
    data = plan["dataset"]
    if data not in ("eth3d", "hiroom"):
        raise SystemExit("P0 is defined on ETH3D and HiRoom (dense / laser GT depth)")
    MV, work_root = zn.open_harness(args)
    ds = MV.get(data)()
    zipr = zn.ZipReader(args.eth3d_zip, "eth3d") if (data == "eth3d" and args.eth3d_zip) else None
    work_dir = evaluation_dir(work_root, args.tag)
    rows, spec_text = [], None
    for scene, exports in unposed_scenes(work_dir, data).items():
        t_scene = time.time()
        if not (exports / META_FILE).exists():
            print(f"[views] {data}/{scene}: no {META_FILE}, skipped")
            continue
        sc = load_scene_exports(exports)
        meta = dict(np.load(exports / META_FILE))
        if "pz_spec" not in meta:
            raise SystemExit(f"{exports}: not a --poisson-zoom run (no pz_spec in the meta)")
        spec_text = str(meta["pz_spec"])
        spec = PoissonZoomSpec.parse(spec_text)
        blend = ZoomNestSpec.parse(str(meta["spec"])).blend_band     # #5's frozen blend band (replacement rule)
        row = {"data": data, "scene": scene, "arm": spec.arm, "n_level2": int(meta["n_level2"]),
               "n_rois": int(meta["n_rois"]), "tokens": int(meta["tokens"])}
        entry = plan["scenes"].get(f"{data}/{scene}")
        if entry is None or "depth1" not in meta:
            rows.append(row)
            continue
        keys = [norm_key(f) for f in sc["image_files"]]
        rois = rois_from_meta(meta)
        zoom_of = {z["id"]: float(z["zoom"]) for z in entry["zooms"]}
        read = zn.gt_reader(data, ds.get_data(scene), zipr)
        gtK = [np.asarray(k, np.float64) for k in entry["gt_K"]]
        gtW = [to44(np.asarray(w, np.float64)) for w in entry["gt_w2c"]]
        fusions, finfo = {}, {}

        def fusion(j, lam, cams):
            key = (j, lam, cams)
            if key not in fusions:
                own = l2_entries_from_meta(meta, src=j, exact=cams == "exact")
                t0 = time.time()
                fusions[key] = fuse_frame(meta["depth1"][j], meta["K1"][j], meta["w2c1"][j], rois, own, lam=lam,
                                          tau=float(M["tau"]), max_upsample=int(M["max_upsample"]),
                                          max_unknowns=int(M["max_unknowns"]),
                                          direct_max=int(M["solver"]["direct_max"]))
                if fusions[key] is not None:
                    finfo[f"{j}/{lam:g}/{cams}"] = {**fusions[key].info, "time_s": round(time.time() - t0, 2)}
            return fusions[key]

        cache, pairs = {}, []
        for ev in entry["eval"]:
            for key in ev["frames"]:
                if key not in keys:
                    continue
                j = keys.index(key)
                if j not in cache:
                    cache = {j: read(sc["image_files"][j])}            # one GT map in memory at a time
                g = cache[j]
                if g is None:
                    continue
                mask = footprint_mask(g, gtK[j], gtW[j], np.asarray(ev["lo"]), np.asarray(ev["hi"]))
                d1 = meta["depth1"][j]
                own = l2_entries_from_meta(meta, src=j)
                v = {"level1": region_frame_metrics(g, mask, lambda p, j=j, d1=d1, g=g: predicted_depth_at(
                    p, j, g.shape, d1))}
                if own:
                    if not args.no_replace:
                        v["replace"] = region_frame_metrics(g, mask, lambda p, j=j, g=g, own=own: predicted_depth_at(
                            p, j, g.shape, meta["depth1"][j], meta["K1"][j], meta["w2c1"][j], rois, own, blend))
                    for lam in lams:
                        f = fusion(j, lam, "exact")
                        v[lam_key(lam)] = region_frame_metrics(
                            g, mask, lambda p, f=f, d1=d1, g=g: poisson_depth_at(p, g.shape, d1, f))
                    f = fusion(j, lams[0], "nested")
                    v["poisson_nested"] = region_frame_metrics(
                        g, mask, lambda p, f=f, d1=d1, g=g: poisson_depth_at(p, g.shape, d1, f))
                pairs.append({"zoom_id": ev["zoom_id"], "zoom": zoom_of.get(ev["zoom_id"]), "frame": j,
                              "own_level2": bool(own), "variants": v})
        cache.clear()
        row["pairs"] = pairs
        row["fusion"] = finfo
        row["views_s"] = round(time.time() - t_scene, 1)
        rows.append(row)
        own_p = [p for p in pairs if p["own_level2"]]
        txt = ", ".join(f"{k}={zn._finite_mean([p['variants'][k]['grad'] for p in own_p if k in p['variants']]):.4g}"
                        for k in ["level1", "replace", lam_key(lams[0])])
        print(f"[views] {args.tag} {data}/{scene}: {len(pairs)} pairs ({len(own_p)} with own level 2): {txt}, "
              f"{row['views_s']:.0f} s", flush=True)
    if spec_text is None:
        raise SystemExit(f"no poisson_zoom exports for tag {args.tag} in {work_dir}")
    zn.jdump({"tag": args.tag, "weights": args.weights, "dataset": data, "spec": spec_text,
              "arm": PoissonZoomSpec.parse(spec_text).arm, "config_sha256": sha, "lams": lams,
              "plan_sha256": plan.get("config_sha256"), "protocol_version": plan.get("protocol_version", 1),
              "rows": rows}, args.out)


# ============================================================================= analyse (CPU): gate P0
def scene_table(views, variant: str, metric: str = "grad", pairs: str = "replaced", restrict=None) -> dict:
    """{(dataset, scene): mean of `metric` of `variant` over the scene's pairs}. pairs: "replaced" (own level 2) or
    "all" (a pair without its own level-2 views counts with its level-1 value, as #5's gate Z1). restrict: optional
    {(dataset, scene): set of (zoom_id, frame)} keeping only those pairs."""
    out = {}
    for v in views:
        for r in v["rows"]:
            vals = []
            for p in r.get("pairs", []):
                if pairs == "replaced" and not p["own_level2"]:
                    continue
                k = (r["data"], r["scene"])
                if restrict is not None and (p["zoom_id"], p["frame"]) not in restrict.get(k, set()):
                    continue
                m = p["variants"].get(variant, p["variants"]["level1"] if not p["own_level2"] else None)
                if m is not None and np.isfinite(m.get(metric, np.nan)):
                    vals.append(float(m[metric]))
            if vals:
                out[(r["data"], r["scene"])] = float(np.mean(vals))
    return out


def own_pairs(views) -> dict:
    return {(r["data"], r["scene"]): {(p["zoom_id"], p["frame"]) for p in r.get("pairs", []) if p["own_level2"]}
            for v in views for r in v["rows"]}


def cmd_analyse(args):
    cfg, sha = zn.load_config(args.config)
    n_boot, seed, level = int(cfg["bootstrap"]["n"]), int(cfg["bootstrap"]["seed"]), float(cfg["ci_level"])
    G = cfg["gates"]["P0"]
    prim = lam_key(float(cfg["method"]["lam_primary"]))
    by_arm = defaultdict(list)
    for p in sorted(Path(args.out_dir).glob("views_*.json")):
        v = json.load(open(p))
        by_arm[(v["weights"].split(":", 1)[-1], v["arm"])].append(v)

    def ratio(t, r):
        return float(np.sum(t) / np.sum(r))

    def diff(t, r):
        return float(np.mean(t - r))

    def boot(t, r, stat):
        return zn._boot(t, r, list(t), stat, n_boot, seed, level)

    results, md = {}, ["# Enhancement #6 · poisson_zoom · gate P0", "",
                       f"Config `{Path(args.config).name}` SHA-256 `{sha[:12]}`. Setting [official]. Scene-bootstrap "
                       f"{int(100 * level)}% CIs stratified by dataset; three-way decisions (docs/POISSON_ZOOM.md §6). "
                       "Fine-structure error = #5's log-depth gradient error at GT resolution (lower is better); "
                       "pairs = (region, frame) pairs whose frame has its own level-2 views.", ""]
    for m in sorted({k[0] for k in by_arm}):
        real, virt = by_arm.get((m, "pz_gtcam"), []), by_arm.get((m, "pz_gtcam_virtual"), [])
        res = results[m] = {}
        if not real:
            res["P0"] = {"decision": "n.a. (pz_gtcam not run)"}
            continue
        both = own_pairs(real)
        if virt:
            ov = own_pairs(virt)
            both = {k: s & ov.get(k, set()) for k, s in both.items()}
        gate = {}
        t, r = scene_table(real, prim), scene_table(real, "level1")
        est, lo, hi, n = boot(t, r, ratio)
        gate["a"] = {"estimate": est, "ci": [lo, hi], "n_scenes": n, "rule": f"ratio_at_most {G['a']['threshold']}",
                     "decision": zn.decide(lo, hi, "ratio_at_most", float(G["a"]["threshold"]))}
        if virt:
            t, r = scene_table(real, prim, restrict=both), scene_table(virt, prim, restrict=both)
            est, lo, hi, n = boot(t, r, ratio)
            gate["b"] = {"estimate": est, "ci": [lo, hi], "n_scenes": n, "rule": "ratio below 1.0",
                         "decision": zn.decide(lo, hi, "below", float(G["b"]["threshold"]))}
            vr = scene_table(virt, prim, restrict=both)
            l1 = scene_table(real, "level1", restrict=both)
            keys = [k for k in vr if k in l1]
            v_over_l1 = float(np.sum([vr[k] for k in keys]) / np.sum([l1[k] for k in keys])) if keys else float("nan")
            gate["c"] = {"real_over_virtual": est, "virtual_over_level1": v_over_l1,
                         "holds": bool(np.isfinite(est) and est < 1.0 and np.isfinite(v_over_l1) and v_over_l1 < 1.0)}
        else:
            gate["b"] = {"decision": "n.a. (control not run)"}
            gate["c"] = {"holds": False, "note": "control not run"}
        t, r = scene_table(real, prim, "abs_rel"), scene_table(real, "level1", "abs_rel")
        est, lo, hi, n = boot(t, r, diff)
        gate["d"] = {"estimate": est, "ci": [lo, hi], "n_scenes": n, "rule": f"at_most {G['d']['margin']}",
                     "decision": zn.decide(lo, hi, "at_most", float(G["d"]["margin"]))}
        ok = (gate["a"]["decision"] == "PASS" and gate["b"].get("decision") == "PASS" and gate["c"]["holds"]
              and gate["d"]["decision"] == "PASS")
        gate["decision"] = "PASS" if ok else ("FAIL" if gate["a"]["decision"] == "FAIL" else "not passed")
        res["P0"] = gate

        # descriptive: every variant vs level 1 (replaced pairs and all pairs), per dataset and zoom
        variants = sorted({k for v in real for r in v["rows"] for p in r.get("pairs", []) for k in p["variants"]})
        desc = {}
        for arm_name, vs in (("pz_gtcam", real), ("pz_gtcam_virtual", virt)):
            if not vs:
                continue
            for var in variants:
                for pairs in ("replaced", "all"):
                    for dsel in ("all", "eth3d", "hiroom"):
                        tv = {k: x for k, x in scene_table(vs, var, pairs=pairs).items() if dsel in ("all", k[0])}
                        rv = {k: x for k, x in scene_table(real, "level1", pairs=pairs).items() if dsel in ("all", k[0])}
                        e, a, b, nn = boot(tv, rv, ratio)
                        desc[f"{arm_name}|{var}|{pairs}|{dsel}"] = {"ratio": e, "ci": [a, b], "n_scenes": nn}
        res["descriptive"] = desc
        # sanity: level 1 identical in the real and the virtual run (the same level-1 pass)
        if virt:
            a, b = scene_table(real, "level1", pairs="all"), scene_table(virt, "level1", pairs="all")
            dd = [abs(a[k] - b[k]) for k in a if k in b]
            res["level1_real_vs_virtual_max_abs_diff"] = max(dd) if dd else float("nan")
        # reproduction of #5's Z1 (descriptive): level 1 vs Z1's released, replace vs Z1's zoomnest_gtcam
        if args.z1_dir and list(Path(args.z1_dir).glob(f"views_zn_{m}_*.json")):
            rep = {}
            for zarm, var in (("released", "level1"), ("zoomnest_gtcam", "replace")):
                z1 = {}
                for p in Path(args.z1_dir).glob(f"views_zn_{m}_*__{zarm}.json"):
                    for r in json.load(open(p))["rows"]:
                        if np.isfinite(r.get("roi_fine", np.nan)):
                            z1[(r["data"], r["scene"])] = float(r["roi_fine"])
                ours = scene_table(real, var, pairs="all")
                rel = [abs(ours[k] - z1[k]) / max(abs(z1[k]), 1e-12) for k in ours if k in z1]
                rep[f"{var} vs Z1 {zarm}"] = {"scenes": len(rel), "max_rel_diff": max(rel) if rel else float("nan"),
                                              "median_rel_diff": float(np.median(rel)) if rel else float("nan")}
            res["z1_reproduction"] = rep
        # without #5's output: the committed per-dataset Z1 means (reports/figures/zoomnest/z1_da3-small/analysis.json)
        elif args.z1_analysis and Path(args.z1_analysis).exists():
            tab = json.load(open(args.z1_analysis))["results"].get(m, {}).get("table", {})
            rep = {}
            for zarm, var in (("released", "level1"), ("zoomnest_gtcam", "replace")):
                ours = scene_table(real, var, pairs="all")
                for dset in ("eth3d", "hiroom"):
                    z1v = tab.get(zarm, {}).get(f"roi_fine_{dset}", float("nan"))
                    vals = [x for k, x in ours.items() if k[0] == dset]
                    mine = float(np.mean(vals)) if vals else float("nan")
                    rep[f"{var} vs Z1 {zarm} ({dset} mean)"] = {
                        "scenes": len(vals), "ours": mine, "z1": z1v,
                        "max_rel_diff": abs(mine - z1v) / max(abs(z1v), 1e-12) if np.isfinite(mine) else float("nan")}
            res["z1_reproduction"] = rep
        # solver / edge statistics
        fi = [f for v in real for r in v["rows"] for k, f in r.get("fusion", {}).items() if k.endswith("/exact")]
        if fi:
            e = {c: float(np.sum([f["edges"][c] for f in fi])) for c in ("zoom", "occlusion", "seam")}
            tot = max(sum(e.values()), 1.0)
            res["solver"] = {"frames": len(fi), "u_median": float(np.median([f["u"] for f in fi])),
                             "unknowns_median": float(np.median([f["n_omega"] for f in fi])),
                             "cg_share": float(np.mean([f["solver"]["method"] == "cg" for f in fi])),
                             "residual_max": float(np.max([f["solver"]["residual"] for f in fi])),
                             "time_s_total": float(np.sum([f["time_s"] for f in fi])),
                             "edge_share": {c: e[c] / tot for c in e},
                             "rel_change_median": float(np.median([f["rel_change"] for f in fi]))}

        def ci(x):
            return f"{x['estimate']:.4g} [{x['ci'][0]:.4g}, {x['ci'][1]:.4g}] (n={x['n_scenes']})" if "ci" in x else "-"

        md += [f"## {m}", "", "| Gate | Test vs reference | Estimate [CI] | Rule | Decision |", "|---|---|---|---|---|",
               f"| P0a | poisson (λ={cfg['method']['lam_primary']}) / level 1, fine structure | {ci(gate['a'])} | "
               f"{gate['a']['rule']} | **{gate['a']['decision']}** |",
               f"| P0b | poisson real / virtual-zoom control | {ci(gate['b'])} | {gate['b'].get('rule', '')} | "
               f"**{gate['b'].get('decision')}** |",
               f"| P0c | order real < virtual < level 1 | real/virtual {gate['c'].get('real_over_virtual', float('nan')):.4g}, "
               f"virtual/level 1 {gate['c'].get('virtual_over_level1', float('nan')):.4g} | point estimates | "
               f"**{'holds' if gate['c']['holds'] else 'does not hold'}** |",
               f"| P0d | poisson − level 1, ROI AbsRel | {ci(gate['d'])} | {gate['d']['rule']} | **{gate['d']['decision']}** |",
               "", f"**P0 ({G['decision']}): {gate['decision']}**"
               + ("" if gate["decision"] == "PASS" else " -> #6 stops here (pre-registered, docs/POISSON_ZOOM.md §6)."),
               "", "| Arm | Variant | replaced pairs: ratio to level 1 [CI] | ETH3D | HiRoom | all pairs (Z1-comparable) |",
               "|---|---|---|---|---|---|"]
        for key in sorted({k.rsplit("|", 2)[0] for k in desc}):
            def cell(pairs, dsel):
                x = desc.get(f"{key}|{pairs}|{dsel}", {})
                return (f"{x['ratio']:.3f} [{x['ci'][0]:.3f}, {x['ci'][1]:.3f}]"
                        if x and np.isfinite(x.get("ratio", np.nan)) else "-")
            arm_name, var = key.split("|")
            md.append(f"| {arm_name} | {var} | {cell('replaced', 'all')} | {cell('replaced', 'eth3d')} | "
                      f"{cell('replaced', 'hiroom')} | {cell('all', 'all')} |")
        if "solver" in res:
            s = res["solver"]
            md += ["", f"Solver (exact cameras, every λ): {s['frames']} frame solves, fine-grid factor median "
                   f"{s['u_median']:g}, unknowns median {s['unknowns_median']:.0f}, CG share {s['cg_share']:.2f}, max "
                   f"relative residual {s['residual_max']:.1e}, {s['time_s_total'] / 60:.1f} min; edges taking the level-2 "
                   f"difference {100 * s['edge_share']['zoom']:.1f}%, occlusion {100 * s['edge_share']['occlusion']:.2f}%, "
                   f"seams {100 * s['edge_share']['seam']:.2f}%; median |change| / depth {s['rel_change_median']:.4f}."]
        if "level1_real_vs_virtual_max_abs_diff" in res:
            md.append(f"Level 1 real vs virtual run, max |difference| of the per-scene error: "
                      f"{res['level1_real_vs_virtual_max_abs_diff']:.3g} (must be 0: one level-1 pass).")
        for k, x in res.get("z1_reproduction", {}).items():
            md.append(f"Reproduction, {k}: {x['scenes']} scenes, max relative difference {x['max_rel_diff']:.2e}.")
        md.append("")
    out = Path(args.out_dir)
    zn.jdump({"config_sha256": sha, "results": results}, out / "p0_analysis.json")
    zn.jdump({m: r.get("P0", {}).get("decision") for m, r in results.items()}, out / "gates.json")
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("parity")
    p.add_argument("--weights", default="official:da3-small")
    p.add_argument("--images", required=True)
    p.add_argument("--views", type=int, default=8)
    p.add_argument("--res", type=int, default=504)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", required=True)

    p = sub.add_parser("views")
    p.add_argument("--official-src", required=True)
    p.add_argument("--bench-root", required=True)
    p.add_argument("--work-root", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--plan", required=True)
    p.add_argument("--weights", default="official:da3-small")
    p.add_argument("--eth3d-zip", default="")
    p.add_argument("--config", default=str(CONFIG))
    p.add_argument("--no-replace", action="store_true", help="skip #5's replacement rule (descriptive only)")
    p.add_argument("--out", required=True)

    p = sub.add_parser("analyse")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--config", default=str(CONFIG))
    p.add_argument("--z1-dir", default="", help="#5's output folder with views_zn_*.json (reproduction check)")
    p.add_argument("--z1-analysis", default=str(REPO / "reports" / "figures" / "zoomnest" / "z1_da3-small" /
                                                "analysis.json"),
                   help="used when --z1-dir has no views: Z1's committed per-dataset means (reproduction check)")

    args = ap.parse_args()
    {"parity": cmd_parity, "views": cmd_views, "analyse": cmd_analyse}[args.cmd](args)


if __name__ == "__main__":
    main()
