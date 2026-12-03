"""Enhancement #5, ZoomNest: experiments around the "+zoom" Sec. 6 protocol (docs/ZOOMNEST.md).

Sub-commands, in the order notebook 11_zoomnest runs them:

  inspect   CPU  session-1 dataset check (ZOOMNEST.md §10): per dataset, the released scene data fields, frame
                 counts, image and GT sizes, GT depth availability; for ETH3D also what the zip holds per folder
                 (the full-resolution GT depth maps are ~100 MB each, so they are read from the zip, not extracted)
  protocol  CPU  the frozen "+zoom" plan of one dataset (configs/zoomnest_analysis.yaml must be frozen): the harness'
                 sampled frames (seed 42, <= 100), GT cameras, the zoomed photos (source frames, regions by the
                 dataset's selector) and the evaluation footprints (frames whose GT surface enters each region)
  parity    GPU  gate Z0 with the released weights: no zoomed photo => every arm bit-identical to the released
                 adapter; with a zoomed photo: level-1 cameras identical across arms, level 2 runs, exports finite
  views     CPU  ROI metrics of one run written by eval_bench.py --zoomnest (one arm, one dataset): fine-structure
                 error and AbsRel in the plan's (region, frame) footprints at GT resolution (ETH3D, HiRoom), local
                 Chamfer distance of the fused reconstruction in the region boxes (DTU), pose AUC per scene
  analyse   CPU  pre-registered gates Z0-Z5 (configs/zoomnest_analysis.yaml), tables, summary.md

Setting [official]: the released weights, network unchanged.

  python scripts/zoomnest_eval.py protocol --official-src /kaggle/working/Depth-Anything-3/src \
      --bench-root /tmp/da3bench --work-root /tmp/zn_work --dataset hiroom --out /kaggle/working/zoomnest/plan_hiroom.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "zoomnest_analysis.yaml"
# protocol v2 (2026-11-30, before any arm ran; ZOOMNEST.md §14): ETH3D's laser GT covers ~10% of a DSLR image, so the
# region selector's 60% valid-GT rule (from #2) left 32 of 44 zoomed photos without a region. v2: 20% for ETH3D, and a
# source frame without a region hands its slot to the next frame of a seeded fallback order. HiRoom / DTU: unchanged.
PROTOCOL_VERSION = 2
MIN_VALID = {"eth3d": 0.2}          # select_regions' min_valid (default 0.6, as in #2)


def dtu_gt(bench_root: str, scene: str):
    """DTU GT surface (mm) as the released harness evaluates it: Points/stl/stl{id:03}_total.ply, kept above the
    ground plane of SampleSet/mvs_data/ObsMask/Plane{id}.mat."""
    import open3d as o3d
    from scipy.io import loadmat

    sid = int(scene[4:])
    root = Path(bench_root) / "dtu"
    P = np.asarray(o3d.io.read_point_cloud(str(root / "Points" / "stl" / f"stl{sid:03}_total.ply")).points, np.float64)
    plane = root / "SampleSet" / "mvs_data" / "ObsMask" / f"Plane{sid}.mat"
    if plane.exists():
        pl = np.asarray(loadmat(str(plane))["P"], np.float64).reshape(1, 4)
        P = P[(np.c_[P, np.ones(len(P))] * pl).sum(-1) > 0]
    return P


def visible_region(P, K, w2c, box, hw, bin_px: int = 4, tol: float = 0.01):
    """GT points visible in a frame's region box (z-buffer on bin_px bins: points within tol of the nearest one)."""
    from da3.enhancements.zoomnest.geometry import inside, project

    uv, z = project(P, K, w2c)
    x0, y0, w, h = box
    ok = inside(uv, hw) & (z > 0) & (uv[:, 0] >= x0) & (uv[:, 0] < x0 + w) & (uv[:, 1] >= y0) & (uv[:, 1] < y0 + h)
    P, uv, z = P[ok], uv[ok], z[ok]
    if not len(P):
        return P
    b = (uv[:, 1] // bin_px).astype(np.int64) * (int(hw[1]) // bin_px + 1) + (uv[:, 0] // bin_px).astype(np.int64)
    order = np.unique(b, return_inverse=True)[1]
    zmin = np.full(order.max() + 1, np.inf)
    np.minimum.at(zmin, order, z)
    return P[z <= zmin[order] * (1.0 + tol)]


def jdump(obj, path):
    def conv(o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return str(o)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=conv), encoding="utf-8")
    print("wrote", path)


def absolutise(args, *names):
    for n in names:
        v = getattr(args, n, None)
        if v:
            setattr(args, n, str(Path(v).resolve()))


def open_harness(args):
    """chdir into the harness workspace and import the released dataset registry."""
    from da3.eval.harness import prepare_workspace

    work_root = prepare_workspace(args.work_root, args.bench_root)
    os.chdir(work_root)
    sys.path.insert(0, str(Path(args.official_src).resolve()))
    from depth_anything_3.bench.registries import MV_REGISTRY

    return MV_REGISTRY, work_root


def harness_sample(n: int, max_frames: int = 100) -> list:
    """The released harness' frame sampling (Evaluator._sample_frames): seed 42, sorted (as foveated_eval.py)."""
    if max_frames <= 0 or n <= max_frames:
        return list(range(n))
    random.seed(42)
    idx = list(range(n))
    random.shuffle(idx)
    return sorted(idx[:max_frames])


def load_config(path) -> tuple[dict, str]:
    import yaml

    raw = Path(path).read_bytes()
    return yaml.safe_load(raw), hashlib.sha256(raw).hexdigest()


class ZipReader:
    """Members of a DA3-BENCH zip by path below the dataset folder ('<scene>/<rel>'), read into memory."""

    def __init__(self, zip_path: str, data: str):
        self.zf = zipfile.ZipFile(zip_path)
        self.index = {}
        for info in self.zf.infolist():
            if info.is_dir():
                continue
            parts = info.filename.replace("\\", "/").split("/")
            if data in parts:
                parts = parts[parts.index(data) + 1:]
            self.index["/".join(parts)] = info

    def read(self, rel: str) -> bytes | None:
        info = self.index.get(rel)
        return None if info is None else self.zf.read(info)

    def folder_sizes(self, depth: int = 2) -> dict:
        out = defaultdict(lambda: [0, 0])
        for rel, info in self.index.items():
            key = "/".join(rel.split("/")[1:1 + depth]) or rel
            out[key][0] += 1
            out[key][1] += info.file_size
        return {k: {"files": v[0], "GB": round(v[1] / 2**30, 3)} for k, v in sorted(out.items())}


def gt_reader(data: str, sd, zipr: ZipReader | None = None):
    """read(image_file) -> full-resolution GT depth (metres, 0 = invalid) or None; from disk, else from the zip."""
    import cv2

    from da3.eval.gt_depth import GT_DEPTH_DATASETS, gt_depth_index, read_gt_depth

    from da3.enhancements.zoomnest.protocol import norm_key

    if data not in GT_DEPTH_DATASETS:
        return None
    index = gt_depth_index(data, sd)
    by_key = {norm_key(f): e for f, e in index.items()}      # export paths may be spelled differently

    def read(f):
        e = index.get(str(f)) or by_key.get(norm_key(f))
        if e is None:
            return None
        dpath, mpath, shape = e
        if dpath and os.path.exists(dpath):
            return read_gt_depth(data, dpath, mpath, shape=shape)
        if zipr is None or data != "eth3d" or shape is None:
            return None
        rel = dpath.replace("\\", "/").split("/eth3d/", 1)[-1]
        raw = zipr.read(rel)
        if raw is None:
            return None
        d = np.frombuffer(raw, np.float32).reshape(shape).copy()
        d = np.where(np.isfinite(d) & (d > 0), d, 0.0).astype(np.float32)
        if mpath:
            mraw = zipr.read(mpath.replace("\\", "/").split("/eth3d/", 1)[-1])
            if mraw is not None:
                m = cv2.imdecode(np.frombuffer(mraw, np.uint8), cv2.IMREAD_GRAYSCALE)
                if m is not None and m.shape == d.shape:
                    d[m == 1] = 0.0
        return d

    return read


# ============================================================================= inspect (CPU)
def cmd_inspect(args):
    from da3.io_utils import read_rgb

    absolutise(args, "out", "bench_root", "work_root", "official_src", "eth3d_zip")
    MV, _ = open_harness(args)
    report = {}
    for data in args.datasets:
        rec = {}
        try:
            ds = MV.get(data)()
            scenes = list(ds.SCENES)
            rec["n_scenes"] = len(scenes)
            sd = ds.get_data(scenes[0])
            rec["first_scene"] = scenes[0]
            rec["fields"] = sorted(a for a in dir(sd) if not a.startswith("_"))
            rec["n_images"] = len(sd.image_files)
            rec["first_image"] = str(sd.image_files[0])
            rec["image_exists"] = os.path.exists(str(sd.image_files[0]))
            if rec["image_exists"]:
                rec["image_hw"] = list(read_rgb(str(sd.image_files[0])).shape[:2])
            for f in ("extrinsics", "intrinsics"):
                if hasattr(sd, f):
                    a = np.asarray(getattr(sd, f))
                    rec[f"{f}_shape"] = list(a.shape)
            if hasattr(sd, "intrinsics"):
                rec["first_K"] = np.asarray(sd.intrinsics)[0].tolist()
            aux = getattr(sd, "aux", None)
            if aux is not None:
                try:
                    rec["aux_keys"] = sorted(aux.keys())
                    rec["aux_examples"] = {k: (str(aux[k][0]) if hasattr(aux[k], "__len__") and len(aux[k]) else str(aux[k]))
                                           for k in rec["aux_keys"]}
                except Exception as e:                                   # noqa: BLE001
                    rec["aux_error"] = repr(e)
            zipr = ZipReader(args.eth3d_zip, "eth3d") if (data == "eth3d" and args.eth3d_zip) else None
            read = gt_reader(data, sd, zipr)
            if read is not None:
                g = read(sd.image_files[0])
                rec["gt_depth"] = None if g is None else {"hw": list(g.shape), "valid": float((g > 0).mean()),
                                                          "median_m": float(np.median(g[g > 0])) if (g > 0).any() else None}
            if zipr is not None:
                rec["zip_folders_first_scene"] = {k: v for k, v in zipr.folder_sizes().items()}
        except Exception as e:                                           # noqa: BLE001
            rec["error"] = repr(e)
        report[data] = rec
        print(f"[inspect] {data}: {json.dumps(rec, default=str)[:1500]}")
    jdump(report, args.out)


# ============================================================================= protocol (CPU)
def cmd_protocol(args):
    from da3.enhancements.foveated.zoom import select_regions
    from da3.enhancements.zoomnest.protocol import footprint_mask, norm_key, pick_sources, region_box, region_points
    from da3.io_utils import read_rgb

    absolutise(args, "out", "bench_root", "work_root", "official_src", "eth3d_zip", "config")
    cfg, sha = load_config(args.config)
    if cfg.get("status") != "frozen":
        raise SystemExit(f"{args.config} is not frozen (status: {cfg.get('status')}); freeze it before any run")
    pc = cfg["protocol"]
    data = args.dataset
    dcfg = pc["datasets"][data]
    zlist = [float(z) for z, k in sorted(((float(z), int(k)) for z, k in dcfg["zooms"].items())) for _ in range(k)]
    selector = dcfg["selector"]
    MV, _ = open_harness(args)
    ds = MV.get(data)()
    scenes = list(ds.SCENES)[: args.max_scenes] if args.max_scenes > 0 else list(ds.SCENES)
    zipr = ZipReader(args.eth3d_zip, "eth3d") if (data == "eth3d" and args.eth3d_zip) else None
    plan = {"version": 1, "protocol_version": PROTOCOL_VERSION, "dataset": data, "config": str(Path(args.config).name), "config_sha256": sha,
            "max_frames": args.max_frames, "selector": selector, "zooms": zlist, "scenes": {}, "skipped": {}}
    for scene in scenes:
        sd = ds.get_data(scene)
        sel = harness_sample(len(sd.image_files), args.max_frames)
        files = [str(sd.image_files[i]) for i in sel]
        if len(files) < 3:
            plan["skipped"][scene] = "fewer than 3 frames"
            continue
        keys = [norm_key(f) for f in files]
        from da3.enhancements.zoomnest.geometry import to44

        gt_w2c = np.stack([to44(w) for w in np.asarray(sd.extrinsics, np.float64)[sel]])
        gt_K = np.asarray(sd.intrinsics, np.float64)[sel]
        read = gt_reader(data, sd, zipr)
        seed = (zlib.crc32(f"{data}/{scene}".encode()) ^ int(pc["zoom_source_seed"])) & 0x7FFFFFFF
        srcs = pick_sources(len(files), len(zlist), seed)
        fallback = [int(j) for j in np.random.default_rng(seed + 1).permutation(len(files)) if int(j) not in srcs]
        used = set(srcs)
        min_valid = MIN_VALID.get(data, 0.6)
        stl = dtu_gt(args.bench_root, scene) if data == "dtu" else None
        zooms, regions, dtu_evals = [], [], []
        for zid, z in enumerate(zlist):
            tries = [srcs[zid]] + [j for j in fallback if j not in used]
            box = None
            for s in tries:
                img = read_rgb(files[s])
                if selector == "oracle":
                    gt = read(files[s]) if read is not None else None
                    if gt is None or gt.shape[:2] != img.shape[:2]:
                        continue
                else:
                    gt = np.ones(img.shape[:2], np.float32)
                boxes = select_regions(gt, zoom=z, n=1, mode=selector, image=img, seed=seed + zid, min_valid=min_valid)
                if boxes:
                    box = [int(v) for v in boxes[0]]
                    used.add(s)
                    break
            if box is None:
                plan["skipped"][f"{scene}#{zid}"] = f"no frame with a region (min_valid {min_valid})"
                continue
            zooms.append({"id": zid, "source": keys[s], "zoom": z, "box": box, "selector": selector,
                          "fallback": s != srcs[zid]})
            if selector == "oracle":
                X = region_points(gt, gt_K[s], gt_w2c[s], box, stride=4)
                if len(X) >= 50:
                    lo, hi = region_box(X)
                    regions.append({"zoom_id": zid, "source_index": s, "lo": lo, "hi": hi})
            elif stl is not None:
                X = visible_region(stl, gt_K[s], gt_w2c[s], box, img.shape[:2])
                if len(X) >= 50:
                    lo, hi = region_box(X)
                    dtu_evals.append({"zoom_id": zid, "lo": np.asarray(lo).tolist(), "hi": np.asarray(hi).tolist(),
                                      "n_gt_visible": int(len(X))})
        evals = list(dtu_evals)
        if regions and read is not None:
            counts = {r["zoom_id"]: {} for r in regions}
            for j, f in enumerate(files):
                g = read(f)
                if g is None:
                    continue
                for r in regions:
                    m = footprint_mask(g, gt_K[j], gt_w2c[j], r["lo"], r["hi"], stride=4)
                    counts[r["zoom_id"]][j] = int(m.sum()) * 16, g.size
            for r in regions:
                c = counts[r["zoom_id"]]
                ok = [j for j, (n_px, total) in c.items() if n_px >= args.min_footprint * total or j == r["source_index"]]
                ok = sorted(ok, key=lambda j: (j != r["source_index"], -c[j][0]))[: args.eval_frames]
                evals.append({"zoom_id": r["zoom_id"], "lo": np.asarray(r["lo"]).tolist(), "hi": np.asarray(r["hi"]).tolist(),
                              "frames": [keys[j] for j in ok], "footprint_px": [c[j][0] for j in ok]})
        plan["scenes"][f"{data}/{scene}"] = {
            "frames": keys, "gt_K": gt_K.tolist(), "gt_w2c": gt_w2c[:, :3, :4].tolist(), "zooms": zooms, "eval": evals,
            "note": "" if selector == "oracle" else "texture selector: evaluation footprints come from the GT point "
                                                    "clouds (local Chamfer), not from per-frame GT depth"}
        print(f"[protocol] {data}/{scene}: {len(files)} frames, {len(zooms)} zoomed photos, {len(evals)} eval regions")
    jdump(plan, args.out)


# ============================================================================= parity (GPU): gate Z0
def cmd_parity(args):
    from da3.enhancements.foveated.zoom import render_zoom, zoom_view
    from da3.enhancements.zoomnest import ARMS, ZoomNestSpec
    from da3.enhancements.zoomnest.adapter import ZoomNestAPI
    from da3.eval.bench_adapter import OursAsOfficialAPI
    from da3.io_utils import list_images, read_rgb

    device = torch.device(args.device)
    from da3.checkpoint_io import official_model

    model, _ = official_model(args.weights.split(":", 1)[1])
    model = model.eval().to(device)
    files = [str(p) for p in list_images(args.images)[: args.views]]
    if len(files) < 4:
        raise SystemExit(f"need >= 4 images in {args.images}")
    ref = OursAsOfficialAPI(model, device, process_res=args.res).predict(files)
    checks = {}
    for arm in ARMS:
        pred = ZoomNestAPI(model, device, spec=ZoomNestSpec(arm=arm, res=args.res)).predict(files)
        diffs = {k: float(np.abs(np.asarray(ref[k], np.float64) - np.asarray(pred[k], np.float64)).max())
                 for k in ("depth", "conf", "extrinsics", "intrinsics")}
        exact = all(np.array_equal(ref[k], pred[k]) for k in diffs)
        checks[f"no zoomed photo, arm {arm}: bit-identical to the released adapter"] = {
            "pass": bool(exact), "z0": True, "max_abs_diff": diffs, "criterion": "bit-identical"}
        print(f"[parity] {arm}: bit-identical={exact} {diffs}")

    # with one zoomed photo (a 2x virtual telephoto of frame 1, rendered with a nominal pinhole camera)
    originals = [read_rgb(f) for f in files]
    H, W = originals[1].shape[:2]
    f0 = 0.8 * max(H, W)
    K0 = np.array([[f0, 0, W / 2.0], [0, f0, H / 2.0], [0, 0, 1.0]])
    box = (W // 4, H // 4, W // 2, H // 2)
    zv = zoom_view(K0, box, (H // 2, W // 2))
    zoomed = render_zoom(originals[1], K0, zv)
    photos, zooms = originals + [zoomed], [1.0] * len(originals) + [2.0]
    outs = {}
    for arm in ("released", "fuse_only", "zoomnest", "zoomnest_view", "zoomnest_mono", "zoomnest_mixed", "zoomnest_x2",
                "released_hi"):
        r = ZoomNestAPI(model, device, spec=ZoomNestSpec(arm=arm, res=args.res)).run_photos(photos, zooms, len(originals))
        outs[arm] = r
        info = json.loads(str(r["meta"]["info"]))
        print(f"[parity] zoom {arm}: rois={r['meta']['n_rois']} level2={r['meta']['n_level2']} tokens={r['meta']['tokens']} "
              f"passes={r['meta']['passes']} rois_info={[{k: v for k, v in x.items() if k != 'candidates'} for x in info.get('rois', [])]}")
    base = outs["released"]["pred"]
    same = {a: bool(np.array_equal(o["pred"]["extrinsics"], base["extrinsics"]) and
                    np.array_equal(o["pred"]["intrinsics"], base["intrinsics"]))
            for a, o in outs.items() if a != "released_hi"}
    finite = {a: bool(np.isfinite(o["pred"]["depth"]).all()) for a, o in outs.items()}
    zn = outs["zoomnest"]["meta"]
    ran = bool(int(zn["n_rois"]) >= 1 and int(zn["n_level2"]) >= 2)
    changed = bool(not np.array_equal(outs["zoomnest"]["pred"]["depth"], base["depth"])) if ran else False
    hi_tokens = int(outs["released_hi"]["meta"]["tokens"])
    zn_tokens = int(zn["tokens"])
    checks["zoom: level-1 cameras identical in every arm (Z0 construction)"] = {
        "pass": all(same.values()), "z0": True, "per_arm": same}
    checks["zoom: exports finite"] = {"pass": all(finite.values()), "z0": True, "per_arm": finite}
    # sanity (not gate Z0): on this video, with a nominal camera for the zoomed photo, level 2 should engage
    checks["zoom (sanity): zoomnest found the ROI, ran level 2 and changed the frames' depth"] = {
        "pass": ran and changed, "z0": False, "n_rois": int(zn["n_rois"]), "n_level2": int(zn["n_level2"]),
        "info": json.loads(str(zn["info"]))}
    checks["zoom (sanity): released_hi spends about the tokens of zoomnest"] = {
        "pass": bool(abs(hi_tokens - zn_tokens) <= 0.25 * zn_tokens), "z0": False, "released_hi": hi_tokens,
        "zoomnest": zn_tokens}
    all_pass = all(c["pass"] for c in checks.values() if c["z0"])
    sanity = all(c["pass"] for c in checks.values() if not c["z0"])
    jdump({"weights": args.weights, "device": str(device), "views": len(files), "res": args.res,
           "checks": checks, "all_pass": all_pass, "sanity_pass": sanity}, args.out)
    print(("[parity] Z0 PASS" if all_pass else "[parity] Z0 FAILED") + (" | sanity PASS" if sanity else " | sanity FAILED (see checks)"))


# ============================================================================= views (CPU): ROI metrics of one run
def _finite_mean(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(xs)) if xs else float("nan")


def cmd_views(args):
    from da3.enhancements.zoomnest import ZoomNestSpec, norm_key
    from da3.enhancements.zoomnest.adapter import META_FILE
    from da3.enhancements.zoomnest.fusion import fused_points
    from da3.enhancements.zoomnest.geometry import to44, unproject
    from da3.enhancements.zoomnest.metrics import (l2_entries_from_meta, local_chamfer, own_grid_tile,
                                                   pair_diagnostic, predicted_depth_at, region_frame_metrics,
                                                   rois_from_meta)
    from da3.enhancements.zoomnest.protocol import footprint_mask
    from da3.eval.harness import evaluation_dir, load_scene_exports, unposed_scenes
    from da3.eval.metrics import align_sim3_ransac, pose_metrics

    absolutise(args, "out", "bench_root", "work_root", "official_src", "eth3d_zip", "plan")
    plan = json.load(open(args.plan))
    data = plan["dataset"]
    MV, work_root = open_harness(args)
    ds = MV.get(data)()
    zipr = ZipReader(args.eth3d_zip, "eth3d") if (data == "eth3d" and args.eth3d_zip) else None
    work_dir = evaluation_dir(work_root, args.tag)
    rows, spec_text = [], None
    for scene, exports in unposed_scenes(work_dir, data).items():
        t_scene = time.time()
        if not (exports / META_FILE).exists():
            print(f"[views] {data}/{scene}: no {META_FILE} (not a --zoomnest run?), skipped")
            continue
        sc = load_scene_exports(exports)
        meta = dict(np.load(exports / META_FILE))
        spec_text = str(meta["spec"])
        spec = ZoomNestSpec.parse(spec_text)
        res = sc["results"]
        info = json.loads(str(meta["info"]))
        pm = pose_metrics(res["extrinsics"], sc["gt_extrinsics"])
        row = {"data": data, "scene": scene, "arm": spec.arm, "auc30": 100 * pm["auc30"], "auc03": 100 * pm["auc03"],
               "tokens": int(meta["tokens"]), "passes": int(meta["passes"]), "time_s": float(meta["time_s"]),
               "n_rois": int(meta["n_rois"]), "n_level2": int(meta["n_level2"]),
               "fallbacks": sum(1 for r in info.get("rois", []) if r.get("fallback")),
               "nest": [r.get("nest", "") for r in info.get("rois", [])]}
        entry = plan["scenes"].get(f"{data}/{scene}")
        if entry is None:
            rows.append(row)
            continue
        keys = [norm_key(f) for f in sc["image_files"]]
        is_l2 = spec.level2 and "depth1" in meta
        rois = rois_from_meta(meta) if "roi_lo" in meta else []
        zoom_of = {z["id"]: float(z["zoom"]) for z in entry["zooms"]}
        if data in ("eth3d", "hiroom"):
            read = gt_reader(data, ds.get_data(scene), zipr)
            gtK = [np.asarray(k, np.float64) for k in entry["gt_K"]]
            gtW = [to44(np.asarray(w, np.float64)) for w in entry["gt_w2c"]]
            cache, pairs = {}, []
            for ev in entry["eval"]:
                for key in ev["frames"]:
                    if key not in keys:
                        continue
                    j = keys.index(key)
                    if j not in cache:
                        cache[j] = read(sc["image_files"][j])
                    g = cache[j]
                    if g is None:
                        continue
                    mask = footprint_mask(g, gtK[j], gtW[j], np.asarray(ev["lo"]), np.asarray(ev["hi"]))
                    own = l2_entries_from_meta(meta, src=j) if is_l2 else []
                    if is_l2:
                        fn = (lambda pts, j=j, own=own, g=g: predicted_depth_at(
                            pts, j, g.shape, meta["depth1"][j], meta["K1"][j], meta["w2c1"][j], rois, own,
                            spec.blend_band))
                    else:
                        fn = (lambda pts, j=j, g=g: predicted_depth_at(pts, j, g.shape, res["depth"][j]))
                    m = region_frame_metrics(g, mask, fn)
                    pair = {"zoom_id": ev["zoom_id"], "zoom": zoom_of.get(ev["zoom_id"]), "frame": j,
                            "own_level2": bool(own), **m}
                    if args.diag and own:      # post-hoc diagnostic (ZOOMNEST.md §14), descriptive
                        own_x = l2_entries_from_meta(meta, src=j, exact=True)
                        args_l2 = (meta["K1"][j], meta["w2c1"][j], rois)
                        pair["diag"] = pair_diagnostic(
                            g, mask,
                            lambda pts, info, j=j, own=own, g=g, a=args_l2: predicted_depth_at(
                                pts, j, g.shape, meta["depth1"][j], *a, own, spec.blend_band, info=info),
                            lambda pts, j=j, g=g: predicted_depth_at(pts, j, g.shape, meta["depth1"][j]),
                            lambda pts, j=j, own_x=own_x, g=g, a=args_l2: predicted_depth_at(
                                pts, j, g.shape, meta["depth1"][j], *a, own_x, spec.blend_band))
                    pairs.append(pair)
            if args.diag and is_l2 and "l2_src" in meta:
                # each level-2 view on its own grid, before any transfer into a frame (frames' views only: a zoomed
                # photo has no GT map of its own)
                n_exp, nest_of = int(meta["n_export"]), [r.get("nest", "") for r in info.get("rois", [])]
                tiles = []
                ks = [k for k in range(len(meta["l2_src"])) if bool(meta["l2_ok"][k]) and int(meta["l2_src"][k]) < n_exp]
                for s in sorted({int(meta["l2_src"][k]) for k in ks}):
                    gs = cache[s] if s in cache else read(sc["image_files"][s])     # not cached: one source at a time
                    if gs is None:
                        continue
                    for k in [k for k in ks if int(meta["l2_src"][k]) == s]:
                        ri = int(meta["l2_roi"][k])
                        d = own_grid_tile(meta["l2_depth"][k], meta["l2_valid"][k], meta["l2_K_true"][k],
                                          meta["l2_R_v"][k], meta["depth1"][s], meta["K1"][s], meta["w2c1"][s], gs,
                                          meta["K_full"][s], meta["hw_full"][s], rois[ri])
                        tiles.append({"roi": ri, "src": s, "tile": int(meta["l2_tile"][k]),
                                      "nest": nest_of[ri] if ri < len(nest_of) else "",
                                      "f_ratio": float(meta["l2_K"][k][0, 0] / meta["l2_K_true"][k][0, 0]),
                                      "upscale": float(meta["l2_upscale"][k]), **d})
                    del gs
                row["diag_tiles"] = tiles
            row["pairs"] = pairs
            row["roi_fine"] = _finite_mean([p["grad"] for p in pairs])
            row["roi_absrel"] = _finite_mean([p["abs_rel"] for p in pairs])
            for z in sorted({p["zoom"] for p in pairs if p["zoom"] is not None}):
                row[f"roi_fine_z{z:g}"] = _finite_mean([p["grad"] for p in pairs if p["zoom"] == z])
        elif data == "dtu":
            stl = dtu_gt(args.bench_root, scene)
            n_exp = int(meta["n_export"])
            if "depth1" in meta:
                level1 = [(meta["depth1"][i], meta["K1"][i], meta["w2c1"][i]) for i in range(len(meta["depth1"]))]
            else:   # released_1x: the frames only
                level1 = [(res["depth"][i], res["intrinsics"][i], res["extrinsics"][i]) for i in range(n_exp)]
            l2 = l2_entries_from_meta(meta) if is_l2 else []
            finest = None
            if spec.arm == "fuse_only" and rois:
                finest = {}
                for ri, r in enumerate(info.get("rois", [])):
                    fps = []
                    for z in r.get("zoomed", []):
                        X, (rr, cc) = unproject(meta["depth1"][z], meta["K1"][z], meta["w2c1"][z], stride=2)
                        ins = rois[ri].contains(X)
                        fps.append(meta["depth1"][z][rr[ins], cc[ins]] / float(meta["K1"][z][0, 0]))
                    allfp = np.concatenate(fps) if fps else np.zeros(0)
                    finest[ri] = float(np.median(allfp)) if len(allfp) else None
            P, _ = fused_points(level1, rois if (l2 or finest) else [], l2, spec.footprint_ratio, finest=finest)
            R, t, s, _ = align_sim3_ransac(sc["gt_extrinsics"], res["extrinsics"],
                                           ransac=len(res["extrinsics"]) >= 10, seed=42)
            Pg = s * P @ R.T + t
            cds = []
            for ev in entry["eval"]:
                m = local_chamfer(Pg, stl, ev["lo"], ev["hi"])
                cds.append({"zoom_id": ev["zoom_id"], "zoom": zoom_of.get(ev["zoom_id"]), **m})
            row["cd_regions"] = cds
            row["local_cd"] = _finite_mean([c["local_cd"] for c in cds])
            row["local_acc"] = _finite_mean([c["acc"] for c in cds])
            row["local_comp"] = _finite_mean([c["comp"] for c in cds])
        rows.append(row)
        shown = [f"{k}={row[k]:.4g}" for k in ("roi_fine", "roi_absrel", "local_cd", "auc30")
                 if isinstance(row.get(k), float)]
        row["views_s"] = round(time.time() - t_scene, 1)
        print(f"[views] {args.tag} {data}/{scene}: " + ", ".join(shown) + f", nest={row['nest']}, "
              f"fallbacks={row['fallbacks']}, {row['views_s']:.0f} s", flush=True)
        dp = [p for p in row.get("pairs", []) if "l1" in p.get("diag", {})]
        if dp or row.get("diag_tiles"):
            tl = row.get("diag_tiles", [])
            print(f"[diag]  frames with level 2: arm {_finite_mean([p['grad'] for p in dp]):.4g} vs level 1 "
                  f"{_finite_mean([p['diag']['l1']['grad'] for p in dp]):.4g} (exact cameras "
                  f"{_finite_mean([p['diag'].get('exactcam', {}).get('grad', np.nan) for p in dp]):.4g}); "
                  f"level-2 views on their own grid: {_finite_mean([t['l2']['grad'] for t in tl]):.4g} vs level 1 "
                  f"{_finite_mean([t['l1']['grad'] for t in tl]):.4g} ({len(tl)} views)", flush=True)
    if spec_text is None:
        raise SystemExit(f"no ZoomNest exports for tag {args.tag} in {work_dir}")
    jdump({"tag": args.tag, "weights": args.weights, "dataset": data, "spec": spec_text,
           "arm": ZoomNestSpec.parse(spec_text).arm, "plan_sha256": plan.get("config_sha256"),
           "protocol_version": plan.get("protocol_version", 1), "rows": rows}, args.out)


# ============================================================================= analyse (CPU): gates Z0-Z5
def _boot(tab_t, tab_r, keys, stat, n, seed, level):
    """Estimate and stratified (by dataset) scene-bootstrap CI of stat(test values, reference values)."""
    keys = [k for k in keys if np.isfinite(tab_t.get(k, np.nan)) and np.isfinite(tab_r.get(k, np.nan))]
    if len(keys) < 2:
        return float("nan"), float("nan"), float("nan"), len(keys)
    t = np.array([tab_t[k] for k in keys])
    r = np.array([tab_r[k] for k in keys])
    est = stat(t, r)
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k[0]].append(i)
    vals = []
    for _ in range(n):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups.values()])
        vals.append(stat(t[idx], r[idx]))
    a = (1.0 - level) / 2.0
    return float(est), float(np.nanquantile(vals, a)), float(np.nanquantile(vals, 1 - a)), len(keys)


def decide(lo, hi, rule, thr):
    """Three-way decision from a CI: 'below' (CI entirely < thr), 'at_most' / 'ratio_at_most' (CI <= thr),
    'at_least' (CI >= thr); FAIL when the CI lies entirely on the wrong side."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "n.a."
    if rule == "below":
        return "PASS" if hi < thr else ("FAIL" if lo > thr else "INCONCLUSIVE")
    if rule in ("at_most", "ratio_at_most"):
        return "PASS" if hi <= thr else ("FAIL" if lo > thr else "INCONCLUSIVE")
    if rule == "at_least":
        return "PASS" if lo >= thr else ("FAIL" if hi < thr else "INCONCLUSIVE")
    raise ValueError(rule)


def cmd_analyse(args):
    from da3.compare import load_records

    cfg, sha = load_config(args.config)
    n_boot, seed = int(cfg["bootstrap"]["n"]), int(cfg["bootstrap"]["seed"])
    records = {r["tag"]: r for r in load_records(args.results_root)} if args.results_root else {}
    tabs = defaultdict(dict)      # (model, arm) -> {(data, scene): row}
    for p in sorted(Path(args.out_dir).glob("views_*.json")):
        v = json.load(open(p))
        m = v["weights"].split(":", 1)[-1]
        for r in v["rows"]:
            row = dict(r)
            rec = records.get(v["tag"], {}).get("sec6_per_scene", {}).get(f"{r['data']}_recon_unposed", {}).get(r["scene"], {})
            row["f1"] = 100 * float(rec["fscore"]) if "fscore" in rec else float("nan")
            row["cd"] = float(rec["overall"]) if "overall" in rec else float("nan")
            tabs[(m, v["arm"])][(r["data"], r["scene"])] = row

    def col(m, arm, metric, datasets):
        return {k: float(row.get(metric, np.nan)) for k, row in tabs.get((m, arm), {}).items() if k[0] in datasets}

    def diff(t, r):
        return float(np.mean(t - r))

    def ratio(t, r):
        return float(np.sum(t) / np.sum(r))

    G = cfg["gates"]
    fine_ds = list(G["Z1"]["datasets"])
    all_ds = ["eth3d", "dtu", "hiroom"]
    results = {}
    md = ["# Enhancement #5 · ZoomNest · pre-registered gates", "",
          f"Config `{Path(args.config).name}` SHA-256 `{sha[:12]}` (frozen: e6506c9aacd6). Setting [official]. "
          "Scene-bootstrap CIs stratified by dataset; three-way decisions (docs/ZOOMNEST.md §7).", ""]
    for m in sorted({k[0] for k in tabs}):
        res = {}

        def gate(name, test, ref, metric, datasets, rule, thr, level, stat=diff):
            if (m, test) not in tabs or (m, ref) not in tabs:
                res[name] = {"test": test, "reference": ref, "metric": metric, "decision": "n.a. (arm not run)"}
                return "n.a."
            t, r = col(m, test, metric, datasets), col(m, ref, metric, datasets)
            est, lo, hi, n = _boot(t, r, list(t), stat, n_boot, seed, level)
            dec = decide(lo, hi, rule, thr)
            res[name] = {"test": test, "reference": ref, "metric": metric, "datasets": datasets, "estimate": est,
                         "ci": [lo, hi], "level": level, "n_scenes": n, "rule": f"{rule} {thr}", "decision": dec}
            return dec

        z0 = {}
        for arm in ("fuse_only", "zoomnest", "zoomnest_x2", "zoomnest_view", "zoomnest_mono", "zoomnest_mixed"):
            if (m, arm) in tabs and (m, "released") in tabs:
                a, b = col(m, arm, "auc30", all_ds), col(m, "released", "auc30", all_ds)
                d = [abs(a[k] - b[k]) for k in a if k in b and np.isfinite(a[k]) and np.isfinite(b[k])]
                z0[arm] = {"max_abs_diff_auc30": max(d) if d else float("nan"), "pass": bool(d) and max(d) <= 0.05}
        res["Z0"] = {"per_arm": z0, "decision": ("n.a." if not z0 else
                                                 "PASS" if all(v["pass"] for v in z0.values()) else "FAIL")}
        z1 = gate("Z1", "zoomnest_gtcam", "released", "roi_fine", fine_ds, "ratio_at_most", G["Z1"]["threshold"],
                  G["Z1"]["ci_level"], stat=ratio)
        a = gate("Z2a", "zoomnest", "released", "roi_fine", fine_ds, "below", 0.0, G["Z2"]["a"]["ci_level"])
        b = gate("Z2b", "zoomnest", "released", "local_cd", ["dtu"], "below", 0.0, G["Z2"]["b"]["ci_level"])
        c = gate("Z2c", "zoomnest", "released", "roi_absrel", fine_ds, "at_most", G["Z2"]["c"]["margin"], 0.95)
        d1 = gate("Z2d_f1", "zoomnest", "released", "f1", ["eth3d", "hiroom"], "at_least", G["Z2"]["d"][0]["margin"], 0.95)
        d2 = gate("Z2d_cd", "zoomnest", "released", "cd", ["dtu"], "at_most", G["Z2"]["d"][1]["margin"], 0.95)
        if a == "n.a.":
            z2 = "n.a."
        else:
            z2 = "PASS" if (a == "PASS" and b != "FAIL" and c == "PASS" and d1 in ("PASS", "n.a.")
                            and d2 in ("PASS", "n.a.")) else "not passed"
        res["Z2"] = {"decision": z2, "rule": G["Z2"]["decision"],
                     "note": "Z2d n.a. (no reconstruction score for the arm) is reported, it does not block"}
        if z2 == "PASS":
            z3 = gate("Z3", "zoomnest_x2", "zoomnest", "roi_fine", fine_ds, "below", 0.0, 0.95)
            best = "zoomnest_x2" if z3 == "PASS" else "zoomnest"
            gate("Z4", best, "released_hi", "roi_fine", fine_ds, "below", 0.0, 0.95)
        else:
            res["Z3"] = {"decision": "not tested (fixed sequence: Z2 did not pass)"}
            res["Z4"] = {"decision": "not tested (fixed sequence)"}
        table = {}
        for (mm, arm), tab in sorted(tabs.items()):
            if mm != m:
                continue
            t = {k: _finite_mean([row.get(k, np.nan) for row in tab.values()])
                 for k in ("roi_absrel", "local_cd", "auc30", "auc03", "tokens", "time_s", "n_level2", "fallbacks")}
            # the paper's reconstruction metrics, each over the datasets of its column (= Z2d's datasets); pooling
            # every dataset showed HiRoom's Chamfer (m) as "DTU CD" when DTU had not run (fifth/sixth attempt)
            t["f1"] = _finite_mean([row.get("f1", np.nan) for (dd, _), row in tab.items() if dd in ("eth3d", "hiroom")])
            t["cd"] = _finite_mean([row.get("cd", np.nan) for (dd, _), row in tab.items() if dd == "dtu"])
            t["roi_fine"] = _finite_mean([row.get("roi_fine", np.nan) for (dd, _), row in tab.items() if dd in fine_ds])
            for dset in ("eth3d", "hiroom"):
                t[f"roi_fine_{dset}"] = _finite_mean([row.get("roi_fine", np.nan) for (dd, _), row in tab.items() if dd == dset])
            table[arm] = t
        res["table"] = table
        results[m] = res
        md += [f"## {m}", "", "| Gate | Test vs reference | Metric | Estimate [CI] | Rule | Decision |",
               "|---|---|---|---|---|---|"]
        for g in ("Z1", "Z2a", "Z2b", "Z2c", "Z2d_f1", "Z2d_cd", "Z3", "Z4"):
            e = res.get(g, {})
            if "estimate" in e:
                md.append(f"| {g} | {e['test']} vs {e['reference']} | {e['metric']} ({', '.join(e['datasets'])}) | "
                          f"{e['estimate']:.4g} [{e['ci'][0]:.4g}, {e['ci'][1]:.4g}] "
                          f"({int(100 * e['level'] + 0.5)}%, n={e['n_scenes']}) | {e['rule']} | **{e['decision']}** |")
            elif e:
                md.append(f"| {g} | {e.get('test', '')} vs {e.get('reference', '')} | | | | {e['decision']} |")
        md += ["", f"Z0 (construction): **{res['Z0']['decision']}** · Z1 (headroom; FAIL = stop): **{z1}** · "
               f"Z2 (\"{G['Z2']['decision']}\"): **{z2}**", "",
               "| Arm | fine-structure error (ETH3D + HiRoom) | ETH3D | HiRoom | ROI AbsRel | DTU local CD (mm) | AUC@30 | "
               "F1 (ETH3D + HiRoom) | DTU CD | tokens | s / scene | level-2 views | fallbacks |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for arm, t in table.items():
            md.append(f"| {arm} | {t['roi_fine']:.5f} | {t['roi_fine_eth3d']:.5f} | {t['roi_fine_hiroom']:.5f} | "
                      f"{t['roi_absrel']:.4f} | {t['local_cd']:.3f} | {t['auc30']:.1f} | {t['f1']:.1f} | {t['cd']:.3f} | "
                      f"{t['tokens']:.0f} | {t['time_s']:.1f} | {t['n_level2']:.1f} | {t['fallbacks']:.1f} |")
        md.append("")
    if "da3-base" in results and "da3-small" in results:
        z5 = results["da3-base"]["Z2"]["decision"]
        results["Z5"] = {"decision": z5,
                         "claim_every_model": bool(results["da3-small"]["Z2"]["decision"] == "PASS" and z5 == "PASS")}
        md.append(f"**Z5 (DA3-Base repeats Z2): {z5}** · claim 'more detail for every model': "
                  f"{results['Z5']['claim_every_model']}")
    out = Path(args.out_dir)
    jdump({"config_sha256": sha, "results": results}, out / "analysis.json")
    gates = {m: {g: r.get(g, {}).get("decision") for g in ("Z0", "Z1", "Z2a", "Z2b", "Z2c", "Z2d_f1", "Z2d_cd", "Z2",
                                                          "Z3", "Z4")}
             for m, r in results.items() if isinstance(r, dict) and "Z0" in r}
    jdump(gates, out / "gates.json")
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


# ============================================================================= diagnose (CPU): post-hoc, descriptive
def cmd_diagnose(args):
    """Where the level-2 replacement gains or loses fine structure (views_*.json written with --diag). Descriptive:
    defined after the HiRoom runs of Z1 (ZOOMNEST.md §14), no gate reads it."""
    from da3.enhancements.zoomnest.metrics import GRAD_CLASSES

    cfg, _ = load_config(args.config)
    n_boot, seed = int(cfg["bootstrap"]["n"]), int(cfg["bootstrap"]["seed"])
    groups = defaultdict(list)                        # (model, arm) -> [(dataset, row)]
    for p in sorted(Path(args.out_dir).glob("views_*.json")):
        v = json.load(open(p))
        for r in v["rows"]:
            if "pairs" in r:
                groups[(v["weights"].split(":", 1)[-1], v["arm"])].append((v["dataset"], r))

    def boot_ratio(t, r):
        est, lo, hi, n = _boot(t, r, list(t), lambda a, b: float(np.sum(a) / np.sum(b)), n_boot, seed, 0.95)
        return {"ratio": est, "ci": [lo, hi], "n_scenes": n}

    def txt(b):
        return f"{b['ratio']:.3f} [{b['ci'][0]:.3f}, {b['ci'][1]:.3f}]" if np.isfinite(b["ratio"]) else "-"

    def fin(x):
        return isinstance(x, (int, float)) and np.isfinite(x)

    md = ["# ZoomNest · post-hoc diagnostic (descriptive, no gate)", "",
          "Defined 2026-12-02 after the HiRoom runs of gate Z1 (docs/ZOOMNEST.md §14). Error = log-depth gradient error "
          "(the gates' fine-structure metric). Ratio < 1: the level-2 depth has less error than level 1 on the SAME "
          "pixels. Scene-bootstrap 95% CIs, stratified by dataset.", "",
          "- **frames**: the (region, frame) pairs whose frame level 2 replaced, at GT resolution (what Z1 scores);",
          "- **exact cameras**: the same, every level-2 view read through its exact virtual camera (block nesting "
          "otherwise uses DA3's own level-2 camera);",
          "- **own grid**: each level-2 view on its own pixels before any transfer, vs level 1 read along the same rays;",
          "- **classes**: the frames' gradient pairs by what the arm did to the two pixels (level1 = untouched, level2 = "
          "both from one level-2 view, seam = from two views, border = blend band / level-1 next to level-2); "
          "contribution = share x (arm - level 1), summing to the total difference.", ""]
    res = {}
    for (m, arm), items in sorted(groups.items()):
        res[f"{m}/{arm}"] = out = {}
        dsets = sorted({d for d, _ in items})
        md += [f"## {m} · {arm}", "",
               "| subset | frames: arm / level 1 | exact cameras / level 1 | pairs where arm better | AbsRel arm vs "
               "level 1 | own grid: level 2 / level 1 | own grid, inner | views where level 2 better | "
               "block views: f_DA3 / f_true, median [IQR] |", "|---|---|---|---|---|---|---|---|---|"]
        cls_md, nest_md = [], []
        for name, sel in [("all", dsets)] + ([(d, [d]) for d in dsets] if len(dsets) > 1 else []):
            its = [(d, r) for d, r in items if d in sel]
            fa, fl, fx, better, npairs, ab_a, ab_l = {}, {}, {}, 0, 0, [], []
            pool = {c: [0, 0.0, 0.0] for c in GRAD_CLASSES}
            shares = []
            ta, tl, tia, til, tb, tn = {}, {}, {}, {}, 0, 0
            by_nest = defaultdict(lambda: [{}, {}])
            fr = []
            for d, r in its:
                key = (d, r["scene"])
                dp = [p for p in r["pairs"] if fin(p.get("diag", {}).get("l1", {}).get("grad")) and fin(p.get("grad"))]
                if dp:
                    fa[key] = float(np.mean([p["grad"] for p in dp]))
                    fl[key] = float(np.mean([p["diag"]["l1"]["grad"] for p in dp]))
                    ex = [p["diag"].get("exactcam", {}).get("grad") for p in dp]
                    if all(fin(x) for x in ex):
                        fx[key] = float(np.mean(ex))
                    better += sum(p["grad"] < p["diag"]["l1"]["grad"] for p in dp)
                    npairs += len(dp)
                    ab_a += [p["abs_rel"] for p in dp]
                    ab_l += [p["diag"]["l1"]["abs_rel"] for p in dp]
                    for p in dp:
                        for c in GRAD_CLASSES:
                            x = p["diag"]["classes"][c]
                            pool[c][0] += x["n"]
                            pool[c][1] += x["pred_sum"]
                            pool[c][2] += x["ref_sum"]
                        if "share" in p["diag"]:
                            shares.append(p["diag"]["share"])
                tv = [t for t in r.get("diag_tiles", []) if fin(t["l2"]["grad"]) and fin(t["l1"]["grad"])]
                if tv:
                    ta[key] = float(np.mean([t["l2"]["grad"] for t in tv]))
                    tl[key] = float(np.mean([t["l1"]["grad"] for t in tv]))
                    tb += sum(t["l2"]["grad"] < t["l1"]["grad"] for t in tv)
                    tn += len(tv)
                    for nest in sorted({t["nest"] for t in tv}):
                        sub = [t for t in tv if t["nest"] == nest]
                        by_nest[nest][0][key] = float(np.mean([t["l2"]["grad"] for t in sub]))
                        by_nest[nest][1][key] = float(np.mean([t["l1"]["grad"] for t in sub]))
                    fr += [t["f_ratio"] for t in tv if t["nest"] == "block"]
                ti = [t for t in r.get("diag_tiles", []) if fin(t["l2_inner"]["grad"]) and fin(t["l1_inner"]["grad"])]
                if ti:
                    tia[key] = float(np.mean([t["l2_inner"]["grad"] for t in ti]))
                    til[key] = float(np.mean([t["l1_inner"]["grad"] for t in ti]))
            o = out[name] = {"frames": boot_ratio(fa, fl), "exactcam": boot_ratio(fx, fl),
                             "pairs_better": [int(better), int(npairs)],
                             "abs_rel": [_finite_mean(ab_a), _finite_mean(ab_l)],
                             "own_grid": boot_ratio(ta, tl), "own_grid_inner": boot_ratio(tia, til),
                             "views_better": [int(tb), int(tn)],
                             "f_ratio_block": [float(np.percentile(fr, q)) for q in (25, 50, 75)] if fr else None}
            frt = f"{o['f_ratio_block'][1]:.3f} [{o['f_ratio_block'][0]:.3f}, {o['f_ratio_block'][2]:.3f}]" if fr else "-"
            md.append(f"| {name} | {txt(o['frames'])} | {txt(o['exactcam'])} | {better} / {npairs} | "
                      f"{o['abs_rel'][0]:.4f} vs {o['abs_rel'][1]:.4f} | {txt(o['own_grid'])} | "
                      f"{txt(o['own_grid_inner'])} | {tb} / {tn} | {frt} |")
            N = sum(v[0] for v in pool.values())
            o["classes"] = {c: {"share": v[0] / N if N else float("nan"),
                                "arm": v[1] / v[0] if v[0] else float("nan"),
                                "level1": v[2] / v[0] if v[0] else float("nan"),
                                "contribution": (v[1] - v[2]) / N if N else float("nan")} for c, v in pool.items()}
            o["share_pixels"] = {k: _finite_mean([s[k] for s in shares]) for k in ("level2", "blend", "level1")}
            for c in GRAD_CLASSES:
                x = o["classes"][c]
                cls_md.append(f"| {name} | {c} | {100 * x['share']:.1f}% | {x['arm']:.5f} | {x['level1']:.5f} | "
                              f"{x['contribution']:+.6f} |")
            o["own_grid_by_nest"] = {}
            for nest, (a, b) in sorted(by_nest.items()):
                o["own_grid_by_nest"][nest] = bn = boot_ratio(a, b)
                nest_md.append(f"| {name} | {nest or '-'} | {txt(bn)} | {bn['n_scenes']} |")
            sp = o["share_pixels"]
            cls_md.append(f"| {name} | footprint pixels: level 2 {100 * sp['level2']:.0f}%, blend "
                          f"{100 * sp['blend']:.0f}%, level 1 {100 * sp['level1']:.0f}% | | | | |")
        md += ["", "| subset | gradient pairs | share | error arm | error level 1 | contribution |",
               "|---|---|---|---|---|---|", *cls_md,
               "", "| subset | nesting of the view's ROI | own grid: level 2 / level 1 | scenes |", "|---|---|---|---|",
               *nest_md, ""]
    out_dir = Path(args.out_dir)
    jdump(res, out_dir / "diagnostic.json")
    (out_dir / "diagnostic.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def harness_args(p):
        p.add_argument("--official-src", required=True)
        p.add_argument("--bench-root", required=True)
        p.add_argument("--work-root", required=True)

    p = sub.add_parser("inspect")
    harness_args(p)
    p.add_argument("--datasets", nargs="+", default=["eth3d", "dtu", "hiroom"])
    p.add_argument("--eth3d-zip", default="")
    p.add_argument("--out", required=True)

    p = sub.add_parser("protocol")
    harness_args(p)
    p.add_argument("--dataset", required=True, choices=["eth3d", "dtu", "hiroom"])
    p.add_argument("--config", default=str(CONFIG))
    p.add_argument("--max-frames", type=int, default=100)
    p.add_argument("--max-scenes", type=int, default=0)
    p.add_argument("--eth3d-zip", default="")
    p.add_argument("--eval-frames", type=int, default=8, help="frames scored per region (largest GT footprint first)")
    p.add_argument("--min-footprint", type=float, default=0.01, help="share of a frame the region must cover")
    p.add_argument("--out", required=True)

    p = sub.add_parser("parity")
    p.add_argument("--weights", default="official:da3-small")
    p.add_argument("--images", required=True)
    p.add_argument("--views", type=int, default=8)
    p.add_argument("--res", type=int, default=504)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", required=True)

    p = sub.add_parser("views")
    harness_args(p)
    p.add_argument("--tag", required=True)
    p.add_argument("--plan", required=True, help="the dataset's frozen plan (zoomnest_eval.py protocol)")
    p.add_argument("--weights", default="official:da3-small")
    p.add_argument("--eth3d-zip", default="")
    p.add_argument("--diag", action="store_true",
                   help="post-hoc diagnostic of level-2 arms (ZOOMNEST.md §14; descriptive, read by 'diagnose')")
    p.add_argument("--out", required=True)

    p = sub.add_parser("diagnose")
    p.add_argument("--out-dir", required=True, help="folder with views_*.json written with --diag")
    p.add_argument("--config", default=str(CONFIG))

    p = sub.add_parser("analyse")
    p.add_argument("--out-dir", required=True, help="folder with the views_*.json files")
    p.add_argument("--results-root", default="", help="standard result records (per-scene F1 / DTU CD of the harness)")
    p.add_argument("--config", default=str(CONFIG))

    args = ap.parse_args()
    {"inspect": cmd_inspect, "protocol": cmd_protocol, "parity": cmd_parity, "views": cmd_views,
     "diagnose": cmd_diagnose, "analyse": cmd_analyse}[args.cmd](args)


if __name__ == "__main__":
    main()
