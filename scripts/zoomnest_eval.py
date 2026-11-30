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
  views     CPU  (next step) ROI metrics of one run written by eval_bench.py --zoomnest
  analyse   CPU  (next step) pre-registered gates Z1-Z5, tables, records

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
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "zoomnest_analysis.yaml"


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

    if data not in GT_DEPTH_DATASETS:
        return None
    index = gt_depth_index(data, sd)

    def read(f):
        e = index.get(str(f))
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
    plan = {"version": 1, "dataset": data, "config": str(Path(args.config).name), "config_sha256": sha,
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
        zooms, regions = [], []
        for zid, (s, z) in enumerate(zip(srcs, zlist)):
            img = read_rgb(files[s])
            if selector == "oracle":
                gt = read(files[s]) if read is not None else None
                if gt is None or gt.shape[:2] != img.shape[:2]:
                    plan["skipped"][f"{scene}#{zid}"] = "oracle selector without full-resolution GT depth"
                    continue
            else:
                gt = np.ones(img.shape[:2], np.float32)
            boxes = select_regions(gt, zoom=z, n=1, mode=selector, image=img, seed=seed + zid)
            if not boxes:
                plan["skipped"][f"{scene}#{zid}"] = "no region with enough valid GT"
                continue
            box = [int(v) for v in boxes[0]]
            zooms.append({"id": zid, "source": keys[s], "zoom": z, "box": box, "selector": selector})
            if selector == "oracle":
                X = region_points(gt, gt_K[s], gt_w2c[s], box, stride=4)
                if len(X) >= 50:
                    lo, hi = region_box(X)
                    regions.append({"zoom_id": zid, "source_index": s, "lo": lo, "hi": hi})
        evals = []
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


def cmd_todo(args):
    raise SystemExit(f"'{args.cmd}' is implemented in the next step (docs/ZOOMNEST.md §13)")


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

    for name in ("views", "analyse"):
        sub.add_parser(name)

    args = ap.parse_args()
    {"inspect": cmd_inspect, "protocol": cmd_protocol, "parity": cmd_parity, "views": cmd_todo,
     "analyse": cmd_todo}[args.cmd](args)


if __name__ == "__main__":
    main()
