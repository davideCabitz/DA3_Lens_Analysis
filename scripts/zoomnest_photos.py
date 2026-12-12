"""3D reconstructions of one photo folder: DA3-Small and DA3-Large, released and with ZoomNest (no benchmark).

  python scripts/zoomnest_photos.py --images /kaggle/input/<photos> --out /kaggle/working/photo_recon \
      [--models da3-small da3-large] [--res 504] [--mesh tsdf|depth|none] [--zooms zooms.json]

For every model, two folders in the layout of scripts/infer.py (depth/ conf/ ray/ images/ cameras.json points.ply
scene.glb mesh.glb transforms.json colmap/ preview.png summary.json blender_import.py blender_turntable.py, + a zip):

  <out>/<model>/released   scripts/infer.py unchanged (every photo at --res px, one common crop, one pass)
  <out>/<model>/zoomnest   enhancement #5 (docs/ZOOMNEST.md), arm `zoomnest`, on the same photos: the same level-1
                           pass as `released` (identical cameras), plus, where the photographer zoomed, a second
                           pass at one shared angular resolution over virtual zoom views rendered from the
                           full-resolution photos, nested into level 1. Each photo's depth is replaced inside the
                           zoomed regions; the point cloud also holds the level-2 views' points. Ray maps = the
                           level-1 pass's (ZoomNest does not change the cameras). With no zoomed photo it equals
                           `released` (stated in its summary.json)

Zoom factors: from EXIF (FocalLengthIn35mmFilm, phones write it for every lens): zoom = focal / the focal of the most
common lens; photos at >= 1.5x of it are the zoomed ones. Photos without EXIF count as 1x (warned). Override with
--reference-f35 (35-mm focal of the reference lens) or --zooms (JSON {"IMG_0001.jpg": 2.0, ...}).

Also written: <out>/plan.json (focal, zoom and role per photo), <out>/summary.md (a table of the four runs),
<out>/make_gifs.py (renders the four GIFs in Blender + a 2x2 comparison GIF; run it on a PC with Blender). Setting:
[official] (released weights, ZoomNest training-free). No ground truth, no metric: these are reconstructions to look at.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))


def exif_zooms(paths, hws, reference_f35=None, tol: float = 0.1):
    """(zooms, f35 list, reference f35, warnings): zoom of every photo relative to the reference lens."""
    from da3.enhancements.lens import exif_focal_px
    from da3.zoomdetail.photos import dominant_focal

    f_px = [exif_focal_px(p, hw) for p, hw in zip(paths, hws)]
    f35 = [None if f is None else float(f * 43.2666 / float(np.hypot(*hw))) for f, hw in zip(f_px, hws)]
    warn = [f"{p.name}: no EXIF focal length -> treated as 1x" for p, f in zip(paths, f35) if f is None]
    if reference_f35 is None:
        try:
            reference_f35 = dominant_focal(f35, tol)
        except ValueError:
            return [1.0] * len(paths), f35, None, warn + ["no photo has an EXIF focal length: no zoomed photo"]
    zooms = [1.0 if f is None else float(f / reference_f35) for f in f35]
    return zooms, f35, float(reference_f35), warn


def level2_points(meta, conf_percentile: float, edge_rtol: float):
    """(P, C) of the nested level-2 views (meta of ZoomNestAPI.run_photos with keep_level2_images)."""
    from da3.export import depth_edge_mask
    from lens_demo import unproject

    if "l2_image" not in meta:
        return np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
    P, C = [], []
    for k in range(len(meta["l2_depth"])):
        if not bool(meta["l2_ok"][k]):
            continue
        d, c = np.asarray(meta["l2_depth"][k], np.float32), np.asarray(meta["l2_conf"][k], np.float32)
        ok = np.asarray(meta["l2_valid"][k], bool) & np.isfinite(d) & (d > 0)
        if edge_rtol > 0:
            ok &= ~depth_edge_mask(d[None], edge_rtol)[0]
        if not ok.any():
            continue
        if conf_percentile > 0:
            ok &= c >= np.percentile(c[ok], conf_percentile)
        w2c = np.asarray(meta["l2_w2c"][k], np.float64)[:3, :4]
        P.append(unproject(d, np.asarray(meta["l2_K"][k], np.float64), w2c)[ok])
        C.append(np.asarray(meta["l2_image"][k], np.uint8)[ok])
    if not P:
        return np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
    return np.concatenate(P), np.concatenate(C)


def run_model(paths, originals, zooms, out: Path, model, setting: str, weights: str, args) -> dict:
    """released + zoomnest folders for one model."""
    import infer as infer_mod
    from lens_demo import write_arm

    from da3.enhancements.lens.inference import forward_views, released_batch
    from da3.enhancements.zoomnest import ZoomNestSpec
    from da3.enhancements.zoomnest.adapter import ZoomNestAPI

    names = [p.name for p in paths]
    ref = "saddle_balanced" if model.cfg.ray_head == "released" else "first"   # as scripts/infer.py
    ns = Namespace(process_res=args.res, poses=None, cameras_from="head", conf_percentile=args.conf_percentile,
                   edge_rtol=args.edge_rtol, mesh=args.mesh, device=args.device, weights=weights,
                   turntable_crop=args.turntable_crop)
    t0 = time.time()
    infer_mod.reconstruct(paths, out / "released", ns, model, setting)
    t_rel = time.time() - t0

    t0 = time.time()
    extra_spec = {"min_roi_px": args.min_roi_px} if getattr(args, "min_roi_px", None) else {}   # tests only
    api = ZoomNestAPI(model, args.device, spec=ZoomNestSpec(arm="zoomnest", res=args.res,
                                                            zoom_threshold=args.zoom_threshold, **extra_spec))
    api.keep_level2_images = True
    r = api.run_photos(list(originals), zooms, len(originals), ref_view_strategy=ref)
    pred, meta = r["pred"], r["meta"]
    batch, _ = released_batch(list(originals), args.res)
    rays = forward_views(model, batch, args.device, ref_strategy=ref, keep_ray=True)["ray"]   # level-1 ray maps
    res = {"depth": list(pred["depth"]), "conf": list(pred["conf"]), "ray": rays, "K": pred["intrinsics"],
           "w2c": pred["extrinsics"], "time_s": float(meta["time_s"]), "mixed": False}
    extra = level2_points(meta, args.conf_percentile, args.edge_rtol)
    info = json.loads(str(meta["info"]))
    n_l2 = int(meta["n_level2"])
    note = (f"ZoomNest (arm zoomnest): level 1 = the released pass; {int(meta['n_rois'])} zoomed region(s), "
            f"{n_l2} level-2 view(s), {len(extra[0])} level-2 points added" if n_l2
            else "ZoomNest found nothing to refine (no zoomed photo, or fewer than 2 level-2 views per region): "
                 "identical to the released pass")
    zn = out / "zoomnest"
    write_arm(zn, names, list(pred["images"]), res, ns, setting, note, extra_points=extra)
    if args.turntable_crop is not None:
        (zn / "turntable.json").write_text(json.dumps({"crop": float(args.turntable_crop)}, indent=1))
    (zn / "zoomnest_info.json").write_text(json.dumps(
        {"spec": str(meta["spec"]), "zooms": [float(z) for z in zooms], "zoomed": [n for n, z in zip(names, zooms)
                                                                                    if z >= args.zoom_threshold],
         "passes": int(meta["passes"]), "tokens": int(meta["tokens"]), "n_rois": int(meta["n_rois"]),
         "n_level2": n_l2, "level2_points": int(len(extra[0])), "rois": info.get("rois", [])}, indent=1, default=str))
    shutil.make_archive(str(zn), "zip", root_dir=zn)          # again: the zip now holds turntable / zoomnest_info
    t_zn = time.time() - t0
    rel = json.loads((out / "released" / "summary.json").read_text())
    znj = json.loads((zn / "summary.json").read_text())
    return {"released": {"points": rel["points"], "seconds": round(t_rel, 1)},
            "zoomnest": {"points": znj["points"], "seconds": round(t_zn, 1), "passes": int(meta["passes"]),
                         "n_rois": int(meta["n_rois"]), "n_level2": n_l2, "level2_points": int(len(extra[0]))}}


def main():
    from da3.io_utils import find_image_folder, list_images, read_rgb
    from lens_demo import load_model

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=["da3-small", "da3-large"])
    ap.add_argument("--res", type=int, default=504)
    ap.add_argument("--zoom-threshold", type=float, default=1.5)
    ap.add_argument("--reference-f35", type=float, default=None, help="35-mm focal of the reference (1x) lens")
    ap.add_argument("--zooms", default="", help='JSON {"file name": zoom} (overrides EXIF)')
    ap.add_argument("--max-views", type=int, default=0)
    ap.add_argument("--conf-percentile", type=float, default=40.0)
    ap.add_argument("--edge-rtol", type=float, default=0.05)
    ap.add_argument("--mesh", choices=["tsdf", "depth", "none"], default="tsdf")
    ap.add_argument("--turntable-crop", type=float, default=None)
    ap.add_argument("--skip-existing", action="store_true", help="skip a model whose two folders are complete")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    folder = find_image_folder(args.images)
    paths = list_images(folder)
    if args.max_views:
        paths = paths[:: max(1, len(paths) // args.max_views)][: args.max_views]
    if len(paths) < 2:
        raise SystemExit(f"need >= 2 photos in {folder}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    originals = [read_rgb(p) for p in paths]
    hws = [tuple(int(t) for t in im.shape[:2]) for im in originals]
    zooms, f35, ref_f35, warn = exif_zooms(paths, hws, args.reference_f35)
    if args.zooms:
        given = json.loads(Path(args.zooms).read_text())
        zooms = [float(given.get(p.name, z)) for p, z in zip(paths, zooms)]
    zoomed = [p.name for p, z in zip(paths, zooms) if z >= args.zoom_threshold]
    plan = {"images": str(folder), "reference_f35": ref_f35, "zoom_threshold": args.zoom_threshold,
            "warnings": warn, "zoomed": zoomed,
            "photos": [{"file": p.name, "hw": list(hw), "exif_f35": f, "zoom": z,
                        "role": "zoomed" if z >= args.zoom_threshold else "normal"}
                       for p, hw, f, z in zip(paths, hws, f35, zooms)]}
    (out / "plan.json").write_text(json.dumps(plan, indent=1))
    print(f"[photos] {len(paths)} photos in {folder}; reference lens {ref_f35} mm (35-mm eq.); "
          f"zoomed (>= {args.zoom_threshold}x): {len(zoomed)} {zoomed}")
    for w in warn:
        print("[photos] warning:", w)
    if not zoomed:
        print("[photos] no zoomed photo: every zoomnest folder will equal its released folder")

    done = json.loads((out / "runs.json").read_text()) if (out / "runs.json").exists() else {}
    for name in args.models:
        mo = out / name
        if args.skip_existing and name in done and (mo / "zoomnest" / "summary.json").exists():
            print(f"[photos] {name}: already done")
            continue
        model, setting = load_model(f"official:{name}", args.device)
        t0 = time.time()
        done[name] = run_model(paths, originals, zooms, mo, model, setting, f"official:{name}", args)
        print(f"[photos] {name}: {time.time() - t0:.0f} s {done[name]}", flush=True)
        (out / "runs.json").write_text(json.dumps(done, indent=1))
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    lines = ["# Photo reconstructions [official]", "", f"Photos: {len(paths)} from `{folder}`; reference lens "
             f"{ref_f35} mm (35-mm eq.); zoomed photos (>= {args.zoom_threshold}x): {len(zoomed)}", "",
             "| model | arm | points | level-2 regions / views | seconds |", "|---|---|---|---|---|"]
    for name, d in done.items():
        lines.append(f"| {name} | released | {d['released']['points']} | - | {d['released']['seconds']} |")
        z = d["zoomnest"]
        lines.append(f"| {name} | zoomnest | {z['points']} (+{z['level2_points']} level-2) | "
                     f"{z['n_rois']} / {z['n_level2']} | {z['seconds']} |")
    lines += ["", "No ground truth: these are reconstructions to look at, not measurements.",
              "GIFs: download the output, then `python make_gifs.py` (needs Blender; see its header)."]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    shutil.copy(REPO / "scripts" / "make_gifs.py", out / "make_gifs.py")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
