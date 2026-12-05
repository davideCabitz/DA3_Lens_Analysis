"""Zoom-detail demos (docs/ZOOM_DETAIL.md): do the zoomed photos add detail *outside* DA3, with DA3 as the start?

  3a  3D Gaussian Splatting (gsplat) from DA3's cameras + points, with / without the zoomed photos, vs from COLMAP
  3b  COLMAP multi-view stereo, with / without the zoomed photos, vs DA3's own point cloud
  3c  far photos + zoomed photos of details (docs/FAR_ZOOM.md): 3DGS, MVS and DA3 with / without the zoomed photos and
      with virtual zoom views, scored on held-out zoomed photos and against a close-range reference of each detail
Demos, not enhancements of DA3 (docs/ZOOM_DETAIL.md §6). Notebooks 12_zoom_gs (3a), 13_zoom_mvs (3b), 14_far_zoom (3c).

  python scripts/zoom_detail.py prepare   --photos DIR --work W [--max-size 1600] [--max-size-reference 2400]
                                          (a folder with far/ zoom/<detail>/ reference/<detail>/ = the 3c layout)
  python scripts/zoom_detail.py sfm       --work W --subset all|train|nozoom|1x|1x2x|1xv2x|far|farzoom|... --out DIR
  python scripts/zoom_detail.py virtual   --work W --sfm DIR [--kind v c] [--record FILE]
                                          (virtual zoom views: 3a §5c subset 1xv2x; 3c farvzoom (v) / farczoom (c))
  python scripts/zoom_detail.py dense     --sfm DIR --out DIR [--workspace /tmp/...] [--poisson] (pycolmap-cuda12)
                                          [--work W --only-subset reference --sources-by-detail]   (3c reference)
  python scripts/zoom_detail.py da3       --work W --subset train|nozoom|far|... --out DIR [--weights official:da3-large]
  python scripts/zoom_detail.py gs-train  --work W --subset train --init da3:DIR|colmap:DIR --out DIR [--steps N]
                                          [--pose-lr 1e-3 --pose-lr-final 1e-5 --pose-per-camera]   (exploratory arms)
  python scripts/zoom_detail.py gs-eval   --work W --arm-dir DIR --eval-sfm DIR
  python scripts/zoom_detail.py gs-report --work W --arm NAME=DIR ... --out DIR [--ref-sfm DIR] (+ camera check)
  python scripts/zoom_detail.py gs-video  --work W --arm NAME=DIR ... --out FILE.mp4
  python scripts/zoom_detail.py mvs-eval  --work W --eval-sfm DIR --arm NAME=da3:DIR|mvs:DIR ... --out DIR
                                          [--splat-k 4 --min-fill 0.8 --min-common 1000]   (renders solid; §5 rule)
                                          [--compare X:Y ... --source-subset far --title TEXT]   (3c, secondary)
  python scripts/zoom_detail.py fz-report --work W --arm NAME=DIR ... --out DIR   (3c: 3DGS sign tests G1 / G2)
  python scripts/zoom_detail.py geom-eval --work W --eval-sfm DIR --reference DIR --arm NAME=da3:DIR|mvs:DIR ...
                                          --out DIR   (3c: clouds vs the close-range reference, G3 / G4)
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from da3.zoomdetail.photos import PhotoSet, plan_lines, prepare  # noqa: E402


def _device(name: str):
    import torch

    return torch.device(name if (name != "cuda" or torch.cuda.is_available()) else "cpu")


def _arms(specs):
    out = {}
    for s in specs:
        if "=" not in s:
            raise SystemExit(f"--arm needs NAME=DIR (or NAME=KIND:DIR), got {s!r}")
        k, v = s.split("=", 1)
        out[k] = v
    return out


def _jdump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=float))


def _label(img, text, scale=0.8):
    img = np.ascontiguousarray(img)
    cv2.putText(img, text, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, text, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def _fit_w(img, w):
    h = max(1, round(img.shape[0] * w / img.shape[1]))
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if img.shape[1] > w else cv2.INTER_CUBIC)


def _centre_crop(img, frac=0.4):
    h, w = img.shape[:2]
    ch, cw = max(1, round(h * frac)), max(1, round(w * frac))
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return img[y0:y0 + ch, x0:x0 + cw]


def _grid(rows):
    W = max(sum(t.shape[1] for t in r) for r in rows)
    out = []
    for r in rows:
        line = np.concatenate(r, 1)
        out.append(np.pad(line, ((0, 0), (0, W - line.shape[1]), (0, 0))))
    return np.concatenate(out, 0)


def _png(path, rgb):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(np.asarray(rgb, np.uint8), cv2.COLOR_RGB2BGR))


def _depth_vis(d):
    v = d[np.isfinite(d)]
    if not len(v):
        return np.zeros(d.shape + (3,), np.uint8)
    lo, hi = np.percentile(v, 2), np.percentile(v, 98)
    x = np.clip((d - lo) / max(hi - lo, 1e-9), 0, 1)
    img = cv2.cvtColor(cv2.applyColorMap((255 * (1 - np.nan_to_num(x))).astype(np.uint8), cv2.COLORMAP_TURBO),
                       cv2.COLOR_BGR2RGB)
    img[~np.isfinite(d)] = 0
    return img


# ============================================================================= shared steps
def cmd_prepare(a):
    meta = prepare(a.photos, a.work, a.max_size, tuple(a.holdout) if a.holdout else None,
                   tuple(a.targets) if a.targets else None, a.max_size_reference or None)
    print("\n".join(plan_lines(meta)))
    sub = meta["subsets"]
    for r in meta["photos"]:
        tag = " [test view]" if r["stem"] in sub["targets"] else " [held out]" if r["stem"] in sub["holdout"] else ""
        role = f" {r['role']}{' / ' + r['detail'] if r.get('detail') else ''}," if r.get("role") else ""
        crop = " DIGITAL CROP of the main camera" if r.get("main_camera_crop") else ""
        print(f"  {r['stem']}:{role} {r['lens']} (f35 {r['f35']:.1f} mm), {r['hw_full'][1]}x{r['hw_full'][0]} -> "
              f"{r['hw'][1]}x{r['hw'][0]}{tag}{crop}")


def cmd_virtual(a):
    from da3.zoomdetail.photos import add_virtual_zooms

    res = {k: add_virtual_zooms(a.work, a.sfm, kind=k) for k in a.kind}
    rec = res[a.kind[0]] if len(a.kind) == 1 else {"kinds": res}    # one kind: the 3a record format
    for f in [Path(a.work) / "virtual.json"] + ([Path(a.record)] if a.record else []):
        _jdump(rec, f)


def cmd_sfm(a):
    from da3.zoomdetail.colmap_io import sfm

    ps = PhotoSet(a.work)
    sfm(ps, ps.subset(a.subset), a.out, fix_intrinsics=not a.free_intrinsics)


def cmd_dense(a):
    from da3.zoomdetail.colmap_io import dense, load_sfm

    only = sources = None
    if a.only_subset:
        if not a.work:
            raise SystemExit("--only-subset needs --work (the prepared photo set)")
        ps = PhotoSet(a.work)
        only = ps.subset(a.only_subset)
        if a.sources_by_detail:      # FAR_ZOOM.md §6: each reference photo matched only with its own detail's photos
            m = load_sfm(a.sfm)
            C = {s: -m["w2c"][s][:3, :3].T @ m["w2c"][s][:3, 3] for s in only if s in m["w2c"]}
            sources = {s: sorted((x for x in C if x != s and ps.detail(x) == ps.detail(s)),
                                 key=lambda x: float(np.linalg.norm(C[x] - C[s])))[: a.max_sources] for s in C}
            alone = sorted(s for s in only if not sources.get(s))
            if alone:
                print(f"[dense] no registered photo of the same detail to match with (left out): {alone}")
            only = [s for s in only if sources.get(s)]
    dense(a.sfm, a.out, a.workspace or None, a.max_image_size, a.poisson, a.images or None, only=only,
          sources=sources)


def cmd_da3(a):
    from da3.export import write_ply
    from da3.zoomdetail.da3pass import load_model, point_cloud, run_pass

    ps = PhotoSet(a.work)
    stems = ps.subset(a.subset)
    dev = _device(a.device)
    model, setting = load_model(a.weights, dev)
    res = run_pass(model, [ps.image(s) for s in stems], [ps.K(s) for s in stems], dev, a.mode, a.res)
    P, C = point_cloud(res, a.conf_percentile, a.edge_rtol, a.max_points)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "points.npz", P=P, C=C)
    write_ply(out / "points.ply", P, C)
    ratio = {s: float(res["K"][i][0, 0] / ps.K(s)[0, 0]) for i, s in enumerate(stems)}
    by_lens = {}
    for s, r in ratio.items():
        by_lens.setdefault(ps.by_stem[s]["lens"], []).append(r)
    _jdump({"weights": a.weights, "setting": setting, "mode": a.mode, "subset": a.subset, "stems": stems,
            "w2c": res["w2c"].tolist(), "K_da3": res["K"].tolist(), "K_exif": [ps.K(s).tolist() for s in stems],
            "res_list": res["res_list"], "hw_proc": res["hw_proc"], "forward_s": res["time_s"], "points": int(len(P)),
            "focal_ratio_da3_exif": ratio, "conf_percentile": a.conf_percentile}, out / "cameras.json")
    print(f"[da3] {a.weights} ({a.mode}) on {len(stems)} photos ({a.subset}) in {res['time_s']:.1f} s; {len(P)} points; "
          "DA3 focal / EXIF focal by lens: " + ", ".join(f"{k} {np.median(v):.3f}" for k, v in sorted(by_lens.items())))


# ============================================================================= 3a: Gaussian Splatting
def _start(ps, subset, init):
    """Training photos, start cameras and start points of an arm."""
    from da3.zoomdetail.colmap_io import load_sfm

    kind, src = init.split(":", 1)
    want = ps.subset(subset)
    if kind == "da3":
        cams = json.loads((Path(src) / "cameras.json").read_text())
        z = np.load(Path(src) / "points.npz")
        idx = {s: i for i, s in enumerate(cams["stems"])}
        missing = [s for s in want if s not in idx]
        if missing:
            raise SystemExit(f"the DA3 pass in {src} has no camera for {missing}: run `da3 --subset {subset}`")
        stems = want
        w2c = np.stack([np.asarray(cams["w2c"][idx[s]], np.float64) for s in stems])
        return stems, w2c, z["P"], z["C"]
    if kind == "colmap":
        m = load_sfm(src)
        stems = [s for s in want if s in m["w2c"]]
        if len(stems) < len(want):
            print(f"[gs] COLMAP did not register {sorted(set(want) - set(stems))}: trained without them")
        return stems, np.stack([m["w2c"][s] for s in stems]), m["xyz"], m["rgb"]
    raise SystemExit(f"--init must be da3:DIR or colmap:DIR, got {init!r}")


def cmd_gs_train(a):
    from da3.zoomdetail import gs

    ps = PhotoSet(a.work)
    stems, w2c0, xyz, rgb = _start(ps, a.subset, a.init)
    dev = _device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "train.log", "a")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    log(f"[gs] {out.name}: {len(stems)} photos ({a.subset}), start {a.init}, {len(xyz)} start points, {a.steps} steps")
    res = gs.train([ps.image(s) for s in stems], np.stack([ps.K(s) for s in stems]), w2c0, xyz, rgb, dev,
                   steps=a.steps, sh_degree=a.sh_degree, pose_opt=not a.no_pose_opt, pose_lr=a.pose_lr,
                   init_opacity=a.init_opacity, max_init=a.max_init, mode=a.mode, max_minutes=a.max_minutes,
                   seed=a.seed, pose_lr_final=a.pose_lr_final, pose_per_camera=a.pose_per_camera, log=log)
    n_props = gs.write_ply(out / "gaussians.ply", res["params"])   # the only copy: evaluation and video read it
    moved = [float(np.linalg.norm(np.linalg.inv(res["w2c"][i])[:3, 3] - np.linalg.inv(w2c0[i])[:3, 3]))
             / res["scene_scale"] for i in range(len(stems))]
    _jdump({"stems": stems, "w2c": res["w2c"].tolist(), "w2c_start": w2c0.tolist(),
            "K": [ps.K(s).tolist() for s in stems], "scene_scale": res["scene_scale"], "init": a.init,
            "subset": a.subset}, out / "cameras.json")
    _jdump({"arm": out.name, "init": a.init, "subset": a.subset, "photos": len(stems),
            "zoomed_photos": sum(ps.by_stem[s]["zoomed"] for s in stems), "start_points": int(len(xyz)),
            "steps": a.steps, "steps_done": res["steps_done"], "train_s": res["train_s"],
            "gaussians": int(len(res["params"]["means"])), "ply_properties": n_props, "mode": a.mode,
            "pose_opt": not a.no_pose_opt, "pose_lr": a.pose_lr,
            "pose_lr_final": a.pose_lr_final if a.pose_lr_final is not None else a.pose_lr / 10,
            "pose_per_camera": bool(a.pose_per_camera), "camera_shift_rel_median": float(np.median(moved)),
            "history": res["history"]}, out / "train.json")
    log(f"[gs] {out.name}: done, {len(res['params']['means'])} Gaussians, {res['train_s'] / 60:.1f} min; "
        f"median camera refinement {np.median(moved):.4f} x scene size")


def cmd_gs_eval(a):
    import torch

    from da3.zoomdetail import gs
    from da3.zoomdetail.colmap_io import load_sfm
    from da3.zoomdetail.geom import align_frames, sim3_cameras
    from da3.zoomdetail.imagemetrics import Lpips, psnr, ssim, to_chw

    ps = PhotoSet(a.work)
    arm = Path(a.arm_dir)
    dev = _device(a.device)
    params = gs.load(arm / "gaussians.ply", dev)
    cams = json.loads((arm / "cameras.json").read_text())
    stems, w2c_arm = cams["stems"], np.asarray(cams["w2c"], np.float64)
    ev = load_sfm(a.eval_sfm)
    shared = [s for s in stems if s in ev["w2c"]]
    R, t, s, resid = align_frames(np.stack([ev["w2c"][x] for x in shared]), w2c_arm[[stems.index(x) for x in shared]])
    lp = Lpips(dev)
    rows = {}
    for name in [x for x in ps.holdout if x in ev["w2c"]]:
        K = torch.as_tensor(ps.K(name), dtype=torch.float32, device=dev)
        gt = torch.as_tensor(ps.image(name), device=dev).float() / 255.0
        w0 = torch.as_tensor(sim3_cameras(ev["w2c"][name], R, t, s), dtype=torch.float32, device=dev)
        w2c, pinfo = gs.refine_pose(params, w0, K, gt, cams["scene_scale"], (a.pose_steps, a.pose_steps), sh_degree=3)
        with torch.no_grad():
            img, alpha, _ = gs.render(params, torch.as_tensor(w2c, dtype=torch.float32, device=dev), K, gt.shape[:2], 3)
            img = img.clamp(0, 1)
            x, y = to_chw(img), to_chw(gt)
            cover = alpha > 0.5
            rows[name] = {"target": name in ps.targets, "lens": ps.by_stem[name]["lens"],
                          "psnr": psnr(x, y), "ssim": float(ssim(x, y)), "lpips": lp(x, y),
                          "psnr_covered": psnr(x, y, cover), "coverage": float(cover.float().mean()),
                          "pose": pinfo, "w2c": w2c.tolist()}
        _png(arm / "eval" / f"{name}.png", (img.cpu().numpy() * 255).round())
        r = rows[name]
        print(f"[gs-eval] {arm.name} {name} ({r['lens']}): PSNR {r['psnr']:.2f}, SSIM {r['ssim']:.4f}, LPIPS "
              f"{r['lpips']:.4f}, coverage {r['coverage']:.3f}, test-camera refinement {pinfo['rot_deg']:.2f} deg / "
              f"{pinfo['trans_rel']:.4f} x scene", flush=True)
    _jdump({"arm": arm.name, "eval_model": str(a.eval_sfm), "align_residual_rel": resid, "views": rows,
            "pose_steps": a.pose_steps}, arm / "eval" / "eval.json")


def _camera_check(ps, arms, evals, ref_sfm=""):
    """Per arm: its training cameras (start and trained) against the COLMAP model of all photos, after a Sim(3) on the
    camera centres. Diagnoses a start whose cameras are too coarse for photometric fitting (floaters)."""
    from da3.zoomdetail.colmap_io import load_sfm
    from da3.zoomdetail.geom import align_frames, centres, rotation_angle_deg, sim3_cameras

    ref_path = ref_sfm or next(iter(evals.values())).get("eval_model", "")
    if not ref_path or not Path(ref_path).exists():
        print(f"[gs-report] no COLMAP reference model at {ref_path!r}: camera check skipped")
        return {}
    ref = load_sfm(ref_path)
    out = {}
    for name in evals:
        f = Path(arms[name]) / "cameras.json"
        if not f.exists():
            continue
        c = json.loads(f.read_text())
        stems = [s for s in c["stems"] if s in ref["w2c"]]
        if len(stems) < 3 or "w2c_start" not in c:
            continue
        idx = [c["stems"].index(s) for s in stems]
        dst = np.stack([ref["w2c"][s] for s in stems])
        Cd = centres(dst)
        radius = float(np.median(np.linalg.norm(Cd - Cd.mean(0), axis=1))) or 1.0
        fx = np.array([ps.K(s)[0, 0] for s in stems])
        row = {}
        for when, key in (("start", "w2c_start"), ("trained", "w2c")):
            src = np.asarray(c[key], np.float64)[idx]
            R, t, s, _ = align_frames(src, dst)
            al = sim3_cameras(src, R, t, s)
            rot = np.array([rotation_angle_deg(al[i][:3, :3], dst[i][:3, :3]) for i in range(len(stems))])
            cen = np.linalg.norm(centres(al) - Cd, axis=1) / radius
            px = np.radians(rot) * fx
            row[when] = {"rot_deg_median": float(np.median(rot)), "rot_deg_max": float(rot.max()),
                         "rot_px_median": float(np.median(px)), "rot_px_max": float(px.max()),
                         "centre_rel_median": float(np.median(cen)), "centre_rel_max": float(cen.max()),
                         "worst": [f"{stems[i]} ({ps.by_stem[stems[i]]['lens']}) {rot[i]:.1f} deg"
                                   for i in np.argsort(-rot)[:3]],
                         "per_photo": {s: {"rot_deg": float(rot[i]), "centre_rel": float(cen[i])}
                                       for i, s in enumerate(stems)}}
        ratio = []
        init = json.loads((Path(arms[name]) / "train.json").read_text()).get("init", "") \
            if (Path(arms[name]) / "train.json").exists() else ""
        if init.startswith("da3:") and (Path(init.split(":", 1)[1]) / "cameras.json").exists():
            d = json.loads((Path(init.split(":", 1)[1]) / "cameras.json").read_text())
            ratio = [float(v) for s, v in d.get("focal_ratio_da3_exif", {}).items() if s in stems]
        row["focal_ratio_min"] = min(ratio) if ratio else None
        row["focal_ratio_max"] = max(ratio) if ratio else None
        out[name] = row
    return out


# Arms added after the first run (2026-12-04), designed after seeing its results: reported as exploratory
# (ZOOM_DETAIL.md §5b, rules stated before they ran).
EXPLORATORY_ARMS = ("gs_colmap_nozoom", "gs_da3_po", "gs_da3_nozoom_po",
                    "gs_colmap_1x", "gs_colmap_1x2x", "gs_colmap_1xv2x")   # §5b, §5c


def _rule_5(evals, x, y, targets) -> tuple[str, list[str]]:
    """ZOOM_DETAIL.md §5 rule: x beats y on every held-out 2x photo in all of PSNR, SSIM, LPIPS -> "gain"; y beats x
    everywhere -> "loss"; else "no clear gain". Also the per-view signs."""
    signs, wins, n = [], 0, 0
    for v in targets:
        rx, ry = evals[x]["views"][v], evals[y]["views"][v]
        w = [rx["psnr"] > ry["psnr"], rx["ssim"] > ry["ssim"], rx["lpips"] < ry["lpips"]]
        wins, n = wins + sum(w), n + 3
        signs.append(f"{v}: PSNR {rx['psnr'] - ry['psnr']:+.2f}, SSIM {rx['ssim'] - ry['ssim']:+.4f}, "
                     f"LPIPS {rx['lpips'] - ry['lpips']:+.4f}")
    verdict = "gain" if n and wins == n else "loss" if n and wins == 0 else "no clear gain"
    return verdict, signs


def cmd_gs_report(a):
    ps = PhotoSet(a.work)
    arms = _arms(a.arm)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    evals, trains = {}, {}
    for name, d in arms.items():
        f = Path(d) / "eval" / "eval.json"
        if not f.exists():
            print(f"[gs-report] {name}: no eval.json yet, skipped")
            continue
        evals[name] = json.loads(f.read_text())
        trains[name] = json.loads((Path(d) / "train.json").read_text())
    if not evals:
        raise SystemExit("no evaluated arm")
    views = [v for v in ps.holdout if all(v in e["views"] for e in evals.values())]
    targets = [v for v in views if v in ps.targets]
    md = ["# Demo 3a: Gaussian Splatting started from DA3, with / without the zoomed photos", "",
          "Held-out photos (never trained on), each test camera refined photometrically with frozen Gaussians (the "
          "same for every arm). Primary: the held-out **2x** photos (detail). PSNR / SSIM higher = better, LPIPS lower "
          "= better. Setting: released DA3 weights run by us [official]; not an enhancement of DA3 "
          "(docs/ZOOM_DETAIL.md).", "",
          "| arm | start | photos (zoomed) | camera lr (start -> end) | steps | Gaussians | train min | 2x: PSNR | "
          "2x: SSIM | 2x: LPIPS | 0.5x: PSNR | 0.5x: LPIPS |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    summ = {}
    for name, e in evals.items():
        tr = trains[name]
        m = lambda key, vs: float(np.mean([e["views"][v][key] for v in vs])) if vs else float("nan")
        wide = [v for v in views if v not in targets]
        summ[name] = {"psnr_2x": m("psnr", targets), "ssim_2x": m("ssim", targets), "lpips_2x": m("lpips", targets),
                      "psnr_wide": m("psnr", wide), "lpips_wide": m("lpips", wide), "gaussians": tr["gaussians"],
                      "train_min": tr["train_s"] / 60, "photos": tr["photos"], "zoomed": tr["zoomed_photos"]}
        r = summ[name]
        lr0 = tr.get("pose_lr", 2e-5)
        lr1 = tr.get("pose_lr_final", lr0 / 10)
        cam_lr = (f"{lr0:.0e} -> {lr1:.0e}" + (", per photo" if tr.get("pose_per_camera") else "")
                  if tr.get("pose_opt", True) and tr["steps_done"] else "-")
        md.append(f"| {name}{' (exploratory)' if name in EXPLORATORY_ARMS else ''} | {tr['init'].split(':')[0]} | "
                  f"{tr['photos']} ({tr['zoomed_photos']}) | {cam_lr} | {tr['steps_done']} | "
                  f"{tr['gaussians']} | {r['train_min']:.0f} | {r['psnr_2x']:.2f} | {r['ssim_2x']:.4f} | "
                  f"{r['lpips_2x']:.4f} | {r['psnr_wide']:.2f} | {r['lpips_wide']:.4f} |")
    md += ["", "Per view:", "", "| arm | view | lens | PSNR | SSIM | LPIPS | coverage | test-camera refinement (deg / x scene) |",
           "|---|---|---|---|---|---|---|---|"]
    for name, e in evals.items():
        for v in views:
            r = e["views"][v]
            md.append(f"| {name} | {v} | {r['lens']} | {r['psnr']:.2f} | {r['ssim']:.4f} | {r['lpips']:.4f} | "
                      f"{r['coverage']:.3f} | {r['pose']['rot_deg']:.2f} / {r['pose']['trans_rel']:.4f} |")
    pairs = [("gs_da3", "gs_da3_nozoom", "the zoomed photos (DA3 start)"), ("gs_da3", "gs_colmap", "DA3 vs COLMAP start"),
             ("gs_da3", "da3_points", "training vs DA3's points as they are"),
             ("gs_colmap", "gs_colmap_nozoom", "the zoomed photos (COLMAP start) [exploratory]"),
             ("gs_da3_po", "gs_da3", "strong vs standard camera correction (DA3 start) [exploratory]"),
             ("gs_da3_po", "gs_colmap", "DA3 start with strong camera correction vs COLMAP start [exploratory]"),
             ("gs_da3_po", "gs_da3_nozoom_po", "the zoomed photos (DA3 start, strong camera correction) [exploratory]"),
             ("gs_colmap_1x2x", "gs_colmap_1x", "the zoomed photos without any 0.5x photo (COLMAP start) [exploratory]"),
             ("gs_colmap_1x2x", "gs_colmap_1xv2x", "real vs virtual 2x photos (same framing and count) [exploratory]"),
             ("gs_colmap_1xv2x", "gs_colmap_1x", "virtual 2x photos (framing and views, no new detail) [exploratory]")]
    md += ["", "Differences on the held-out 2x photos (mean of the views; descriptive, 2 views: no statistics):", ""]
    for x, y, what in pairs:
        if x in summ and y in summ:
            md.append(f"- {what}: {x} - {y}: PSNR {summ[x]['psnr_2x'] - summ[y]['psnr_2x']:+.2f} dB, SSIM "
                      f"{summ[x]['ssim_2x'] - summ[y]['ssim_2x']:+.4f}, LPIPS {summ[x]['lpips_2x'] - summ[y]['lpips_2x']:+.4f}")
    decisions = {}
    md += ["", "Decisions (rules stated before the runs; 2 test views, descriptive):", ""]
    for key, x, y, what in (("rule_5", "gs_da3", "gs_da3_nozoom", "§5, registered: zoomed photos, DA3 start"),
                            ("E1", "gs_colmap", "gs_colmap_nozoom", "§5b E1, exploratory: zoomed photos, COLMAP start"),
                            ("E3", "gs_da3_po", "gs_da3_nozoom_po",
                             "§5b E3, exploratory: zoomed photos, DA3 start with strong camera correction"),
                            ("E4", "gs_colmap_1x2x", "gs_colmap_1x",
                             "§5c E4, exploratory: zoomed photos without the 0.5x photos, COLMAP start"),
                            ("E5", "gs_colmap_1x2x", "gs_colmap_1xv2x",
                             "§5c E5, exploratory: real vs virtual 2x photos (optical detail)")):
        if x in evals and y in evals and targets:
            verdict, signs = _rule_5(evals, x, y, targets)
            decisions[key] = {"x": x, "y": y, "verdict": verdict, "views": signs}
            md.append(f"- **{what}** ({x} vs {y}): **{verdict}** ({'; '.join(signs)})")
    if "gs_da3_po" in summ and "gs_colmap" in summ and targets:
        d = summ["gs_da3_po"]["psnr_2x"] - summ["gs_colmap"]["psnr_2x"]
        verdict = "as good as the COLMAP start" if abs(d) <= 0.5 else (
            "COLMAP start better" if d < 0 else "DA3 start better")
        decisions["E2"] = {"x": "gs_da3_po", "y": "gs_colmap", "psnr_2x_diff": d, "verdict": verdict}
        md.append(f"- **§5b E2, exploratory: DA3 start with strong camera correction vs COLMAP start** (mean 2x PSNR "
                  f"within 0.5 dB): **{verdict}** ({d:+.2f} dB)")
    try:                       # a diagnostic: it must never cost the report
        cam = _camera_check(ps, arms, evals, a.ref_sfm)
    except Exception as exc:   # noqa: BLE001
        print(f"[gs-report] camera check failed ({type(exc).__name__}: {exc}): skipped")
        cam = {}
    if cam:
        md += ["", "Training cameras vs COLMAP on all photos (EXIF intrinsics fixed), after a Sim(3) on the camera centres: "
               "at the start and after training. Rotation in degrees and in pixels at each photo's EXIF focal length; "
               "centre error relative to the median camera distance from the centroid; focal = the start's focal length / "
               "EXIF (DA3's camera head; the training itself uses EXIF). 3DGS needs about 1 px of consistency.", "",
               "| arm | cameras | rotation deg: median / max | rotation px: median / max | centre error: median / max | "
               "start focal / EXIF: min-max | worst photos |", "|---|---|---|---|---|---|---|"]
        for name, c in cam.items():
            for when in ("start", "trained"):
                r = c[when]
                md.append(f"| {name} | {when} | {r['rot_deg_median']:.2f} / {r['rot_deg_max']:.2f} | "
                          f"{r['rot_px_median']:.0f} / {r['rot_px_max']:.0f} | {r['centre_rel_median']:.3f} / "
                          f"{r['centre_rel_max']:.3f} | " + (f"{c['focal_ratio_min']:.3f}-{c['focal_ratio_max']:.3f}"
                                                             if when == "start" and c["focal_ratio_min"] is not None else "") +
                          f" | {', '.join(r['worst'])} |")
    md += ["", "Training-view fit (PSNR on the training photos, last logged step): " +
           ", ".join(f"{n} {trains[n]['history']['psnr'][-1]:.2f}" for n in evals if trains[n]["history"]["psnr"])]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    _jdump({"arms": summ, "views": {n: e["views"] for n, e in evals.items()}, "cameras": cam, "decisions": decisions,
            "exploratory": [n for n in evals if n in EXPLORATORY_ARMS]}, out / "summary.json")
    # panels: photo | arms, full view and the centre crop
    for v in views:
        tiles = [("photo", ps.image(v))] + [(n, cv2.cvtColor(cv2.imread(str(Path(arms[n]) / "eval" / f"{v}.png")),
                                                              cv2.COLOR_BGR2RGB)) for n in evals]
        full = [_label(_fit_w(im, a.tile), n) for n, im in tiles]
        crop = [_label(_fit_w(_centre_crop(im), a.tile), n + " (centre crop)") for n, im in tiles]
        k = max(1, a.per_row)
        _png(out / f"panel_{v}.png", _grid([full[i:i + k] for i in range(0, len(full), k)] +
                                           [crop[i:i + k] for i in range(0, len(crop), k)]))
    print("\n".join(md))


def cmd_gs_video(a):
    import torch

    from da3.zoomdetail import gs
    from da3.zoomdetail.geom import interp_path

    ps = PhotoSet(a.work)
    arms = _arms(a.arm)
    dev = _device(a.device)
    data = {}
    for name, d in arms.items():
        d = Path(d)
        if not (d / "eval" / "eval.json").exists():
            print(f"[gs-video] {name}: not evaluated, skipped")
            continue
        cams = json.loads((d / "cameras.json").read_text())
        ev = json.loads((d / "eval" / "eval.json").read_text())
        data[name] = (d, {s: np.asarray(w) for s, w in zip(cams["stems"], cams["w2c"])},
                      {v: np.asarray(r["w2c"]) for v, r in ev["views"].items()})
    if not data:
        raise SystemExit("no evaluated arm")
    common = sorted(set.intersection(*[set(c) for _, c, _ in data.values()]))
    walk = [s for s in common if 0.8 <= ps.zoom(s) <= 1.25][:: max(1, a.every)]
    target = next((t for t in ps.targets if all(t in tv for _, _, tv in data.values())), None)
    Wo, Ho = a.width, round(a.width * 3 / 4)
    fn = lambda s: ps.K(s)[0, 0] / max(ps.hw(s))
    frames = {}
    for name, (d, cams, tv) in data.items():
        keys = [cams[s] for s in walk] + ([tv[target]] if target else [])
        fns = [fn(s) for s in walk] + ([fn(target)] if target else [])
        path = interp_path(keys, fns, a.steps)
        params = gs.load(d / "gaussians.ply", dev)
        out_frames = []
        with torch.no_grad():
            for w2c, f in path:
                K = torch.tensor([[f * Wo, 0, Wo / 2], [0, f * Wo, Ho / 2], [0, 0, 1]], dtype=torch.float32, device=dev)
                img, _, _ = gs.render(params, torch.as_tensor(w2c, dtype=torch.float32, device=dev), K, (Ho, Wo), 3)
                out_frames.append(_label((img.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), name, 0.7))
        frames[name] = out_frames
        del params
        torch.cuda.empty_cache()
    n = min(len(f) for f in frames.values())
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = out.with_suffix(".mp4v.mp4")
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (Wo * len(frames), Ho))
    for k in range(n):
        vw.write(cv2.cvtColor(np.concatenate([frames[m][k] for m in frames], 1), cv2.COLOR_RGB2BGR))
    vw.release()
    if shutil.which("ffmpeg"):
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-crf", "20", str(out)])
        if r.returncode == 0:
            raw.unlink()
    if raw.exists():
        raw.rename(out)
    print(f"[gs-video] {out}: {n} frames, arms {list(frames)}, walk of {len(walk)} 1x photos"
          + (f", ending at the held-out {target}" if target else ""))


# ============================================================================= 3b: multi-view stereo, warp test
def _load_arm_cloud(kind, src):
    """(points (N, 3), colours (N, 3) uint8, cameras {stem: w2c}) of a 3b arm, in the arm's own frame."""
    from da3.zoomdetail.colmap_io import load_sfm, read_ply_points

    src = Path(src)
    if kind == "da3":
        cams = json.loads((src / "cameras.json").read_text())
        z = np.load(src / "points.npz")
        return z["P"].astype(np.float64), z["C"], {s: np.asarray(w) for s, w in zip(cams["stems"], cams["w2c"])}
    if kind == "mvs":
        d = json.loads((src / "dense.json").read_text())
        P, C = read_ply_points(src / "fused.ply")
        return P, C, load_sfm(d["sfm_dir"])["w2c"]
    raise SystemExit(f"unknown arm kind {kind!r} (da3 or mvs)")


def cmd_mvs_eval(a):
    import torch

    from da3.export import write_ply
    from da3.zoomdetail.colmap_io import load_sfm
    from da3.zoomdetail.geom import align_frames, sim3_points
    from da3.zoomdetail.warp import backward_warp, fill_ratio, in_box, median_spacing, roi_box, splat, warp_error

    ps = PhotoSet(a.work)
    ev = load_sfm(a.eval_sfm)
    dev = _device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    targets = [t for t in ps.targets if t in ev["w2c"]]
    if not targets:
        raise SystemExit("COLMAP did not register the held-out test photos in the evaluation model")
    hold = set(ps.holdout)
    allowed = set(ps.subset(a.source_subset)) if a.source_subset else None
    # sources: the training photos sharing most sparse points with the target (colour only, the same for every arm)
    sources = {}
    for t in targets:
        cov = {}
        for tr in ev["tracks"]:
            if t in tr:
                for s in tr:
                    if s not in hold and s in ev["w2c"] and (allowed is None or s in allowed):
                        cov[s] = cov.get(s, 0) + 1
        sources[t] = [s for s, _ in sorted(cov.items(), key=lambda kv: -kv[1])[: a.sources]]
    roi_pts = ev["xyz"][[k for k, tr in enumerate(ev["tracks"]) if any(t in tr for t in targets)]]
    box = roi_box(roi_pts)
    diag = float(np.linalg.norm(box[1] - box[0]))
    arms, info = {}, {}
    for name, spec in _arms(a.arm).items():
        kind, src = spec.split(":", 1)
        try:
            P, C, cams = _load_arm_cloud(kind, src)
        except (FileNotFoundError, KeyError) as e:
            print(f"[mvs-eval] {name}: not available ({e!r}), skipped")
            continue
        shared = [s for s in cams if s in ev["w2c"]]
        R, t, s, resid = align_frames(np.stack([cams[x] for x in shared]), np.stack([ev["w2c"][x] for x in shared]))
        Pe = sim3_points(P, R, t, s)
        inroi = in_box(Pe, box)
        Proi = Pe[inroi] if inroi.sum() >= 1000 else Pe
        sp_roi = median_spacing(Proi)                       # density (nearest neighbour), reported
        gap = median_spacing(Proi, k=a.splat_k)             # gap between surface samples: the splat size
        arms[name] = (Pe, C)
        info[name] = {"kind": kind, "source": str(src), "points": int(len(Pe)), "roi_points": int(inroi.sum()),
                      "roi_spacing_rel": sp_roi / diag, "splat_spacing": gap, "splat_k": a.splat_k,
                      "align_residual_rel": resid, "shared_cameras": len(shared)}
        sel = np.random.default_rng(0).choice(len(Pe), min(len(Pe), a.export_points), replace=False)
        (out / "aligned").mkdir(exist_ok=True)
        write_ply(out / "aligned" / f"{name}.ply", Pe[sel], C[sel])      # every arm in one frame (Blender, MeshLab)
        print(f"[mvs-eval] {name}: {len(Pe)} points ({int(inroi.sum())} in the detail region, spacing "
              f"{1000 * sp_roi / diag:.2f} per mille of its diagonal, splat size {1000 * gap / diag:.2f} = "
              f"{a.splat_k}th neighbour); Sim(3) residual {resid:.4f}", flush=True)
    if not arms:
        raise SystemExit("no arm to evaluate")
    names = list(arms)
    pairs, panel_rows = [], {}
    for t in targets:
        K_t = torch.as_tensor(ev["K"][t], dtype=torch.float32, device=dev)
        w_t = torch.as_tensor(ev["w2c"][t], dtype=torch.float32, device=dev)
        img_t = torch.as_tensor(ps.image(t), device=dev).float() / 255.0
        hw = img_t.shape[:2]
        srcs = {s: (torch.as_tensor(ps.image(s), device=dev).float() / 255.0,
                   torch.as_tensor(ev["K"][s], dtype=torch.float32, device=dev),
                   torch.as_tensor(ev["w2c"][s], dtype=torch.float32, device=dev)) for s in sources[t]}
        per_arm = {}
        renders = []
        for name in names:
            Pe, C = arms[name]
            X = torch.as_tensor(Pe, dtype=torch.float32, device=dev)
            col = torch.as_tensor(C, device=dev).float() / 255.0
            sp = info[name]["splat_spacing"]
            d_t, rgb_t = splat(X, w_t, K_t, hw, sp, col)
            info[name].setdefault("coverage", {})[t] = float(torch.isfinite(d_t).float().mean())
            info[name].setdefault("fill", {})[t] = fill_ratio(d_t)
            renders.append((name, (rgb_t.cpu().numpy() * 255).astype(np.uint8), _depth_vis(d_t.cpu().numpy())))
            per_arm[name] = {}
            for s, (img_s, K_s, w_s) in srcs.items():
                d_s, _ = splat(X, w_s, K_s, img_s.shape[:2], sp)
                info[name].setdefault("fill_sources", {})[f"{t}<-{s}"] = fill_ratio(d_s)
                per_arm[name][s] = backward_warp(d_t, K_t, w_t, img_s, d_s, K_s, w_s, a.tol)
            del X, col
        for s in sources[t]:
            common = torch.stack([per_arm[n][s][1] for n in names]).all(0)
            row = {"target": t, "source": s, "source_lens": ps.by_stem[s]["lens"],
                   "common_px": int(common.sum()), "arms": {}}
            for n in names:
                warped, valid = per_arm[n][s]
                e_own, n_own = warp_error(img_t, warped, valid)
                e_com, n_com = warp_error(img_t, warped, common)
                row["arms"][n] = {"err_own": e_own, "px_own": n_own, "err_common": e_com, "px_common": n_com}
            row["common_windows"] = int(row["arms"][names[0]]["px_common"])   # the same mask for every arm
            pairs.append(row)
            print(f"[mvs-eval] {t} <- {s}: " + ", ".join(f"{n} {row['arms'][n]['err_common']:.4f}" for n in names)
                  + f" (1 - SSIM on {row['common_windows']} pixels whose 7 x 7 window every arm covers; "
                  f"{row['common_px']} common pixels)", flush=True)
        panel_rows[t] = renders
        del per_arm, srcs
        torch.cuda.empty_cache()
    # summary
    compare = [tuple(c.split(":", 1)) for c in a.compare] if a.compare else None
    md = [a.title or "# Demo 3b: multi-view stereo with / without the zoomed photos, vs DA3's point cloud", "",
          "GT-free warp test on the held-out zoomed photos (docs/ZOOM_DETAIL.md §4): each arm's 3D points, in the frame of "
          "COLMAP on all photos, are rendered into the held-out photo; other photos are warped into it through that "
          "geometry. Error = 1 - SSIM (grey, 7 x 7) between the held-out photo and the warped one: lower = the geometry "
          "lines up better. `common` = only the pixels every arm covers (the fair comparison). Detail region = the "
          "sparse points the held-out photos see. Not an enhancement of DA3.", "",
          f"Renderer: each point is a square at least as wide as the cloud's splat size (median distance to the "
          f"{a.splat_k}th nearest point in the detail region), so every cloud renders solid where it has points "
          f"(fix of 2026-12-04, after the second run: squares were rounded down and MVS rendered as a speckle; "
          f"docs/ZOOM_DETAIL.md §8). Checks stated before the rerun: every arm's render of each 2x view has fill >= "
          f"{a.min_fill} (covered / covered after closing 7 x 7 holes; a speckle gives ~0.3), and a pair is measurable "
          f"with >= {a.min_common} pixels whose 7 x 7 window every arm covers.", "",
          "| arm | points | in the detail region | spacing (per mille of region) | splat size (per mille) | "
          "coverage of the 2x views | fill of the 2x views (min) | fill of the sources (min) | "
          "warp error, own pixels (median) | warp error, common pixels (median) | Sim(3) residual |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    meas = [p for p in pairs if p["common_windows"] >= a.min_common]
    summ = {}
    for n in names:
        eo = [p["arms"][n]["err_own"] for p in pairs if np.isfinite(p["arms"][n]["err_own"])]
        ec = [p["arms"][n]["err_common"] for p in meas if np.isfinite(p["arms"][n]["err_common"])]
        i = info[n]
        summ[n] = {**{k: v for k, v in i.items() if k not in ("coverage", "fill", "fill_sources")},
                   "coverage": float(np.mean(list(i["coverage"].values()))),
                   "fill": i["fill"], "fill_min": float(np.nanmin(list(i["fill"].values()))),
                   "fill_sources_min": float(np.nanmin(list(i["fill_sources"].values()))),
                   "err_own_median": float(np.median(eo)) if eo else float("nan"),
                   "err_common_median": float(np.median(ec)) if ec else float("nan")}
        r = summ[n]
        md.append(f"| {n} | {r['points']} | {r['roi_points']} | {1000 * r['roi_spacing_rel']:.2f} | "
                  f"{1000 * r['splat_spacing'] / diag:.2f} | {r['coverage']:.3f} | {r['fill_min']:.3f} | "
                  f"{r['fill_sources_min']:.3f} | {r['err_own_median']:.4f} | {r['err_common_median']:.4f} | "
                  f"{r['align_residual_rel']:.4f} |")
    solid = all(summ[n]["fill_min"] >= a.min_fill for n in names)
    md += ["", f"**Checks:** renders solid (fill >= {a.min_fill} for every arm and 2x view): "
           f"**{'yes' if solid else 'NO, the warp test is not valid'}**; measurable pairs: **{len(meas)} / {len(pairs)}** "
           f"(>= {a.min_common} common window pixels).", "",
           "Per pair (1 - SSIM on the common pixels; lower = better):", "",
           "| held-out | source | common window pixels | " + " | ".join(names) + " |",
           "|---|---|---|" + "---|" * len(names)]
    for p in pairs:
        md.append(f"| {p['target']} | {p['source']} ({p['source_lens']}) | {p['common_windows']} | "
                  + " | ".join(f"{p['arms'][n]['err_common']:.4f}" for n in names) + " |")
    md += ["", "Pairwise, measurable pairs only (pairs where the first arm has the lower error; median difference):", ""]
    for x, y in compare or (("mvs", "mvs_nozoom"), ("mvs", "da3"), ("da3", "da3_nozoom"), ("mvs_nozoom", "da3")):
        if x in summ and y in summ:
            dd = [p["arms"][x]["err_common"] - p["arms"][y]["err_common"] for p in meas
                  if np.isfinite(p["arms"][x]["err_common"]) and np.isfinite(p["arms"][y]["err_common"])]
            if dd:
                md.append(f"- {x} vs {y}: better in {sum(v < 0 for v in dd)} / {len(dd)} pairs, median difference "
                          f"{np.median(dd):+.4f}")
    # §5 rule (stated before the runs): the zoomed arm has the lower common-pixel error in >= 6 of the 8 pairs
    need = int(np.ceil(0.75 * len(pairs)))
    decisions = {}
    md += ["", f"Decisions (§5 rule, stated before the runs: lower common-pixel error in >= {need} of the {len(pairs)} "
           f"pairs; a pair that is not measurable counts for neither side):", ""]
    for x, y in compare or (("mvs", "mvs_nozoom"), ("da3", "da3_nozoom")):
        if x not in summ or y not in summ:
            continue
        dd = [p["arms"][x]["err_common"] - p["arms"][y]["err_common"] for p in meas
              if np.isfinite(p["arms"][x]["err_common"]) and np.isfinite(p["arms"][y]["err_common"])]
        wins, missing = sum(v < 0 for v in dd), len(pairs) - len(dd)
        if not solid:
            verdict = "not valid (renders not solid)"
        elif wins >= need:
            verdict = "gain"
        elif wins + missing < need:
            verdict = "no gain"
        else:
            verdict = f"undecided ({missing} pairs not measurable)"
        decisions[f"{x}_vs_{y}"] = {"verdict": verdict, "wins": wins, "measurable": len(dd), "pairs": len(pairs),
                                     "need": need}
        md.append(f"- **{x} vs {y}: {verdict}** (better in {wins} of {len(dd)} measurable pairs, {len(pairs)} in all)")
    md += ["", "Sources per held-out photo (most shared sparse points): "
           + "; ".join(f"{t}: {', '.join(v)}" for t, v in sources.items())]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    _jdump({"arms": summ, "pairs": pairs, "sources": sources, "targets": targets, "roi_box": [box[0].tolist(), box[1].tolist()],
            "tol": a.tol, "renderer": {"splat_k": a.splat_k, "radius": "ceil((footprint - 1) / 2)",
                                       "fixed": "2026-12-04, after the second run (ZOOM_DETAIL.md §8)"},
            "checks": {"min_fill": a.min_fill, "solid": solid, "min_common_px": a.min_common,
                       "measurable_pairs": len(meas)},
            "decisions": decisions}, out / "warp.json")
    for t, renders in panel_rows.items():
        photo = _label(_fit_w(ps.image(t), a.tile), f"{t} (held out)")
        rows = [[photo] + [_label(_fit_w(r, a.tile), n) for n, r, _ in renders],
                [_label(_fit_w(_centre_crop(ps.image(t)), a.tile), "centre crop")] +
                [_label(_fit_w(_centre_crop(r), a.tile), n) for n, r, _ in renders],
                [np.zeros_like(photo)] + [_label(_fit_w(dv, a.tile), n + " depth") for n, _, dv in renders]]
        _png(out / f"panel_{t}.png", _grid(rows))
    print("\n".join(md))


# ============================================================================= 3c: far + zoomed photos (FAR_ZOOM.md)
# Decision rules stated before the capture (FAR_ZOOM.md §7): G = the demo's questions, C / X = interpretive only.
GS_RULES = (("G1", "gs_farzoom", "gs_far", "the zoomed photos (the use case)"),
            ("G2", "gs_farzoom", "gs_farvzoom", "real zoomed photos vs enlarged far photos (optical detail)"),
            ("C1", "gs_farczoom", "gs_far", "crops of the full-resolution far photos, no zoom [interpretive]"),
            ("C2", "gs_farzoom", "gs_farczoom", "real zoomed photos vs full-resolution crops [interpretive]"))
GEOM_RULES = (("G3", "mvs_farzoom", "mvs_far", "the zoomed photos, multi-view stereo"),
              ("G3v", "mvs_farzoom", "mvs_farvzoom", "real zoomed photos vs enlarged far photos, multi-view stereo"),
              ("G4", "da3_farzoom", "da3_far", "the zoomed photos, DA3's cloud"),
              ("G4v", "da3_farzoom", "da3_farvzoom", "real zoomed photos vs enlarged far photos, DA3's cloud"),
              ("X1", "da3_farzoom_lens", "da3_farzoom", "P1 (EXIF zoom) vs the released pass [exploratory]"),
              ("X2", "mvs_farzoom", "da3_farzoom", "multi-view stereo vs DA3, same photos [descriptive]"))


def _load_evals(arms, tag):
    evals, trains = {}, {}
    for name, d in arms.items():
        f = Path(d) / "eval" / "eval.json"
        if not f.exists():
            print(f"[{tag}] {name}: no eval.json yet, skipped")
            continue
        evals[name] = json.loads(f.read_text())
        trains[name] = json.loads((Path(d) / "train.json").read_text())
    if not evals:
        raise SystemExit("no evaluated arm")
    return evals, trains


def cmd_fz_report(a):
    from da3.zoomdetail.refgeom import paired_sign, verdict_sign

    ps = PhotoSet(a.work)
    arms = _arms(a.arm)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    evals, trains = _load_evals(arms, "fz-report")
    has = lambda v: all(v in e["views"] for e in evals.values())
    targets = [v for v in ps.targets if has(v)]
    far_views = [v for v in ps.meta["subsets"].get("far_targets", []) if has(v)]
    missing = [v for v in ps.targets if v not in targets]
    levels = sorted({ps.level(v) for v in targets}, key=lambda s: float(s[:-1]))
    mean = lambda e, k, vs: float(np.mean([e["views"][v][k] for v in vs])) if vs else float("nan")
    md = ["# Demo 3c: Gaussian Splatting from far photos, with / without zoomed photos of details", "",
          "Held-out zoomed photos of the details (never trained on), each test camera refined photometrically with "
          "frozen Gaussians (the same for every arm). LPIPS (primary) lower = better, PSNR / SSIM higher = better. "
          "COLMAP start for every arm (docs/FAR_ZOOM.md §5). A demo, not an enhancement of DA3.", "",
          f"Test views: {len(targets)} (" + ", ".join(f"{l} x {sum(ps.level(v) == l for v in targets)}" for l in levels)
          + ")" + (f"; not registered in the evaluation model (left out): {', '.join(missing)}" if missing else "")
          + f". Held-out far photos (far check): {', '.join(far_views) or 'none'}.", "",
          "| arm | photos (zoomed, of them virtual) | steps | Gaussians | train min | LPIPS | PSNR | SSIM | "
          + "".join(f"{l}: LPIPS | " for l in levels) + "far: PSNR | far: LPIPS |",
          "|---|---|---|---|---|---|---|---|" + "---|" * len(levels) + "---|---|"]
    summ = {}
    for name, e in evals.items():
        tr = trains[name]
        stems = json.loads((Path(arms[name]) / "cameras.json").read_text())["stems"]
        n_virtual = sum(ps.role(s) == "virtual" for s in stems if s in ps.by_stem)
        r = summ[name] = {"photos": tr["photos"], "zoomed": tr["zoomed_photos"], "virtual": n_virtual,
                          "lpips": mean(e, "lpips", targets), "psnr": mean(e, "psnr", targets),
                          "ssim": mean(e, "ssim", targets),
                          "lpips_by_level": {l: mean(e, "lpips", [v for v in targets if ps.level(v) == l]) for l in levels},
                          "far_psnr": mean(e, "psnr", far_views), "far_lpips": mean(e, "lpips", far_views),
                          "gaussians": tr["gaussians"], "train_min": tr["train_s"] / 60, "steps_done": tr["steps_done"]}
        md.append(f"| {name} | {r['photos']} ({r['zoomed']}, {r['virtual']}) | {r['steps_done']} | {r['gaussians']} | "
                  f"{r['train_min']:.0f} | {r['lpips']:.4f} | {r['psnr']:.2f} | {r['ssim']:.4f} | "
                  + "".join(f"{r['lpips_by_level'][l]:.4f} | " for l in levels)
                  + f"{r['far_psnr']:.2f} | {r['far_lpips']:.4f} |")
    names = list(evals)
    md += ["", "Per view (LPIPS / PSNR):", "", "| view | detail | lens | " + " | ".join(names) + " |",
           "|---|---|---|" + "---|" * len(names)]
    for v in targets + far_views:
        md.append(f"| {v} | {ps.detail(v) or '-'} | {ps.level(v)} | " + " | ".join(
            f"{evals[n]['views'][v]['lpips']:.4f} / {evals[n]['views'][v]['psnr']:.2f}" for n in names) + " |")
    decisions = {}
    md += ["", "Decisions (docs/FAR_ZOOM.md §7, stated before the capture): exact one-sided sign test over the test "
           "views, alpha 0.05, on LPIPS; PSNR / SSIM reported with it. G1 / G2 decide, C1 / C2 only interpret.", ""]
    for key, x, y, what in GS_RULES:
        if x not in evals or y not in evals or not targets:
            continue
        vals = lambda n, k: [evals[n]["views"][v][k] for v in targets]
        st = {k: paired_sign(vals(x, k), vals(y, k), lower_is_better=(k == "lpips")) for k in ("lpips", "psnr", "ssim")}
        verdict = verdict_sign(st["lpips"])
        decisions[key] = {"x": x, "y": y, "what": what, "verdict": verdict, "tests": st}
        s = st["lpips"]
        md.append(f"- **{key}, {what}** ({x} vs {y}): **{verdict}** (LPIPS lower in {s['wins']} / {s['n']} views, "
                  f"p = {s['p_gain']:.3f}, a gain needs {s['need'] if s['need'] is not None else '-'}; PSNR higher in "
                  f"{st['psnr']['wins']} / {st['psnr']['n']}, SSIM in {st['ssim']['wins']} / {st['ssim']['n']})")
    if "gs_farzoom" in summ and "gs_far" in summ and far_views:
        dp = summ["gs_farzoom"]["far_psnr"] - summ["gs_far"]["far_psnr"]
        dl = summ["gs_farzoom"]["far_lpips"] - summ["gs_far"]["far_lpips"]
        verdict = "no loss" if dp >= -0.5 else "loss on the far views"
        decisions["far_check"] = {"psnr_diff": dp, "lpips_diff": dl, "verdict": verdict}
        md.append(f"- **Far check** (gs_farzoom - gs_far on the held-out far photos, no loss = PSNR >= -0.5 dB): "
                  f"**{verdict}** (PSNR {dp:+.2f} dB, LPIPS {dl:+.4f}; {len(far_views)} views, descriptive)")
    try:                       # a diagnostic: it must never cost the report
        cam = _camera_check(ps, arms, evals, a.ref_sfm)
    except Exception as exc:   # noqa: BLE001
        print(f"[fz-report] camera check failed ({type(exc).__name__}: {exc}): skipped")
        cam = {}
    if cam:
        md += ["", "Trained cameras vs COLMAP on all photos (Sim(3) on the centres): rotation median / max in degrees "
               "and pixels.", ""]
        md += [f"- {n}: {c['trained']['rot_deg_median']:.2f} / {c['trained']['rot_deg_max']:.2f} deg, "
               f"{c['trained']['rot_px_median']:.1f} / {c['trained']['rot_px_max']:.1f} px" for n, c in cam.items()]
    md += ["", "Training-view fit (PSNR on the training photos, last logged step): " +
           ", ".join(f"{n} {trains[n]['history']['psnr'][-1]:.2f}" for n in evals if trains[n]["history"]["psnr"])]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    _jdump({"arms": summ, "targets": targets, "far_views": far_views, "missing": missing,
            "views": {n: e["views"] for n, e in evals.items()}, "decisions": decisions, "cameras": cam,
            "rules": [list(r) for r in GS_RULES]}, out / "summary.json")
    for v in targets + far_views:       # panels: photo | arms, full view and the centre crop
        tiles = [(f"{v} ({ps.level(v)}, held out)", ps.image(v))] + [
            (n, cv2.cvtColor(cv2.imread(str(Path(arms[n]) / "eval" / f"{v}.png")), cv2.COLOR_BGR2RGB)) for n in evals]
        full = [_label(_fit_w(im, a.tile), n) for n, im in tiles]
        crop = [_label(_fit_w(_centre_crop(im), a.tile), n + " (centre crop)") for n, im in tiles]
        k = max(1, a.per_row)
        _png(out / f"panel_{v}.png", _grid([full[i:i + k] for i in range(0, len(full), k)] +
                                           [crop[i:i + k] for i in range(0, len(crop), k)]))
    print("\n".join(md))


def cmd_geom_eval(a):
    from da3.export import write_ply
    from da3.zoomdetail import refgeom as rg
    from da3.zoomdetail.colmap_io import load_sfm, read_ply_points
    from da3.zoomdetail.geom import align_frames, sim3_points

    ps = PhotoSet(a.work)
    if ps.layout != "farzoom":
        raise SystemExit("geom-eval needs a far + zoom photo set (docs/FAR_ZOOM.md §4)")
    ev = load_sfm(a.eval_sfm)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    G, G_col = read_ply_points(Path(a.reference) / "fused.ply")       # in the evaluation frame by construction
    print(f"[geom-eval] reference: {len(G)} points", flush=True)
    sub = ps.meta["subsets"]
    far_all = [s for s in sub["all"] if ps.role(s) in ("far", "ladder")]
    regions, rinfo, Gd = {}, {}, {}
    for d, v in sorted(ps.meta["details"].items()):
        zs = [s for s in v["zoom"] if s in ev["w2c"]]
        cnt = np.array([sum(s in tr for s in zs) for tr in ev["tracks"]], np.int64)
        pts = ev["xyz"][cnt >= 2] if len(cnt) else np.zeros((0, 3))
        if len(zs) < 2 or len(pts) < a.min_sparse:
            rinfo[d] = {"ok": False, "why": f"{len(zs)} registered zoomed photos, {len(pts)} sparse points seen by >= 2"}
            print(f"[geom-eval] detail {d}: no region ({rinfo[d]['why']})")
            continue
        reg = rg.region_from_points(d, pts, np.stack([ev["w2c"][s] for s in zs]))
        regions[d] = reg
        near = reg.contains(G, 0.5)
        Gd[d] = (G[near], G_col[near])
        groups = {"far 1x": far_all}
        for s in v["zoom"]:
            groups.setdefault(ps.level(s), []).append(s)
        groups["reference"] = v["reference"]
        fp = {}
        for g, stems in groups.items():
            vals = [rg.pixel_footprint(ev["w2c"][s], ev["K"][s], ev["hw"][s], reg.centre) for s in stems if s in ev["w2c"]]
            vals = [x for x in vals if x is not None]
            fp[g] = {"median": float(np.median(vals)) if vals else float("nan"), "n": len(vals)}
        zoom_lv = [g for g in fp if g not in ("far 1x", "reference") and np.isfinite(fp[g]["median"])]
        finest = min((fp[g]["median"] for g in zoom_lv), default=float("nan"))
        n_ref = rg.thinned_count(Gd[d][0], reg)
        ratio = {g: fp[g]["median"] / finest for g in fp}
        checks = {"V2_reference_finer": bool(ratio.get("reference", np.inf) <= a.max_ref_ratio),
                  "V3_reference_points": bool(n_ref >= a.min_ref_points),
                  "V4_far_coarser": bool(ratio.get("far 1x", 0) >= a.min_far_ratio)}
        rinfo[d] = {"ok": True, "region": reg.to_json(), "sparse_points": int(len(pts)), "zoomed_registered": len(zs),
                    "reference_points": n_ref, "footprint": fp, "footprint_vs_finest_zoom": ratio, "checks": checks,
                    "scored": checks["V2_reference_finer"] and checks["V3_reference_points"]}
        print(f"[geom-eval] detail {d}: diagonal {reg.diag:.4f}, {len(pts)} sparse points, {n_ref} reference points "
              f"(thinned); pixel vs the finest zoom: " + ", ".join(f"{g} {x:.2f}" for g, x in ratio.items())
              + f"; checks {checks}", flush=True)
    if not regions:
        raise SystemExit("no detail region")
    key = rg.tau_key(rg.PRIMARY_TAU)
    scores, info, pics = {}, {}, {d: {} for d in regions}
    for d, reg in regions.items():
        img, dep = rg.ortho_image(*Gd[d], reg, a.tile)
        pics[d]["reference"] = (img, rg.relief(dep))
        write_ply(out / "regions" / d / "reference.ply", Gd[d][0][reg.contains(Gd[d][0])].astype(np.float32),
                  Gd[d][1][reg.contains(Gd[d][0])])
    for name, spec in _arms(a.arm).items():
        kind, src = spec.split(":", 1)
        try:
            P, C, cams = _load_arm_cloud(kind, src)
        except (FileNotFoundError, KeyError) as e:
            print(f"[geom-eval] {name}: not available ({e!r}), skipped")
            continue
        shared = [s for s in cams if s in ev["w2c"]]
        R, t, s, resid = align_frames(np.stack([cams[x] for x in shared]), np.stack([ev["w2c"][x] for x in shared]))
        Pe = sim3_points(P, R, t, s)
        info[name] = {"kind": kind, "source": str(src), "points": int(len(Pe)), "shared_cameras": len(shared),
                      "align_residual_rel": resid}
        scores[name] = {}
        for d, reg in regions.items():
            near = reg.contains(Pe, 0.5)       # wide: ICP may move the detail into the box
            Pd, Cd = Pe[near], C[near]
            sa = rg.score_cloud(Pd, Gd[d][0], reg)
            s2, R2, t2, icp = rg.icp_region(Pd, Gd[d][0], reg)
            Pi = rg.apply_sim3(Pd, s2, R2, t2)
            si = rg.score_cloud(Pi, Gd[d][0], reg)
            scores[name][d] = {"aligned": sa, "icp": si, "icp_moved": icp}
            inside = reg.contains(Pi)
            write_ply(out / "regions" / d / f"{name}.ply", Pi[inside].astype(np.float32), Cd[inside])
            img, dep = rg.ortho_image(Pi, Cd, reg, a.tile)
            pics[d][name] = (img, rg.relief(dep))
            print(f"[geom-eval] {name} / {d}: F@{key} {sa['fscore'][key]:.3f} aligned, {si['fscore'][key]:.3f} after ICP "
                  f"(scale {icp['scale']:.3f}, moved {icp['shift_rel']:.3f} x diagonal); {si['n_pred']} points",
                  flush=True)
        del P, C, Pe
    if not scores:
        raise SystemExit("no arm to evaluate")
    names = list(scores)
    scored = [d for d in regions if rinfo[d]["scored"]]
    md = ["# Demo 3c: geometry of the details vs the close-range reference", "",
          "Each arm's points, moved into the evaluation frame (COLMAP on all photos) by a Sim(3) on the shared cameras, "
          "scored inside each detail's box against COLMAP stereo on the close-range reference photos (never used by any "
          f"arm). Both clouds thinned on one grid ({100 * rg.VOXEL:g}% of the box diagonal). F = F-score at "
          f"{key} of the diagonal (primary: after an ICP with scale on the region = the shape of the detail; `aligned` "
          "= as the cameras put it). Accuracy / completeness in per mille of the diagonal. A demo, not an enhancement "
          "of DA3 (docs/FAR_ZOOM.md).", "",
          "Details (pixel size at the detail relative to the finest zoomed lens; checks stated before the capture: V2 "
          f"reference <= {a.max_ref_ratio}, V3 >= {a.min_ref_points} reference points, V4 far 1x >= {a.min_far_ratio}):",
          "", "| detail | region diagonal | sparse points | reference points | far 1x | 2x | 5x | reference | V2 | V3 | V4 "
          "| scored |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for d, r in rinfo.items():
        if not r["ok"]:
            md.append(f"| {d} | - | - | - | - | - | - | - | - | - | - | no ({r['why']}) |")
            continue
        q = r["footprint_vs_finest_zoom"]
        f = lambda g: f"{q[g]:.2f}" if g in q and np.isfinite(q[g]) else "-"
        c = r["checks"]
        md.append(f"| {d} | {r['region']['diag']:.4f} | {r['sparse_points']} | {r['reference_points']} | {f('far 1x')} | "
                  f"{f('2x')} | {f('5x')} | {f('reference')} | {'pass' if c['V2_reference_finer'] else 'FAIL'} | "
                  f"{'pass' if c['V3_reference_points'] else 'FAIL'} | {'pass' if c['V4_far_coarser'] else 'FAIL'} | "
                  f"{'yes' if r['scored'] else 'no (descriptive)'} |")
    md += ["", f"F@{key} after ICP (aligned in brackets), per detail:", "",
           "| arm | " + " | ".join(regions) + " | mean over scored details |", "|---|" + "---|" * (len(regions) + 1)]
    summ = {}
    for n in names:
        fi = {d: scores[n][d]["icp"]["fscore"][key] for d in regions}
        fa = {d: scores[n][d]["aligned"]["fscore"][key] for d in regions}
        m = [fi[d] for d in scored if np.isfinite(fi[d])]
        summ[n] = {**info[n], "fscore_icp": fi, "fscore_aligned": fa, "mean_fscore_icp": float(np.mean(m)) if m else float("nan")}
        md.append(f"| {n} | " + " | ".join(f"{fi[d]:.3f} ({fa[d]:.3f})" for d in regions)
                  + f" | {summ[n]['mean_fscore_icp']:.3f} |")
    md += ["", "Accuracy / completeness after ICP (per mille of the diagonal); the ICP's scale and how far it moved "
           "the detail (x the diagonal; large = the cameras put it far off):", "",
           "| arm | " + " | ".join(regions) + " |", "|---|" + "---|" * len(regions)]
    for n in names:
        md.append(f"| {n} | " + " | ".join(
            f"{1000 * scores[n][d]['icp']['acc']:.1f} / {1000 * scores[n][d]['icp']['comp']:.1f} "
            f"(x{scores[n][d]['icp_moved']['scale']:.3f}, moved {scores[n][d]['icp_moved']['shift_rel']:.2f})" for d in regions) + " |")
    decisions = {}
    md += ["", f"Decisions (docs/FAR_ZOOM.md §7, stated before the capture; F@{key} after ICP over the scored details: "
           f"gain = higher in every one (>= {a.min_units}), no gain = higher in at most half; G3 / G4 decide, X1 / X2 "
           "only interpret):", ""]
    for k, x, y, what in GEOM_RULES:
        if x not in summ or y not in summ:
            continue
        sel = lambda n, kind: {d: summ[n][kind][d] for d in scored}
        vi = rg.verdict_units(sel(x, "fscore_icp"), sel(y, "fscore_icp"), a.min_units)
        va = rg.verdict_units(sel(x, "fscore_aligned"), sel(y, "fscore_aligned"), a.min_units)
        decisions[k] = {"x": x, "y": y, "what": what, "icp": vi, "aligned": va}
        md.append(f"- **{k}, {what}** ({x} vs {y}): **{vi['verdict']}** (higher in {vi['wins']} / {vi['n']} details; "
                  f"as aligned: {va['verdict']}, {va['wins']} / {va['n']})")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    _jdump({"regions": rinfo, "arms": summ, "scores": scores, "decisions": decisions, "scored_details": scored,
            "settings": {"taus": list(rg.TAUS), "primary_tau": rg.PRIMARY_TAU, "voxel": rg.VOXEL, "cap": rg.CAP,
                         "max_ref_ratio": a.max_ref_ratio, "min_ref_points": a.min_ref_points,
                         "min_far_ratio": a.min_far_ratio, "min_units": a.min_units},
            "reference": json.loads((Path(a.reference) / "dense.json").read_text()),
            "rules": [list(r) for r in GEOM_RULES]}, out / "geom.json")
    for d, p in pics.items():         # panels: reference | arms; colour, then the relief (geometry only)
        cols = ["reference"] + [n for n in names if n in p]
        _png(out / f"panel_{d}.png", _grid([[_label(p[n][0], n, 0.6) for n in cols],
                                            [_label(p[n][1], n + " relief", 0.6) for n in cols]]))
    print("\n".join(md))


# ============================================================================= CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--photos", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--max-size", type=int, default=1600)
    p.add_argument("--max-size-reference", type=int, default=0,
                   help="far + zoom layout: working size of the reference photos (0 = --max-size)")
    p.add_argument("--holdout", nargs="+", default=None,
                   help="held-out photos (default: Fountain_Zoom's fixed set, or the FAR_ZOOM.md §4 rule)")
    p.add_argument("--targets", nargs="+", default=None, help="test views among --holdout (default: as --holdout)")
    p.set_defaults(fn=cmd_prepare)

    p = sub.add_parser("sfm")
    p.add_argument("--work", required=True)
    p.add_argument("--subset", required=True,
                   help="all|train|nozoom|1x|1x2x|1xv2x (flat) or all|far|farzoom|farvzoom|farczoom (far + zoom)")
    p.add_argument("--out", required=True)
    p.add_argument("--free-intrinsics", action="store_true", help="let bundle adjustment refine the focal lengths")
    p.set_defaults(fn=cmd_sfm)

    p = sub.add_parser("virtual")
    p.add_argument("--work", required=True)
    p.add_argument("--sfm", required=True, help="SfM of the training photos (`train` / `farzoom`): poses + sparse points")
    p.add_argument("--kind", nargs="+", default=["v"], choices=["v", "c"],
                   help="far + zoom: v = from the far photo's working copy (farvzoom), c = from its original (farczoom)")
    p.add_argument("--record", default="", help="also write the pair summary here (e.g. into the notebook output)")
    p.set_defaults(fn=cmd_virtual)

    p = sub.add_parser("dense")
    p.add_argument("--sfm", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workspace", default="")
    p.add_argument("--max-image-size", type=int, default=-1, help="PatchMatch image size (-1 = the prepared photos)")
    p.add_argument("--poisson", action="store_true", help="also a Poisson mesh (CPU; slow on millions of points)")
    p.add_argument("--images", default="", help="photo folder (default: the one the SfM read)")
    p.add_argument("--work", default="", help="the prepared photo set (needed by --only-subset)")
    p.add_argument("--only-subset", default="", help="depth maps and fusion of this subset's photos only")
    p.add_argument("--sources-by-detail", action="store_true",
                   help="match each photo only with the same detail's photos of the subset (the 3c reference)")
    p.add_argument("--max-sources", type=int, default=20)
    p.set_defaults(fn=cmd_dense)

    p = sub.add_parser("da3")
    p.add_argument("--work", required=True)
    p.add_argument("--subset", required=True, help="a photo subset of photos.json (train, nozoom, far, farzoom, ...)")
    p.add_argument("--out", required=True)
    p.add_argument("--weights", default="official:da3-large")
    p.add_argument("--mode", choices=["orient", "lens"], default="orient")
    p.add_argument("--res", type=int, default=504)
    p.add_argument("--conf-percentile", type=float, default=50.0)
    p.add_argument("--edge-rtol", type=float, default=0.05)
    p.add_argument("--max-points", type=int, default=3_000_000)
    p.add_argument("--device", default="cuda")
    p.set_defaults(fn=cmd_da3)

    p = sub.add_parser("gs-train")
    p.add_argument("--work", required=True)
    p.add_argument("--subset", required=True, help="train|nozoom|1x|1x2x|1xv2x (flat) or far|farzoom|farvzoom|farczoom")
    p.add_argument("--init", required=True, help="da3:DIR (a `da3` output) or colmap:DIR (an `sfm` output)")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--sh-degree", type=int, default=3)
    p.add_argument("--no-pose-opt", action="store_true")
    p.add_argument("--pose-lr", type=float, default=2e-5, help="camera refinement lr at the start")
    p.add_argument("--pose-lr-final", type=float, default=None, help="... at the end (default: --pose-lr / 10)")
    p.add_argument("--pose-per-camera", action="store_true",
                   help="one Adam per photo, stepped only when it is drawn (strong camera correction, §5b)")
    p.add_argument("--init-opacity", type=float, default=0.1)
    p.add_argument("--max-init", type=int, default=600_000)
    p.add_argument("--mode", choices=["antialiased", "classic"], default="antialiased")
    p.add_argument("--max-minutes", type=float, default=0.0, help="stop training after this many minutes (0 = no limit)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.set_defaults(fn=cmd_gs_train)

    p = sub.add_parser("gs-eval")
    p.add_argument("--work", required=True)
    p.add_argument("--arm-dir", required=True)
    p.add_argument("--eval-sfm", required=True, help="`sfm --subset all` output: the held-out photos' start cameras")
    p.add_argument("--pose-steps", type=int, default=250, help="test-camera refinement steps per resolution (2 levels)")
    p.add_argument("--device", default="cuda")
    p.set_defaults(fn=cmd_gs_eval)

    p = sub.add_parser("gs-report")
    p.add_argument("--work", required=True)
    p.add_argument("--arm", nargs="+", required=True, help="NAME=DIR")
    p.add_argument("--out", required=True)
    p.add_argument("--tile", type=int, default=560)
    p.add_argument("--ref-sfm", default="", help="COLMAP model for the camera check (default: the arms' eval model)")
    p.add_argument("--per-row", type=int, default=6, help="panel tiles per row (photo + arms)")
    p.set_defaults(fn=cmd_gs_report)

    p = sub.add_parser("gs-video")
    p.add_argument("--work", required=True)
    p.add_argument("--arm", nargs="+", required=True, help="NAME=DIR")
    p.add_argument("--out", required=True)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--steps", type=int, default=8, help="frames between two key cameras")
    p.add_argument("--every", type=int, default=2, help="use every n-th 1x photo of the walk as a key camera")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--device", default="cuda")
    p.set_defaults(fn=cmd_gs_video)

    p = sub.add_parser("mvs-eval")
    p.add_argument("--work", required=True)
    p.add_argument("--eval-sfm", required=True)
    p.add_argument("--arm", nargs="+", required=True, help="NAME=da3:DIR or NAME=mvs:DIR")
    p.add_argument("--out", required=True)
    p.add_argument("--sources", type=int, default=4, help="source photos warped into each held-out photo")
    p.add_argument("--tol", type=float, default=0.03, help="relative depth tolerance of the visibility test")
    p.add_argument("--splat-k", type=int, default=4,
                   help="splat size = median distance to the k-th nearest point in the detail region")
    p.add_argument("--min-fill", type=float, default=0.8,
                   help="validity check: every arm's render of each held-out view at least this solid")
    p.add_argument("--min-common", type=int, default=1000,
                   help="a pair is measurable with at least this many pixels whose 7 x 7 window every arm covers")
    p.add_argument("--tile", type=int, default=560)
    p.add_argument("--export-points", type=int, default=5_000_000)
    p.add_argument("--compare", nargs="+", default=None,
                   help="X:Y arm pairs to compare and decide (default: 3b's mvs vs mvs_nozoom, da3 vs da3_nozoom)")
    p.add_argument("--source-subset", default="", help="take the warped source photos from this subset only")
    p.add_argument("--title", default="", help="first line of summary.md")
    p.add_argument("--device", default="cuda")
    p.set_defaults(fn=cmd_mvs_eval)

    p = sub.add_parser("fz-report")
    p.add_argument("--work", required=True)
    p.add_argument("--arm", nargs="+", required=True, help="NAME=DIR (gs-train + gs-eval outputs)")
    p.add_argument("--out", required=True)
    p.add_argument("--tile", type=int, default=480)
    p.add_argument("--per-row", type=int, default=5, help="panel tiles per row (photo + arms)")
    p.add_argument("--ref-sfm", default="", help="COLMAP model for the camera check (default: the arms' eval model)")
    p.set_defaults(fn=cmd_fz_report)

    p = sub.add_parser("geom-eval")
    p.add_argument("--work", required=True)
    p.add_argument("--eval-sfm", required=True, help="`sfm --subset all` output: the evaluation frame")
    p.add_argument("--reference", required=True,
                   help="`dense --sfm <eval-sfm> --only-subset reference --sources-by-detail` output")
    p.add_argument("--arm", nargs="+", required=True, help="NAME=da3:DIR or NAME=mvs:DIR")
    p.add_argument("--out", required=True)
    p.add_argument("--min-sparse", type=int, default=30, help="sparse points needed to place a detail's region")
    p.add_argument("--max-ref-ratio", type=float, default=0.6,
                   help="V2: reference pixel <= this x the finest zoomed photo's pixel at the detail")
    p.add_argument("--min-ref-points", type=int, default=2000, help="V3: thinned reference points in the region")
    p.add_argument("--min-far-ratio", type=float, default=3.0,
                   help="V4: far 1x pixel >= this x the finest zoomed photo's pixel at the detail")
    p.add_argument("--min-units", type=int, default=4, help="scored details needed for a G3 / G4 verdict")
    p.add_argument("--tile", type=int, default=360)
    p.set_defaults(fn=cmd_geom_eval)

    a = ap.parse_args()
    t0 = time.time()
    a.fn(a)
    print(f"[{a.cmd}] {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
