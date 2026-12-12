"""Render the photo reconstructions in Blender and make GIFs (output of scripts/zoomnest_photos.py).

Run it on a PC with Blender (4.x / 5.x), from the unzipped output folder:

  python make_gifs.py                                  # every <model>/<arm> folder next to this script
  python make_gifs.py --blender "C:/Program Files/Blender Foundation/Blender 4.5/blender.exe" --show mesh

For every reconstruction folder (one with cameras.json + blender_import.py) Blender runs headless:
blender_import.py (points, mesh and the photo cameras) then blender_turntable.py (a looping camera motion chosen
from the photo cameras: orbit, arc or inside), which writes turntable_<mode>.mp4 into that folder. This script
turns each video into <folder>/turntable.gif, and the four videos into one labelled grid, gifs/comparison.gif
(rows = models, columns = released / zoomnest), plus a copy of every GIF in gifs/. Python needs numpy, opencv-python
and Pillow (pip install numpy opencv-python pillow).

To look at a reconstruction yourself instead: Blender > Scripting > open <folder>/blender_import.py > Run Script
(then blender_turntable.py the same way for the video).

Options: --show points|mesh|both (default points: ZoomNest's extra level-2 detail is in the points), --seconds 8,
--fps 15, --resolution 960x540, --width 480 (GIF width per panel), --mode auto|orbit|arc|inside,
--background white, --skip-render (only rebuild the GIFs from existing videos), --only <glob> (e.g. "da3-small/*").
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

ARMS = ("released", "zoomnest")


def find_blender(given: str | None) -> str:
    cands = [given, os.environ.get("BLENDER"), shutil.which("blender")]
    if sys.platform.startswith("win"):
        cands += sorted(glob.glob("C:/Program Files/Blender Foundation/Blender*/blender.exe"), reverse=True)
    elif sys.platform == "darwin":
        cands.append("/Applications/Blender.app/Contents/MacOS/Blender")
    for c in cands:
        if c and Path(c).exists():
            return str(c)
    raise SystemExit("Blender not found: pass --blender <path to blender(.exe)> or set the BLENDER environment variable")


def folders(root: Path, only: str | None) -> list[Path]:
    pat = only or "*/*"
    found = [Path(p) for p in sorted(glob.glob(str(root / pat)))
             if (Path(p) / "cameras.json").exists() and (Path(p) / "blender_import.py").exists()]
    if not found:
        raise SystemExit(f"no reconstruction folder (cameras.json + blender_import.py) under {root}/{pat}")
    return found


def render(blender: str, d: Path, args) -> Path | None:
    cmd = [blender, "-b", "--python", str(d / "blender_import.py"), "--python", str(d / "blender_turntable.py"), "--",
           "--dir", str(d), "--show", args.show, "--seconds", str(args.seconds), "--fps", str(args.fps),
           "--resolution", args.resolution, "--mode", args.mode, "--background", args.background]
    print("[gifs] rendering", d, flush=True)
    log = d / "turntable_render.log"
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    video = latest_video(d)
    if rc != 0 or video is None:
        print(f"[gifs] Blender failed on {d} (exit {rc}): see {log}")
        return None
    return video


def latest_video(d: Path) -> Path | None:
    vids = sorted(d.glob("turntable_*.mp4"), key=os.path.getmtime)
    return vids[-1] if vids else None


def read_frames(video: Path, width: int):
    import cv2

    cap = cv2.VideoCapture(str(video))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        f = cv2.resize(f, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def save_gif(frames, path: Path, fps: int):
    from PIL import Image

    if not frames:
        return
    imgs = [Image.fromarray(f).quantize(colors=256, method=Image.Quantize.MEDIANCUT) for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=round(1000 / fps), loop=0, optimize=True)
    print("[gifs]", path, f"({len(frames)} frames)")


def label(frame, text: str):
    import cv2

    f = frame.copy()
    cv2.rectangle(f, (0, 0), (f.shape[1], 26), (255, 255, 255), -1)
    cv2.putText(f, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1, cv2.LINE_AA)
    return f


def grid(panels: dict, models: list, width: int):
    """panels[(model, arm)] = frames -> one list of grid frames (rows = models, columns = ARMS)."""
    import numpy as np

    n = min(len(v) for v in panels.values())
    some = next(iter(panels.values()))[0]
    blank = np.full_like(some, 255)
    out = []
    for t in range(n):
        rows = []
        for m in models:
            cells = [label(panels[(m, a)][t], f"{m}  {a}") if (m, a) in panels else blank for a in ARMS]
            rows.append(np.concatenate(cells, 1))
        out.append(np.concatenate(rows, 0))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--blender", default=None)
    ap.add_argument("--show", choices=["points", "mesh", "both"], default="points")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--resolution", default="960x540")
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--mode", default="auto")
    ap.add_argument("--background", default="white")
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--only", default=None)
    args = ap.parse_args()

    root = Path(args.root)
    dirs = folders(root, args.only)
    blender = None if args.skip_render else find_blender(args.blender)
    gifs = root / "gifs"
    gifs.mkdir(exist_ok=True)
    panels = {}
    for d in dirs:
        video = latest_video(d) if args.skip_render else render(blender, d, args)
        if video is None:
            continue
        frames = read_frames(video, args.width)
        save_gif(frames, d / "turntable.gif", args.fps)
        shutil.copy(d / "turntable.gif", gifs / f"{d.parent.name}_{d.name}.gif")
        if d.name in ARMS:
            panels[(d.parent.name, d.name)] = frames
    if panels:
        models = sorted({m for m, _ in panels})
        save_gif(grid(panels, models, args.width), gifs / "comparison.gif", args.fps)
    print(f"[gifs] done: {gifs}")


if __name__ == "__main__":
    main()
