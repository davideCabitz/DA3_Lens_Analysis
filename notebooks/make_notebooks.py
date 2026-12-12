"""Generate the thin Kaggle notebooks (00_setup ... 04_demo_export, 05_self_audit, 06_foveated, 07_lora (+ _colab),
09_compare_all, 10_lens, 11_zoomnest, 12_zoom_gs, 13_zoom_mvs, 14_far_zoom, 15_poisson_zoom, 16_zoom_residual,
17_ray_lora, 18_zoom_tto, 19_photo_recon) from
the cell lists below.

All logic lives in src/ and scripts/; notebooks only clone the repo, install pinned deps, attach
inputs and call scripts. Re-run `python notebooks/make_notebooks.py` after editing this file.
"""

import json
from pathlib import Path

OFFICIAL_COMMIT = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"

SETUP = r'''# --- repo setup (identical in every notebook) ---------------------------------------------
REPO_URL = "https://github.com/davideCabitz/DA3_LAB_Advanced_CV.git"   # push your branch first
BRANCH = "main"
import os, subprocess, sys
os.chdir("/kaggle/working")
url = REPO_URL
try:  # private repo: add a Kaggle secret named GITHUB_TOKEN (Add-ons > Secrets)
    from kaggle_secrets import UserSecretsClient
    tok = UserSecretsClient().get_secret("GITHUB_TOKEN")
    url = REPO_URL.replace("https://", f"https://{tok}@")
except Exception:
    pass
if not os.path.exists("DA3_LAB_Advanced_CV"):
    subprocess.run(["git", "clone", "--depth", "1", "-b", BRANCH, url, "DA3_LAB_Advanced_CV"], check=True)
else:
    subprocess.run(["git", "-C", "DA3_LAB_Advanced_CV", "pull", "--ff-only"], check=True)
os.chdir("/kaggle/working/DA3_LAB_Advanced_CV")
!pip install -q -r requirements.txt && pip install -q -e . --no-deps
sys.path.insert(0, os.path.abspath("src"))   # the editable install is only seen by new processes, not this kernel
!git log -1 --format="commit %H  %cd"'''

OFFICIAL = f'''# --- official DA3 repo (reference / parity oracle / benchmark harness), pinned commit ----------
import os, subprocess
if not os.path.exists("/kaggle/working/Depth-Anything-3"):
    subprocess.run(["git", "clone", "https://github.com/ByteDance-Seed/Depth-Anything-3.git",
                    "/kaggle/working/Depth-Anything-3"], check=True)
subprocess.run(["git", "-C", "/kaggle/working/Depth-Anything-3", "checkout", "{OFFICIAL_COMMIT}"], check=True)
OFFICIAL_SRC = "/kaggle/working/Depth-Anything-3/src"
!pip install -q -r requirements-eval.txt
# Open3D: requirements-eval installs the newest one; 0.20.0's TSDF returns empty meshes (isl-org/Open3D#7592),
# so use the verified 0.19.0 where it exists (Python <= 3.12)
import sys
if sys.version_info[:2] <= (3, 12):
    !pip install -q "open3d==0.19.0"
# Open3D self-test: does TSDF fusion (depth maps -> mesh) work in this environment?
!python scripts/check_open3d.py --out /kaggle/working/open3d_check.json'''


COLAB_SETUP = r'''# --- repo setup (Google Colab) -----------------------------------------------------------------
REPO_URL = "https://github.com/davideCabitz/DA3_LAB_Advanced_CV.git"   # push your branch first
BRANCH = "main"
import os, subprocess
os.environ["GIT_TERMINAL_PROMPT"] = "0"   # fail fast instead of waiting for a password
os.chdir("/content")
url = REPO_URL
try:  # private repo: left bar > key icon (Secrets) > add GITHUB_TOKEN, switch on "Notebook access"
    from google.colab import userdata
    tok = userdata.get("GITHUB_TOKEN")
    if tok:
        url = REPO_URL.replace("https://", f"https://{tok}@")
except Exception:
    print("no GITHUB_TOKEN secret: cloning without a token (works only for a public repo)")
if not os.path.exists("DA3_LAB_Advanced_CV"):
    subprocess.run(["git", "clone", "--depth", "1", "-b", BRANCH, url, "DA3_LAB_Advanced_CV"], check=True)
else:
    subprocess.run(["git", "-C", "DA3_LAB_Advanced_CV", "pull", "--ff-only"], check=True)
os.chdir("/content/DA3_LAB_Advanced_CV")
!pip install -q -r requirements.txt && pip install -q -e . --no-deps
!git log -1 --format="commit %H  %cd"'''

COLAB_OPEN3D = r'''# Open3D (TSDF meshing) + self-test: if TSDF fusion is broken here, infer.py uses a simpler mesher.
# 0.19.0 is the version whose legacy TSDF works (0.20.0 returns empty meshes); it exists up to Python 3.12.
import sys
if sys.version_info[:2] <= (3, 12):
    !pip install -q "open3d==0.19.0"
else:
    !pip install -q "open3d>=0.19.0"
!python scripts/check_open3d.py --out /content/open3d_check.json'''

COLAB_OFFICIAL = f'''# --- official DA3 repo (benchmark harness), pinned commit ---------------------------------------
import os, subprocess
if not os.path.exists("/content/Depth-Anything-3"):
    subprocess.run(["git", "clone", "https://github.com/ByteDance-Seed/Depth-Anything-3.git",
                    "/content/Depth-Anything-3"], check=True)
subprocess.run(["git", "-C", "/content/Depth-Anything-3", "checkout", "{OFFICIAL_COMMIT}"], check=True)
OFFICIAL_SRC = "/content/Depth-Anything-3/src"
!pip install -q -r requirements-eval.txt
# Open3D: requirements-eval installs the newest one; 0.20.0's legacy TSDF returns empty meshes, so use the
# verified 0.19.0 where it exists (Python <= 3.12)
import sys
if sys.version_info[:2] <= (3, 12):
    !pip install -q "open3d==0.19.0"
# Open3D self-test: does TSDF fusion (depth maps -> mesh) work in this environment?
!python scripts/check_open3d.py --out /content/open3d_check.json'''

RECON_CHECK = '''import json
chk = json.load(open("__PATH__"))
RECON = bool(chk["legacy_tsdf_ok"])   # reconstruction scores (F1 / Chamfer) need a working Open3D TSDF
if RECON:
    print("Open3D TSDF OK:", chk["open3d"], "-> reconstruction scores (F1 / Chamfer) included")
else:
    print("Open3D", chk["open3d"], "on Python", chk["python"], "has a broken TSDF fusion (known Open3D 0.20 bug, "
          "github.com/isl-org/Open3D/issues/7592; the working 0.19.0 only exists up to Python 3.12).")
    print("This run SKIPS the reconstruction scores (F1 / Chamfer). Pose accuracy (AUC), failure detection "
          "and depth uncertainty are not affected.")
MODES = "pose recon_unposed" if RECON else "pose"
RECON_VARIANTS = "" if RECON else "--recon-variants"   # an empty list = pose-only harness replays'''

SCORING_ENV = r'''# --- reconstruction scores: Python 3.12 side environment (only when the Open3D above is broken) --------
# Kaggle / Colab run Python 3.13, whose only Open3D (0.20.0) has a broken TSDF fusion (isl-org/Open3D#7592),
# and the working 0.19.0 needs Python <= 3.12. The scoring (CPU only: TSDF fusion, F1 / Chamfer, pose AUC)
# then runs in a small Python 3.12 environment; DA3 itself still runs on the GPU in this notebook's Python.
import json, os
PY312 = "/tmp/py312/bin/python"
SPLIT = False   # True = model in this Python (--infer-only), scores in PY312 (--eval-only)
if not RECON:
    !pip install -q uv
    !uv python install 3.12
    if not os.path.exists(PY312):
        !uv venv /tmp/py312 --python 3.12
    !uv pip install -q --python {PY312} torch torchvision --index-url https://download.pytorch.org/whl/cpu
    !uv pip install -q --python {PY312} numpy scipy matplotlib "open3d==0.19.0" "evo==1.38.1" addict scikit-learn tqdm omegaconf PyYAML trimesh plyfile einops safetensors huggingface_hub opencv-python-headless pillow imageio "moviepy<2"
    !uv pip install -q --python {PY312} --no-deps -e .
    !{PY312} scripts/check_open3d.py --out /tmp/open3d_check_py312.json
    try:
        SPLIT = bool(json.load(open("/tmp/open3d_check_py312.json"))["legacy_tsdf_ok"])
    except Exception as e:
        print("Python 3.12 scoring environment not usable:", repr(e))
    if SPLIT:
        MODES, RECON_VARIANTS = "__FULL_MODES__", ""
        print("OK: the reconstruction scores (F1 / Chamfer) are computed with Python 3.12 + Open3D 0.19.0.")
    else:
        print("The Python 3.12 scoring environment does not work either: this run stays POSE ONLY. "
              "Send the output of this cell.")
SCORER = PY312 if SPLIT else "python"   # the Python that scores (and runs the analyses)'''

_GPU_SMOKE = '''    !nvidia-smi -L
    _x = torch.randn(1, 4, 64, 32, device="cuda", dtype=torch.float16)   # fails here at once if this torch build
    torch.nn.functional.scaled_dot_product_attention(_x, _x, _x)         # does not support the GPU (not after the downloads)
    print("GPU OK:", torch.cuda.get_device_name(0), "| compute capability", torch.cuda.get_device_capability(0))'''

COLAB_GPU = '''import torch
if torch.cuda.is_available():
''' + _GPU_SMOKE + '''
else:
    print("No GPU in this runtime. Fine for analysis-only sessions (CPU work); "
          "for running the model choose a GPU: Runtime > Change runtime type.")'''

COLAB_GPU_REQUIRED = '''import torch
assert torch.cuda.is_available(), "No GPU: Runtime > Change runtime type > T4 (or L4, A100, G4) GPU, then run all again."
if True:
''' + _GPU_SMOKE

# per-notebook metadata (Colab: open with a T4 GPU runtime)
_COLAB_T4 = {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []}}
METADATA = {"04_demo_export_colab": _COLAB_T4, "05_self_audit_colab": _COLAB_T4, "07_lora_colab": _COLAB_T4}


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}




# ----------------------------------------------------------------------------- 07_lora (Kaggle + Colab)
# One set of step cells for both platforms. Every part is resumable: it is skipped when its result
# exists (a complete JSON, or a marker written only after the commands exited with code 0).
# Platform cells define the paths, the inputs, save_checkpoint() / free_* (Colab: rsync to Drive;
# Kaggle: no-ops, the version output is the checkpoint) and the restore (Colab: Drive and/or
# RESUME_FROM; Kaggle: RESUME_FROM = an attached earlier version).

_LORA_INTRO_PARTS = """| Part | What | Needs | Time (T4, DA3-Small) |
|---|---|---|---|
| A · platform check | unit tests; with the **released** weights on the GPU: LoRA off = bit-identical, B = 0 = bit-identical; measured memory / time of one training step | nothing | ~10 min |
| B · KITTI conversion | raw drives -> canonical format, LiDAR depth (evaluation only), pre-registered drive split (Eigen-test leakage guard); only the drives of the split are converted | KITTI raw | ~1-5 min / drive |
| C · go/no-go | released DA3 unposed vs conditioned on the OXTS poses on the validation drives: **GO if the posed depth is ≥ 5% better** | B | ~10 min |
| D · fountain reference | released-model reconstruction of the fountain photos ("step 0") | photos | ~5 min |
| E · training | LoRA arms `e3`, `pose_only`, `own_output` × seeds, one complete seed after the other (2000 steps each, adapters + snapshots every 500 steps) | B, C = GO | ~1 h / run (part A prints the measured s/step) |
| F · KITTI test | released + every adapter on the held-out test drives, identical clips | E | ~15 min |
| G · Sec. 6 no-regression | released + E3 adapters on HiRoom, 7Scenes, DTU-64 (pose + reconstruction), the paper's protocol | E | 2-4 h / run: split `SEC6_RUNS` over sessions or platforms |
| H · fountain comparison | every final adapter and the snapshots of `SNAPSHOT_RUN` on the same photos: differences, side-by-side video, aligned PLYs | D, E | ~5 min / model |
| I · analysis | the pre-registered tests (docs/LORA_ANALYSIS_PLAN.md, plan v2) -> `analysis/summary.md` + result records | F (+ G) | 1 min |

**Inputs.** KITTI raw: register at cvlibs.net (KITTI → Raw Data) and accept the terms; with
`KITTI_RAW = "download"` part B then fetches only the ~25 drives of the pre-registered split from the
KITTI servers (image_02, oxts, velodyne only; no manual download). Public Kaggle "KITTI" sets checked on
2026-11-25 lack the poses (oxts) and are not usable. Plus the fountain photos.

**Sessions (suggested, 4-day plan).** 1: A-F, H, I.
2: G with `SEC6_RUNS = ["released"]` on one platform and `["e3_s0", "e3_s1"]` on the other, both resuming
from session 1's output; then H and I. Records of different sessions combine (same protocol)."""

_LORA_COMMON_DEFS = r'''# --- shared helpers (resumable parts) -----------------------------------------------------------
import glob, json, os, time, urllib.request, zipfile
import torch
_exit_code = None   # set by every "!" command (IPython); 0 = success
os.makedirs(f"{OUT}/.done", exist_ok=True)
os.makedirs(RESULTS, exist_ok=True)
def is_done(path):
    """A finished step leaves a complete JSON file (a truncated copy does not count)."""
    try:
        json.load(open(path)); return True
    except Exception:
        return False
def done(step):
    return os.path.exists(f"{OUT}/.done/{step}")
def mark_done(step):
    open(f"{OUT}/.done/{step}", "w").close()
def run_dir(name):            # "e3_s0" -> runs/<preset>_e3_s0
    return f"{OUT}/runs/{PRESET}_{name}"
def adapter_path(name):
    return f"{run_dir(name)}/adapter.pt"
def trained():
    return [f"{a}_s{s}" for s in SEEDS for a in ARMS if is_done(f"{run_dir(f'{a}_s{s}')}/train_summary.json")]
def prepare_raw(src):
    """KITTI input -> folder with unpacked drives. Zips under `src` are extracted once to RAW_TMP."""
    zips = sorted(glob.glob(f"{src}/**/*.zip", recursive=True))
    if not zips:
        return src
    os.makedirs(RAW_TMP, exist_ok=True)
    for z in zips:
        mark = f"{RAW_TMP}/.unzipped_{os.path.basename(z)}"
        if not os.path.exists(mark):
            print("unpacking", os.path.basename(z), flush=True)
            zipfile.ZipFile(z).extractall(RAW_TMP)
            open(mark, "w").close()
    return RAW_TMP
def log_deviation(text):
    with open(f"{OUT}/deviations.txt", "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M ") + text + "\n")
    print("[deviation logged]", text)
GPU_MSG = "This part runs the model and needs a GPU (see the first cell)."
KITTI_TEST = f"{OUT}/kitti_test_{PRESET}.json"
GONOGO = f"{OUT}/gonogo_{PRESET}.json"
SEC6_TAG = lambda name: f"lora_sec6_{PRESET}_{name}_{'-'.join(SEC6_DATASETS)}"
SEC6_REC = lambda name: f"{RESULTS}/{'baseline' if name == 'released' else 'lora'}/{SEC6_TAG(name)}.json"
print("A check:", "DONE" if done("check") else "to do", "| B KITTI:", "DONE" if done("kitti") else "to do",
      "| C go/no-go:", "DONE" if is_done(GONOGO) else "to do", "| D fountain:", "DONE" if done(f"fountain_{PRESET}") else "to do")
print("E trained:", trained() or "none", "| F KITTI test:", "DONE" if is_done(KITTI_TEST) else "to do",
      "| G Sec. 6 done:", [n for n in ["released"] + [f"e3_s{s}" for s in SEEDS] if is_done(SEC6_REC(n))] or "none")'''

_LORA_A = r'''if RUN["check"]:
    if done("check"):
        print("[checkpoint] part A already complete, skipped")
    else:
        assert torch.cuda.is_available(), GPU_MSG
        !python -m pytest -q tests/test_lora.py tests/test_kitti.py tests/test_lora_train.py tests/test_lora_stats.py 2>&1 | tail -n 3
        !python scripts/lora_check.py --presets {PRESET} --out {OUT}/lora_check.json
        if _exit_code == 0 and is_done(f"{OUT}/lora_check.json"):
            mark_done("check")
        save_checkpoint()
    if is_done(f"{OUT}/lora_check.json"):
        chk = json.load(open(f"{OUT}/lora_check.json"))
        for p, r in chk["bit"].items():
            print(p, "| deterministic repeat:", r["deterministic"], "| LoRA off / B=0 bit-identical:", r["pass"],
                  "| trainable LoRA params:", r["lora_params"])
        for k, r in chk["probe"].items():
            print(f"{k:28s}", f"peak {r['peak_gb']:.2f} GB, {r['s_per_step']:.2f} s/step" if r["ok"] else "OUT OF MEMORY")'''

_LORA_B = r'''KITTI_OK = is_done(f"{CANON}/split.json") and done("kitti")
if RUN["kitti"] and KITTI_RAW:
    if KITTI_OK:
        print("[checkpoint] part B already complete, skipped")
    else:
        os.makedirs(f"{OUT}/kitti", exist_ok=True)
        urllib.request.urlretrieve(EIGEN_URL, f"{OUT}/kitti_eigen_test_files.txt")
        SPLIT_FROM = ""
        if KITTI_RAW == "download":   # official KITTI servers (register at cvlibs.net and accept the terms first)
            urllib.request.urlretrieve(EIGEN_TRAIN_URL, f"{OUT}/kitti_eigen_train_files.txt")
            os.makedirs(RAW_TMP, exist_ok=True)
            if os.path.exists(f"{OUT}/kitti/planned_split.json"):   # keep the split of an earlier session
                !cp -n {OUT}/kitti/planned_split.json {RAW_TMP}/planned_split.json
            !python scripts/download_kitti.py --out {RAW_TMP} --eigen-test-list {OUT}/kitti_eigen_test_files.txt                 --eigen-train-list {OUT}/kitti_eigen_train_files.txt
            !cp {RAW_TMP}/planned_split.json {OUT}/kitti/planned_split.json
            RAW, SPLIT_FROM = RAW_TMP, f"--split-from {RAW_TMP}/planned_split.json"
        else:
            RAW = prepare_raw(KITTI_RAW)
        !python scripts/prepare_kitti.py --raw "{RAW}" --out {CANON} --eigen-test-list {OUT}/kitti_eigen_test_files.txt --skip-existing {SPLIT_FROM}
        if _exit_code == 0 and is_done(f"{CANON}/split.json"):
            os.makedirs(f"{OUT}/kitti", exist_ok=True)
            !cp {CANON}/split.json {OUT}/kitti/split.json
            mark_done("kitti")
        save_checkpoint()
    KITTI_OK = is_done(f"{CANON}/split.json")
if KITTI_OK:
    split = json.load(open(f"{CANON}/split.json"))
    print("train:", split["train"], "\nval (go/no-go):", split["val"], "\ntest (held out):", split["test"])
elif RUN["kitti"]:
    print("no converted KITTI drives: set KITTI_RAW (parts B, C, E, F need them)")'''

_LORA_C_MD = """### C · Go/no-go: does the pose-conditioned DA3 (E3's teacher) give better depth than the unposed one?
Validation drives only. 8 frames (every 3rd), 10 clips per drive, 1.8:1 centre crop at 504x280,
depth vs LiDAR with one median scale per clip, cameras from the camera head. **GO if posed / unposed
AbsRel ≤ 0.95** (report §4.4). If only ATE / RPE improve, E3 reduces to pose-supervised fine-tuning."""

_LORA_C = r'''if RUN["gonogo"] and KITTI_OK:
    if is_done(GONOGO):
        print("[checkpoint] part C already complete, skipped")
    else:
        assert torch.cuda.is_available(), GPU_MSG
        !python scripts/kitti_eval.py --root {CANON} --drives val --arms released posed --preset {PRESET} --out {GONOGO}
        save_checkpoint()
if is_done(GONOGO):
    from IPython.display import Markdown, display
    display(Markdown(open(GONOGO.replace(".json", ".md")).read()))'''

_LORA_D_MD = """### D · Fountain: reference reconstruction with the released weights
Every adapter and training snapshot is later run on the same photos, order and resolution (part H).
No ground truth: it shows how the reconstruction *changes*, never whether it is better."""

_LORA_D = r'''FREF = f"{OUT}/fountain/released_{PRESET}"
if RUN["fountain"] and FOUNTAIN:
    if done(f"fountain_{PRESET}"):
        print("[checkpoint] part D already complete, skipped")
    else:
        assert torch.cuda.is_available(), GPU_MSG
        !python scripts/infer.py --images "{FOUNTAIN}" --out {FREF} --weights official:{PRESET} --mesh {MESH}
        if _exit_code == 0:
            !python scripts/render_preview.py {FREF}
            mark_done(f"fountain_{PRESET}")
        save_checkpoint()
if done(f"fountain_{PRESET}"):
    from IPython.display import Image, display
    for f in ("preview.png", "preview_3d.png"):
        if os.path.exists(f"{FREF}/{f}"):
            display(Image(f"{FREF}/{f}", width=1000))'''

_LORA_E_MD = """### E · Training (LoRA on blocks 4-11, recipe frozen in `configs/lora_analysis.yaml`)
Arms × seeds, one complete seed after the other, so a cut session still leaves whole seeds. The cache
(teacher + frozen outputs of the training clips) is built once and shared. Each run saves an
adapter-only file, snapshots every 500 steps and a resumable checkpoint; finished runs are skipped.
Pre-registered: E3 is trained only after a **GO** (or with `IGNORE_GONOGO = True`, which is logged as a
deviation in `deviations.txt`)."""

_LORA_E = r'''TRAIN_OK = False
if RUN["train"] and KITTI_OK:
    gate = json.load(open(GONOGO))["summary"]["gate"]["decision"] if is_done(GONOGO) else None
    if gate == "GO":
        TRAIN_OK = True
    elif IGNORE_GONOGO:
        TRAIN_OK = True
        if not done("deviation_gonogo"):
            log_deviation(f"training run although the go/no-go was {gate or 'not run'} (IGNORE_GONOGO=True)")
            mark_done("deviation_gonogo")
    else:
        print(f"go/no-go = {gate or 'not run'}: training skipped, as pre-registered "
              "(IGNORE_GONOGO = True trains anyway and logs a deviation)")
if TRAIN_OK:
    for seed in SEEDS:
        for arm in ARMS:
            name = f"{arm}_s{seed}"
            if is_done(f"{run_dir(name)}/train_summary.json"):
                print(f"[checkpoint] {name}: trained, skipped"); continue
            budget = session_hours_left()
            if budget < 0.25:
                print(f"session time almost used up ({budget:.2f} h left): stopping before {name}; "
                      "save the version and resume (RESUME_FROM)"); break
            assert torch.cuda.is_available(), GPU_MSG
            # no format spec inside {} on a ! line: IPython evals "budget:.2f" as code, fails, and then
            # leaves the WHOLE command unexpanded (train_lora.py got the literal '{arm}')
            budget_h = f"{budget:.2f}"
            !python scripts/train_lora.py --root {CANON} --arm {arm} --seed {seed} --preset {PRESET} \
                --cache {CACHE} --out {OUT}/runs --resume --time-budget-h {budget_h}
            if _exit_code != 0:
                raise RuntimeError(f"train_lora.py failed for {name} (exit {_exit_code}): see the output above")
            save_checkpoint()
        else:
            continue
        break
print("trained:", trained())'''

_LORA_F_MD = """### F · Held-out KITTI test drives: released vs every trained adapter (identical clips)
The test drives are evaluated once per adapter set; the result feeds the pre-registered H1 / S1-S5."""

_LORA_F = r'''if RUN["kitti_test"] and KITTI_OK:
    names = trained()
    have = set(json.load(open(KITTI_TEST))["adapters"]) if is_done(KITTI_TEST) else None
    if not split["test"]:
        print("no Eigen test drive converted: add Eigen test drives to the KITTI input")
    elif not names:
        print("no trained adapter yet (part E)")
    elif have is not None and have >= set(names):
        print("[checkpoint] part F already complete for", sorted(have), "- skipped")
    else:
        assert torch.cuda.is_available(), GPU_MSG
        ads = " ".join(f"{n}={adapter_path(n)}" for n in names)
        !python scripts/kitti_eval.py --root {CANON} --drives test --arms released --adapters {ads} --preset {PRESET} --out {KITTI_TEST}
        save_checkpoint()
        free_kitti_checkpoint()
if is_done(KITTI_TEST):
    from IPython.display import Markdown, display
    display(Markdown(open(KITTI_TEST.replace(".json", ".md")).read()))'''

_LORA_G_MD = """### G · Sec. 6 no-regression: released vs E3 adapters, the paper's protocol (released harness)
HiRoom, 7Scenes, DTU-64; pose AUC + TSDF reconstruction (Python 3.12 side environment when this
Open3D's TSDF is broken). `SEC6_RUNS` chooses the runs of this session (e.g. `["released"]` here and
`["e3_s0", "e3_s1"]` on the other platform); finished runs are skipped, records combine."""

_LORA_G = r'''if RUN["sec6"]:
    from huggingface_hub import hf_hub_download
    import psutil
    FUSION_WORKERS = max(1, min(os.cpu_count() or 1, int(psutil.virtual_memory().total / 2**30 // 6), 8))
    os.makedirs(BENCH, exist_ok=True)
    for d in SEC6_DATASETS:
        if not os.path.exists(f"{BENCH}/{d}"):
            z = hf_hub_download("depth-anything/DA3-BENCH", f"{d}.zip", repo_type="dataset", local_dir=f"{BENCH}_zips")
            zipfile.ZipFile(z).extractall(BENCH); os.remove(z)
    DS6 = " ".join(SEC6_DATASETS)
    for name in SEC6_RUNS:
        t, rec = SEC6_TAG(name), SEC6_REC(name)
        if is_done(rec):
            print(f"[checkpoint] {name}: Sec. 6 record exists, skipped"); continue
        if name != "released" and not os.path.exists(adapter_path(name)):
            print(f"{name}: no adapter (train it in part E or resume from that output)"); continue
        enh, var = ("baseline", "head") if name == "released" else ("lora", name)
        ad = "" if name == "released" else f"--adapter {adapter_path(name)} --baseline-tag {SEC6_TAG('released')}"
        common = (f"--official-src {OFFICIAL_SRC} --bench-root {BENCH} --work-root {WORK} --weights official:{PRESET} "
                  f"--datasets {DS6} --modes {MODES} --tag {t} {ad}")
        if SPLIT:   # model here (GPU), scores in the Python 3.12 environment (CPU)
            if not os.path.exists(f"{WORK}/.done_infer_{t}"):
                assert torch.cuda.is_available(), GPU_MSG
                !python scripts/eval_bench.py {common} --infer-only --skip-existing
                if _exit_code == 0:
                    open(f"{WORK}/.done_infer_{t}", "w").close()
                save_checkpoint()
            !{PY312} scripts/eval_bench.py {common} --eval-only --enhancement {enh} --variant {var} \
                --results-root {RESULTS} --fusion-workers {FUSION_WORKERS}
        else:
            assert torch.cuda.is_available(), GPU_MSG
            !python scripts/eval_bench.py {common} --enhancement {enh} --variant {var} --results-root {RESULTS} \
                --fusion-workers {FUSION_WORKERS} --skip-existing
        save_checkpoint()
        if is_done(rec):
            free_work(t)
            print(f"{name}: done ->", rec)'''

_LORA_H_MD = """### H · Fountain: every adapter and the training snapshots on the same photos
Differences to the released reconstruction (depth, cameras, Chamfer / F1 between the clouds), a
side-by-side orbit video with one camera path and aligned PLYs for Blender (`compare_*/aligned/`).
Snapshot `step_00000` has B = 0, so it must equal the released model (a visible sanity check)."""

_LORA_H = r'''if RUN["fountain_arms"] and FOUNTAIN and done(f"fountain_{PRESET}"):
    models = {n: adapter_path(n) for n in trained()}
    snaps = {f"{SNAPSHOT_RUN}_{os.path.basename(p)[:-3]}": p
             for p in sorted(glob.glob(f"{run_dir(SNAPSHOT_RUN)}/snapshots/step_*.pt"))}
    for name, path in {**models, **snaps}.items():
        fo = f"{OUT}/fountain/{name}"
        if done(f"fountain_{PRESET}_{name}"):
            continue
        assert torch.cuda.is_available(), GPU_MSG
        !python scripts/infer.py --images "{FOUNTAIN}" --out {fo} --weights official:{PRESET} --adapter {path} --mesh {MESH} > /dev/null
        if _exit_code == 0:
            mark_done(f"fountain_{PRESET}_{name}")
        save_checkpoint()
    from IPython.display import Markdown, display
    for label, group in (("final", models), ("snapshots", snaps)):
        tests = " ".join(f"{n}={OUT}/fountain/{n}" for n in group if done(f"fountain_{PRESET}_{n}"))
        if tests:
            !python scripts/compare_reconstructions.py --ref {FREF} --test {tests} --out {OUT}/fountain/compare_{label} > /dev/null
            display(Markdown(f"**{label}**\n\n" + open(f"{OUT}/fountain/compare_{label}/compare.md").read()))
            print("video:", f"{OUT}/fountain/compare_{label}/side_by_side.mp4")
    save_checkpoint()
elif RUN["fountain_arms"]:
    print("part H needs FOUNTAIN and the reference of part D")'''

_LORA_I = r'''if RUN["analysis"] and is_done(KITTI_TEST):
    rel = SEC6_REC("released")
    e3 = " ".join(SEC6_REC(f"e3_s{s}") for s in SEEDS if is_done(SEC6_REC(f"e3_s{s}")))
    sec6 = (f"--sec6-released {rel} --sec6-e3 {e3}") if is_done(rel) and e3 else ""
    !python scripts/lora_analysis.py --kitti {KITTI_TEST} {sec6} --out {OUT}/analysis --results-root {RESULTS}
    save_checkpoint()
    from IPython.display import Markdown, display
    if os.path.exists(f"{OUT}/analysis/summary.md"):
        display(Markdown(open(f"{OUT}/analysis/summary.md").read()))
elif RUN["analysis"]:
    print("part I needs the KITTI test evaluation (part F)")'''

_LORA_MESH = r'''# Open3D (TSDF meshing of the fountain) + self-test; without a working TSDF the fountain uses depth-grid meshing
import sys, json
if sys.version_info[:2] <= (3, 12):
    !pip install -q "open3d==0.19.0"
else:
    !pip install -q "open3d>=0.19.0"
!python scripts/check_open3d.py --out __ROOT__/open3d_check.json
try:
    MESH = "tsdf" if json.load(open("__ROOT__/open3d_check.json"))["legacy_tsdf_ok"] else "depth"
except Exception:
    MESH = "depth"
print("fountain mesh:", MESH)'''

_LORA_RUNS_CONFIG = r'''
ARMS = ["e3", "pose_only", "own_output"]   # plan v2 arms (same data, steps, seeds)
SEEDS = [0, 1]                              # plan v2: 2 seeds
SEC6_DATASETS = ["hiroom", "7scenes", "dtu64"]
SEC6_RUNS = ["released", "e3_s0", "e3_s1"]  # runs of THIS session for part G (split them over sessions if needed)
SNAPSHOT_RUN = "e3_s0"                      # its snapshots (every 500 steps) are reconstructed in part H
IGNORE_GONOGO = False                       # True = train even without a GO (logged as a deviation)
RUN = {"check": True, "kitti": True, "gonogo": True, "fountain": True, "train": True,
       "kitti_test": True, "sec6": False, "fountain_arms": True, "analysis": True}
EIGEN_URL = "https://raw.githubusercontent.com/nianticlabs/monodepth2/master/splits/eigen/test_files.txt"
EIGEN_TRAIN_URL = "https://raw.githubusercontent.com/nianticlabs/monodepth2/master/splits/eigen_full/train_files.txt"'''

_LORA_COLAB_CONFIG = r'''PRESET = "da3-small"     # primary model of the pre-registered plan
KITTI_RAW = "download"   # "download" = fetch the needed drives from KITTI (account + terms first); or a folder
                         # on Drive with KITTI zips / unpacked drives; "" = skip B, C, E, F
FOUNTAIN = "/content/drive/MyDrive/DA3/fountain"     # the fountain photos; "" = skip D, H
RESUME_FROM = ""         # optional: an earlier lora output copied to Drive (e.g. a Kaggle session's "lora" folder)
''' + _LORA_RUNS_CONFIG + r'''
DRIVE_DIR = "/content/drive/MyDrive/DA3/lora_colab"  # results + checkpoints; "" = no Drive (a disconnect loses everything)
CHECKPOINT = True        # save the progress to Drive; after a disconnect just "Run all" again and it continues
SAVE_EVERY_MIN = 5       # background save interval (also saved after every part)
FREE_CHECKPOINT_WHEN_DONE = True   # remove converted drives / harness exports from Drive once their results exist
SESSION_H = 0            # 0 = no session limit (Colab); training runs are resumable anyway
OUT = "/content/lora"
RESULTS = f"{OUT}/results"                 # standard result records (copy into experiments/results/)
CANON = "/content/canonical/kitti"         # converted drives
RAW_TMP = "/content/kitti_raw"             # unpacked KITTI zips
CACHE = "/content/lora_cache"              # teacher / frozen outputs of the training clips (rebuilt if lost)
BENCH = "/content/da3bench"
WORK = "/content/eval_lora"                # harness exports of part G
import os, shutil, subprocess, threading, time
T_START = time.time()
def session_hours_left():
    return 1e3 if not SESSION_H else SESSION_H - (time.time() - T_START) / 3600 - 0.5
os.makedirs(OUT, exist_ok=True)
if DRIVE_DIR or "/content/drive" in KITTI_RAW + FOUNTAIN + RESUME_FROM:
    from google.colab import drive
    drive.mount("/content/drive")
if DRIVE_DIR:
    os.makedirs(DRIVE_DIR, exist_ok=True)
for name, path in (("KITTI_RAW", KITTI_RAW), ("FOUNTAIN", FOUNTAIN), ("RESUME_FROM", RESUME_FROM)):
    if path and path != "download" and not os.path.exists(path):
        print(f"{name} = {path} does not exist: ignored")
KITTI_RAW = KITTI_RAW if KITTI_RAW == "download" or (KITTI_RAW and os.path.exists(KITTI_RAW)) else ""
FOUNTAIN = FOUNTAIN if FOUNTAIN and os.path.exists(FOUNTAIN) else ""
if shutil.which("rsync") is None:
    !apt-get -qq install -y rsync > /dev/null
CKPT_OUT, CKPT_CANON, CKPT_WORK = f"{DRIVE_DIR}/lora", f"{DRIVE_DIR}/kitti_canonical", f"{DRIVE_DIR}/eval_lora"
CKPT_ON = bool(DRIVE_DIR and CHECKPOINT)
_ckpt_lock = threading.Lock()

def _rsync(src, dst, *opts):
    os.makedirs(dst, exist_ok=True)
    r = subprocess.run(["rsync", "-r", *opts, f"{src}/", f"{dst}/"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if r.returncode not in (0, 24):   # 24 = a file vanished while copying (normal while scripts run)
        print(f"[checkpoint] rsync {src} -> {dst}: exit {r.returncode}: {r.stderr[-300:]}")

def save_checkpoint():
    """Copy what changed to Drive: results / runs / fountain (without the big ray maps), the converted
    KITTI drives until the test evaluation is done, and the harness exports of part G."""
    if not CKPT_ON:
        return
    with _ckpt_lock:
        if os.path.exists(OUT):
            _rsync(OUT, CKPT_OUT, "--checksum", "--exclude=ray/*.npy", "--exclude=*.tmp")
        if os.path.exists(CANON) and not os.path.exists(f"{OUT}/.done/kitti_freed"):
            _rsync(CANON, CKPT_CANON, "--size-only")
        if os.path.exists(WORK):
            _rsync(WORK, CKPT_WORK, "--size-only", "--exclude=benchmark_dataset", "--exclude=*__*", "--exclude=*.partial.npz")

def free_kitti_checkpoint():
    """After the KITTI test evaluation the converted drives are not needed on Drive any more."""
    if CKPT_ON and FREE_CHECKPOINT_WHEN_DONE and os.path.exists(KITTI_TEST):
        with _ckpt_lock:
            shutil.rmtree(CKPT_CANON, ignore_errors=True)
            open(f"{OUT}/.done/kitti_freed", "w").close()
        print("[checkpoint] KITTI test done: converted drives removed from Drive (results kept)")

def free_work(tag):
    """A finished Sec. 6 run: its harness exports are not needed any more (the record is saved)."""
    if FREE_CHECKPOINT_WHEN_DONE:
        with _ckpt_lock:
            for root in ((CKPT_WORK, WORK) if CKPT_ON else (WORK,)):
                shutil.rmtree(f"{root}/workspace/evaluation/{tag}", ignore_errors=True)

def _autosave():
    while True:
        time.sleep(SAVE_EVERY_MIN * 60)
        try:
            save_checkpoint()
        except Exception as e:
            print("[checkpoint] save failed:", e)

# restore: never overwrites files of this session, only brings back what is missing
for src, dst in (((CKPT_OUT, OUT), (CKPT_CANON, CANON), (CKPT_WORK, WORK)) if CKPT_ON else ()) + \
                (((RESUME_FROM, OUT),) if RESUME_FROM else ()):
    if os.path.exists(src):
        _rsync(src, dst, "--ignore-existing")
if CKPT_ON and not globals().get("_AUTOSAVE_STARTED"):
    threading.Thread(target=_autosave, daemon=True).start()
    _AUTOSAVE_STARTED = True
print("checkpoints:", f"on, every {SAVE_EVERY_MIN} min -> {DRIVE_DIR}" if CKPT_ON else "OFF (nothing survives a disconnect)")'''

_LORA_KAGGLE_CONFIG = r'''PRESET = "da3-small"     # primary model of the pre-registered plan
KITTI_RAW = "download"   # "download" = fetch the needed drives from KITTI (account + terms first; Internet on);
                         # or Copy path of attached KITTI zips / unpacked raw drives; "" = skip B, C, E, F
FOUNTAIN = ""            # folder with the fountain photos (Copy path); "" = skip D, H
RESUME_FROM = ""         # output of an earlier session of this notebook, e.g. "/kaggle/input/<name>/lora"
''' + _LORA_RUNS_CONFIG + r'''
SESSION_H = 11.5         # Kaggle stops a session at 12 h: training stops cleanly (resumable) before that
OUT = "/kaggle/working/lora"
RESULTS = f"{OUT}/results"                 # standard result records (copy into experiments/results/)
CANON = "/tmp/canonical/kitti"             # converted drives (not saved: redone after a resume)
RAW_TMP = "/tmp/kitti_raw"                 # unpacked KITTI zips, if the input holds zips
CACHE = "/tmp/lora_cache"                  # teacher / frozen outputs of the training clips (rebuilt if lost)
BENCH = "/tmp/da3bench"
WORK = "/tmp/eval_lora"                    # harness exports of part G
import os, shutil, time
T_START = time.time()
def session_hours_left():
    return SESSION_H - (time.time() - T_START) / 3600 - 1.0   # 1 h kept for parts F-I and saving
os.makedirs(OUT, exist_ok=True)
if RESUME_FROM:
    !cp -rn {RESUME_FROM}/. {OUT}/ && ls {OUT}
def save_checkpoint():      # Kaggle: the saved version output is the checkpoint
    pass
def free_kitti_checkpoint():
    pass
def free_work(tag):
    shutil.rmtree(f"{WORK}/workspace/evaluation/{tag}", ignore_errors=True)
for name, path in (("KITTI_RAW", KITTI_RAW), ("FOUNTAIN", FOUNTAIN)):
    if not path:
        print(f"{name} is empty: its parts are skipped")'''


def _only_if_sec6(text: str) -> str:
    """Wrap a setup cell so it runs only when part G is switched on (it needs the harness + scoring)."""
    return 'if RUN["sec6"]:\n' + "\n".join(("    " + l) if l.strip() else l for l in text.splitlines())


def lora_notebook(colab: bool) -> list:
    root = "/content" if colab else "/kaggle/working"
    if colab:
        intro = md(f"""# 07 (Colab) · Enhancement 3: LoRA (E3), from the go/no-go to the pre-registered analysis
Same as `07_lora` (same scripts, same results), for **Google Colab**. Plan: `docs/LORA.md`; statistics
pre-registered in `docs/LORA_ANALYSIS_PLAN.md` (plan v2); how to run: `docs/ENHANCEMENTS_RUNBOOK.md` §3b.

{_LORA_INTRO_PARTS}

**Before running**
1. KITTI and the fountain photos on Google Drive (`KITTI_RAW`, `FOUNTAIN`). A KITTI mirror that lives on
   Kaggle is easier to use from `07_lora` on Kaggle; this notebook can then continue from that output
   (copy its `lora` folder to Drive and set `RESUME_FROM`), e.g. for part G.
2. **Runtime → Change runtime type**: T4 → L4 → A100 → G4 (more CPU cores also speed up part G's scoring).
3. Private repo only: **key icon (Secrets)** → `GITHUB_TOKEN`, **Notebook access** on.
4. Choose the parts in `RUN` (part G is off by default), then **Runtime → Run all** and allow Drive.

**Checkpoints (on by default).** Colab deletes `/content` when the connection is lost: results, runs
(adapters, snapshots, resumable training checkpoints), fountain outputs, converted drives and part G's
harness exports are saved to Drive (`DRIVE_DIR`) every few minutes and after every part.
- **After a disconnect:** reconnect, change nothing, **Runtime → Run all**: finished parts, runs and
  scenes are skipped; an interrupted training run continues from its last checkpoint (every 100 steps).
- Converted drives and harness exports are removed from Drive once their results exist
  (`FREE_CHECKPOINT_WHEN_DONE`).
- Keep this tab open and the computer awake. **Compute units:** when done, **Runtime → Disconnect and delete runtime**.""")
        platform = [code(COLAB_GPU), code(COLAB_SETUP), code(_LORA_MESH.replace("__ROOT__", root))]
        config = _LORA_COLAB_CONFIG
        sec6_setup = [code(_only_if_sec6(COLAB_OFFICIAL)),
                      code(_only_if_sec6(RECON_CHECK.replace("__PATH__", "/content/open3d_check.json"))),
                      code(_only_if_sec6(SCORING_ENV.replace("__FULL_MODES__", "pose recon_unposed")))]
        save_md = md("### Save: `lora_results.zip` goes to Drive. Copy `lora/results/*` into the repo's `experiments/results/` and commit")
        save = code(r'''save_checkpoint()
!cd /content && rm -f lora_results.zip && zip -qr lora_results.zip lora -x "lora/.done/*" "lora/fountain/*/ray/*" "lora/runs/*/ckpt/*" && ls -la lora_results.zip
if DRIVE_DIR:
    shutil.copy("/content/lora_results.zip", DRIVE_DIR)
    print("saved to Drive:", f"{DRIVE_DIR}/lora_results.zip", "| everything also in", CKPT_OUT)
else:
    from google.colab import files
    files.download("/content/lora_results.zip")''')
    else:
        intro = md(f"""# 07 · Enhancement 3: LoRA (E3), from the go/no-go to the pre-registered analysis
Plan: `docs/LORA.md`; statistics pre-registered in `docs/LORA_ANALYSIS_PLAN.md` (plan v2); how to run:
`docs/ENHANCEMENTS_RUNBOOK.md` §3b. A Colab version with Drive checkpoints is `07_lora_colab`.

{_LORA_INTRO_PARTS}

Settings: **Accelerator = GPU (T4 / P100)**, **Internet = on**. Attach KITTI (zips or a KITTI raw
mirror) and the photos (right panel > Add Input), paste the paths with *Copy path*, choose the parts in
`RUN` (part G is off by default), then **Save Version → Save & Run All**.

**Resuming.** Every part, training run and Sec. 6 scene is skipped when its result exists; training
stops cleanly before the 12-h limit (`SESSION_H`). Next session: attach the previous version's output
(Add Input > Your Work) and set `RESUME_FROM`; `/tmp` (converted drives, cache) is rebuilt automatically.""")
        platform = [code(SETUP), code('''import torch
assert torch.cuda.is_available(), "No GPU: right panel > Settings > Accelerator > GPU T4 (or P100), then run all again."
if True:
''' + _GPU_SMOKE), code(_LORA_MESH.replace("__ROOT__", root))]
        config = _LORA_KAGGLE_CONFIG
        sec6_setup = [code(_only_if_sec6(OFFICIAL)),
                      code(_only_if_sec6(RECON_CHECK.replace("__PATH__", "/kaggle/working/open3d_check.json"))),
                      code(_only_if_sec6(SCORING_ENV.replace("__FULL_MODES__", "pose recon_unposed")))]
        save_md = md("### Save: download `lora_results.zip` (Output panel); copy `lora/results/*` into the repo's `experiments/results/` and commit")
        save = code('''!cd /kaggle/working && rm -f lora_results.zip && zip -qr lora_results.zip lora -x "lora/fountain/*/ray/*" && ls -la lora_results.zip
!find {OUT} -maxdepth 3 \\( -name "*.json" -o -name "*.md" -o -name "*.mp4" \\) -not -path "*/fountain/*/*/*" | sort | head -50''')
    return [intro, *platform,
            md("### Configuration"), code(config), code(_LORA_COMMON_DEFS),
            md("Part G setup (harness, Open3D check, Python 3.12 scoring environment): runs only if `RUN[\"sec6\"]`"),
            *sec6_setup,
            md("### A · Platform check (unit tests + released weights on the GPU)"), code(_LORA_A),
            md("### B · KITTI raw -> canonical format + drive split"), code(_LORA_B),
            md(_LORA_C_MD), code(_LORA_C),
            md(_LORA_D_MD), code(_LORA_D),
            md(_LORA_E_MD), code(_LORA_E),
            md(_LORA_F_MD), code(_LORA_F),
            md(_LORA_G_MD), code(_LORA_G),
            md(_LORA_H_MD), code(_LORA_H),
            md("### I · Pre-registered analysis (plan v2)"), code(_LORA_I),
            save_md, save]


# ----------------------------------------------------------------------------- 10_lens (enhancement #4)
LENS_NOTEBOOK = [
    md("""# 10 · Enhancement 4: lens-consistent DA3 (photo sets with mixed zoom / lenses / orientations)
Training-free enhancement on the **released** weights (setting **[official]**); the network is not changed.
Plan, hypothesis, novelty check and pre-registered gates: `docs/LENS.md` · constants: `configs/lens_analysis.yaml`
(do not edit after the runs) · how to run and save: `docs/ENHANCEMENTS_RUNBOOK.md` §3c · write-up:
`reports/enhancement_4_lens.md`.

**Problem.** Enhancement #2 found that DA3's depth scale follows how large things look *in patch units*
(scale ratio ≈ (resolution ratio)^0.7). Real photo sets mix lenses (phone 0.5× / 1× / 2× / 3×, zoom on details)
and orientations; the released pipeline centre-crops every photo to one size and runs them all on one grid, so a
zoomed photo has a finer angular resolution (pixels per degree) than the others. **Hypothesis H_ang:** its depth
comes out at a different scale, its camera is misplaced along the viewing direction, the facade splits into
layers. **P1 (fix):** give every view the same angular resolution by processing it at its own resolution, in one
pass (mixed-resolution routing of enhancement #2, bit-identical at equal resolution); keep native aspect ratios.

**Mixed-lens Sec. 6 protocol** (new, compared only with itself): the released harness and GT are unchanged; inside
the adapter 30% of the views (never view 0) are zoomed 2× (centred crop of 1/2 of each side, resized back), and every
prediction is mapped back exactly to the dataset image frame.

| Arm | What | Role |
|---|---|---|
| `unzoomed` | no zoom | ceiling |
| `native` | DA3 as released on the zoomed set (one grid) | reference row |
| `canon_oracle` | P1 with the true zoom | mechanism (gate L2) |
| `canonpad_oracle` | P1 padded back to one grid | diagnostic: H_ang vs H_grid |
| `canon_self` | P1, zoom estimated from DA3's own first pass | **deployable P1 (primary endpoint L3)** |
| `nest_oracle` | D1: padded cameras + zoomed views' depth at native resolution (plan v2) | detail from zoomed views |
| `nestlow_oracle` | D1 control: the same, detail pass on the padded pixels (plan v3) | tokens vs real pixels |

| Part | What | Time (2× T4, DA3-Small, all scenes) |
|---|---|---|
| 0 · checks | unit tests (CPU) + GPU parity: no zoomed view ⇒ every arm bit-identical to the released adapter (gate L0) | ~5 min |
| 1 · primary protocol | 5 arms × HiRoom / 7Scenes / DTU-64, pose + per-view analysis; TSDF F1 for `RECON_ARMS` (unzoomed, native, canon_self) | ~2.5–3 h (TSDF on CPU, ~40–60 min per F1 arm) |
| 2 · secondary protocols | zoom 1.5× / 3× / 70% zoomed views, 3 arms, pose only | ~1 h |
| 3 · analysis | pre-registered gates L1–L4, tables, figures, result records | ~1 min |
| 3b · plan v2 | padded P1 confirmed on 3 fresh protocols (V1–V3); D1 nested detail views (D1a–D1c) | ~45 min |
| 3c · plan v3 | D1 token-matched control (C1–C3): do the zoomed views' real extra pixels matter? | ~15 min |
| 4 · photo demo | your photos: released vs orientation-only vs P1 vs P1 + D1, each P1 arm also with EXIF focal lengths (+ COLMAP pseudo-GT) | ~15 min / model |

**Photo demo only:** set `RUN = {"tests": True, "parity": False, "primary": False, "secondary": False, "analyse": False,
"v2": False, "v3": False, "demo": True}`, `PHOTOS` and `DEMO_MODELS`; no benchmark data is downloaded (~15 min / model).

Settings: **Accelerator = GPU T4 ×2** (one T4 works, slower), **Internet = on**. Start with `MAX_SCENES = 2` (quick
end-to-end check, "limited"), then `MAX_SCENES = 0`. A session that stops can be resumed: attach its output and set
`RESUME_FROM`; finished runs are skipped. Outputs in `/kaggle/working/lens/`: `summary.md`, `gates.json`, figures,
`views_*.json`, `results/` (standard result records: **copy them into the repo under `experiments/results/` and
commit**), `demo/`."""),
    code(SETUP),
    code(OFFICIAL),
    code(RECON_CHECK.replace("__PATH__", "/kaggle/working/open3d_check.json")),
    code(SCORING_ENV.replace("__FULL_MODES__", "pose recon_unposed")),
    md("### Configuration"),
    code('''import torch, shutil, glob
MODELS = ["da3-small"]                      # released weights (Apache-2.0); add "da3-base" for the second model
DATASETS = ["hiroom", "7scenes", "dtu64"]   # DTU-64 counts for pose only (as in the paper)
MAX_SCENES = 2        # 2 = quick end-to-end check (labelled "limited"); 0 = all scenes (the real numbers)
PRIMARY = "zoom=2,fraction=0.3"             # pre-registered primary protocol (configs/lens_analysis.yaml)
ARMS = ["unzoomed", "native", "canon_oracle", "canonpad_oracle", "canon_self"]
SECONDARY = ["zoom=1.5,fraction=0.3", "zoom=3,fraction=0.3", "zoom=2,fraction=0.7"]   # descriptive, pose only
SECONDARY_ARMS = ["native", "canon_oracle", "canon_self"]
RUN = {"tests": True, "parity": True, "primary": True, "secondary": True, "analyse": True, "v2": True, "v3": True,
       "demo": True}       # photo demo only: everything False except "tests" and "demo"
V2_D1_RECON = False   # plan v2, part B: also score the TSDF F1 of canonpad / nest on z2_f30 (descriptive, ~40-60 min each)
PHOTOS = ""            # photo demo: a folder of photos of ONE static scene, e.g. "/kaggle/input/trento-building/photos"
DEMO_MODELS = ["da3-small", "da3-base"]   # + "da3-large" (CC BY-NC, not parity-checked) for the best quality;
                       # every arm (released / orient / lens / detail / lens_k / detail_k) runs the SAME model: a fair
                       # comparison per model. Keep da3-small: the benchmark numbers are DA3-Small
DEMO_ARGS = "--conf-percentile 50"   # extra lens_demo.py options, the same for every arm. Exports only (points / mesh):
                       # cameras and the comparison metrics do not use it. 50 removes the cloudy sky that DA3 (no sky
                       # head) puts around the subject, mostly in 0.5x photos; 60+ also cuts much of the scene
COLMAP = True          # COLMAP pseudo ground truth for the photo demo (CPU, a few minutes)
RESUME_FROM = ""       # output root of an earlier run of this notebook (Add Input > Your Work > "Copy path")
KEEP_EXPORTS = False   # harness exports are ~1-3 GB per run; the per-view analysis reads them before deletion
RECON_ARMS = ["unzoomed", "native", "canon_self"]   # arms that also get the TSDF score (F1, descriptive: no gate uses
                       # it; ~40-60 min CPU per arm). The other arms: pose + per-view analysis. = ARMS for the full table

OUT = "/kaggle/working/lens"
RESULTS = f"{OUT}/results"                  # standard result records (commit these)
LOGS = f"{OUT}/logs"
WORK = "/tmp/lens_work"                     # harness workspace and exports (large, not kept)
BENCH = "/tmp/da3bench"
PLAN = "configs/lens_analysis.yaml"
LIM = f"_limited{MAX_SCENES}" if MAX_SCENES else ""
NGPU = max(1, torch.cuda.device_count())
import psutil
RAM_GB = psutil.virtual_memory().total / 2**30
# parallel TSDF fusions in the scoring step. The 7Scenes fusion has no depth truncation (harness constant), and the
# mixed-lens arms fuse more scattered geometry, so budget ~10 GB each: 4 workers ran out of RAM on Kaggle (exit -9).
FUSION_WORKERS = max(1, min(4, os.cpu_count() or 1, int((RAM_GB - 4) // 10)))
for d in (OUT, RESULTS, LOGS):
    os.makedirs(d, exist_ok=True)
if RESUME_FROM:
    assert os.path.exists(RESUME_FROM), f"RESUME_FROM not found: {RESUME_FROM}"
    src = f"{RESUME_FROM}/lens" if os.path.exists(f"{RESUME_FROM}/lens") else RESUME_FROM
    !cp -rn {src}/* {OUT}/
print("GPUs:", NGPU, "| scoring Python:", SCORER, "| primary modes:", MODES, "| F1 for:", RECON_ARMS,
      f"| RAM {RAM_GB:.0f} GB -> FUSION_WORKERS = {FUSION_WORKERS}")'''),
    code(r'''# --- helpers: one job = one arm of one protocol through the released harness -----------------------------
import subprocess
from da3.enhancements.lens import LensSpec

def is_done(path):
    try:
        json.load(open(path)); return True
    except Exception:
        return False

def tag_for(m, prot, arm):
    return f"lens_{m}_{'-'.join(DATASETS)}{LIM}__{LensSpec.parse(prot).protocol_id}__{arm}"

def views_path(t, views_dir=None):
    return f"{views_dir or OUT}/views_{t}.json"

def sh(cmd, log, env=None):
    """Run a command, log its output, show the tail, stop the notebook if it fails."""
    with open(log, "w") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    tail = open(log).read().splitlines()[-12:]
    print("\n".join(tail))
    hint = " = killed by the system, almost always out of RAM: lower FUSION_WORKERS and resume" if p.returncode == -9 else ""
    assert p.returncode == 0, f"failed (exit {p.returncode}{hint}): see {log}"

def arm_modes(arm, modes, recon_arms=None):
    """The TSDF reconstruction score only for RECON_ARMS (descriptive); pose + per-view analysis for every arm."""
    return list(modes) if arm in (RECON_ARMS if recon_arms is None else recon_arms) else [x for x in modes if x != "recon_unposed"]

def bench_cmd(py, m, prot, arm, modes, extra):
    enh, var = {"native": ("baseline", "head"), "unzoomed": ("baseline", "unzoomed_ceiling")}.get(arm, ("lens", arm))
    return [py, "scripts/eval_bench.py", "--official-src", OFFICIAL_SRC, "--bench-root", BENCH, "--work-root", WORK,
            "--weights", f"official:{m}", "--datasets", *DATASETS, "--modes", *modes, "--max-scenes", str(MAX_SCENES),
            "--tag", tag_for(m, prot, arm), "--enhancement", enh, "--variant", var,
            "--baseline-tag", tag_for(m, prot, "native"), "--results-root", RESULTS, "--lens", f"arm={arm},{prot}",
            *extra]

def run_protocol(m, prot, arms, modes, views_dir=None, recon_arms=None):
    """Inference of up to NGPU arms in parallel (one GPU each), then CPU scoring + per-view analysis."""
    todo = [a for a in arms if not is_done(views_path(tag_for(m, prot, a), views_dir))]
    for a in arms:
        if a not in todo:
            print("already done:", tag_for(m, prot, a))
    for i in range(0, len(todo), NGPU):
        batch = todo[i:i + NGPU]
        procs = []
        for g, arm in enumerate(batch):
            t = tag_for(m, prot, arm)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            log = open(f"{LOGS}/{t}__infer.log", "w")
            procs.append((arm, t, subprocess.Popen(bench_cmd("python", m, prot, arm, arm_modes(arm, modes, recon_arms),
                                                             ["--infer-only", "--skip-existing"]),
                                                   stdout=log, stderr=subprocess.STDOUT, env=env)))
            print(f"[GPU {g}] inference: {t}")
        for arm, t, p in procs:
            rc = p.wait()
            print("\n".join(open(f"{LOGS}/{t}__infer.log").read().splitlines()[-3:]))
            assert rc == 0, f"inference failed for {t}: see {LOGS}/{t}__infer.log"
        for arm, t, _ in procs:
            print(f"scoring: {t}")
            sh(bench_cmd(SCORER, m, prot, arm, arm_modes(arm, modes, recon_arms), ["--eval-only", "--fusion-workers", str(FUSION_WORKERS)]),
               f"{LOGS}/{t}__score.log")
            sh([SCORER, "scripts/lens_eval.py", "views", "--official-src", OFFICIAL_SRC, "--bench-root", BENCH,
                "--work-root", WORK, "--tag", t, "--datasets", *DATASETS, "--weights", f"official:{m}",
                "--out", views_path(t, views_dir)], f"{LOGS}/{t}__views.log")
            if not KEEP_EXPORTS:
                shutil.rmtree(f"{WORK}/workspace/evaluation/{t}", ignore_errors=True)'''),
    md("### Data: DA3-BENCH subsets (HF `depth-anything/DA3-BENCH`)"),
    code('''from huggingface_hub import hf_hub_download
import zipfile
os.makedirs(BENCH, exist_ok=True)
if RUN["primary"] or RUN["secondary"] or RUN.get("v2") or RUN.get("v3"):
    for d in DATASETS:
        if not os.path.exists(f"{BENCH}/{d}"):
            z = hf_hub_download("depth-anything/DA3-BENCH", f"{d}.zip", repo_type="dataset", local_dir="/tmp/zips")
            zipfile.ZipFile(z).extractall(BENCH); os.remove(z)
!du -sh {BENCH}/* 2>/dev/null; df -h /tmp | tail -1'''),
    md("""### 0 · Checks: unit tests (CPU) and gate L0 (GPU)
`tests/test_lens.py`: exact crop / zoom / resize / pad geometry, intrinsics and depth carried between frames, plans,
every arm bit-identical to the released adapter when no view is zoomed (tiny random model), records of the new
protocol kept apart. Then the same parity with the **released weights on the GPU**, plus a zoom sanity check
(zoomed views fill only the centre of their export, principal point centred, canonical arms put zoomed views on a
smaller grid). The notebook stops if a check fails."""),
    code('''if RUN["tests"]:
    sh([sys.executable, "-m", "pytest", "-q", "tests/test_lens.py", "tests/test_compare.py", "tests/test_foveated.py",
        "tests/test_export_points_glb.py"],
       f"{LOGS}/pytest.log")
if RUN["parity"]:
    !python scripts/extract_frames.py /kaggle/working/Depth-Anything-3/assets/examples/robot_unitree.mp4 \\
        /kaggle/working/samples/robot_unitree --frames 8 --start 0.1 --end 0.6
    for m in MODELS:
        p = f"{OUT}/parity_{m}.json"
        if not is_done(p) or not any("nestlow_oracle" in k for k in json.load(open(p))["checks"]):   # older parity: re-run (new arms)
            sh(["python", "scripts/lens_eval.py", "parity", "--weights", f"official:{m}",
                "--images", "/kaggle/working/samples/robot_unitree", "--views", "8", "--out", p], f"{LOGS}/parity_{m}.log")
        chk = json.load(open(p))
        for name, c in chk["checks"].items():
            print(("PASS " if c["pass"] else "FAIL ") + name)
        assert chk["all_pass"], f"gate L0 failed for {m}: see {p}"'''),
    md("""### 1 · Primary protocol: 30% of the views zoomed 2×, five arms, pose (+ reconstruction for `RECON_ARMS`)
Released harness (≤ 100 frames per scene, seed 42, evo + RANSAC, TSDF F1), camera-head poses (API default), reference
view "first" (never zoomed). Each arm writes a standard record (protocol input `lens:zoom=2,fraction=0.3`); the
per-view analysis (depth-scale ratio zoomed / normal views, pose AUC on zoom–normal pairs, focal ratio, zoom-estimate
error) reads the exports before they are deleted. The TSDF F1 (descriptive, ~40–60 min of CPU per arm) is computed
for `RECON_ARMS` only; every gate uses pose, per-view and meta numbers. Scoring uses `FUSION_WORKERS` parallel fusions
(from the RAM: 4 ran out of memory on Kaggle)."""),
    code('''if RUN["primary"]:
    for m in MODELS:
        run_protocol(m, PRIMARY, ARMS, MODES.split())'''),
    md("""### 2 · Secondary protocols (descriptive, pose only)
Zoom 1.5× and 3×, and 70% zoomed views (the normal views become a "wide minority": P1 then processes them at up to
1008 px). Never decide a gate; Bonferroni CIs in the analysis."""),
    code('''if RUN["secondary"]:
    for m in MODELS:
        for prot in SECONDARY:
            run_protocol(m, prot, SECONDARY_ARMS, ["pose"])'''),
    md("""### 3 · Results: pre-registered gates, tables, figures, records
- **L1** the problem exists: DA3 as released has a depth-scale offset between zoomed and normal views (CI of the
  ratio entirely outside ±5%). FAIL here = DA3 is lens-consistent: P1 stops and that is the (reported) finding.
- **L2** P1's mechanism removes it (canon_oracle ratio inside ±5%).
- **L3 (primary endpoint)** deployable P1 improves Sec. 6 AUC@30 over the released DA3 on the mixed-lens set.
- **L4** the zoom of every view is recovered from DA3 itself within 10%.
- Descriptive: the padded arm tells H_ang (angular size per patch) from H_grid (token grid) apart."""),
    code('''if RUN["analyse"]:
    sh([SCORER, "scripts/lens_eval.py", "analyse", "--out-dir", OUT, "--results-root", RESULTS, "--plan", PLAN],
       f"{LOGS}/analyse.log")
from IPython.display import Image, Markdown, display
if os.path.exists(f"{OUT}/summary.md"):
    display(Markdown(open(f"{OUT}/summary.md").read()))
for p in sorted(glob.glob(f"{OUT}/lens_*.png")):
    print(os.path.basename(p)); display(Image(p, width=1100))'''),
    code('''!python scripts/compare_results.py --dirs {RESULTS} --out {OUT}/comparison.md > /dev/null
display(Markdown(open(f"{OUT}/comparison.md").read()))'''),
    md("""### 3b · Plan v2 (pre-registered 2026-11-27, `configs/lens_analysis_v2.yaml`): is padded P1 confirmed? Do zoomed views add detail (D1)?
Two questions, gated before any of their runs (docs/LENS.md §13):
* **Part A, confirmation:** padded P1 (`canonpad_oracle`, the best arm of v1, chosen after the fact) on the three
  protocols where it never ran: V1 beats DA3 as released, V2 beats unpadded P1 (AUC@30), V3 consistent depth scale.
* **Part B, D1 nested detail views** (`nest_oracle`, new): cameras and coarse depth from the padded pass; each zoomed
  view's depth from a second pass at its native resolution, aligned to its padded depth (robust scale and shift, paper
  Sec. 4.2 Eq. 8) and exported at res × zoom. D1a: the log-depth gradient error of the zoomed views (at the GT
  resolution, scenes with real extra pixels) goes down; D1b: AbsRel not worse by more than 0.01; D1c: same cameras.

The v1 runs of DA3 as released and unpadded P1 are reused (copied from the v1 output: set `RESUME_FROM`); the
padded arm runs again on z2_f30 because its v1 exports had no detail metrics. Pose only (`V2_D1_RECON = True` adds the
TSDF F1 on z2_f30, descriptive). ~45 min on 2× T4."""),
    code('''V2_DIR = f"{OUT}/v2"
V2_PLAN = "configs/lens_analysis_v2.yaml"
V2_RUNS = {PRIMARY: ["canonpad_oracle", "nest_oracle"],             # D1 (padded again: v1 exports had no detail metrics)
           "zoom=3,fraction=0.3": ["canonpad_oracle", "nest_oracle"],   # confirmation + D1
           "zoom=1.5,fraction=0.3": ["canonpad_oracle"],               # confirmation
           "zoom=2,fraction=0.7": ["canonpad_oracle"]}                  # confirmation (the widest view is the reference)
if RUN["v2"]:
    os.makedirs(V2_DIR, exist_ok=True)
    for m in MODELS:
        # reuse the v1 runs that v2 does not change: DA3 as released and unpadded P1 on every protocol
        for prot in [PRIMARY] + SECONDARY:
            for arm in ("native", "canon_oracle"):
                t = tag_for(m, prot, arm)
                if is_done(views_path(t)) and not is_done(views_path(t, V2_DIR)):
                    shutil.copy(views_path(t), views_path(t, V2_DIR))
                if not is_done(views_path(t, V2_DIR)):
                    print("v1 run not found (attach the v1 output with RESUME_FROM); running it now:", t)
                    run_protocol(m, prot, [arm], ["pose"], views_dir=V2_DIR)
        for prot, arms in V2_RUNS.items():
            recon = V2_D1_RECON and prot == PRIMARY
            run_protocol(m, prot, arms, MODES.split() if recon else ["pose"], views_dir=V2_DIR,
                         recon_arms=arms if recon else [])
    sh([SCORER, "scripts/lens_eval.py", "analyse", "--out-dir", V2_DIR, "--results-root", RESULTS, "--plan", V2_PLAN],
       f"{LOGS}/analyse_v2.log")
    display(Markdown(open(f"{V2_DIR}/summary_v2.md").read()))
    for p in sorted(glob.glob(f"{V2_DIR}/lens_*_v2.png")):
        print(os.path.basename(p)); display(Image(p, width=1100))'''),
    md("""### 3c · Plan v3 (pre-registered 2026-11-29, `configs/lens_analysis_v3.yaml`): do real zoom pixels matter, or only tokens?
Plan v2: D1 halves the fine-structure error of the zoomed views at 2×, but 7Scenes (no full extra detail) improved too.
The padded pass shows a zoomed view on 1/zoom of the grid, so D1 also gives it more tokens. **`nestlow_oracle`** is D1
with each zoomed view reduced to the pixels the padded pass saw (then resized back): same tokens, same alignment, same
cameras, no extra pixels.
* **C1 (primary):** nest − control, log-depth gradient error of the zoomed views < 0 (the 30 HiRoom scenes with real
  extra pixels, 95% CI). **C2:** AbsRel not worse by more than 0.01. **C3:** the control keeps the padded cameras.
* Descriptive: the token effect (control − padded) and the share of D1's gain that the pixels explain.

Re-uses the v2 runs of `native`, `canonpad_oracle` and `nest_oracle` on z2_f30 (attach the **v2 output** with
`RESUME_FROM`); one new arm, pose only, ~15 min on one T4. `MAX_SCENES` must be 0 (the v2 tags)."""),
    code('''V3_DIR = f"{OUT}/v3"
V3_PLAN = "configs/lens_analysis_v3.yaml"
if RUN.get("v3"):
    os.makedirs(V3_DIR, exist_ok=True)
    for m in MODELS:
        for arm in ("native", "canonpad_oracle", "nest_oracle"):     # same code as in v2: re-used, not re-run
            t = tag_for(m, PRIMARY, arm)
            for src in (views_path(t, f"{OUT}/v2"), views_path(t)):
                if is_done(src) and not is_done(views_path(t, V3_DIR)):
                    shutil.copy(src, views_path(t, V3_DIR))
            if not is_done(views_path(t, V3_DIR)):
                print("v2 run not found (attach the v2 output with RESUME_FROM); running it now:", t)
                run_protocol(m, PRIMARY, [arm], ["pose"], views_dir=V3_DIR)
        run_protocol(m, PRIMARY, ["nestlow_oracle"], ["pose"], views_dir=V3_DIR)
    sh([SCORER, "scripts/lens_eval.py", "analyse", "--out-dir", V3_DIR, "--results-root", RESULTS, "--plan", V3_PLAN],
       f"{LOGS}/analyse_v3.log")
    display(Markdown(open(f"{V3_DIR}/summary_v3.md").read()))'''),
    md("""### 4 · Photo demo: the same photos, released DA3 vs P1 vs P1 + D1
Upload the photos of one static scene as a Kaggle dataset (keep the **original files with EXIF**, not photos sent
through a messaging app) and set `PHOTOS`. Best shown with a mix of lenses: most photos at 1× (portrait and landscape),
some at 2–3× of details, some at 0.5× (capture recipe in `docs/LENS.md` §8). Six reconstructions per model, all with
the same model: **released** (`infer.py` unchanged: centre-crop to one size), **orient** (native aspect ratio only),
**lens** (P1: equal angular resolution, EXIF zoom), **detail** (P1 + D1: the zoomed photos' depth at full resolution,
aligned to P1; same cameras as lens), **lens_k** / **detail_k** (the same with the focal lengths EXIF implies instead
of the camera head's, which P1 gets wrong for 0.5× / 2× photos; no extra pass; LENS.md §10). `--lens-up` in
`DEMO_ARGS` adds the dropped `lens_up` arm. Without ground truth: reprojection consistency (GT-free; the best match to
what Blender shows), pose / camera-centre / focal accuracy against COLMAP (pseudo ground truth, classical SfM on the
full photos), and per zoomed photo the scale D1 had to correct. The first step only reads the EXIF (`--plan-only`):
check its warnings before the GPU runs. Blender packages: `lens/demo/<model>/<arm>.zip` (unzip each one: the Blender
scripts are inside)."""),
    code('''DEMO = f"{OUT}/demo"
if RUN["demo"] and PHOTOS:
    os.makedirs(DEMO, exist_ok=True)
    from da3.io_utils import find_image_folder
    PHOTOS = str(find_image_folder(PHOTOS))   # an uploaded folder / zip lands one level down; else: what was found
    print("photos:", PHOTOS)
    # what the demo will do with these photos (EXIF only, no model): lenses, zoom, which photos D1 refines, warnings
    sh(["python", "scripts/lens_demo.py", "--images", PHOTOS, "--out", f"{DEMO}/plan", "--plan-only"], f"{LOGS}/demo_plan.log")
    print(open(f"{DEMO}/plan/plan_only.txt").read())
    cm = ""
    if COLMAP:
        try:
            if not is_done(f"{DEMO}/colmap/colmap_cameras.json"):
                !pip install -q pycolmap
                sh(["python", "scripts/colmap_reference.py", "--images", PHOTOS, "--out", f"{DEMO}/colmap"], f"{LOGS}/colmap.log")
            cm = f"{DEMO}/colmap/colmap_cameras.json"
        except AssertionError as e:
            print("COLMAP failed, the demo continues without it:", e)
    for m in DEMO_MODELS:
        d = f"{DEMO}/{m}"
        if not is_done(f"{d}/compare/summary.json"):
            cmd = ["python", "scripts/lens_demo.py", "--images", PHOTOS, "--out", d, "--weights", f"official:{m}",
                   *DEMO_ARGS.split()]
            if cm and os.path.exists(cm):
                cmd += ["--colmap", cm]
            sh(cmd, f"{LOGS}/demo_{m}.log")
        display(Markdown(open(f"{d}/compare/summary.md").read()))
        for f in ("depth_compare.png", "ray_compare.png", "cameras_topdown.png"):
            if os.path.exists(f"{d}/compare/{f}"):
                print(m, "·", f); display(Image(f"{d}/compare/{f}", width=1100))
elif RUN["demo"]:
    print("set PHOTOS to run the photo demo")'''),
    md("### 5 · Save: download `lens_results.zip`, copy `lens/results/*` into the repo's `experiments/results/`, commit"),
    code('''!cd /kaggle/working && rm -f lens_results.zip && zip -qr lens_results.zip lens -x "lens/demo/*/released/*" "lens/demo/*/orient/*" "lens/demo/*/lens/*" "lens/demo/*/detail/*" "lens/demo/*/lens_up/*" "lens/demo/*/lens_k/*" "lens/demo/*/detail_k/*" "lens/demo/colmap/*" && ls -la lens_results.zip
!ls -la {OUT}/demo/*/*.zip 2>/dev/null   # Blender packages of the photo demo (inside lens_results.zip, or one by one)
!find {RESULTS} -name "*.json" | sort'''),
]


NOTEBOOKS = {
    "00_setup": [
        md("""# 00 · Setup and environment check (Phases 0, 1, 3)
Settings: **Accelerator = GPU (T4 x2 or P100)**, **Internet = on**. Records GPU / RAM / disk limits,
runs the unit tests, and checks the training pipeline on procedural scenes on the GPU
(fp16 overfit-one-batch, exact resume). Outputs in `/kaggle/working/`: `env_report.json`,
`pytest.txt`, `sanity/`, `resume_check.json`. Download them (or *Save Version*) and share."""),
        code(SETUP),
        code("!nvidia-smi\n!free -h\n!df -h /kaggle/working /tmp"),
        code("!python scripts/env_report.py --out /kaggle/working/env_report.json"),
        code("!python -m pytest -q 2>&1 | tee /kaggle/working/pytest.txt"),
        md("### Training pipeline on GPU: overfit one batch (synthetic scenes, ~2 min) and exact resume"),
        code('''!python -c "from da3.data.synthetic import make_scene; [make_scene(f'data/synthetic/scene{s:02d}', seed=s) for s in range(3)]"
!python scripts/train.py --config configs/train/sanity_synthetic.yaml --overfit-one-batch --out-dir /kaggle/working/sanity'''),
        code("!python scripts/resume_check.py --config configs/train/sanity_synthetic.yaml --steps 20 "
             "--work /tmp/resume_check --out /kaggle/working/resume_check.json"),
    ],
    "01_parity": [
        md("""# 01 · Parity with the released weights (Phase 2)
Loads DA3-SMALL / DA3-BASE (Apache-2.0) into our modules and into the official code, runs both in
fp32 on the same inputs, reports max abs differences (depth, confidence, ray, pose).
Setting: **[official]**."""),
        code(SETUP),
        code(OFFICIAL),
        code('''!python scripts/extract_frames.py /kaggle/working/Depth-Anything-3/assets/examples/robot_unitree.mp4 \\
    /kaggle/working/samples/robot_unitree --frames 6 --start 0.1 --end 0.5'''),
        code('''for preset in ["da3-small", "da3-base"]:
    !python scripts/parity_check.py --preset {preset} --official-src {OFFICIAL_SRC} \\
        --images /kaggle/working/samples/robot_unitree --views 6 \\
        --out /kaggle/working/experiments/parity/{preset}_gpu_robot6.json'''),
        code("!cat /kaggle/working/experiments/parity/*.json | head -80"),
    ],
    "02_train": [
        md("""# 02 · OPTIONAL: from-scratch reduced-scale training
Not part of the baseline (the baseline is the released DA3 weights, see 01 / 03). Use it only for
backbone-architecture ablations. Setting: **[reduced-scale]**. Architecture = `paper-small` (paper as written, except a separate
reference-view camera token; see docs/PLAN.md), DINOv2 ViT-S init,
GT depth only (no teacher), views in [2, 8], constant token budget, warm-up + cosine.

Inputs to attach (Add data):
* TartanAir RGB-D (Kaggle dataset `pandrii000/dasvo-tartanair-rgb-d-validation-split`), set `TARTAN_IN`.
* To **resume**: attach the output of a previous run of this notebook and set `RESUME_FROM`.

Checkpoints (`last.pt`: model, optimizer, scheduler, scaler, step, RNG) are written every
`ckpt_every` steps to `/kaggle/working/runs/<exp>/ckpt/`. Use *Save Version > Save output* so the
next session can attach them."""),
        code(SETUP),
        code('''TARTAN_IN = "/kaggle/input/dasvo-tartanair-rgb-d-validation-split"   # adjust after attaching
RESUME_FROM = ""   # e.g. "/kaggle/input/<previous-output>/runs"
CANON_FROM = ""    # e.g. "/kaggle/input/<previous-output>/canonical": reuse prepared data, skip download/prep
CANON = "/tmp/canonical"     # the training config reads the data from here
if CANON_FROM:
    !rm -rf {CANON} && ln -s {CANON_FROM} {CANON} && ls {CANON}
else:
    !find {TARTAN_IN} -maxdepth 4 | head -40'''),
        md("### Data: TartanAir (Kaggle input) -> canonical format (skipped when CANON_FROM is set)"),
        code('''if not CANON_FROM:
    !python scripts/prepare_tartanair.py --raw {TARTAN_IN} --out {CANON}/tartanair --stride 2 --max-frames 300
    !python scripts/check_dataset.py {CANON}/tartanair --pairs 30
    !du -sh {CANON}/tartanair'''),
        md("""### Data: Virtual KITTI 2 subset (streamed from the official server; only the selected scenes are written)
License: CC BY-NC-SA 3.0 (academic use). The full tars (~16 GB) are streamed; only ~5 scenes are kept."""),
        code('''if not CANON_FROM:
    RAW = "/tmp/vkitti2_raw"; os.makedirs(RAW, exist_ok=True)
    URL = "https://download.europe.naverlabs.com/virtual_kitti_2.0.3"
    SCENES = ["Scene01", "Scene02", "Scene06", "Scene18", "Scene20"]
    pat = " ".join(f"'*{s}/clone/frames/rgb/Camera_0/*'" for s in SCENES)
    !curl -sL {URL}/vkitti_2.0.3_textgt.tar.gz | tar -xz -C {RAW}
    !curl -sL {URL}/vkitti_2.0.3_rgb.tar | tar -x -C {RAW} --wildcards {pat}
    pat = pat.replace("/rgb/", "/depth/")
    !curl -sL {URL}/vkitti_2.0.3_depth.tar | tar -x -C {RAW} --wildcards {pat}
    scenes_arg = " ".join(SCENES)
    !python scripts/prepare_vkitti2.py --raw {RAW} --out {CANON}/vkitti2 --scenes {scenes_arg} --stride 2
    !python scripts/check_dataset.py {CANON}/vkitti2 --pairs 30
    !du -sh {CANON}/vkitti2 {RAW}
    # keep the prepared data in the notebook output so later sessions can attach it (CANON_FROM)
    !rm -rf {RAW} && cp -r {CANON} /kaggle/working/canonical && du -sh /kaggle/working/canonical'''),
        md("### Sanity: overfit one batch (total loss must drop by a large factor). Set RUN_OVERFIT = False on resumed sessions."),
        code('''RUN_OVERFIT = True
if RUN_OVERFIT:
    !python scripts/train.py --config configs/train/reduced_vits_tartanair_vkitti2.yaml --overfit-one-batch --steps 300'''),
        md("""### Real run (resumable)
`TIME_BUDGET_H`: the training stops cleanly (checkpoint + exit) after this many hours, so a
*Save & Run All* session never hits Kaggle's time limit with unsaved outputs. Keep it ~1.5 h below the
session limit to leave time for data preparation and saving."""),
        code('''TIME_BUDGET_H = 10.0
if RESUME_FROM:
    !mkdir -p /kaggle/working/runs && cp -rn {RESUME_FROM}/* /kaggle/working/runs/ && ls -R /kaggle/working/runs | head'''),
        code("!python scripts/train.py --config configs/train/reduced_vits_tartanair_vkitti2.yaml --resume --time-budget-h {TIME_BUDGET_H}"),
        code('''%load_ext tensorboard
%tensorboard --logdir /kaggle/working/runs'''),
        code("!cat experiments/registry.jsonl | tail -3\n!cp experiments/registry.jsonl /kaggle/working/registry.jsonl"),
    ],
    "03_eval": [
        md("""# 03 · Baseline reproduction: Sec. 6 benchmark with the released DA3 weights
Released benchmark harness (frame sampling seed 42, max 100 frames, evo Umeyama + RANSAC, Open3D
TSDF, F1 / Chamfer) with **our** model plugged in. Rows: **[official]** = released weights in our
modules; **[reduced-scale]** = our checkpoint (attach the 02_train output, set `CKPT`).
Data: HF `depth-anything/DA3-BENCH` (HiRoom 0.7 GB, DTU-64 1.8 GB, 7Scenes 3.6 GB, DTU 8.9 GB,
ScanNet++ 10.8 GB, ETH3D 15.1 GB). Limited runs are labelled by `--max-scenes`."""),
        code(SETUP),
        code(OFFICIAL),
        code(RECON_CHECK.replace("__PATH__", "/kaggle/working/open3d_check.json")
             + '\nMODES = "pose recon_unposed recon_posed" if RECON else "pose"   # this notebook also scores recon_posed'),
        code(SCORING_ENV.replace("__FULL_MODES__", "pose recon_unposed recon_posed")),
        md("### Our metric code vs the released benchmark functions (should be ~0)"),
        code("!python scripts/check_metrics_vs_official.py --official-src {OFFICIAL_SRC} | tee /kaggle/working/metrics_crosscheck.json"),
        code('''from huggingface_hub import hf_hub_download
import zipfile
BENCH = "/tmp/da3bench"; os.makedirs(BENCH, exist_ok=True)
DATASETS = ["hiroom", "7scenes", "dtu64"]          # add "dtu", "scannetpp", "eth3d" if disk/time allow
for d in DATASETS:
    if not os.path.exists(f"{BENCH}/{d}"):
        z = hf_hub_download("depth-anything/DA3-BENCH", f"{d}.zip", repo_type="dataset", local_dir="/tmp/zips")
        zipfile.ZipFile(z).extractall(BENCH); os.remove(z)
!du -sh {BENCH}/*'''),
        code('''CKPT = ""   # e.g. "/kaggle/input/<02_train output>/runs/reduced_vits_tartanair_vkitti2/ckpt/last.pt"
MAX_SCENES = 0  # 0 = all scenes
for w, tag in [("official:da3-small", "official_da3-small"), ("official:da3-base", "official_da3-base")] + \\
              ([(CKPT, "reduced_vits")] if CKPT else []):
    ds = " ".join(DATASETS)
    t = f"{tag}_{'-'.join(DATASETS)}" + (f"_limited{MAX_SCENES}" if MAX_SCENES else "")
    if SPLIT:   # the model here (GPU), the scores in the Python 3.12 environment (CPU)
        !python scripts/eval_bench.py --official-src {OFFICIAL_SRC} --bench-root {BENCH} \\
            --work-root /tmp/eval --weights {w} --datasets {ds} \\
            --modes {MODES} --max-scenes {MAX_SCENES} --tag {t} --infer-only
        !{PY312} scripts/eval_bench.py --official-src {OFFICIAL_SRC} --bench-root {BENCH} \\
            --work-root /tmp/eval --weights {w} --datasets {ds} \\
            --modes {MODES} --max-scenes {MAX_SCENES} --tag {t} --eval-only
    else:
        !python scripts/eval_bench.py --official-src {OFFICIAL_SRC} --bench-root {BENCH} \\
            --work-root /tmp/eval --weights {w} --datasets {ds} \\
            --modes {MODES} --max-scenes {MAX_SCENES} --tag {t}'''),
        code("!python scripts/make_tables.py --out /kaggle/working/results_tables.md && cat /kaggle/working/results_tables.md"),
    ],
    "04_demo_export": [
        md("""# 04 · Inference demo + Blender export (Phase 5)
Feed-forward, no training. Two kinds of input (see docs/KAGGLE_EXAMPLES.md):
* **multi-view**: a folder of photos of ONE static scene -> cameras + fused point cloud + mesh,
  zipped with `blender_import.py` (download, unzip, Blender > Scripting > Run Script);
* **single images**: every photo processed on its own (N_v = 1) -> depth map + ray map per image
  (like paper Fig. 2).
Attach your photos as a Kaggle dataset and set `MY_MULTIVIEW` / `MY_SINGLE` below."""),
        code(SETUP),
        code(OFFICIAL),
        code('''# ---- your inputs (leave "" to skip) ---------------------------------------------------------
MY_MULTIVIEW = ""   # folder of one scene, OR a folder whose sub-folders are scenes, e.g. "/kaggle/input/my-photos/multiview"
MY_SINGLE = ""      # folder of independent images, e.g. "/kaggle/input/my-photos/single"
WEIGHTS = "official:da3-base"   # released weights through OUR code: "official:da3-small" | "da3-base" (Apache-2.0,
                     # parity-checked) | "official:da3-large" (DA3-LARGE-1.1: better, CC BY-NC, not parity-checked by us)
                     # Comparisons (released DA3 vs an enhancement) always use ONE of these for every arm.
CAMERAS = "colmap"   # your photos: "colmap" = cameras from COLMAP (classical SfM, CPU, a few minutes) + DA3 depth;
                     # robust for 360-degree walks around an object, where DA3's own cameras can collapse.
                     # "da3" = DA3's own cameras; "both" = one reconstruction each (<name>_colmap, <name>_da3)
EXTRA_ARGS = "--turntable-crop 1.0"   # the turntable video hides far background (turntable.json); the confidence
                     # filter stays at the default 40th percentile (60 also removed thin parts such as the statue on top)
OFFICIAL_REFERENCE = ""   # e.g. "depth-anything/DA3NESTED-GIANT-LARGE-1.1" (the online demo's model, 1.4B, CC BY-NC):
                     # also run the OFFICIAL code on your photos -> demo/official_<name>/scene.glb, exactly like the
                     # online demo. REFERENCE ONLY (different code and weights): never the baseline of a comparison
OUT = "/kaggle/working/demo"
from pathlib import Path
IMG = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
def scenes_in(folder):
    f = Path(folder)
    if any(p.suffix.lower() in IMG for p in f.iterdir()):
        return {f.name: str(f)}
    return {d.name: str(d) for d in sorted(f.iterdir()) if d.is_dir() and any(p.suffix.lower() in IMG for p in d.iterdir())}

!python scripts/extract_frames.py /kaggle/working/Depth-Anything-3/assets/examples/robot_unitree.mp4 \\
    /kaggle/working/samples/robot_unitree --frames 12 --start 0.0 --end 0.6
sets = {"SOH": "/kaggle/working/Depth-Anything-3/assets/examples/SOH",
        "robot_unitree": "/kaggle/working/samples/robot_unitree"}
if MY_MULTIVIEW:
    sets.update({f"my_{k}": v for k, v in scenes_in(MY_MULTIVIEW).items()})
print(sets)'''),
        md("""### Multi-view reconstructions
Your photos (`my_*`): with `CAMERAS = "colmap"` the cameras come from COLMAP (`scripts/colmap_reference.py`,
classical structure from motion on the CPU) and DA3 predicts the depth with those cameras as input
(`infer.py --poses`, DA3's camera conditioning). Photos COLMAP cannot register are skipped; if COLMAP fails
altogether, DA3's own cameras are used. The two built-in examples always use DA3's cameras."""),
        code('''import json, subprocess, sys
def colmap_poses(name, folder):
    """COLMAP cameras of one photo folder -> poses.json for infer.py --poses ("" if COLMAP fails)."""
    cdir = f"/kaggle/working/colmap/{name}"
    pj = f"{cdir}/poses.json"
    if not os.path.exists(pj):
        r = subprocess.run([sys.executable, "scripts/colmap_reference.py", "--images", folder, "--out", cdir,
                            "--poses-out", pj], capture_output=True, text=True)
        print("\\n".join((r.stdout + r.stderr).strip().splitlines()[-4:]))
    try:
        n = len(json.load(open(pj))["frames"])
    except Exception:
        n = 0
    if n >= 3:
        return pj
    print(f"COLMAP registered {n} photo(s) of {name}: using DA3's own cameras instead")
    return ""

runs = []   # (output name, photo folder, poses.json or "")
if CAMERAS != "da3" and any(k.startswith("my_") for k in sets):
    !pip install -q pycolmap
for name, folder in sets.items():
    if name.startswith("my_") and CAMERAS in ("colmap", "both"):
        pj = colmap_poses(name, folder)
        if not pj:
            runs.append((name, folder, ""))
        elif CAMERAS == "colmap":
            runs.append((name, folder, pj))
        else:
            runs += [(f"{name}_colmap", folder, pj), (f"{name}_da3", folder, "")]
    else:
        runs.append((name, folder, ""))
for name, folder, pj in runs:
    poses = f"--poses {pj}" if pj else ""
    print(f"=== {name}: {'COLMAP cameras' if pj else 'DA3 cameras'}")
    !python scripts/infer.py --images {folder} --out {OUT}/{name} --weights {WEIGHTS} {poses} {EXTRA_ARGS}
    !python scripts/render_preview.py {OUT}/{name}
!ls -la {OUT}'''),
        code('''from IPython.display import Image, display
for name, _, pj in runs:
    print(name, "(COLMAP cameras)" if pj else "(DA3 cameras)",
          "| columns: RGB | depth (red = near, blue = far) | ray map (direction as RGB) | depth confidence (red = high, blue = low)")
    display(Image(f"{OUT}/{name}/preview.png", width=1000))
    display(Image(f"{OUT}/{name}/preview_3d.png", width=1000))'''),
        md("### Single images: depth map + ray map per image (N_v = 1)"),
        code('''if MY_SINGLE:
    !python scripts/infer.py --images {MY_SINGLE} --out {OUT}/single --weights {WEIGHTS} --per-image --mesh none
    for d in sorted(Path(f"{OUT}/single").iterdir()):
        if d.is_dir():
            print(d.name); display(Image(str(d / "preview.png"), width=1000))
else:
    print("set MY_SINGLE to run this part")'''),
        md("""### Optional: reference with the official code and the online demo's model
`OFFICIAL_REFERENCE` runs the released DA3 API (pinned clone) with a large model on your photos and exports `scene.glb`
exactly like the online demo (coloured points + camera wireframes). Our own folders contain a `scene.glb` in the same
layout, so both can be opened side by side in the same viewer. **Reference only:** a fair comparison (released DA3 vs
an enhancement) always runs the same weights through the same code for every arm.

Each `official_<name>/` also holds `blender/`, the same prediction as a Blender-ready folder (points, mesh, cameras,
`blender_import.py`, `blender_turntable.py`; zipped as `official_<name>/blender.zip`), and `make_gifs.py`. Turntable
GIF on your PC with Blender: download and unzip `official_<name>.zip`, then inside it
`python make_gifs.py --root . --only blender` -> `blender/turntable.gif`."""),
        code('''if OFFICIAL_REFERENCE:
    for name, folder in sets.items():
        if name.startswith("my_"):
            !python scripts/official_reference.py --official-src {OFFICIAL_SRC} --images {folder} --out {OUT}/official_{name} --model {OFFICIAL_REFERENCE} --zip
            display(Image(f"{OUT}/official_{name}/blender/preview.png", width=1000))
else:
    print("set OFFICIAL_REFERENCE to also run the official code with the online demo's model")'''),
        code("!ls -la /kaggle/working/demo/*.zip  # download these (Output panel on the right)"),
        md("""### Optional: headless Blender check of the export (needs Python 3.11 for the `bpy` wheel)
Imports each demo folder with `blender_import.py` and checks that points projected through the
Blender cameras land on the same pixels as the OpenCV projection (should be < 1 px)."""),
        code('''import sys
if sys.version_info[:2] == (3, 11):
    !pip install -q bpy
    for name, _, _ in runs:
        !python scripts/blender_smoke_test.py /kaggle/working/demo/{name} /kaggle/working/demo/{name}/blender_smoke_test.json > /dev/null
        !cat /kaggle/working/demo/{name}/blender_smoke_test.json
else:
    print("skip: bpy wheels need Python 3.11, this kernel has", sys.version)'''),
    ],
    "04_demo_export_colab": [
        md("""# 04 (Colab) · Multi-view reconstruction of your own photos + Blender export
Same as `04_demo_export`, for **Google Colab** (no Kaggle queue). Original DA3, released weights,
feed-forward, no training. See docs/KAGGLE_EXAMPLES.md §8.

**Before running**
1. **Runtime → Change runtime type**: the first GPU that connects, cheapest first,
   **T4 → L4 → A100 → G4** (if one does not connect within a few minutes, pick the next; all give
   the same result). Not the TPUs (the code needs CUDA).
   When the zips are saved, **Runtime → Disconnect and delete runtime** (a connected runtime keeps
   using units).
2. Private repo only: left bar → **key icon (Secrets)** → add `GITHUB_TOKEN` (the same token as on
   Kaggle) and switch on **Notebook access**.
3. Your photos, one of the two:
   * **Google Drive** (recommended): put the folder (e.g. `building/` with the JPGs) in your Drive,
     e.g. `MyDrive/DA3/building`, and set `MY_MULTIVIEW` below;
   * **upload a .zip** of the folder from your computer (`PHOTOS_FROM = "upload"`).
4. **Runtime → Run all**.

Results: `/content/demo/<name>/` and `<name>.zip`. Colab deletes `/content` when the session ends,
so the last cell copies the zips to Drive (`SAVE_TO_DRIVE`) or downloads them."""),
        code(COLAB_GPU_REQUIRED),
        code(COLAB_SETUP),
        code(COLAB_OPEN3D),
        md("### Your inputs"),
        code('''PHOTOS_FROM = "drive"   # "drive": a folder in your Google Drive | "upload": a .zip from your computer
MY_MULTIVIEW = "/content/drive/MyDrive/DA3/building"   # ONE scene (photos directly inside) or a folder of scene sub-folders
MY_SINGLE = ""          # optional: folder of independent photos -> depth + ray map per photo
WEIGHTS = "official:da3-base"            # released weights (Apache-2.0); "official:da3-small" is faster
EXTRA_ARGS = "--conf-percentile 60"      # buildings: fewer sky / low-confidence points; add "--max-views 60" if CUDA out of memory
SAVE_TO_DRIVE = "/content/drive/MyDrive/DA3/results"   # "" = download the zips instead
RUN_EXAMPLES = False    # True: also reconstruct the two built-in examples (SOH, robot_unitree)
OUT = "/content/demo"

if PHOTOS_FROM == "drive" or SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
if PHOTOS_FROM == "upload":
    import io, zipfile
    from google.colab import files
    uploaded = files.upload()   # choose the .zip of your photo folder
    for fname, data in uploaded.items():
        zipfile.ZipFile(io.BytesIO(data)).extractall("/content/my_photos")
    MY_MULTIVIEW = "/content/my_photos"

from pathlib import Path
IMG = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
def has_images(d):
    return any(p.suffix.lower() in IMG and not p.name.startswith(".") for p in Path(d).iterdir())
def scenes_in(folder):
    f = Path(folder)
    assert f.exists(), f"not found: {folder} (check the path in the Files panel on the left)"
    if has_images(f):
        return {f.name: str(f)}
    subs = [d for d in sorted(f.iterdir()) if d.is_dir() and not d.name.startswith(("__MACOSX", "."))]
    found = {d.name: str(d) for d in subs if has_images(d)}
    if not found:  # e.g. a zip containing one folder that itself contains the scene folders
        for d in subs:
            found.update({e.name: str(e) for e in sorted(d.iterdir()) if e.is_dir() and has_images(e)})
    return found

sets = {}
if RUN_EXAMPLES:
    if not os.path.exists("/content/Depth-Anything-3"):
        subprocess.run(["git", "clone", "https://github.com/ByteDance-Seed/Depth-Anything-3.git", "/content/Depth-Anything-3"], check=True)
    !python scripts/extract_frames.py /content/Depth-Anything-3/assets/examples/robot_unitree.mp4 \\
        /content/samples/robot_unitree --frames 12 --start 0.0 --end 0.6
    sets.update({"SOH": "/content/Depth-Anything-3/assets/examples/SOH", "robot_unitree": "/content/samples/robot_unitree"})
if MY_MULTIVIEW:
    sets.update({f"my_{k}": v for k, v in scenes_in(MY_MULTIVIEW).items()})
for k, v in sets.items():
    print(f"{k}: {sum(1 for p in Path(v).iterdir() if p.suffix.lower() in IMG)} photos in {v}")
assert sets or MY_SINGLE, "no photos found: check MY_MULTIVIEW"'''),
        md("### Multi-view reconstructions"),
        code('''for name, folder in sets.items():
    !python scripts/infer.py --images "{folder}" --out "{OUT}/{name}" --weights {WEIGHTS} {EXTRA_ARGS}
    !python scripts/render_preview.py "{OUT}/{name}"
!ls -la {OUT}'''),
        code('''from IPython.display import Image, display
for name in sets:
    print(name, "| columns: RGB | depth (red = near, blue = far) | ray map (direction as RGB) | depth confidence (red = high, blue = low)")
    for f in ("preview.png", "preview_3d.png"):
        p = f"{OUT}/{name}/{f}"
        if os.path.exists(p):
            display(Image(p, width=1000))
    s = f"{OUT}/{name}/summary.json"
    if os.path.exists(s):
        print(open(s).read()[:1500])'''),
        md("### Optional: single images (depth map + ray map per photo, N_v = 1)"),
        code('''if MY_SINGLE:
    !python scripts/infer.py --images "{MY_SINGLE}" --out {OUT}/single --weights {WEIGHTS} --per-image --mesh none
    for d in sorted(Path(f"{OUT}/single").iterdir()):
        if d.is_dir():
            print(d.name); display(Image(str(d / "preview.png"), width=1000))
else:
    print("set MY_SINGLE to run this part")'''),
        md("### Save the results (Colab deletes /content at the end of the session)"),
        code('''import glob, shutil
zips = sorted(glob.glob(f"{OUT}/*.zip"))
print(zips)
if SAVE_TO_DRIVE:
    os.makedirs(SAVE_TO_DRIVE, exist_ok=True)
    for z in zips:
        shutil.copy(z, SAVE_TO_DRIVE)
        print("copied to Drive:", os.path.join(SAVE_TO_DRIVE, os.path.basename(z)))
else:
    from google.colab import files
    for z in zips:
        files.download(z)'''),
    ],
    "05_self_audit": [
        md("""# 05 · Enhancement 1: DA3 Self-Audit, original DA3 vs DA3 + Self-Audit
Training-free enhancement on the **released** weights (setting **[official]**); the network is not
changed. DA3 predicts each camera twice (camera head, ray map), over-parameterises it (6-D ray map)
and can take its own cameras back through E_c: the Self-Audit turns these redundancies into
reliability information. Plan and novelty: `docs/da3_enhancement_report.md` §4.2; how to run and
how to save the results: `docs/ENHANCEMENTS_RUNBOOK.md`.

| | Original DA3 | DA3 + Self-Audit |
|---|---|---|
| **A. Failure detection** (per view) | its own depth confidence | audit model on the redundancy signals (fitted leave-one-dataset-out) |
| **B. Pose source** (paper protocol, Sec. 6) | camera-head poses (API default); ray-map poses (official option) | per-view choice / fusion of head and ray poses (+ oracle as upper bound) |
| **C. Depth uncertainty** (HiRoom, 7Scenes) | confidence calibrated with GT on *other* datasets | per-scene triple collocation, **no GT** |

Settings: **Accelerator = GPU (T4 / P100)**, **Internet = on**. One GPU pass per model (baseline
benchmark run + Self-Audit dump with one extra E_c pass per scene); everything after that is CPU
work (signals, harness replays with the same depth and different cameras, TSDF scoring).
`PHASE = "analyse"` with `RESUME_FROM` re-runs only the analysis (a CPU session is enough).
Outputs (in `/kaggle/working/`): `self_audit/<tag>/` (summary.md, figures, per_view.csv),
`self_audit/results/` (standard result records: **copy them into the repo under
`experiments/results/` and commit**, so notebook 09 can compare all enhancements),
`self_audit_results.zip`."""),
        code(SETUP),
        code(OFFICIAL),
        code(RECON_CHECK.replace("__PATH__", "/kaggle/working/open3d_check.json")),
        code(SCORING_ENV.replace("__FULL_MODES__", "pose recon_unposed")),
        md("### Configuration"),
        code('''MODELS = ["da3-small"]                      # full runs: ONE model per session ("da3-small", then "da3-base")
DATASETS = ["hiroom", "7scenes", "dtu64"]   # add "eth3d", "scannetpp" in a later session (15 / 11 GB)
MAX_SCENES = 2        # 2 = quick end-to-end check (labelled "limited"); 0 = all scenes (the real numbers)
PHASE = "all"         # "all" | "infer" (GPU: baseline run + dump) | "analyse" (CPU is enough)
RESUME_FROM = ""      # output root of an earlier run of this notebook (Add Input > Your Work, then "Copy path"):
                      # its finished records are reused (e.g. the original DA3 scoring is not repeated)
WORK = "/tmp/eval_self_audit"               # harness exports + audit dumps (large, not saved)
# split mode only: for PHASE = "infer" use WORK = "/kaggle/working/eval_self_audit" so the dump is saved
OUT = "/kaggle/working/self_audit"          # figures, CSV, summaries
RESULTS = f"{OUT}/results"                  # standard result records (commit these)
BENCH = "/tmp/da3bench"
DS = " ".join(DATASETS)
def tag_for(m):
    return f"sa_{m}_{'-'.join(DATASETS)}" + (f"_limited{MAX_SCENES}" if MAX_SCENES else "")
os.makedirs(RESULTS, exist_ok=True)
def is_done(path):
    """A finished scoring leaves a complete JSON record."""
    try:
        json.load(open(path)); return True
    except Exception:
        return False
if RESUME_FROM:
    assert os.path.exists(RESUME_FROM), f"RESUME_FROM not found: {RESUME_FROM} (use 'Copy path' in the Input panel)"
    if os.path.exists(f"{RESUME_FROM}/eval_self_audit"):   # exports + dumps of an earlier PHASE="infer" run
        !mkdir -p {WORK} && cp -rn {RESUME_FROM}/eval_self_audit/* {WORK}/
    if os.path.exists(f"{RESUME_FROM}/self_audit/results"):
        !cp -rn {RESUME_FROM}/self_audit/results/* {RESULTS}/
    !find {RESULTS} -name "*.json" | sort
print({m: tag_for(m) for m in MODELS})'''),
        md("### Data: DA3-BENCH subsets (HF `depth-anything/DA3-BENCH`)"),
        code('''from huggingface_hub import hf_hub_download
import zipfile
os.makedirs(BENCH, exist_ok=True)
for d in DATASETS:
    if not os.path.exists(f"{BENCH}/{d}"):
        z = hf_hub_download("depth-anything/DA3-BENCH", f"{d}.zip", repo_type="dataset", local_dir="/tmp/zips")
        zipfile.ZipFile(z).extractall(BENCH); os.remove(z)
!du -sh {BENCH}/*'''),
        md("""### 1 · Original DA3 on the paper protocol + Self-Audit dump (GPU)
Released harness, camera-head poses (API default). `--dump-audit` also saves, next to each scene's
export, the ray-map poses (official RANSAC routine and our DLT), a pooled ray map and the E_c
re-pass (DA3 conditioned on its own cameras). The exported depth / poses are unchanged."""),
        code('''if PHASE in ("all", "infer"):
    for m in MODELS:
        t = tag_for(m)
        if SPLIT:   # only the model here (GPU); its scores are computed in step 2 (Python 3.12, CPU)
            !python scripts/eval_bench.py --official-src {OFFICIAL_SRC} --bench-root {BENCH} --work-root {WORK} \\
                --weights official:{m} --datasets {DS} --modes {MODES} --max-scenes {MAX_SCENES} \\
                --tag {t} --dump-audit --infer-only
        else:
            !python scripts/eval_bench.py --official-src {OFFICIAL_SRC} --bench-root {BENCH} --work-root {WORK} \\
                --weights official:{m} --datasets {DS} --modes {MODES} --max-scenes {MAX_SCENES} \\
                --tag {t} --enhancement baseline --variant head --dump-audit --results-root {RESULTS}
!du -sh {WORK}'''),
        md("""### 2 · Self-Audit analysis (CPU)
Signals → per-view GT errors → audit model (leave-one-dataset-out) → A and C metrics, then the
pose-source variants are written with the **same depth** and scored by the harness (`--eval-only`)."""),
        code('''if PHASE in ("all", "analyse"):
    for m in MODELS:
        t = tag_for(m)
        if SPLIT and is_done(f"{RESULTS}/baseline/{t}.json"):
            print(f"{t}: original DA3 already scored (record from RESUME_FROM or step 1), not repeated")
        elif SPLIT:   # scores of the original DA3 run (Python 3.12, CPU), from the exports of step 1
            !{PY312} scripts/eval_bench.py --official-src {OFFICIAL_SRC} --bench-root {BENCH} --work-root {WORK} \\
                --weights official:{m} --datasets {DS} --modes {MODES} --max-scenes {MAX_SCENES} \\
                --tag {t} --enhancement baseline --variant head --eval-only --results-root {RESULTS}
        !{SCORER} scripts/self_audit_eval.py --official-src {OFFICIAL_SRC} --bench-root {BENCH} --work-root {WORK} \\
            --baseline-tag {t} --weights official:{m} --datasets {DS} --max-scenes {MAX_SCENES} \\
            --results-root {RESULTS} --out-dir {OUT}/{t} {RECON_VARIANTS} --resume'''),
        md("### 3 · Results: original DA3 vs DA3 + Self-Audit"),
        code('''from IPython.display import Image, Markdown, display
for m in MODELS:
    p = f"{OUT}/{tag_for(m)}/summary.md"
    display(Markdown(open(p).read()) if os.path.exists(p) else Markdown(f"_missing: {p}_"))'''),
        code('''import matplotlib.pyplot as plt
from da3.compare import load_records
from da3.compare.plots import sec6_delta_bars
recs = load_records(RESULTS)
fig, axes = plt.subplots(1, 3, figsize=(18, 4))
for ax, lab in zip(axes, ["AUC@3", "AUC@30", "F1 w/o p."]):
    sec6_delta_bars(recs, lab, ax=ax)
plt.tight_layout(); plt.show()'''),
        code('''for m in MODELS:
    for f in ["risk_coverage.png", "depth_reliability.png", "tc_vs_gt_sigma.png", "audit_coefficients.png", "audit_examples.png"]:
        p = f"{OUT}/{tag_for(m)}/{f}"
        if os.path.exists(p):
            print(m, "·", f); display(Image(p, width=1100))'''),
        md("### 4 · Go/no-go gates (report §4.2)"),
        code('''for r in load_records(RESULTS):
    if r["enhancement"] == "self_audit" and "gates" in r["extra"]:
        print(f"== {r['weights']} ({r['tag']})")
        for name, g in r["extra"]["gates"].items():
            print(f"  {g['result']:5s} {name}: {g['value']}")'''),
        md("### 5 · Save: download `self_audit_results.zip`, copy `self_audit/results/*` into the repo's `experiments/results/`, commit"),
        code('''!cd /kaggle/working && rm -f self_audit_results.zip && zip -qr self_audit_results.zip self_audit && ls -la self_audit_results.zip
!find {RESULTS} -name "*.json" | sort'''),
    ],
    "05_self_audit_colab": [
        md("""# 05 (Colab) · Enhancement 1: DA3 Self-Audit, original DA3 vs DA3 + Self-Audit
Same as `05_self_audit` (same scripts, same results, same record format), for **Google Colab**.
What it measures: `docs/da3_enhancement_report.md` §4.2; how to save and compare the results:
`docs/ENHANCEMENTS_RUNBOOK.md` (§2b for Colab).

**Before running**
1. **Runtime → Change runtime type**: the first GPU that connects, cheapest first,
   **T4 → L4 → A100 → G4** (about 1.2 / 1.7 / 5.4 / 8.7 compute units per hour; the real rate is
   under **Resources**). If one does not connect within a few minutes, pick the next. All four give
   the same numbers (the model runs in fp16 on every GPU); the first cell checks the GPU in seconds.
   Not the TPUs (the code needs CUDA). **CPU** is enough for `PHASE = "analyse"`.
2. Private repo only: left bar → **key icon (Secrets)** → add `GITHUB_TOKEN` and switch on
   **Notebook access**.
3. **Runtime → Run all**, and allow Google Drive access when asked.

**Checkpoints (on by default).** Colab deletes `/content` when the connection is lost, so the
progress is saved to Drive (`DRIVE_DIR`) every few minutes and after every step.
- **After a disconnect:** reconnect (any GPU; CPU if only the analysis is left), change nothing,
  **Runtime → Run all**. Finished scenes and finished scorings are skipped; it continues from the
  last save. At most the scoring that was running when the connection dropped is redone.
- It needs free Drive space: a few GB for a full model (the exports). When a model is finished,
  its exports are deleted from Drive (`FREE_CHECKPOINT_WHEN_DONE`); its results stay.
- To avoid disconnects: keep this tab open and the computer awake (no sleep). In Chrome, turn off
  Memory Saver for colab.research.google.com (Settings → Performance).

**Compute units.** Colab charges for every hour the runtime is connected, even when it is idle: when
a run ends, **Runtime → Disconnect and delete runtime**.
- Start with the quick check (`MAX_SCENES = 2`, the default), `PHASE = "all"`.
- Full runs: **one model per session**, `PHASE = "all"`. To save units you can stop after the
  model (`PHASE = "infer"`, GPU) and do the rest on a CPU runtime (`PHASE = "analyse"`): the
  checkpoint carries the files over.
- The GPU type changes only rounding, not the protocol; the first cell prints which GPU was used."""),
        code(COLAB_GPU),
        code(COLAB_SETUP),
        code(COLAB_OFFICIAL),
        code(RECON_CHECK.replace("__PATH__", "/content/open3d_check.json")),
        code(SCORING_ENV.replace("__FULL_MODES__", "pose recon_unposed")),
        md("### Configuration"),
        code('''MODELS = ["da3-small"]                      # full runs: ONE model per session ("da3-small", then "da3-base")
DATASETS = ["hiroom", "7scenes", "dtu64"]
MAX_SCENES = 2        # 2 = quick end-to-end check (labelled "limited"); 0 = all scenes (the real numbers)
PHASE = "all"         # "all" | "infer" (GPU: model run + dump only) | "analyse" (CPU: scoring + analysis only)
DRIVE_DIR = "/content/drive/MyDrive/DA3/self_audit_colab"   # results + checkpoints; "" = no Drive (a disconnect loses everything)
CHECKPOINT = True     # save the progress to Drive; after a disconnect just "Run all" again and it continues
SAVE_EVERY_MIN = 5    # background save interval (also saved after every step)
FREE_CHECKPOINT_WHEN_DONE = True   # delete a finished model's exports from Drive (several GB); its results stay
import psutil
FUSION_WORKERS = max(1, min(os.cpu_count() or 1, int(psutil.virtual_memory().total / 2**30 // 6), 8))
print("FUSION_WORKERS =", FUSION_WORKERS)   # parallel TSDF fusions, ~6 GB RAM each: 2 on a standard runtime, more on A100 / G4
WORK = "/content/eval_self_audit"           # harness exports + audit dumps (large)
OUT = "/content/self_audit"                 # figures, CSV, summaries
RESULTS = f"{OUT}/results"                  # standard result records (commit these)
BENCH = "/content/da3bench"
DS = " ".join(DATASETS)
def tag_for(m):
    return f"sa_{m}_{'-'.join(DATASETS)}" + (f"_limited{MAX_SCENES}" if MAX_SCENES else "")

import shutil, subprocess, threading, time
os.makedirs(RESULTS, exist_ok=True)
if DRIVE_DIR:
    from google.colab import drive
    drive.mount("/content/drive")
    os.makedirs(DRIVE_DIR, exist_ok=True)
if shutil.which("rsync") is None:
    !apt-get -qq install -y rsync > /dev/null
CKPT_WORK, CKPT_OUT = f"{DRIVE_DIR}/eval_self_audit", f"{DRIVE_DIR}/self_audit"
CKPT_ON = bool(DRIVE_DIR and CHECKPOINT)
_ckpt_lock = threading.Lock()

def _rsync(src, dst, *opts):
    os.makedirs(dst, exist_ok=True)
    r = subprocess.run(["rsync", "-r", *opts, f"{src}/", f"{dst}/"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if r.returncode not in (0, 24):   # 24 = a file vanished while copying (normal while scripts run)
        print(f"[checkpoint] rsync {src} -> {dst}: exit {r.returncode}: {r.stderr[-300:]}")

def save_checkpoint():
    """Copy what changed to Drive: exports + dumps (not the benchmark data, not the temporary replay
    copies, not half-written files) and the results / figures."""
    if not CKPT_ON:
        return
    with _ckpt_lock:
        if os.path.exists(WORK):
            _rsync(WORK, CKPT_WORK, "--size-only", "--exclude=benchmark_dataset", "--exclude=*__*", "--exclude=*.partial.npz")
        if os.path.exists(OUT):
            _rsync(OUT, CKPT_OUT, "--checksum")

def _autosave():
    while True:
        time.sleep(SAVE_EVERY_MIN * 60)
        try:
            save_checkpoint()
        except Exception as e:
            print("[checkpoint] save failed:", e)

def is_done(path):
    """A finished step leaves a complete JSON record (a truncated copy does not count)."""
    try:
        json.load(open(path)); return True
    except Exception:
        return False
def record(enh, tag):
    return f"{RESULTS}/{enh}/{tag}.json"
def infer_marker(t):
    return f"{WORK}/.done_infer_{t}"

if CKPT_ON:   # restore: never overwrites files of this session, only brings back what is missing
    for src, dst in ((CKPT_WORK, WORK), (CKPT_OUT, OUT)):
        if os.path.exists(src):
            _rsync(src, dst, "--ignore-existing", "--exclude=*.partial.npz")
    if not globals().get("_AUTOSAVE_STARTED"):
        threading.Thread(target=_autosave, daemon=True).start()
        _AUTOSAVE_STARTED = True
for m in MODELS:
    t = tag_for(m)
    print(f"{t}: model run {'DONE' if os.path.exists(infer_marker(t)) or is_done(record('baseline', t)) else 'to do'} | "
          f"original DA3 scored {'DONE' if is_done(record('baseline', t)) else 'to do'} | "
          f"Self-Audit {'DONE' if is_done(record('self_audit', t + '__self_audit')) else 'to do'}")
print("checkpoints:", f"on, every {SAVE_EVERY_MIN} min -> {DRIVE_DIR}" if CKPT_ON else "OFF (nothing survives a disconnect)")'''),
        md("### Data: DA3-BENCH subsets (HF `depth-anything/DA3-BENCH`)"),
        code('''from huggingface_hub import hf_hub_download
import zipfile
os.makedirs(BENCH, exist_ok=True)
for d in DATASETS:
    if not os.path.exists(f"{BENCH}/{d}"):
        z = hf_hub_download("depth-anything/DA3-BENCH", f"{d}.zip", repo_type="dataset", local_dir="/content/zips")
        zipfile.ZipFile(z).extractall(BENCH); os.remove(z)
!du -sh {BENCH}/*'''),
        md("""### 1 · Original DA3 on the paper protocol + Self-Audit dump (GPU)
Released harness, camera-head poses (API default). `--dump-audit` also saves, next to each scene's
export, the ray-map poses (official RANSAC routine and our DLT), a pooled ray map and the E_c
re-pass (DA3 conditioned on its own cameras). The exported depth / poses are unchanged.
Resumable: scenes already saved (checkpoint) are not run again (`--skip-existing`)."""),
        code('''if PHASE in ("all", "infer"):
    for m in MODELS:
        t = tag_for(m)
        if os.path.exists(infer_marker(t)) or is_done(record("baseline", t)):
            print(f"[checkpoint] {t}: model run already complete, skipped")
            continue
        assert torch.cuda.is_available(), ("This step runs the model and needs a GPU: Runtime > Change runtime type > "
                                           "T4 / L4 / A100 / G4 GPU (or set PHASE = 'analyse' for a CPU session)")
        _exit_code = None
        if SPLIT:   # only the model here (GPU); its scores are computed in step 2 (Python 3.12, CPU)
            !python scripts/eval_bench.py --official-src {OFFICIAL_SRC} --bench-root {BENCH} --work-root {WORK} \\
                --weights official:{m} --datasets {DS} --modes {MODES} --max-scenes {MAX_SCENES} \\
                --tag {t} --dump-audit --infer-only --skip-existing
        else:
            !python scripts/eval_bench.py --official-src {OFFICIAL_SRC} --bench-root {BENCH} --work-root {WORK} \\
                --weights official:{m} --datasets {DS} --modes {MODES} --max-scenes {MAX_SCENES} \\
                --tag {t} --enhancement baseline --variant head --dump-audit --results-root {RESULTS} \\
                --fusion-workers {FUSION_WORKERS} --skip-existing
        if _exit_code == 0:   # set by the "!" command; marks the model run as complete
            open(infer_marker(t), "w").close()
        save_checkpoint()
!du -sh {WORK}'''),
        md("""### 2 · Self-Audit analysis (CPU)
Signals → per-view GT errors → audit model (leave-one-dataset-out) → A and C metrics, then the
pose-source variants are written with the **same depth** and scored by the harness (`--eval-only`).
Resumable: every finished scoring (original DA3, each variant) is skipped (`--resume`)."""),
        code('''if PHASE in ("all", "analyse"):
    for m in MODELS:
        t = tag_for(m)
        if is_done(record("self_audit", f"{t}__self_audit")):
            print(f"[checkpoint] {t}: Self-Audit analysis already complete, skipped")
            continue
        if SPLIT and not is_done(record("baseline", t)):   # scores of the original DA3 run (Python 3.12, CPU)
            !{PY312} scripts/eval_bench.py --official-src {OFFICIAL_SRC} --bench-root {BENCH} --work-root {WORK} \\
                --weights official:{m} --datasets {DS} --modes {MODES} --max-scenes {MAX_SCENES} \\
                --tag {t} --enhancement baseline --variant head --eval-only --results-root {RESULTS} \\
                --fusion-workers {FUSION_WORKERS}
            save_checkpoint()
        elif SPLIT:
            print(f"[checkpoint] {t}: original DA3 already scored, skipped")
        !{SCORER} scripts/self_audit_eval.py --official-src {OFFICIAL_SRC} --bench-root {BENCH} --work-root {WORK} \\
            --baseline-tag {t} --weights official:{m} --datasets {DS} --max-scenes {MAX_SCENES} \\
            --results-root {RESULTS} --out-dir {OUT}/{t} --fusion-workers {FUSION_WORKERS} {RECON_VARIANTS} --resume
        save_checkpoint()   # summary, figures, CSV and records of this model
        if CKPT_ON and FREE_CHECKPOINT_WHEN_DONE and is_done(record("self_audit", f"{t}__self_audit")):
            with _ckpt_lock:   # exports no longer needed (results saved); the "done" marker stays
                for root in (CKPT_WORK, WORK):
                    shutil.rmtree(f"{root}/workspace/evaluation/{t}", ignore_errors=True)
            print(f"[checkpoint] {t}: finished; its exports were removed from Drive (results kept in {CKPT_OUT})")'''),
        md("### 3 · Results: original DA3 vs DA3 + Self-Audit"),
        code('''from IPython.display import Image, Markdown, display
for m in MODELS:
    p = f"{OUT}/{tag_for(m)}/summary.md"
    display(Markdown(open(p).read()) if os.path.exists(p) else Markdown(f"_missing: {p}_"))'''),
        code('''import matplotlib.pyplot as plt
from da3.compare import load_records
from da3.compare.plots import sec6_delta_bars
recs = load_records(RESULTS)
fig, axes = plt.subplots(1, 3, figsize=(18, 4))
for ax, lab in zip(axes, ["AUC@3", "AUC@30", "F1 w/o p."]):
    sec6_delta_bars(recs, lab, ax=ax)
plt.tight_layout(); plt.show()'''),
        code('''for m in MODELS:
    for f in ["risk_coverage.png", "depth_reliability.png", "tc_vs_gt_sigma.png", "audit_coefficients.png", "audit_examples.png"]:
        p = f"{OUT}/{tag_for(m)}/{f}"
        if os.path.exists(p):
            print(m, "·", f); display(Image(p, width=1100))'''),
        md("### 4 · Go/no-go gates (report §4.2)"),
        code('''for r in load_records(RESULTS):
    if r["enhancement"] == "self_audit" and "gates" in r["extra"]:
        print(f"== {r['weights']} ({r['tag']})")
        for name, g in r["extra"]["gates"].items():
            print(f"  {g['result']:5s} {name}: {g['value']}")'''),
        md("""### 5 · Save
`self_audit_results.zip` (summaries, figures, records) goes to Drive (or is downloaded). Then copy
`self_audit/results/*` into the repo's `experiments/results/` and commit, as with the Kaggle run."""),
        code('''!cd /content && rm -f self_audit_results.zip && zip -qr self_audit_results.zip self_audit && ls -la self_audit_results.zip
!find {RESULTS} -name "*.json" | sort
if DRIVE_DIR:
    shutil.copy("/content/self_audit_results.zip", DRIVE_DIR)
    print("saved to Drive:", f"{DRIVE_DIR}/self_audit_results.zip")
else:
    from google.colab import files
    files.download("/content/self_audit_results.zip")'''),
    ],
    "06_foveated": [
        md("""# 06 · Enhancement 2: Foveated DA3, mixed per-view resolutions in one pass
Training-free enhancement on the **released** weights (setting **[official]**); the network is not
changed. DA3 runs every view at one resolution, so the token count grows with views × resolution and
cross-view attention grows quadratically with it. Foveated DA3 gives a few **focus views** the full
resolution (504 px) and the other **context views** a quarter of the tokens (252 px), all in **one
forward pass**. Region level: a **virtual zoom camera** (exact rotation of the source camera) turns a
region of a 6048 × 4032 photo into a 504-px view that DA3 processes with the scene views, its camera
given through E_c. Plan and novelty: `docs/da3_enhancement_report.md` §4.3 · how to run and save:
`docs/ENHANCEMENTS_RUNBOOK.md` §3 · write-up: `reports/enhancement_2_foveated.md`.

Why it is possible: the released backbone gives every patch token the same constant RoPE position in
the cross-view blocks, so cross-view attention is well defined over views with different token
counts; patch embedding, position embedding, within-view blocks, Dual-DPT and the camera head work
per view and run once per resolution group (`src/da3/enhancements/foveated/routing.py`). With all
views at one resolution the routing is **bit-identical** to the original (part 0 checks it).

**Statistics are pre-registered** (`docs/FOVEATED_ANALYSIS_PLAN.md`, constants in
`configs/foveated_analysis.yaml`, whose SHA-256 goes into every result record): the scene is the unit
of analysis; every comparison is paired, with a 95% scene-bootstrap CI; every gate is **PASS / FAIL /
INCONCLUSIVE** read off its CI, with the margins at which the decision would change. Margins: the
pre-registered 3%, raised to the noise floor of a treatment-blind A/A run (the original DA3 with only
the reference view moved), capped at 6%. One primary configuration per gate; mitigations are
secondary (simultaneous CIs); any selection happens on a dev half of the scenes and is confirmed on
the held-out half.

| Part | What | Compared with | Data | Time (T4, both models) |
|---|---|---|---|---|
| 0 · routing check | equal resolutions → bit-identical outputs | `DA3.forward` | robot video frames | ~5 min |
| 1 · probe = gates 1 + 3 | 3 × 16 views / scene: 8 focus at 504 px + 8 context at 252 / 280 px (plain, attention-balanced, 3 random focus choices), focus views alone, A/A | all-504, uniform 378 / 336 / 280, all-252 | HiRoom, 7Scenes | ~1 h |
| 2 · large-view protocol | 100 … 1000 views in one pass, 10% focus views, repeated timings | all-504, uniform at equal tokens, fewer 504-px views at equal tokens, all-252 | 7Scenes, all 7 sequences | ~1.5 h (DA3-Small) |
| 3 · Sec. 6 protocol | released harness (pose AUC, TSDF F1), 25% / 10% focus views, paired CIs | uniform 504 (original DA3) / 336 / 252 | HiRoom, 7Scenes | 3–6 h (TSDF on CPU); ~1 h pose-only |
| 4 · region zoom = gate 2 | zoom views from the full-resolution photos through E_c; oracle, random and texture regions | global 504 / 896 px, naive crop, monocular | ETH3D, 11 scenes (15 GB): **own session** | ~1.5 h |

Settings: **Accelerator = GPU (T4 / P100)**, **Internet = on**. Choose the parts with `RUN`. A
session that stops early can be resumed: attach its output and list it in `RESUME_FROM`; finished
parts are skipped. Outputs in `/kaggle/working/foveated/`: JSON per part, figures, `summary.md`,
`gates.json`, and `results/` (standard result records: **copy them into the repo under
`experiments/results/` and commit**, so notebook 09 can compare all enhancements)."""),
        code(SETUP),
        code(OFFICIAL),
        code('''import json
chk = json.load(open("/kaggle/working/open3d_check.json"))
print("Open3D TSDF OK:", chk["legacy_tsdf_ok"], "| open3d", chk.get("open3d"))'''),
        md("### Configuration"),
        code('''MODELS = ["da3-small", "da3-base"]          # released weights (Apache-2.0)
DATASETS = ["hiroom", "7scenes"]            # view level: the datasets with per-frame GT depth
MAX_SCENES = 0                              # 0 = all scenes; e.g. 2 for a quick end-to-end check ("limited")
RUN = {"parity": True, "probe": True, "scaling": True, "sec6": True, "zoom": False}   # zoom: own session
RESUME_FROM = []                            # outputs of earlier sessions, e.g. ["/kaggle/input/<name>/foveated"]

PLAN = "configs/foveated_analysis.yaml"      # pre-registered analysis plan: do NOT edit after the runs

# 1 · probe (gates 1 and 3): half of the views are focus views at 504 px
PROBE_VIEWS = 16
PROBE_SUBSETS = 3                           # interleaved view subsets per scene (the scene stays the unit)
PROBE_UNIFORM = [504, 378, 336, 280, 252]
PROBE_FOVEATED = ["context_res=252", "context_res=280", "context_res=252,balance=1",   # first = primary (plan)
                  "context_res=336", "context_res=378"]   # exploratory sweep (not in the plan: never gated)
PROBE_FOCUS_SEEDS = [1, 2, 3]               # robustness: random focus views for the primary configuration
PROBE_DIAGNOSTICS = True                    # exploratory: upsampled-context pass + two-pass control (no gates)
# 2 · large-view protocol (7Scenes sequences: 1000 frames each, stairs 500)
SCALING_MODELS = ["da3-small"]
SCALING_SCENES = ["chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs"]
SCALING_VIEWS = [100, 250, 500, 1000]
SCALING_FRACTION = 0.1
TIMING_REPEATS, TIMING_SCENES = 3, 2        # median of 3 timed passes on the first 2 scenes
SCALING_TWO_PASS = True                     # exploratory: focus views alone + two-pass control
# 3 · Sec. 6 protocol (released harness, <= 100 frames, seed 42)
SEC6_MODES = ["pose"]                       # TSDF skipped (deviations log); ["pose", "recon_unposed"] = with F1
SEC6_UNIFORM = [504, 336, 252]              # 504 = the original DA3, the reference row
SEC6_FOVEATED = ["fraction=0.25,context_res=252", "fraction=0.25,context_res=252,balance=1",
                 "fraction=0.1,context_res=252"]
KEEP_EXPORTS = False                        # ~2 GB per run; the per-view analysis runs before they are deleted
# 4 · region zoom (ETH3D zip is 15 GB; only the photos and the source views' GT maps are extracted)
ZOOM_SCENES = ["courtyard", "electro", "kicker", "pipes", "relief", "delivery_area", "facade", "office",
               "playground", "relief_2", "terrains"]
ZOOM_SELECTORS = ["oracle", "random", "texture"]   # oracle = primary (report); random / texture = deployable

OUT = "/kaggle/working/foveated"            # JSON per part, figures, summary.md, gates.json
RESULTS = f"{OUT}/results"                  # standard result records (commit these)
WORK = "/tmp/fov_work"                      # harness workspace and Sec. 6 exports (large, not kept)
BENCH = "/tmp/da3bench"
DS = " ".join(DATASETS)
LIM = f"_limited{MAX_SCENES}" if MAX_SCENES else ""
H = f"--official-src {OFFICIAL_SRC} --bench-root {BENCH} --work-root {WORK}"
def sec6_tag(m, cfg):
    return f"fov_{m}_{'-'.join(DATASETS)}{LIM}__{cfg}"
os.makedirs(RESULTS, exist_ok=True)
for src in RESUME_FROM:
    !cp -rn {src}/* {OUT}/ && ls {OUT}'''),
        md("### Data: DA3-BENCH subsets (HF `depth-anything/DA3-BENCH`)"),
        code('''from huggingface_hub import hf_hub_download
import zipfile
os.makedirs(BENCH, exist_ok=True)
need = set(DATASETS) if (RUN["probe"] or RUN["sec6"]) else set()
if RUN["scaling"]:
    need.add("7scenes")
for d in sorted(need):
    if not os.path.exists(f"{BENCH}/{d}"):
        z = hf_hub_download("depth-anything/DA3-BENCH", f"{d}.zip", repo_type="dataset", local_dir="/tmp/zips")
        zipfile.ZipFile(z).extractall(BENCH); os.remove(z)
!du -sh {BENCH}/* 2>/dev/null; df -h /tmp | tail -1'''),
        md("""### 0 · Routing check: equal resolutions must reproduce the original DA3
Bit-identical outputs (depth, confidence, rays, camera head) in fp32 and fp16, with the released
reference-view selection and with poses through E_c; round-off only when same-size views are split
into two groups; permuting views at mixed resolution only permutes the outputs. The notebook stops
if a check fails."""),
        code('''if RUN["parity"]:
    !python scripts/extract_frames.py /kaggle/working/Depth-Anything-3/assets/examples/robot_unitree.mp4 \\
        /kaggle/working/samples/robot_unitree --frames 8 --start 0.1 --end 0.6
    for m in MODELS:
        !python scripts/foveated_eval.py parity --weights official:{m} --images /kaggle/working/samples/robot_unitree \\
            --views 8 --out {OUT}/parity_{m}.json
for m in MODELS:
    p = f"{OUT}/parity_{m}.json"
    if os.path.exists(p):
        assert json.load(open(p))["all_pass"], f"routing check failed for {m}: see {p}"'''),
        md("""### 1 · Probe: gate 1 (uniform-resolution curve) and gate 3 (cross-scale probe)
3 interleaved subsets of 16 evenly spaced views per scene; every other view is a focus view.
- **G1a headroom:** all-252 is worse than all-504 by more than the margin.
- **G1b context informative:** the focus views are better with the context views than alone.
- **G3 (primary 504/252):** focus-view AbsRel non-inferior to all-504 **and** context-pair AUC@30
  non-inferior to all-252.
- Secondary: 280-px context views, attention-mass balancing. Robustness: 3 random focus choices.
- The A/A run (all-504, reference view moved) sets the noise floor of the margins.
- **Exploratory, never gated** (added after the limited run of 2026-11-23, see the plan's deviations
  log): 336 / 378-px context views, context views with 252-px detail on the 504-px grid, the two-pass
  control (all views at 252 px + focus views alone, aligned), cross-pair AUC with rotation and
  translation errors apart, one depth scale per resolution group."""),
        code('''if RUN["probe"]:
    unif = " ".join(map(str, PROBE_UNIFORM))
    fov = " ".join(f'"{s}"' for s in PROBE_FOVEATED)
    seeds = " ".join(map(str, PROBE_FOCUS_SEEDS))
    diag = "--diagnostics" if PROBE_DIAGNOSTICS else ""
    for m in MODELS:
        if not os.path.exists(f"{OUT}/probe_{m}.json"):
            !python scripts/foveated_eval.py probe {H} --weights official:{m} --datasets {DS} \\
                --max-scenes {MAX_SCENES} --n-views {PROBE_VIEWS} --subsets {PROBE_SUBSETS} --uniform {unif} \\
                --foveated {fov} --focus-seeds {seeds} {diag} \\
                --plan {PLAN} --out {OUT}/probe_{m}.json
for m in MODELS:
    p = f"{OUT}/probe_{m}.json"
    if os.path.exists(p):
        an = json.load(open(p))["analysis"]
        print(f"{m} · margins: depth {100 * an['margins']['depth']:.1f}%, pose {100 * an['margins']['pose']:.1f}%")
        for k, g in an["gates"].items():
            print(f"{m} · {g['result']:12s} [{g['role']}] {k}: {g['value']}")'''),
        md("""### 2 · Large-view protocol: time, memory and accuracy from 100 to 1000 views per pass
Full 7Scenes sequences (GT poses for every frame). 10% focus views at 504 px, the rest at 252 px, vs
all at 504 px (until it runs out of memory), uniform resolution with the same token count, fewer
504-px views with the same token count (the focus views included), and all at 252 px. Accuracy is
read on the focus views, which every configuration contains."""),
        code('''if RUN["scaling"]:
    scenes, views = " ".join(SCALING_SCENES), " ".join(map(str, SCALING_VIEWS))
    two_pass = "--two-pass" if SCALING_TWO_PASS else ""
    for m in SCALING_MODELS:
        if not os.path.exists(f"{OUT}/scaling_{m}.json"):
            !python scripts/foveated_eval.py scaling {H} --weights official:{m} --scenes {scenes} \\
                --n-views {views} --fraction {SCALING_FRACTION} --balance --timing-repeats {TIMING_REPEATS} \\
                --timing-scenes {TIMING_SCENES} {two_pass} \\
                --out {OUT}/scaling_{m}.json'''),
        md("""### 3 · Sec. 6 protocol: released harness with uniform and foveated resolutions
Every run goes through `scripts/eval_bench.py` (`--process-res` / `--meter` for uniform resolutions,
`--foveated` for mixed ones) and writes a standard record; the reference row is the original DA3
(504 px, camera-head poses). Then the per-view analysis (focus vs context views, depth vs GT, pose
AUC on view subsets) reads the exports before they are deleted."""),
        code('''from da3.enhancements.foveated import FoveationSpec
if RUN["sec6"]:
    if "recon_unposed" in SEC6_MODES:
        assert chk["legacy_tsdf_ok"], "Open3D TSDF fusion is broken here: use SEC6_MODES = ['pose'] or send open3d_check.json"
    runs = [(f"u{r}", f"--process-res {r} --meter", "baseline", "head" if r == 504 else f"head_res{r}") for r in SEC6_UNIFORM]
    runs += [(FoveationSpec.parse(s).name, f'--foveated "{s}"', "foveated", FoveationSpec.parse(s).name) for s in SEC6_FOVEATED]
    fractions = " ".join(sorted({f"{FoveationSpec.parse(s).fraction:g}" for s in SEC6_FOVEATED}))
    modes = " ".join(SEC6_MODES)
    for m in MODELS:
        ref = sec6_tag(m, "u504")
        for cfg, flags, enh, var in runs:
            t = sec6_tag(m, cfg)
            if os.path.exists(f"{OUT}/sec6views_{t}.json"):
                print("already done:", t)
                continue
            !python scripts/eval_bench.py {H} --weights official:{m} --datasets {DS} --modes {modes} \\
                --max-scenes {MAX_SCENES} --tag {t} --enhancement {enh} --variant {var} --baseline-tag {ref} \\
                --results-root {RESULTS} {flags}
            !python scripts/foveated_eval.py sec6views {H} --tag {t} --config {cfg} --datasets {DS} \\
                --fractions {fractions} --out {OUT}/sec6views_{t}.json
            if not KEEP_EXPORTS:
                !rm -rf {WORK}/workspace/evaluation/{t}'''),
        md("""### 4 · Region zoom (gate 2): virtual zoom cameras on ETH3D
Run it in its own session (`RUN = {"zoom": True}`, the other parts False; list the first session's
output in `RESUME_FROM` so the final analysis has every part). Per scene, 2 source views; per view one
region (1/4 of the image side, so the zoom view has 4× the global view's pixel density) from each
selector: **oracle** (most geometric detail in the GT: the report's feasibility gate, primary),
**random** and **texture** (image only): deployable, secondary. Gate 2: region AbsRel ≥ 10% better
than global 896 px and the zoom rotation R_v recovered within 1°, read off scene-bootstrap CIs."""),
        code('''if RUN["zoom"]:
    from huggingface_hub import hf_hub_download
    zip_path = hf_hub_download("depth-anything/DA3-BENCH", "eth3d.zip", repo_type="dataset", local_dir="/tmp/zips")
    scenes, selectors = " ".join(ZOOM_SCENES), " ".join(ZOOM_SELECTORS)
    for m in MODELS:
        if not os.path.exists(f"{OUT}/zoom_{m}.json"):
            !python scripts/foveated_eval.py zoom {H} --weights official:{m} --eth3d-zip {zip_path} \\
                --scenes {scenes} --selectors {selectors} --plan {PLAN} --fig-dir {OUT}/zoom_{m} \\
                --out {OUT}/zoom_{m}.json'''),
        md("""### 5 · Results: pre-registered gates, tables, figures, result records
The analysis re-derives every decision from the saved per-scene data and the plan, and warns if a part
ran under a different plan version. `gates_<model>.png`: one row per criterion, CI bar and estimate
coloured by the decision (written next to it), dashed tick = threshold."""),
        code('''models = " ".join(sorted(set(MODELS) | set(SCALING_MODELS)))
!python scripts/foveated_eval.py analyse --out-dir {OUT} --results-root {RESULTS} --models {models} --plan {PLAN}'''),
        code('''from IPython.display import Image, Markdown, display
display(Markdown(open(f"{OUT}/summary.md").read()))'''),
        code('''for m in sorted(set(MODELS) | set(SCALING_MODELS)):
    for f in [f"gates_{m}.png", f"probe_{m}.png", f"sec6_{m}.png", f"scaling_{m}.png", f"gates_zoom_{m}.png",
              f"zoom_{m}/zoom_examples.png"]:
        p = f"{OUT}/{f}"
        if os.path.exists(p):
            print(m, "·", f); display(Image(p, width=1100))'''),
        md("### 6 · Save: download `foveated_results.zip`, copy `foveated/results/*` into the repo's `experiments/results/`, commit"),
        code('''!cd /kaggle/working && rm -f foveated_results.zip && zip -qr foveated_results.zip foveated && ls -la foveated_results.zip
!find {RESULTS} -name "*.json" | sort'''),
    ],
    "07_lora": lora_notebook(colab=False),
    "07_lora_colab": lora_notebook(colab=True),
    "09_compare_all": [
        md("""# 09 · Original DA3 vs all enhancements
Reads the standard result records (`da3.compare`) of every run: the committed ones in
`experiments/results/` plus any attached notebook outputs (`/kaggle/input/*/…/results`). Runs are
only compared when they share weights, datasets, scenes and frame sampling. CPU is enough
(**Accelerator = None**, **Internet = on** for the clone)."""),
        code(SETUP),
        code('''import glob
RESULT_DIRS = ["experiments/results"] + sorted(set(glob.glob("/kaggle/input/*/results") +
                                                  glob.glob("/kaggle/input/*/*/results")))
print(RESULT_DIRS)
dirs = " ".join(RESULT_DIRS)
!python scripts/compare_results.py --dirs {dirs} --out /kaggle/working/comparison.md > /dev/null'''),
        code('''from IPython.display import Markdown, display
display(Markdown(open("/kaggle/working/comparison.md").read()))'''),
        code('''import matplotlib.pyplot as plt
from da3.compare import load_records
from da3.compare.plots import sec6_delta_bars
recs = load_records(*RESULT_DIRS)
fig, axes = plt.subplots(1, 3, figsize=(18, 4))
for ax, lab in zip(axes, ["AUC@3", "AUC@30", "F1 w/o p."]):
    sec6_delta_bars(recs, lab, ax=ax)
plt.tight_layout(); plt.show()'''),
    ],
    "10_lens": LENS_NOTEBOOK,
    "11_zoomnest": None,   # filled below (ZOOMNEST_NOTEBOOK)
}


# ----------------------------------------------------------------------------- 11_zoomnest (enhancement #5)
ZOOMNEST_NOTEBOOK = [
    md("""# 11 · Enhancement 5: ZoomNest, the photographer's zoom as a 3D fovea
Training-free, on the **released** weights (setting **[official]**). Plan, hypotheses, arms, gates and the real-photo
criteria: `docs/ZOOMNEST.md` · constants (**frozen** 2026-11-30, SHA-256 `e6506c9aacd6`): `configs/zoomnest_analysis.yaml`.

**Idea.** #4 (plan v3) measured that DA3's depth detail follows the tokens spent on an object, not pixel sharpness,
and that a pass is self-consistent only at one angular resolution. Where the photographer zoomed, ZoomNest runs DA3 a
second time on that region only, over every photo that sees it, all at one angular resolution (virtual zoom cameras
rendered from the full-resolution photos), and nests that reconstruction into the released one through the cameras
the two levels share. With no zoomed photo it returns the released output bit-identically.

**"+zoom" protocol.** The paper's datasets and frames (ETH3D, DTU, HiRoom; <= 100 frames, seed 42) **plus** a few
zoomed photos per scene: exact virtual telephotos taken from where a frame was (2× and 5×; HiRoom 2× only), fixed once
per dataset in a plan file before any arm runs (protocol v2).

| Part | What | Time (2× T4) |
|---|---|---|
| 0 · checks | unit tests (CPU) + gate Z0 on the GPU | ~10 min |
| 1 · data + plans | DA3-BENCH HiRoom / DTU / ETH3D (ETH3D's GT depth maps stay in the zip), `inspect`, frozen +zoom plans | ~40 min |
| 1b · smoke run | every arm, every step, first scene of each dataset (`zoomnest/smoke`, never read by the gates) | ~30 min |
| 2 · Z1 headroom | `released` + `zoomnest_gtcam` on ETH3D + HiRoom (DA3-Small). **Z1 FAIL = stop** (pre-registered) | ~1 h |
| 3 · Z2–Z4 | every arm on ETH3D / HiRoom / DTU (DA3-Small); F1 / DTU CD for `released`, `zoomnest`, `released_1x` | ~3–4 h |
| 4 · Z5 | DA3-Base: `released` + `zoomnest` | ~2 h |
| 5 · results | `analyse`: gates, tables, `summary.md` | ~1 min |

**Session 2:** attach the latest earlier output, set `RESUME_FROM`, run all. Plans are protocol v2 (ZOOMNEST.md §14)
and never regenerated once they exist. A stopped session resumes: finished arms (`views_*.json`) are skipped. Send
`zoomnest/summary.md` and `zoomnest/gates.json`.
Settings: **GPU T4 ×2** (one works), **Internet on**; ETH3D needs ~25 GB of `/tmp`."""),
    code(SETUP),
    code(OFFICIAL),
    code(RECON_CHECK.replace("__PATH__", "/kaggle/working/open3d_check.json")),
    code(SCORING_ENV.replace("__FULL_MODES__", "pose recon_unposed")),
    md("### Configuration"),
    code('''import torch, shutil, glob, json, time
T0 = time.time()
NB_VERSION = "2026-12-03"   # the cells of this notebook; must match the repo's notebooks/11_zoomnest.ipynb
_repo_nb = "".join("".join(c["source"]) for c in json.load(open("notebooks/11_zoomnest.ipynb"))["cells"])
assert f'NB_VERSION = "{NB_VERSION}"' in _repo_nb, (
    "These notebook cells are older (or newer) than the repo: File > Import Notebook > notebooks/11_zoomnest.ipynb "
    "from the pushed repo, then set RESUME_FROM / STOP_H again")
STOP_H = 11.0      # Kaggle cancels a session at 12 h, or when the weekly GPU quota runs out, and then keeps NO output.
                   # Past STOP_H (hours from here) nothing new starts and a running step is stopped, so the save cell
                   # always runs. Set it to min(11, GPU quota left - 0.5); resume with RESUME_FROM
DATASETS = ["hiroom", "dtu", "eth3d"]     # the +zoom datasets (paper Tab. 2 / 3)
RUN = {"tests": True, "parity": True, "data": True, "inspect": False, "protocol": True, "smoke": False,
       "z1": True, "z2": True, "z5": True, "descriptive": True, "diag": True, "analyse": True}
MAX_SCENES = 0                            # 0 = all scenes (the gates need every scene)
RESUME_FROM = ""                          # output root of an earlier session (Add Input > Your Work > "Copy path")
KEEP_EXPORTS = False                      # harness exports are deleted once their ROI metrics are written
RECON_ARMS = ["released", "zoomnest"]     # also scored by the harness reconstruction (Z2d: F1, DTU CD; ~3 min per scene;
                                          # HiRoom and DTU only: ETH3D's does not fit in 31 GB RAM, fix 10).
                                          # released_1x = the paper protocol, whose F1 / CD the baseline (03_eval) has
Z2_ARMS = ["released", "zoomnest_gtcam", "zoomnest", "zoomnest_x2", "released_hi", "fuse_only", "zoomnest_view",
           "zoomnest_mono", "zoomnest_mixed", "released_1x"]
PROTOCOL_VERSION = 2

OUT = "/kaggle/working/zoomnest"
LOGS = f"{OUT}/logs"
RESULTS = f"{OUT}/results"                # standard result records (commit these)
SMOKE_DIR = f"{OUT}/smoke"                # smoke run (first scene per dataset): never read by the gates
SMOKE_DATASETS = [d for d in DATASETS if d != "hiroom"]   # HiRoom passed all 10 arms on 2026-12-01
DIAG_DIR = f"{OUT}/diag"                  # post-hoc diagnostic (part 4c): never read by the gates
WORK = "/tmp/zn_work"
BENCH = "/tmp/da3bench"
ZIPS = "/tmp/zips"
CONFIG = "configs/zoomnest_analysis.yaml"
LIM = f"_limited{MAX_SCENES}" if MAX_SCENES else ""
NGPU = max(1, torch.cuda.device_count())
import psutil
RAM_GB = psutil.virtual_memory().total / 2**30
FUSION_WORKERS = max(1, min(4, os.cpu_count() or 1, int((RAM_GB - 4) // 10)))
# scoring runs in the background next to two inference processes (ETH3D: ~6 GB each): fewer fusion workers
FUSION_WORKERS_BG = max(1, min(FUSION_WORKERS, int((RAM_GB - 18) // 10)))
for d in (OUT, LOGS, RESULTS, f"{SMOKE_DIR}/results", f"{DIAG_DIR}/results", ZIPS):
    os.makedirs(d, exist_ok=True)
if RESUME_FROM:
    assert os.path.exists(RESUME_FROM), f"RESUME_FROM not found: {RESUME_FROM}"
    src = f"{RESUME_FROM}/zoomnest" if os.path.exists(f"{RESUME_FROM}/zoomnest") else RESUME_FROM
    !cp -rn {src}/* {OUT}/
import hashlib
print("config SHA-256:", hashlib.sha256(open(CONFIG, "rb").read()).hexdigest()[:12], "(frozen: e6506c9aacd6)")
print("GPUs:", NGPU, "| scoring Python:", SCORER, "| modes of RECON_ARMS:", MODES,
      f"| FUSION_WORKERS = {FUSION_WORKERS} (background: {FUSION_WORKERS_BG}) | RAM {RAM_GB:.0f} GB | time budget {STOP_H} h")

def is_done(path):
    try:
        json.load(open(path)); return True
    except Exception:
        return False

class OutOfTime(Exception):
    pass

OUT_OF_TIME = False

def hours():
    return (time.time() - T0) / 3600

def left_s():
    return max(0.0, STOP_H * 3600 - (time.time() - T0))

def sh(cmd, log, timed=True, quiet=False):
    """Run a command, log its output, show the tail (quiet: only on failure), stop the notebook if it fails.
    timed: stopped at STOP_H."""
    try:
        with open(log, "w") as f:
            p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=(left_s() + 1) if timed else None)
    except subprocess.TimeoutExpired:
        raise OutOfTime(f"stopped at the time budget ({hours():.2f} h): {log}")
    if not quiet or p.returncode != 0:
        print("\\n".join(open(log).read().splitlines()[-15:]))
    hint = " = killed by the system, almost always out of RAM: lower FUSION_WORKERS and resume" if p.returncode == -9 else ""
    assert p.returncode == 0, f"failed (exit {p.returncode}{hint}): see {log}"

TIMING_FILE = f"{OUT}/timing.json"        # per arm pair: inference / scoring / ROI-metric seconds (kept across sessions)
TIMING = json.load(open(TIMING_FILE)) if is_done(TIMING_FILE) else []'''),
    md("""### 0 · Checks: unit tests (CPU) and gate Z0 (GPU)
`tests/test_zoomnest.py`: exact virtual views and tiles, depth read along shared-centre rays, ROI from the zoomed
frustum, block Sim(3) recovery, per-view alignment, frame-depth replacement only inside the ROI, the +zoom renderer,
the ROI metrics (fine structure, local Chamfer with ICP), the gate logic, and every arm bit-identical to the released
adapter when no photo is zoomed (tiny random model). Then gate Z0 with the released weights on the GPU."""),
    code('''if RUN["tests"]:
    sh([sys.executable, "-m", "pytest", "-q", "tests/test_zoomnest.py", "tests/test_lens.py", "tests/test_foveated.py",
        "tests/test_compare.py"], f"{LOGS}/pytest.log")
if RUN["parity"]:
    !python scripts/extract_frames.py /kaggle/working/Depth-Anything-3/assets/examples/robot_unitree.mp4 \\
        /kaggle/working/samples/robot_unitree --frames 8 --start 0.1 --end 0.6
    for m in ("da3-small", "da3-base"):
        p = f"{OUT}/parity_{m}_v2.json"     # v2: after the level-2 margin fix (ZOOMNEST.md §14)
        if not is_done(p):
            sh(["python", "scripts/zoomnest_eval.py", "parity", "--weights", f"official:{m}",
                "--images", "/kaggle/working/samples/robot_unitree", "--views", "8", "--out", p], f"{LOGS}/parity_{m}.log")
        chk = json.load(open(p))
        for name, c in chk["checks"].items():
            print(("PASS " if c["pass"] else "FAIL ") + name)
        assert chk["all_pass"], f"gate Z0 failed for {m}: see {p}"
        if not chk["sanity_pass"]:
            print(f"NOTE: a level-2 sanity check failed for {m} (not gate Z0): send {p}")'''),
    md("""### 1 · Data (HF `depth-anything/DA3-BENCH`), dataset check, frozen +zoom plans
- HiRoom (0.7 GB) and DTU (8.9 GB) are extracted. ETH3D (15.1 GB): the zip stays in `/tmp/zips` and everything except
  the full-resolution GT depth maps (38 GB unpacked) is extracted; the GT maps are read from the zip when needed.
- `protocol` writes one plan per dataset from the frozen config: sampled frames, GT cameras, zoomed photos and
  evaluation footprints (ETH3D / HiRoom: frames whose GT surface enters the region; DTU: the region's visible STL
  points). A plan older than protocol v2 is regenerated only if no arm has run on it."""),
    code('''from huggingface_hub import hf_hub_download
import zipfile
ETH3D_ZIP = f"{ZIPS}/eth3d.zip"
if RUN["data"]:
    os.makedirs(BENCH, exist_ok=True)
    for d in DATASETS:
        if d == "eth3d":
            if not os.path.exists(ETH3D_ZIP):
                hf_hub_download("depth-anything/DA3-BENCH", "eth3d.zip", repo_type="dataset", local_dir=ZIPS)
            zf = zipfile.ZipFile(ETH3D_ZIP)
            keep = [i for i in zf.infolist() if "/ground_truth_depth/" not in i.filename.replace("\\\\", "/")]
            if not os.path.exists(f"{BENCH}/eth3d"):
                zf.extractall(BENCH, members=keep)
            print(f"eth3d: extracted {len(keep)} of {len(zf.infolist())} members (GT depth maps stay in the zip)")
        elif not os.path.exists(f"{BENCH}/{d}"):
            z = hf_hub_download("depth-anything/DA3-BENCH", f"{d}.zip", repo_type="dataset", local_dir=ZIPS)
            zipfile.ZipFile(z).extractall(BENCH); os.remove(z)
!du -sh {BENCH}/* 2>/dev/null; df -h /tmp | tail -1'''),
    code('''HARNESS = ["--official-src", OFFICIAL_SRC, "--bench-root", BENCH, "--work-root", WORK]
zip_arg = ["--eth3d-zip", ETH3D_ZIP] if "eth3d" in DATASETS else []
if RUN["inspect"]:
    sh(["python", "scripts/zoomnest_eval.py", "inspect", *HARNESS, "--datasets", *DATASETS, *zip_arg,
        "--out", f"{OUT}/inspect.json"], f"{LOGS}/inspect.log")
if RUN["protocol"]:
    for d in DATASETS:
        p = f"{OUT}/plan_{d}.json"
        if is_done(p):
            v = json.load(open(p)).get("protocol_version", 1)
            if v >= PROTOCOL_VERSION:
                print("plan exists (never re-generated):", p); continue
            ran = glob.glob(f"{OUT}/views_zn_*_{d}*.json")
            assert not ran, f"{p} is protocol v{v} but arms already ran on it: it stays (ZOOMNEST.md §14)"
            print(f"{p}: protocol v{v} -> regenerated as v{PROTOCOL_VERSION} (no arm has run on it)")
        sh(["python", "scripts/zoomnest_eval.py", "protocol", *HARNESS, "--dataset", d, "--config", CONFIG,
            "--max-scenes", str(MAX_SCENES), *(zip_arg if d == "eth3d" else []), "--out", p], f"{LOGS}/protocol_{d}.log")
for d in DATASETS:
    p = f"{OUT}/plan_{d}.json"
    if is_done(p):
        pl = json.load(open(p))
        nz = sum(len(s["zooms"]) for s in pl["scenes"].values())
        ne = sum(len(s["eval"]) for s in pl["scenes"].values())
        print(f"{d}: protocol v{pl.get('protocol_version', 1)}, {len(pl['scenes'])} scenes, {nz} zoomed photos, "
              f"{ne} evaluation regions, skipped: {len(pl['skipped'])}")'''),
    md("""### 1b · Smoke run (off: `RUN["smoke"]`), then the run machinery
The smoke run (every arm and step on one scene per dataset, in `zoomnest/smoke`, never read by the gates) did its job
on HiRoom and DTU (2026-12-01): it found the slow DTU metric. It is off now: an arm that fails is logged and skipped
(retried next session), so one crash no longer ends a session. This cell defines the run machinery: time budget,
inference pairs on the GPUs with scoring in the background, the job lists in priority order."""),
    code('''from da3.enhancements.zoomnest import ZoomNestSpec

KIND_DIR = {"": OUT, "smoke": SMOKE_DIR, "diag": DIAG_DIR}   # gate runs / smoke run / post-hoc diagnostic

def tag_for(m, d, arm, kind=""):
    return f"zn_{m}_{d}{'_' + kind if kind else LIM}__{arm}"

def kind_of(t):
    return "smoke" if "_smoke__" in t else "diag" if "_diag__" in t else ""

def views_path(t):
    return f"{KIND_DIR[kind_of(t)]}/views_{t}.json"

def results_root(kind=""):
    return f"{KIND_DIR[kind]}/results" if kind else RESULTS

def record_path(t, arm):
    return f"{results_root(kind_of(t))}/{'baseline' if arm == 'released_1x' else 'zoomnest'}/{t}.json"

def arm_done(m, d, arm, kind=""):
    """Finished = ROI metrics written and (not the diagnostic) the harness record too, so an arm whose scoring
    failed runs again next session."""
    t = tag_for(m, d, arm, kind)
    return is_done(views_path(t)) and (kind == "diag" or is_done(record_path(t, arm)))

def arm_modes(arm, d, kind=""):
    """Only gate runs score the harness reconstruction (smoke: pose only, the reconstruction is the released code;
    diagnostic: the harness never scores it), and never on ETH3D: its reconstruction scoring does not fit in Kaggle's
    31 GB (killed twice, 2026-12-01 / 02, the second time with one fusion worker and nothing else running; fix 10)."""
    return MODES.split() if arm in RECON_ARMS and not kind and d != "eth3d" else ["pose"]

def bench_cmd(py, m, d, arm, modes, extra, kind=""):
    enh, var = ("baseline", "head") if arm == "released_1x" else ("zoomnest", arm)
    return [py, "scripts/eval_bench.py", "--official-src", OFFICIAL_SRC, "--bench-root", BENCH, "--work-root", WORK,
            "--weights", f"official:{m}", "--datasets", d, "--modes", *modes,
            "--max-scenes", str(1 if kind == "smoke" else MAX_SCENES),
            "--tag", tag_for(m, d, arm, kind), "--enhancement", enh, "--variant", var,
            "--baseline-tag", tag_for(m, d, "released", kind), "--results-root", results_root(kind),
            "--zoomnest", f"arm={arm},plan={OUT}/plan_{d}.json", *extra]

import threading

POST = {"thread": None, "error": None}    # the background scoring of the last inference pair
FAILED = []                               # (tag, reason): an arm that fails is skipped (retried next session), the
                                          # session goes on; listed at the end
Z1_FAIL = False                           # set by part 2: the pre-registered stop, no further gate arm runs

def pair_estimate_s(datasets):
    """Expected inference + scoring time of one arm pair on these datasets (slowest finished gate pair, any
    session) x 1.25."""
    rows = [x for x in TIMING if not x["smoke"] and x.get("kind", "") == "" and "post_s" in x]
    use = [x for x in rows if set(x["datasets"]) & set(datasets)] or rows
    if not use:
        return 1800.0
    return 1.25 * (max(x["inference_s"] for x in use) + max(x["post_s"] for x in use))

def _post(items, rec, kind, workers):
    """Harness scoring, ROI metrics and cleanup of one finished inference pair; runs in a background thread.
    The ROI metrics (what the gates read) run even if the harness scoring fails; that arm runs again next session."""
    try:
        t0 = time.time()
        for m, d, arm, t in items:
            t1 = time.time()
            if kind != "diag":                     # the diagnostic needs only the exports
                try:
                    sh(bench_cmd(SCORER, m, d, arm, arm_modes(arm, d, kind), ["--eval-only", "--fusion-workers",
                                                                           str(workers)], kind),
                       f"{LOGS}/{t}__score.log", quiet=True)
                except OutOfTime:
                    raise
                except Exception as e:
                    FAILED.append((t, f"harness scoring: {e}"))
                    print(f"  FAILED: {t}: {e}", flush=True)
            t2 = time.time()
            try:
                sh(["python", "scripts/zoomnest_eval.py", "views", *HARNESS, "--tag", t, "--plan", f"{OUT}/plan_{d}.json",
                    "--weights", f"official:{m}", *(zip_arg if d == "eth3d" else []),
                    *(["--diag"] if kind == "diag" else []), "--out", views_path(t)], f"{LOGS}/{t}__views.log",
                   quiet=True)
            except OutOfTime:
                raise
            except Exception as e:                 # this arm only: logged, retried next session
                FAILED.append((t, f"ROI metrics: {e}"))
                print(f"  FAILED: {t}: {e}", flush=True)
                continue
            rec["score_s"][t], rec["views_s"][t] = round(t2 - t1), round(time.time() - t2)
            if not KEEP_EXPORTS:
                shutil.rmtree(f"{WORK}/workspace/evaluation/{t}", ignore_errors=True)
            print(f"  scored: {t} (scoring {rec['score_s'][t] / 60:.1f} min, ROI metrics {rec['views_s'][t] / 60:.1f} min;"
                  f" session {hours():.2f} h)", flush=True)
        rec["post_s"] = round(time.time() - t0)
        TIMING.append(rec)
        json.dump(TIMING, open(TIMING_FILE, "w"), indent=1)
    except BaseException as e:                     # re-raised in the notebook by wait_post()
        POST["error"] = e

def wait_post():
    """Wait for the background scoring. The time budget ends the session's work; an arm's failure was already
    logged in FAILED; anything else (a bug of the notebook itself) stops the notebook."""
    global OUT_OF_TIME
    if POST["thread"] is not None:
        POST["thread"].join()
        POST["thread"] = None
    e, POST["error"] = POST["error"], None
    if isinstance(e, OutOfTime):
        OUT_OF_TIME = True
        print("TIME BUDGET:", e, "- the unfinished arms run again next session")
    elif e is not None:
        raise e

def run_jobs(jobs, kind=""):
    """jobs: [(model, dataset, arm)] in priority order; kind: "" gate runs, "smoke", "diag". Up to NGPU arms infer in
    parallel (one GPU each); their scoring + ROI metrics then run in the background while the next pair infers.
    Finished arms are skipped. Respects the time budget. Call wait_post() before reading results."""
    global OUT_OF_TIME
    if Z1_FAIL and kind == "":
        print("not run (Z1 FAIL, pre-registered stop):", len(jobs), "arms")
        return
    todo = []
    for m, d, a in jobs:
        if arm_done(m, d, a, kind):
            print("already done:", tag_for(m, d, a, kind))
        else:
            todo.append((m, d, a))
    for i in range(0, len(todo), NGPU):
        group = todo[i:i + NGPU]
        need = 600.0 if kind == "smoke" else pair_estimate_s([d for _, d, _ in group])
        if OUT_OF_TIME or left_s() < need:
            OUT_OF_TIME = True
            print(f"TIME BUDGET: {hours():.2f} h used of {STOP_H} (next pair needs ~{need / 60:.0f} min); not started here: "
                  + ", ".join(tag_for(m, d, a, kind) for m, d, a in todo[i:]))
            return
        t0, procs = time.time(), []
        for g, (m, d, arm) in enumerate(group):
            t = tag_for(m, d, arm, kind)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            log = open(f"{LOGS}/{t}__infer.log", "w")
            procs.append((m, d, arm, t, subprocess.Popen(bench_cmd("python", m, d, arm, arm_modes(arm, d, kind),
                                                                   ["--infer-only", "--skip-existing"], kind),
                                                         stdout=log, stderr=subprocess.STDOUT, env=env)))
            print(f"[GPU {g}] inference: {t}", flush=True)
        failed = []
        try:
            for m, d, arm, t, p in procs:
                rc = p.wait(timeout=left_s() + 1)
                if rc != 0:
                    failed.append(t)
                    print("".join(open(f"{LOGS}/{t}__infer.log").readlines()[-40:]))      # the traceback, to send
        except subprocess.TimeoutExpired:
            for *_, p in procs:
                p.kill()
            OUT_OF_TIME = True
            print(f"TIME BUDGET reached during inference of {[x[3] for x in procs]}: they run again next session")
            return
        FAILED.extend((t, f"inference: see {LOGS}/{t}__infer.log") for t in failed)
        procs = [x for x in procs if x[3] not in failed]
        if not procs:
            continue
        rec = {"tags": [x[3] for x in procs], "datasets": [x[1] for x in procs], "smoke": kind == "smoke",
               "kind": kind, "inference_s": round(time.time() - t0), "score_s": {}, "views_s": {}}
        print(f"  inferred in {rec['inference_s'] / 60:.1f} min: {rec['tags']} (session {hours():.2f} h of {STOP_H})",
              flush=True)
        wait_post()                                 # the previous pair's scoring finishes before this one's starts
        if OUT_OF_TIME:
            return
        # all fusion workers only if neither this scoring nor the next inference is ETH3D (full-resolution photos):
        # on 2026-12-01 the ETH3D reconstruction scoring with 2 workers next to two HiRoom inferences died at the
        # start of its fusion. The last pair of a list counts as "next unknown" (the next list may start ETH3D).
        nxt = [d for _, d, _ in todo[i + NGPU:i + 2 * NGPU]]
        light = bool(nxt) and "eth3d" not in nxt and "eth3d" not in rec["datasets"]
        rec["workers"] = FUSION_WORKERS if light else FUSION_WORKERS_BG
        POST["thread"] = threading.Thread(target=_post, args=([x[:4] for x in procs], rec, kind, rec["workers"]),
                                          daemon=True)
        POST["thread"].start()

def analyse(out=OUT, results=RESULTS):
    sh(["python", "scripts/zoomnest_eval.py", "analyse", "--out-dir", out, "--results-root", results, "--config", CONFIG],
       f"{LOGS}/analyse{'_smoke' if out == SMOKE_DIR else ''}.log", timed=False)
    return json.load(open(f"{out}/gates.json"))

import math

def fin(x):
    return isinstance(x, (int, float)) and math.isfinite(x)

JOBS = {   # (model, dataset, arm) in priority order; a session that hits its time budget has the first ones
    "z1": [("da3-small", d, a) for d in ("eth3d", "hiroom") if d in DATASETS for a in ("released", "zoomnest_gtcam")],
    "z2": [("da3-small", d, a) for a in ("released", "zoomnest") for d in DATASETS]
          + [("da3-small", d, a) for a in ("zoomnest_x2", "released_hi") for d in DATASETS],
    "z5": [("da3-base", d, a) for a in ("released", "zoomnest") for d in DATASETS],
    "descriptive": [("da3-small", d, a) for a in ("fuse_only", "zoomnest_view", "zoomnest_mono", "zoomnest_mixed",
                                                  "released_1x") for d in DATASETS],
    # post-hoc (2026-12-02, after HiRoom's Z1 runs): Z1's level-2 arm again, with the diagnostic (part 4c)
    "diag": [("da3-small", d, "zoomnest_gtcam") for d in ("hiroom", "eth3d") if d in DATASETS],
}
JOB_KIND = {"diag": "diag"}               # job list -> kind ("" = gate runs)

if RUN["smoke"]:
    run_jobs([("da3-small", d, a) for d in SMOKE_DATASETS for a in Z2_ARMS], kind="smoke")
    wait_post()
    print(f"{'dataset':8s} {'arm':15s} {'fine':>8s} {'AbsRel':>7s} {'localCD':>8s} {'AUC30':>6s} {'tokens':>7s} "
          f"{'L2':>3s} {'fb':>3s} {'s':>5s} nest")
    missing = []
    for p in sorted(glob.glob(f"{SMOKE_DIR}/views_*.json")):
        v = json.load(open(p))
        for r in v["rows"]:
            if not fin(r.get("local_cd" if v["dataset"] == "dtu" else "roi_fine")):
                missing.append(f"{v['dataset']}/{r['scene']} {v['arm']}")
            f = lambda k, fmt: format(r[k], fmt) if fin(r.get(k)) else "-"
            print(f"{v['dataset']:8s} {v['arm']:15s} {f('roi_fine', '.5f'):>8s} {f('roi_absrel', '.4f'):>7s} "
                  f"{f('local_cd', '.3f'):>8s} {f('auc30', '.1f'):>6s} {r['tokens']:7d} {r['n_level2']:3d} "
                  f"{r['fallbacks']:3d} {f('views_s', '.0f'):>5s} {r['nest']}")
    if not OUT_OF_TIME:
        assert not missing, f"smoke run: no ROI metric for {missing}: send this output and {LOGS}/*_smoke__*__views.log"
        analyse(SMOKE_DIR, f"{SMOKE_DIR}/results")
        print("smoke run OK: every arm ran inference, scoring, ROI metrics and the gate analysis (one scene per dataset)")'''),
    md("""### 2 · Z1 headroom: does the nested pass add fine structure when level 1's cameras are perfect?
`released` and `zoomnest_gtcam` on ETH3D + HiRoom (DA3-Small): the ROI fine-structure error ratio must have a 95% CI
upper bound <= 0.90. **FAIL stops #5** (pre-registered); INCONCLUSIVE continues without a headroom claim. Z1 is decided
only once all its runs are complete (never on a part of the scenes).
Each arm: inference (one GPU per arm), then in the background harness scoring (`SCORER`), ROI metrics (`views`) and
cleanup while the next pair infers."""),
    code('''if RUN["z1"]:
    run_jobs(JOBS["z1"])
    wait_post()
    missing = [tag_for(m, d, a) for m, d, a in JOBS["z1"] if not is_done(views_path(tag_for(m, d, a)))]
    if missing:
        print("Z1 not decided in this session, runs missing:", missing, "- resume")
    else:
        z1 = analyse().get("da3-small", {}).get("Z1")
        print("Z1 (headroom):", z1)
        if z1 == "FAIL":      # the pre-registered stop: no further arm runs; the session still saves its output
            Z1_FAIL = True
            print("Z1 FAIL: the pre-registered stop rule ends #5 here (ZOOMNEST.md §7): no further gate arm runs. "
                  "The post-hoc diagnostic (part 4c) still runs; send zoomnest/summary.md and zoomnest/diag/diagnostic.md.")'''),
    md("""### 3 · Z2–Z4 (DA3-Small): `released`, `zoomnest`, then `zoomnest_x2`, `released_hi`
Z2 (primary): `zoomnest` vs `released`: fine-structure error (ETH3D + HiRoom), DTU local Chamfer, ROI AbsRel, and the
paper's F1 / DTU CD (non-inferiority). Z3 (`zoomnest_x2`) and Z4 (vs `released_hi`, same tokens, uniform) only in fixed
sequence. Runs are ordered by importance, so a session that hits its time budget has the gates' arms first."""),
    code('''if RUN["z2"]:
    run_jobs(JOBS["z2"])'''),
    md("""### 4 · Z5 (DA3-Base): `released` and `zoomnest` on every dataset
"More detail for every model" needs Z2 to pass for DA3-Small and DA3-Base (DA3-Large: descriptive, later)."""),
    code('''if RUN["z5"]:
    run_jobs(JOBS["z5"])'''),
    md("""### 4b · Descriptive arms (DA3-Small): ablations and the paper protocol
`fuse_only`, `zoomnest_view`, `zoomnest_mono`, `zoomnest_mixed` (what each part of the method contributes) and
`released_1x` (the paper protocol, no zoomed photos; pose only, its F1 / CD are the baseline's). No gate uses them."""),
    code('''if RUN["descriptive"]:
    run_jobs(JOBS["descriptive"])'''),
    md("""### 4c · Post-hoc diagnostic (descriptive, no gate): where does the level-2 replacement lose detail?
Defined 2026-12-02, after the HiRoom runs of Z1 (ZOOMNEST.md §14): with GT level-1 cameras, the frames whose depth
level 2 replaced lost fine structure (28 of 30 scenes). `zoomnest_gtcam` runs again on HiRoom and ETH3D under its own
tag (`zn_da3-small_<dataset>_diag__zoomnest_gtcam`, folder `zoomnest/diag`, never read by the gates) and `views --diag`
adds, on the same pixels: level 1 vs the arm in the frames, the arm with exact level-2 cameras, every level-2 view on
its own grid before any transfer, and the frames' gradient pairs split into untouched / inside one level-2 view /
across two views (seams) / blend band. It runs also after a Z1 FAIL: it explains the result, it does not change it."""),
    code('''from IPython.display import Markdown, display
if RUN["diag"]:
    run_jobs(JOBS["diag"], kind="diag")
    wait_post()
    if all(arm_done(m, d, a, "diag") for m, d, a in JOBS["diag"]):
        sh(["python", "scripts/zoomnest_eval.py", "diagnose", "--out-dir", DIAG_DIR, "--config", CONFIG],
           f"{LOGS}/diagnose.log", timed=False, quiet=True)
        display(Markdown(open(f"{DIAG_DIR}/diagnostic.md").read()))
    else:
        print("diagnostic not finished in this session: it resumes next session")'''),
    md("### 5 · Results: pre-registered gates, tables"),
    code('''wait_post()
stopped = ("z2", "z5", "descriptive") if Z1_FAIL else ()      # gate lists the pre-registered stop ends
expected = [(JOB_KIND.get(k, ""), j) for k, jobs in JOBS.items() if RUN[k] and k not in stopped for j in jobs]
left = [tag_for(m, d, a, kind) for kind, (m, d, a) in expected if not arm_done(m, d, a, kind)]
print(f"session time {hours():.2f} h; arms still to run: {len(left)}", *left, sep="\\n  ")
for t, why in FAILED:
    print("FAILED (retried next session):", t, "-", why)
if Z1_FAIL:
    print("Z1 FAIL: #5 ends here as pre-registered (no further gate arm runs). The Z1 analysis:")
    if os.path.exists(f"{OUT}/summary.md"):
        display(Markdown(open(f"{OUT}/summary.md").read()))
    if left:
        print("NOT FINISHED: the arms above resume next session (RESUME_FROM = this version's output).")
elif OUT_OF_TIME or left:
    print("NOT FINISHED: the gates are decided only on complete runs. Save Version finishes this session; then attach its "
          "output, set RESUME_FROM to it and Run All again (finished arms are skipped).")
elif RUN["analyse"]:
    print(json.dumps(analyse(), indent=1))
    if os.path.exists(f"{OUT}/summary.md"):
        display(Markdown(open(f"{OUT}/summary.md").read()))'''),
    md("""### Save
The whole `zoomnest/` folder is this version's output (also as `zoomnest_results.zip`). A session that stopped at the
time budget is resumed from it. At the end: copy `zoomnest/results/*` into `experiments/results/` and commit."""),
    code('''!cd /kaggle/working && rm -f zoomnest_results.zip && zip -qr zoomnest_results.zip zoomnest && ls -la zoomnest_results.zip'''),
]
NOTEBOOKS["11_zoomnest"] = ZOOMNEST_NOTEBOOK


# ----------------------------------------------------------------------------- 12_zoom_gs / 13_zoom_mvs (demos 3a / 3b)
# After #5: do the zoomed photos add detail OUTSIDE DA3, with DA3 as the start? Demos, not DA3 enhancements
# (docs/ZOOM_DETAIL.md). Both notebooks share the photo preparation and this small job runner (one job per GPU at a
# time + CPU jobs, dependencies, the session's time budget, finished steps skipped on resume).
_ZD_COMMON = r'''
def is_done(path):
    """A finished step: a complete JSON file, or any other non-empty file."""
    try:
        if str(path).endswith(".json"):
            json.load(open(path)); return True
        return os.path.getsize(path) > 0
    except Exception:
        return False

class OutOfTime(Exception):
    pass

def hours():
    return (time.time() - T0) / 3600

def left_s():
    return max(0.0, STOP_H * 3600 - (time.time() - T0))

def sh(cmd, log, show=15):
    """Run one command now (output in `log`, its last `show` lines shown; 0 = all); stops if it fails or at STOP_H."""
    try:
        with open(log, "w") as f:
            p = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, timeout=left_s() + 1)
    except subprocess.TimeoutExpired:
        raise OutOfTime(f"stopped at the time budget ({hours():.2f} h): {log}")
    lines = open(log).read().splitlines()
    print("\n".join(lines[-show:] if show else lines))
    if p.returncode != 0:   # the failing lines go into the error itself: the error is what the session log shows
        key = [l for l in lines if l.startswith(("FAILED", "ERROR", "E  ")) or "Error" in l or "error:" in l][-25:]
        raise AssertionError(f"failed (exit {p.returncode}): see {log}\n" + "\n".join(key + ["--- last lines:"] + lines[-8:]))

class Job:
    """One step: `cmd` (a list, or a function returning it at launch), finished when `done` exists. gpu=True: runs on
    one GPU (CUDA_VISIBLE_DEVICES); else in a CPU slot. `after`: names of the jobs that must have finished first."""
    def __init__(self, name, cmd, done, gpu=True, after=()):
        self.name, self.cmd, self.done, self.gpu, self.after = name, cmd, done, gpu, tuple(after)

def run_jobs(jobs, cpu_slots=2):
    """Run the unfinished jobs in list order, one per GPU at a time (+ `cpu_slots` CPU jobs), after their dependencies.
    A failed job is reported (log tail) and the jobs needing it are skipped. Returns the failed names.
    At STOP_H the running jobs are stopped and OutOfTime is raised (finished jobs are kept: resume next session)."""
    by = {j.name: j for j in jobs}
    pending = []
    for j in jobs:
        if is_done(j.done):
            print(f"done earlier: {j.name}")
        else:
            pending.append(j)
    running, failed = {}, []
    while pending or running:
        for name, (p, slot, j, f) in list(running.items()):
            if p.poll() is None:
                continue
            f.close()
            del running[name]
            ok = p.returncode == 0 and is_done(j.done)
            print(f"[{hours():.2f} h] " + ("finished" if ok else f"FAILED (exit {p.returncode})") + f": {name}")
            if not ok:
                print("\n".join(open(f"{LOGS}/{name}.log").read().splitlines()[-20:]))
                failed.append(name)
        if left_s() < 30:
            for p, _, _, _ in running.values():
                p.terminate()
            raise OutOfTime(f"time budget reached at {hours():.2f} h; unfinished: "
                            f"{list(running) + [j.name for j in pending]}")
        busy = {slot for p, slot, j, f in running.values() if j.gpu}
        n_cpu = sum(not j.gpu for p, slot, j, f in running.values())
        for j in list(pending):
            deps = [by[d] for d in j.after if d in by]
            if any(d.name in failed for d in deps):
                pending.remove(j)
                failed.append(j.name)
                print(f"skipped (a step it needs failed): {j.name}")
                continue
            if not all(is_done(d.done) for d in deps):
                continue
            env = dict(os.environ)
            if j.gpu:
                free = [g for g in range(NGPU) if g not in busy]
                if not free:
                    continue
                slot = free[0]
                busy.add(slot)
                env["CUDA_VISIBLE_DEVICES"] = str(slot)
            else:
                if n_cpu >= cpu_slots:
                    continue
                slot = None
                n_cpu += 1
            cmd = [str(c) for c in (j.cmd() if callable(j.cmd) else j.cmd)]
            f = open(f"{LOGS}/{j.name}.log", "w")
            running[j.name] = (subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env), slot, j, f)
            pending.remove(j)
            print(f"[{hours():.2f} h] started {j.name}" + (f" on GPU {slot}" if j.gpu else " (CPU)"), flush=True)
        time.sleep(5)
    return failed'''


_ZD_PHOTOS_DOC = r'''PHOTOS = ""            # the Fountain_Zoom photos (46 iPhone JPEGs with EXIF); "" = the folder under /kaggle/input
                       # that holds IMG_4877 (Add Input > your Fountain_Zoom dataset)'''
_ZD_PHOTOS_FIND = r'''if not PHOTOS:
    _hits = sorted(glob.glob("/kaggle/input/**/IMG_4877.*", recursive=True))
    assert _hits, "no IMG_4877 under /kaggle/input: attach the Fountain_Zoom photos (Add Input) or set PHOTOS"
    PHOTOS = os.path.dirname(_hits[0])'''


def _zd_config(nb: str, out: str, extra: str, version: str, photos_doc: str = _ZD_PHOTOS_DOC,
               photos_find: str = _ZD_PHOTOS_FIND) -> str:
    """Configuration cell of notebooks 12 / 13 / 14: version guard, settings, resume, photo folder, the runner.
    `version`: this notebook's NB_VERSION (bump it whenever its cells change; the other notebooks keep their own).
    `photos_doc` / `photos_find`: the PHOTOS setting and how an empty one is found under /kaggle/input."""
    return r'''import torch, json, glob, time, subprocess
from IPython.display import Image, Markdown, display
T0 = time.time()
NB_VERSION = "__VERSION__"   # the cells of this notebook; must match the repo's notebooks/__NB__.ipynb
_repo_nb = "".join("".join(c["source"]) for c in json.load(open("notebooks/__NB__.ipynb"))["cells"])
assert f'NB_VERSION = "{NB_VERSION}"' in _repo_nb, (
    "These notebook cells are older (or newer) than the repo: File > Import Notebook > notebooks/__NB__.ipynb")
STOP_H = 11.0          # Kaggle cancels a session at 12 h and then keeps NO output: past STOP_H (hours from here) nothing
                       # new starts and running steps are stopped, so the save cell always runs. Resume with RESUME_FROM
__PHOTOS_DOC__
MODEL = "da3-large"    # DA3 start, released weights (Large: the best cameras on these photos, LENS.md §10; CC BY-NC)
DA3_MODE = "orient"    # "orient" = every photo at 504 px, native aspect (the released pass); "lens" = P1 (LENS.md)
MAX_SIZE = 1600        # working copies: longest side in pixels (= training / MVS / test resolution)
__EXTRA__
RESUME_FROM = ""       # output of an earlier session of this notebook (Add Input > Your Work > "Copy path")
OUT = "__OUT__"
WORK = "/tmp/zoomdetail"   # prepared photos: re-made every session (deterministic), never in the output
LOGS = f"{OUT}/logs"
PY = sys.executable
Z = "scripts/zoom_detail.py"
NGPU = max(1, torch.cuda.device_count())
D = lambda *p: os.path.join(OUT, *p)
os.makedirs(LOGS, exist_ok=True)
if RESUME_FROM:
    assert os.path.exists(RESUME_FROM), f"RESUME_FROM not found: {RESUME_FROM}"
    _src = f"{RESUME_FROM}/{os.path.basename(OUT)}" if os.path.exists(f"{RESUME_FROM}/{os.path.basename(OUT)}") else RESUME_FROM
    !cp -rn {_src}/* {OUT}/
__PHOTOS_FIND__
print("photos:", PHOTOS, "| GPUs:", NGPU, "| model:", MODEL, DA3_MODE, "| time budget", STOP_H, "h")
OUT_OF_TIME = False
'''.replace("__NB__", nb).replace("__OUT__", out).replace("__EXTRA__", extra.strip("\n")).replace(
        "__VERSION__", version).replace("__PHOTOS_DOC__", photos_doc).replace(
        "__PHOTOS_FIND__", photos_find) + _ZD_COMMON


_ZD_PREPARE_MD = """### Photos: working copies, EXIF intrinsics, the fixed hold-out
Every photo is oriented, downscaled to `MAX_SIZE` on its longest side and saved as PNG (also the ground truth of the
test views). Intrinsics from EXIF (`FocalLengthIn35mmFilm`, principal point at the centre), held fixed everywhere.
Held out (fixed 2026-11-30, never trained on): the 2× photos **IMG_4877**, **IMG_4883** (the test views) and their
same-spot 0.5× partners IMG_4878, IMG_4884. Subsets: `train` = the other 42 photos, `nozoom` = `train` without its 2×
photos (38), `all` = 46 (evaluation cameras only)."""

_ZD_PREPARE = r'''sh([PY, Z, "prepare", "--photos", PHOTOS, "--work", WORK, "--max-size", MAX_SIZE], f"{LOGS}/prepare.log", show=0)'''

_ZD_SAVE_MD = """### Save
The whole `{out}/` folder is this version's output (resume: attach it, set `RESUME_FROM`, Run All). Send
`{out}_results.zip` (summaries, panels, per-view scores, logs; no point clouds / Gaussians: those stay downloadable in
the output)."""

ZOOM_GS_NOTEBOOK = [
    md("""# 12 · Demo 3a: Gaussian Splatting started from DA3, with / without the zoomed photos
**Not an enhancement of DA3** (#5 ZoomNest closed at gate Z1: DA3 itself turns no extra pixels into finer depth).
Question: do the zoomed photos add detail **outside** DA3 when DA3 gives the start (cameras + points)? Standard 3D
Gaussian Splatting (gsplat) on the Fountain_Zoom photos. Released DA3 weights run by us: setting **[official]**.
Plan, metrics, what can be claimed: `docs/ZOOM_DETAIL.md`. Runs in parallel with `13_zoom_mvs` (demo 3b).

| arm | start (cameras + points) | trained on |
|---|---|---|
| `gs_da3` | DA3 on the 42 training photos | 42 photos (34 × 1×, 4 × 2×, 4 × 0.5×) |
| `gs_da3_nozoom` | DA3 on the 38 non-zoomed photos | 38 photos (no 2×) |
| `gs_colmap` | COLMAP SfM on the 42 photos (EXIF focal fixed) | 42 photos |
| `da3_points` | DA3's points as Gaussians, no training | (reference) |
| `gs_colmap_nozoom` *(exploratory)* | COLMAP SfM on the 38 non-zoomed photos | 38 photos (no 2×) |
| `gs_da3_po` *(exploratory)* | as `gs_da3`, strong camera correction | 42 photos |
| `gs_da3_nozoom_po` *(exploratory)* | as `gs_da3_nozoom`, strong camera correction | 38 photos (no 2×) |
| `gs_colmap_1x` *(exploratory)* | COLMAP SfM on the 34 1× photos | 34 photos (no 2×, no 0.5×) |
| `gs_colmap_1x2x` *(exploratory)* | COLMAP SfM on the 1× + 2× photos | 38 photos (34 × 1×, 4 × 2×) |
| `gs_colmap_1xv2x` *(exploratory)* | COLMAP SfM on the 1× + virtual 2× views | 38 photos (34 × 1×, 4 × virtual 2×) |

Same recipe for every trained arm (15k steps, gsplat's densification, anti-aliased rasterisation, per-photo camera
refinement).

**Exploratory arms** (added 2026-12-04 after the first run; rules stated before they ran: `docs/ZOOM_DETAIL.md`
§5b / §5c).
- The first run found DA3's cameras about 1° off (floaters).
- `gs_colmap_nozoom` asks whether 3DGS uses the 2× photos when the cameras are good.
- The `_po` arms correct DA3's cameras much harder: one Adam per photo, lr 1e-3 → 1e-5 instead of 2e-5 → 2e-6.
- The `1x` arms leave the 0.5× (ultrawide) photos out.
- A *virtual 2×* view is the same-spot 0.5× photo warped (full resolution) to the real 2× photo's framing and focal
  length. Same count and framing as the real 2× photos, but only the detail a wide photo has.

**Resume from the first run:** attach its output and set `RESUME_FROM`. Only the new arms run, ~2 h.

**Test:** the held-out 2× photos IMG_4877 / IMG_4883 (+ the 0.5× IMG_4878 / IMG_4884): COLMAP on all 46
photos gives their cameras, aligned into each arm (Sim(3) on the shared training cameras), then refined with the
Gaussians frozen; PSNR / SSIM / LPIPS. 2 test views: descriptive, no statistics.

| step | time (2× T4) |
|---|---|
| install, gsplat CUDA compile (once), tests | ~15-20 min |
| photos; COLMAP SfM `all` + `train` (CPU, background) ‖ DA3 passes (GPU) | ~20 min |
| 3 trainings, 2 at a time (+ `da3_points`), test views | ~1.5-2.5 h |
| exploratory: virtual 2× views, SfM `nozoom` / `1x` / `1x2x` / `1xv2x` (CPU) ‖ 6 trainings, test views | ~2 h |
| report, panels, fly-through video | ~5 min |

Settings: **GPU T4 ×2** (one works, slower), **Internet on**, the Fountain_Zoom photos attached as input."""),
    code(SETUP),
    md("### Configuration"),
    code(_zd_config("12_zoom_gs", "/kaggle/working/zoom_gs", r'''
STEPS = 15000          # 3DGS iterations of every trained arm
ARMS = ["gs_da3", "gs_da3_nozoom", "gs_colmap", "da3_points"]
EXPLORATORY = True     # + the arms added after the first run (ZOOM_DETAIL.md §5b / §5c); a resumed session runs these
if EXPLORATORY:
    ARMS += ["gs_da3_po", "gs_da3_nozoom_po", "gs_colmap_nozoom", "gs_colmap_1x", "gs_colmap_1x2x", "gs_colmap_1xv2x"]
PO_ARGS = ["--pose-lr", 1e-3, "--pose-lr-final", 1e-5, "--pose-per-camera"]   # strong camera correction (_po arms)
VIDEO = True           # fly-through along the 1x photos into a held-out 2x view, the VIDEO_ARMS side by side
VIDEO_ARMS = ["gs_da3", "gs_da3_nozoom", "gs_colmap", "gs_da3_po", "gs_colmap_1x2x", "gs_colmap_1xv2x"]
''', "2026-12-04c")),
    md("""### Install: gsplat (CUDA kernels compiled once, here), LPIPS, pycolmap (CPU); unit tests
gsplat compiles its CUDA kernels on first use (~10 min, only for this GPU's architecture); the training processes
reuse the compiled kernels. The tests include a short gsplat training on the GPU."""),
    code(r'''os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
os.environ["PATH"] = f"{os.environ['CUDA_HOME']}/bin:" + os.environ["PATH"]
_cap = torch.cuda.get_device_capability(0)
os.environ["TORCH_CUDA_ARCH_LIST"] = f"{_cap[0]}.{_cap[1]}"   # compile for this GPU only (T4: 7.5)
os.environ["MAX_JOBS"] = str(os.cpu_count() or 4)
!nvcc --version | tail -1
!pip install -q ninja jaxtyping rich lpips pycolmap gsplat
t = time.time()
import gsplat
from gsplat import rasterization
_K = torch.tensor([[[50.0, 0, 32], [0, 50.0, 32], [0, 0, 1]]], device="cuda")
_img, _alpha, _ = rasterization(torch.tensor([[0.0, 0.0, 3.0]], device="cuda"), torch.tensor([[1.0, 0, 0, 0]], device="cuda"),
                                torch.full((1, 3), 0.1, device="cuda"), torch.ones(1, device="cuda"),
                                torch.ones(1, 3, device="cuda"), torch.eye(4, device="cuda")[None], _K, 64, 64)
print(f"gsplat {gsplat.__version__}: CUDA kernels ready in {time.time() - t:.0f} s (centre alpha {float(_alpha[0, 32, 32, 0]):.2f})")
import lpips
lpips.LPIPS(net="alex", verbose=False)   # the AlexNet weights, downloaded once
del _img, _alpha
torch.cuda.empty_cache()
sh([PY, "-m", "pytest", "-q", "-rfE", "--tb=line", "tests/test_zoomdetail.py"], f"{LOGS}/pytest.log", show=8)'''),
    md(_ZD_PREPARE_MD),
    code(_ZD_PREPARE),
    md("""### Run: COLMAP SfM, DA3 passes, the trainings, the test views
One job per GPU at a time; SfM on the CPU in the background. `sfm_all` (all 46 photos) only gives the test views'
start cameras. `--max-minutes` stops a training early only if the session's budget runs out (then `steps_done` <
`STEPS` in the report). Finished jobs are skipped when resumed."""),
    code(r'''TRAIN_ARGS = {
    "gs_da3": (["--subset", "train", "--init", f"da3:{D('da3_train')}", "--steps", STEPS], ["da3_train"]),
    "gs_da3_nozoom": (["--subset", "nozoom", "--init", f"da3:{D('da3_nozoom')}", "--steps", STEPS], ["da3_nozoom"]),
    "gs_colmap": (["--subset", "train", "--init", f"colmap:{D('sfm_train')}", "--steps", STEPS], ["sfm_train"]),
    "da3_points": (["--subset", "train", "--init", f"da3:{D('da3_train')}", "--steps", 0, "--sh-degree", 0,
                    "--init-opacity", 0.9, "--max-init", 3_000_000], ["da3_train"]),
    # exploratory (§5b): the DA3 starts with strong camera correction; the COLMAP start without the 2x photos (own SfM)
    "gs_da3_po": (["--subset", "train", "--init", f"da3:{D('da3_train')}", "--steps", STEPS, *PO_ARGS], ["da3_train"]),
    "gs_da3_nozoom_po": (["--subset", "nozoom", "--init", f"da3:{D('da3_nozoom')}", "--steps", STEPS, *PO_ARGS],
                         ["da3_nozoom"]),
    "gs_colmap_nozoom": (["--subset", "nozoom", "--init", f"colmap:{D('sfm_nozoom')}", "--steps", STEPS], ["sfm_nozoom"]),
    # exploratory (§5c): no 0.5x photo at all; real vs virtual 2x photos (each arm on its own SfM)
    "gs_colmap_1x": (["--subset", "1x", "--init", f"colmap:{D('sfm_1x')}", "--steps", STEPS], ["sfm_1x"]),
    "gs_colmap_1x2x": (["--subset", "1x2x", "--init", f"colmap:{D('sfm_1x2x')}", "--steps", STEPS], ["sfm_1x2x"]),
    "gs_colmap_1xv2x": (["--subset", "1xv2x", "--init", f"colmap:{D('sfm_1xv2x')}", "--steps", STEPS],
                        ["sfm_1xv2x", "virtual"]),
}
SFM = ["train", "all"] + [s for s in ("nozoom", "1x", "1x2x", "1xv2x") if f"gs_colmap_{s}" in ARMS]
jobs = [Job(f"sfm_{s}", [PY, Z, "sfm", "--work", WORK, "--subset", s, "--out", D(f"sfm_{s}")],
            D(f"sfm_{s}", "model.json"), gpu=False, after=["virtual"] if s == "1xv2x" else []) for s in SFM]
if "gs_colmap_1xv2x" in ARMS:   # virtual 2x views into the (per-session) photo folder: re-made every session, seconds
    jobs.append(Job("virtual", [PY, Z, "virtual", "--work", WORK, "--sfm", D("sfm_train"), "--record", D("virtual.json")],
                    f"{WORK}/virtual.json", gpu=False, after=["sfm_train"]))
jobs += [Job(f"da3_{s}", [PY, Z, "da3", "--work", WORK, "--subset", s, "--out", D(f"da3_{s}"), "--weights",
                          f"official:{MODEL}", "--mode", DA3_MODE], D(f"da3_{s}", "cameras.json")) for s in ("train", "nozoom")]
for arm in ARMS:
    args, deps = TRAIN_ARGS[arm]
    jobs.append(Job(f"train_{arm}", lambda args=args, arm=arm: [PY, Z, "gs-train", "--work", WORK, *args, "--out", D(arm),
                                                                "--max-minutes", f"{max(10.0, left_s() / 60 - 45):.0f}"],
                    D(arm, "train.json"), after=deps))
    jobs.append(Job(f"eval_{arm}", [PY, Z, "gs-eval", "--work", WORK, "--arm-dir", D(arm), "--eval-sfm", D("sfm_all")],
                    D(arm, "eval", "eval.json"), after=[f"train_{arm}", "sfm_all"]))
try:
    FAILED = run_jobs(jobs)
except OutOfTime as e:
    OUT_OF_TIME, FAILED = True, []
    print("NOT FINISHED:", e)
for s in SFM:
    if is_done(D(f"sfm_{s}", "model.json")):
        m = json.load(open(D(f"sfm_{s}", "model.json")))
        print(f"COLMAP {s}: {m['registered']} / {m['total']} photos registered, unregistered {m['unregistered']}")
if is_done(D("virtual.json")):
    for p in json.load(open(D("virtual.json")))["pairs"]:
        print(f"virtual 2x of {p['zoomed']} from {p['wide']}: centres {p['baseline_rel']:.1%} of the depth apart, "
              f"re-aimed {p['aim_change_deg']:.1f} deg, {p['coverage']:.1%} inside, upsampled {p['upsampling']:.2f}x")
for s in ("train", "nozoom"):
    if is_done(D(f"da3_{s}", "cameras.json")):
        c = json.load(open(D(f"da3_{s}", "cameras.json")))
        print(f"DA3 {s}: {len(c['stems'])} photos, {c['points']} points, {c['forward_s']:.0f} s")
print("failed:", FAILED or "none", f"| {hours():.2f} h")'''),
    md("""### Report: scores on the held-out photos, panels (photo | arms, full view and centre crop), video"""),
    code(r'''ARM_ARGS = [f"{a}={D(a)}" for a in ARMS if is_done(D(a, "eval", "eval.json"))]
if ARM_ARGS and left_s() > 120:          # the report takes ~1 min; without time left the save cell still runs
    sh([PY, Z, "gs-report", "--work", WORK, "--arm", *ARM_ARGS, "--out", D("report")], f"{LOGS}/report.log", show=1)
    display(Markdown(open(D("report", "summary.md")).read()))
    for p in sorted(glob.glob(D("report", "panel_*.png"))):
        print(os.path.basename(p))
        display(Image(p, width=1400))
    VIDEO_ARGS = [f"{a}={D(a)}" for a in VIDEO_ARMS if a in ARMS and is_done(D(a, "eval", "eval.json"))]
    if VIDEO and VIDEO_ARGS and left_s() > 900:
        sh([PY, Z, "gs-video", "--work", WORK, "--arm", *VIDEO_ARGS, "--out", D("report", "flythrough.mp4"),
            "--width", 480], f"{LOGS}/video.log", show=3)
else:
    print("no evaluated arm yet" if not ARM_ARGS else "no time left in this session: report next session")'''),
    md(_ZD_SAVE_MD.format(out="zoom_gs")),
    code(r'''!cd /kaggle/working && rm -f zoom_gs_results.zip && zip -qr zoom_gs_results.zip zoom_gs -x "*.ply" "*.npz" "*.db" "*/sparse/*" "*/model/*" && ls -la zoom_gs_results.zip
!du -sh /kaggle/working/zoom_gs'''),
]
NOTEBOOKS["12_zoom_gs"] = ZOOM_GS_NOTEBOOK

ZOOM_MVS_NOTEBOOK = [
    md("""# 13 · Demo 3b: COLMAP multi-view stereo with / without the zoomed photos, vs DA3's point cloud
**Not an enhancement of DA3** (#5 ZoomNest closed at gate Z1). Question: does classical multi-view stereo on the
full-resolution photos turn the zoomed photos into finer geometry, and how does that compare with DA3's own cloud?
Released DA3 weights run by us: setting **[official]**. Plan, metric, what can be claimed: `docs/ZOOM_DETAIL.md` §4.
Runs in parallel with `12_zoom_gs` (demo 3a).

| arm | geometry | photos |
|---|---|---|
| `mvs` | COLMAP SfM (EXIF focal fixed) + PatchMatch stereo + fusion | 42 training photos (with the 2×) |
| `mvs_nozoom` | the same | 38 (no 2×) |
| `da3` | DA3's depth maps as points (conf. ≥ median) | 42 |
| `da3_nozoom` | the same | 38 |

**Test, without ground truth (warp test):** every arm's points, aligned into the frame of COLMAP on all 46 photos, are
rendered into the held-out 2× photos IMG_4877 / IMG_4883; the 4 training photos that see most of the same points are
warped into them through that geometry (visibility-tested). Error = 1 − SSIM (grey, 7 × 7) against the real photo,
on the pixels every arm covers: the better the geometry, the better the warped photo lines up. Plus point density in
the detail region. Descriptive (2 views × 4 sources).

| step | time (2× T4) |
|---|---|
| pycolmap with CUDA (else a Python 3.12 side environment), tests | ~5-10 min |
| photos; SfM `train` / `nozoom` / `all`; DA3 passes | ~20 min |
| PatchMatch stereo + fusion, `train` ‖ `nozoom` on the two GPUs | ~45-90 min |
| warp test, panels | ~10 min |

Settings: **GPU T4 ×2** (one works, slower), **Internet on**, the Fountain_Zoom photos attached as input."""),
    code(SETUP),
    md("### Configuration"),
    code(_zd_config("13_zoom_mvs", "/kaggle/working/zoom_mvs", r'''
MAX_IMAGE_SIZE = -1    # PatchMatch resolution (-1 = MAX_SIZE, the prepared photos)
MESH = False           # also Poisson meshes of the MVS clouds (CPU, 10-30 min each; for Blender only, never scored)
SOURCES = 4            # training photos warped into each held-out photo
''', "2026-12-04")),
    md("""### Install: pycolmap with CUDA (PatchMatch stereo needs it); unit tests
`pycolmap-cuda12` in this Python; if it has no CUDA build here, a Python 3.12 side environment runs COLMAP (SfM and
stereo) and everything else stays in this Python."""),
    code(r'''def colmap_cuda(py):
    r = subprocess.run([py, "-c", "import pycolmap; print(pycolmap.__version__, bool(pycolmap.has_cuda))"],
                       capture_output=True, text=True)
    print(f"{py}: pycolmap", r.stdout.strip() or r.stderr.strip()[-400:])
    return r.returncode == 0 and r.stdout.strip().endswith("True")

COLMAP_PY = PY
!pip uninstall -q -y pycolmap 2>/dev/null
!pip install -q pycolmap-cuda12
if not colmap_cuda(COLMAP_PY):
    print("no CUDA pycolmap for this Python: Python 3.12 side environment for COLMAP (~3 min)")
    COLMAP_PY = "/tmp/py312cm/bin/python"
    !pip install -q uv
    !uv python install 3.12
    if not os.path.exists(COLMAP_PY):
        !uv venv /tmp/py312cm --python 3.12
    !uv pip install -q --python {COLMAP_PY} torch --index-url https://download.pytorch.org/whl/cpu
    !uv pip install -q --python {COLMAP_PY} numpy scipy opencv-python-headless pillow plyfile einops safetensors omegaconf PyYAML huggingface_hub pycolmap-cuda12
    assert colmap_cuda(COLMAP_PY), "no CUDA build of pycolmap in either Python: PatchMatch cannot run. Send this cell's output."
print("COLMAP runs in:", COLMAP_PY)
sh([PY, "-m", "pytest", "-q", "-rfE", "--tb=line", "tests/test_zoomdetail.py"], f"{LOGS}/pytest.log", show=8)'''),
    md(_ZD_PREPARE_MD),
    code(_ZD_PREPARE),
    md("""### Run: SfM (CPU slots; COLMAP's SIFT may use the GPUs), DA3 passes, PatchMatch stereo + fusion
`train` and `nozoom` are each reconstructed from their own SfM (the photos an arm may use, nothing else). The stereo
workspaces (image copies, depth maps) live in `/tmp` and are deleted after fusion; `fused.ply` stays."""),
    code(r'''jobs = [Job(f"sfm_{s}", [COLMAP_PY, Z, "sfm", "--work", WORK, "--subset", s, "--out", D(f"sfm_{s}")],
            D(f"sfm_{s}", "model.json"), gpu=False) for s in ("train", "nozoom", "all")]
jobs += [Job(f"da3_{s}", [PY, Z, "da3", "--work", WORK, "--subset", s, "--out", D(f"da3_{s}"), "--weights",
                          f"official:{MODEL}", "--mode", DA3_MODE], D(f"da3_{s}", "cameras.json")) for s in ("train", "nozoom")]
jobs += [Job(f"mvs_{s}", [COLMAP_PY, Z, "dense", "--sfm", D(f"sfm_{s}"), "--out", D(f"mvs_{s}"), "--workspace",
                          f"/tmp/mvs_{s}", "--max-image-size", MAX_IMAGE_SIZE, *(["--poisson"] if MESH else [])],
             D(f"mvs_{s}", "dense.json"), after=[f"sfm_{s}"]) for s in ("train", "nozoom")]
try:
    FAILED = run_jobs(jobs)
except OutOfTime as e:
    OUT_OF_TIME, FAILED = True, []
    print("NOT FINISHED:", e)
for s in ("train", "nozoom", "all"):
    if is_done(D(f"sfm_{s}", "model.json")):
        m = json.load(open(D(f"sfm_{s}", "model.json")))
        print(f"COLMAP {s}: {m['registered']} / {m['total']} photos registered, unregistered {m['unregistered']}, "
              f"pycolmap {m['pycolmap']} (CUDA {m['cuda']})")
for s in ("train", "nozoom"):
    if is_done(D(f"mvs_{s}", "dense.json")):
        d = json.load(open(D(f"mvs_{s}", "dense.json")))
        print(f"MVS {s}: {d['points']} fused points, {d['time_s']}")
print("failed:", FAILED or "none", f"| {hours():.2f} h")'''),
    md("""### Warp test on the held-out 2× photos, panels (photo | each arm's points rendered | centre crops | depth)
`report/aligned/<arm>.ply`: every arm in the same frame (COLMAP on all photos), for MeshLab / Blender."""),
    code(r'''ARMS = {"mvs": f"mvs:{D('mvs_train')}", "mvs_nozoom": f"mvs:{D('mvs_nozoom')}",
        "da3": f"da3:{D('da3_train')}", "da3_nozoom": f"da3:{D('da3_nozoom')}"}
ready = {"mvs": D("mvs_train", "dense.json"), "mvs_nozoom": D("mvs_nozoom", "dense.json"),
         "da3": D("da3_train", "cameras.json"), "da3_nozoom": D("da3_nozoom", "cameras.json")}
ARM_ARGS = [f"{a}={s}" for a, s in ARMS.items() if is_done(ready[a])]
if ARM_ARGS and is_done(D("sfm_all", "model.json")) and left_s() > 1200:   # ~10 min; else the save cell still runs
    sh([PY, Z, "mvs-eval", "--work", WORK, "--eval-sfm", D("sfm_all"), "--arm", *ARM_ARGS, "--out", D("report"),
        "--sources", SOURCES], f"{LOGS}/mvs_eval.log", show=12)
    display(Markdown(open(D("report", "summary.md")).read()))
    for p in sorted(glob.glob(D("report", "panel_*.png"))):
        print(os.path.basename(p))
        display(Image(p, width=1400))
else:
    print("not ready: arms", ARM_ARGS, "| evaluation model", is_done(D("sfm_all", "model.json")))'''),
    md(_ZD_SAVE_MD.format(out="zoom_mvs")),
    code(r'''!cd /kaggle/working && rm -f zoom_mvs_results.zip && zip -qr zoom_mvs_results.zip zoom_mvs -x "*.ply" "*.npz" "*.db" "*/sparse/*" "*/model/*" && ls -la zoom_mvs_results.zip
!du -sh /kaggle/working/zoom_mvs'''),
]
NOTEBOOKS["13_zoom_mvs"] = ZOOM_MVS_NOTEBOOK

# ----------------------------------------------------------------------------- 14_far_zoom (demo 3c)
# A new photo set after 3a / 3b: far photos of a fountain + zoomed photos of a few details + close-range reference photos
# (docs/FAR_ZOOM.md). 3DGS, MVS and DA3 with / without the zoomed photos and with virtual zoom views; the same job runner.
_FZ_PHOTOS_DOC = r'''PHOTOS = ""            # the far + zoom photo set: far/, zoom/<detail>/, reference/<detail>/ (iPhone JPEGs with EXIF,
                       # docs/FAR_ZOOM.md §4); "" = the folder under /kaggle/input that holds far/ and zoom/'''
_FZ_PHOTOS_FIND = r'''if not PHOTOS:
    _hits = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/far", recursive=True)
                    if os.path.isdir(p) and os.path.isdir(os.path.join(os.path.dirname(p), "zoom"))})
    assert len(_hits) == 1, f"need one folder with far/ and zoom/ under /kaggle/input (found {_hits}): Add Input, or set PHOTOS"
    PHOTOS = _hits[0]'''

FAR_ZOOM_NOTEBOOK = [
    md("""# 14 · Demo 3c: far photos + zoomed photos of details
**Not an enhancement of DA3** (a demo, like 3a / 3b; every method used is published). The use case: a fountain
photographed from far away (its details only a few pixels wide), plus 2× / 5× photos of a few details. Do the zoomed
photos make the details better, and is that the zoom's optical detail or just more views of the detail? Released DA3
weights run by us: setting **[official]**. Plan, capture checklist, rules stated before the capture: `docs/FAR_ZOOM.md`.

| arm | photos | method |
|---|---|---|
| `gs_far` / `mvs_far` / `da3_far` | far photos (ring + the 1× photo of every ladder spot) | 3DGS (COLMAP start) / COLMAP stereo / DA3's cloud |
| `gs_farzoom` / `mvs_farzoom` / `da3_farzoom` | + the zoomed training photos (2×, 5×) | the same |
| `gs_farvzoom` / `mvs_farvzoom` / `da3_farvzoom` | + *enlarged far photos*: every zoomed photo's camera and framing, pixels from the same-spot far photo's working copy (no new detail) | the same |
| `gs_farczoom` | + *crops of the full-resolution far photos* (the detail a far photo has before downscaling) | 3DGS |
| `da3_farzoom_lens` *(exploratory)* | as `da3_farzoom`, P1 (EXIF zoom, LENS.md) | DA3 |

**Tests** (FAR_ZOOM.md §6-7):
- **3DGS:** the held-out zoomed photos (per detail and lens the middle one by name), LPIPS, exact sign test.
  - G1: `gs_farzoom` vs `gs_far`.
  - G2: `gs_farzoom` vs `gs_farvzoom`.
  - Far check on 2 held-out far photos.
- **Geometry:** every cloud against COLMAP stereo on the close-range reference photos (never used by any arm), inside
  each detail's box, F-score at 1% of the box diagonal after ICP.
  - G3: `mvs_farzoom` vs `mvs_far`.
  - G4: `da3_farzoom` vs `da3_far`.
  - `…v`: the same against the enlarged far photos.

| step | time (2× T4, both parts) |
|---|---|
| install (gsplat CUDA compile, pycolmap with CUDA), tests | ~15-20 min |
| photos; COLMAP SfM `all` / `far` / `farzoom` (CPU slots), virtual views, SfM of the virtual subsets | ~30-60 min |
| DA3 passes (4, GPU) ‖ reference stereo | ~1-1.5 h |
| 4 trainings + test views ‖ 3 stereo runs (two GPUs) | ~3-4 h |
| reports | ~15-30 min |

**Two accounts in parallel:** run one copy with `PARTS = ["gs"]` and one with `PARTS = ["geom"]` (the same photos;
each redoes the shared SfM). Settings: **GPU T4 ×2**, **Internet on**, the photo set attached as input."""),
    code(SETUP),
    md("### Configuration"),
    code(_zd_config("14_far_zoom", "/kaggle/working/far_zoom", r'''
PARTS = ["gs", "geom"]  # "gs": the 3DGS arms (G1, G2); "geom": MVS / DA3 clouds vs the reference (G3, G4)
REF_MAX_SIZE = 2400    # working copies of the close-range reference photos (a finer pseudo ground truth)
STEPS = 15000          # 3DGS iterations of every trained arm
GS_ARMS = ["gs_far", "gs_farzoom", "gs_farvzoom", "gs_farczoom"]
DA3_ARMS = ["da3_far", "da3_farzoom", "da3_farvzoom", "da3_farzoom_lens"]   # _lens: P1, exploratory (may run out of memory)
MVS_ARMS = ["mvs_far", "mvs_farzoom", "mvs_farvzoom"]
DA3_MAX_POINTS = 8_000_000   # DA3's cloud is scored at the details: keep it dense
WARP = False           # + 3b's GT-free warp test on the held-out zoomed photos (secondary, descriptive, ~1 h)
''', "2026-12-05", _FZ_PHOTOS_DOC, _FZ_PHOTOS_FIND)),
    md("""### Install: pycolmap with CUDA (SfM, stereo), gsplat (CUDA kernels compiled once, part "gs"), LPIPS; unit tests
`pycolmap-cuda12` in this Python; if it has no CUDA build here, a Python 3.12 side environment runs COLMAP. gsplat
compiles its kernels on first use (~10 min, only for this GPU); the tests include a short gsplat training."""),
    code(r'''def colmap_cuda(py):
    r = subprocess.run([py, "-c", "import pycolmap; print(pycolmap.__version__, bool(pycolmap.has_cuda))"],
                       capture_output=True, text=True)
    print(f"{py}: pycolmap", r.stdout.strip() or r.stderr.strip()[-400:])
    return r.returncode == 0 and r.stdout.strip().endswith("True")

COLMAP_PY = PY
!pip uninstall -q -y pycolmap 2>/dev/null
!pip install -q pycolmap-cuda12 lpips
if not colmap_cuda(COLMAP_PY):
    print("no CUDA pycolmap for this Python: Python 3.12 side environment for COLMAP (~3 min)")
    COLMAP_PY = "/tmp/py312cm/bin/python"
    !pip install -q uv
    !uv python install 3.12
    if not os.path.exists(COLMAP_PY):
        !uv venv /tmp/py312cm --python 3.12
    !uv pip install -q --python {COLMAP_PY} torch --index-url https://download.pytorch.org/whl/cpu
    !uv pip install -q --python {COLMAP_PY} numpy scipy opencv-python-headless pillow plyfile einops safetensors omegaconf PyYAML huggingface_hub pycolmap-cuda12
    assert colmap_cuda(COLMAP_PY), "no CUDA build of pycolmap in either Python: stereo cannot run. Send this cell's output."
print("COLMAP runs in:", COLMAP_PY)
if "gs" in PARTS:
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    os.environ["PATH"] = f"{os.environ['CUDA_HOME']}/bin:" + os.environ["PATH"]
    _cap = torch.cuda.get_device_capability(0)
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{_cap[0]}.{_cap[1]}"   # compile for this GPU only (T4: 7.5)
    os.environ["MAX_JOBS"] = str(os.cpu_count() or 4)
    !pip install -q ninja jaxtyping rich gsplat
    t = time.time()
    import gsplat
    from gsplat import rasterization
    _K = torch.tensor([[[50.0, 0, 32], [0, 50.0, 32], [0, 0, 1]]], device="cuda")
    _img, _alpha, _ = rasterization(torch.tensor([[0.0, 0.0, 3.0]], device="cuda"), torch.tensor([[1.0, 0, 0, 0]], device="cuda"),
                                    torch.full((1, 3), 0.1, device="cuda"), torch.ones(1, device="cuda"),
                                    torch.ones(1, 3, device="cuda"), torch.eye(4, device="cuda")[None], _K, 64, 64)
    print(f"gsplat {gsplat.__version__}: CUDA kernels ready in {time.time() - t:.0f} s (centre alpha {float(_alpha[0, 32, 32, 0]):.2f})")
    import lpips
    lpips.LPIPS(net="alex", verbose=False)   # the AlexNet weights, downloaded once
    del _img, _alpha
    torch.cuda.empty_cache()
sh([PY, "-m", "pytest", "-q", "-rfE", "--tb=line", "tests/test_zoomdetail.py"], f"{LOGS}/pytest.log", show=8)'''),
    md("""### Photos: roles, EXIF lenses, the hold-out rule
`far/` = 1× photos from far away; `zoom/<detail>/` = at each spot a 1× *ladder* photo, then 2× and 5× without moving;
`reference/<detail>/` = close-range photos (pseudo ground truth only). Each photo's role is checked against its EXIF
zoom (a photo in the wrong folder stops here). Held out by the rule stated before the capture: per detail and zoomed
lens the middle photo by name (the test views); 2 far photos (the far check). The list below shows every photo's role,
the lens models (a "5×" taken by the main camera is a digital crop: check V5) and the warnings."""),
    code(r'''sh([PY, Z, "prepare", "--photos", PHOTOS, "--work", WORK, "--max-size", MAX_SIZE, "--max-size-reference", REF_MAX_SIZE],
   f"{LOGS}/prepare.log", show=0)
_meta = json.load(open(f"{WORK}/photos.json"))
assert _meta.get("layout") == "farzoom", "PHOTOS is not a far + zoom set (far/, zoom/<detail>/, reference/<detail>/)"
assert _meta["subsets"]["targets"], "no held-out zoomed photo: every detail needs >= 3 photos per zoomed lens"
!cp {WORK}/photos.json {OUT}/photos.json'''),
    md("""### Run: SfM, virtual views, DA3 passes, reference stereo, the trainings and test views, the stereo runs
One job per GPU at a time; SfM in CPU slots. `sfm_all` (every photo, also the held-out and reference ones) is the
evaluation frame: the test views' start cameras and the reference's cameras. Every other arm uses only its own photos.
The virtual views are re-made every session (seconds). Finished jobs are skipped when resumed."""),
    code(r'''subset_of = lambda arm: arm.split("_")[1]          # gs_farvzoom -> farvzoom; da3_farzoom_lens -> farzoom
ARMS = (GS_ARMS if "gs" in PARTS else []) + (DA3_ARMS + MVS_ARMS if "geom" in PARTS else [])
VSUB = {"v": "farvzoom", "c": "farczoom"}
KINDS = [k for k, s in VSUB.items() if any(subset_of(a) == s for a in ARMS)]
needs = lambda s: ["virtual"] if s in VSUB.values() else []
SFM = ["all", "far", "farzoom"] + [s for s in VSUB.values() if any(subset_of(a) == s for a in ARMS if not a.startswith("da3"))]
jobs = [Job(f"sfm_{s}", [COLMAP_PY, Z, "sfm", "--work", WORK, "--subset", s, "--out", D(f"sfm_{s}")],
            D(f"sfm_{s}", "model.json"), gpu=False, after=needs(s)) for s in SFM]
if KINDS:
    jobs.append(Job("virtual", [PY, Z, "virtual", "--work", WORK, "--sfm", D("sfm_farzoom"), "--kind", *KINDS,
                                "--record", D("virtual.json")], f"{WORK}/virtual.json", gpu=False, after=["sfm_farzoom"]))
if "geom" in PARTS:
    jobs += [Job(arm, [PY, Z, "da3", "--work", WORK, "--subset", subset_of(arm), "--out", D(arm), "--weights",
                       f"official:{MODEL}", "--mode", "lens" if arm.endswith("_lens") else DA3_MODE,
                       "--max-points", DA3_MAX_POINTS], D(arm, "cameras.json"), after=needs(subset_of(arm)))
             for arm in DA3_ARMS]
    jobs.append(Job("reference", [COLMAP_PY, Z, "dense", "--sfm", D("sfm_all"), "--out", D("reference"), "--workspace",
                                  "/tmp/mvs_reference", "--work", WORK, "--only-subset", "reference", "--sources-by-detail"],
                    D("reference", "dense.json"), after=["sfm_all"]))
per_arm = {}
for arm in (GS_ARMS if "gs" in PARTS else []):
    s = subset_of(arm)
    per_arm[arm] = [
        Job(f"train_{arm}", lambda arm=arm, s=s: [PY, Z, "gs-train", "--work", WORK, "--subset", s, "--init",
                                                  f"colmap:{D('sfm_' + s)}", "--steps", STEPS, "--out", D(arm),
                                                  "--max-minutes", f"{max(10.0, left_s() / 60 - 45):.0f}"],
            D(arm, "train.json"), after=[f"sfm_{s}"] + needs(s)),
        Job(f"eval_{arm}", [PY, Z, "gs-eval", "--work", WORK, "--arm-dir", D(arm), "--eval-sfm", D("sfm_all")],
            D(arm, "eval", "eval.json"), after=[f"train_{arm}", "sfm_all"])]
for arm in (MVS_ARMS if "geom" in PARTS else []):
    s = subset_of(arm)
    per_arm[arm] = [Job(arm, [COLMAP_PY, Z, "dense", "--sfm", D(f"sfm_{s}"), "--out", D(arm), "--workspace", f"/tmp/{arm}"],
                        D(arm, "dense.json"), after=[f"sfm_{s}"] + needs(s))]
PRIORITY = ["gs_far", "gs_farzoom", "mvs_far", "mvs_farzoom", "gs_farvzoom", "mvs_farvzoom", "gs_farczoom"]
for arm in PRIORITY + [a for a in per_arm if a not in PRIORITY]:   # G1 / G3 first, then the controls
    jobs += per_arm.pop(arm, [])
try:
    FAILED = run_jobs(jobs)
except OutOfTime as e:
    OUT_OF_TIME, FAILED = True, []
    print("NOT FINISHED:", e)
for s in SFM:
    if is_done(D(f"sfm_{s}", "model.json")):
        m = json.load(open(D(f"sfm_{s}", "model.json")))
        print(f"COLMAP {s}: {m['registered']} / {m['total']} photos registered, unregistered {m['unregistered'][:12]}")
if is_done(D("virtual.json")):
    _v = json.load(open(D("virtual.json")))
    for k, r in (_v["kinds"] if "kinds" in _v else {KINDS[0]: _v}).items():
        far = max(p["baseline_rel"] for p in r["pairs"])
        print(f"virtual ({k}, {r['source']}): {len(r['pairs'])} views; partner centres at most {far:.1%} of the depth "
              f"from the real photo's; upsampled {min(p['upsampling'] for p in r['pairs']):.2f}-"
              f"{max(p['upsampling'] for p in r['pairs']):.2f}x")
for arm in DA3_ARMS:
    if is_done(D(arm, "cameras.json")):
        c = json.load(open(D(arm, "cameras.json")))
        print(f"DA3 {arm}: {len(c['stems'])} photos, {c['points']} points, {c['forward_s']:.0f} s")
for arm in ["reference"] + MVS_ARMS:
    if is_done(D(arm, "dense.json")):
        d = json.load(open(D(arm, "dense.json")))
        print(f"stereo {arm}: {d['points']} fused points, {d['time_s']}")
print("failed:", FAILED or "none", f"| {hours():.2f} h")'''),
    md("""### Report, 3DGS (part "gs"): G1 / G2 sign tests on the held-out zoomed photos, the far check, panels"""),
    code(r'''GS_DONE = [f"{a}={D(a)}" for a in GS_ARMS if is_done(D(a, "eval", "eval.json"))]
if "gs" in PARTS and GS_DONE and left_s() > 120:
    sh([PY, Z, "fz-report", "--work", WORK, "--arm", *GS_DONE, "--out", D("report_gs")], f"{LOGS}/fz_report.log", show=1)
    display(Markdown(open(D("report_gs", "summary.md")).read()))
    for p in sorted(glob.glob(D("report_gs", "panel_*.png")))[:8]:
        print(os.path.basename(p))
        display(Image(p, width=1400))
else:
    print("part gs not run here" if "gs" not in PARTS else "no evaluated arm yet / no time left: report next session")'''),
    md("""### Report, geometry (part "geom"): every cloud vs the close-range reference per detail, G3 / G4; panels
`report_geom/regions/<detail>/<arm>.ply`: the clouds cut to each detail's box after ICP (MeshLab / Blender; not in the
zip). Panels: colour, then a relief shading of the same points (geometry without colour)."""),
    code(r'''GEOM_SPEC = {**{a: f"da3:{D(a)}" for a in DA3_ARMS}, **{a: f"mvs:{D(a)}" for a in MVS_ARMS}}
ready = lambda a: is_done(D(a, "cameras.json") if a.startswith("da3") else D(a, "dense.json"))
GEOM_DONE = [f"{a}={s}" for a, s in GEOM_SPEC.items() if ready(a)]
if ("geom" in PARTS and GEOM_DONE and is_done(D("reference", "dense.json")) and is_done(D("sfm_all", "model.json"))
        and left_s() > 1200):
    sh([PY, Z, "geom-eval", "--work", WORK, "--eval-sfm", D("sfm_all"), "--reference", D("reference"),
        "--arm", *GEOM_DONE, "--out", D("report_geom")], f"{LOGS}/geom_eval.log", show=1)
    display(Markdown(open(D("report_geom", "summary.md")).read()))
    for p in sorted(glob.glob(D("report_geom", "panel_*.png"))):
        print(os.path.basename(p))
        display(Image(p, width=1400))
    if WARP and left_s() > 3600:
        sh([PY, Z, "mvs-eval", "--work", WORK, "--eval-sfm", D("sfm_all"), "--arm", *GEOM_DONE, "--out", D("report_warp"),
            "--sources", 2, "--source-subset", "far", "--compare", "mvs_farzoom:mvs_far", "mvs_farzoom:mvs_farvzoom",
            "da3_farzoom:da3_far", "da3_farzoom:da3_farvzoom",
            "--title", "# Demo 3c (secondary): GT-free warp test on the held-out zoomed photos"], f"{LOGS}/warp.log", show=12)
else:
    print("part geom not run here" if "geom" not in PARTS else
          f"not ready: arms {GEOM_DONE}, reference {is_done(D('reference', 'dense.json'))} (or no time left)")'''),
    md(_ZD_SAVE_MD.format(out="far_zoom")),
    code(r'''!cd /kaggle/working && rm -f far_zoom_results.zip && zip -qr far_zoom_results.zip far_zoom -x "*.ply" "*.npz" "*.db" "*/sparse/*" "*/model/*" && ls -la far_zoom_results.zip
!du -sh /kaggle/working/far_zoom'''),
]
NOTEBOOKS["14_far_zoom"] = FAR_ZOOM_NOTEBOOK


# ----------------------------------------------------------------------------- 15_poisson_zoom (enhancement #6)
# Gate P0 only (docs/POISSON_ZOOM.md §6): #5's level-1 / level-2 passes again (deterministic, the Z1 setting) with the
# meta files KEPT, plus the virtual-zoom control; the Poisson fusion runs post hoc on the CPU. Anything but P0 PASS
# stops #6; P1 (DTU, Demo 3c, DA3's own cameras) is written and frozen only after a PASS.
POISSON_ZOOM_NOTEBOOK = [
    md("""# 15 · Enhancement 6: poisson_zoom, gradient-domain transfer of the zoomed detail (gate P0)
Training-free, on the **released** weights (setting **[official]**). Plan, hypotheses, gates: `docs/POISSON_ZOOM.md` ·
constants (**frozen** 2026-12-09): `configs/poisson_zoom_analysis.yaml`.

**Idea.** #5 (ZoomNest) replaced a frame's depth by a second, zoomed DA3 pass and lost fine structure, 60% of the extra
error at the level-2 / level-1 borders. #6 keeps both passes and transfers only the level-2 depth *differences* into
the frame with a screened Poisson solve, level 1 fixed on the boundary: no border step can appear.

**What to expect.** #5's diagnostic measured that the level-2 pass has no extra detail on its own pixels
(1.005 [0.958, 1.063]); a perfect gradient transfer is bounded by that, so P0 is expected to FAIL or be INCONCLUSIVE.
It is run because it is cheap (~2 h) and closes the "it was only the border" explanation with a number.

| Part | What | Time (2× T4) |
|---|---|---|
| 0 · checks | unit tests (CPU) + construction checks on the GPU (`parity`) | ~10 min |
| 1 · data + plans | DA3-BENCH ETH3D / HiRoom; #5's frozen +zoom plans (from `ZN_FROM`, else regenerated, deterministic) | ~30 min |
| 2 · P0 runs | `pz_gtcam` (real level-2 pixels) and `pz_gtcam_virtual` (control) on ETH3D + HiRoom, one GPU each; meta kept, then `views` (Poisson λ = 0.01 / 0 / 0.1, #5's rule, level 1) on the CPU | ~1.5 h |
| 3 · gate P0 | `analyse`: P0a-d, tables, `summary.md` | ~1 min |

Settings: **GPU T4 ×2** (one works), **Internet on**; ETH3D needs ~25 GB of `/tmp`. Optional: attach #5's output (the
11_zoomnest version with Z1) and set `ZN_FROM` to its `zoomnest` folder (its plans, per-scene Z1 check). Without it the
plans are regenerated (seeded: identical) and Z1 is checked against its committed per-dataset means. A stopped session resumes with `RESUME_FROM` (finished runs are skipped). Send `poisson_zoom/summary.md`."""),
    code(SETUP),
    code(OFFICIAL),
    code(RECON_CHECK.replace("__PATH__", "/kaggle/working/open3d_check.json")),
    code('''NEED_RECON = False   # gate P0 scores ROI depth only (no TSDF); P1 will need the Python 3.12 side environment'''),
    code(SCORING_ENV.replace("__FULL_MODES__", "pose recon_unposed").replace("if not RECON:", "if not RECON and NEED_RECON:")),
    md("### Configuration"),
    code('''import torch, shutil, glob, json, time, hashlib, threading
T0 = time.time()
NB_VERSION = "2026-12-09b"   # the cells of this notebook; must match the repo's notebooks/15_poisson_zoom.ipynb
_repo_nb = "".join("".join(c["source"]) for c in json.load(open("notebooks/15_poisson_zoom.ipynb"))["cells"])
assert f'NB_VERSION = "{NB_VERSION}"' in _repo_nb, (
    "These notebook cells are older (or newer) than the repo: File > Import Notebook > notebooks/15_poisson_zoom.ipynb "
    "from the pushed repo, then set ZN_FROM / RESUME_FROM / STOP_H again")
STOP_H = 11.0         # Kaggle cancels a session at 12 h (or when the GPU quota ends) and then keeps NO output. Past STOP_H
                      # nothing new starts and a running step is stopped, so the save cell always runs
SMOKE_TEST = False    # True = first scene of each dataset, in poisson_zoom/smoke (never read by the gate)
MODEL = "da3-small"
DATASETS = ["eth3d", "hiroom"]            # #5's Z1 datasets (GT depth at full resolution)
ARMS = ["pz_gtcam", "pz_gtcam_virtual"]   # real level-2 pixels / the token-matched virtual-zoom control
ZN_FROM = ""          # optional: #5's output folder ("Copy path"), e.g. "/kaggle/input/<name>/zoomnest". Empty = plans
                      # regenerated (seeded, identical) and Z1 checked against its committed per-dataset means
RESUME_FROM = ""      # output root of an earlier session of THIS notebook
RUN = {"tests": True, "parity": True, "data": True, "plans": True, "p0": True, "analyse": True}
KEEP_EXPORTS = False  # harness exports (incl. the meta files) are deleted once their views are written
FROZEN_SHA = "71caf8474836884484c47a78ed1ada5cd94501acd03568763ac57fea6125d4d0"   # configs/poisson_zoom_analysis.yaml (LF), docs/POISSON_ZOOM.md §11

OUT = "/kaggle/working/poisson_zoom"
ROOT = f"{OUT}/smoke" if SMOKE_TEST else OUT          # views / summary of this run
LOGS = f"{OUT}/logs"
MAX_SCENES = 1 if SMOKE_TEST else 0
WORK = "/tmp/pz_work"
BENCH = "/tmp/da3bench"
ZIPS = "/tmp/zips"
CONFIG = "configs/poisson_zoom_analysis.yaml"
NGPU = max(1, torch.cuda.device_count())
for d in (OUT, ROOT, LOGS, f"{OUT}/plans", f"{OUT}/z1", ZIPS):
    os.makedirs(d, exist_ok=True)
if RESUME_FROM:
    assert os.path.exists(RESUME_FROM), f"RESUME_FROM not found: {RESUME_FROM}"
    src = f"{RESUME_FROM}/poisson_zoom" if os.path.exists(f"{RESUME_FROM}/poisson_zoom") else RESUME_FROM
    !cp -rn {src}/* {OUT}/
sha = hashlib.sha256(open(CONFIG, "rb").read().replace(b"\\r\\n", b"\\n")).hexdigest()
assert sha == FROZEN_SHA, f"{CONFIG} SHA-256 {sha} is not the frozen {FROZEN_SHA}: a deviation must be logged first"
print("config SHA-256:", sha[:12], "(frozen) | GPUs:", NGPU, "| smoke test:", SMOKE_TEST, "| time budget", STOP_H, "h")

def is_done(path):
    try:
        json.load(open(path)); return True
    except Exception:
        return False

class OutOfTime(Exception):
    pass

def hours():
    return (time.time() - T0) / 3600

def left_s():
    return max(0.0, STOP_H * 3600 - (time.time() - T0))

def sh(cmd, log, timed=True, quiet=False):
    """Run a command, log its output, show the tail (quiet: only on failure), stop if it fails; timed: stopped at STOP_H."""
    try:
        with open(log, "w") as f:
            p = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT,
                               timeout=(left_s() + 1) if timed else None)
    except subprocess.TimeoutExpired:
        raise OutOfTime(f"stopped at the time budget ({hours():.2f} h): {log}")
    if not quiet or p.returncode != 0:
        print("\\n".join(open(log).read().splitlines()[-15:]))
    hint = " = killed by the system, almost always out of RAM" if p.returncode == -9 else ""
    assert p.returncode == 0, f"failed (exit {p.returncode}{hint}): see {log}"'''),
    md("""### 0 · Checks: unit tests (CPU) and construction checks (GPU)
`tests/test_poisson_zoom.py`: the solver keeps D = D_wide outside Omega bit-identically (the Dirichlet clamp), recovers
a detail from its gradients alone, falls back to level 1 at occlusions and seams; the fusion has no border step where
#5's replacement had one; the virtual control keeps only the wide angular resolution; every arm is bit-identical to
the released adapter with no zoomed photo; real and virtual runs share level 1 and the cameras; gate P0's logic. Then
the same construction checks with the released weights on the GPU (`parity`)."""),
    code('''if RUN["tests"]:
    sh([sys.executable, "-m", "pytest", "-q", "tests/test_poisson_zoom.py", "tests/test_zoomnest.py"], f"{LOGS}/pytest.log")
if RUN["parity"]:
    !python scripts/extract_frames.py /kaggle/working/Depth-Anything-3/assets/examples/robot_unitree.mp4 \\
        /kaggle/working/samples/robot_unitree --frames 8 --start 0.1 --end 0.6
    p = f"{OUT}/parity_{MODEL}.json"
    if not is_done(p):
        sh(["python", "scripts/poisson_zoom_eval.py", "parity", "--weights", f"official:{MODEL}",
            "--images", "/kaggle/working/samples/robot_unitree", "--views", 8, "--out", p], f"{LOGS}/parity.log")
    chk = json.load(open(p))
    for name, c in chk["checks"].items():
        print(("PASS " if c["pass"] else "FAIL ") + name)
    assert chk["all_pass"], f"construction checks failed: see {p}"'''),
    md("""### 1 · Data (HF `depth-anything/DA3-BENCH`) and #5's frozen +zoom plans
ETH3D's full-resolution GT depth maps stay in the zip (read when needed), as in notebook 11. The plans are #5's
protocol-v2 plans: copied from `ZN_FROM`, or regenerated by `zoomnest_eval.py protocol` (seeded, so identical; logged)."""),
    code('''from huggingface_hub import hf_hub_download
import zipfile
ETH3D_ZIP = f"{ZIPS}/eth3d.zip"
if RUN["data"]:
    os.makedirs(BENCH, exist_ok=True)
    for d in DATASETS:
        if d == "eth3d":
            if not os.path.exists(ETH3D_ZIP):
                hf_hub_download("depth-anything/DA3-BENCH", "eth3d.zip", repo_type="dataset", local_dir=ZIPS)
            zf = zipfile.ZipFile(ETH3D_ZIP)
            keep = [i for i in zf.infolist() if "/ground_truth_depth/" not in i.filename.replace("\\\\", "/")]
            if not os.path.exists(f"{BENCH}/eth3d"):
                zf.extractall(BENCH, members=keep)
        elif not os.path.exists(f"{BENCH}/{d}"):
            z = hf_hub_download("depth-anything/DA3-BENCH", f"{d}.zip", repo_type="dataset", local_dir=ZIPS)
            zipfile.ZipFile(z).extractall(BENCH); os.remove(z)
!du -sh {BENCH}/* 2>/dev/null; df -h /tmp | tail -1
HARNESS = ["--official-src", OFFICIAL_SRC, "--bench-root", BENCH, "--work-root", WORK]
zip_arg = ["--eth3d-zip", ETH3D_ZIP] if "eth3d" in DATASETS else []
PLAN = {d: f"{OUT}/plans/plan_{d}.json" for d in DATASETS}
if RUN["plans"]:
    for d in DATASETS:
        if is_done(PLAN[d]):
            continue
        src = f"{ZN_FROM}/plan_{d}.json" if ZN_FROM else ""
        if src and is_done(src):
            shutil.copy(src, PLAN[d]); print(f"{d}: #5's frozen plan copied from {src}")
        else:
            print(f"{d}: #5's plan not attached -> regenerated (protocol v2, seeded; logged in the plan's folder)")
            sh(["python", "scripts/zoomnest_eval.py", "protocol", *HARNESS, "--dataset", d,
                "--config", "configs/zoomnest_analysis.yaml", "--max-scenes", 0, *(zip_arg if d == "eth3d" else []),
                "--out", PLAN[d]], f"{LOGS}/protocol_{d}.log")
            open(f"{OUT}/plans/REGENERATED_{d}.txt", "w").write("plan regenerated, not copied from #5's output\\n")
    if ZN_FROM:                                   # Z1's ROI metrics, for the reproduction check (descriptive)
        for p in glob.glob(f"{ZN_FROM}/views_zn_{MODEL}_*__released.json") + glob.glob(
                f"{ZN_FROM}/views_zn_{MODEL}_*__zoomnest_gtcam.json"):
            shutil.copy(p, f"{OUT}/z1/")
for d in DATASETS:
    pl = json.load(open(PLAN[d]))
    assert pl.get("protocol_version", 1) >= 2, f"{PLAN[d]} is older than protocol v2"
    print(f"{d}: protocol v{pl['protocol_version']}, {len(pl['scenes'])} scenes, "
          f"{sum(len(s['zooms']) for s in pl['scenes'].values())} zoomed photos")
print("Z1 views for the reproduction check:", sorted(os.path.basename(p) for p in glob.glob(f"{OUT}/z1/*.json")))'''),
    md("""### 2 · Gate P0 runs: `pz_gtcam` and `pz_gtcam_virtual` on ETH3D + HiRoom (DA3-Small)
Inference (one GPU per arm, `eval_bench.py --poisson-zoom ... --infer-only`, pose only: P0 reads no harness score),
then on the CPU, in the background while the next pair infers: `views` = the Poisson fusion for every λ (post hoc
from the meta file), #5's replacement rule and level 1, at GT resolution in the plan's footprints."""),
    code('''POST = {"thread": None, "error": None}
FAILED, OUT_OF_TIME = [], False

def tag_for(d, arm):
    return f"pz_{MODEL}_{d}{'_smoke' if SMOKE_TEST else ''}__{arm}"

def views_path(d, arm):
    return f"{ROOT}/views_{tag_for(d, arm)}.json"

def bench_cmd(d, arm):
    return ["python", "scripts/eval_bench.py", *HARNESS, "--weights", f"official:{MODEL}", "--datasets", d,
            "--modes", "pose", "--max-scenes", MAX_SCENES, "--tag", tag_for(d, arm), "--enhancement", "poisson_zoom",
            "--variant", arm, "--poisson-zoom", f"arm={arm},plan={PLAN[d]}", "--infer-only", "--skip-existing"]

def _views(items):
    try:
        for d, arm in items:
            t0 = time.time()
            try:
                sh(["python", "scripts/poisson_zoom_eval.py", "views", *HARNESS, "--tag", tag_for(d, arm), "--plan", PLAN[d],
                    "--weights", f"official:{MODEL}", *(zip_arg if d == "eth3d" else []), "--out", views_path(d, arm)],
                   f"{LOGS}/{tag_for(d, arm)}__views.log", quiet=True)
            except OutOfTime:
                raise
            except Exception as e:
                FAILED.append((tag_for(d, arm), f"views: {e}")); print("  FAILED:", tag_for(d, arm), e, flush=True)
                continue
            if not KEEP_EXPORTS:
                shutil.rmtree(f"{WORK}/workspace/evaluation/{tag_for(d, arm)}", ignore_errors=True)
            print(f"  views: {tag_for(d, arm)} in {(time.time() - t0) / 60:.1f} min (session {hours():.2f} h)", flush=True)
    except BaseException as e:
        POST["error"] = e

def wait_post():
    global OUT_OF_TIME
    if POST["thread"] is not None:
        POST["thread"].join(); POST["thread"] = None
    e, POST["error"] = POST["error"], None
    if isinstance(e, OutOfTime):
        OUT_OF_TIME = True; print("TIME BUDGET:", e, "- unfinished runs resume next session")
    elif e is not None:
        raise e

JOBS = [(d, a) for d in DATASETS for a in ARMS]     # pairs: (ETH3D real, ETH3D virtual), (HiRoom real, HiRoom virtual)
if RUN["p0"]:
    todo = [j for j in JOBS if not is_done(views_path(*j))]
    print("already done:", [tag_for(*j) for j in JOBS if j not in todo])
    for i in range(0, len(todo), NGPU):
        group = todo[i:i + NGPU]
        if OUT_OF_TIME or left_s() < 2400:
            OUT_OF_TIME = True; print("TIME BUDGET: not started here:", [tag_for(*j) for j in todo[i:]]); break
        t0, procs = time.time(), []
        for g, (d, arm) in enumerate(group):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            log = open(f"{LOGS}/{tag_for(d, arm)}__infer.log", "w")
            procs.append((d, arm, subprocess.Popen([str(c) for c in bench_cmd(d, arm)], stdout=log,
                                                   stderr=subprocess.STDOUT, env=env)))
            print(f"[GPU {g}] inference: {tag_for(d, arm)}", flush=True)
        try:
            ok = []
            for d, arm, p in procs:
                if p.wait(timeout=left_s() + 1) == 0:
                    ok.append((d, arm))
                else:
                    FAILED.append((tag_for(d, arm), "inference"))
                    print("".join(open(f"{LOGS}/{tag_for(d, arm)}__infer.log").readlines()[-40:]))
        except subprocess.TimeoutExpired:
            for *_, p in procs:
                p.kill()
            OUT_OF_TIME = True; print("TIME BUDGET reached during inference: resume next session"); break
        print(f"  inferred in {(time.time() - t0) / 60:.1f} min: {[tag_for(*j) for j in ok]}", flush=True)
        wait_post()
        if OUT_OF_TIME:
            break
        POST["thread"] = threading.Thread(target=_views, args=(ok,), daemon=True)
        POST["thread"].start()
    wait_post()
print("finished views:", [tag_for(*j) for j in JOBS if is_done(views_path(*j))], "| failed:", FAILED or "none")'''),
    md("""### 3 · Gate P0 (pre-registered, `configs/poisson_zoom_analysis.yaml`)
P0a: Poisson (λ = 0.01) / level 1, fine-structure error on the pairs #6 acts on, 95% CI upper bound <= 0.95.
P0b: real / virtual-zoom control < 1 (CI). P0c: real < virtual < level 1 (point estimates). P0d: ROI AbsRel
non-inferior (+0.005). **Anything but PASS stops #6** (docs/POISSON_ZOOM.md §6); the gate is read only on complete runs."""),
    code('''from IPython.display import Markdown, display
missing = [tag_for(*j) for j in JOBS if not is_done(views_path(*j))]
if missing:
    print("P0 NOT DECIDED: runs missing", missing, "- Save Version, then RESUME_FROM = its output and Run All")
elif RUN["analyse"]:
    sh([SCORER, "scripts/poisson_zoom_eval.py", "analyse", "--out-dir", ROOT, "--z1-dir", f"{OUT}/z1"],
       f"{LOGS}/analyse.log", timed=False, quiet=True)
    display(Markdown(open(f"{ROOT}/summary.md").read()))
    print("gates:", json.load(open(f"{ROOT}/gates.json")), "| SMOKE TEST (not the gate)" if SMOKE_TEST else "")
print(f"session {hours():.2f} h")'''),
    md("""### Save
The whole `poisson_zoom/` folder is this version's output (also as `poisson_zoom_results.zip`). At the end: copy
`poisson_zoom/{summary.md, gates.json, p0_analysis.json, views_*.json}` into `experiments/results/poisson_zoom/` and
`reports/figures/poisson_zoom/p0_da3-small/`, and commit."""),
    code('''!cd /kaggle/working && rm -f poisson_zoom_results.zip && zip -qr poisson_zoom_results.zip poisson_zoom && ls -la poisson_zoom_results.zip'''),
]
NOTEBOOKS["15_poisson_zoom"] = POISSON_ZOOM_NOTEBOOK


ZOOM_RESIDUAL_NOTEBOOK = [
    md("""# 16 · Enhancement 7: zoom_residual, a trained residual head that reads the zoomed pixels (gate R0)
Released DA3-Small **frozen** + a small trained head (~1 M parameters), setting **[official + trained head]**. Plan,
hypotheses, gates: `docs/ZOOM_RESIDUAL.md` · constants: `configs/zoom_residual_analysis.yaml` (frozen before the gate) ·
training config: `configs/train/zoom_residual_t4.yaml`.

**Idea.** #5 showed that a second, frozen DA3 pass on a zoomed view adds no detail on its own pixels (1.005). #7 trains
a head to read the zoomed view (pixels + frozen DINOv2 features) next to the wide pass and predict a bounded log-depth
residual, D = D_wide · exp(δ), |δ| ≤ 0.1, gated, tapered to 0 at the zoom view's edge; zero-initialised, so an
untrained head is the released model bit-identically.

**The control.** The same head trained and run on *virtual* zoom views: the wide image's box rendered at the zoom
size (same field of view, same tokens, no real extra pixels). A real gain needs **Real < Virtual < Wide** (errors).

| Part | What | Time (2× T4) |
|---|---|---|
| 0 · checks | unit tests (CPU); zero-head parity with the released weights (GPU) | ~10 min |
| 1 · data | TartanAir (Kaggle input) + vKitti2 (streamed) -> canonical format (or `CANON_FROM`) | ~40 min |
| 2 · training | `real` on GPU 0 and `virtual` on GPU 1 in parallel, the same steps / seed / groups; resumable | ~1-3 h |
| 3 · gate R0 | `val` on 300 held-out groups (validation scenes), then `analyse`: R0a-d, `summary.md` | ~15 min |

Settings: **GPU T4 ×2**, **Internet on**, input **TartanAir** (`pandrii000/dasvo-tartanair-rgb-d-validation-split`).
`SMOKE_TEST = True` first (a few steps, writes to `zoom_residual/smoke`, never read by the gate; works with the draft
config). A stopped session resumes with `RESUME_FROM` (training continues from `last.pt`). Send `zoom_residual/summary.md`."""),
    code(SETUP),
    md("### Configuration"),
    code('''import torch, shutil, glob, json, time, hashlib, yaml
T0 = time.time()
NB_VERSION = "2026-12-10b"   # the cells of this notebook; must match the repo's notebooks/16_zoom_residual.ipynb
_repo_nb = "".join("".join(c["source"]) for c in json.load(open("notebooks/16_zoom_residual.ipynb"))["cells"])
assert f'NB_VERSION = "{NB_VERSION}"' in _repo_nb, (
    "These notebook cells are older (or newer) than the repo: File > Import Notebook > notebooks/16_zoom_residual.ipynb "
    "from the pushed repo, then set TARTAN_IN / CANON_FROM / RESUME_FROM again")
STOP_H = 11.0         # Kaggle cancels at 12 h and then keeps NO output: training stops cleanly before STOP_H
SMOKE_TEST = False    # True = a few steps / groups in zoom_residual/smoke (never read by the gate)
TARTAN_IN = "/kaggle/input/dasvo-tartanair-rgb-d-validation-split"   # found automatically under /kaggle/input if wrong
CANON_FROM = ""       # e.g. "/kaggle/input/<previous-output>/canonical": reuse prepared data
SAVE_CANON = False    # copy the prepared data into the output (for CANON_FROM next time; ~GBs)
RESUME_FROM = ""      # output root of an earlier session of THIS notebook
RUN = {"tests": True, "parity": True, "data": True, "train": True, "val": True, "analyse": True}
FROZEN_SHA = "6cf4ed4e8a35e0a495da8bd6558853f43a32868b7573ed960ba120a07302dbd1"   # configs/zoom_residual_analysis.yaml (LF), docs/ZOOM_RESIDUAL.md §11

OUT = "/kaggle/working/zoom_residual"
ROOT = f"{OUT}/smoke" if SMOKE_TEST else OUT
LOGS = f"{OUT}/logs"
RUNS = f"{ROOT}/runs"
CANON = "/tmp/canonical"
CONFIG = "configs/zoom_residual_analysis.yaml"
TRAIN_CONFIG = "configs/train/zoom_residual_t4.yaml"
NGPU = max(1, torch.cuda.device_count())
for d in (OUT, ROOT, LOGS, RUNS):
    os.makedirs(d, exist_ok=True)
if RESUME_FROM:
    assert os.path.exists(RESUME_FROM), f"RESUME_FROM not found: {RESUME_FROM}"
    src = f"{RESUME_FROM}/zoom_residual" if os.path.exists(f"{RESUME_FROM}/zoom_residual") else RESUME_FROM
    !cp -rn {src}/* {OUT}/
ACFG = yaml.safe_load(open(CONFIG))
sha = hashlib.sha256(open(CONFIG, "rb").read().replace(b"\\r\\n", b"\\n")).hexdigest()
if not SMOKE_TEST:
    assert ACFG.get("status") == "frozen" and FROZEN_SHA, "gate R0 needs the frozen analysis config (smoke test only now)"
    assert sha == FROZEN_SHA, f"{CONFIG} SHA-256 {sha} is not the frozen {FROZEN_SHA}: a deviation must be logged first"
STEPS = 20 if SMOKE_TEST else int(ACFG["r0"]["train_steps"])
VAL_N = 12 if SMOKE_TEST else int(ACFG["r0"]["groups"])
GROUPS = 2 if SMOKE_TEST else None
print("config", sha[:12], ACFG.get("status"), "| GPUs:", NGPU, "| smoke:", SMOKE_TEST, "| steps", STEPS, "| val groups", VAL_N)

class OutOfTime(Exception):
    pass

def hours():
    return (time.time() - T0) / 3600

def left_s():
    return max(0.0, STOP_H * 3600 - (time.time() - T0))

def sh(cmd, log, timed=True, quiet=False, env=None):
    """Run a command, log its output, show the tail (quiet: only on failure), stop if it fails; timed: stopped at STOP_H."""
    try:
        with open(log, "w") as f:
            p = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=env,
                               timeout=(left_s() + 1) if timed else None)
    except subprocess.TimeoutExpired:
        raise OutOfTime(f"stopped at the time budget ({hours():.2f} h): {log}")
    if not quiet or p.returncode != 0:
        print("\\n".join(open(log).read().splitlines()[-15:]))
    hint = " = killed by the system, almost always out of RAM" if p.returncode == -9 else ""
    assert p.returncode == 0, f"failed (exit {p.returncode}{hint}): see {log}"'''),
    md("""### 0 · Checks
`tests/test_zoom_residual.py` (CPU): exact zoom / wide geometry of the synthetic groups, GT alignment, the virtual view
has less detail than the real one, deterministic seeded sampling and a scene-disjoint split, the zero-initialised head
returns the wide depth bit-identically, the loss is scale-free and trains the head, training saves / resumes, the
benchmark adapter is bit-identical to the released one with no zoomed photo and moves only the zoom's source frame,
and gate R0's logic. The GPU parity check comes after the data (it needs validation groups)."""),
    code('''if RUN["tests"]:
    sh([sys.executable, "-m", "pytest", "-q", "tests/test_zoom_residual.py"], f"{LOGS}/pytest.log")'''),
    md("""### 1 · Data: TartanAir + vKitti2 -> canonical format (skipped with `CANON_FROM`)
The same preparation as `02_train` (scene-level train / validation split inside the training code, seeded)."""),
    code('''if CANON_FROM:
    !rm -rf {CANON} && ln -s {CANON_FROM} {CANON} && ls {CANON}
elif RUN["data"]:
    if not os.path.exists(f"{CANON}/tartanair/DONE"):
        if not glob.glob(f"{TARTAN_IN}/**/pose_left.txt", recursive=True):
            hits = sorted(glob.glob("/kaggle/input/**/pose_left.txt", recursive=True))
            if not hits:                                  # show what is attached, to see the dataset's real layout
                !find /kaggle/input -maxdepth 5 | head -60
            assert hits, ("no TartanAir trajectory (pose_left.txt) under /kaggle/input: attach the dataset "
                          "'dasvo-tartanair-rgb-d-validation-split' (Add Input) and run again")
            TARTAN_IN = os.path.commonpath([os.path.dirname(h) for h in hits])
            if os.path.exists(f"{TARTAN_IN}/pose_left.txt"):     # one trajectory: its parent (scene names need a level)
                TARTAN_IN = os.path.dirname(TARTAN_IN)
            print(f"TARTAN_IN not found or empty -> using {TARTAN_IN} ({len(hits)} trajectories under /kaggle/input)")
        sh(["python", "scripts/prepare_tartanair.py", "--raw", TARTAN_IN, "--out", f"{CANON}/tartanair", "--stride", 2,
            "--max-frames", 300], f"{LOGS}/prep_tartanair.log")
        open(f"{CANON}/tartanair/DONE", "w").write("ok")
    if not os.path.exists(f"{CANON}/vkitti2/DONE"):
        RAW = "/tmp/vkitti2_raw"; os.makedirs(RAW, exist_ok=True)
        URL = "https://download.europe.naverlabs.com/virtual_kitti_2.0.3"
        SCENES = ["Scene01", "Scene02", "Scene06", "Scene18", "Scene20"]
        pat = " ".join(f"'*{s}/clone/frames/rgb/Camera_0/*'" for s in SCENES)
        !curl -sL {URL}/vkitti_2.0.3_textgt.tar.gz | tar -xz -C {RAW}
        !curl -sL {URL}/vkitti_2.0.3_rgb.tar | tar -x -C {RAW} --wildcards {pat}
        pat = pat.replace("/rgb/", "/depth/")
        !curl -sL {URL}/vkitti_2.0.3_depth.tar | tar -x -C {RAW} --wildcards {pat}
        sh(["python", "scripts/prepare_vkitti2.py", "--raw", RAW, "--out", f"{CANON}/vkitti2", "--scenes", *SCENES,
            "--stride", 2], f"{LOGS}/prep_vkitti2.log")
        shutil.rmtree(RAW, ignore_errors=True)
        open(f"{CANON}/vkitti2/DONE", "w").write("ok")
    if SAVE_CANON:
        !cp -r {CANON} /kaggle/working/canonical
!du -sh {CANON}/* 2>/dev/null; find {CANON} -name cameras.json | wc -l'''),
    md("""### 0b · Zero-head parity on the GPU (released weights)
The untrained head must leave the wide depth bit-identical on real validation groups (`parity`)."""),
    code('''if RUN["parity"]:
    sh(["python", "scripts/zoom_residual_eval.py", "parity", "--train-config", TRAIN_CONFIG, "--n", 4 if SMOKE_TEST else 16],
       f"{LOGS}/parity.log")'''),
    md("""### 2 · Training: `real` (GPU 0) and `virtual` (GPU 1) in parallel
Same config, seed, group sequence and number of steps; only the zoom view's pixels differ. Each process stops cleanly
before `STOP_H` (checkpoint + `head.pt`, status "budget"); rerunning with `RESUME_FROM` continues from `last.pt`."""),
    code('''ARMS = ["real", "virtual"]

def status(arm):
    try:
        return json.load(open(f"{RUNS}/zoom_residual_{arm}_s0/status.json"))
    except Exception:
        return {}

def finished(arm):      # trained to the end: never a crashed ("error") or stopped ("budget") run
    st = status(arm)
    return st.get("status") == "done" and st.get("step") == STEPS and st.get("steps") == STEPS

if RUN["train"]:
    todo = [a for a in ARMS if not finished(a)]
    budget = max(0.05, (left_s() - 1800) / 3600)          # keep 30 min for validation + analysis + saving
    procs = []
    for g, arm in enumerate(todo):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g % NGPU))
        cmd = ["python", "scripts/zoom_residual_train.py", "--config", TRAIN_CONFIG, "--arm", arm, "--out-dir", RUNS,
               "--steps", STEPS, "--budget-h", f"{budget:.3f}", "--workers", 2,
               *(["--groups-per-step", GROUPS] if GROUPS else [])]
        if NGPU == 1 and procs:                            # one GPU: run the arms one after the other
            procs[-1][1].wait()
        log = open(f"{LOGS}/train_{arm}{'_smoke' if SMOKE_TEST else ''}.log", "a")
        procs.append((arm, subprocess.Popen([str(c) for c in cmd], stdout=log, stderr=subprocess.STDOUT, env=env)))
        print(f"[GPU {g % NGPU}] training {arm}: {STEPS} steps, budget {budget:.2f} h", flush=True)
    for arm, p in procs:
        rc = p.wait()
        print(arm, "exit", rc, status(arm))
        print("".join(open(f"{LOGS}/train_{arm}{'_smoke' if SMOKE_TEST else ''}.log").readlines()[-(5 if rc == 0 else 60):]))
    assert all(p.returncode == 0 for _, p in procs), "training failed: see the log tails above (no gate on this run)"
for arm in ARMS:
    lg = f"{RUNS}/zoom_residual_{arm}_s0/log.jsonl"
    if os.path.exists(lg):
        recs = [json.loads(l) for l in open(lg) if '"s_per_step"' in l]
        if recs:
            r = recs[-1]
            print(f"{arm}: step {r['step']}, {r['s_per_step']:.2f} s/step -> {ACFG['r0']['train_steps'] * r['s_per_step'] / 3600:.2f} h"
                  f" for the gate's {ACFG['r0']['train_steps']} steps | loss {r['loss']:.4f} (wide {r['l1_wide'] + r['grad_wide']:.4f})")'''),
    md("""### 3 · Gate R0 (pre-registered, `configs/zoom_residual_analysis.yaml`)
R0a: real head / wide, fine-structure (log-depth gradient) error, CI upper bound <= 0.95. R0b: real / virtual control
< 1 (CI). R0c: real < virtual < wide (point estimates). R0d: log-depth L1 non-inferior (+0.005). Both arms must have
the same steps (else INVALID). **Anything but PASS stops #7** (docs/ZOOM_RESIDUAL.md §6)."""),
    code('''from IPython.display import Markdown, display
done = all(finished(a) for a in ARMS)
if not done:
    print("R0 NOT DECIDED: training unfinished", {a: status(a) for a in ARMS}, "- Save Version, then RESUME_FROM and Run All")
else:
    vm = json.load(open(f"{ROOT}/val_meta.json")) if os.path.exists(f"{ROOT}/val_meta.json") else {}
    if RUN["val"] and not (os.path.exists(f"{ROOT}/val_rows.jsonl")
                           and all(vm.get(a, {}).get("step") == STEPS for a in ARMS)):   # rows of these adapters only
        sh(["python", "scripts/zoom_residual_eval.py", "val", "--train-config", TRAIN_CONFIG,
            "--real", f"{RUNS}/zoom_residual_real_s0", "--virtual", f"{RUNS}/zoom_residual_virtual_s0",
            "--n", VAL_N, "--out", ROOT], f"{LOGS}/val.log", env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"))
    if RUN["analyse"]:
        sh(["python", "scripts/zoom_residual_eval.py", "analyse", "--rows", f"{ROOT}/val_rows.jsonl", "--out", ROOT],
           f"{LOGS}/analyse.log", timed=False, quiet=True)
        display(Markdown(open(f"{ROOT}/summary.md").read()))
        print("gates:", json.load(open(f"{ROOT}/gates.json")), "| SMOKE TEST (not the gate)" if SMOKE_TEST else "")
print(f"session {hours():.2f} h")'''),
    md("""### Save
The whole `zoom_residual/` folder is this version's output (also as `zoom_residual_results.zip`, without `last.pt`).
At the end: copy `zoom_residual/{summary.md, gates.json, r0_analysis.json, val_meta.json, val_rows.jsonl}` and the two
`runs/*/{head.pt, log.jsonl, status.json}` into `experiments/results/zoom_residual/` and `reports/figures/zoom_residual/r0_da3-small/`."""),
    code('''!cd /kaggle/working && rm -f zoom_residual_results.zip && zip -qr zoom_residual_results.zip zoom_residual -x '*/last.pt' && ls -la zoom_residual_results.zip'''),
]
NOTEBOOKS["16_zoom_residual"] = ZOOM_RESIDUAL_NOTEBOOK


RAY_LORA_NOTEBOOK = [
    md("""# 17 · Enhancement 8: ray_lora, LoRA + a ray-angle embedding for mixed-scale views (C0, gate RL0)
Released DA3-Small with a switchable LoRA (rank 16) on the L_g blocks and the Dual-DPT 1x1 convolutions, and a
zero-initialised ray-angle embedding from **known intrinsics**, setting **[official + LoRA]**. Plan, hypotheses, gates:
`docs/RAY_LORA.md` · constants: `configs/ray_lora_analysis.yaml` (frozen before the gate) · training config:
`configs/train/ray_lora_t4.yaml`. Roadmap order: run the gate only after #7's R0 is decided.

**Idea.** #4: a zoomed view processed with the wide views gets the wrong depth scale (≈ zoom^0.92) and no extra detail.
#8 tells the network each patch's ray angles and angular size, and adapts the cross-view blocks to use them, trained on
mixed-scale groups (wide views + a zoomed view of one of them, one image size). Untrained = released bit-identically.

**C0 (zero training, first).** Does DA3's own camera encoder E_c, given the true FOV and poses (posed mode), already fix
the zoomed view? Released weights only; descriptive, no stop.

**The control.** The same adapter trained and run on *virtual* zoom views (rendered from the wide image). A real gain
needs **Real < Virtual < Wide** (errors), the zoom view at the wide views' scale, and the wide views not degraded.

| Part | What | Time (2× T4) |
|---|---|---|
| 0 · checks | unit tests (CPU); untrained-adapter parity with the released weights (GPU) | ~10 min |
| 1 · data | TartanAir (Kaggle input) + vKitti2 (streamed), or `CANON_FROM` = #7's saved `canonical` | ~40 min |
| C0 | released arms on the validation groups | ~15 min |
| 2 · training | `real` on GPU 0 and `virtual` on GPU 1 in parallel, same steps / seed / groups; resumable | ~3-8 h |
| 3 · gate RL0 | `val` on 300 held-out groups, then `analyse`: RL0a-e + C0, `summary.md` | ~30 min |

Settings: **GPU T4 ×2**, **Internet on**, input: the TartanAir **dataset** (`pandrii000/dasvo-tartanair-rgb-d-validation-split`)
or #7's output with `canonical/` (then set `CANON_FROM`). `SMOKE_TEST = True` first. Send `ray_lora/summary.md`."""),
    code(SETUP),
    md("### Configuration"),
    code('''import torch, shutil, glob, json, time, hashlib, yaml
T0 = time.time()
NB_VERSION = "2026-12-10c"   # the cells of this notebook; must match the repo's notebooks/17_ray_lora.ipynb
_repo_nb = "".join("".join(c["source"]) for c in json.load(open("notebooks/17_ray_lora.ipynb"))["cells"])
assert f'NB_VERSION = "{NB_VERSION}"' in _repo_nb, (
    "These notebook cells are older (or newer) than the repo: File > Import Notebook > notebooks/17_ray_lora.ipynb "
    "from the pushed repo, then set TARTAN_IN / CANON_FROM / RESUME_FROM again")
STOP_H = 11.0         # Kaggle cancels at 12 h and then keeps NO output: training stops cleanly before STOP_H
SMOKE_TEST = False    # True = a few steps / groups in ray_lora/smoke (never read by the gate)
TARTAN_IN = "/kaggle/input/dasvo-tartanair-rgb-d-validation-split"   # found automatically under /kaggle/input if wrong
CANON_FROM = ""       # e.g. "/kaggle/input/<previous-output>/canonical": reuse prepared data
SAVE_CANON = False    # copy the prepared data into the output (for CANON_FROM next time; ~GBs)
RESUME_FROM = ""      # output root of an earlier session of THIS notebook
RUN = {"tests": True, "parity": True, "data": True, "c0": True, "train": True, "val": True, "analyse": True}
FROZEN_SHA = "6fbe003e0afa9be8800da9cabc813291da1757816aef72cd33c42a4bde11e03b"   # configs/ray_lora_analysis.yaml (LF), docs/RAY_LORA.md §11

OUT = "/kaggle/working/ray_lora"
ROOT = f"{OUT}/smoke" if SMOKE_TEST else OUT
LOGS = f"{OUT}/logs"
RUNS = f"{ROOT}/runs"
CANON = "/tmp/canonical"
CONFIG = "configs/ray_lora_analysis.yaml"
TRAIN_CONFIG = "configs/train/ray_lora_t4.yaml"
NGPU = max(1, torch.cuda.device_count())
for d in (OUT, ROOT, LOGS, RUNS):
    os.makedirs(d, exist_ok=True)
if RESUME_FROM:
    assert os.path.exists(RESUME_FROM), f"RESUME_FROM not found: {RESUME_FROM}"
    src = f"{RESUME_FROM}/ray_lora" if os.path.exists(f"{RESUME_FROM}/ray_lora") else RESUME_FROM
    !cp -rn {src}/* {OUT}/
ACFG = yaml.safe_load(open(CONFIG))
sha = hashlib.sha256(open(CONFIG, "rb").read().replace(b"\\r\\n", b"\\n")).hexdigest()
if not SMOKE_TEST:
    assert ACFG.get("status") == "frozen" and FROZEN_SHA, "gate RL0 needs the frozen analysis config (smoke test only now)"
    assert sha == FROZEN_SHA, f"{CONFIG} SHA-256 {sha} is not the frozen {FROZEN_SHA}: a deviation must be logged first"
STEPS = 20 if SMOKE_TEST else int(ACFG["rl0"]["train_steps"])
VAL_N = 12 if SMOKE_TEST else int(ACFG["rl0"]["groups"])
GROUPS = 2 if SMOKE_TEST else None
print("config", sha[:12], ACFG.get("status"), "| GPUs:", NGPU, "| smoke:", SMOKE_TEST, "| steps", STEPS, "| val groups", VAL_N)

class OutOfTime(Exception):
    pass

def hours():
    return (time.time() - T0) / 3600

def left_s():
    return max(0.0, STOP_H * 3600 - (time.time() - T0))

def sh(cmd, log, timed=True, quiet=False, env=None):
    """Run a command, log its output, show the tail (quiet: only on failure), stop if it fails; timed: stopped at STOP_H."""
    try:
        with open(log, "w") as f:
            p = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=env,
                               timeout=(left_s() + 1) if timed else None)
    except subprocess.TimeoutExpired:
        raise OutOfTime(f"stopped at the time budget ({hours():.2f} h): {log}")
    if not quiet or p.returncode != 0:
        print("\\n".join(open(log).read().splitlines()[-15:]))
    hint = " = killed by the system, almost always out of RAM" if p.returncode == -9 else ""
    assert p.returncode == 0, f"failed (exit {p.returncode}{hint}): see {log}"'''),
    md("""### 0 · Checks
`tests/test_ray_lora.py` (CPU): the ray embedding's features (a 3× zoom: angles 3× smaller, log patch size −log 3), the
conv LoRA and the attached adapter are bit-identical until trained and when switched off, the embedding reaches the
tokens and trains, adapter files round-trip, groups of one image size, scale-free terms (a zoom view at the wrong scale
shows in its l1), every arm evaluated, training saves / resumes, the benchmark adapter is bit-identical with no zoomed
photo, and gate RL0's logic."""),
    code('''if RUN["tests"]:
    sh([sys.executable, "-m", "pytest", "-q", "tests/test_ray_lora.py"], f"{LOGS}/pytest.log")'''),
    md("""### 1 · Data: TartanAir + vKitti2 -> canonical format (skipped with `CANON_FROM`)
The same preparation as `02_train` (scene-level train / validation split inside the training code, seeded)."""),
    code('''if CANON_FROM:
    !rm -rf {CANON} && ln -s {CANON_FROM} {CANON} && ls {CANON}
elif RUN["data"]:
    if not os.path.exists(f"{CANON}/tartanair/DONE"):
        if not glob.glob(f"{TARTAN_IN}/**/pose_left.txt", recursive=True):
            hits = sorted(glob.glob("/kaggle/input/**/pose_left.txt", recursive=True))
            if not hits:                                  # show what is attached, to see the dataset's real layout
                !find /kaggle/input -maxdepth 5 | head -60
            assert hits, ("no TartanAir trajectory (pose_left.txt) under /kaggle/input: attach the dataset "
                          "'dasvo-tartanair-rgb-d-validation-split' (Add Input) and run again")
            TARTAN_IN = os.path.commonpath([os.path.dirname(h) for h in hits])
            if os.path.exists(f"{TARTAN_IN}/pose_left.txt"):     # one trajectory: its parent (scene names need a level)
                TARTAN_IN = os.path.dirname(TARTAN_IN)
            print(f"TARTAN_IN not found or empty -> using {TARTAN_IN} ({len(hits)} trajectories under /kaggle/input)")
        sh(["python", "scripts/prepare_tartanair.py", "--raw", TARTAN_IN, "--out", f"{CANON}/tartanair", "--stride", 2,
            "--max-frames", 300], f"{LOGS}/prep_tartanair.log")
        open(f"{CANON}/tartanair/DONE", "w").write("ok")
    if not os.path.exists(f"{CANON}/vkitti2/DONE"):
        RAW = "/tmp/vkitti2_raw"; os.makedirs(RAW, exist_ok=True)
        URL = "https://download.europe.naverlabs.com/virtual_kitti_2.0.3"
        SCENES = ["Scene01", "Scene02", "Scene06", "Scene18", "Scene20"]
        pat = " ".join(f"'*{s}/clone/frames/rgb/Camera_0/*'" for s in SCENES)
        !curl -sL {URL}/vkitti_2.0.3_textgt.tar.gz | tar -xz -C {RAW}
        !curl -sL {URL}/vkitti_2.0.3_rgb.tar | tar -x -C {RAW} --wildcards {pat}
        pat = pat.replace("/rgb/", "/depth/")
        !curl -sL {URL}/vkitti_2.0.3_depth.tar | tar -x -C {RAW} --wildcards {pat}
        sh(["python", "scripts/prepare_vkitti2.py", "--raw", RAW, "--out", f"{CANON}/vkitti2", "--scenes", *SCENES,
            "--stride", 2], f"{LOGS}/prep_vkitti2.log")
        shutil.rmtree(RAW, ignore_errors=True)
        open(f"{CANON}/vkitti2/DONE", "w").write("ok")
    if SAVE_CANON:
        !cp -r {CANON} /kaggle/working/canonical
!du -sh {CANON}/* 2>/dev/null; find {CANON} -name cameras.json | wc -l'''),
    md("""### 0b · Untrained-adapter parity on the GPU (released weights)
Attached but untrained (LoRA B = 0, zero embedding), every output must equal the released model's (`parity`)."""),
    code('''if RUN["parity"]:
    sh(["python", "scripts/ray_lora_eval.py", "parity", "--train-config", TRAIN_CONFIG, "--n", 4 if SMOKE_TEST else 16],
       f"{LOGS}/parity.log")'''),
    md("""### C0 · Zero-training check: the true FOV and poses through E_c (released weights, descriptive)
Arms `wide` (wide views only), `joint` (wide + zoom view, unposed) and `joint_c0` (the same, posed with the GT
intrinsics and poses). Reported with CIs: does E_c fix the zoom view's scale (l1) and detail (grad)?"""),
    code('''if RUN["c0"] and not os.path.exists(f"{ROOT}/c0/c0.json"):
    sh(["python", "scripts/ray_lora_eval.py", "c0", "--train-config", TRAIN_CONFIG, "--n", VAL_N, "--out", f"{ROOT}/c0"],
       f"{LOGS}/c0.log", env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"))
if os.path.exists(f"{ROOT}/c0/c0.json"):
    for k, v in json.load(open(f"{ROOT}/c0/c0.json")).items():
        print(f"{k}: {v['estimate']:.4g} [{v['ci'][0]:.4g}, {v['ci'][1]:.4g}] ({v['scenes']} scenes)")'''),
    md("""### 2 · Training: `real` (GPU 0) and `virtual` (GPU 1) in parallel
Same config, seed, group sequence and number of steps; only the zoom view's pixels differ. Each process stops cleanly
before `STOP_H` (checkpoint + `adapter.pt`, status "budget"); rerunning with `RESUME_FROM` continues from `last.pt`."""),
    code('''ARMS = ["real", "virtual"]

def status(arm):
    try:
        return json.load(open(f"{RUNS}/ray_lora_{arm}_s0/status.json"))
    except Exception:
        return {}

def finished(arm):      # trained to the end: never a crashed ("error") or stopped ("budget") run
    st = status(arm)
    return st.get("status") == "done" and st.get("step") == STEPS and st.get("steps") == STEPS

if RUN["train"]:
    todo = [a for a in ARMS if not finished(a)]
    budget = max(0.05, (left_s() - 1800) / 3600)          # keep 30 min for validation + analysis + saving
    procs = []
    for g, arm in enumerate(todo):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g % NGPU))
        cmd = ["python", "scripts/ray_lora_train.py", "--config", TRAIN_CONFIG, "--arm", arm, "--out-dir", RUNS,
               "--steps", STEPS, "--budget-h", f"{budget:.3f}", "--workers", 2,
               *(["--groups-per-step", GROUPS] if GROUPS else [])]
        if NGPU == 1 and procs:                            # one GPU: run the arms one after the other
            procs[-1][1].wait()
        log = open(f"{LOGS}/train_{arm}{'_smoke' if SMOKE_TEST else ''}.log", "a")
        procs.append((arm, subprocess.Popen([str(c) for c in cmd], stdout=log, stderr=subprocess.STDOUT, env=env)))
        print(f"[GPU {g % NGPU}] training {arm}: {STEPS} steps, budget {budget:.2f} h", flush=True)
    for arm, p in procs:
        rc = p.wait()
        print(arm, "exit", rc, status(arm))
        print("".join(open(f"{LOGS}/train_{arm}{'_smoke' if SMOKE_TEST else ''}.log").readlines()[-(5 if rc == 0 else 60):]))
    assert all(p.returncode == 0 for _, p in procs), "training failed: see the log tails above (no gate on this run)"
for arm in ARMS:
    lg = f"{RUNS}/ray_lora_{arm}_s0/log.jsonl"
    if os.path.exists(lg):
        recs = [json.loads(l) for l in open(lg) if '"s_per_step"' in l]
        if recs:
            r = recs[-1]
            print(f"{arm}: step {r['step']}, {r['s_per_step']:.2f} s/step -> {ACFG['rl0']['train_steps'] * r['s_per_step'] / 3600:.2f} h"
                  f" for the gate's {ACFG['rl0']['train_steps']} steps | loss {r.get('loss', float('nan')):.4f}")'''),
    md("""### 3 · Gate RL0 (pre-registered, `configs/ray_lora_analysis.yaml`)
RL0a: real / wide, fine-structure error on the zoom view, CI upper bound <= 0.95. RL0b: real / virtual < 1 (CI).
RL0c: real < virtual < wide. RL0d: the zoom view's log-depth L1 at the wide views' scale non-inferior (+0.005).
RL0e: the wide views' L1 non-inferior (+0.005). Same steps in both arms, else INVALID. **Anything but PASS stops #8**."""),
    code('''from IPython.display import Markdown, display
done = all(finished(a) for a in ARMS)
if not done:
    print("RL0 NOT DECIDED: training unfinished", {a: status(a) for a in ARMS}, "- Save Version, then RESUME_FROM and Run All")
else:
    vm = json.load(open(f"{ROOT}/val_meta.json")) if os.path.exists(f"{ROOT}/val_meta.json") else {}
    if RUN["val"] and not (os.path.exists(f"{ROOT}/val_rows.jsonl")
                           and all(vm.get(a, {}).get("step") == STEPS for a in ARMS)):   # rows of these adapters only
        sh(["python", "scripts/ray_lora_eval.py", "val", "--train-config", TRAIN_CONFIG,
            "--real", f"{RUNS}/ray_lora_real_s0", "--virtual", f"{RUNS}/ray_lora_virtual_s0",
            "--n", VAL_N, "--out", ROOT], f"{LOGS}/val.log", env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"))
    if RUN["analyse"]:
        sh(["python", "scripts/ray_lora_eval.py", "analyse", "--rows", f"{ROOT}/val_rows.jsonl", "--out", ROOT],
           f"{LOGS}/analyse.log", timed=False, quiet=True)
        display(Markdown(open(f"{ROOT}/summary.md").read()))
        print("gates:", json.load(open(f"{ROOT}/gates.json")), "| SMOKE TEST (not the gate)" if SMOKE_TEST else "")
print(f"session {hours():.2f} h")'''),
    md("""### Save
The whole `ray_lora/` folder is this version's output (also as `ray_lora_results.zip`, without `last.pt`). At the end:
copy `ray_lora/{summary.md, gates.json, rl0_analysis.json, val_meta.json, val_rows.jsonl, c0/}` and the two
`runs/*/{adapter.pt, log.jsonl, status.json}` into `experiments/results/ray_lora/` and `reports/figures/ray_lora/rl0_da3-small/`."""),
    code('''!cd /kaggle/working && rm -f ray_lora_results.zip && zip -qr ray_lora_results.zip ray_lora -x '*/last.pt' && ls -la ray_lora_results.zip'''),
]
NOTEBOOKS["17_ray_lora"] = RAY_LORA_NOTEBOOK


ZOOM_TTO_NOTEBOOK = [
    md("""# 18 · Enhancement 9: zoom_tto, per-scene test-time optimisation of the zoomed detail (gate T0)
Released DA3-Small, no training; per zoomed photo a bounded log-depth residual on its source frame is optimised against
the scene's own photos (photometric census + early DINOv2 features), setting **[official + test-time optimisation]**.
Plan, hypotheses, gates: `docs/ZOOM_TTO.md` · constants: `configs/zoom_tto_analysis.yaml` (frozen before the gate).
Roadmap order: run the gate only after #8 is decided.

**Idea.** #4-#7: the frozen network never uses the zoomed photo's extra pixels. #9 does not ask the network: the zoom
view's pixels, warped into the other photos through the frame's depth, say where that depth is wrong. A coarse,
bounded, edge-tapered residual (exactly 0 on the zoom view's border: no seam) is fitted per zoom; level 1 elsewhere.

**The control.** The same optimisation with the *virtual* zoom view (rendered from the frame's own level-1 image): same
tokens, same neighbours, only the zoom pixels differ. A real gain needs **Real < Virtual < level 1** (errors).

| Part | What | Time (2× T4) |
|---|---|---|
| 0 · checks | unit tests (CPU): analytic plane recovers a depth bump, adapter bit-identical with no zoomed photo, gate logic | ~5 min |
| 1 · data + plans | DA3-BENCH ETH3D / HiRoom; #5's frozen +zoom plans (from `ZN_FROM`, else regenerated, deterministic) | ~30 min |
| 2 · T0 runs | `zt_gtcam` (real zoom pixels) and `zt_gtcam_virtual` (control), one GPU each; then `views` on the CPU | ~2-3 h |
| 3 · gate T0 | `analyse`: T0a-d, level-1 identity check, by-dataset table, `summary.md` | ~1 min |

Settings: **GPU T4 ×2** (one works), **Internet on**; ETH3D needs ~25 GB of `/tmp`. Optional: `ZN_FROM` = #5's output
`zoomnest` folder (its plans). `SMOKE_TEST = True` first (first scene of each dataset; the draft config is accepted only
then). A stopped session resumes with `RESUME_FROM`. Send `zoom_tto/summary.md`."""),
    code(SETUP),
    code(OFFICIAL),
    code(RECON_CHECK.replace("__PATH__", "/kaggle/working/open3d_check.json")),
    code('''NEED_RECON = False   # gate T0 scores ROI depth only (no TSDF)'''),
    code(SCORING_ENV.replace("__FULL_MODES__", "pose recon_unposed").replace("if not RECON:", "if not RECON and NEED_RECON:")),
    md("### Configuration"),
    code('''import torch, shutil, glob, json, time, hashlib, threading
T0 = time.time()
NB_VERSION = "2026-12-10b"   # the cells of this notebook; must match the repo's notebooks/18_zoom_tto.ipynb
_repo_nb = "".join("".join(c["source"]) for c in json.load(open("notebooks/18_zoom_tto.ipynb"))["cells"])
assert f'NB_VERSION = "{NB_VERSION}"' in _repo_nb, (
    "These notebook cells are older (or newer) than the repo: File > Import Notebook > notebooks/18_zoom_tto.ipynb "
    "from the pushed repo, then set ZN_FROM / RESUME_FROM / STOP_H again")
STOP_H = 11.0         # Kaggle cancels a session at 12 h (or when the GPU quota ends) and then keeps NO output. Past STOP_H
                      # nothing new starts and a running step is stopped, so the save cell always runs
SMOKE_TEST = False    # True = first scene of each dataset, in zoom_tto/smoke (never read by the gate)
MODEL = "da3-small"
DATASETS = ["eth3d", "hiroom"]            # #5's Z1 datasets (GT depth at full resolution)
ARMS = ["zt_gtcam", "zt_gtcam_virtual"]   # real zoom pixels / the token-matched virtual-zoom control
ZN_FROM = ""          # optional: #5's output folder ("Copy path"), e.g. "/kaggle/input/<name>/zoomnest". Empty = plans
                      # regenerated (seeded, identical)
RESUME_FROM = ""      # output root of an earlier session of THIS notebook
RUN = {"tests": True, "data": True, "plans": True, "t0": True, "analyse": True}
KEEP_EXPORTS = False  # harness exports (incl. the meta files) are deleted once their views are written
FROZEN_SHA = "7060a515a7c51c138dfaa5f1c573984cb3696d6c9fa67d2878d6109df7694796"   # configs/zoom_tto_analysis.yaml (LF), docs/ZOOM_TTO.md §11

OUT = "/kaggle/working/zoom_tto"
ROOT = f"{OUT}/smoke" if SMOKE_TEST else OUT          # views / summary of this run
LOGS = f"{OUT}/logs"
MAX_SCENES = 1 if SMOKE_TEST else 0
WORK = "/tmp/zt_work"
BENCH = "/tmp/da3bench"
ZIPS = "/tmp/zips"
CONFIG = "configs/zoom_tto_analysis.yaml"
NGPU = max(1, torch.cuda.device_count())
for d in (OUT, ROOT, LOGS, f"{OUT}/plans", ZIPS):
    os.makedirs(d, exist_ok=True)
if RESUME_FROM:
    assert os.path.exists(RESUME_FROM), f"RESUME_FROM not found: {RESUME_FROM}"
    src = f"{RESUME_FROM}/zoom_tto" if os.path.exists(f"{RESUME_FROM}/zoom_tto") else RESUME_FROM
    !cp -rn {src}/* {OUT}/
sha = hashlib.sha256(open(CONFIG, "rb").read().replace(b"\\r\\n", b"\\n")).hexdigest()
if not SMOKE_TEST:
    assert FROZEN_SHA, "gate T0 needs the frozen analysis config (smoke test only now)"
    assert sha == FROZEN_SHA, f"{CONFIG} SHA-256 {sha} is not the frozen {FROZEN_SHA}: a deviation must be logged first"
print("config SHA-256:", sha[:12], "| GPUs:", NGPU, "| smoke test:", SMOKE_TEST, "| time budget", STOP_H, "h")

def is_done(path):
    try:
        json.load(open(path)); return True
    except Exception:
        return False

class OutOfTime(Exception):
    pass

def hours():
    return (time.time() - T0) / 3600

def left_s():
    return max(0.0, STOP_H * 3600 - (time.time() - T0))

def sh(cmd, log, timed=True, quiet=False):
    """Run a command, log its output, show the tail (quiet: only on failure), stop if it fails; timed: stopped at STOP_H."""
    try:
        with open(log, "w") as f:
            p = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT,
                               timeout=(left_s() + 1) if timed else None)
    except subprocess.TimeoutExpired:
        raise OutOfTime(f"stopped at the time budget ({hours():.2f} h): {log}")
    if not quiet or p.returncode != 0:
        print("\\n".join(open(log).read().splitlines()[-15:]))
    hint = " = killed by the system, almost always out of RAM" if p.returncode == -9 else ""
    assert p.returncode == 0, f"failed (exit {p.returncode}{hint}): see {log}"'''),
    md("""### 0 · Checks: unit tests (CPU)
`tests/test_zoom_tto.py`: on an analytic textured plane the optimiser recovers a depth bump from the photos alone and
leaves the zoom view's border exactly unchanged; the adapter is bit-identical to the released one with no zoomed photo;
real and virtual runs share level 1, the cameras and the neighbours; the views / analyse CLI end to end, gate T0's
logic. `tests/test_zoomnest.py`: #5's protocol and metrics, reused unchanged."""),
    code('''if RUN["tests"]:
    sh([sys.executable, "-m", "pytest", "-q", "tests/test_zoom_tto.py", "tests/test_zoomnest.py"], f"{LOGS}/pytest.log")'''),
    md("""### 1 · Data (HF `depth-anything/DA3-BENCH`) and #5's frozen +zoom plans
ETH3D's full-resolution GT depth maps stay in the zip (read when needed), as in notebook 11. The plans are #5's
protocol-v2 plans: copied from `ZN_FROM`, or regenerated by `zoomnest_eval.py protocol` (seeded, so identical; logged)."""),
    code('''from huggingface_hub import hf_hub_download
import zipfile
ETH3D_ZIP = f"{ZIPS}/eth3d.zip"
if RUN["data"]:
    os.makedirs(BENCH, exist_ok=True)
    for d in DATASETS:
        if d == "eth3d":
            if not os.path.exists(ETH3D_ZIP):
                hf_hub_download("depth-anything/DA3-BENCH", "eth3d.zip", repo_type="dataset", local_dir=ZIPS)
            zf = zipfile.ZipFile(ETH3D_ZIP)
            keep = [i for i in zf.infolist() if "/ground_truth_depth/" not in i.filename.replace("\\\\", "/")]
            if not os.path.exists(f"{BENCH}/eth3d"):
                zf.extractall(BENCH, members=keep)
        elif not os.path.exists(f"{BENCH}/{d}"):
            z = hf_hub_download("depth-anything/DA3-BENCH", f"{d}.zip", repo_type="dataset", local_dir=ZIPS)
            zipfile.ZipFile(z).extractall(BENCH); os.remove(z)
!du -sh {BENCH}/* 2>/dev/null; df -h /tmp | tail -1
HARNESS = ["--official-src", OFFICIAL_SRC, "--bench-root", BENCH, "--work-root", WORK]
zip_arg = ["--eth3d-zip", ETH3D_ZIP] if "eth3d" in DATASETS else []
PLAN = {d: f"{OUT}/plans/plan_{d}.json" for d in DATASETS}
if RUN["plans"]:
    for d in DATASETS:
        if is_done(PLAN[d]):
            continue
        src = f"{ZN_FROM}/plan_{d}.json" if ZN_FROM else ""
        if src and is_done(src):
            shutil.copy(src, PLAN[d]); print(f"{d}: #5's frozen plan copied from {src}")
        else:
            print(f"{d}: #5's plan not attached -> regenerated (protocol v2, seeded; logged in the plan's folder)")
            sh(["python", "scripts/zoomnest_eval.py", "protocol", *HARNESS, "--dataset", d,
                "--config", "configs/zoomnest_analysis.yaml", "--max-scenes", 0, *(zip_arg if d == "eth3d" else []),
                "--out", PLAN[d]], f"{LOGS}/protocol_{d}.log")
            open(f"{OUT}/plans/REGENERATED_{d}.txt", "w").write("plan regenerated, not copied from #5's output\\n")
for d in DATASETS:
    pl = json.load(open(PLAN[d]))
    assert pl.get("protocol_version", 1) >= 2, f"{PLAN[d]} is older than protocol v2"
    print(f"{d}: protocol v{pl['protocol_version']}, {len(pl['scenes'])} scenes, "
          f"{sum(len(s['zooms']) for s in pl['scenes'].values())} zoomed photos")'''),
    md("""### 2 · Gate T0 runs: `zt_gtcam` and `zt_gtcam_virtual` on ETH3D + HiRoom (DA3-Small)
Inference + test-time optimisation (one GPU per arm, `eval_bench.py --zoom-tto ... --infer-only`, pose only: T0 reads
no harness score), then on the CPU, in the background while the next pair runs: `views` = level 1 and level 1 with the
residual, at GT resolution in the plan's footprints (`zoom_views_eval.py views --prefix zt`)."""),
    code('''POST = {"thread": None, "error": None}
FAILED, OUT_OF_TIME = [], False

def tag_for(d, arm):
    return f"zt_{MODEL}_{d}{'_smoke' if SMOKE_TEST else ''}__{arm}"

def views_path(d, arm):
    return f"{ROOT}/views_{tag_for(d, arm)}.json"

def bench_cmd(d, arm):
    return ["python", "scripts/eval_bench.py", *HARNESS, "--weights", f"official:{MODEL}", "--datasets", d,
            "--modes", "pose", "--max-scenes", MAX_SCENES, "--tag", tag_for(d, arm), "--enhancement", "zoom_tto",
            "--variant", arm, "--zoom-tto", f"arm={arm},plan={PLAN[d]}", "--infer-only", "--skip-existing"]

def _views(items):
    try:
        for d, arm in items:
            t0 = time.time()
            try:
                sh(["python", "scripts/zoom_views_eval.py", "views", "--prefix", "zt", *HARNESS, "--tag", tag_for(d, arm), "--plan", PLAN[d],
                    "--weights", f"official:{MODEL}", *(zip_arg if d == "eth3d" else []), "--out", views_path(d, arm)],
                   f"{LOGS}/{tag_for(d, arm)}__views.log", quiet=True)
            except OutOfTime:
                raise
            except Exception as e:
                FAILED.append((tag_for(d, arm), f"views: {e}")); print("  FAILED:", tag_for(d, arm), e, flush=True)
                continue
            if not KEEP_EXPORTS:
                shutil.rmtree(f"{WORK}/workspace/evaluation/{tag_for(d, arm)}", ignore_errors=True)
            print(f"  views: {tag_for(d, arm)} in {(time.time() - t0) / 60:.1f} min (session {hours():.2f} h)", flush=True)
    except BaseException as e:
        POST["error"] = e

def wait_post():
    global OUT_OF_TIME
    if POST["thread"] is not None:
        POST["thread"].join(); POST["thread"] = None
    e, POST["error"] = POST["error"], None
    if isinstance(e, OutOfTime):
        OUT_OF_TIME = True; print("TIME BUDGET:", e, "- unfinished runs resume next session")
    elif e is not None:
        raise e

JOBS = [(d, a) for d in DATASETS for a in ARMS]     # pairs: (ETH3D real, ETH3D virtual), (HiRoom real, HiRoom virtual)
if RUN["t0"]:
    todo = [j for j in JOBS if not is_done(views_path(*j))]
    print("already done:", [tag_for(*j) for j in JOBS if j not in todo])
    for i in range(0, len(todo), NGPU):
        group = todo[i:i + NGPU]
        if OUT_OF_TIME or left_s() < 2400:
            OUT_OF_TIME = True; print("TIME BUDGET: not started here:", [tag_for(*j) for j in todo[i:]]); break
        t0, procs = time.time(), []
        for g, (d, arm) in enumerate(group):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            log = open(f"{LOGS}/{tag_for(d, arm)}__infer.log", "w")
            procs.append((d, arm, subprocess.Popen([str(c) for c in bench_cmd(d, arm)], stdout=log,
                                                   stderr=subprocess.STDOUT, env=env)))
            print(f"[GPU {g}] inference: {tag_for(d, arm)}", flush=True)
        try:
            ok = []
            for d, arm, p in procs:
                if p.wait(timeout=left_s() + 1) == 0:
                    ok.append((d, arm))
                else:
                    FAILED.append((tag_for(d, arm), "inference"))
                    print("".join(open(f"{LOGS}/{tag_for(d, arm)}__infer.log").readlines()[-40:]))
        except subprocess.TimeoutExpired:
            for *_, p in procs:
                p.kill()
            OUT_OF_TIME = True; print("TIME BUDGET reached during inference: resume next session"); break
        print(f"  inferred in {(time.time() - t0) / 60:.1f} min: {[tag_for(*j) for j in ok]}", flush=True)
        wait_post()
        if OUT_OF_TIME:
            break
        POST["thread"] = threading.Thread(target=_views, args=(ok,), daemon=True)
        POST["thread"].start()
    wait_post()
print("finished views:", [tag_for(*j) for j in JOBS if is_done(views_path(*j))], "| failed:", FAILED or "none")'''),
    md("""### 3 · Gate T0 (pre-registered, `configs/zoom_tto_analysis.yaml`)
T0a: real / level 1, fine-structure error on the pairs #9 acts on (each zoomed photo's source frame), CI upper bound
<= 0.95. T0b: real / virtual-zoom control < 1 (CI). T0c: real < virtual < level 1. T0d: ROI AbsRel non-inferior
(+0.005). Plus a check that both runs' level 1 is identical. **Anything but PASS stops #9** (docs/ZOOM_TTO.md §6)."""),
    code('''from IPython.display import Markdown, display
missing = [tag_for(*j) for j in JOBS if not is_done(views_path(*j))]
if missing:
    print("T0 NOT DECIDED: runs missing", missing, "- Save Version, then RESUME_FROM = its output and Run All")
elif RUN["analyse"]:
    sh([SCORER, "scripts/zoom_views_eval.py", "analyse", "--config", CONFIG,
        "--real", *[views_path(d, ARMS[0]) for d in DATASETS], "--virtual", *[views_path(d, ARMS[1]) for d in DATASETS],
        "--out-dir", ROOT],
       f"{LOGS}/analyse.log", timed=False, quiet=True)
    display(Markdown(open(f"{ROOT}/summary.md").read()))
    print("gates:", json.load(open(f"{ROOT}/gates.json")), "| SMOKE TEST (not the gate)" if SMOKE_TEST else "")
print(f"session {hours():.2f} h")'''),
    md("""### Save
The whole `zoom_tto/` folder is this version's output (also as `zoom_tto_results.zip`). At the end: copy
`zoom_tto/{summary.md, gates.json, T0_analysis.json, views_*.json}` into `experiments/results/zoom_tto/` and
`reports/figures/zoom_tto/t0_da3-small/`."""),
    code('''!cd /kaggle/working && rm -f zoom_tto_results.zip && zip -qr zoom_tto_results.zip zoom_tto && ls -la zoom_tto_results.zip'''),
]
NOTEBOOKS["18_zoom_tto"] = ZOOM_TTO_NOTEBOOK


PHOTO_RECON_NOTEBOOK = [
    md("""# 19 · Photo reconstructions: DA3-Small / DA3-Large, released and ZoomNest (no benchmark)
One folder of photos of one static scene -> four 3D reconstructions, setting **[official]** (released weights;
ZoomNest is training-free, enhancement #5, docs/ZOOMNEST.md):

| folder | what |
|---|---|
| `photo_recon/da3-small/released`, `photo_recon/da3-large/released` | `scripts/infer.py` unchanged |
| `photo_recon/da3-small/zoomnest`, `photo_recon/da3-large/zoomnest` | the same pass + where you zoomed, a second pass on virtual zoom views from the full-resolution photos, nested in (extra level-2 points in the cloud) |

Each folder: depth / confidence / **ray maps** (`.npy` + `.png`), `cameras.json`, `points.ply`, `scene.glb`,
`mesh.glb`, `transforms.json`, COLMAP text model, `preview.png`, `blender_import.py`, `blender_turntable.py`, and a zip.
Zoomed photos are found from EXIF (35-mm focal length >= 1.5x the most common lens; see `photo_recon/plan.json`).
No ground truth, no benchmark: reconstructions to look at.

**GIFs** (on your PC, needs Blender): download `photo_recon.zip`, unzip, run `python make_gifs.py` inside it ->
one turntable GIF per reconstruction + `gifs/comparison.gif` (2 × 2). Settings: **GPU T4 ×2** (one is used),
**Internet on**, input: your photos as a Kaggle dataset (keep the original files: EXIF holds the lens)."""),
    code(SETUP),
    md("### Configuration"),
    code('''import glob, json, os, subprocess, sys, time
NB_VERSION = "2026-12-12a"   # the cells of this notebook; must match the repo's notebooks/19_photo_recon.ipynb
_repo_nb = "".join("".join(c["source"]) for c in json.load(open("notebooks/19_photo_recon.ipynb"))["cells"])
assert f'NB_VERSION = "{NB_VERSION}"' in _repo_nb, (
    "These notebook cells are older (or newer) than the repo: File > Import Notebook > notebooks/19_photo_recon.ipynb")
PHOTOS = ""            # folder of your photos ("Copy path" in the Input panel); "" = the only photo folder under /kaggle/input
MODELS = ["da3-small", "da3-large"]
OUT = "/kaggle/working/photo_recon"
MESH = "tsdf"          # "tsdf" | "depth" | "none"
EXTRA = ["--turntable-crop", "1.0"]   # the turntable hides far background / sky (turntable.json); [] = keep all
                       # more options: ["--reference-f35", "26"] (35-mm focal of your 1x lens), ["--max-views", "60"]

from da3.io_utils import list_images
if not PHOTOS:
    cands = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/*", recursive=True)
                    if os.path.isfile(p)} , key=len)
    cands = [c for c in cands if len(list_images(c)) >= 2]
    assert cands, "no photo folder under /kaggle/input: attach your photos as a dataset (Add Input)"
    assert len(cands) == 1, f"several photo folders, set PHOTOS to one of: {cands}"
    PHOTOS = cands[0]
print("photos:", PHOTOS, "|", len(list_images(PHOTOS)), "images | models:", MODELS)'''),
    md("""### Reconstructions (DA3-Small, then DA3-Large; released + ZoomNest each)
Rerunning skips a model that is already complete (`--skip-existing`)."""),
    code('''t0 = time.time()
os.makedirs(OUT, exist_ok=True)
cmd = [sys.executable, "scripts/zoomnest_photos.py", "--images", PHOTOS, "--out", OUT, "--models", *MODELS,
       "--mesh", MESH, "--skip-existing", *EXTRA]
with open(f"{OUT}/run.log", "w") as f:
    p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
print("\\n".join(open(f"{OUT}/run.log").read().splitlines()[-40:]))
assert p.returncode == 0, f"failed (exit {p.returncode}): see {OUT}/run.log"
print(f"{(time.time() - t0) / 60:.1f} min")'''),
    code('''from IPython.display import Image, Markdown, display
display(Markdown(open(f"{OUT}/summary.md").read()))
plan = json.load(open(f"{OUT}/plan.json"))
print("zoomed photos:", plan["zoomed"] or "none (ZoomNest = released)", "| warnings:", plan["warnings"] or "none")
for m in MODELS:
    for arm in ("released", "zoomnest"):
        print(f"{m} / {arm} | columns: RGB | depth (red = near) | ray map (direction as RGB) | confidence (red = high)")
        display(Image(f"{OUT}/{m}/{arm}/preview.png", width=900))'''),
    md("""### Save
The whole `photo_recon/` folder is this version's output, also as `photo_recon.zip` (download it, unzip, then
`python make_gifs.py` with Blender installed; or open any `<model>/<arm>/blender_import.py` in Blender > Scripting)."""),
    code('''!cd /kaggle/working && rm -f photo_recon.zip && zip -qr photo_recon.zip photo_recon -x '*.zip' && ls -la photo_recon.zip'''),
]
NOTEBOOKS["19_photo_recon"] = PHOTO_RECON_NOTEBOOK


def main():
    out = Path(__file__).parent
    for name, cells in NOTEBOOKS.items():
        meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python"}, **METADATA.get(name, {})}
        nb = {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}
        (out / f"{name}.ipynb").write_text(json.dumps(nb, indent=1))
        print("wrote", out / f"{name}.ipynb")


if __name__ == "__main__":
    main()
