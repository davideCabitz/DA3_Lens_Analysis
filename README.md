<h1 align="center">Depth Anything 3: Reproduction and Enhancements</h1>

<p align="center">
  <b>Reproduce first, then try to beat it.</b><br>
  Our reimplementation of Depth Anything 3, checked against the released weights and the paper's benchmark,
  followed by nine pre-registered attempts to improve it, each measured against the original.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white">
  <img src="https://img.shields.io/badge/Backbone-DINOv2%20ViT-4B6EAF">
  <img src="https://img.shields.io/badge/Kaggle-GPU%20T4-20BEFF?logo=kaggle&logoColor=white">
  <img src="https://img.shields.io/badge/Open3D-TSDF-2E8B57">
  <img src="https://img.shields.io/badge/Blender-export-E87D0D?logo=blender&logoColor=white">
  <img src="https://img.shields.io/badge/license-MIT-green">
</p>

---

## The problem

**Depth Anything 3** (DA3; Lin et al., ByteDance Seed, [arXiv:2511.10647](https://arxiv.org/abs/2511.10647)) recovers
spatially consistent geometry from any number of images, with or without known cameras. Its two claims are
deliberately minimal: a **single plain transformer** (a vanilla DINOv2 ViT) is enough as backbone, and **depth + ray
maps** are enough as prediction target. With one image it is a monocular depth model; with many it estimates cameras
and a joint 3D reconstruction in one feed-forward pass.

The project had two goals:

1. **Reproduce** the paper: our own implementation of the architecture and losses, parity with the released weights,
   and the paper's Sec. 6 benchmark protocol.
2. **Improve on it**, with every change measured against the reproduced baseline under the same protocol.

### Setting and constraints

| | |
|---|---|
| Baseline | Released **DA3-Small / DA3-Base** weights (Apache-2.0), loaded into our own modules |
| Paper scale | ViT-L/G, 128 × H100, 200k steps, ~22 training datasets |
| Our compute | Kaggle T4 GPUs (16 GB), sessions of up to ~12 h: retraining DA3 is out of reach |
| Allowed changes | Training-free methods, add-on heads on frozen features, switchable LoRA adapters |
| Benchmark | The paper's Sec. 6 protocol through the **released harness** (pinned commit `3d835ec`): HiRoom, 7Scenes, DTU-64, ETH3D; pose AUC@3 / AUC@30, TSDF reconstruction F1 |
| Novelty rule | Anything already published, on any feed-forward 3D model, is **discarded or cited**, never claimed |
| Statistics | Every gate pre-registered, its config frozen by SHA-256 before the run; scene-cluster bootstrap CIs; stop on anything but PASS |

Every number carries its setting: **[paper]** copied from the paper, **[official]** released weights run by us,
**[official + LoRA / head]** released weights plus our trained add-on.

---

## How it works

```
 Paper + release          Our implementation          Baseline (Sec. 6)            Enhancements #1-#9
 ───────────────          ──────────────────          ─────────────────            ──────────────────
 DA3 paper          ──►   src/da3: ViT, camera   ──►  parity with official   ──►   idea from a measured weakness
 official code            tokens, Dual-DPT,           code, released harness,      novelty check, frozen gate,
 released weights         losses, geometry            Tab. 2 reproduced            virtual control, verdict
```

### 1. Reimplementation

We wrote DA3 from the paper in `src/da3/`: the DINOv2 ViT with within-view and cross-view attention through token
reordering (L_s : L_g = 2 : 1), camera tokens and the camera encoder E_c, the Dual-DPT head (depth + confidence, ray
map at half resolution), the camera head D_C, ray-map geometry (P = t + D·d, camera recovery by DLT + RQ) and the
full loss L_D + L_M + L_P + β L_C + α L_grad.

There are two model families, kept apart on purpose:
- **`da3-*`**: the released architecture, which loads the official checkpoints. This is the baseline.
- **`paper-*`**: only what the paper text describes, for optional from-scratch ablations. The paper-vs-release
  differences (layer layout, camera tokens, QK-norm / RoPE, ray resolution, ...) are tabulated in
  [`docs/PLAN.md`](docs/PLAN.md).

One finding came out of this stage. Read literally, the paper uses **one shared learnable camera token**. That makes
the network permutation-equivariant over views, so it cannot tell which view is the reference: in an overfit test the
camera loss stalls at **0.97**, against **0.065** with a separate reference-view token. Our `paper-*` preset uses the
two-token variant.

### 2. Parity with the released weights

Our modules and the official code, same weights, same input: the depth maps differ by at most **1.9e-5** (DA3-Small
and DA3-Base, monocular and multi-view, posed and unposed), the ray maps by 4.8e-7. While matching the checkpoints we
found that the release stores one shared LayerNorm under a single pyramid level, and that 42 released tensors are
never used in the forward pass. Our metric code equals the released harness to round-off (≤ 1e-15 on pose AUC).

### 3. Reproducing the benchmark

The released DA3-Small, run by us on every scene of HiRoom (30), 7Scenes (7) and DTU-64 (13) in 2 h 44 min on a
Kaggle T4, reproduces the paper's Tab. 2. Details are in the [results](#results).

### 4. Finding a better model

Since DA3 cannot be retrained here, improvements had to work on the frozen model. A multi-agent study generated
**35 ideas** and novelty-checked each one against the literature: **23 were discarded as already published**, and
the top 3 were run ([`docs/da3_enhancement_report.md`](docs/da3_enhancement_report.md)). From there the project
followed one rule: *start from a measured weakness, gate it cheaply, be a no-op elsewhere.*

Each attempt was planned in its own document **before** any result: hypotheses, a cheap gate with a threshold, a
stop rule, and a frozen config. From #6 on, a **virtual-zoom control** isolates the claimed cause: the same method fed
a fake zoomed view, made by enlarging the wide image, so it has the same tokens and geometry but no real extra
pixels.

The line of attempts is a chain: each one starts from what the previous one measured.

| # | Enhancement | Idea | Starting point | Verdict |
|---|---|---|---|---|
| 1 | [Self-Audit](reports/enhancement_1_self_audit.md) | DA3 estimates every camera twice (head and ray map): turn the disagreement into a failure score, a per-view pose choice and a GT-free depth uncertainty | the redundancy of DA3's outputs | **FAIL** (G3, G4) |
| 2 | [Foveated DA3](reports/enhancement_2_foveated.md) | focus views at full resolution, context views at a quarter of the tokens, in one pass | attention cost grows with views × resolution | **no-go** |
| 3 | [Pose-conditioned LoRA](reports/enhancement_3_lora.md) | DA3 conditioned on known poses teaches an unposed LoRA student | DA3 is the only feed-forward model with a pose input | **NO-GO** before training |
| 4 | [Lens-consistent DA3](reports/enhancement_4_lens.md) | give every view the same angular resolution in one pass | #2: depth scale follows the token grid | benchmark fix confirmed; **closed** on real photos |
| 5 | [ZoomNest](docs/ZOOMNEST.md) | a second pass on virtual zoom views where the photographer zoomed, nested into the first | #4: detail follows tokens | **FAIL** (Z1) |
| 6 | [poisson_zoom](docs/POISSON_ZOOM.md) | move only the zoomed pass's depth differences, by a screened Poisson solve | #5 failed at the borders | INCONCLUSIVE, stopped |
| 7 | [zoom_residual](docs/ZOOM_RESIDUAL.md) | a 1.28 M-parameter head reads the zoomed pixels and outputs a bounded depth correction | the frozen net never uses extra pixels | **FAIL** |
| 8 | [ray_lora](docs/RAY_LORA.md) | tell the network each patch's ray angles from known intrinsics, adapt with a LoRA | #4: DA3 cannot read the zoom itself | INCONCLUSIVE, stopped |
| 9 | [zoom_tto](docs/ZOOM_TTO.md) | fit a depth correction per scene so the zoomed photo agrees with the others | no network reads the pixels | **FAIL** |

---

## Results

### Reproduction of Tab. 2 (DA3-Small, camera-head poses)

AUC@3 / AUC@30 / F1 without poses, in points. DTU in the paper is the full DTU; ours is DTU-64, a subset, for pose only.

| Setting | HiRoom | 7Scenes | DTU-64 |
|---|---|---|---|
| [paper] DA3-Small, Tab. 2 | 9.5 / 75.2 / – | 14.0 / 78.7 / – | 30.6 / 91.2 |
| **[official] DA3-Small, run by us** | **9.7 / 75.2 / 18.3** | **14.6 / 78.2 / 38.9** | **30.8 / 91.2** |
| ray map, official RANSAC solver | 10.0 / 76.6 / 18.7 | 15.8 / 78.5 / 39.9 | 26.9 / 90.2 |
| ray map, our plain DLT (Eq. 1 + 2) | 6.1 / 72.2 / – | 12.2 / 77.7 / – | 4.9 / 79.9 |

The camera head reproduces Tab. 2 **within 0.6 points on all six AUC values**. The plain DLT of the paper's Eq. 2 is
far less robust than the official confidence-weighted RANSAC (DTU-64 AUC@3 4.9 vs 26.9), so it is never used for a
headline number.

### What the enhancements measured

**#1 Self-Audit**: the audit score is not a better reliability signal than DA3's own depth confidence, and the GT-free
calibration is too narrow (its 90% intervals cover 77% of the points). What holds: per-view head/ray fusion gives
**+1.2 AUC@3** on HiRoom, and an oracle choice shows about 2 AUC@3 of headroom the signals do not capture.

**#2 Foveated DA3**: in one mixed pass the two resolution groups come out at **different depth scales**, with a ratio
of about (context res / focus res)^0.7, around 0.6 at 252 px. Pose AUC@30 between a focus and a context view falls
from 76-83 to about 22, almost entirely in translation. This negative result became the seed of #4.

**#3 Pose-conditioned LoRA**: on 25 KITTI drives, the pose-conditioned DA3 gives **no better depth** than the unposed
one (ratio 0.995), although its cameras are about twice as accurate. The idea's teacher has nothing to teach, so the
pre-registered gate stopped it before training.

**#4 Lens-consistent DA3**:
- **The problem is real and large.** With 30% of the views zoomed 2×, the released DA3 puts them at about half their
  depth (scale ratio 1.89) and pose AUC@30 drops **from 79.8 to 48.9**.
- **With the true zoom, the fix works.** Equal angular resolution recovers **+16.0 AUC@30** with 22% fewer tokens,
  and +15 to +18 at every zoom in the confirmatory run.
- **The deployable version does nothing measurable** (+0.21 AUC@30): DA3's camera head barely sees zoom, so it
  cannot estimate the zoom itself.
- **On real photos** (46 iPhone photos of a fountain at 0.5× / 1× / 2×, COLMAP reference), AUC@30 goes from 44.3 to
  55.3 with DA3-Base. But no model gives a visibly better reconstruction, and the "zoom = moving closer" effect turned
  out to be already published for monocular depth (Noor and Arifin, [arXiv:2611.17903](https://arxiv.org/abs/2611.17903)):
  **cited, not claimed**.

**#5 ZoomNest**: replacing the zoomed frames' depth with a second pass made fine structure **worse**: 1.181
[1.107, 1.272] of the released model (n = 41 scenes). The diagnostic explains why: the second pass has no extra
detail even on its own pixels (1.005 [0.958, 1.063]), and 60% of the loss sits at the borders where it was nested in.

**#6-#9, the zoom roadmap** ([`reports/enhancements_6_9_zoom_roadmap.md`](reports/enhancements_6_9_zoom_roadmap.md)).
Pass rule for all four: fine-structure error ≤ 0.95 of the reference (CI upper bound) and real better than virtual.

| # | Gate | Detail vs reference (need ≤ 0.95) | Real vs virtual (need < 1) | Decision |
|---|---|---|---|---|
| 6 | P0 | 0.968 [0.941, 0.995] | 1.003 [0.998, 1.009] | INCONCLUSIVE, stopped |
| 7 | R0 | 1.036 [1.030, 1.044] | 1.002 [0.999, 1.003] | **FAIL** |
| 8 | RL0 | 0.969 [0.915, 1.008] | **0.990 [0.982, 0.996]** | INCONCLUSIVE, stopped |
| 9 | T0 | 1.814 [1.592, 2.112] | **0.987 [0.982, 0.992]** | **FAIL** |

**No attempt beat the released model by the pre-registered 5%.** This is an honest and informative result: across
nine attempts the project learned where DA3's limits are, and which fixes work.

### What we learned

**The paper reproduces.** Released DA3-Small matches Tab. 2 within 0.6 points, and our own modules match the official
code to 1e-5.

**DA3 reads distance partly from the patch grid.** Its depth scale follows how large things look in tokens: mixed
resolutions (#2) or mixed lenses (#4) split one reconstruction into differently scaled pieces. This is the project's
central measured finding.

**Scale is fixable; detail is not, with these tools.** With known intrinsics a zoomed view can share the wide views'
scale: #4 on the benchmark (+16 AUC@30), and #8's ray adapter on synthetic data (zoom-view depth error 0.94 → 0.093).
DA3's own camera encoder does about half of it without training (0.45).

**Depth detail follows tokens, not pixels.** Every training-free gain in fine structure (#4 v3, #5, #6) was matched
by the virtual control, so it came from extra tokens or views. The real extra pixels carry a small signal (~1%), and
only the geometry-aware attempts (#8, #9) could see it.

**The virtual control was decisive.** Without it, #6 (−3%) and #8 (−3%) would have looked like small wins.

---

## Tech stack

| Area | Tools |
|---|---|
| Model | PyTorch, our DA3 implementation (DINOv2 ViT, RoPE, QK-norm, Dual-DPT), safetensors, einops |
| Geometry | Ray maps, DLT + RQ camera recovery, Umeyama / RANSAC Sim(3), screened Poisson solver |
| Evaluation | Released DA3 benchmark harness (commit `3d835ec`), evo, Open3D TSDF fusion, Chamfer / F1 |
| Statistics | Scene-cluster bootstrap, sign-flip tests, Holm–Bonferroni, non-inferiority margins, pre-registered gates |
| Adaptation | Switchable LoRA (off = bit-identical to the release), zero-init ray embedding, residual heads |
| Reconstruction demos | pycolmap (SfM, PatchMatch MVS), gsplat (3D Gaussian Splatting), Blender (bpy) import |
| Infrastructure | Kaggle notebooks (T4 ×2) generated from one script, Kaggle CLI, ~240 pytest test functions, standard result records (`da3-result/1`) |

---

## Getting started

All GPU work runs on **Kaggle** through thin notebooks; locally we only run the CPU unit tests and generate the
notebooks.

```bash
# 1. Install (CPU is enough for the unit tests; torch comes from your environment)
pip install -e .
pip install -r requirements.txt

# 2. Run the unit tests
pytest -q

# 3. Regenerate the notebooks after editing notebooks/make_notebooks.py (never edit the .ipynb files)
python notebooks/make_notebooks.py

# 4. Push a notebook to Kaggle (GPU T4 x2 + Internet; retries until it runs)
python scripts/kaggle_run.py notebooks/03_eval.ipynb --user <kaggle-username>
```

| Notebook | What it does |
|---|---|
| `00_setup` | Kaggle limits, unit tests, GPU overfit and resume checks |
| `01_parity` | Parity of our modules with the official code on GPU |
| `02_train` | Optional reduced-scale training of the `paper-*` model |
| `03_eval` | Sec. 6 benchmark with the released harness, tables vs the paper |
| `04_demo_export` | Your own photos → depth, cameras, point cloud, mesh, Blender package |
| `05`-`07`, `10`, `11`, `15`-`18` | Enhancements #1-#9 (gates, analysis, records) |
| `09_compare_all` | Original DA3 vs every enhancement, same protocol only |
| `12`-`14` | Zoom demos with 3D Gaussian Splatting and COLMAP MVS |

To reconstruct your own photos, upload them as a Kaggle dataset, attach it to `04_demo_export` and set `MY_IMAGES`.
The notebook runs `scripts/infer.py --images <folder> --out <dir> --weights official:da3-base` and packs depth and
ray maps, cameras, `points.ply`, a TSDF mesh, `transforms.json`, a COLMAP model and `blender_import.py`. Full
procedures are in [`docs/BASELINE_RUNBOOK.md`](docs/BASELINE_RUNBOOK.md),
[`docs/KAGGLE_EXAMPLES.md`](docs/KAGGLE_EXAMPLES.md), [`docs/ENHANCEMENTS_RUNBOOK.md`](docs/ENHANCEMENTS_RUNBOOK.md)
and [`docs/KAGGLE_CLI.md`](docs/KAGGLE_CLI.md).

---

## How this project evolved

The final picture is not the first plan. The project started with three ideas ranked by a novelty-checked study,
watched all three fail their gates, and turned their **measured findings** into the next idea: #2's scale problem
became #4, #4's "detail follows tokens" became #5, and #5's border loss became #6. The zoom roadmap #6-#9 then tried
four increasingly invasive ways to make DA3 use real zoomed pixels.

Every plan document in [`docs/`](docs/) was written before its run, with its gates, frozen config hash and a
deviations log. Each report in [`reports/`](reports/) keeps the verdict exactly as the pre-registered rule gave it,
including the negative ones. The running status of the whole project is in [`CLAUDE.md`](CLAUDE.md) and
[`TODO.md`](TODO.md), and every run's record (config, seed, commit, metrics) is in
[`experiments/results/`](experiments/results/).

---

## Repository structure

```
src/da3/
├── backbone/        DINOv2 ViT, within-view / cross-view token reordering, RoPE, QK-norm, camera tokens
├── heads/           Dual-DPT: depth + confidence, ray map + confidence
├── camera/          camera encoder E_c, camera head D_C, pose encoding
├── geometry/        ray maps, P = t + D·d, Eq. 1 / Eq. 2 pose recovery
├── losses/          L_D, L_M, L_P, L_C, L_grad, GT normalisation
├── data/            multi-view datasets, view sampling, token-budget batching, KITTI
├── eval/            pose AUC, Sim(3) alignment, TSDF, Chamfer / F1, benchmark adapter
├── export/          PLY, transforms.json, COLMAP, GLB
├── compare/         standard result records and comparison tables
├── enhancements/    one sub-package per enhancement (self_audit, foveated, lens, zoomnest, poisson_zoom, ...)
├── zoomtrain/       shared pieces of the trained zoom enhancements (#7, #8)
└── zoomdetail/      zoom demos: COLMAP, gsplat, warp test
configs/             model, training and frozen analysis configs
scripts/             entry points: infer, eval_bench, parity, per-enhancement eval, Kaggle runner, Blender import
notebooks/           thin Kaggle notebooks, generated by make_notebooks.py
tests/               pytest unit tests (CPU)
experiments/         run registry and standard result records
docs/                plan, runbooks, one plan document per enhancement
reports/             baseline and enhancement reports, slide guides, figures
papers/              DA3 and DINOv2 papers
```

---

## Limitations and future work

- **Model size**: most enhancement results are on DA3-Small; #2 also ran on DA3-Base, and Base / Large otherwise only in the photo demos.
- **Benchmark coverage**: Sec. 6 was run on HiRoom, 7Scenes and DTU-64 (plus ETH3D for the zoom protocol); ScanNet++
  and the NVS benchmark were left out for compute.
- **Synthetic training data** for #7 and #8 holds only ~2× real detail in the zoomed views, and their gates used
  7 validation scenes; #8 never reached the benchmark.
- **Reduced-scale training** of the `paper-*` model is implemented and sanity-checked but was not part of the results.
- **Baselines**: VGGT, π³ and DA2 were not re-run; comparisons are against the released DA3 only.
- **Next step**: #8's ray adapter is the only line with a real-pixel effect whose CI excludes 1; a larger,
  higher-resolution training set and a real-photo benchmark are what it would need.

---

## References

- Lin, Chen, Liew, Chen et al. *Depth Anything 3: Recovering the Visual Space from Any Views.* arXiv:2511.10647, 2025.
- Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision.* TMLR 2024.
- Noor and Arifin. *Zoom In, Scale Out: Metric Depth Models Mistake Digital Zoom for Moving Closer.* arXiv:2611.17903, 2026.
- Yin et al. *Metric3D: Towards Zero-shot Metric 3D Prediction from a Single Image.* ICCV 2023.

Each enhancement document lists its own novelty check, with the closest prior work and what we may and may not claim.

## Team

Alfonso Antognozzi and Davide Cabitza, November 14 – December 10, 2026. Released under the [MIT License](LICENSE);
the DA3 weights keep their own licences (Small / Base Apache-2.0, Large CC BY-NC).

<p align="center"><sub>Developed for the course <i>Advanced Computer Vision</i>, University of Trento, 2026.</sub></p>
