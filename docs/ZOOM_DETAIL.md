# Zoom-detail demos 3a / 3b: do the zoomed photos add detail outside DA3?

Status 2026-12-03: implemented, not run yet. Notebooks `12_zoom_gs` (3a) and `13_zoom_mvs` (3b) run in parallel.
**These are demos, not enhancements of DA3:** every method used here is published (§6). Nothing here is claimed as new.

## 1. Why, after #5

- #4 (LENS.md v3) and #5 (ZOOMNEST.md §14) both found that **DA3 itself does not turn extra pixels into finer depth**.
  Its depth detail follows the tokens spent on an object. A zoomed photo re-run through DA3 (level 2) had no extra
  detail on its own pixels (1.005 [0.958, 1.063]), and nesting it into the released pass made the result worse
  (Z1 FAIL, 1.181).
- What is still open is whether the zoomed photos carry detail that a method **downstream** of DA3 can use when DA3
  provides the start. Two standard downstream methods:
  - **3a**: 3D Gaussian Splatting started from DA3's cameras and points, where the photos themselves are fitted;
  - **3b**: classical multi-view stereo on the full-resolution photos, compared with DA3's own cloud.
- Each demo trains or reconstructs once with the zoomed photos and once without them, and also once with a COLMAP
  start (3a) or against DA3's cloud (3b).

## 2. Photos, intrinsics, hold-out (`src/da3/zoomdetail/photos.py`)

- **Fountain_Zoom:** 46 iPhone photos.
  - 34 at 1× (24 mm): IMG_4841–4874.
  - 6 same-spot pairs at 2× (48 mm, odd numbers) and 0.5× (14 mm, even numbers): IMG_4875–4886.
- **Held out** (fixed 2026-11-30 before any run, ZOOMNEST.md §8): the 2× photos **IMG_4877** and **IMG_4883** (the test
  views), plus their same-spot 0.5× partners IMG_4878 and IMG_4884. No arm ever trains on them.
- **Subsets:**
  - `train`: 42 photos (34 × 1×, 4 × 2×, 4 × 0.5×);
  - `nozoom`: `train` without its 2× photos (38);
  - `all`: 46 photos, used for the evaluation cameras only.
  "Zoomed" means a focal length at least 1.5× the dominant lens.
- **Working copies:** EXIF orientation applied, longest side 1600 px, saved as PNG. They are also the test ground truth.
- **Intrinsics:** pinhole, f = f35 / 43.27 mm × image diagonal, principal point at the centre. They are held fixed
  everywhere, including in COLMAP: #4 found COLMAP's free 2× focal length about 30% too long. `sfm` stops if COLMAP
  changed them.

## 3. Demo 3a: Gaussian Splatting (notebook 12, `gs.py`)

| arm | start | trained on |
|---|---|---|
| `gs_da3` | DA3-Large (`orient`) on `train`: cameras + confidence-filtered points (≤ 600k) | `train` (42) |
| `gs_da3_nozoom` | DA3-Large on `nozoom` | `nozoom` (38) |
| `gs_colmap` | COLMAP SfM on `train` (EXIF intrinsics fixed): cameras + sparse points | `train` (42) |
| `da3_points` | DA3's points as Gaussians (opacity 0.9, SH 0), **no training** | — (reference) |

- **Recipe, the same for every trained arm.** gsplat's `simple_trainer` defaults:
  - 15k steps; L = 0.8 L1 + 0.2 (1 − SSIM); SH degree up to 3;
  - `DefaultStrategy` densification until step 7.5k;
  - anti-aliased rasterisation, because the set mixes three sampling rates (0.5× / 1× / 2×) of the same surfaces;
  - one SE(3) refinement per training camera (lr 2e-5), applied to the COLMAP start too.
- **Test views:**
  - COLMAP on all 46 photos gives the held-out cameras.
  - They are Sim(3)-aligned into each arm's refined training cameras.
  - Each one is then refined photometrically with the Gaussians frozen (half resolution, then full), as pose-free
    novel-view benchmarks do.
  - Metrics: PSNR, SSIM, LPIPS (AlexNet).
  - Primary: the two 2× views. The 0.5× views are reported too.
- **Outputs:**
  - `zoom_gs/report/summary.md`;
  - `panel_<view>.png`: the photo next to every arm, full view and centre crop;
  - `flythrough.mp4`: along the 1× photos into a held-out 2× view, every arm side by side;
  - `<arm>/gaussians.ply` (INRIA 3DGS format, for any 3DGS viewer).

## 4. Demo 3b: multi-view stereo, GT-free warp test (notebook 13, `colmap_io.py`, `warp.py`)

| arm | geometry | photos |
|---|---|---|
| `mvs` | COLMAP SfM (EXIF intrinsics fixed) + PatchMatch stereo (geometric consistency) + fusion | `train` (42) |
| `mvs_nozoom` | the same | `nozoom` (38) |
| `da3` | DA3-Large `orient` depth maps as points (confidence ≥ median, depth edges removed) | `train` |
| `da3_nozoom` | the same | `nozoom` |

There is no ground-truth geometry, so the test asks how well an arm's geometry re-predicts a photo it never saw:

1. **Common frame.** Every cloud is Sim(3)-aligned (RANSAC on the shared training cameras) into the frame of COLMAP
   on all 46 photos (the evaluation model).
2. **Render.** The cloud is rendered into the held-out 2× photo as a depth map. The renderer z-buffers square splats
   of half the arm's own point spacing, so a sparse cloud is not punished for holes it does not have.
3. **Sources.** These are the 4 training photos that share the most sparse points with the held-out photo, the same
   for every arm. They are used only for their colours.
4. **Warp.** Each source is warped into the held-out photo through the rendered depth. A pixel is kept only if the
   source sees it: the same cloud is rendered into the source, with 3% depth tolerance.
5. **Error.** 1 − SSIM (grey, 7 × 7 box) between the held-out photo and the warped source. It is taken over windows
   that are fully valid, on **the pixels every arm covers** (primary) and on each arm's own pixels.
6. **Also reported:** point count and spacing in the detail region (the box around the sparse points the held-out
   photos see), coverage, and the Sim(3) residual.

**Caveat on `mvs` vs `da3`.** The warp test scores geometry together with registration. The MVS clouds sit on COLMAP
cameras, which align almost exactly with the evaluation model. DA3's clouds carry DA3's camera error, which the
camera-only Sim(3) does not remove. `mvs` vs `mvs_nozoom` and `da3` vs `da3_nozoom` are like-for-like. `mvs` vs `da3`
is not, and is reported as such.

**Outputs:**
- `zoom_mvs/report/summary.md`;
- `panel_<target>.png`: the photo, each arm's points rendered, centre crops, depth;
- `warp.json`: every (target, source) pair;
- `aligned/<arm>.ply`: every arm in one frame (≤ 5M points) for MeshLab / Blender;
- `mvs_*/fused.ply`: the full MVS clouds.

## 5. What would count as "the zoomed photos add detail" (stated before the runs, 2026-12-03)

There are 2 test views, so the decision is descriptive: no statistics, and every arm and view is reported.
- **3a:** `gs_da3` beats `gs_da3_nozoom` on **both** held-out 2× photos in **all three** of PSNR, SSIM and LPIPS.
  Mixed signs mean "no clear gain".
- **3b:** `mvs` has a lower common-pixel warp error than `mvs_nozoom` in **at least 6 of the 8** (target, source) pairs.
  The same rule applies to `da3` vs `da3_nozoom`: #5 predicts no gain there.
- **Expected outcome:** a gain for 3a and for MVS, and none for DA3's own cloud. That would locate the usable zoom
  detail in the photos, where pixel-level methods can use it, and not in DA3's tokens. Even this expected result is a
  demo finding (§6).

## 6. What can and cannot be claimed

Published, not ours:
- 3D Gaussian Splatting (Kerbl et al., SIGGRAPH 2023) and gsplat (Ye et al., arXiv:2409.06765);
- 3DGS started from a feed-forward geometry model with joint pose refinement (InstantSplat, Fan et al.,
  arXiv:2403.20309, from DUSt3R / MASt3R);
- anti-aliased multi-scale splatting (Mip-Splatting, Yu et al., CVPR 2024);
- COLMAP SfM and PatchMatch MVS (Schönberger and Frahm, CVPR 2016; Schönberger et al., ECCV 2016);
- DA3's own feed-forward 3DGS head (DA3 paper, Sec. 5).

Can be said:
- with DA3 as the start, a standard downstream method does or does not turn the zoomed photos into visible extra
  detail on this photo set;
- how DA3's start compares with COLMAP's for 3DGS here;
- how DA3's cloud compares with classical MVS in the zoomed region.

Cannot be said:
- anything about DA3's architecture or training (#4 / #5 cover that);
- any generalisation beyond one scene and 2 test views;
- "an enhancement of DA3".

Setting tag for every number: **[official]**, the released DA3 weights run by us. The DA3-Large weights are CC BY-NC.

## 7. Running (details: ENHANCEMENTS_RUNBOOK.md §3e)

Push the repo. For each notebook, import it on Kaggle and set:
- **Accelerator:** GPU T4 ×2;
- **Internet:** on;
- **Input:** the Fountain_Zoom photos (`PHOTOS` = "" finds the folder that holds IMG_4877).

Then Save Version → Save & Run All.
- **Times:**
  - 12: ~2.5–3.5 h (gsplat compiles once, ~10 min);
  - 13: ~1.5–2 h.
- **Concurrency:** the two notebooks are independent. If Kaggle refuses a second GPU session on one account, the
  project partner runs the other one on their own account.
- **Resume:** both stop themselves at 11 h (`STOP_H`). To resume, attach the output, set `RESUME_FROM` and Run All;
  finished steps are skipped.
- **Send back:** `zoom_gs_results.zip` and `zoom_mvs_results.zip`. They hold the summaries, panels, per-view scores
  and logs, but no point clouds or Gaussians; those stay downloadable in each notebook's output.

## 8. Results

Pending.
