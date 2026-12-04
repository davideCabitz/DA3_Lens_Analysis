# Zoom-detail demos 3a / 3b: do the zoomed photos add detail outside DA3?

Status 2026-12-04:
- **3a run: no clear gain** from the zoomed photos (mixed signs, §5 rule). The DA3 start loses 2.45 dB to the
  COLMAP start because DA3's cameras are about 1° (12–18 px) off, and the zoomed photos make them worse. See §8.
  Exploratory arms added (§5b: good cameras / stronger camera correction; §5c: no 0.5× photos, real vs virtual 2×),
  not run yet.
- **3b:** the first run's MVS arms failed when writing `fused.ply` (a pycolmap 4.x API change, fixed). The DA3 arms
  ran: preliminary, no gain (2 / 8 pairs). Rerun pending.

Notebooks `12_zoom_gs` (3a) and `13_zoom_mvs` (3b) run in parallel.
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
- **Exploratory subsets (§5c):** `1x` (the 34 1× training photos, no 0.5× and no 2×), `1x2x` (`1x` + the 4 training
  2× photos), `1xv2x` (`1x` + 4 virtual 2× views; `scripts/zoom_detail.py virtual`).

**Photo check (2026-12-04, EXIF + full-resolution crops of the originals):**
- **Capture:**
  - one iPhone 16 Pro, all 46 photos within 2 minutes (14:15:21–14:17:16);
  - daylight, ISO 50–100, 1/1300–1/4900 s;
  - no motion blur: the photos with the lowest sharpness scores are sharp at full resolution, and the low scores come
    from smooth stone and sky.
- **Lenses:**
  - The 1× and 2× photos come from the same main camera (6.765 mm f/1.78). The 2× photo is a 12 MP crop of its
    48 MP sensor; the 1× photo is 24 MP from the whole sensor.
  - So at native resolution a 2× photo has about 1.41× the linear pixel density of a 1× photo over the same region.
    At the 1600 px working size it has 2×, because the 1× photos are shrunk more.
  - The 0.5× photos come from a different camera, the ultrawide (2.22 mm f/2.2), whose EXIF f35 is a whole number
    (14 mm).
- **Pairs:** 5 of the 6 2× / 0.5× pairs were taken from the same spot (COLMAP: centres 1–3% of the distance to the
  fountain apart, axes 1–2° apart). IMG_4875 / IMG_4876 were not: 14% apart, axes 10° apart.
- **Transients:**
  - people on the steps in most 1× photos;
  - a walker and a bike in IMG_4853–4858;
  - a person close to the lens in IMG_4868;
  - auto exposure: mean brightness 109–149.
- **No photo is removed.** None is defective. Every result so far (#4's demo, #5's frozen plan, 3a's first run) used
  all 46, and the people are in most photos anyway. A cleaner set would be a new dataset (§8, open).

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

## 5b. Exploratory 3a arms (added 2026-12-04 after the first run; rules stated before they ran)

The first run (§8) showed that the registered comparison is confounded by DA3's camera error: about 1°, and worse with
the zoomed photos. Three arms were added after seeing those results, so they are **exploratory** and labelled so
everywhere (`EXPLORATORY_ARMS` in `scripts/zoom_detail.py`).

| arm | start | trained on | what changes |
|---|---|---|---|
| `gs_colmap_nozoom` | COLMAP SfM on `nozoom` (its own SfM: no point triangulated from a 2x photo) | `nozoom` (38) | the photos only |
| `gs_da3_po` | as `gs_da3` (the same DA3 pass) | `train` (42) | strong camera correction |
| `gs_da3_nozoom_po` | as `gs_da3_nozoom` | `nozoom` (38) | strong camera correction |

**Strong camera correction:**
- one Adam per photo, stepped only when that photo is drawn, so cameras do not drift on shared momentum;
- lr 1e-3 decaying exponentially to 1e-5 (the standard recipe: one shared Adam, 2e-5 → 2e-6);
- the same SE(3) delta in the camera frame; the EXIF intrinsics stay fixed;
- the published idea is InstantSplat's joint camera optimisation from a feed-forward start (§6).

Everything else is the same as the registered arms: seed, 15k steps, densification, evaluation.
**No tuning:** if lr 1e-3 turns out unstable, the arm is reported as it came out. Any re-tuned setting would be a new,
separately labelled arm.

**Rules (2 test views, descriptive):**
- **E1, zoom with good cameras:** `gs_colmap` vs `gs_colmap_nozoom`, with the §5 rule (better on both held-out 2x
  photos in all of PSNR, SSIM, LPIPS = "gain"; worse everywhere = "loss"; else "no clear gain").
- **E2, DA3 start after the correction:** `gs_da3_po` counts as "as good as the COLMAP start" if its mean 2x PSNR is
  within 0.5 dB of `gs_colmap`'s. For reference, the standard recipe was 2.45 dB behind. The camera check (median
  rotation error of the trained cameras against COLMAP) is reported next to it: standard recipe 0.90°, COLMAP 0.12°.
- **E3, zoom with a corrected DA3 start:** `gs_da3_po` vs `gs_da3_nozoom_po`, with the §5 rule.
- Descriptive only: `gs_da3_po` vs `gs_da3`.

**Reading:**
- E1 gain and E3 gain: 3DGS turns the 2x photos into detail, also from a DA3 start once its cameras are corrected.
- E1 gain, E3 not: the detail is usable with good cameras; DA3's start stays the bottleneck.
- E1 not a gain: even with COLMAP cameras, 3DGS does not turn the 4 training 2x photos into measurable detail on these
  2 views. 3a's answer is then "no" on this photo set, whatever the start.

`gs-report` computes the verdicts (section "Decisions" of `summary.md`, `decisions` in `summary.json`).

## 5c. Exploratory 3a arms without the 0.5× photos, and a virtual-2× control (added 2026-12-04, before running)

**Why.** The registered design has three weaknesses (discussion of 2026-12-04):
- The 0.5× photos are in both arms. They come from another camera and degrade DA3's cameras: median rotation error
  1.05° against 0.63° for the 1× photos.
- "With zoom" also means "4 more photos".
- At 1600 px the 2× photos have twice the 1× pixel density, but only 1.41× at native resolution (§2).

All three arms use the COLMAP start (good cameras), so the zoom question is asked without DA3's camera error:

| arm | start | trained on |
|---|---|---|
| `gs_colmap_1x` | COLMAP SfM on `1x` | 34 × 1× |
| `gs_colmap_1x2x` | COLMAP SfM on `1x2x` | 34 × 1× + 4 × 2× (real) |
| `gs_colmap_1xv2x` | COLMAP SfM on `1xv2x` | 34 × 1× + 4 × 2× (virtual) |

**Virtual 2× view** (`photos.add_virtual_zooms`, from `sfm_train`'s poses and sparse points). For each training 2×
photo:
- **Partner:** the wide (0.5×) training photo whose centre is nearest, i.e. the same-spot partner. Pairs:
  4875 / 4876, 4879 / 4880, 4881 / 4882, 4885 / 4886.
- **Camera:** placed at the partner's centre and aimed at the point the real 2× photo looks at (its optical axis at
  the median depth of its sparse points). It keeps the real photo's roll and its EXIF intrinsics.
- **Pixels:** warped from the partner's **full-resolution** original by the exact rotation + focal-change homography,
  about 1.36× upsampling.

The virtual view therefore has the same framing, focal length and count as the real 2× photos, and almost the same
viewpoint (except the 4875 / 4876 pair, 14% apart, which is why the view is re-aimed). But it carries only the detail,
colour and sharpness that the wide photo has. Each arm has its own SfM, so no point is triangulated from a photo the
arm does not use.

**Rules** (§5 rule = better on both held-out 2× photos in all of PSNR, SSIM, LPIPS):
- **E4, zoom without the ultrawide:** `gs_colmap_1x2x` vs `gs_colmap_1x`.
- **E5, real optical detail:** `gs_colmap_1x2x` vs `gs_colmap_1xv2x`. Same count, framing and viewpoints; only the
  real 2× pixels differ.
- Descriptive only: `gs_colmap_1xv2x` vs `gs_colmap_1x` (more views at the same framing, no new detail).

**Reading:**
- E4 gain and E5 gain: the real 2× photos add detail that 3DGS uses, beyond extra views and framing.
- E4 gain, E5 not: the gain comes from the extra views / framing, not from the zoom's optical detail.
- E4 not a gain: no measurable zoom gain even without the ultrawide and with good cameras.

**Limits that stay:**
- 1 scene and 2 test views.
- The 1600 px working size: the 2× advantage at native resolution is only 1.41×.
- The virtual views also differ in colour (ultrawide pipeline), which PSNR sees.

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

**Second sessions (2026-12-04):**
- **12 (exploratory arms, §5b + §5c):**
  - re-import the notebook (NB_VERSION 2026-12-04c);
  - attach the latest earlier output and set `RESUME_FROM` to it;
  - Run All. Only the new jobs run:
    - on the CPU: the virtual 2× views, and SfM `nozoom` / `1x` / `1x2x` / `1xv2x`;
    - on the GPUs: 6 trainings and their test views;
    - then the report (all 10 arms) and the video (6 arms, `VIDEO_ARMS`).
  - About 2 h. If a session with version 2026-12-04b already finished its 3 arms, resuming from its output runs only
    the 3 §5c arms (about 1 h).
- **13 (MVS fix):**
  - the cells did not change, so no re-import is needed;
  - attach the first run's output and set `RESUME_FROM`, so that SfM and DA3 are skipped;
  - PatchMatch and fusion run again, about 30 min on 2 GPUs, then the warp test with all 4 arms.

## 8. Results

### 3a: Gaussian Splatting (run 2026-12-04, notebook 12, commit 6bebebe, 12 / 12 tests passed; 2x T4) [official]

Records: [reports/figures/zoom_detail/3a_gs/](../reports/figures/zoom_detail/3a_gs/)
- `summary.md`, `summary.json`;
- `<arm>_eval.json` and `<arm>_train.json` per arm;
- the two DA3 passes' cameras;
- panels as JPEG.

Run facts:
- COLMAP registered 42 / 42 (`train`) and 46 / 46 (`all`) photos, with the focal lengths exactly the EXIF ones.
- Each arm trained 15k steps in about 31 min on one T4.

**Held-out 2x photos** (primary; higher PSNR / SSIM and lower LPIPS are better):

| arm | IMG_4877 PSNR / SSIM / LPIPS | IMG_4883 PSNR / SSIM / LPIPS | mean PSNR / SSIM / LPIPS | training-view PSNR |
|---|---|---|---|---|
| `gs_da3` (DA3 start, with 2x) | 14.11 / 0.390 / 0.552 | 16.07 / 0.532 / 0.476 | 15.09 / 0.461 / 0.514 | 23.4 |
| `gs_da3_nozoom` (DA3 start, no 2x) | 13.98 / 0.427 / 0.674 | 15.33 / 0.522 / 0.460 | 14.65 / 0.475 / 0.567 | 23.3 |
| `gs_colmap` (COLMAP start, with 2x) | 17.25 / 0.503 / 0.430 | 17.83 / 0.567 / 0.345 | 17.54 / 0.535 / 0.388 | 25.4 |
| `da3_points` (DA3's points, untrained) | 11.16 / 0.392 / 0.938 | 8.29 / 0.348 / 0.970 | 9.73 / 0.370 / 0.954 | n.a. |

The held-out 0.5x photos give the same ranking. Mean PSNR / LPIPS:
- `gs_colmap`: 14.13 / 0.564;
- `gs_da3`: 13.03 / 0.605;
- `gs_da3_nozoom`: 12.82 / 0.665;
- `da3_points`: 11.97 / 0.898.

**Decision (§5 rule): no clear gain.** The signs are mixed.
- On IMG_4877, `gs_da3` wins PSNR (+0.13) and LPIPS (−0.122) but loses SSIM (−0.038).
- On IMG_4883, it wins PSNR (+0.74) and SSIM (+0.009) but loses LPIPS (+0.016).
- The mean LPIPS is better with the 2x photos (−0.053). That is descriptive only.

**What dominates the result: DA3's start, not the zoomed photos.**
- The DA3-started splats are 2.45 dB worse than the COLMAP start on the 2x photos, with LPIPS +0.126.
- They are visibly full of needle-shaped floaters across the whole image (`panel_IMG_4877.jpg`, `panel_IMG_4883.jpg`).
- The COLMAP start renders the fountain much more cleanly, including the statues and the background buildings.

**Diagnosis (post hoc, from the run's camera files).** We compared every arm's training cameras with COLMAP on all
46 photos (EXIF intrinsics fixed), after a Sim(3) on the camera centres. The check was computed from the downloaded
result files; from the next run on, `gs-report` prints the same check itself.

| cameras | rotation error deg: median / max | in px at the EXIF focal: median / max | centre error: median / max |
|---|---|---|---|
| DA3-Large on `train` (start of `gs_da3`) | 0.96 / 7.08 | 18 / 238 | 1.8% / 11.8% |
| … after 15k steps of pose refinement | 0.90 / 6.83 | 17 / 235 | 1.6% / 11.7% |
| DA3-Large on `nozoom` (start of `gs_da3_nozoom`) | 0.64 / 2.51 | 12 / 40 | 1.2% / 6.0% |
| … after 15k steps | 0.57 / 2.28 | 11 / 39 | 0.9% / 5.9% |
| COLMAP on `train` (start of `gs_colmap`) | 0.11 / 0.15 | 2 / 6 | 0.1% / 0.2% |

Centre errors are relative to the median camera distance from the centroid.

1. **DA3's cameras are about 10× too coarse for photometric fitting.**
   - Typical rotation error is about 1°, i.e. 12–18 px, against COLMAP's 2 px.
   - DA3's focal lengths are 0.92–1.08× the EXIF ones. The training uses EXIF intrinsics with DA3's poses, which adds
     up to about 50 px at the image edge.
   - 3DGS needs about 1 px of consistency between the photos. It fits the disagreement with view-specific floaters.
2. **The training's pose refinement barely corrects this** (0.96° → 0.90°).
   - It uses gsplat's per-camera SE(3) delta at lr 2e-5 (§3), which is tuned for COLMAP-level noise.
   - Starts from feed-forward models need a much stronger joint pose optimisation (InstantSplat, §6).
3. **The zoomed photos make DA3's cameras worse.**
   - Adding the 4 2x photos raises the median rotation error from 0.64° to 0.96° and the maximum from 2.5° to 7.1°.
   - The worst cameras are the same-spot 0.5x / 2x pair IMG_4885 / IMG_4886. IMG_4886 is in both subsets and goes
     from 2.5° to 7.1°.
   - This is #4's mixed-lens problem again (LENS.md), here with DA3-Large in `orient` mode.
   - So `gs_da3` vs `gs_da3_nozoom` compares "zoom detail + worse cameras" with "no zoom detail + better cameras".
     The registered comparison is **confounded**: "no clear gain" says the zoom detail is not usable *with DA3's
     cameras as they are*. It does not say whether the detail itself is usable.
4. **`da3_points` is not an informative reference.**
   - It renders DA3's raw points as opaque Gaussians, with no training.
   - Its test-camera refinement drifted by 7–20°.
   - Only "training is needed" can be read from it.

Two minor facts about the evaluation:
- Test-camera refinement: `l1_start` in `eval.json` is the L1 at the start of the full-resolution stage, i.e. after
  the half-resolution stage, so `l1_start ≈ l1_end` is expected.
- `gs_da3_nozoom` / IMG_4878 (0.5x): the refinement moved 17°. That view's 0.5x numbers are unreliable. The 2x
  views moved ≤ 1.7° in every trained arm.

Can be said:
- With DA3-Large's cameras and points as the start and gsplat's standard recipe, the zoomed photos do not give a clear
  gain on the held-out 2x photos.
- On this photo set, the COLMAP start is clearly better than DA3's start for 3DGS: 2.45 dB, because of DA3's camera
  error.
- Adding zoomed photos degrades DA3-Large's own cameras.

Cannot be said:
- that the zoomed photos carry no usable detail. With COLMAP cameras, the zoom was never removed (there is no
  `gs_colmap_nozoom`).
- anything beyond one scene and 2 test views.

**Follow-up:** the exploratory arms are in notebook 12 (`EXPLORATORY = True`, NB_VERSION 2026-12-04c); results pending.
- §5b: `gs_colmap_nozoom`, `gs_da3_po`, `gs_da3_nozoom_po`.
- §5c: `gs_colmap_1x`, `gs_colmap_1x2x`, `gs_colmap_1xv2x`, with the 0.5× photos left out and a virtual-2× control.

The focal lengths stay EXIF: the problem is DA3's poses, and the EXIF focal lengths are right (#4).

**Open (needs new photos, not code):** a cleaner dataset.
- 1× / 2× pairs from the same spot instead of 0.5× / 2×, and 10 or more of them, so that there are enough held-out 2×
  views for statistics;
- exposure locked (AE/AF lock), and few people (early morning).

### 3b: multi-view stereo

**First run 2026-12-04 (notebook 13): the MVS arms failed at the last step.**
- SfM worked: 42 / 42, 38 / 38 and 46 / 46 photos registered, pycolmap 4.2.1 with CUDA.
- PatchMatch stereo and fusion ran: 719k fused points (`train`) and 681k (`nozoom`).
- Writing the result failed. pycolmap 4.x's `stereo_fusion` writes a binary model into an existing *directory* by
  default (`output_type="bin"`); only `output_type="ply"` writes `fused.ply`.
- Fixed in `colmap_io.dense`: it passes `output_type="ply"`, and falls back to exporting the returned reconstruction.
- PatchMatch must run again, because its workspaces were in `/tmp`.

**Preliminary, DA3 arms only:**

| arm | points | in the detail region | coverage of the 2x views | warp error (1 − SSIM), own / common pixels |
|---|---|---|---|---|
| `da3` | 3.0M | 1.82M | 0.521 | 0.645 / 0.616 |
| `da3_nozoom` | 3.0M | 1.68M | 0.504 | 0.636 / 0.623 |

- `da3` is better in only 2 / 8 pairs (median difference +0.011, i.e. worse). Under the §5 rule that is no gain,
  as #5 predicts.
- These numbers are not final. "Common pixels" here are those of the two DA3 arms only; the full run, with the MVS
  arms, scores on the pixels all four arms cover.
