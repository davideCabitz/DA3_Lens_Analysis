# Zoom-detail demos 3a / 3b: do the zoomed photos add detail outside DA3?

Status 2026-12-04:
- **3a: no clear gain** from the zoomed photos (mixed signs, §5 rule). The DA3 start loses 2.45 dB to the COLMAP
  start because DA3's cameras are about 1° (12–18 px) off, and the zoomed photos add a few badly wrong cameras.
- **3a exploratory arms** (§5b, §5c): **no clear gain in E1, E3, E4 or E5; E2: the COLMAP start stays better.**
  - The zoomed photos give no measurable detail even with COLMAP cameras and without the 0.5× photos.
  - A virtual 2× with no new detail does as well as the real one.
  - The limit is the 3DGS reconstruction's own quality (fine detail missing in every arm), not the photo resolution.
  - 3a is closed on this photo set. See §8.
- **3b, after the renderer fix:** both checks passed (fill ≥ 0.92, 8 / 8 pairs measurable).
  - **MVS: no gain** (2 / 8 pairs): the two clouds are practically identical.
  - **DA3's own cloud: "gain" by the §5 rule** (6 / 8, exactly the threshold).
    - Small: −0.006 in 1 − SSIM, against a gap of 0.08 to MVS.
    - Mixed on IMG_4877.
    - Most likely more depth maps / tokens on the zoomed region, not optical detail (no virtual control in 3b).
  - The second run's scoring was invalid: MVS points were drawn as 1 px dots. That fix was made after seeing it, with
    the checks stated before the rerun (§8).

Notebooks `12_zoom_gs` (3a) and `13_zoom_mvs` (3b) run in parallel. **Next: demo 3c** ([FAR_ZOOM.md](FAR_ZOOM.md),
planned 2026-12-05): a new capture with far photos and 2× / 5× photos of details, which this photo set could not test.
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
2. **Render.** The cloud is rendered into the held-out 2× photo as a depth map.
   - The renderer z-buffers squares at least as wide as the arm's own splat size: the median distance to the 4th
     nearest point in the detail region. So every cloud renders solid wherever it has points, whatever its density.
   - Fixed 2026-12-04 after the second run. Before, the squares were rounded down, and a cloud just under 2 px spacing
     rendered as a speckle (§8).
   - Check: each render's fill (covered / covered after closing holes up to 6 px) must be ≥ 0.8 for every arm.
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

**Third session of 13 (warp-test fix, §8 3b):**
- The cells did not change, so no re-import is needed: the notebook clones the repo with the fixed `warp.py` /
  `zoom_detail.py`.
- Attach the **second** run's output (the one with the MVS clouds) and set `RESUME_FROM` to it.
- Run All. SfM, DA3 and PatchMatch are all skipped. Only the tests (now 19 + 1 skipped), the photo preparation and the
  scoring run: about 10 min in all, most of it installing pycolmap.
- Send back `zoom_mvs_results.zip`.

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
   - Corrected in the second session (next section): with the robust alignment, the median barely changes
     (0.74° → 0.79°); the damage is a few badly wrong cameras (maximum 2.7° → 7.7°).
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

**Follow-up:** the exploratory arms of §5b / §5c ran in a second session (next section). The focal lengths stay EXIF:
the problem is DA3's poses, and the EXIF focal lengths are right (#4).

### 3a exploratory arms (second session 2026-12-04, NB_VERSION 2026-12-04c, commit fde5604, 13 / 13 tests passed; 2x T4) [official]

**Exploratory:** these arms were added after the first results (§5b / §5c), with their rules stated before they ran.

Records: the same folder ([reports/figures/zoom_detail/3a_gs/](../reports/figures/zoom_detail/3a_gs/)). It now also
holds:
- `summary.md` / `summary.json` with all 10 arms and verdicts E1–E5;
- `virtual.json` (the virtual 2× pairs);
- `sfm_all_model.json` (the evaluation cameras);
- `detail_crops_colmap_arms.jpg` (1:1 crops, see below).

Run facts:
- The session resumed from the first output. The 4 registered arms were not retrained, and their records are identical
  to the first run's.
- Virtual 2× views: 4 / 4 built, 100% inside the wide photo, 1.36× upsampling.
  - Partner centres are 1.9–2.6% of the depth apart.
  - IMG_4875 / IMG_4876 is the exception: 17.7% apart, re-aimed by 9.1°.
- COLMAP registered every photo, with focal lengths exactly the EXIF ones: 34 / 34 (`1x`), 38 / 38 (`1x2x`, `1xv2x`,
  `nozoom`).
- Each arm trained 15k steps in 31–33 min.

**Held-out photos:** mean of the two 2× views, and of the two 0.5× views. Per view: `summary.md`.

| arm | trained on | 2×: PSNR / SSIM / LPIPS | 0.5×: PSNR / LPIPS | training-view PSNR |
|---|---|---|---|---|
| `gs_colmap` (registered) | 42 (4 × 2×) | 17.54 / 0.535 / 0.388 | 14.13 / 0.564 | 25.4 |
| `gs_colmap_nozoom` | 38 (no 2×) | 17.54 / 0.527 / 0.378 | 14.27 / 0.507 | 25.5 |
| `gs_colmap_1x` | 34 × 1× | 17.35 / 0.525 / 0.369 | 12.82 / 0.543 | 26.3 |
| `gs_colmap_1x2x` | 34 × 1× + 4 × 2× | 17.76 / 0.533 / 0.382 | 13.38 / 0.540 | 26.1 |
| `gs_colmap_1xv2x` | 34 × 1× + 4 × virtual 2× | 17.81 / 0.535 / 0.391 | 12.72 / 0.551 | 25.8 |
| `gs_da3` (registered) | 42 (4 × 2×) | 15.09 / 0.461 / 0.514 | 13.03 / 0.605 | 23.4 |
| `gs_da3_po` | 42 (4 × 2×) | 14.60 / 0.452 / 0.550 | 13.01 / 0.625 | 23.9 |
| `gs_da3_nozoom_po` | 38 (no 2×) | 14.67 / 0.475 / 0.540 | 13.17 / 0.635 | 23.5 |

**Decisions** (rules of §5b / §5c, stated before the runs):
- **E1, zoom with COLMAP cameras: no clear gain.** The mean PSNR is unchanged (−0.00 dB).
  - IMG_4877: PSNR −0.20, SSIM +0.008, LPIPS +0.012.
  - IMG_4883: PSNR +0.19, SSIM +0.007, LPIPS +0.008.
- **E2: the COLMAP start is better.**
  - `gs_da3_po` is 2.94 dB behind `gs_colmap`, against 2.45 dB for the standard recipe.
  - Against `gs_da3`, the strong correction is −0.49 dB, LPIPS +0.036.
- **E3, zoom with a corrected DA3 start: no clear gain.**
- **E4, zoom without the 0.5× photos: no clear gain.**
  - PSNR and SSIM are better on both views: +0.72 / +0.11 dB.
  - LPIPS is worse on both views: +0.005 / +0.022.
- **E5, real vs virtual 2×: no clear gain.**
  - PSNR and SSIM are the same: −0.00 / −0.09 dB.
  - LPIPS is slightly better with the real photos: −0.013 / −0.004.
- Descriptive: the virtual 2× views alone give +0.46 dB over `gs_colmap_1x`, with LPIPS +0.022.

**Reading** (§5b / §5c):
- E1 is not a gain. So 3a's answer on this photo set is "no", whatever the start.
- E4 is not a gain either: there is no measurable zoom gain even without the ultrawide and with good cameras.
- E4's small PSNR gain (+0.41 dB) is matched by the virtual 2× (+0.46 dB). So it comes from more views of that
  region, not from the zoom's optical detail.

**Strong camera correction does not rescue DA3's start.** Camera check from `gs-report`:

| arm | rotation error, start → trained (median / max) |
|---|---|
| `gs_da3_po` | 0.79° / 7.7° → 0.80° / 6.3° |
| `gs_da3_nozoom_po` | 0.74° / 2.7° → 0.42° / 2.3° (13 → 8 px) |
| COLMAP (reference) | 0.11° (2 px) |

- In the panels the floaters remain.
- `gs_da3_nozoom_po` on IMG_4877 is the worst render of all: streaks across the whole image, even though its median
  camera error is the lowest of the DA3 arms.
- The recipe was not tuned (§5b), so this says "the InstantSplat-style correction at these settings", not "never".

**The 0.5× photos do not destroy the result on the 2× views.**
- With the 2× photos present: −0.22 dB (`gs_colmap` vs `gs_colmap_1x2x`).
- Without them: +0.19 dB (`gs_colmap_nozoom` vs `gs_colmap_1x`).
- LPIPS is slightly worse with the 0.5× photos both times: +0.006 / +0.009.
- On the 0.5× test views they help, as expected: +0.75 / +1.45 dB.

**Why no detail shows up.** Post-hoc analysis computed locally from the downloaded renders and the original photos;
descriptive only. The renders' PSNR was reproduced exactly (17.241 vs 17.24), so the preprocessing matches.

1. **The detail was available in principle.**
   - Method: on a 7 × 7 grid of each held-out 2× view, at the depth of the scene centre and without an occlusion
     test, we compared pixel sizes on the surface with the training photos.
   - The finest training 2× pixel is 0.87× / 0.98× the test pixel (median).
   - The finest 1× pixel is 1.43× / 1.89× the test pixel.
2. **Exposure is not the limit.**
   - A per-channel gain + offset fitted to each render raises PSNR by only 0.5–0.7 dB: the COLMAP arms reach 18.0–18.4
     dB.
   - PSNR is about the same with the sky masked out.
3. **No arm reproduces the photo's fine detail.** Measured in the central half of each 2× view:
   - **Fine band** (wavelengths 2–4 px): the render's detail correlates with the photo's at 0.12 in every COLMAP arm
     (`1x` 0.119, `1x2x` 0.119, `1xv2x` 0.117).
   - **Mid band** (4–8 px): 0.37 in every arm.
   - **Placement:** the renders do have detail in the right places; the local amount of detail correlates at
     0.75–0.89.
   - **Not the photo's detail:** letting every 100 px tile shift by up to 4 px raises the correlation only to
     0.38–0.52. `1x2x` is not better than `1x` there either: mean 0.45 vs 0.49.
4. **The 1:1 crops show the same** (`detail_crops_colmap_arms.jpg`).
   - Every COLMAP arm draws the shell and the coat of arms with the same needle-like streaks.
   - The marble veining of the photo is missing in all of them, with or without the 2× photos.
5. **Even the training photos are fitted at only 25.4–26.3 dB.**

So the limit is the reconstruction, not the input resolution:
- 3DGS's needles appear in views closer than most training photos.
- The photos disagree with each other: people, clouds, exposure.

At this quality, 4 extra 2× photos among 34–42 cannot show up.

**Measurement note.** In the statue region, the renders of IMG_4883 sit about 3 px off the photo (IMG_4877: about
1 px), in every arm (best global shift of the detail band). The evaluation camera is shared, so this lowers every arm's
fine-detail score equally and does not change the comparisons.

**Correction to the first run's diagnosis (item 3 above).**
- `gs-report`'s camera check uses the harness' robust Sim(3) (RANSAC). The first, local check used a plain
  least-squares Sim(3).
- With the robust alignment, the zoomed photos barely move the bulk of DA3's cameras: median 0.74° → 0.79°.
- But they create a few badly wrong ones: the maximum goes from 2.7° to 7.7° (IMG_4886 0.5×, IMG_4885 2×, IMG_4843 1×).
- The least-squares medians (0.64° → 0.96°) were pulled by those outliers.
- The conclusion holds (the zoomed photos degrade DA3's cameras), but in the form "a few bad cameras", not "all
  cameras worse".

**Limits:**
- 1 scene and 2 test views.
- One training per arm, so differences of a few tenths of a dB may be training randomness.
- The arms were added after the first results.

**Can be said:**
- On this photo set, gsplat's standard recipe does not turn the 2× photos into measurable detail on the held-out 2×
  views. This holds with COLMAP or DA3 cameras, and with or without the 0.5× photos.
- A virtual 2× with no new optical detail does as well as the real 2× photos.
- The detail limit is the reconstruction's own quality, not the photos' resolution.
- Strong per-photo camera optimisation (lr 1e-3, untuned) does not bring DA3-Large's start to COLMAP's.

**Cannot be said:**
- that zoomed photos never help 3DGS. A cleaner capture, or a recipe that resolves detail at the test scale, could
  differ.
- anything beyond this scene.

**3a is closed on this photo set.** No further arms: there are already 10 arms on 2 views.

**Open (needs new photos, not code):** a cleaner dataset.
- 1× / 2× pairs from the same spot instead of 0.5× / 2×, and 10 or more of them, so that there are enough held-out 2×
  views for statistics;
- exposure locked (AE/AF lock), and few people (early morning).

→ Planned as **demo 3c** ([FAR_ZOOM.md](FAR_ZOOM.md), 2026-12-05). It uses far photos instead of close 1× photos, so
that the resolution gap is 2–5×. Each detail gets ladder spots (1× / 2× / 5× from the same place) and close-range
reference photos as a geometry ground truth. There are about 8 test views.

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

**Second run 2026-12-04 (notebook 13, commit fde5604, resumed; 12 passed / 1 GPU test skipped): all 4 arms ran, but
the warp test is not valid as implemented. No conclusion either way.**

Records: [reports/figures/zoom_detail/3b_mvs/run2_invalid/](../reports/figures/zoom_detail/3b_mvs/run2_invalid/)
- `summary.md`, `warp.json` (every pair), `mvs_eval.log`, panels as JPEG;
- the clouds' `mvs_*_dense.json` and `sfm_all_model.json` are one level up. They are shared with the third run (the
  same clouds).

Run facts:
- PatchMatch + fusion: 719k points (`train`, 1637 s) and 681k (`nozoom`, 1484 s).
- The Sim(3) residual is 0.0006–0.0007 for the MVS clouds and 0.006–0.008 for DA3's.

| arm | points | in the detail region | coverage of the 2× views | warp error, own pixels (median) | warp error, common pixels (median) |
|---|---|---|---|---|---|
| `mvs` | 719k | 469k | 0.239 | 0.669 | 0.650 |
| `mvs_nozoom` | 681k | 434k | 0.249 | 0.676 | 0.636 |
| `da3` | 3.0M | 1.82M | 0.521 | 0.645 | 0.738 |
| `da3_nozoom` | 3.0M | 1.68M | 0.504 | 0.636 | 0.782 |

What `summary.md` reports on common pixels:
- `mvs` vs `mvs_nozoom`: better in 1 / 4 pairs;
- `da3` vs `da3_nozoom`: better in 4 / 4;
- `mvs` vs `da3`: better in 4 / 4.

**These counts rest on almost no pixels.**
- "Common pixels" are scored only where the whole 7 × 7 SSIM window is valid in every arm.
- IMG_4877: 1735 and 1917 pixels per pair (0.1% of the image).
- IMG_4883: 10 and 9 pixels.
- The other 4 pairs: 0 pixels (`nan`).
- The rule of §5 (at least 6 of 8 pairs) cannot be evaluated.
- Even on its own pixels, an MVS arm is scored on 0.7k–17k pixels per pair; a DA3 arm on 90k–296k.

**Cause: the renderer's splat size rounds differently for the two kinds of cloud** (`warp.splat`).
- Each point is drawn as a square of radius `floor(0.5 × footprint)`, where the footprint is the arm's median
  nearest-neighbour spacing in pixels at that depth.
- In the held-out 2× views (f = 2219 px, depth about 4.1–4.4):

| clouds | footprint | radius | each point drawn as |
|---|---|---|---|
| MVS | 1.7–1.9 px | 0 | 1 pixel, about 1.8 px apart: a speckle covering about 24% of the surface |
| DA3 | 2.4–2.6 px | 1 | 3 × 3 pixels: 52% coverage |

- The panels show it: dots for MVS, blocks for DA3 (`panel_IMG_4877.jpg`, centre crops).
- The 1× sources (footprint 0.9–1.6 px, 1 px splats) have holes too. Their visibility test then fails at every hole.
- A 7 × 7 window is almost never fully inside an MVS speckle. So the common set nearly vanishes, and the arms are
  drawn under different rules.
- This is a measurement bug (the design in §4 intended splats that fill the gap between points), not a property of
  the clouds.

**What can still be read** (descriptive, on the like-for-like pairs, each drawn under the same rule):
- `da3` vs `da3_nozoom`, own pixels (3 × 3 splats in both): better in 4 / 8 pairs, several of them by < 0.002.
- The first run's DA3-only common pixels gave 2 / 8.
- Either way: no gain from the zoomed photos for DA3's own cloud, as #5 predicts.
- `mvs` vs `mvs_nozoom`, own pixels: better in 4 / 8 (all 4 on IMG_4883, none on IMG_4877). But the pixel sets are
  tiny and differ between the arms, so this is uninformative.
- The earlier reading "4 / 4 for `da3` on the MVS-covered pixels" (2026-12-04, from the log alone) rested on 3.7k
  pixels in one view and 19 in the other. It is withdrawn.

**Can be said:** none of the 3b comparisons is decided. MVS vs MVS is not measured; DA3 vs DA3 shows no gain.

**Fix (implemented 2026-12-04, after seeing the second run's results; labelled so in `summary.md` / `warp.json`):**
- **Square size** (`warp.splat`): radius `ceil((footprint − 1) / 2)`, so the square (side 2r + 1) is at least as
  wide as the footprint and closes the gap to the next point. The z-buffer resolves the overlaps.
- **Splat size** (`median_spacing(k=4)`): the median distance to the **4th** nearest point in the detail region, not
  the nearest.
  - DA3's cloud is merged from 42 overlapping depth maps. Its nearest neighbour is often a near-duplicate from another
    view.
  - Its render in the panels has a regular grid of holes even with 3 × 3 squares.
  - On a regular grid, both distances are the grid step.
  - The density column (nearest neighbour) is reported as before.
- **The same rule for every arm**, in the held-out views and in the sources.

**Checks, stated before the rerun** (`mvs-eval --min-fill 0.8 --min-common 1000`):
- **Renders solid:** every arm's render of each held-out 2× view has fill ≥ 0.8.
  - fill = covered pixels / covered pixels after closing holes up to 6 px;
  - a speckle like this run's gives about 0.3.
  - If the check fails, the summary says "the warp test is not valid" and no verdict is drawn.
- **Measurable pair:** at least 1000 pixels whose 7 × 7 window every arm covers.

**Decision:** the §5 rule, unchanged.
- The zoomed arm needs the lower common-pixel error in at least 6 of the 8 pairs.
- A pair that is not measurable counts for neither side, so the verdict is one of:
  - "gain" (≥ 6 wins);
  - "no gain" (6 is out of reach even if every unmeasurable pair were a win);
  - "undecided".
- `summary.md` adds a per-pair table and the verdicts. `warp.json` adds `renderer`, `checks`, `decisions`.

Unit tests (`tests/test_zoomdetail.py`):
- a plane sampled every 1.3 / 1.7 / 1.95 / 2.4 / 3.5 px renders without holes;
- `fill_ratio` separates a speckle (0.25) from a surface (1.0);
- the 4th-neighbour spacing of a two-view merged cloud is the sampling step.

**Rerun:** only the scoring runs (§7). The clouds are in the second run's output.

**Third run 2026-12-04 (scoring only, fixed renderer, commit 0cb3599, 19 passed / 1 GPU test skipped) [official]:
the test is valid. MVS: no gain. DA3's cloud: "gain" by the §5 rule, at the threshold and small.**

Records: [reports/figures/zoom_detail/3b_mvs/](../reports/figures/zoom_detail/3b_mvs/)
- `summary.md`, `warp.json`, `mvs_eval.log`;
- panels as JPEG.

**Checks (stated before the rerun): both pass.**
- Fill of the held-out 2× views: 0.92–0.99 for every arm (MVS 0.92 / 0.95, DA3 0.97–0.99). The second run's speckle
  gave about 0.3.
- Measurable pairs: 8 / 8, with 208k–375k common window pixels per pair. The second run had 0–1917.
- The MVS clouds now cover 51% of the 2× views (24% before).

| arm | points in the detail region | splat size (‰ of the region) | coverage of the 2× views | warp error, common pixels (mean of 8 pairs) |
|---|---|---|---|---|
| `mvs` | 469k | 0.37 | 0.510 | 0.515 |
| `mvs_nozoom` | 434k | 0.38 | 0.509 | 0.514 |
| `da3` | 1.82M | 0.43 | 0.557 | 0.606 |
| `da3_nozoom` | 1.68M | 0.45 | 0.541 | 0.612 |

Per pair (`summary.md`), as the difference zoomed − not zoomed in 1 − SSIM (negative = the zoomed arm is better):

| held-out | sources 4868 / 4869 / 4867 / 4866 (IMG_4877), 4851 / 4852 / 4850 / 4849 (IMG_4883) | `mvs` − `mvs_nozoom` | `da3` − `da3_nozoom` |
|---|---|---|---|
| IMG_4877 | 4 pairs | +0.004 / +0.003 / +0.006 / +0.002 | −0.017 / −0.043 / +0.024 / +0.007 |
| IMG_4883 | 4 pairs | +0.001 / +0.001 / −0.001 / −0.002 | −0.002 / −0.004 / −0.010 / −0.008 |

**Decisions (§5 rule, unchanged: the zoomed arm better in ≥ 6 of 8 pairs):**
- **`mvs` vs `mvs_nozoom`: no gain.**
  - Better in 2 / 8 pairs, median difference +0.0015.
  - The two clouds are practically the same: every difference is ≤ 0.006, and the renders look identical in the
    panels.
- **`da3` vs `da3_nozoom`: gain.**
  - Better in 6 / 8 pairs, exactly the threshold. Median difference −0.0062, mean −0.0066.
  - The rule was stated before the runs, so the verdict stands as "gain".

**Reading of the DA3 verdict** (descriptive; it does not change the verdict):
- **Small.** −0.006 against a gap of 0.08 between MVS and DA3.
- **Not uniform.**
  - On IMG_4877: two clear wins (−0.017, −0.043) and two losses (+0.024, +0.007).
  - On IMG_4883: four small wins (−0.002 to −0.010).
  - The median of the 8 per-pair errors is even slightly lower without the zoom (0.613 vs 0.620). Only the paired
    count crosses the line.
- **The likely mechanism is more DA3 samples, not optical detail.**
  - The 4 training 2× photos add their own DA3 depth maps exactly where the held-out 2× photos look: 1.82M vs 1.68M
    points in the detail region (+9%), splat size 0.43 vs 0.45 ‰.
  - So DA3 spends more tokens on that region. That matches #4's measured finding that DA3's depth detail follows
    tokens, not pixels (LENS.md §12, `nestlow_oracle`).
  - 3b has no virtual-2× control (only 3a does), so the real 2× pixels cannot be separated from the extra views and
    tokens here.
- **§5 expected the opposite pattern** ("a gain for 3a and MVS, none for DA3's cloud"). The data show no gain for 3a
  and MVS, and a small gain for DA3's cloud.

**Why MVS gains nothing** (a likely reason, not tested):
- The fused cloud gets only +8% points in the detail region (469k vs 434k).
- PatchMatch's geometric consistency and the fusion (a point is kept only if at least 5 views agree) check every depth
  against the neighbouring views, which are mostly 1×. Structure that only the few 2× photos resolve cannot be
  confirmed, so it does not survive.

**MVS vs DA3:** MVS is better in 8 / 8 pairs (−0.080; `mvs_nozoom` vs `da3`: −0.085). This is not like-for-like:
- the DA3 clouds carry DA3's camera error (Sim(3) residual 0.006–0.008 vs 0.0006–0.0007);
- they are the union of 42 per-view depth maps that do not agree exactly (layered, blurred renders in the panels).

**Can be said:**
- On this photo set, classical MVS does not turn the 4 training 2× photos into better geometry on the held-out 2×
  views.
- DA3's own cloud improves slightly when the 2× photos are added (gain by the §5 rule, at the threshold). Most likely
  this comes from more depth maps / tokens on that region.
- DA3's cloud stays far behind COLMAP MVS in this test, largely because of its camera error.

**Cannot be said:**
- that DA3 uses the zoom's optical detail;
- anything beyond 1 scene, 2 held-out views and 4 sources each;
- that the renderer fix is independent of the results. It was made after the second run; the checks and rule were
  fixed before the third.
