# Enhancement #5: ZoomNest, the photographer's zoom as a 3D fovea

**Status (2026-12-03): CLOSED. Z1 FAIL, the pre-registered stop: 1.181 [1.107, 1.272], DA3-Small (§14, sixth
attempt).** The post-hoc diagnostic explains it: the second pass carries no extra detail on its own pixels (1.005
[0.958, 1.063]), and the transfer adds steps where the two levels meet.

Plan frozen 2026-11-30:
- Training-free, on the released weights (setting **[official]**).
- Constants and gates are in `configs/zoomnest_analysis.yaml`, **frozen 2026-11-30** before any ZoomNest code or run
  (SHA-256 `e6506c9aacd6`, §14). Never edited after results.
- Code: §13.

Decisions taken with the user (2026-11-30):
- training-free first;
- datasets chosen so that the numbers are comparable with the paper's Tab. 2 / Tab. 3;
- the phone has 2× and 5× lenses;
- the goal is more detail for every model, developed and gated on DA3-Small, confirmed on DA3-Base, with Large
  descriptive at the end.

---

## 1. Why: the measured starting point

The rule since #4: start from a measured weakness, gate it cheaply, be a no-op where the problem does not arise.

| Finding | Source | What it means here |
|---|---|---|
| **F1:** the depth scale follows the patch footprint; a pass is self-consistent only at equal angular resolution | #2, #4 (LENS.md §1, §12) | mixing resolutions in one pass breaks scale (#2's failure); equal angular resolution per pass is the design rule |
| **v3:** D1's fine-structure gain is **token count**; the real extra pixels explain −0.4% [−1.4%, +0.4%] of it | LENS.md §12 "Plan v3" (DA3-Small, HiRoom 2×) | detail in DA3's depth follows patches per object; the Dual-DPT head reads only tokens (no RGB skip path) |
| **D1:** nesting a finer pass into a coarser one through an exact pixel map works (fine-structure error −52%, cameras unchanged) | LENS.md §12 "Plan v2" | the nesting step is proven on the benchmark |
| The released DA3 processes every photo at ≤ 504 px; a 12 MP photo keeps 1/64 of its pixels and a fixed token budget | released preprocessing | an object the user zoomed on gets the same tokens per view as everything else |
| Small / Base reconstruct real zoomed sets **inconsistently** (reprojection disagreement 4.51% / 5.51%, Large 2.50%; ghosted layers in Blender) | LENS.md §12 "Photo demo, three models" | the zoomed photos' detail is drowned by layers that do not line up |
| The released camera head reads real 2× zoom fairly well (≈ 2.1–2.5×) | LENS.md §12 "EXIF focal lengths" | recognising a zoomed photo is easy (EXIF, or the head) |
| The D1 real-photo test never had more than 504 px per zoomed photo (`nest_into` with the released pass) | `src/da3/enhancements/lens/detail.py` | "zoomed photos as detail" was never actually tested on real photos |

**The weakness ZoomNest targets:** where the photographer zoomed, the released DA3 spends no extra tokens. Small /
Base also fuse the region from views that disagree at fine scale. Large is more consistent but still capped at
504-px sampling, so the method should help it too (descriptive).

## 2. Hypotheses

- **H_tok (from v3):** a region's depth detail grows with the tokens DA3 spends on it. Re-processing the region so
  that it fills every view's grid adds fine structure.
- **H_eq (from F1):** a second pass whose views all share one angular resolution is internally consistent. Fitted
  into the first pass as one block, it does not inherit the first pass's fine-scale disagreements.
- **H_int (framing):** the zoomed photos mark where detail is wanted. Spending the extra tokens there beats spending
  the same tokens uniformly over all photos.

## 3. Method

ZoomNest has five steps.

1. **Recognise.** A photo counts as zoomed if its focal length is ≥ 1.5× the dominant lens. The source is EXIF
   (`FocalLengthIn35mmFilm`, as in `lens_demo.py`), or on the benchmark the protocol's known zoom, which plays the
   role of EXIF. DA3's head focal length is a descriptive fallback.
2. **Level 1 (unchanged).**
   - The released DA3 runs on **all** photos, zoomed ones included, at 504 px, with the released preprocessing.
   - Its cameras are the final cameras of every photo. ZoomNest never changes them (construction check, §7).
3. **Locate the region in 3D.**
   - For each zoomed photo, the region of interest (ROI) is the level-1 surface inside its frustum. Concretely: the
     first-surface level-1 points of the *non-zoomed* views whose projection falls inside the zoomed photo.
   - This uses the zoomed photo's viewing rays, not its own depth. It therefore survives the "zoom = moving closer"
     misplacement that #4 measured on synthetic zoom.
   - ROI = robust 3D box of those points (5th–95th percentile per axis, 10% margin). Boxes overlapping by IoU > 0.3
     merge into one ROI.
4. **Level 2: look again at one angular resolution.**
   - **Angular resolution.** f₂ = λ · f_z, where f_z is the zoomed photo's focal length in pixels at the 504-px
     processing size.
     - λ = 1 is the primary arm: the whole region gets the zoomed photo's angular resolution, in every view that
       sees it.
     - λ = 2 is the second, fixed-sequence arm: twice that, for detail finer than the photographer's framing.
   - **Views.**
     - Every photo that sees the ROI gets a level-2 view: a **virtual zoom camera** (`foveated/zoom.py`, never run in
       #2). It is an exact rotation R_v of the photo's camera towards the ROI, with a centred principal point and
       focal length f₂, rendered from the **full-resolution original** with an area pre-filter.
     - A photo sees the ROI if at least 50% of the projected ROI points pass the level-1 depth test.
     - A photo qualifies only if its native angular resolution is at least f₂ / 2. Upscaling up to 2× is allowed,
       because v3 found no loss from it in detail.
     - The zoomed photos are level-2 views too.
     - At most 16 views per ROI (λ = 1), ranked by native angular resolution over the ROI.
   - **Tiling (λ = 2).** A view whose ROI image exceeds 504 px is split into tiles of at most 504 px with 10% overlap.
     The tiles share the camera centre, and each has its exact R_v. At most 32 tiles per ROI.
   - **The pass.** One unposed DA3 pass over the level-2 views, all at f₂. This is the training distribution: one lens
     and one angular resolution per scene.
5. **Nest and fuse.**
   - **Block nesting (primary).**
     - Level 2 is one self-consistent reconstruction. Every level-2 view has a level-1 camera: the source camera
       composed with R_v.
     - One Sim(3) maps level 2 to level 1, from the camera centres and rotations of the level-2 views of distinct
       source photos (robust Umeyama, RANSAC over source photos).
     - The ROI is then the level-2 depth, unprojected with the level-2 cameras mapped by that Sim(3), so its internal
       consistency is kept.
   - **Per-view nesting (ablation, D1-style).** Each level-2 view's depth is aligned to its own source's level-1 depth
     with `fit_scale_shift` (Eq. 8). The pixel map is exact through R_v.
   - **Fallback.**
     - A level-2 view whose fit has < 50% inliers keeps its level-1 depth.
     - If the block Sim(3) has a median camera-centre residual > 10% of the ROI radius, the whole ROI falls back to
       per-view nesting.
     - Fallback rates are reported.
   - **Fusion by footprint.**
     - Every point carries its footprint φ = depth / focal length (metres per pixel).
     - Inside the ROI, level-1 points with φ > 2 × the level-2 footprint at that place are dropped.
     - A blend band of 5% of the ROI size avoids seams.
     - Outside the ROI, everything is level 1.
- **No-op guarantee:** with no zoomed photo, ZoomNest returns the released output **bit-identically**.
- **Cost:** one extra pass per ROI, at most the tokens of the level-1 pass.

## 4. Arms

All arms use the same model and the same photos. "+zoom" means the paper's frames plus the protocol's zoomed photos
(§5).

| Arm | What | Role |
|---|---|---|
| `released_1x` | released DA3 on the paper's frames only (no zoomed photos) | **paper comparison** (Tab. 2 / 3) |
| `released` | released DA3 on +zoom, one pass at 504 px | **reference** for every gate |
| `fuse_only` | `released` + footprint fusion in the ROI, no second pass | control: is the gain only from dropping coarse points? |
| `zoomnest` | §3 with λ = 1, block nesting | **primary** |
| `zoomnest_x2` | §3 with λ = 2 (tiling) | second, fixed sequence: tokens beyond the framing |
| `released_hi` | released DA3 on +zoom at one higher uniform resolution with the same total tokens as `zoomnest` | control H_int: focused vs uniform at equal cost |
| `zoomnest_gtcam` | `zoomnest` with GT cameras in level 1 (ROI and block placement) | headroom (Z1) |
| `zoomnest_view` | per-view nesting instead of block | ablation |
| `zoomnest_mono` | level-2 views processed one at a time (monocular tiling) | ablation: is the second pass more than tiling (prior art)? |
| `zoomnest_mixed` | level 2 without equal angular resolution (each view at the most its pixels support) | ablation: re-tests #2's failure inside the method |

## 5. Benchmark: the paper's datasets, plus zoomed photos

**Datasets** (released DA3-BENCH, Sec. 6 frame sampling unchanged: ≤ 100 frames, seed 42):

| Dataset | Paper metrics (Tab. 2 / 3) | Why it is used | Zoom factors | Region selector |
|---|---|---|---|---|
| **ETH3D** (11 scenes, 15.1 GB) | pose AUC@3 / @30; F1 at 0.25 m | real scenes; 6048 × 4032 DSLR originals; **laser GT depth at full resolution** (`eval/gt_depth.py`) | 2×, 5× (real pixels at both) | `oracle` (GT geometric detail) |
| **DTU** (22 scans, `dtu`, 8.9 GB) | Chamfer distance in mm | object-scale detail (statuettes); the paper's detail metric | 2×, 5× (5× upscales 1.6×, within the 2× cap) | `texture` (no per-frame GT depth) |
| **HiRoom** (30 scenes, 0.7 GB) | pose AUC; F1 at 0.05 m | perfect synthetic GT depth; the most scenes, so the most statistical power; same scenes as #4 | 2× only (originals < 1512 px) | `oracle` |

**Not used:**
- **7Scenes:** 640 × 480 originals, and the Kinect GT is not registered to RGB, so it cannot measure detail.
- **ScanNet++:** 10.8 GB, and no per-frame GT depth decoder yet.
- **DTU-64:** pose only.

**Zoomed photos (the "+zoom" protocol):**
- **How many:**
  - ETH3D and DTU: 2 regions at 2× and 2 at 5× per scene, 4 zoomed photos in total;
  - HiRoom: 3 regions at 2×.
- **Where:** source frames are distinct frames of the scene's set, drawn with seed 42. Each zoomed photo is a virtual
  telephoto taken from where a 1× photo was, as with a phone ("1×, then zoom").
- **How:**
  - A region of 1/z of the image side is chosen on the source frame by the selector in the table (`select_regions`,
    `foveated/zoom.py`).
  - The zoomed photo is the exact virtual camera onto that region (`zoom_view`). It is rendered from the
    full-resolution original with an area pre-filter: sharp, with a centred principal point, like a real telephoto.
- The paper's frames stay unchanged. The zoomed photos are **added** to them, never replace them.

**Paper comparison.** `released_1x` is the paper protocol. Our [official] numbers for DA3-Small / Base go next to the
paper's [paper] numbers:

| [paper] | HiRoom AUC@3 / @30 | HiRoom F1 w/o p. | ETH3D AUC@3 / @30 | ETH3D F1 w/o p. | DTU AUC@3 / @30 | DTU CD w/o p. (mm) |
|---|---|---|---|---|---|---|
| DA3-Small | 9.49 / 75.2 | 18.3 | 8.59 / 62.1 | 41.6 | 30.6 / 91.2 | 5.83 |
| DA3-Base | 19.0 / 83.2 | 25.9 | 15.1 / 74.6 | 49.5 | 60.1 / 95.9 | 2.87 |

- ETH3D and DTU recon have not been run by us yet, so `released_1x` also fills that reproduction gap.
- ZoomNest is a no-op on the paper protocol, so the paper numbers cannot change by construction.
- Every ZoomNest claim is made on +zoom against `released` on the same +zoom set (`protocol.input` =
  `"zoomnest:+zoom"`; `da3.compare` only pairs records with the same input).

## 6. Metrics

**Local, in the ROIs (primary, detail):**
- **Fine-structure error:** log-depth gradient error inside the region, at full GT resolution, in the source views'
  depth, with per-region median scale alignment. This is the metric of #4 v2 / v3, which showed −52% for D1. It is
  used for ETH3D and HiRoom.
  - ZoomNest's depth of a source view inside the ROI comes from its level-2 view, mapped back exactly
    (`depth_from_zoom`).
  - The released depth is the 504-px depth, upsampled.
- **Local Chamfer distance (mm), DTU:** predicted points inside the ROI's 3D box against the GT points inside it,
  after a per-ROI Sim(3) ICP refinement, so that shape is measured, not global placement. Accuracy and completeness
  are reported separately.
- **Secondary:** region AbsRel (non-inferiority); F1 at 0.5 / 1 / 2% of the depth (exists in `foveated/metrics.py`);
  normal angular error (texture copied into fake relief shows up here).

**Global, paper metrics (non-inferiority):**
- pose AUC@3 / @30: identical by construction;
- F1 without poses (HiRoom, ETH3D; TSDF at the paper's voxel sizes, Python 3.12 + Open3D 0.19 side environment as in
  03 / 05);
- Chamfer distance (DTU).

**Cost:** tokens, passes, seconds per scene, peak memory.

## 7. Pre-registered gates (constants in `configs/zoomnest_analysis.yaml`)

All CIs are scene-cluster bootstraps, paired across arms, stratified by dataset. Decisions are three-way (PASS / FAIL
/ INCONCLUSIVE), as in #2 and #4. The gates run in order:

| Gate | Model | Test | Rule | If it fails |
|---|---|---|---|---|
| **Z0** construction | Small, Base | no zoomed photo ⇒ every arm bit-identical to the released adapter (CPU tests, GPU parity); level-1 cameras identical to `released` (\|Δ AUC@30\| ≤ 0.05 per scene) | required | fix, never interpret |
| **Z1** headroom | Small | `zoomnest_gtcam` / `released`, ROI fine-structure error ratio, ETH3D + HiRoom | PASS if the 95% CI upper bound is ≤ 0.90 | **FAIL ⇒ stop** (about 2 days of work lost) |
| **Z2** primary | Small | `zoomnest` vs `released`: (a) ROI fine-structure error Δ < 0, ETH3D + HiRoom; (b) DTU local CD Δ < 0; (c) region AbsRel Δ ≤ +0.01; (d) global F1 ≥ −1.0 point, DTU CD ≤ +0.10 mm | (a) and (b) at 97.5% CIs (Bonferroni, 2 primary endpoints); claim if (a) PASS, (b) not FAIL, (c) and (d) PASS | report as measured; the ablations still run |
| **Z3** beyond framing | Small | `zoomnest_x2` vs `zoomnest`, ROI fine-structure error Δ < 0 | fixed sequence: tested only if Z2 PASS | λ = 2 not claimed |
| **Z4** focus vs uniform | Small | best passing ZoomNest arm vs `released_hi`, ROI fine-structure error Δ < 0 | fixed sequence: after Z2 / Z3 | "focusing" not claimed, only "more tokens" |
| **Z5** second model | Base | Z2 (a)–(d) again | same rules | "every model" needs Small and Base |

**Descriptive** (never a gate): every ablation of §4; 2× vs 5× breakdown; `random` regions; the cost table;
`released_1x` vs [paper]; DA3-Large on the same protocol (CC BY-NC licence, not parity-checked).

## 8. Real photos (the demo the presentation needs)

**The set used (user's choice, 2026-11-30): Fountain_Zoom.** This is the fountain from #4: 46 iPhone photos with EXIF.
- 34 photos at 24 mm (1×): IMG_4841–4874, the walk.
- Six same-spot pairs of 48 mm (2×) and 14 mm (0.5×): (IMG_4875, 4876), (4877, 4878), (4879, 4880), (4881, 4882),
  (4883, 4884), (4885, 4886). The 2× photos are close-ups of the statue.
- **Held out, fixed before any run:** IMG_4877 and IMG_4883, the 2nd and 5th 2× photo in capture order. Their
  same-spot 0.5× partners, IMG_4878 and IMG_4884, are held out too: a level-2 crop of a partner would show ZoomNest
  the held-out view. Every arm runs on the other 42 photos.
- At 2×, level 2 can use crops of the 1× and 0.5× photos. Their native angular resolution is 8× and about 4.7× that
  of a 1× photo at 504 px, so no upscaling is needed.
- The set has no 5×. A 5× set (recipe below) is optional and only descriptive.

**Capture recipe (optional 5× set):**
- **Subject:** a static, richly detailed object: a statue, a carved portal or a fountain sculpture. Overcast
  daylight; no people crossing.
- **Walk:** 30–50 photos at 1× around the subject, some at 0.5×.
- **Details:** choose 2–3 details.
  - For each one, take **2× from at least 3 positions** and **5× from at least 3 positions**, a few steps apart.
  - At 5× the 1× photos cannot help: a 1× photo upscaled to 5× angular resolution exceeds the 2× cap. Level 2 then
    needs several telephoto views of the same detail.
- **Same-spot pairs:** add 2–3 (1× then 5× without moving), for a homography check of the cameras.
- **Settings:**
  - Camera → Formats → **Most Compatible** (JPEG; HEIC files are skipped);
  - no Portrait or Live mode;
  - use exactly the 0.5 / 1 / 2 / 5 buttons (2× is a crop of the main sensor, 5× is the telephoto lens).
- **Transfer:** keep EXIF. Use a cable or AirDrop with "All Photos Data", not a messaging app.
- **Hold-out:** per detail, 1–2 of the 5× photos are reserved for evaluation and never given to any arm.

**Criteria R1–R4 (frozen with the config):**
- **R1 (primary, GT-free): novel-view test with the held-out 2× photos.**
  - Each in-set 2× photo, with the arm's depth and camera, is warped into each held-out 2× photo. The warp covers at
    least 30% of the target.
  - Error: 1 − SSIM (grey, 7 × 7) on the target at 2016 px, on the pixels valid in both arms.
  - Target poses: COLMAP on all 46 photos with EXIF intrinsics fixed (COLMAP's free 2× focal length was biased, #4),
    aligned to each arm by a Sim(3) on the 42 shared cameras.
  - PASS if `zoomnest` < `released` on at least 75% of the pairs and the median Δ < 0, for Small and for Base.
- **R2:** blind A/B in Blender (turntable renders of each detail, left / right randomised, at least 3 viewers).
  `zoomnest` must be preferred in at least 2/3 of the judgments.
- **R3:** no derailed photo. Level-1 cameras are unchanged by construction. "Photos without overlap" = 0, and
  level-2 fallbacks are reported.
- **R4 (descriptive):**
  - local Chamfer against COLMAP dense MVS of the detail (full resolution, EXIF intrinsics fixed);
  - level 2 with vs without the real zoomed photos (do real telephoto pixels add anything beyond crops of the 1×
    photos? v3 predicts not for Small at ≤ 2×);
  - nested 5× inside 2× (level 3).
- R2 viewers: confirmed by the user (at least 3).

## 9. Novelty check (quick search 2026-11-30; a full §7-style check is due before the slides)

**Prior art (cite it, do not claim it):**
- **Uniform high-resolution feed-forward reconstruction**, all trained dual-stream models:
  - HD-VGGT ([arXiv 2603.27222](https://arxiv.org/abs/2603.27222));
  - DAGE (CVPR 2026, [2603.03744](https://arxiv.org/abs/2603.03744));
  - ReDT ([2610.25517](https://arxiv.org/abs/2610.25517)).
- **Local high resolution on demand:** GaussianLens ([2509.25603](https://arxiv.org/abs/2509.25603)). It densifies a
  *user-chosen* region of a 3DGS with high-resolution views, through a learned network. **The closest work.**
- **Crops with known intrinsics for high resolution:** Pow3R ([2503.17316](https://arxiv.org/abs/2503.17316)),
  sliding window, coarse-to-fine. Also MASt3R's coarse-to-fine matching on crops.
- **Monocular tiling and merging:** BoostingMonocularDepth, PatchFusion, SDDR.
- **Scale-aware depth-map fusion:** FSSR (Fuhrmann & Goesele).
- **Zoom = moving closer, monocular:** arXiv 2611.17903.

**Not found (the claim):**
1. The photographer's zoomed photos used as an **automatic** 3D region of interest for a feed-forward multi-view
   model. GaussianLens needs the user to draw the region.
2. A **training-free** second pass of a frozen any-view model over every photo that sees the region, at **one shared
   angular resolution**. The design rule comes from measured mechanisms: F1 for consistency, v3 for detail.
3. Block nesting through the cameras the two levels share.

**May not claim:** local high-resolution reconstruction as such; crops with known intrinsics; tile merging; that real
zoomed pixels add detail (v3 says tokens do, at least for Small at ≤ 2×).

## 10. Risks, and what would stop us

| Risk | Mitigation / signal |
|---|---|
| Tight level-2 views lack context, so their depth gets worse | 10% margin, minimum ROI image of 224 px, fallback rule; region AbsRel non-inferiority (Z2c) |
| Level 1 misplaces zoomed photos (benchmark synthetic zoom: scale ratio 1.89 in #4) | ROI from the zoomed photo's rays through the 1× geometry, not from its own depth; `zoomnest_gtcam` bounds the effect |
| Block Sim(3) poorly constrained (source photos close together) | RANSAC over source photos, residual check, fallback to per-view nesting; fallback rate reported |
| DA3 copies texture into fake relief at high token density | normal error and AbsRel in the ROI; laser GT on ETH3D |
| Seams at the ROI border | blend band; visible in R2 |
| TSDF voxels too coarse to see detail | detail gates are depth- and point-based; TSDF only for global non-inferiority |
| DTU GT / loader not as expected | checked in session 1 (`scripts/check_dataset.py`); if missing, DTU is dropped and Z2 falls back to (a) alone (logged in §14) |
| Disk: ETH3D 15 GB | extract only photos and GT maps, as in notebook 06 part 4 |
| **Stop rule** | Z1 FAIL; or Z2(a) FAIL for Small; or R1 FAIL for both models |

## 11. Models and order

DA3-Small first: all gates, and the cheapest model. Then DA3-Base (Z5, R1). Then DA3-Large (descriptive; the paper's
Tab. 2 / 3 Large numbers are already high).

## 12. Timeline (presentation in January)

| When | What |
|---|---|
| Dec 1–7 | freeze the config after review; implement §13; unit tests; notebook `11_zoomnest` part 0 (tests, parity Z0, dataset checks) |
| Dec 8–14 | Z1 (Small, ETH3D + HiRoom) ⇒ go / no-go; then Z2 |
| Dec 15–21 | DTU, Z3–Z4, ablations; Base (Z5) |
| Dec 22 – Jan 6 | photo demo on Fountain_Zoom (R1–R4), Blender A/B; optional 5× set |
| from Jan 7 | Large (descriptive), write-up `reports/enhancement_5_zoomnest.md`, slides |

## 13. Code map

**Implementation status (2026-11-30):**
- **Session 1 run** (tests, Z0 PASS, data, `inspect`, plans; §14).
- **Done for session 2, not run yet:**
  - the region metrics `zoomnest/metrics.py`: fine structure at GT resolution; DTU local Chamfer with a per-region
    ICP;
  - `zoomnest_eval.py views` / `analyse` (gates Z0–Z5, three-way decisions, scene bootstrap stratified by dataset);
  - protocol v2;
  - notebook `11_zoomnest` parts 2–5 (Z1 first, stop on FAIL; then Z2–Z4, then Z5).
- **Next:** `scripts/zoomnest_demo.py` (Fountain_Zoom, R1–R4).

**Operational details fixed in code** (no frozen constant changes; recorded here so the analysis cannot pick
them after seeing results):
- **Level-2 ranking.** "Native angular resolution over the ROI" is computed as native sampling density over the
  ROI, focal / median ROI depth in pixels per scene unit. Same-lens photos have equal focal lengths, so pixels per
  radian alone would tie. The zoomed photos behind the ROI always come first.
- **Level-2 tiles.** Square tiles of `res` px. The views therefore run DA3's released code path on one stacked batch,
  and the ROI view carries extra context when the ROI image is smaller than a tile.
- **Harness export.** Only the frames' own level-2 views replace frame depth. Frames are never thinned by the
  footprint rule in the export, because the harness fuses only the frames. The footprint rule applies to the fused
  point cloud (DTU local Chamfer, photo demo).
- **Evaluation footprints** (`protocol`, from GT only, the same for every arm):
  - the region's GT points in its source frame give a world box (1st–99th percentile, 2% margin);
  - a frame's footprint is its pixels whose GT point lies in that box;
  - per region, at most 8 frames are scored, at least 1% of each frame covered, the source frame first.
- **Box thickness.** A box axis is never thinner than the margin × the box's largest extent, so a flat region keeps
  a thickness.
- **`zoomnest_gtcam`.** The level-1 depth is moved to the GT scale by the Sim(3) of its cameras onto the GT cameras.
- **`zoomnest_mono`.** It has no common level-2 world, so it always uses per-view nesting.

| Part | Where | Reuses |
|---|---|---|
| ROI from zoomed photos (frustum, first surface, visibility) | `src/da3/enhancements/zoomnest/roi.py` | `da3.geometry` unprojection |
| Level-2 views: virtual zoom cameras at f₂, eligibility, tiling | `zoomnest/views.py` | `foveated/zoom.py` (`zoom_view`, `render_zoom`, `zoom_w2c`) |
| Nesting: block Sim(3), per-view fit, fallbacks | `zoomnest/nest.py` | `lens/detail.py` (`fit_scale_shift`), Umeyama in `eval/metrics.py` |
| Footprint fusion | `zoomnest/fusion.py` | – |
| +zoom protocol (virtual telephoto photos from full-resolution originals) | `zoomnest/protocol.py` | `select_regions`, ETH3D extraction of notebook 06 part 4 |
| Harness adapter, arms | `zoomnest/adapter.py`, `scripts/eval_bench.py --zoomnest ARM` | `lens/adapter.py` structure, `bench_adapter.py` |
| ROI metrics | `zoomnest/metrics.py` | `lens/metrics.detail_metrics`, `foveated/metrics.py` (region F1 / Chamfer) |
| Gates, tables, records | `scripts/zoomnest_eval.py analyse` | `lens` / `foveated` statistics, `da3.compare` |
| Photo demo | `scripts/zoomnest_demo.py` | `lens_demo.py` (EXIF, COLMAP, Blender packages) |
| Notebook | `notebooks/11_zoomnest.ipynb` via `make_notebooks.py` | 10_lens structure |

## 14. Deviations log

- 2026-11-30: plan drafted and reviewed with the user.
- 2026-11-30, **frozen** before any ZoomNest code or run: `configs/zoomnest_analysis.yaml`, SHA-256
  `e6506c9aacd6ccabc819aa16396b1020e440f555a8283fe8e8ec739980da176d` (the file with LF line endings, as committed).
  The only change from the draft, made before freezing: the real-photo part (R1) uses the user's Fountain_Zoom set,
  with held-out 2× photos and their same-spot 0.5× partners, instead of a new 5× shoot (§8).
- **2026-11-30, session 1 (notebook `11_zoomnest` parts 0–1, DA3-Small):**
  - 98 unit tests passed.
  - **Gate Z0 PASS:** all 10 arms are bit-identical to the released adapter with no zoomed photo. With one zoomed
    photo, the level-1 cameras are identical in every arm and the exports are finite.
  - `inspect` found:
    - ETH3D: 6048 × 4032 photos. The laser GT depth covers about 10% of a photo (11% in the first one). The GT depth
      maps unpack to 38 GB, so they are read from the zip.
    - DTU: no per-image GT depth. The released harness evaluates against `Points/stl/stl{id:03}_total.ply`, above
      the plane of `SampleSet/mvs_data/ObsMask/Plane{id}.mat`, in mm (official loader read on GitHub, pinned commit).
    - HiRoom: 1024 × 1024 photos, dense GT depth.
- **2026-11-30, fixes made after session 1 and before any gate run.** No ZoomNest result existed yet; no frozen
  constant changed.
  1. **Level-2 margin applied twice (bug).** The ROI box already carries the frozen 10% margin, and `plan_level2`
     added it again to the ROI image size.
     - Seen in session 1's parity sanity check (robot video): at λ = 1 every view needed 2 tiles. The token cap then
       admitted only 2 source photos, and block nesting fell back to per-view nesting ("fewer than 3 source photos").
     - Fixed: the margin is applied once, in the ROI box. The parity is re-run (`parity_*_v2.json`).
  2. **Protocol v2 (ETH3D region selection).** The region selector taken over from #2 requires 60% valid GT in a
     region, which is impossible with ETH3D's sparse laser GT: 32 of 44 zoomed photos got no region, and 4 scenes
     got none at all.
     - v2: 20% valid GT for ETH3D.
     - A source frame without a region hands its slot to the next frame of a seeded fallback order.
     - HiRoom and DTU plans are unchanged (no pick failed there). The ETH3D plan is regenerated once; no arm had run
       on it.
  3. **DTU evaluation regions.** A region is the STL surface visible inside the zoomed photo's region in its source
     frame (z-buffer on 4 px bins, 1% depth tolerance). Its box spans the 1st–99th percentile with a 2% margin.
     - Local Chamfer details: no DTU object masks (the box limits the region); predictions downsampled on a 0.2 mm
       grid; per-region ICP with scale (box + 10% for correspondences); distances ≥ 20 mm excluded, as in the DTU
       evaluation.
  4. **Fine-structure evaluation.** At full GT resolution, capped at 4 MP per footprint by a regular stride: a 6048 ×
     4032 ETH3D footprint is otherwise 24 MP, and the stride is still far finer than any prediction.
  5. **`released_hi`.** Its metadata stores its own high-resolution pass, so its fused point cloud (DTU local Chamfer)
     comes from what it actually predicted.
- **2026-11-30, session 2, first attempt (stopped before any gate result).**
  - 103 unit tests passed. **Gate Z0 PASS** again for DA3-Small and DA3-Base with the margin fix (`parity_*_v2.json`).
  - Plans regenerated as protocol v2. HiRoom: 30 scenes, 90 zoomed photos. DTU: 22 scenes, 88. ETH3D: 11 scenes,
    43 of 44 zoomed photos (v1: 12); one zoom of one scene has no region.
  - `released` ran its inference on ETH3D. `zoomnest_gtcam`, the first arm that renders level-2 views on ETH3D,
    stopped with `ZeroDivisionError` in `render_zoom`: a level-2 tile lay completely outside its source photo, so
    the image patch it renders from was empty. Nothing was scored, so no result exists.
  - **Fix 6 (bug, no frozen constant changed).** `plan_level2` set a source photo's view centre and tile extent
    from all ROI points, including those outside that photo; the visibility rule allows up to half of them. With an
    ROI extending far beyond the photo, outer tiles missed it.
    - Now only the ROI points inside the photo set the centre and the tiles.
    - As a safety net, any tile with no pixel of the photo is dropped.
    - Per-photo tile coverage is stored in the metadata (`candidates[*].coverage`).
    - Regression test: `test_level2_tiles_stay_inside_the_source_photo`.
  - Robustness: the GT depth lookup in `views` also matches images by dataset-relative path.
  - Notebook: new part 1b, a smoke run. Every arm and every step runs on the first scene of each dataset, in
    `zoomnest/smoke`, which the gates never read. The notebook stops if an arm yields no ROI metric.
- **2026-11-30 to 12-01, session 2, second attempt: cancelled by Kaggle at 12 h, no output kept, no result.**
  - 104 tests passed; Z0 v2 PASS (Small + Base); plans as above.
  - The smoke run (part 1b) completed HiRoom: all 10 arms on one scene in about 17 min. On DTU, `views` took about 4 h
    for one scene (`released`) and 6.8 h (`zoomnest_gtcam`). The cause is in the DTU local Chamfer distance:
    nearest-neighbour searches without a distance bound. A query far from the cloud (background or outlier points)
    visits most of the KD-tree, and there are millions of such queries per region.
  - **Fix 7 (speed, every value used is unchanged).**
    - The searches are bounded at `max_dist` (20 mm) and run on all cores. Distances at or above 20 mm were already
      excluded, so the metric is identical.
    - The 0.2 mm voxel thinning uses 1-D keys and picks the same points.
    - Test: `test_bounded_nearest_neighbours_and_voxel_keys_change_no_value_used`.
  - **Notebook.**
    - Time budget: no arm pair starts unless it can finish before 11 h, and a running step stops at 11 h. Kaggle keeps
      no output after 12 h; a session that stops at the budget saves normally and is resumed with `RESUME_FROM`.
    - Each pair's scoring and ROI metrics run in the background while the next pair infers.
    - Arms run in order of importance: Z1, then Z2-Z4 (Small), then Z5 (Base), then the descriptive arms.
    - Gates are analysed only on complete runs.
    - Per-step times go to `timing.json`.
    - `released_1x` is scored for pose only. Its F1 / CD are those of the paper-protocol baseline (03_eval), which it
      reproduces bit-identically (Z0). No gate uses them.
  - **Smoke observation (one HiRoom scene; not gate data).** Fine-structure error:
    - `released` 0.000802; `zoomnest` 0.000841 (+5%); `zoomnest_gtcam` 0.000866 (+8%); `released_hi` 0.000814.
    - `zoomnest` and `zoomnest_view` are identical, i.e. block nesting fell back to per-view nesting on this scene.
    - DTU scan1 local CD: `released` 2.84 mm, `zoomnest_gtcam` 3.53 mm.
    - One scene decides nothing; Z1 does. If Z1 fails, these are the first things to look at.
- **2026-12-01, session 2, third attempt: stopped at the 11 h budget and saved; no gate result.**
  - 105 tests passed; Z0 v2 PASS (Small + Base).
  - The whole session went into the DTU smoke run. Region metrics took 73 min (`released`), 117 (`zoomnest_gtcam`),
    121 (`zoomnest`, `zoomnest_x2`) and 200 min (`released_hi`) for one scene, even with fix 7. The remaining cost: a
    region holds ~10^6 predicted points a few mm off a GT surface sampled every 0.2 mm, so every nearest-neighbour
    query visits hundreds of GT points, and ICP repeats this up to 20 times per region.
  - **Fix 8 (estimator, no definition changed).**
    - ICP uses a seeded sample of 20,000 predicted points; it only estimates a 7-parameter similarity.
    - Accuracy and completeness are the means over seeded samples of 200,000 points (standard error below 0.01 mm).
    - Test: `local_chamfer` with samples vs all points.
  - **Notebook.**
    - An arm that fails is logged and retried next session; the session goes on.
    - Z1 is decided only when all four of its runs exist.
    - Z1 FAIL stops further arms without an error, so the session still saves.
    - The smoke run is off by default (HiRoom and DTU done).
  - **Smoke observation (DTU scan1, one scene; not gate data).** Local CD in mm, lower is better:

    | Arm | Local CD (mm) | Notes |
    |---|---|---|
    | `released` | 2.84 | |
    | `released_hi` | 3.15 | |
    | `zoomnest_gtcam` | 3.53 | |
    | `zoomnest_x2` | 3.80 | |
    | `zoomnest` | 3.98 | all 4 ROIs fell back to per-view nesting |

    With the HiRoom smoke scene, both scenes point the same way: the level-2 arms do worse than `released`, even
    with GT cameras.
- **2026-12-01 to 12-02, session 2, fourth attempt (resumed from the third): Z1 not decided; its HiRoom half is complete.**
  - 105 tests passed; Z0 v2 PASS (kept from the resume).
  - Done: HiRoom `released` and `zoomnest_gtcam` (30 scenes), ETH3D `zoomnest_gtcam` (11 scenes).
  - Missing: ETH3D `released`. Its harness scoring stopped at the start of the reconstruction fusion, with no
    traceback, while two HiRoom inferences ran next to it with 2 fusion workers. Exit code -9 (notebook log): the
    system killed it for lack of RAM. Its ROI metrics never ran, because they ran only after the scoring.
  - Times:
    - inference per pair: ETH3D 8.6 min, HiRoom 14 min;
    - ROI metrics: 24 min (ETH3D `zoomnest_gtcam`), 3-7 min (HiRoom);
    - HiRoom `released` reconstruction scoring: 35 min with 1 worker.
  - **HiRoom alone (descriptive; the Z1 decision needs ETH3D too):**
    - `zoomnest_gtcam` / `released` fine-structure error ratio 1.15, 95% scene-bootstrap CI [1.07, 1.24];
    - worse in 28 of 30 scenes;
    - ROI AbsRel 0.050 → 0.079.
  - **HiRoom by (region, frame) pair:**
    - Frames with no level-2 view of their own: identical to `released` (ratio 1.000000). The replacement leaks
      nowhere else.
    - Frames whose depth level 2 replaced, in block-nested ROIs: gradient error +41%, worse in 96% of 84 pairs.
    - The same in per-view-nested ROIs: +20%, worse in 88% of 190 pairs.
    - Pairs were matched to their ROI's nesting only where the ROI index was unambiguous.
  - For Z1 not to FAIL, ETH3D would have to show the opposite of HiRoom: about 60% less error (ETH3D `released` at
    least 2.5× `zoomnest_gtcam`). HiRoom shows +15%.
  - **Fix 9 (notebook only).**
    - An ETH3D scoring gets 1 fusion worker whenever an inference may run next to it.
    - The ROI metrics (the only thing the gates read) run even if the harness scoring fails.
    - An arm counts as finished only when both exist, so a failed scoring is retried next session.
  - **Post-hoc diagnostic (defined 2026-12-02, after seeing HiRoom; descriptive, no gate, changes no arm).**
    - Question: why does the level-2 replacement lose detail even with perfect level-1 cameras?
    - How: `zoomnest_gtcam` runs again on HiRoom and ETH3D under its own tag (folder `zoomnest/diag`, never read by
      the gates). `views --diag` adds, on the same pixels:
      1. level 1 vs the arm in the replaced frames (level 1 must equal `released`: a sanity check);
      2. the arm with every level-2 view read through its exact virtual camera. Block nesting otherwise reads
         through DA3's own level-2 camera; this tests whether that camera is the cost;
      3. each level-2 view on its own grid, before any transfer, vs level 1 read along the same rays: does the
         second pass itself carry more detail?
      4. the frames' neighbour pairs split into untouched / inside one level-2 view / across two views (seams) /
         blend band, with each class's contribution to the total difference.
    - `zoomnest_eval.py diagnose` pools them into `diag/diagnostic.md`.
    - It runs after a Z1 FAIL too: it explains the result and does not change it. A variant it suggests (for
      example exact level-2 cameras) would be a new enhancement with its own pre-registration, never a rescue of #5.
    - Tests: 5 new (the labels change no output, the classes sum to the total, exact cameras, own-grid score,
      pooling).
- **2026-12-02, session 2, fifth attempt (partner's account, resumed from the fourth): Z1 still not decided.**
  - 110 tests passed (the new repo), but the Kaggle notebook still had the fourth attempt's cells: no fix 9, no part 4c.
  - ETH3D `released`: inference 4.3 min. Its reconstruction scoring was killed again (exit -9) after 5 of 11 scenes,
    this time with 1 fusion worker and nothing running next to it. The old cells then skipped its ROI metrics.
  - ETH3D's reconstruction score has never been computed in this project: `03_eval` scored HiRoom, 7Scenes and DTU
    only. Inside 31 GB of RAM the released harness' ETH3D fusion does not fit.
  - **Fix 10 (resource limit; decided before any Z2 result).**
    - ETH3D is scored for pose only in every arm. Z1 is unaffected: it reads only the ROI metrics.
    - Z2d's F1 non-inferiority uses HiRoom only: the analysis drops scenes without an F1 value. DTU CD is unchanged.
    - ETH3D's F1 / CD will be reported as "not computed (RAM)", never estimated.
  - **Guard:** the notebook's configuration cell checks that its cells match the repo's `notebooks/11_zoomnest.ipynb`
    (`NB_VERSION`), and stops with "re-import the notebook" otherwise.
- **2026-12-03, session 2, sixth attempt (partner's account, resumed from the fifth, new cells): Z1 FAIL, #5 stops.**
  - Run: 110 tests passed; Z0 from the resume; ETH3D `released` inference 4.6 min, scoring (pose only, fix 10)
    0.3 min, ROI metrics 13.8 min. Diagnostic (part 4c): HiRoom 16.9 min, ETH3D 38.8 min of ROI metrics. Session
    1.54 h. Records: `experiments/results/zoomnest/`; summary, gates, diagnostic: `reports/figures/zoomnest/z1_da3-small/`.
  - **Z1 (pre-registered, DA3-Small, [official]): FAIL.** `zoomnest_gtcam` / `released` ROI fine-structure error
    **1.181 [1.107, 1.272]** (95%, n = 41 scenes: 30 HiRoom + 11 ETH3D); the rule needs the upper bound ≤ 0.90.
    - Worse at every zoom: HiRoom 2× 1.15; ETH3D 2× 1.57, 5× 1.34 (descriptive).
    - ROI AbsRel 0.044 → 0.083.
    - AUC@30 100 for `zoomnest_gtcam` holds by construction (GT cameras), never a result.
    - The stop rule (§7) applies: Z2-Z5, the ablations, Base, Large and the Fountain_Zoom demo (§8) are not run.
  - **Summary table fix (descriptive table only, gates unaffected).** The "DTU CD" column pooled every dataset with a
    reconstruction score. With DTU not run, `summary.md` shows HiRoom's Chamfer distance (0.398 m) there; its F1 13.1
    is HiRoom's (ETH3D is pose only; our limited-protocol baseline gets 9.4). `analyse` now computes F1 over ETH3D +
    HiRoom and DTU CD over DTU only. The committed `summary.md` is the run's original output.
  - **Post-hoc diagnostic (descriptive, defined before this run; `diagnostic.md`).** Ratios are arm / level 1 on the
    same pixels, with 95% scene-bootstrap CIs.
    1. **The second pass carries no extra detail.**
       - Each level-2 view on its own pixels vs level 1 along the same rays: **1.005 [0.958, 1.063]**; without the
         tile border 0.990 [0.944, 1.045].
       - Level 2 is better in only 391 of 1258 views. HiRoom 0.991 [0.942, 1.050], ETH3D 1.119 [0.970, 1.349].
       - The level-2 pixels are real: they are downsampled from the full-resolution photo (scale 0.95 HiRoom,
         0.42 ETH3D), never upsampled.
       - Even a perfect transfer would therefore land near 1.0. The CI's lower bound 0.958 is far from the 0.90 Z1
         asks. The premise H_tok fails, not the plumbing.
    2. **The transfer into the frames adds the loss.**
       - Replaced frames: arm / level 1 = 1.250 [1.139, 1.391]; better in 44 of 708 pairs; AbsRel 0.042 → 0.095.
       - Split of the extra error by gradient pair:
         - border (blend band, or level 1 next to level 2): 6.3% of the pairs but **60%** of the extra error,
           3.3× level 1's error there (a depth step where the two levels meet);
         - inside one level-2 view: 27% (+14%: HiRoom +8%, ETH3D +53%);
         - seams between two level-2 views: 13% (0.1% of the pairs, about 35× level 1's error).
    3. **The cameras are coupled with the depth, so exact cameras do not rescue it.**
       - In block nesting, DA3 reads the level-2 focal length short: on HiRoom median 0.78× the true value
         (IQR 0.75-0.86). This is #4's L4 again: DA3 does not perceive zoom.
         *(Correction 2026-12-07, wording only, no number changed: the short reading holds on HiRoom; on ETH3D the
         median is 0.995 (pooled 0.82, `diagnostic.md`). All level-2 views share one focal length, so this is a short
         absolute focal estimate on HiRoom, not #4's L4, which was about recovering relative zoom between views.)*
       - Reading every level-2 view through its exact camera gives 1.667 [1.120, 2.944]:
         - ETH3D improves (1.65 → 1.34) but is still worse than level 1;
         - HiRoom gets worse (1.20 → 1.71). The block's depth scale was fitted together with DA3's own cameras, so
           swapping the camera breaks the depth.
       - Block vs per-view nesting on the views' own pixels (1.051 [1.011, 1.102] vs 0.982 [0.931, 1.056]) compares
         different ROIs: a selection, not an experiment.
  - **Reading with #4 (LENS.md §12).** D1's −52% was measured against *padded* zoomed views (a black canvas, few
    tokens on the content), and v3's control showed the real extra pixels explain −0.4% of it. Here the reference is
    a normal full frame, and a 2× pass on real native pixels adds nothing. "Detail follows tokens" holds only against a
    token-starved view. DA3-Small's 504-px depth already holds the fine structure it resolves.
  - Any variant this suggests (for example nesting with exact cameras and a per-view refit) would be a new
    enhancement with its own pre-registration, and point 1 bounds its gain near zero.
- **2026-12-09, after #5's closure (no #5 result affected): one hook in the adapter for enhancement #6.**
  `ZoomNestAPI.level2_photos(photos, zooms, hw1)` returns the images the level-2 views are rendered from; the default
  returns the photos, so every #5 arm is unchanged (`tests/test_zoomnest.py` passes). #6 (`docs/POISSON_ZOOM.md`)
  overrides it for its virtual-zoom control and re-runs `zoomnest_gtcam` with the meta files kept.
