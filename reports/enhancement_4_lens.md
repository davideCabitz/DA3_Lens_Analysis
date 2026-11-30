# Enhancement 4: lens-consistent DA3, original DA3 vs DA3 + P1 on mixed-lens photo sets

**Status (2026-11-30): closed on real photos.**
- **Benchmark:** P1 with the true zoom fixes most of the synthetic mixed-lens failure: +15 to +19 AUC@30 on
  4 protocols (DA3-Small).
- **Real iPhone photos** (fountain, Small / Base / Large): the failure barely exists for zoom. Even with EXIF focal
  lengths, P1 gives no visibly better reconstruction with any model (§4.4, discussion point 11). Base's numeric gain
  hides one misplaced photo.
- **Correction:** COLMAP overestimates the 2× focal length by about 30%. The 48 mm columns against COLMAP are biased.
- **v3 benchmark control (2026-11-30, DA3-Small, HiRoom 2×):** D1's gain is token count. With the same tokens, the
  real extra pixels add nothing measurable (share of the gain −0.4% [−1.4%, +0.4%]; C1 INCONCLUSIVE by the
  pre-registered rule). LENS.md §12 "Plan v3".

**Plan v2 run (2026-11-27; `configs/lens_analysis_v2.yaml`; §4.5):**
- P1 with the true zoom beats the released DA3 at every zoom (V1 PASS ×3, +15 to +18 AUC@30).
- Padded P1 is not confirmed as better than unpadded P1 (V2 INCONCLUSIVE ×3).
- H_ang (V3): PASS at 1.5×, INCONCLUSIVE at 2× / 70%, FAIL at 3×.
- D1 nested detail views: PASS at 2× (fine-structure error of the zoomed views halved, cameras unchanged). The
  pre-registered overall decision is n.a.: no benchmark scene has originals large enough for 3×.
- The v1 results below are final.

**Photo demo on real lenses (2026-11-29, §4.4):**
- P1 with EXIF improves the fountain reconstruction against COLMAP: AUC@30 44.3 → 55.3, camera error −37%, mainly
  through the 0.5× and 1× photos.
- It hurts the real 2× photos, which the released DA3 already reads fairly well.

- **The problem is real and large.** When 30% of the views are zoomed 2×, released DA3 puts them at about half their
  depth (scale ratio 1.89). Pose AUC@30 drops from 79.8 to 48.9.
- **P1 with the true zoom** recovers about half of that loss: +16.0 AUC@30, depth error halved, 22% fewer tokens.
- **The pre-registered deployable P1** (zoom estimated by DA3 itself) does nothing measurable. DA3's camera head
  barely sees zoom.
- Gates: L1 PASS, L2 FAIL, L3 PASS but negligible, L4 FAIL.
- Method, protocol and gates: [docs/LENS.md](../docs/LENS.md) (§12 results, §13 next step); `configs/lens_analysis.yaml`
  fixed before any run. Deviations: LENS.md §10.

## 1. Idea in one paragraph

Enhancement #2 measured that DA3 judges distance partly from how large things look in patch units. In a photo set taken
with different lenses (phone telephoto or ultrawide, zoom on details), that cue differs between views. So DA3 may put
zoomed views at the wrong depth scale and move their cameras along the viewing direction. P1 gives every view the same
angular resolution (pixels per degree) by processing it at its own resolution, in one pass, with native aspect ratios.
The focal lengths come from DA3's own first pass or from EXIF. On a single-lens set it does nothing (bit-identical).

## 2. What was implemented

| Part | Code | What it does |
|---|---|---|
| Geometry | `src/da3/enhancements/lens/geometry.py` | crop / resize / pad as exact affine maps; intrinsics and depth between frames; zoomed photos with exactly centred crops |
| Plan | `plan.py` | arms; which views are zoomed (view 0 never); r_i = 504 · κ_ref / κ_i with a dead band; EXIF focal length |
| Inference | `inference.py` | released preprocessing in memory (bit-identical to the benchmark adapter); canonical and padded views; one forward pass over any view sizes (mixed-resolution routing of #2) |
| Adapter | `adapter.py` | `LensAPI`: mixed-lens protocol inside the released harness, exact mapping back, `lens_meta.npz` |
| Metrics | `metrics.py` | depth-scale ratio zoomed / normal; pose AUC on view subsets (rotation and translation apart); focal ratio; zoom error; GT-free reprojection consistency |
| Experiments | `scripts/eval_bench.py --lens`, `scripts/lens_eval.py` | Sec. 6 runs per arm; parity (gate L0); per-view analysis; gates, tables, figures, records |
| Photo demo | `scripts/lens_demo.py`, `scripts/colmap_reference.py` | released vs orientation-only vs P1 on one photo set; COLMAP pseudo ground truth |
| Records | `src/da3/compare/schema.py` | protocol field `input`: mixed-lens records are compared only with each other |

## 3. Experimental setup

- **Weights:** DA3-Small, released (Apache-2.0); camera-head poses (API default); reference view "first".
- **Data and protocol:**
  - released harness (commit 3d835ec): HiRoom (30 scenes), 7Scenes (7), DTU-64 (13, pose only); ≤ 100 frames (seed
    42); evo + RANSAC; TSDF F1;
  - primary mixed-lens protocol z2_f30: 30% of the views zoomed 2× (centred crop resized back; never view 0);
  - secondary protocols, pose only: z1p5_f30, z3_f30, z2_f70.
- **Arms:**
  - `unzoomed`: the ceiling (no zoom);
  - `native`: DA3 as released on the zoomed set (the reference row);
  - `canon_oracle`: P1 with the true zoom;
  - `canonpad_oracle`: diagnostic; equal angular resolution, padded back to the full canvas;
  - `canon_self`: the deployable P1, zoom estimated from DA3's own first pass.
- **Gates** (LENS.md §6):
  - L0: parity;
  - L1: the depth-scale offset exists;
  - L2: P1 removes it (within ±5%);
  - **L3, the primary endpoint:** canon_self − native AUC@30 > 0;
  - L4: zoom recovered within 10%.
- **Run setup:**
  - F1 only for `unzoomed`, `native` and `canon_self` (F1 is descriptive; RAM and time; LENS.md §10);
  - 2 parallel TSDF fusions (4 ran out of RAM).

## 4. Results [official], DA3-Small

### 4.0 Checks (gate L0)
| Check | DA3-Small |
|---|---|
| unit tests (`tests/test_lens.py`, `test_compare.py`, `test_foveated.py`) | 61 passed |
| no zoomed view: unzoomed / native / canon_oracle / canonpad_oracle bit-identical | PASS (max abs diff 0 in depth, conf, extrinsics, intrinsics) |
| no zoomed view: canon_self | PASS, bit-identical; 1 pass; z_est in [0.977, 1.015] |
| zoom sanity (export border 0, principal point centred, smaller grid) | PASS (native, canon_oracle) |

### 4.1 Primary protocol z2_f30 (50 paired scenes; in brackets: paired difference to native)
| Arm | AUC@3 | AUC@30 | AUC@30 zoom–normal (rot / trans only) | F1 w/o p. | depth-scale ratio zoom / normal | focal ratio (zoomed) | zoom error | scene AbsRel | tokens | time (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| unzoomed (ceiling) | 15.9 (+9.2) | 79.8 (+30.9) | 79.7 (92.5 / 81.0) | 22.2 (+7.7) | 0.999 [0.993, 1.005] | 1.079 | – | 0.062 | 38109 | 2.94 |
| native (DA3 as released) | 6.7 | 48.9 | 18.3 (80.4 / 19.3) | 14.5 | **1.893** [1.866, 1.918] | 0.583 | – | 0.191 | 38109 | 2.95 |
| canon_oracle (P1, true zoom) | 7.8 (+1.1) | **64.8 (+16.0)** | 50.4 (86.0 / 51.8) | – | 1.168 [1.156, 1.180] | 0.702 | – | 0.090 | 29579 | 2.07 |
| canonpad_oracle (diagnostic) | 7.9 (+1.3) | **68.1 (+19.3)** | 61.9 (81.8 / 64.1) | – | **1.043** [1.015, 1.084] | 1.105 | – | 0.078 | 38109 | 3.14 |
| canon_self (P1, zoom from DA3) | 6.7 (+0.1) | 49.1 (+0.2) | 18.8 (80.6 / 19.8) | 14.6 (+0.0) | 1.893 [1.866, 1.918] | 0.585 | 0.471 [0.451, 0.484] | 0.191 | 37564 | 4.66 |

Paired differences vs native, 95% CIs (points):

| Arm | Δ AUC@3 | Δ AUC@30 | Δ AUC@30 zoom–normal | Δ F1 |
|---|---|---|---|---|
| unzoomed | 9.19 [7.27, 11.17] | 30.92 [28.76, 32.99] | 61.39 [57.49, 65.06] | 7.70 [4.32, 11.34] |
| canon_oracle | 1.14 [0.63, 1.69] | 15.95 [14.74, 17.20] | 32.11 [29.36, 34.84] | – |
| canonpad_oracle | 1.29 [0.37, 2.30] | 19.27 [16.42, 21.80] | 43.54 [37.88, 48.86] | – |
| canon_self | 0.05 [0.02, 0.09] | 0.21 [0.10, 0.33] | 0.52 [0.27, 0.80] | 0.04 [0.00, 0.09] |

AUC@30 per dataset:

| Arm | HiRoom | 7Scenes | DTU-64 |
|---|---|---|---|
| unzoomed | 75.2 | 78.2 | 91.2 |
| native | 44.5 | 51.5 | 57.5 |
| canon_oracle | 59.8 | 66.7 | 75.4 |
| canonpad_oracle | 61.1 | 67.1 | 84.8 |
| canon_self | 44.5 | 51.5 | 58.3 |

### 4.2 Gates
| Gate | DA3-Small |
|---|---|
| L1 offset exists | **PASS**: 1.893 [1.866, 1.918] |
| L2 P1 removes it (±5%) | **FAIL**: 1.168 [1.156, 1.180] |
| **L3 primary: Δ AUC@30 canon_self − native** | **PASS**: +0.21 [0.10, 0.33]. Statistically above 0, practically negligible |
| L4 zoom from DA3 within 10% | **FAIL**: 0.471 [0.451, 0.484] |
| hypothesis readout (H_ang / H_grid) | "mixed / unclear" by the rule: the padded CI crosses 1.05 |

### 4.3 Secondary protocols (descriptive, Bonferroni 98.3% CIs, pose only)
| Protocol | Arm | AUC@30 | AUC@30 zoom–normal | depth-scale ratio | focal ratio (zoomed) | zoom error | tokens |
|---|---|---|---|---|---|---|---|
| z1p5_f30 | native | 55.4 | 29.4 | 1.453 | 0.758 | – | 38109 |
| | canon_oracle | 72.1 (+16.7 [15.3, 18.1]) | 63.9 | 1.093 | 0.879 | – | 31733 |
| | canon_self | 55.4 (+0.02) | 29.5 | 1.453 | 0.758 | 0.318 | 38067 |
| z3_f30 | native | 44.9 | 12.2 | 2.744 | 0.397 | – | 38109 |
| | canon_oracle | 56.6 (+11.7 [9.9, 13.5]) | 36.0 | 1.261 | 0.458 | – | 27908 |
| | canon_self | 45.3 (+0.37) | 13.0 | 2.743 | 0.407 | 0.643 | 36737 |
| z2_f70 | native | 36.5 | 17.7 | 1.893 | 0.601 | – | 38109 |
| | canon_oracle | 53.9 (+17.4 [14.0, 20.1]) | 41.0 | 1.239 | 0.703 | – | 72615 |
| | canon_self | 36.4 (−0.02) | 17.7 | 1.893 | 0.601 | (0.014, not meaningful: zoomed views are the reference) | 38117 |

### 4.4 Photo demo on real lenses (2026-11-29, DA3-Base [official])
**Set:** the fountain in Trento, 46 iPhone photos with EXIF (34 at 24 mm = 1×, 6 at 48 mm = 2×, 6 at 14 mm = 0.5×),
all portrait.

**Reference:** COLMAP registered all 46 (pseudo ground truth). Every arm uses the same model. `orient` is identical to
`released` here (one orientation, one size).

| Arm | AUC@3 | AUC@30 | camera-centre error (median, × scene radius) | 14 mm | 24 mm | 48 mm | focal ratio 14 / 24 / 48 mm | reprojection disagreement % (all / 48 mm) |
|---|---|---|---|---|---|---|---|---|
| released | 3.2 | 44.3 | 0.178 | 0.343 | 0.172 | 0.295 | 1.26 / 1.08 / 0.94 | 5.51 / 7.39 |
| lens (P1, EXIF) | **4.8** | **55.3** | **0.112** | **0.125** | **0.109** | 0.369 | 1.22 / 1.06 / 0.55 | **5.16** / 9.44 |
| detail (P1 + D1) | 4.8 | 55.3 | 0.112 | 0.125 | 0.109 | 0.369 | (lens cameras) | 5.26 / 9.25 |

D1 scales of the six 2× photos: median 1.11 (0.87–1.30), with 51–70% inliers. The statue set without zoom (34 photos,
one lens) is discussed in §6.

**Same photos, all three models** (`--conf-percentile 50`; full tables in LENS.md §12 "Photo demo, three models"):

| Model | Arm | AUC@30 | camera-centre error | 14 / 24 / 48 mm | perceived real 2× (released; corrected) |
|---|---|---|---|---|---|
| Small | released → lens | 62.4 → 57.4 | 0.115 → 0.160 | 0.190 / 0.079 / 0.272 → 0.175 / 0.157 / 0.246 | ~2.1× (first written 1.53×) |
| Base | released → lens | 44.3 → 55.3 | 0.178 → 0.112 | 0.343 / 0.172 / 0.295 → 0.125 / 0.108 / 0.368 | ~2.4× (1.72×) |
| Large | released → lens | 80.9 → 91.9 | 0.016 → 0.012 | 0.031 / 0.015 / 0.031 → 0.049 / 0.009 / 0.038 | ~2.5× (1.92×) |

The 48 mm columns are against COLMAP, whose 2× focal length is about 30% too long (LENS.md §10, checked by feature
matching against EXIF). The first-written "perceived" values used that biased reference.

**EXIF focal lengths (`lens_k` / `detail_k`, 2026-11-30)**: same depth and camera poses, focal lengths from EXIF.
Reprojection disagreement (all photos, %):

| Model | released | lens | lens_k | detail_k | K1 (`lens_k` better than `lens` on 0.5× and 2×) | K2 (`lens_k` / `detail_k` ≤ released) |
|---|---|---|---|---|---|---|
| Small | **4.51** | 5.26 | 4.78 | 5.02 | PASS | **FAIL** |
| Base | 5.51 | 5.16 | 4.89* | 4.97* | PASS | PASS* → FAIL |
| Large | **2.50** | 2.83 | 2.74 | 2.97 | PASS | **FAIL** |

\* In every P1 arm of Base, photo IMG_4871 is misplaced so far that it overlaps no other photo. The metric silently
skips it (the median is over 45 photos), and Blender shows the duplicated basin. `released` has no such photo, so
Base's K2 is not a real pass. The demo now reports "photos without overlap".

- On the benchmark's synthetic 2×, DA3-Small perceives 1.08×.
- `lens_up` collapses with Small (AUC@30 25.9) and never beats `lens` overall, so it is dropped.
- `detail` (D1) worsens reprojection slightly for every model.

### 4.5 Plan v2 (pre-registered after v1, before these runs; SHA-256 511d60e7bbd0)

Checks: 70 unit tests. Parity PASS for all six arms (with no zoomed view `nest_oracle` is also bit-identical; with zoom,
the same cameras as padded and a larger export). v1 runs reused; commit 4277ecd; ~48 min on 2× T4.

**Part A: is padded P1 confirmed?** (98.3% CIs; AUC@30)

| Protocol | native | unpadded P1 | padded P1 | V1 padded − native | V2 padded − unpadded | V3 padded scale ratio |
|---|---|---|---|---|---|---|
| z1p5_f30 | 55.4 | 72.1 | 73.1 | **PASS** +17.7 [14.5, 20.4] | INCONCL. +1.0 [−1.3, 3.0] | **PASS** 1.001 [0.988, 1.014] |
| z2_f70 | 36.5 | 53.9 | 54.7 | **PASS** +18.3 [12.3, 23.7] | INCONCL. +0.8 [−3.7, 4.8] | INCONCL. 1.039 [1.016, 1.067] |
| z3_f30 | 44.9 | 56.6 | 59.6 | **PASS** +14.7 [11.4, 17.9] | INCONCL. +3.0 [−0.1, 5.8] | **FAIL** 1.209 [1.064, 1.449] |

Decision "padded P1 confirmed": **INCONCLUSIVE**.

Descriptive, padded minus unpadded (AUC@30, all pairs):

| Protocol | rotation only | translation only | HiRoom | 7Scenes | DTU-64 |
|---|---|---|---|---|---|
| z2_f30 | −3.6 / −2.9 / −1.0 | +1.4 / +1.1 / +10.2 | +1.4 | +0.4 | +9.4 |
| z1p5_f30 | −3.0 / −2.0 / −0.8 | −0.1 / −0.3 / +5.9 | −0.4 | −0.6 | +5.3 |
| z2_f70 | −11.4 / −11.5 / −2.5 | −0.5 / −3.2 / +11.4 | −1.6 | −5.6 | +9.9 |
| z3_f30 | −6.5 / +1.6 / −1.1 | +0.8 / +3.0 / +10.1 | +0.5 | +2.8 | +8.9 |

(rotation / translation columns: HiRoom / 7Scenes / DTU-64.)

**Part B: D1 nested detail views** (97.5% CIs; nested − padded, zoomed views, scenes whose originals hold real extra
pixels)

| Protocol | eligible | D1a log-depth gradient error | D1b scale-aligned AbsRel | D1c cameras |
|---|---|---|---|---|
| z2_f30 | 30 (HiRoom) | **PASS** 0.0050 → 0.0024 (−0.0028 [−0.0032, −0.0023]) | **PASS** 0.078 → 0.052 (−0.032 [−0.048, −0.016]) | **PASS** max \|Δ AUC@30\| = 0.000 |
| z3_f30 | 0 | n.a. | n.a. | **PASS** |

Decision "D1 adds detail": **n.a.** (pre-registered as "PASS on both protocols"; z3 has no eligible scene: HiRoom
originals are below 1512 px, 7Scenes is 640 px, DTU-64 has no depth GT in the harness).

Descriptive, all scenes with depth GT (HiRoom + 7Scenes = 37), gradient error padded → nested:

| | HiRoom | 7Scenes (no real extra pixels) | scenes improved |
|---|---|---|---|
| z2_f30 | 0.0045 → 0.0017 | 0.0069 → 0.0051 | 37 / 37 (AbsRel 31 / 37) |
| z3_f30 | 0.0088 → 0.0017 | 0.0097 → 0.0052 | 37 / 37 (AbsRel 36 / 37) |

Depth-scale ratio, nested vs padded: 1.026 vs 1.043 (z2), 1.183 vs 1.209 (z3). Cost: 2 passes, 76k tokens, 6.3 s
instead of 3.3 s per scene.

## 5. Discussion

1. **DA3 reads zoom as moving closer, inside one multi-view reconstruction.**
   - The zoomed / normal depth-scale ratio follows zoom^0.92 at all three zooms (1.45, 1.89 and 2.74 against 1.45, 1.89
     and 2.75 predicted).
   - The damage is in camera *positions*: on zoomed–normal pairs, translation-only AUC@30 falls from 81.0 to 19.3, and
     rotation-only from 92.5 to 80.4. DA3 slides each zoomed camera along its viewing axis.
   - For monocular depth models the same effect was published two weeks before our run (arXiv 2611.17903; see §6).
     What our numbers add is its effect on a multi-view reconstruction: poses, cross-view scale and fusion.
2. **The camera head barely notices zoom.** The zoomed focal ratio over the general bias (0.583 / 1.079 at 2×) means
   DA3 sees a 2× zoom as about 1.08×. That is why the self-estimating P1 (`canon_self`) almost never re-processes a
   view (L4 FAIL), and why L3, although formally a PASS, is negligible.
3. **Equal angular resolution works when the zoom is known.**
   - It recovers 52% of the pose accuracy lost to zoom, consistently on HiRoom, 7Scenes and DTU (+15 to +18 AUC@30) and
     at every zoom.
   - It halves the scene-level depth error and costs fewer tokens.
   - On phones the zoom comes from EXIF, so this is the practical form of P1. This reading came after the results: the
     pre-registered deployable arm was `canon_self`.
4. **Which explanation holds?** The angular size per patch (H_ang) explains most of the offset.
   - The padded arm (equal angular resolution on the full canvas) brings the scale to 1.043 and the focal length back to
     the unzoomed value (1.105 vs 1.079), with the best pose accuracy (+19.3).
   - The leftover offset of the canonical arm grows about as zoom^0.22 and comes from the smaller grid.
   - Interpretation; the pre-registered readout is "unclear".
5. **What P1 cannot do:** AUC@3 barely moves (+1.1), because processing zoomed views smaller discards their fine
   detail. Using that detail is the next step (LENS.md §13).
6. **Plan v2: the P1 gain is confirmed. "Padded is better" is not.**
   - P1 with the true zoom beats the released DA3 on data the padded arm had never seen: +15 to +18 AUC@30 (V1).
   - Against unpadded P1, padded wins on DTU-64 (+5 to +10, all translation). It ties or loses on HiRoom and 7Scenes.
   - Padded always loses some rotation accuracy, which we attribute to the black frame taking most of a zoomed view's
     tokens (interpretation).
   - The v1 ranking "padded best" rested mostly on DTU.
7. **H_ang holds as long as the zoomed content keeps enough tokens.**
   - Exact scale at 1.5× (1.001).
   - At 3× the median scene is fine (1.035), but a few low-texture HiRoom rooms break completely: scale ratios 4.9,
     4.4 and 2.8. That is worse than the released DA3 (2.8) and unpadded P1 (1.1–1.7) on the same scenes.
   - At 3× the content is about 12 × 12 patches inside the canvas.
8. **D1: the zoomed views' depth gets finer at no cost to cameras or scale. The gain comes from the extra tokens, not
   the extra pixels.**
   - At 2× on HiRoom the fine-structure error halves, and every scene improves.
   - But 7Scenes, whose crops hold no real extra pixels, also improves. Part of the gain is therefore "more tokens on
     the same content".
   - The token-matched control (plan v3, 2026-11-30: the detail pass on a copy blurred to the padded pixels) gives
     the same fine structure as the real pixels. The pixels explain −0.4% [−1.4%, +0.4%] of the gain (C1
     INCONCLUSIVE by the pre-registered rule; C2 / C3 PASS).
   - This fits the architecture: the Dual-DPT head reads only token features, with no RGB skip path. DA3's depth
     detail follows patches per object, like its depth scale (F1). Scope: DA3-Small, HiRoom, factor 2.
   - D1 also inherits padded's failures at 3×.
9. **On real lenses, P1 helps through the wide-angle side; the telephoto problem is smaller than the benchmark
   suggests.**
   - On the fountain photos P1 lowers the camera-centre error against COLMAP by 37% and raises AUC@30 by 11 points.
     The ultrawide photos benefit most (−64%), the 1× photos too (−37%).
   - The real 2× photos get worse (+25%; this is against COLMAP, which is biased at 2×, see point 11). The released
     DA3 already sees about 1.74× of a real 2× zoom (corrected: about 2.4×) (synthetic zoom:
     1.08×), and D1 corrects a depth scale of only about 1.1 there.
   - Shrinking these photos to 252 px removes detail, and the camera head then treats them as normal photos.
   - Our reading: the blurry synthetic zoom exaggerates the effect for telephoto. Caveats: one scene, and DA3-Base
     here vs DA3-Small on the benchmark.
   - An "upward-only" P1 (`lens_up`) follows from this. It was chosen after seeing these photos, so it is exploratory
     until a fresh photo set confirms it (criteria U1–U3, fixed in LENS.md §10 before any `lens_up` result).
10. **With all three models (same photos): real lenses are much easier than synthetic zoom, and P1's real-photo
    benefit depends on the model.**
    - The released camera head perceives a real 2× as 1.53× (Small), 1.72× (Base) and 1.92× (Large), against 1.08×
      for the synthetic 2× (Small). The benchmark's crop-and-upsample zoom overstates the problem, and DA3-Large is
      already almost lens-consistent on real photos. *(Corrected in point 11: about 2.1× / 2.4× / 2.5×.)*
    - P1 helps Base, gives Large higher pose AUC but slightly worse 0.5× / 2× cameras, and hurts Small.
    - `lens_up` fails on its own design set and is dropped. D1 does not improve depth consistency.
    - Honest summary for enhancement #4: a large, reproducible failure on the synthetic mixed-lens benchmark that P1
      largely fixes with the true zoom. On real iPhone lenses the failure is much smaller, shrinks with model size,
      and P1's benefit is not consistent across models.
11. **Last real-photo test: EXIF focal lengths fix part of P1's problem, but not enough. #4 is closed on real
    photos.**
    - In Blender (Large), `detail` showed a ghosted statue top. Cause: at equal angular resolution the camera head
      gives the 2× photos about 30% too short a focal length, and the 0.5× photos about 25% too long.
    - `lens_k` / `detail_k` keep everything but use EXIF focal lengths:
      - they fit better than `lens` for every model (K1 PASS);
      - but they stay less consistent than the released DA3 for Small and Large (K2 FAIL);
      - Base's apparent pass hides one photo (IMG_4871) that P1 misplaces so far the metric skips it. In Blender
        Base's `lens_k` shows a duplicated basin and is not better than `released`.
    - The decision rule, fixed before the run, closes #4 on real photos.
    - On the way we found that COLMAP's focal length for the 2× photos is about 30% too long. Feature matching confirms
      EXIF (3.39–3.61× measured against 3.43×). So the 48 mm columns against COLMAP are biased, and the "perceived 2×"
      figures above are corrected to about 2.1× (Small), 2.4× (Base) and 2.5× (Large): no model under-reads real 2×
      zoom. The remaining real-lens error is the ultrawide under-read by Small and Base.
    - **Final reading:**
      - P1 is a measured, training-free fix for the synthetic mixed-lens failure (benchmark: +15 to +19 AUC@30 with
        the true zoom).
      - On real iPhone photos it gives no visibly better reconstruction with any model. With Base it improves most
        camera positions but derails one photo, and its mixed-resolution pass can destabilise the multi-view solution.
      - The reusable findings:
        - the multi-view failure and its mechanism;
        - synthetic zoom overstates it;
        - equal angular resolution misleads the camera head's focal length;
        - COLMAP is biased for telephoto photos.

## 6. Limitations and honest claims

- **Novelty (LENS.md §7):**
  - The phenomenon "zoom read as moving closer, camera estimate blind to zoom" is published for *monocular* depth
    models: "Zoom In, Scale Out", arXiv 2611.17903, 13 Nov 2026, including DA3-Nested. Cite it.
  - Ours to claim: the multi-view effect (pose collapse, cross-view scale inconsistency), the mixed-lens Sec. 6
    protocol, training-free equal-angular-resolution inference in one multi-view pass, and the padded diagnostic.
  - Canonical-camera resampling: cite Metric3D. Known-intrinsics inputs: cite Pow3R / MapAnything.
- **Synthetic zoom** (crop and upsample) on the benchmark. The crops hold real extra detail on HiRoom at 2× (not at 3×)
  and on DTU (1600 × 1200, pose only in the harness); never on 7Scenes.
- **After-the-fact readings:**
  - "P1 with EXIF zoom" as the deployable form: plan v2 confirmed its gain on new protocols (V1).
  - "Padded is the best P1": not confirmed (V2 INCONCLUSIVE).
- **Plan v2 design flaw:** D1 at 3× had no eligible scene, so the D1 decision is n.a. (LENS.md §10). The D1 detail
  numbers come from HiRoom only, not from DTU as LENS.md §13 first planned.
- **Not computed:** F1 for the true-zoom arms; DA3-Base; ETH3D / ScanNet++ (compute budget).
- **Released-DA3 photo reconstruction (statue, no zoom, 34 photos around the fountain): a mess.**
  - Not caused by P1 (not involved).
  - DA3 collapses the first half of the 360° walk. Photos 0–16 are placed almost on top of each other, and the camera
    head and the ray map disagree by up to 149°. Photos 17–33 form a clean arc.
  - DA3 also gives the cloudy sky a finite depth close to the fountain.
  - Likely cause: the fountain looks nearly the same from every side. This is a separate DA3 limitation (360° walks
    around a near-symmetric object), not part of this enhancement.

## 7. Reproduce

Notebook `10_lens` on Kaggle (GPU T4 ×2, Internet on); see [docs/ENHANCEMENTS_RUNBOOK.md](../docs/ENHANCEMENTS_RUNBOOK.md)
§3c. The commands per model and arm:

```
python scripts/eval_bench.py --official-src <official>/src --bench-root /tmp/da3bench --work-root /tmp/lens_work \
    --weights official:da3-small --datasets hiroom 7scenes dtu64 --modes pose recon_unposed \
    --tag lens_da3-small_hiroom-7scenes-dtu64__z2_f30__canon_self --enhancement lens --variant canon_self \
    --baseline-tag lens_da3-small_hiroom-7scenes-dtu64__z2_f30__native --lens "arm=canon_self,zoom=2,fraction=0.3" \
    --results-root <out>/results --fusion-workers 2
python scripts/lens_eval.py views --official-src <official>/src --bench-root /tmp/da3bench --work-root /tmp/lens_work \
    --tag <tag> --datasets hiroom 7scenes dtu64 --weights official:da3-small --out <out>/views_<tag>.json
python scripts/lens_eval.py analyse --out-dir <out> --results-root <out>/results
python scripts/lens_demo.py --images <photos> --out <out>/demo/da3-base --weights official:da3-base \
    --colmap <out>/demo/colmap/colmap_cameras.json
```

Result records of this run: `lens_results.zip` → `lens/results/{baseline,lens}/` (to be copied into
`experiments/results/` and committed).
