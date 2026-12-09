# Demo 3c: far photos + zoomed photos of details

Status 2026-12-05:
- **Planned**: the photos are not taken yet.
- **Code and notebook `14_far_zoom` implemented, not run.**
- **Rules stated before the capture**: §4 (hold-out) and §7 (decisions). They are not changed after the photos exist;
  any later change is labelled post hoc.

**A demo, not an enhancement of DA3** (§9): every method used here is published, and DA3 is used as released.

## 1. Why a new photo set

On Fountain_Zoom, 3a and 3b found no measurable detail from the 2× photos (ZOOM_DETAIL.md §8). That photo set could
not show it, for three reasons:
- **The 1× photos were already close.** On the held-out 2× views, a 1× pixel was only 1.4–1.9× coarser than a 2× pixel.
- **The reconstructions could not use fine detail.** 3DGS fitted its own training photos at only ~26 dB, and fine
  detail was missing in every arm. The causes were people, clouds and exposure changes between the photos.
- **Only 2 test views**, so a real effect would have to be large to show.

The use case behind 3c: a scene photographed from far away, where the details are only a few pixels wide, plus 2× / 5×
photos of a few details. Two examples at the 1600 px working size:
- The fountain fills two thirds of a far 1× photo. A 50 cm detail is then ~60–70 px wide, and ~300 px in a 5× photo
  taken from the same spot.
- At the same spot, the 2× photo has 2× the linear pixel density of the 1× photo, and the 5× photo has 5×.

For DA3, the far photos are the **token-starved** case. Our only positive DA3 evidence is that extra tokens on an object
help against a token-starved view (#4 v3, #5's diagnostic). So 3c is the situation where our own findings predict a
DA3 gain, and it can fail.

## 2. Questions

- **Q1, the use case.** Do the zoomed photos improve the details? Two measures: 3DGS on held-out zoomed photos, and
  geometry against a close-range reference.
- **Q2, optics or views.** Does a gain come from the zoom's optical detail, or just from more views and pixels spent on
  the detail? Control: *enlarged far photos*, i.e. virtual views with the zoomed photos' cameras and framing, whose
  pixels come from the same-spot far photo (§5).
- **Q3, interpretive.** Would crops of the far photos' full-resolution originals (24 MP) do as well as zooming?
- **Q4, DA3.** Does DA3's own cloud get better details with the zoomed photos? Is that optics or tokens? P1 (LENS.md)
  is tried as an exploratory arm.
- **Q5.** Do the zoomed photos make the far views worse?

## 3. Capture checklist (iPhone 16 Pro, about 1 h)

**Phone settings, before going out:**
- Camera > Formats > **Most Compatible** (JPEG). HEIC also works only if it is exported as JPEG with EXIF. ProRAW off.
- Night mode off. Macro control off: otherwise the phone silently switches to the ultrawide when close.
- Zoom **only with the lens buttons 1 / 2 / 5**. Never pinch to an intermediate zoom (e.g. 3.2×).
- Copy the photos by cable, or by AirDrop with "All Photos Data". **Never through a messaging app**: it removes the
  EXIF focal length, and `prepare` then stops.

**Conditions:**
- Overcast light, or early morning: no moving hard shadows, and few people.
- Take everything within about an hour.
- Avoid exposure jumps. If the light is uneven, use AE/AF lock (long press) at each spot.

**Pick 4 details** (5 if there is time):
- small (30–80 cm), with 3-D relief and textured stone (a face, a shell, a coat of arms, a carved ornament);
- visible from the far positions;
- not water.

Give each a short folder name (`face`, `shell`, …).

**Far ring → folder `far/`:**
- About **20 photos at 1×** from far away. The whole fountain is in the frame with ~20% margin (it fills about half to
  two thirds of the frame width: about 1.05–1.4 × the fountain's width from its centre). Not much farther either:
  COLMAP must still place every photo (V1), and the 5× photos lose detail too.
- **Every training photo is taken from this ring**, the zoomed ones included. Only the reference photos are close.
  A 1× photo from close would already see the detail (Fountain_Zoom's problem, §1).
- Hold the phone horizontally (landscape) for every photo.
- One photo every ~10–15° along the reachable arc, camera level, same height.
- At least 10 photos: the hold-out rule takes 2 of them.

**Ladder spots for each detail → folder `zoom/<detail>/`:**
- **4–5 spots** on the far ring, spread over 20–40° around the detail. This gives the parallax that geometry needs:
  never take all the zoomed photos from one spot.
- At each spot, **without moving**:
  1. **1×** (the whole fountain);
  2. **2×** centred on the detail;
  3. **5×** centred on the detail.

  Tap the detail to focus and hold still for the 5×. If unsure, take two 5× photos and keep the sharper one.
  Never walk closer for the 2× / 5×: the virtual views (§5) need the zoomed photo and its 1× to share the standing
  point.
- After the first spot, open a 5× photo in Photos and swipe up: it should name the telephoto camera (120 mm). If it
  names the main camera, the light was too low and the phone made a crop (V5).
- At least 3 photos per detail and zoomed lens (the hold-out needs 3); 4–5 is better.

**Reference → folder `reference/<detail>/`:**
- 8–12 photos at **1×**, closer than **D ÷ 6**, where D is the distance from the ladder spots to the detail (e.g.
  1.3 m at D = 8 m). As close as allowed, never touching.
- They follow an arc of about 60° around the detail, overlap by at least 70%, and the detail fills most of the frame.
- Add 2 photos from about twice that distance: they link the reference to the zoomed photos. V2 uses the median over
  the reference photos, so these two do not break it.
- No arm ever uses these photos: they are the pseudo ground truth (§6). To pass check V2 (§7), a reference pixel must be
  at most 0.6× a 5× pixel at the detail. With 2400 px reference copies and 1600 px zoomed copies, that means closer
  than 0.18 D; D ÷ 6 leaves a margin. (Corrected 2026-12-05, before the capture: the earlier "about 3 m" held only for
  D ≈ 17 m. Capture guidance only; rule V2 is unchanged.)

**Budget:**
- About 110–130 photos in all.
- **DA3-Large holds about 70 views in one pass on a T4**, so keep `farzoom` below ~65 photos. `farzoom` = ring − 2 +
  ladder 1× + zoomed training photos.
- Example: 20 ring photos + 4 details × 4 spots × 3 photos + 4 × 10 reference = 108 photos; `farzoom` = 18 + 16 + 24 =
  58. `prepare` warns above 70.

**Optional:** measure one straight length that is visible in the photos (tape). The scores are in relative units; this
gives millimetres for the write-up.

**After the capture, before any run:**
- Remove only defective photos: blurred, a finger in the frame, the wrong lens. Record each one in §10 with its reason.
  Never remove a photo after seeing results.
- Sort the photos into the folders (§4) and upload them as a Kaggle dataset.
- The prepare cell of notebook 14 checks every photo's EXIF lens against its folder. It also prints the hold-out, the
  lens models (V5) and the warnings.

## 4. Layout, roles, hold-out (`src/da3/zoomdetail/photos.py`)

```
<set>/far/IMG_*.jpg                1x photos from far away
<set>/zoom/<detail>/IMG_*.jpg      each ladder spot: the 1x photo, the 2x, the 5x
<set>/reference/<detail>/IMG_*.jpg close-range photos of the detail (pseudo ground truth only)
```

**Roles,** from the folder, checked against the EXIF zoom. A photo in the wrong folder stops `prepare` with a list.

| role | where | lens |
|---|---|---|
| `far` | `far/` | must be 1× |
| `ladder` | `zoom/<detail>/` | 1× |
| `zoom` | `zoom/<detail>/` | ≥ 1.5× |
| `reference` | `reference/<detail>/` | any |

**Lens:**
- The zoom is relative to the far photos' focal length (EXIF FocalLengthIn35mmFilm). Its level is 2× or 5× (the
  nearest whole zoom).
- EXIF LensModel and FocalLength are recorded. A "5×" photo with the main camera's focal length is a **digital crop**,
  not the telephoto (low light). Check V5 counts these.

**Working copies:**
- Longest side 1600 px; the reference photos get 2400 px (`--max-size-reference`).
- Intrinsics come from EXIF and are held fixed everywhere, as in 3a / 3b.

**Hold-out rule (stated 2026-12-05, before the capture):**
- **Test views:** for each detail and zoomed lens, sort its photos by name and hold out the one at index n // 2
  (none if n < 3).
- **Far check:** sort the `far/` photos by name and hold out the ones at n // 3 and 2n // 3 (none if n < 10).
- Ladder and reference photos are never held out.
- Expected: 4 details × 2 lenses = **8 test views** (10 with 5 details).

**Subsets:**

| subset | photos |
|---|---|
| `far` | far + ladder photos, not held out |
| `farzoom` | `far` + the zoomed training photos |
| `farvzoom` / `farczoom` | `far` + the virtual views (§5) |
| `reference` | the reference photos |
| `all` | every photo; the evaluation model |

## 5. Arms

| arm | photos | method |
|---|---|---|
| `gs_far` | `far` | 3DGS, COLMAP start (as 3a's `gs_colmap`: 15k steps, standard camera correction) |
| `gs_farzoom` | `farzoom` | the same |
| `gs_farvzoom` | `farvzoom`: + enlarged far photos | the same |
| `gs_farczoom` | `farczoom`: + crops of the far originals | the same |
| `mvs_far` / `mvs_farzoom` / `mvs_farvzoom` | as above | COLMAP SfM (EXIF focal fixed) + PatchMatch + fusion |
| `da3_far` / `da3_farzoom` / `da3_farvzoom` | as above | DA3-Large released, `orient` (504 px), its cloud (conf. ≥ median) |
| `da3_farzoom_lens` *(exploratory)* | `farzoom` | DA3-Large with P1 (EXIF zoom) |

**Start of the 3DGS arms.** All four use a COLMAP start. In 3a, the DA3 start lost 2.45–2.94 dB to camera error,
which confounded every comparison, so it is not repeated.

**Virtual views** (`zoom_detail.py virtual --kind v c`):
- One per zoomed training photo, taken from the nearest far training photo (the ladder photo of the same spot).
- Each view is an exact homography (pure rotation + focal change). It is aimed at the point the real zoomed photo
  looks at, with that photo's roll and EXIF intrinsics. So it has the same camera, framing, size and count as the
  real zoomed photos.
- **v (enlarged far photo):** pixels from the far photo's 1600 px working copy. This is the far arm's own pixels and
  carries no new detail.
- **c (full-resolution crop):** pixels from the far photo's 24 MP original. At the 1600 px working size, a virtual 2×
  carries about the real 2× photo's detail, and a virtual 5× about 1 / 1.4 of the real 5×'s.

## 6. Metrics

**3DGS (as 3a):**
- the held-out photos;
- start cameras from COLMAP on all photos, aligned into each arm by a Sim(3) on the shared cameras, then refined with
  the Gaussians frozen;
- PSNR / SSIM / LPIPS per view;
- panels of each test view: the photo, each arm, and centre crops.

**Geometry** (`zoom_detail.py geom-eval`, `src/da3/zoomdetail/refgeom.py`):
- **Evaluation frame:** COLMAP SfM on all photos (`sfm_all`).
- **Reference:**
  - COLMAP PatchMatch + fusion on the reference photos only;
  - each photo is matched only with its own detail's reference photos (`dense --only-subset reference
    --sources-by-detail`);
  - the cameras come from `sfm_all`, so the reference is in the evaluation frame by construction.
- **Region of a detail:**
  - the sparse points seen by ≥ 2 of its zoomed photos;
  - a box facing those cameras (x right, y down, z away from them);
  - 5–95 percentiles per axis, widened by 10% of the largest side.
- **Arms** are moved into the evaluation frame by a Sim(3) on the shared cameras: DA3's own cameras, or the arm's SfM.
- **Scores inside the box:**
  - both clouds are thinned on one voxel grid (0.25% of the box diagonal), so density does not count;
  - precision / recall / **F-score at 0.5 / 1 / 2%** of the diagonal (primary: **1%**);
  - accuracy / completeness: mean distances below 5% of the diagonal.
  - Two versions:
    - **`icp`** (primary): after a coarse-to-fine ICP with scale on the region, i.e. the shape of the detail;
    - **`aligned`**: as the arm's cameras put the detail.
- **Pixel size at each detail**, for the far 1× / 2× / 5× / reference photos (checks V2, V4).
- **Panels:** an orthographic colour view of each detail, and a relief shading of the same points (the geometry
  without its colours). The clouds cut to each box are saved as PLY.

**Optional** (`WARP = True`): 3b's GT-free warp test on the held-out zoomed photos, with source photos from `far`.
Secondary and descriptive.

## 7. Decision rules (stated 2026-12-05, before the capture)

**Validity checks.** A failed check makes the affected comparison or detail descriptive only.

- **V1 registration:**
  - `sfm_all` registers ≥ 90% of the photos;
  - every arm's SfM registers ≥ 90% of its photos;
  - a test view that is not registered is left out and reported.

  Checked from the registration counts the notebook prints.
- **V2 reference finer:** at the detail, the reference pixel is ≤ 0.6 × the finest zoomed photo's pixel.
- **V3 reference points:** ≥ 2000 thinned reference points in the region. A detail failing V2 or V3 is left out of
  G3 / G4.
- **V4 far coarser:** the far 1× pixel is ≥ 3 × the finest zoomed photo's pixel. If this fails, the use case is weak
  for that detail: reported, not excluded.
- **V5 5× optics:** at most 25% of the 5× photos are digital crops of the main camera. Otherwise the 5× results are
  labelled "mostly digital crops".

**Gates:**

| gate | comparison | measure |
|---|---|---|
| **G1** (Q1) | `gs_farzoom` vs `gs_far` | LPIPS on the test views |
| **G2** (Q2) | `gs_farzoom` vs `gs_farvzoom` | LPIPS on the test views |
| **G3** (Q1) | `mvs_farzoom` vs `mvs_far` | F@1% after ICP per scored detail |
| **G3v** (Q2) | `mvs_farzoom` vs `mvs_farvzoom` | F@1% after ICP per scored detail |
| **G4** (Q4) | `da3_farzoom` vs `da3_far` | F@1% after ICP per scored detail |
| **G4v** (Q4) | `da3_farzoom` vs `da3_farvzoom` | F@1% after ICP per scored detail |

**Rule for G1 / G2:** an exact one-sided sign test on LPIPS, α = 0.05, giving gain / loss / no clear difference.
- A gain needs ≥ 7 / 8 views, or ≥ 9 / 10.
- With fewer than 5 views, α cannot be reached: descriptive.

**Rule for G3 / G4:**
- **gain:** higher in every scored detail, with ≥ 4 scored details;
- **loss:** lower in every one;
- **no gain:** higher in at most half;
- otherwise **undecided**;
- fewer than 4 scored details: descriptive.

With 4 details, "every one" corresponds to p = 1/16; with 5, p = 1/32. It is a stated threshold, not a significance
claim.

**Interpretive only** (no verdict is claimed):
- C1 `gs_farczoom` vs `gs_far`;
- C2 `gs_farzoom` vs `gs_farczoom`;
- X1 `da3_farzoom_lens` vs `da3_farzoom`;
- X2 MVS vs DA3 on the same photos;
- the **far check**: `gs_farzoom` − `gs_far` ≥ −0.5 dB PSNR on the 2 held-out far photos counts as "no loss";
- the `aligned` F-scores, and the PSNR / SSIM sign tests.

## 8. What to expect

- **G1: a gain is likely, almost by construction.** Training on close-up views is known to improve close-up renders
  (multi-scale 3DGS / NeRF work). G1 shows that the use case works on our capture; G2 is the informative part.
- **G2:** a real 5× photo has ~5× the linear detail of the enlarged far photo, and a 2× photo ~2×. A gain is expected
  if 3DGS can fit fine detail at all. In 3a it could not (training fit ~26 dB), so the cleaner capture matters.
- **C2:** at 1600 px, a real 2× photo and a full-resolution crop carry about the same detail; a 5× photo carries ~1.4×
  more. Expect a small difference, mostly at 5×.
- **G3:** MVS gains only with parallax: 3–4 zoomed training photos per lens and detail, from different spots.
  Plausible, not certain.
- **G4: open.** The zoomed views put far more DA3 tokens on each detail than the far photos do, and #4 / #5 predict a
  gain against a token-starved view.
- **G4v:** DA3 reads every photo at 504 px.
  - An enlarged far 2× view at 504 px carries about what the real 2× photo does at 504 px: expect no difference.
  - For 5×, the real photo carries more than an enlarged one.

  So G4v "no gain" together with G4 "gain" would say that **tokens, not optics**, improved DA3's details. That matches
  #4 / #5.
- **X1:** P1 was mixed on real photos (#4). No expectation.

## 9. What can and cannot be claimed

- **A demo, not an enhancement of DA3.** 3DGS, COLMAP MVS and multi-scale capture are all published, and "zoomed photos
  are more views of the detail" is known. Nothing here is claimed as new. DA3 runs with the released weights
  (**[official]**).
- **Can claim:**
  - on this capture, with the rules above: whether the zoomed photos improved the details in 3DGS, in MVS and in DA3's
    cloud;
  - whether that came from the zoom's optics or from more views and tokens on the detail.
- **Cannot claim:**
  - anything beyond one scene, one phone and one capture;
  - an absolute accuracy. The reference is a pseudo ground truth (COLMAP stereo from close-range photos, with its own
    errors), and the scores are relative to the detail's size unless a tape measurement gives the scale.

## 10. Running (notebook `14_far_zoom`; details in ENHANCEMENTS_RUNBOOK.md §3f)

1. **Data.** Upload the sorted photo set (§4) as a Kaggle dataset.
2. **Setup.** Import `notebooks/14_far_zoom.ipynb`; select GPU T4 ×2 and Internet on; Add Input the dataset.
   `PHOTOS = ""` finds the folder that holds `far/` and `zoom/`.
3. **Parts.** `PARTS = ["gs", "geom"]` runs everything in one session (about 5–7 h). To run on two accounts in
   parallel, use one copy with `["gs"]` and one with `["geom"]`.
4. **Resume.** The notebook stops itself at 11 h. Attach the output, set `RESUME_FROM`, and Run All; finished steps
   are skipped.
5. **Send** `far_zoom_results.zip`:
   - `report_gs/` and `report_geom/` (summaries, panels, JSON);
   - `photos.json`, `virtual.json`, the logs.

   The PLY files (`report_geom/regions/`, the clouds, the Gaussians) stay downloadable in the output.

**Photo log** (removed photos, with the reason; filled in before the first run): none yet.

## 11. Code map

- `src/da3/zoomdetail/photos.py`:
  - layout: `far_zoom_root`, `far_zoom_files`, `assign_roles`, `prepare_far_zoom`;
  - hold-out and subsets: `far_zoom_holdout`, `far_zoom_subsets`;
  - lenses: `exif_lens`, `lens_level`;
  - virtual views: `add_virtual_zooms` (kinds `v` / `c`);
  - access: `PhotoSet.role` / `detail` / `level`.
- `src/da3/zoomdetail/colmap_io.py`: `dense(only=, sources=)`, `write_stereo_config` (the reference stereo).
- `src/da3/zoomdetail/refgeom.py`:
  - regions: `Region`, `region_from_points`, `pixel_footprint`;
  - scores: `score_cloud`, `icp_region`, `thinned_count`;
  - pictures: `ortho_image`, `relief`;
  - decisions: `sign_test`, `min_wins`, `paired_sign`, `verdict_sign`, `verdict_units`.
- `scripts/zoom_detail.py`:
  - `prepare` (finds the layout itself), `virtual --kind`, `dense --only-subset --sources-by-detail`;
  - `fz-report` (G1 / G2, far check);
  - `geom-eval` (G3 / G4, checks V2–V4);
  - `mvs-eval --compare --source-subset --title`.
- `tests/test_zoomdetail.py`: the layout, roles and hold-out; a photo in the wrong folder; the virtual views; the
  stereo config; region scores and ICP; the sign tests and the geometry rule.
- `notebooks/make_notebooks.py` → `14_far_zoom`.

## 12. Results

Not run.
