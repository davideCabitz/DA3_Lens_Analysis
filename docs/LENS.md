# Enhancement #4: lens-consistent DA3 (photo sets with mixed zoom, lenses and orientations)

**Status (2026-11-27): full run done (DA3-Small, all 50 scenes, 4 protocols); results in §12.** Gates: L1 PASS
(the problem exists, and it is large), L2 FAIL, L3 PASS but negligible (+0.21 AUC@30), L4 FAIL. P1 with the
**true** zoom recovers about half of the pose accuracy lost to zoom (+16.0 AUC@30). The self-estimated version does
nothing, because DA3's camera head barely sees zoom. Next step under discussion: §13 (zoomed photos as *detail*).
Novelty update: the zoom = "moving closer" effect was published for *monocular* depth two weeks before our run (§7).

**Plan v2 run (2026-11-27, same day, results in §12 "Plan v2"):**
- P1 with the true zoom beats the released DA3 at every zoom (V1 PASS ×3).
- Padded P1 is **not** confirmed as better than unpadded P1 (V2 INCONCLUSIVE ×3): it trades rotation for translation.
- H_ang (V3): PASS at 1.5×, INCONCLUSIVE at 2× / 70%, FAIL at 3×. At 3× a few scenes break.
- D1 nested detail: PASS on the primary protocol 2× (fine-structure error −52%, cameras unchanged). Its
  pre-registered overall decision is n.a., because no benchmark scene qualifies at 3× (§10).

**Plan v3 run (2026-11-30, §12 "Plan v3"):** the token-matched control explains all of D1's gain. With the same
tokens, the real extra pixels add nothing measurable (share of the gain −0.4% [−1.4%, +0.4%]; C1 INCONCLUSIVE by the
pre-registered rule, C2 / C3 PASS). In DA3-Small, depth detail follows tokens per object, not pixel sharpness.

**Photo demo on real lenses (2026-11-29, fountain in Trento, 46 iPhone photos at 0.5× / 1× / 2×, DA3-Base; §12
"Photo demo"):**
- P1 with EXIF focal lengths improves the reconstruction against COLMAP: AUC@30 44.3 → 55.3, camera-centre error
  −37%.
- The gain comes from the **0.5× ultrawide** photos (camera error −64%) and the 1× photos (−37%).
- On the **2×** photos P1 is worse (+25%; but see the COLMAP correction below). The released DA3 does not read real
  2× zoom as "moving closer": D1 corrected a scale of only about 1.1 there, not about 1.9. (The figure "sees about
  1.74×" written here first relied on COLMAP's 2× focal length, which is wrong; corrected in §10 and §12.)
- So the synthetic-zoom benchmark probably overstates the telephoto problem (caveat: the benchmark used DA3-Small, the
  demo DA3-Base).
- Next: an exploratory "upward-only" P1 (`lens_up`: enlarge wide photos, never shrink zoomed ones). It was designed
  on this photo set, so it is to be confirmed on a fresh set with criteria fixed in §10.

**Same photos with DA3-Small, Base and Large (2026-11-29, `--conf-percentile 50`; §12 "Photo demo, three models"):**
- The mixed-lens problem is **much smaller on real lenses**. The figures first written here ("a real 2× seen as 1.53×
  / 1.72× / 1.92×") relied on COLMAP's 2× focal length, which is about 30% too long. The corrected figures are in the
  next paragraph.

**EXIF focal lengths and the end of the real-photo test (2026-11-30; §12 "EXIF focal lengths"; criteria K1–K3 of
§10):**
- **COLMAP is wrong on the 2× photos.**
  - It makes their focal length about 30% too long. Direct feature matching between photos taken from the same spot
    confirms the EXIF zoom: 5 of 6 pairs measure 3.39–3.61×, against 3.43× from EXIF.
  - So the 48 mm columns of every COLMAP comparison are biased; the 0.5× and 1× columns are fine.
- **Corrected reading:** no model under-reads real 2× zoom. The released camera head sees it as about 2.1× (Small),
  2.4× (Base) and 2.5× (Large), against 1.08× for synthetic zoom (Small).
  - On real photos the lens problem is on the **ultrawide** side: Small and Base see 0.58× as 0.74× / 0.67×; Large
    sees it correctly.
- **K1 PASS for all three models:** with EXIF focal lengths (`lens_k`), the 0.5× and 2× photos agree better with the
  rest than with the head's focal lengths (`lens`).
- **K2 FAIL for Small and Large:** `lens_k` / `detail_k` is still less consistent than `released` overall
  (Small 4.78 vs 4.51, Large 2.74 vs 2.50).
  - Base's apparent pass (4.89 vs 5.51) is an artifact. In all of Base's P1 arms one photo (IMG_4871) is misplaced so
    far that the metric skips it.
  - Blender shows the resulting duplicated basin, and no visible improvement over `released`.
- **Decision, as fixed before the run:** enhancement #4 is closed on real photos. P1 does not give a better real-photo
  reconstruction with any model.
  - It remains a measured fix for the synthetic mixed-lens failure on the benchmark (+15 to +19 AUC@30 with the true
    zoom).
  - On real photos it improves most of DA3-Base's camera positions (AUC@30 +11) but derails one photo.
- **P1's effect on real photos depends on the model:**
  - Base: clearly better (AUC@30 +11.0, camera error −37%);
  - Large: pose AUC up, but its 0.5× / 2× cameras and depth slightly worse, all errors tiny;
  - Small: worse (AUC@30 −5.0, camera error +39%).
- `lens_up` fails on the very set it was designed on (Small collapses, U3 fails for all three models), so it is
  dropped.
- D1 never improves depth consistency on real photos.
- The 50th-percentile filter removes the 0.5× sky (0%).

Training-free, on the released weights (setting **[official]**). Write-up:
[reports/enhancement_4_lens.md](../reports/enhancement_4_lens.md). How to run: [ENHANCEMENTS_RUNBOOK.md](ENHANCEMENTS_RUNBOOK.md)
§3c. Statistics pre-registered in `configs/lens_analysis.yaml` (§6), fixed before any run.

---

## 1. How we got here

Our first three enhancements were chosen by a multi-agent study ([da3_enhancement_report.md](da3_enhancement_report.md))
whose main criterion was **novelty of mechanism**: each one exploited something only DA3 has (two pose decoders, the
camera encoder E_c, grid-free cross-view attention). The gains were estimates. None of the three started from a
*measured* weakness of DA3, and all three found little or no headroom behind the mechanism:

| | What it did | Outcome | Why it failed |
|---|---|---|---|
| #1 Self-Audit | DA3's redundant camera estimates (head vs ray map, E_c re-pass) as reliability signals, per-view pose choice, GT-free calibration | 2-scene smoke test: gates G2, G3, G4 fail; full run pending | head and ray are decoded from the same tokens (correlated errors, oracle headroom +2-5 AUC@3); almost no gross failures to detect; triple collocation assumes independent view errors, DA3 predicts views jointly |
| #2 Foveated | mixed per-view resolutions in one pass (focus 504 px, context 252 px) | full run, **no-go** on both models | DA3's depth scale follows the token grid: two inconsistently scaled reconstructions; small ceiling anyway |
| #3 LoRA (E3) | the pose-conditioned DA3 as teacher of the unposed one | **no-go** at the gate (reproduced exactly) | conditioning on true poses changes the cameras (2x better) but not the depth (ratio 0.995) |

What the failures *measured* (all [official], released weights):
- **F1, scale from the patch footprint** (#2, [report §4.7](../reports/enhancement_2_foveated.md)): in one pass, a view on a
  coarser token grid gets a different depth scale, ratio ≈ (resolution ratio)^0.7 (0.62 at 252 vs 504 px), stable over
  37 scenes. Rotations stay correct, translations collapse. Feeding the same blurred image on the full grid removes the
  effect: the cause is the grid, not the missing detail.
- **F2, poses go into the cameras, not the depth** (#3).
- **F3, depth is mostly per view**: 8 more full-resolution views improve per-view depth by 3-5% (#2, G1b ceiling).
- **F4, DA3 depends on the reference view** (A/A control of #2): 3-4% in depth, ~2 points AUC@3.

**New rule for this enhancement:** start from a measured limitation, prove the problem exists with a cheap gate before
claiming anything, and be a no-op (bit-identical) where the problem does not arise. F1 is the strongest of the four
findings, and it points at a real-world situation the paper never tests.

## 2. The problem in DA3

The paper's promise is geometry from **any views** (Sec. 1, 3.1): any number of photos, with or without poses. Real photo
sets of one scene, however, are rarely taken with one lens:
- phones switch between 0.5× (ultrawide), 1×, 2-3× (telephoto) lenses, and people zoom on details;
- crowd-sourced photo collections (landmarks) mix cameras and focal lengths;
- portrait and landscape photos are mixed.

What DA3 does with them:
- **Training never mixes angular resolutions within a scene.** Sec. 3.4: one resolution per batch (504² and a few aspect
  ratios); the datasets of Tab. 1 are mostly captured with one camera per scene. Nothing forces the depth scale of a view
  to be independent of how many pixels per degree it has.
- **The released preprocessing** brings every photo to 504 px on its longest side and then centre-crops all of them to
  one common size (`io_utils.load_views`, as in the official API). Mixed orientations lose their top or sides; a zoomed
  photo is processed on the same grid as the others, so its *angular resolution* (pixels per degree) is z times finer.
- **F1 says the depth scale follows the size of things in patch units.** That is the right cue when every view has the
  same angular resolution (bigger in the image = closer). It is the wrong cue across lenses: a 2× zoomed photo of a
  facade looks like a photo taken from half the distance.

**Prediction:** in a mixed-lens set the zoomed views get a different depth scale from the others (by ~z^0.7 if the
foveated exponent carries over), their cameras slide along the viewing direction, and the fused reconstruction splits
into layers. This is a concrete failure of the "any views" claim, and no released setting avoids it.

## 3. Hypothesis, and how the protocol tests it

F1 has two possible explanations, which the foveated experiment could not separate (there, both changed together):
- **H_ang:** the scale cue is the angular size of structures per patch (patch footprint in degrees).
- **H_grid:** the scale cue is the token grid itself (number of patches per view).

Zooming separates them, because a zoom changes the angular resolution without changing the grid:

| Arm (zoomed views) | Grid | Angular resolution | H_ang predicts | H_grid predicts |
|---|---|---|---|---|
| `native` (DA3 as released) | same as the others | z× finer | **offset** (ratio ≈ z^γ) | no offset |
| `canon_oracle` (P1) | smaller (1/z) | equal | no offset | **offset** (as in #2) |
| `canonpad_oracle` (diagnostic) | same (padded) | equal | no offset | no offset |

- H_ang is supported if `native` shows the offset and `canon_oracle` removes it: P1 is the fix.
- H_grid is supported if `native` is consistent and `canon_oracle` breaks: then DA3 already handles zoom on one grid,
  there is nothing to fix, and that is the (reported) result.

## 4. Method (P1): equal angular resolution in one pass

1. **Focal length of every photo.** Three sources, all supported:
   - *oracle* (benchmark only): the known zoom of the protocol;
   - *DA3 itself*: a first pass with the released preprocessing; the camera head's focal length of every view is mapped
     back to photo pixels (deployable, no metadata);
   - *EXIF*: `FocalLengthIn35mmFilm`, which phones write for every lens: f_px = f35 / 43.27 mm × image diagonal
     (photo demo, when every photo has it).
2. **Plan.** With κ_i = f_i / L_i (focal length over the photo's longest side), view i is processed at longest side
   r_i = 504 · κ_ref / κ_i, with κ_ref the lower median (the dominant lens; always an actual view). Then every view has the
   same angular resolution as the reference view at 504 px. Zoomed views get a smaller grid, wide views a larger one
   (clipped to [112, 1008] px). Views within ±15% of κ_ref keep 504 px exactly (dead band, `canon_self`).
3. **One forward pass over views of different sizes** with the mixed-resolution routing of enhancement #2
   (`foveated_forward`): bit-identical to `DA3.forward` at equal resolution (checked on GPU in #2), cross-view
   attention well defined over views with different token counts (constant RoPE position in the cross-view blocks).
   Every photo keeps its **native aspect ratio** (no centre-crop to a common size).
4. **No-op guarantee.** If every view falls in the dead band (a single-lens set), the first pass is the answer:
   bit-identical to the released DA3. So the standard Sec. 6 numbers cannot get worse by construction.

Cost: one extra pass when (and only when) lenses differ; the second pass usually has *fewer* tokens (zoomed views shrink).

## 5. Mixed-lens Sec. 6 protocol (new; compared only with itself)

Built on the released harness (pinned commit 3d835ec) so that everything except the input is the paper's protocol:
same datasets (HiRoom, 7Scenes, DTU-64), same frame sampling (≤ 100 frames, seed 42), same evo + RANSAC alignment, same
TSDF fusion and F1 thresholds, same GT.

- **Zoom inside the adapter** (`LensAPI`): a share `fraction` of the views (evenly spaced, never view 0, the reference
  of the paper protocol) is replaced by a zoomed photo: a centred crop of 1/z of each side resized back to the full size
  (focal length × z, principal point exactly centred: even margins). Primary: z = 2, fraction 0.3.
- **Exact mapping back.** Every step (crop, resize, pad) is an axis-aligned affine map of continuous pixel coordinates.
  The prediction of each view is mapped to the frame of the dataset image the harness knows:
  - depth / confidence warped with nearest neighbours; a zoomed view covers only the central 1/z of its source image,
    the rest is 0 (invalid, skipped by the TSDF fusion);
  - intrinsics K' = T_A K (so a zoom that DA3 understood correctly gives back the source focal length);
  - extrinsics unchanged.
- **Why synthetic zoom is fair.** A crop-and-upsample is blurrier than a real telephoto photo, but #2 showed that DA3's
  scale does not react to blur on a fixed grid (`diag_up252`: 252-px detail on the 504-px grid behaves like 504 px).
  DTU-64 photos (1600 × 1200) also keep real detail at 2×.
- **Records.** Every arm writes a standard record whose protocol has `input = "lens:zoom=2,fraction=0.3"`;
  `da3.compare` only pairs records with the same input, so these numbers never appear next to the standard Sec. 6 runs.
  Within the protocol, the reference row (enhancement `baseline`, variant `head`) is DA3 as released on the zoomed set.
- **Per-view diagnostics** (`lens_eval.py views`): depth-scale ratio zoomed / normal views (per-view median alignment
  to GT depth; HiRoom, 7Scenes), pose AUC on all / normal / zoom / cross pairs (rotation and translation errors apart),
  focal ratio, zoom-estimate error.
- **Secondary protocols** (pose only, descriptive): z = 1.5 and 3 at 30%, and z = 2 at 70% (the normal views become a
  wide minority, processed at up to 1008 px).
- **Not covered:** mixed orientations on the benchmark (a portrait "photo" can only be cut out of a landscape frame,
  which also narrows the field of view); they are covered by the photo demo (§8). `portrait=` exists in the spec for
  completeness.

## 6. Pre-registered analysis (`configs/lens_analysis.yaml`, fixed 2026-11-26 before any run)

- Unit = scene; paired across arms; 95% scene-bootstrap CIs (4000 resamples, seed 0); three-way decisions
  (PASS / FAIL / INCONCLUSIVE) read off the CI, as in #2.
- **Scale band ±5%.** The A/A spread of per-view scales in #2 was 2-3%, so ±5% means "as consistent as a normal pass".
- Gates (primary protocol z2_f30 only):

| Gate | Question | Rule |
|---|---|---|
| L0 | no zoomed view ⇒ every arm bit-identical to the released adapter (GPU, released weights) | must PASS before anything else |
| L1 | does the problem exist? `native` scale ratio (geometric mean over scenes) | PASS = CI entirely outside [1/1.05, 1.05]; FAIL = CI inside (DA3 is lens-consistent: P1 stops, reported) |
| L2 | does P1's mechanism remove it? `canon_oracle` scale ratio | PASS = CI inside the band |
| **L3 (primary endpoint)** | does deployable P1 help? `canon_self` − `native`, Sec. 6 AUC@30 (points), all datasets | PASS = CI of the paired mean difference > 0 |
| L4 | is the zoom recovered from DA3 itself? median relative zoom error of the zoomed views | PASS = CI ≤ 10% |

- Descriptive (no decisions): padded arm (H_ang vs H_grid), AUC@3, cross-pair AUC@30 with rotation / translation apart,
  F1, focal ratio, the gap to the unzoomed ceiling; secondary protocols with Bonferroni CIs.

## 7. Novelty check (searched 2026-11-26; abstract / snippet level, re-check before the slides)

| Searched for | Closest work found | Verdict |
|---|---|---|
| feed-forward multi-view reconstruction with mixed focal lengths / zoom among pinhole views; depth-scale consistency across lenses | **Camera3R** (arXiv 2611.13453), **Many Eyes, One World / MEOW** (2609.35658), **Any3R** (2610.36150), **Fisheye3R** (2603.28896): mixed *camera models* (fisheye, panoramas), all **trained** (LoRA experts, new backbones). "On Geometric Understanding and Learned Priors in Feed-forward 3D Reconstruction Models" (2512.11508) reports VGGT stable across 35 / 50 / 85 mm, one lens per reconstruction as far as the snippet shows | **not found** |
| resampling to a canonical focal length | **Metric3D** (Yin et al., ICCV 2023): canonical camera transform for *single-image metric* depth | mechanism exists for monocular metric depth → **cite** |
| DA3 and zoom / lenses / per-view resolution | nothing | not found |

- **May claim:** (i) the measured finding that DA3's multi-view depth scale is not lens-invariant (if L1 passes), and the
  H_ang vs H_grid separation; (ii) training-free equal-angular-resolution inference of a feed-forward multi-view model
  *in one pass* over views of different sizes, a no-op on single-lens sets; (iii) the mixed-lens Sec. 6 protocol.
- **Must cite, not claim:** canonical-camera resampling (Metric3D); heterogeneous camera models (Camera3R, MEOW, Any3R,
  Fisheye3R); the mixed-resolution routing is our enhancement #2; token pruning / merging (Spark3R) if efficiency comes up.
- Risk signal: 2512.11508 suggests VGGT copes with different focal lengths; L1 decides for DA3 in one GPU-hour.

**Update 2026-11-27 (after the run; searched again, abstract level):**

| Work | What it covers | Consequence for us |
|---|---|---|
| **"Zoom In, Scale Out: Metric Depth Models Mistake Digital Zoom for Moving Closer"** (Noor and Arifin, arXiv 2611.17903, 13 Nov 2026) | *Monocular* metric depth (Depth Anything V2, Depth Pro, DA3-Nested), digital zoom s: depth ∝ s^(−α), α = 0.95 for DA V2, ≈ 0.31–0.36 for models that predict the camera, ≈ 0 when the true camera is given; the focal estimate under-reacts to zoom; a training-free correction; label-free self-consistency fine-tuning ("blurry means zoomed" shortcut) | The **phenomenon** (zoom read as moving closer; camera estimate blind to zoom) is published for single images. **Cite it; do not claim it.** |
| HD-VGGT (2603.27222), ReDT (2610.25517), URGT "Any Resolution Any Geometry" (2603.03026) | High-resolution feed-forward geometry: a high-resolution branch, resolution-decoupled attention, high-res patches with coarse priors (monocular) | Relevant to §13 (detail): high-resolution *inputs* of the same views, not zoomed photos |
| Pow3R (CVPR 2025), MapAnything (2509.13414) | Feed-forward reconstruction with **optional known intrinsics** as input (trained) | "Give the model the focal length" is published; §13 must not claim it |

What remains ours: the effect *inside a multi-view reconstruction* (zoomed views pull their cameras along the viewing
axis: translation AUC@30 81 → 19; depth scale ∝ zoom^0.92 across views of one pass); the mixed-lens Sec. 6
protocol; training-free equal-angular-resolution inference in one multi-view pass; and the padded diagnostic
(equal angular resolution on the full canvas gives a consistent scale and focal length). The monocular paper does not
address multi-view sets, poses or fusion (as far as its abstract shows; re-check its body before the slides).

## 8. Photo demo (a building in Trento)

**Capture recipe** (what lets P1 show; keep the original files with EXIF: no messaging apps):
- 30-40 photos walking along / around the building, ~60-70% overlap between neighbours, one time of day, sun out of frame;
- ~24 at 1×, half portrait and half landscape;
- ~8 at 2-3× of details (portal, windows, cornice), taken near some of the 1× positions;
- ~5 at 0.5× showing the whole building from close.

**What runs** (`scripts/lens_demo.py`, notebook 10 part 4), per model (DA3-Small, DA3-Base):
- `released`: `scripts/infer.py` unchanged (504 px, centre-crop to one common size);
- `orient`: native aspect ratio at 504 px, one pass (the orientation half of P1);
- `lens`: P1, equal angular resolution (EXIF focal lengths; DA3's own when a photo has none);
- `detail` (added 2026-11-29): P1 + D1.
  - Cameras from `lens`.
  - Each zoomed photo (processed below 504 px by `lens`) takes its depth from the `orient` pass, where it keeps its
    full angular resolution, aligned to its `lens` depth (`nest_into`: the plan-v2 alignment, Eq. 8).
  - No extra forward pass. Pose rows identical to `lens` by construction.
  - Per zoomed photo, `compare/summary.md` lists the correcting scale `a`: a real-photo reading of "zoom = moving
    closer" (the benchmark found about zoom^0.92).
- Unpadded P1 is the base here, not padded:
  - a padded canvas cannot hold portrait and landscape photos together;
  - plan v2 found no overall difference between the two.
- `lens_up` (exploratory, added 2026-11-29 after the fountain results, §10): upward-only P1.
  - Wide photos are enlarged to equal angular resolution; zoomed photos stay at 504 px as in `released`.
  - Same model, one pass.
  - Identical to `lens` when no photo is zoomed, and to `orient` when none is wider than the reference.
  - Dropped the same day: it now runs only with `--lens-up`.
- `lens_k` / `detail_k` (post-hoc, 2026-11-29, §10): `lens` / `detail` with the focal lengths EXIF implies instead of
  the camera head's. Same depth and camera poses, no extra pass.

A first `--plan-only` step reads only the EXIF and prints the lens of every photo, the planned resolutions, which
photos D1 refines, and warnings (HEIC files skipped, missing EXIF, a single lens). Without EXIF, P1 falls back to DA3's
focal lengths, which barely see zoom (L4), so the demo would show nothing.

Each is an `infer.py`-style folder (depth / ray maps, cameras, PLY, GLB, transforms.json, Blender import) and a zip.
**Fair comparison rule:** the four arms always run the same weights through our code (`DEMO_MODELS`:
`da3-small`, `da3-base`, optionally `da3-large`).
- The online demo's model (DA3NESTED-GIANT-LARGE-1.1, through the official code) is only a labelled reference
  (`scripts/official_reference.py`).
- Each arm also writes a demo-style `scene.glb` (points + camera wireframes), so all arms and the demo can be viewed
  in the same viewer.

**How it is compared** (no GT exists):
- **reprojection consistency** (GT-free, scale-free): median disagreement between each view's depth and its neighbours'
  depth where they see the same surface, overall and per lens;
- **vs COLMAP** (`scripts/colmap_reference.py`: SIFT, exhaustive matching, one camera per image, on EXIF-oriented copies
  of the full photos): pose AUC@3 / AUC@30, camera-centre error after Sim(3) per lens, focal ratio per lens. COLMAP is a
  *pseudo* ground truth; every number says so;
- **figures:** depth maps of the same photos side by side on one colour scale (each arm normalised by the median depth of
  its dominant-lens photos: zoomed photos that DA3 puts too close turn red), ray maps (the field of view each arm assigns),
  top-down camera layout coloured by lens.

## 9. Limitations and honest claims

- **Synthetic zoom on the benchmark.** A crop of a 640 × 480 frame resized up is blurrier than a real telephoto photo.
  §5 argued this should not matter for the scale. **The photo demo suggests it does** (§12 "Photo demo"):
  - on real 2× iPhone photos, which are sharp crops of the 48 MP sensor, the released DA3 does not under-read the zoom
    at all: about 2.1–2.5× for a true 2× (corrected 2026-11-30; first written as 1.74×). Synthetic zoom: 1.08×;
  - the depth scale it gets wrong is about 1.1, not about 1.9;
  - the same holds for DA3-Small, the benchmark's model (2.1×), so the confound with model size is resolved.

  The benchmark's telephoto numbers are therefore an upper bound for real lenses (one scene).
- **COLMAP is a biased reference for telephoto photos.**
  - On the fountain it made the 2× focal length about 30% too long; direct feature matching between photos taken from
    the same spot confirms EXIF instead.
  - The 48 mm focal-ratio and camera-centre columns against COLMAP are therefore biased. Arms that share COLMAP's long
    2× focal look better there than they are. The 0.5× and 1× columns are unaffected.
  - The GT-free reprojection disagreement does not depend on COLMAP.
- **Canonicalisation throws pixels away** on zoomed views (they shrink to the common angular resolution). Their extra
  detail is not used for geometry; recovering it (a per-view full-resolution pass aligned to the canonical depth) is
  monocular tiling, which is prior art, and is not part of the claim.
- **Wide views can get many tokens** (up to 1008 px); the cap keeps a T4 within memory but then the equality is approximate.
- **canon_self depends on DA3's own focal estimate.** If DA3 misjudges the zoom (L4), the plan is off; EXIF avoids that
  on real photos.
- **A/A caveat from #2:** the reference view affects DA3 by 3-4%; the reference is always view 0 (never zoomed), the same
  in every arm.
- **Not evaluated:** ETH3D, ScanNet++ (compute budget, as for #1-#3), NVS, monocular depth (unchanged by construction).
- **After the run:** F1 exists only for unzoomed / native / canon_self (§10). DA3-Base was not run. The zoom-error of
  `z2_f70` is not meaningful: with zoomed views in the majority, they are the reference.

## 10. Deviations log

Any change to the protocol, the arms or the plan after the first Kaggle run is logged here with its date and reason,
before the affected results are read. `configs/lens_analysis.yaml` is unchanged.

- **2026-11-27, run setup (no gate affected).** The first full run (DA3-Small, commit 0da40ae) scored `unzoomed` and
  `native`, then the scoring of `canon_oracle` was killed by the system (exit -9, out of RAM) when the 7Scenes TSDF
  fusion started. The harness fuses 7Scenes with no depth truncation, 4 fusions ran in parallel, and the mixed-lens
  arms fuse more scattered geometry (scoring took 31 min for `unzoomed`, 45 min for `native`, and more than 36 min
  for `canon_oracle` before it was killed). Changes:
  1. the number of parallel fusions now comes from the RAM (~10 GB each, at most 4: 2 on Kaggle);
  2. the TSDF F1 is computed only for `unzoomed`, `native` and `canon_self` (`RECON_ARMS`). F1 is descriptive in the
     plan, and no gate uses it: L1 and L2 use the per-view scale ratio, L3 uses AUC@30, L4 uses the zoom estimates.
     The pose and per-view numbers of all five arms are unchanged and paired on the same frames (frame sampling does
     not depend on the modes).

  Seen before this change: the parity output and the last lines of the two finished scoring logs (7Scenes F1 of
  `unzoomed` and `native`, descriptive). No gate quantity (scale ratio, AUC@30, zoom error) was read. The change is
  driven by RAM and time, not by those numbers.
- **2026-11-27, plan v2 (`configs/lens_analysis_v2.yaml`, fixed after the v1 results, before any v2 run).** v1 is
  closed as reported in §12. v2 asks two new questions (§13): Part A confirms padded P1 on the three protocols where
  the padded arm never ran; Part B gates D1 (`nest_oracle`). Code change: the padded arms now always take the
  **widest** view as the reference, so every other view shrinks into the canvas. With at most half of the views zoomed
  (all v1 runs) this equals the lower median, so v1 results are unchanged; with 70% zoomed views (z2_f70) the old rule
  would have needed to grow normal views beyond the canvas and crashed.
- **2026-11-27, plan v2 run (commit 4277ecd; no deviation, the plan was applied as written).** Two design flaws of the
  plan itself, found when reading the results. Both are reported, not fixed after the fact:
  1. **D1 cannot be tested at 3×.** `real_detail_only` needs originals ≥ zoom × 504 px. At 3× that is 1512 px:
     - HiRoom originals are smaller (they qualify at 2×, not at 3×);
     - 7Scenes is 640 px;
     - DTU-64 has no depth ground truth in the harness (pose only).

     So z3_f30 has 0 eligible scenes. The pre-registered rule "D1a and D1b PASS on *both* protocols" then gives n.a.
     This should have been checked before fixing the plan. §13 had also promised D1 on DTU; the detail metrics in fact
     come from HiRoom only.
  2. **"No gain without real extra pixels" was the wrong expectation** (descriptive list). On 7Scenes, D1 also lowers
     the gradient error (2×: 0.0069 → 0.0051). The padded pass shows a zoomed view on only 1/zoom of the grid. Part of
     D1's gain therefore comes from more tokens on the same content, not from extra pixels. D1a cannot separate the
     two (§13, next step).
- **2026-11-29, plan v3 (`configs/lens_analysis_v3.yaml`, fixed before any run of its new arm).**
  - New arm `nestlow_oracle`, the D1 token-matched control: `nest_oracle`, except that each zoomed view enters the
    detail pass reduced to the pixels the padded pass saw (`inference.lowres_copy`).
  - Gates C1–C3 on z2_f30, using the same 30 HiRoom scenes as D1a.
  - The v2 runs of `native`, `canonpad_oracle` and `nest_oracle` are reused: same code, same scenes and frames.
  - No earlier result or arm changes. With no zoomed view the new arm is bit-identical to the released adapter
    (tests and GPU parity).
- **2026-11-29, photo demo: exploratory arm `lens_up`, chosen AFTER seeing the fountain results (§12 "Photo demo").**
  - **Why:** there P1 helped the 0.5× and 1× photos but hurt the 2× ones, which it had shrunk to 252 px.
  - **What it does:** "upward-only" P1. Every photo gets at least the released resolution: wide photos are enlarged
    to equal angular resolution (0.5× → 864 px), zoomed photos stay at 504 px as in the released DA3. Same model, one
    pass.
  - **On the fountain set:** exploratory only, because the arm was designed on it.
  - **Fixed now, before any `lens_up` result:** what confirms it, on a **fresh photo set**. A different scene; at
    least 3 photos each at 0.5× and 2×; COLMAP registers ≥ 90%; DA3-Small and DA3-Base; same model for every arm.
    Against COLMAP, camera-centre error (median, × scene radius):
    - **U1:** `lens_up` overall < `released` overall;
    - **U2:** `lens_up` on the 2× photos ≤ `released` on the 2× photos, i.e. no telephoto loss;
    - **U3:** `lens_up` overall ≤ `lens` overall.

    All three on both models = "upward-only P1 is the better P1 for real photos". One scene each, so descriptive,
    no confidence intervals; AUC@30 is reported alongside.
  - **On the benchmark it adds nothing new:**
    - on z2_f30 (zoomed views only, the 1× views as the reference) it is bit-identical to `native`;
    - on z2_f70 it equals `canon_oracle`, which there only enlarges the wide minority (+17.4 AUC@30, §12).
  - **Outcome (2026-11-29, same fountain set, three models):** U3 fails for all three models. DA3-Small collapses
    (AUC@30 25.9). `lens_up` is dropped without a fresh-set test (§12 "Photo demo, three models").
- **2026-11-29, photo demo: post-hoc arms `lens_k` / `detail_k`, after the Blender check showed the ghosted statue
  in DA3-Large's `detail` (§12).**
  - **Cause found:** at equal angular resolution the camera head gives the 0.5× / 2× photos the 1× field of view
    (focal ratio 1.25 / 0.52 for Large).
  - **What the arms do:** `lens` / `detail` with the focal lengths EXIF implies,
    f_i / L_i = s · κ_i (`plan.exif_consistent_intrinsics`).
    - There is one scale s: the median over the reference-lens photos of DA3's own f / L / κ.
    - Same depth and camera poses, no forward pass. P1 already uses this EXIF information for the resolutions, so
      the arms add no new input.
  - **Fixed before their results (descriptive, same fountain set, so exploratory):**
    - **K1:** for every model, `lens_k` has lower reprojection disagreement than `lens` on the 0.5× and on the 2×
      photos (the focal fix works);
    - **K2:** `lens_k` or `detail_k` has overall reprojection disagreement ≤ `released` (P1 becomes at least
      neutral on real photos);
    - **K3:** in Blender (DA3-Large), `detail_k` shows no ghosted statue top.
  - **Decision:**
    - if K2 fails for DA3-Small and DA3-Large, enhancement #4 is closed as in §12: P1 is not a general improvement
      on real photos;
    - if K1–K3 hold, the EXIF focal lengths become part of P1, to be confirmed on a fresh photo set.
  - `lens_up` now runs only with `--lens-up`.
  - **Outcome (2026-11-30, three models):** K1 PASS for all three. K2 FAIL for Small and Large. Base's pass is an
    artifact: one misplaced photo, IMG_4871, is skipped by the metric, and Blender shows a duplicated basin. So K2
    effectively fails for all three. → #4 is closed on real photos, as decided above.
  - **Metric fix:** `lens_demo.py` now reports photos without overlap; arms are comparable only when that count is
    equal.
- **2026-11-30, correction: COLMAP's focal length for the 2× photos is about 30% too long.**
  - **Found by:** `lens_k` sets the 2× focal length to exactly 2× the 1× one (EXIF). Against COLMAP that came out
    at 0.75–0.83 of the 1× ratio, i.e. COLMAP's 2× / 1× focal ratio is about 2.7.
  - **Check:** SIFT + homography between the consecutive 2× and 0.5× photos, taken from the same spot. 5 of 6 pairs
    measure 3.39–3.61× (EXIF: 48 / 14 = 3.43×); the sixth has few matches. So EXIF is right and COLMAP overestimates
    the 2× focal length: with few narrow-angle views, focal length and camera distance trade off.
  - **What changes:**
    - the 48 mm focal-ratio and camera-centre columns against COLMAP are biased (§9);
    - the "perceived 2×" figures written on 2026-11-29 (1.74×; 1.53× / 1.72× / 1.92×) are corrected to about 2.1× /
      2.4× / 2.5× (Small / Base / Large).
  - **What does not change:**
    - the 0.5× and 1× results;
    - the reprojection metric (GT-free);
    - the conclusion that real 2× zoom is not under-read (now stronger);
    - every benchmark result.
  - **The photo files:** 1× = 24 MP (4284 × 5712), 2× and 0.5× = 12 MP (3024 × 4032). Our plan uses focal length
    relative to image size (f / longest side), so the different pixel counts do not matter.

## 11. Code map

| Part | Where |
|---|---|
| exact geometry (affine maps, intrinsics, depth warps, zoom / portrait photos) | `src/da3/enhancements/lens/geometry.py` |
| spec, arms, view assignment, angular-resolution plan, EXIF focal | `src/da3/enhancements/lens/plan.py` |
| released / canonical / padded preprocessing, one forward over any view sizes | `src/da3/enhancements/lens/inference.py` |
| benchmark adapter (`LensAPI`, `lens_meta.npz`) | `src/da3/enhancements/lens/adapter.py` |
| per-view metrics, GT-free reprojection consistency | `src/da3/enhancements/lens/metrics.py` |
| Sec. 6 runs | `scripts/eval_bench.py --lens "arm=...,zoom=2,fraction=0.3"` |
| parity, per-view analysis, gates / tables / figures / records | `scripts/lens_eval.py parity | views | analyse` |
| photo demo, COLMAP reference | `scripts/lens_demo.py`, `scripts/colmap_reference.py` |
| D1 nested detail views: robust scale / shift alignment (`nest_oracle` arm in the adapter); token-matched control `nestlow_oracle` (`inference.lowres_copy`); D1 on photos (`detail.nest_into`, `lens_demo.py` arm `detail`) | `src/da3/enhancements/lens/detail.py`; detail metric `metrics.detail_metrics` |
| pre-registered plans | `configs/lens_analysis.yaml` (v1), `configs/lens_analysis_v2.yaml` (v2: confirmation + D1), `configs/lens_analysis_v3.yaml` (v3: D1 token-matched control) |
| tests | `tests/test_lens.py` |
| notebook | `notebooks/10_lens.ipynb` (generated by `notebooks/make_notebooks.py`) |

## 12. Results (2026-11-27, DA3-Small [official], 50 paired scenes: HiRoom 30, 7Scenes 7, DTU-64 13)

Checks: 61 unit tests pass. Gate L0 PASS: with no zoomed view, all five arms are bit-identical to the released adapter
(GPU, released weights). Full tables: `lens/summary.md` of the run, copied into
[reports/enhancement_4_lens.md](../reports/enhancement_4_lens.md).

**Primary protocol z2_f30** (in brackets: paired difference to `native`, 95% CI):

| Arm | AUC@30 | AUC@30 zoom–normal pairs (rot / trans only) | AUC@3 | depth-scale ratio zoom / normal | focal ratio (zoomed) | scene AbsRel | tokens |
|---|---|---|---|---|---|---|---|
| unzoomed (ceiling) | 79.8 | 79.7 (92.5 / 81.0) | 15.9 | 0.999 | 1.079 | 0.062 | 38.1k |
| native (DA3 as released) | 48.9 | 18.3 (80.4 / 19.3) | 6.7 | **1.893** [1.866, 1.918] | 0.583 | 0.191 | 38.1k |
| canon_oracle (P1, true zoom) | 64.8 (+16.0 [14.7, 17.2]) | 50.4 (86.0 / 51.8) | 7.8 | 1.168 [1.156, 1.180] | 0.702 | 0.090 | 29.6k |
| canonpad_oracle (diagnostic) | 68.1 (+19.3 [16.4, 21.8]) | 61.9 (81.8 / 64.1) | 7.9 | **1.043** [1.015, 1.084] | 1.105 | 0.078 | 38.1k |
| canon_self (P1, zoom from DA3) | 49.1 (+0.21 [0.10, 0.33]) | 18.8 | 6.7 | 1.893 | 0.585 | 0.191 | 37.6k |

Gates: L1 **PASS**, L2 **FAIL** (1.168, not within ±5%), L3 **PASS** (+0.21; negligible), L4 **FAIL** (median zoom error
0.471 [0.451, 0.484]). The pre-registered hypothesis readout is "mixed / unclear": the padded CI crosses 1.05.

**Secondary protocols** (descriptive, 98.3% CIs): the same picture at every zoom.

| Protocol | native scale ratio | P1 true zoom: scale ratio, Δ AUC@30 | P1 self: Δ AUC@30 |
|---|---|---|---|
| z1p5_f30 | 1.453 | 1.093, +16.7 [15.3, 18.1] | +0.02 |
| z3_f30 | 2.744 | 1.261, +11.7 [9.9, 13.5] | +0.37 |
| z2_f70 | 1.893 | 1.239, +17.4 [14.0, 20.1] (72.6k tokens: wide views up to 1008 px) | −0.02 |

Per dataset (z2_f30, AUC@30): P1 with the true zoom gives +15.3 on HiRoom, +15.2 on 7Scenes and +17.9 on DTU-64.

**What it means**
1. **DA3 reads zoom as moving closer, inside a multi-view pass.** The depth-scale ratio follows zoom^0.92 at all three
   zooms (1.5^0.92 = 1.45, 2^0.92 = 1.89, 3^0.92 = 2.75). Rotations stay roughly right, but camera positions collapse:
   translation-only AUC@30 drops from 81 to 19.
2. **The camera head is almost blind to zoom.** Dividing the zoomed focal ratio by the general bias (1.079), DA3 notices
   about 1.05× of a 1.5× zoom, 1.08× of 2× and 1.10× of 3×. So `canon_self` almost never acts (L4).
3. **Equal angular resolution fixes most of it, if the zoom is known.** It recovers 52% of the AUC@30 lost to zoom (62%
   padded), cuts the scene depth error from 0.191 to 0.090 (0.078 padded), and uses 22% fewer tokens.
4. **H_ang is the main cause; the grid explains the rest** (interpretation; the pre-registered readout is "unclear"). The
   leftover offset of `canon_oracle` grows about as zoom^0.22. On the full canvas (padded) the scale (1.043) and the focal
   length (1.105, the unzoomed value) come out right.
5. **AUC@3 barely moves** (+1.1): processing zoomed views smaller discards their fine detail. That is the gap §13
   wants to close.

### Plan v2 (2026-11-27, DA3-Small [official], same 50 scenes; `configs/lens_analysis_v2.yaml`, SHA-256 511d60e7bbd0)

Checks: 70 unit tests pass. Parity PASS for all six arms, `nest_oracle` included: bit-identical with no zoomed view;
with zoom, the same cameras as padded and a larger export. The v1 runs were reused unchanged. Full tables: `lens/v2/summary_v2.md`.

**Part A: padded P1 on the three protocols it had never seen** (98.3% CIs):

| Protocol | native AUC@30 | unpadded P1 | padded P1 | V1 padded − native | V2 padded − unpadded | V3 padded scale ratio |
|---|---|---|---|---|---|---|
| z1p5_f30 | 55.4 | 72.1 | 73.1 | **PASS** +17.7 [14.5, 20.4] | INCONCLUSIVE +1.0 [−1.3, 3.0] | **PASS** 1.001 [0.988, 1.014] |
| z2_f70 | 36.5 | 53.9 | 54.7 | **PASS** +18.3 [12.3, 23.7] | INCONCLUSIVE +0.8 [−3.7, 4.8] | INCONCLUSIVE 1.039 [1.016, 1.067] |
| z3_f30 | 44.9 | 56.6 | 59.6 | **PASS** +14.7 [11.4, 17.9] | INCONCLUSIVE +3.0 [−0.1, 5.8] | **FAIL** 1.209 [1.064, 1.449] |

Decision "padded P1 confirmed" (V1 and V2 on every protocol): **INCONCLUSIVE**. H_ang (V3): PASS / INCONCLUSIVE / FAIL.

**Part B: D1 nested detail views** (97.5% CIs; nested − padded; zoomed views only):

| Protocol | eligible scenes | D1a log-depth gradient error | D1b AbsRel | D1c cameras |
|---|---|---|---|---|
| z2_f30 | 30 (HiRoom) | **PASS** 0.0050 → 0.0024, Δ −0.0028 [−0.0032, −0.0023] | **PASS** 0.078 → 0.052, Δ −0.032 [−0.048, −0.016] | **PASS** (max \|Δ AUC@30\| 0.000) |
| z3_f30 | 0 | n.a. | n.a. | **PASS** |

Decision "D1 adds detail" (both protocols): **n.a.**, because z3 has no eligible scene (§10). Cost: 2 passes, 2× tokens,
6.3 s instead of 3.3 s per scene.

**What it means** (descriptive breakdowns from the per-view files, not gates)
1. **Knowing the zoom fixes mixed lenses at every zoom tested.** Both P1 forms beat the released DA3 by +12 to +19
   AUC@30 on all four protocols, and the zoomed–normal pairs gain +23 to +44. On phone photos the zoom is in EXIF, so
   this is the usable form of P1.
2. **Padded vs unpadded is a trade, not a win.**
   - Padded gets translation and depth scale right more often (zoom–normal AUC@30 +7 to +16 over unpadded; scale
     1.00–1.04 against 1.09–1.24 at ≤ 2×).
   - It loses rotation accuracy every time (rotation-only −3 to −7, at z2_f70 −11 on HiRoom and 7Scenes).
     Interpretation: the black frame takes up most of a zoomed view's tokens.
   - Net AUC@30: on DTU-64 padded is ahead by +5 to +10. On HiRoom and 7Scenes it ties or loses (−5.6 to +2.8).
   - The v1 "padded is best" was mostly DTU.
3. **H_ang holds while the zoomed content has enough tokens.**
   - At 1.5× the scale is exact (1.001).
   - At 3× the zoomed content fills 1/9 of the canvas (about 12 × 12 patches). Most scenes stay fine (median 1.035;
     geometric mean without the 5 worst scenes 1.05).
   - A few low-texture HiRoom rooms break completely, with scale ratios of 4.9, 4.4 and 2.8. That is worse than the
     released DA3 there (2.8), while unpadded P1 gives 1.1–1.7.
   - So equal angular resolution is the right principle, but resolution becomes the limit at high zoom.
4. **D1 works where it can be tested.**
   - On HiRoom at 2× it halves the fine-structure error of the zoomed views, in 37 of 37 scenes with depth GT.
   - Cameras are untouched, and the depth scale stays consistent (1.026 against 1.043 for padded).
   - Caveats:
     - D1 inherits padded's failures (the broken 3× scenes stay broken: 4.6, 4.2);
     - part of the gain is token count, not extra pixels (§10). Without a token-matched control, the claim is "the
       zoomed views' depth gets finer", not yet "real zoom adds detail".

### Plan v3: D1 token-matched control (2026-11-30, DA3-Small [official], z2_f30; `configs/lens_analysis_v3.yaml`, SHA-256 71628d0cc73f)

Unit tests and GPU parity pass (the new arm is bit-identical with no zoomed view). The v2 runs of `native`,
`canonpad_oracle` and `nest_oracle` were reused. All three D1-type arms have the padded cameras (AUC@30 68.1). The
control `nestlow_oracle` feeds the detail pass each zoomed view reduced to the 252 px the padded pass saw, then
upscaled to 504 px: same tokens, same alignment, no extra pixels. Summary: `lens/v3/summary_v3.md`.

| Gate (30 HiRoom scenes with real extra pixels, 95% CIs) | Decision | Estimate [CI] |
|---|---|---|
| C1: real pixels add fine structure (log-depth gradient error, nest − control < 0) | **INCONCLUSIVE** | 0.0000 [−0.0000, 0.0000] |
| C2: not less accurate than the control (Δ AbsRel ≤ 0.01) | **PASS** | 0.0001 [−0.0012, 0.0014] |
| C3: the control keeps the padded cameras | **PASS** | max \|Δ AUC@30\| 0.000 |
| (descriptive) token effect, control − padded | – | −0.0028 [−0.0032, −0.0024] |
| (descriptive) share of D1's gain explained by the extra pixels | – | −0.004 [−0.014, 0.004] |
| (descriptive) 7Scenes (no full extra detail), nest − control | – | 0.0000 [0.0000, 0.0000] |

Per-view files, HiRoom (descriptive): mean gradient error padded 0.00451, control 0.00173, nested 0.00174. Nested is
better than the control in 18 of 30 scenes (median −0.3%).

Decision "real zoom pixels add detail": **INCONCLUSIVE** (C1's CI does not exclude 0).

**What it means**
1. **D1's gain is token count, all of it.** With the same tokens, a copy of the zoomed view blurred by 2× gives the
   same fine structure as the real pixels. The pixels' share of the gain is between −1.4% and +0.4%. This is a tight
   null, not a lack of power. The pre-registered label stays INCONCLUSIVE because C1 tested a sign, not an equivalence.
2. **Consistent with the architecture and with F1.** The Dual-DPT head reads only the four token feature levels; it has
   no RGB skip path (`src/da3/heads/dualdpt.py`, `forward(feats, H, W)`). The fine structure of DA3's depth follows
   the number of patches on an object, not the sharpness inside a patch. The same holds for the depth scale (F1, #2):
   the grid matters, not the image detail.
3. **Scope:** DA3-Small, synthetic HiRoom, one factor of 2 (252 → 504 px). Not tested: Base / Large, larger upscaling
   factors, real photos.
4. **For "zoomed photos as detail":** in DA3-Small a zoomed photo adds detail because it gives the object more
   tokens, not because of its extra pixels. Up to 2×, an upscaled crop of a 1× photo should do as well.

### Photo demo on real lenses (2026-11-29, DA3-Base [official], fountain in Trento)

46 iPhone photos with EXIF: 34 at 24 mm (1×), 6 at 48 mm (2×, a crop of the 48 MP main sensor), 6 at 14 mm (0.5×
ultrawide), all portrait. COLMAP (pseudo ground truth) registered 46 of 46. All arms use the same model. `orient` is
identical to `released` here: same orientation and size for every photo.

**Against COLMAP:**

| Arm | AUC@3 | AUC@30 | camera-centre error (median, × scene radius) | 14 mm | 24 mm | 48 mm | focal ratio 14 / 24 / 48 mm |
|---|---|---|---|---|---|---|---|
| released | 3.2 | 44.3 | 0.178 | 0.343 | 0.172 | 0.295 | 1.26 / 1.08 / 0.94 |
| lens (P1, EXIF) | **4.8** | **55.3** | **0.112** | **0.125** | **0.109** | 0.369 | 1.22 / 1.06 / 0.55 |
| detail (P1 + D1) | 4.8 | 55.3 | 0.112 | 0.125 | 0.109 | 0.369 | same cameras as lens |

**Reprojection disagreement** (GT-free, median %, lower = more consistent):

| Arm | all | 14 mm | 24 mm | 48 mm |
|---|---|---|---|---|
| released | 5.51 | 9.24 | 5.66 | 7.39 |
| lens | **5.16** | 9.22 | **5.18** | 9.44 |
| detail | 5.26 | 9.27 | 5.17 | 9.25 |

**D1 scales** (full-resolution depth → P1 depth) of the six 2× photos: 1.18, 1.11, 1.30, 1.07, 0.87, 1.11. Median
1.11, with 51–70% inliers.

**What it means** (one scene, 6 photos per non-dominant lens: per-lens medians are noisy)
1. **P1 helps on real photos as a whole:** AUC@30 +11.0, AUC@3 +1.6, camera-centre error −37%.
   - The clearest case is the ultrawide. In `released` the six 0.5× cameras sit too close to the fountain; P1 puts
     them where COLMAP has them (error 0.343 → 0.125).
   - The 1× cameras improve too (0.172 → 0.109).
2. **On real 2× photos P1 does harm** (error 0.295 → 0.369, reprojection 7.4% → 9.4%).
   - Shrunk to 252 px (about 230 tokens), they lose their detail.
   - The camera head then gives them a normal field of view (focal ratio 0.55 against COLMAP; against the true
     focal length about 0.7, because COLMAP's 2× focal is itself about 30% too long, §10).
3. **The released DA3 already reads real 2× zoom fairly well.**
   - Its focal ratio for the 2× photos is 0.94, against 1.08 for the 1× ones. It sees about 1.74× of the 2× zoom;
     on the synthetic benchmark zoom it saw 1.08×.
   - *Correction 2026-11-30:* the 2× focal ratios are against COLMAP, which makes the 2× focal length about 30% too
     long. Against the measured zoom, Base sees about 2.4×, not 1.74×. The conclusion "not under-read" holds, even
     more strongly (§12 "EXIF focal lengths").
   - D1 had to correct a depth scale of only about 1.1 (benchmark: zoom^0.92 ≈ 1.9).
   - Likely reason: the synthetic zoom (crop + upsampling) is blurry, while the iPhone 2× is a sharp sensor crop.
   - Confound: DA3-Base here, DA3-Small on the benchmark. The next demo run includes DA3-Small.
4. **D1 is neutral in the numbers here:** 2× reprojection 9.44 → 9.25, overall 5.16 → 5.26. Its effect on the
   geometry is judged visually in Blender (`detail` vs `lens`).
5. **Consequence:** on real photos the problem P1 fixes is mainly the wide-angle side. This motivates the exploratory
   `lens_up` arm (§10), which needs confirmation on a fresh photo set.
6. **Sky in the exports (visual only).**
   - DA3-Small and DA3-Base have no sky head. In the 0.5× photos they put the cloudy sky at about the subject's depth
     (1.03 × the median depth).
   - P1 processes these photos at 864 px. DA3 then becomes confident on the clouds: the share of sky pixels that
     passes the 40th-percentile confidence filter rises from 2% to 27%. The result is sky shards around the fountain
     in Blender.
   - At the 50th percentile the 0.5× sky drops to 0% while 69% of the scene stays (60th: 41%), so the demo now uses
     `--conf-percentile 50` for every arm.
   - This affects the exported points and mesh only; cameras and every metric above are unchanged.
   - For comparison, the no-zoom statue run with DA3-Large and COLMAP cameras kept 7% of the sky, at 3.75 × the
     median depth (far behind the subject).

### Photo demo, three models (2026-11-29, same 46 fountain photos, `--conf-percentile 50`, COLMAP 46 / 46)

DA3-Base reproduced the earlier run (same numbers to ±0.2), so the pipeline is deterministic enough to compare.
`orient` = `released` for every model (one orientation and one size); `detail` has the cameras of `lens`.

**Against COLMAP:**

| Model | Arm | AUC@3 | AUC@30 | camera-centre error | 14 mm | 24 mm | 48 mm | focal ratio 14 / 24 / 48 mm |
|---|---|---|---|---|---|---|---|---|
| Small | released | 4.9 | **62.4** | **0.115** | 0.190 | **0.079** | 0.272 | 1.45 / 1.15 / 0.88 |
| | lens | 2.6 | 57.4 | 0.160 | **0.175** | 0.157 | **0.246** | 1.44 / 1.11 / 0.57 |
| | lens_up | 0.1 | 25.9 | 0.286 | 0.291 | 0.271 | 0.487 | 1.45 / 1.17 / 0.87 |
| Base | released | 3.0 | 44.3 | 0.178 | 0.343 | 0.172 | 0.295 | 1.26 / 1.09 / 0.94 |
| | lens | 4.8 | 55.3 | **0.112** | **0.125** | **0.108** | 0.368 | 1.22 / 1.06 / 0.55 |
| | lens_up | **6.0** | **56.3** | 0.124 | 0.150 | 0.121 | **0.264** | 1.20 / 1.06 / 0.91 |
| Large | released | 0.6 | 80.9 | 0.016 | 0.031 | 0.015 | 0.031 | 1.04 / 1.05 / 1.01 |
| | lens | **39.4** | **91.9** | **0.012** | 0.049 | **0.009** | 0.038 | 1.25 / 1.00 / 0.52 |
| | lens_up | 27.5 | 90.0 | 0.021 | **0.028** | 0.019 | **0.027** | 1.22 / 1.00 / 0.97 |

**Reprojection disagreement** (median %, all / 14 / 24 / 48 mm):

| Model | released | lens | detail | lens_up |
|---|---|---|---|---|
| Small | **4.51** / 8.21 / 4.13 / 6.75 | 5.26 / 9.67 / 4.87 / 7.76 | 5.54 | 5.26 / 8.82 / 4.63 / 8.00 |
| Base | 5.51 / 9.24 / 5.66 / 7.39 | **5.16** / 9.22 / 5.18 / 9.44 | 5.26 | 5.60 / 9.07 / 5.34 / 7.75 |
| Large | **2.50** / 4.95 / 2.78 / 3.29 | 2.83 / 8.40 / 2.31 / 6.80 | 3.10 | 2.65 / 7.49 / 2.31 / 3.16 |

**D1 scale `a`** (median of the six 2× photos): Small 0.93, Base 1.11, Large 0.92.

**What it means** (one scene; AUC@3 is fragile here, because adjacent cameras on the arc make translation directions
very sensitive: Large's AUC@3 jumps from 0.6 to 39.4 while its median camera error only goes from 0.016 to 0.012)
1. **Real lenses are far easier for DA3 than synthetic zoom, and larger models read them better.**
   - Zoom the released camera head perceives (its focal ratio relative to the 1× photos):
     - real 2×: Small 1.53×, Base 1.72×, Large 1.92×. *Corrected 2026-11-30, COLMAP's 2× focal being about 30% too
       long: about 2.1×, 2.4× and 2.5×;*
     - real 0.58×: Small 0.74×, Base 0.67×, Large 0.58× (unaffected);
     - synthetic 2× on the benchmark: Small **1.08×**.
   - Same model (Small), real vs synthetic: the confound of the first demo run is resolved. The blurry crop-and-upsample
     zoom of the benchmark overstates the problem.
   - The D1 scales (0.92–1.11) show no "zoom = moving closer" effect on real 2× photos.
2. **P1 on real photos depends on the model.**
   - Base: clearly better (AUC@30 +11.0, camera error −37%).
   - Large: already lens-consistent as released (camera error 1.6% of the scene radius, focal right for every lens).
     P1 raises pose AUC through the 1× cameras, but its 0.5× / 2× cameras, focal lengths (1.25 / 0.52) and depth
     consistency get worse.
   - Small: worse (AUC@30 −5.0, camera error +39%).
   - No claim that P1 improves real mixed-lens photo sets in general.
3. **`lens_up` is dropped.** On the set it was designed on it does not meet U3 for any model, and DA3-Small's
   reconstruction collapses with it (AUC@30 25.9: the arc folds). No fresh-set confirmation is needed.
4. **D1 adds nothing measurable on real photos:** reprojection is worse than `lens` for all three models (+0.1 to
   +0.3 points). Only a visual difference in Blender could still argue for it.
   - **Visual check, DA3-Large in Blender (user, 2026-11-29): `released` is clearly better than `detail`.** `detail`
     shows a doubled, ghosted statue top and shards around the basin.
   - Likely cause: the lens / detail arms unproject with the camera head's focal lengths. At equal angular resolution
     every photo looks like a normal-FOV photo, so the head gives the 2× photos about 30% too short a focal length
     (0.52 against COLMAP, about 0.7 against the true value, §10)
     and the 0.5× photos 25% too much (1.25). The six 2× close-ups of the statue are then spread over about 1.4× their
     true angle.
   - Released Large has the right focal length for every lens (1.01–1.05). Its GT-free reprojection disagreement
     agrees with the eye: 2.50% vs 2.83% (`lens`) and 3.10% (`detail`); 0.5×: 4.95% vs 8.40%, 2×: 3.29% vs 6.80%.
     The camera-centre error, which does not see focal lengths, had favoured `lens`.
5. **Sky:** with the 50th-percentile filter, 0% of the 0.5× sky remains for every model and arm (2×: 7–14%, 1×: 3–6%),
   and 48–85% of the scene stays.

### EXIF focal lengths (`lens_k` / `detail_k`) and the end of the real-photo test (2026-11-30, three models)

Same 46 fountain photos, `--conf-percentile 50`, 78 unit tests passed, COLMAP 46 / 46. `lens_k` / `detail_k` have the
depth and camera poses of `lens` / `detail`; only the focal lengths follow EXIF. One scale s comes from DA3's own 1×
focal: Small 1.112, Base 1.046, Large 0.999.

**Reprojection disagreement** (GT-free, median %; all / 14 / 24 / 48 mm):

| Model | released | lens (head focal) | lens_k (EXIF focal) | detail | detail_k |
|---|---|---|---|---|---|
| Small | **4.51** / 8.21 / **4.13** / **6.75** | 5.26 / 9.67 / 4.87 / 7.76 | 4.78 / **7.09** / 4.86 / 7.09 | 5.54 | 5.02 |
| Base | 5.51 / 9.24 / 5.66 / **7.39** | 5.16 / 9.22 / 5.18 / 9.44 | **4.89** / **7.26** / **5.17** / 9.15 | 5.26 | 4.97 |
| Large | **2.50** / **4.95** / 2.78 / **3.29** | 2.83 / 8.40 / 2.31 / 6.80 | 2.74 / 6.03 / **2.35** / 5.44 | 3.10 | 2.97 |

**Focal ratio against COLMAP, 14 / 24 / 48 mm** (the 48 mm reference is about 30% too long, §10):
- `lens_k`: Small 1.10 / 1.11 / 0.82, Base 1.03 / 1.05 / 0.75, Large 1.02 / 0.99 / 0.75;
- `lens`: Small 1.44 / 1.11 / 0.57, Base 1.22 / 1.06 / 0.55, Large 1.25 / 1.00 / 0.52.

**Criteria (fixed in §10 before the run):**

| | Small | Base | Large |
|---|---|---|---|
| K1: `lens_k` < `lens` on the 0.5× and 2× photos | **PASS** (7.09 < 9.67; 7.09 < 7.76) | **PASS** (7.26 < 9.22; 9.15 < 9.44) | **PASS** (6.03 < 8.40; 5.44 < 6.80) |
| K2: best of `lens_k` / `detail_k` ≤ `released` overall | **FAIL** (4.78 > 4.51) | **PASS*** (4.89 ≤ 5.51) | **FAIL** (2.74 > 2.50) |
| K3: no ghosted statue top (Blender, Large) | – | – | visual check by the user |

\* **Not a real pass**, found in the Blender check (user, 2026-11-30):
- Base's `lens_k` is not better than `released`: it shows a duplicated basin.
- Cause: in every P1 arm of Base, photo IMG_4871 (1×) is placed so far off that its 3D overlaps no other photo.
  The reprojection metric only scores overlapping pixels, so it silently left that photo out. The 4.89 is the median
  of the other 45.
- `released` has no such photo. Counted as the failure it is, K2 fails for all three models.
- `lens_demo.py` now reports "photos without overlap" next to the median.

**What it means**
1. **The focal fix is right** (K1 on every model). With EXIF focal lengths, the 0.5× and 2× photos fit the rest of the
   reconstruction better. The head's own focal lengths were one cause of P1's real-photo problems.
2. **It is not enough** (K2). With the right focal lengths, P1 still produces a less self-consistent reconstruction
   than the released DA3 for Small and Large.
   - Small: its 1× and 2× photos fit worse.
   - Large: its 0.5× and 2× photos fit worse (its 1× photos fit better).
   - Base looked better in the median (4.89 vs 5.51), but its P1 arms lose one photo completely (IMG_4871, a ghost
     copy). The median leaves it out (footnote above).
   - In Blender, no model shows a visibly better reconstruction with P1.
   - P1's mixed-resolution pass can derail single photos: IMG_4871 here, and DA3-Small's whole arc with `lens_up`.
     This is a failure mode of the method on real photos, not only a missing gain.
3. **As decided before the run, enhancement #4 is closed on real photos:** P1 is not a general improvement there.
4. **D1 again adds nothing:** `detail_k` is less consistent than `lens_k` for every model (+0.08 to +0.24 points).
5. **Real lenses vs synthetic zoom, corrected** (§10):
   - the released camera head reads a true 2× as about 2.1× (Small), 2.4× (Base) and 2.5× (Large), so it never
     under-reads it; against 1.08× for the synthetic 2×;
   - the remaining real-lens error is the ultrawide under-read by Small and Base (0.74× / 0.67× for 0.58×). That is
     where P1 helped Base.

**Final reading of enhancement #4**
- On the benchmark's synthetic mixed-lens protocol, DA3 fails in a large, reproducible way. P1 fixes most of it when
  the zoom is known: +15 to +19 AUC@30, depth error halved, confirmed on 4 protocols. It is training-free and
  bit-identical when there is no zoom.
- On real iPhone lenses the failure barely exists for zoom. A weaker ultrawide error remains for the smaller models.
  P1 gives no visibly better reconstruction with any model, even with the correct focal lengths.
  - With Base it improves most camera positions but derails one photo into a ghost copy.
  - Its mixed-resolution pass can destabilise the multi-view solution.
- Reusable findings:
  - the multi-view zoom failure and its mechanism (patch footprint);
  - synthetic crop-and-upsample zoom strongly overstates it;
  - P1's equal angular resolution misleads the camera head's focal length;
  - COLMAP is a biased reference for telephoto photos.

## 13. Next step (under discussion, 2026-11-27): zoomed photos as *detail*, not noise

A photo zoomed z× has z² times more pixels per square degree over its part of the scene. The released DA3 turns that into
an error. P1 removes the error but throws the extra pixels away. The aim is to use them, so that zoomed photos add
detail where they look, while the rest of the reconstruction stays as P1 makes it.

**Constraints from the measurements**
- **C1:** a zoomed view gets the right pose and scale only at equal angular resolution, best on the full canvas (padded).
- **C2:** DA3's camera head cannot measure zoom (L4). An unlabeled variant needs another zoom estimate.
- **C3:** depth is mostly per view (F3), and pose conditioning does not move it (F2). A full-resolution pass of a zoomed
  photo will again come out "too close" (≈ zoom^0.92). It must be rescaled explicitly. That is easy, because the
  padded pass gives the same camera with an exact pixel correspondence.

**D1: labeled zoom (EXIF / known z). "Nested detail views", training-free, built from DA3's own parts**
1. *Geometry pass:* P1-padded on all photos gives every camera and a coarse depth.
2. *Detail pass:* each zoomed photo again at its native resolution, z× the base angular resolution. Optionally run it
   in DA3's **pose-conditioned mode** (paper Sec. 3.2, camera encoder E_c): pose from step 1, intrinsics K·z exact.
   This is DA3's own way to say "this view is zoomed z×". Whether the depth follows is a cheap check (C3 suggests it
   will not, so step 3 does the scaling).
3. *Exact alignment:* detail pixel (u, v) maps to padded pixel (u / z + offset) of the same camera. Fit scale and shift
   robustly on the overlap: DA3's own RANSAC least-squares alignment (paper Sec. 4.2, Eq. 8), with the coarse multi-view
   depth in the role of the sparse ground truth, starting from the canonical-camera guess depth × z (paper Sec. 4.4).
   Optionally keep the low frequencies from the coarse map and the high frequencies from the detail map.
4. *Fusion:* unproject the detail pixels with the step-1 camera and K·z. Inside the zoomed photo's footprint, they
   densify or replace the coarse points (confidence-weighted, multi-resolution).
- **Expected:** finer geometry where the zoomed photos look (statue, ornaments, windows). Identical output with no zoom.
- **Evaluation:**
  - *benchmark:* full DTU (1600 × 1200 originals with laser-scan ground truth). Its zoom crops hold real extra detail;
    7Scenes (640 × 480) does not. Measure local Chamfer accuracy and completeness inside the zoom footprints, against
    P1-padded alone and against the released DA3.
  - *photo demo:* the statue with 2–3× shots, compared side by side in Blender.
- **Novelty:** the merge step (aligning a high-resolution depth patch to a low-resolution base) is prior art: monocular
  tiling (BoostingMonocularDepth, PatchFusion, URGT), and HD-VGGT refines the same views at high resolution. Not found:
  real zoomed photos placed as nested views by a feed-forward multi-view model through their known zoom.
  Claim only this zoom-aware nesting, and cite the tiling work.

**D2: unlabeled zoom. Estimate z geometrically, then D1**
- *PnP with unknown focal length:* match the photo's features to the 3D points of the other views, then solve pose
  and focal length with P4Pf / PnPf + RANSAC (classical). z = f / f_ref.
- *Zoom hypothesis test with DA3 itself (exploratory):* try z ∈ {1, 1.5, 2, 3} as padded inputs, and keep the z whose
  reconstruction agrees best across views (the GT-free reprojection consistency we already have). Risk: DA3's "camera
  moved closer" explanation can also be self-consistent (zoom–dolly ambiguity), so the criterion may not separate the
  candidates.
- **Gate:** the L4 criterion again (zoom error ≤ 10%, pose-only, cheap).
- **Novelty:** PnPf is classical. Using it to label zoom for a feed-forward pipeline is engineering; claim only the
  combination with D1.

**D3: fine-tune the camera head to see zoom** (LoRA, self-distilled from the padded pass). Not recommended:
- the closest prior work (label-free zoom self-consistency, 2611.17903) already exists for monocular models;
- it is the slowest option;
- our only LoRA attempt (#3) failed its gate.

**Status 2026-11-27: steps 1 and 2 are implemented and were run** (results: §12 "Plan v2"). What was run (notebook
`10_lens`, part 3b):
- plan v2 pre-registered in `configs/lens_analysis_v2.yaml`:
  - Part A: V1 padded beats native, V2 padded beats canonical, V3 scale inside ±5%; protocols z1p5_f30, z3_f30,
    z2_f70;
  - Part B: D1a log-depth gradient error of the zoomed views goes down, D1b AbsRel at most +0.01, D1c same cameras;
    protocols z2_f30, z3_f30; only scenes whose originals hold real extra pixels.
- arm `nest_oracle`:
  - padded pass, then the released pass for the zoomed views' depth;
  - `fit_scale_shift` against the padded depth of the same camera;
  - export at res × zoom (capped at the original size).
- detail metric `detail_metrics`, computed at the GT resolution: scale-aligned AbsRel and log-depth gradient error.
- Not done yet: the pose-conditioned variant of the detail pass (step 2 above) and D2.

Proposed order, revised after v2 (each step gated cheaply):
1. ~~plan v2~~ done: P1 with the true zoom confirmed against the released DA3; padded vs unpadded undecided; D1 PASS
   at 2×.
2. ~~**Token-matched control for D1**~~ run 2026-11-30 (§12 "Plan v3"): C1 INCONCLUSIVE by the pre-registered rule,
   descriptively a tight null. D1's gain is token count; the real extra pixels explain at most 0.4% of it
   (DA3-Small, HiRoom, 2×).
   - Arm `nestlow_oracle`: `nest_oracle`, except the detail pass sees each zoomed view reduced to the padded
     resolution, then upscaled back. Same tokens, no extra pixels.
   - Pre-registered as v3, gates C1–C3. If nested beats this control on HiRoom (C1), the real pixels matter.
3. **The photo demo with real zoom** (statue or fountain: the same walk plus 2–3× iPhone shots, EXIF focal lengths).
   - This is where D1 has real detail, and where P1 is deployable as it stands.
   - Implemented 2026-11-29: `lens_demo.py` runs released / orient / lens / **detail** (P1 + D1), all with the same
     model, after an EXIF check (`--plan-only`); §8.
   - **Run 2026-11-29 (fountain, DA3-Base; §12 "Photo demo"):** P1 helps overall (AUC@30 +11, camera error −37%),
     through the ultrawide and 1× photos. It hurts the real 2× photos, which the released DA3 already reads fairly
     well. D1 is neutral in the numbers.
   - **Next:**
     - run the exploratory arm `lens_up` and DA3-Small on the same photos (one demo session);
     - shoot a fresh photo set (a building, at least 3 photos each at 0.5× and 2×) for the U1–U3 confirmation (§10);
     - `--focal-source da3` on real photos: the camera head reads real lenses better than synthetic zoom
       (2× focal ratio 0.94, 0.5× 1.26), so P1 without EXIF may work there.
   - **Closed 2026-11-30:** `lens_k` (EXIF focal lengths) passes K1 but fails K2 for Small and Large. P1 is not a
     general real-photo improvement (§10, §12 "EXIF focal lengths"); no further photo arms.
4. D2-PnPf (L4 criterion), only if unlabeled zoom is still wanted.
- Not recommended:
  - a "padded at ≤ 2×, unpadded above" rule: tuned on these results, so it would need new data to be claimed;
  - D1 on full DTU: the harness has no DTU depth ground truth, so it needs a new loader and laser-scan scoring.
