# Slide guide: enhancement #4, lens-consistent DA3

Outline for a short presentation (8 main slides + backups, about 10–12 minutes) of our enhancement attempt on Depth
Anything 3. Every number below comes from [enhancement_4_lens.md](enhancement_4_lens.md) and
[docs/LENS.md](../docs/LENS.md); the section given with each slide is where to check it.

**The story in one sentence:** DA3 mistakes zoom for "moving closer", which breaks 3D reconstructions from photos taken
with different lenses. We showed this on the benchmark and fixed most of it there. On real iPhone photos the problem
turned out to be much smaller, and our fix did not help.

**Setting tags** (put them on every number on the slides):
- **[official]**: released DA3 weights run by us, network unchanged.
- **benchmark**: our mixed-lens version of the paper's Sec. 6 protocol, synthetic zoom, DA3-Small.
- **photos**: 46 real iPhone photos of one fountain, DA3-Small / Base / Large; COLMAP as pseudo ground truth.

---

## Slide 1: Title

- **Title:** "Does DA3 understand zoom? Lens-consistent multi-view reconstruction"
- **Subtitle:** Enhancement #4 of our DA3 reproduction project, training-free, on the released weights.
- **One-line takeaway on the slide:** "A real failure on the benchmark, fixed there; on real phone lenses it barely
  exists."

## Slide 2: Context, DA3 and why lenses matter

- **Message:** DA3 rebuilds a scene from any set of photos. Modern phones take those photos with 3–4 different lenses.
- **On the slide:**
  - DA3 (Sec. 3): one plain ViT (DINOv2) predicts per-view depth + ray maps and cameras, from any number of views.
  - Every photo is resized to 504 px and cut into fixed 14 × 14 px patches.
  - Phones mix lenses in one walk: 0.5× ultrawide, 1×, 2×, 3×/5×. Users zoom on details.
- **Figure:** one photo pair from the fountain set, 1× and 2× of the same spot (`C:\Users\alfon\Desktop\Statua_Con_Zoom`,
  e.g. IMG_4874 and IMG_4875).
- **Say:** the question is whether DA3 still produces one consistent 3D scene when the photos come from different
  lenses.

## Slide 3: The problem we suspected

- **Message:** a 2× photo shows each object twice as large per patch. DA3 may read this as "the camera is closer"
  instead of "the lens is longer".
- **On the slide:**
  - Hypothesis: DA3 judges distance partly from how large things look in patch units.
  - Where it came from: our enhancement #2 measured that DA3's depth scale follows the patch footprint
    ([enhancement_2_foveated.md](enhancement_2_foveated.md) §4.7).
  - Expected symptoms in a mixed-lens set: zoomed photos get too-small depths, and their cameras slide along the
    viewing axis, so the reconstruction tears apart.
- **Figure:** a simple diagram. The same statue seen at 1× and 2× from one position, with the patch grid drawn on
  both: "same distance, twice the size per patch".
- **Say:** this would matter in practice, because every phone photo set mixes lenses.

## Slide 4: Why we think it is a problem in DA3 (evidence)

- **Message:** on the benchmark, the effect is large, regular and measurable.
- **How we measured** (LENS.md §5):
  - We took the paper's own benchmark harness (HiRoom, 7Scenes, DTU-64; 50 scenes; up to 100 views each).
  - We zoomed 30% of the views (centred crop, resized back) and kept the ground truth exact.
  - Gates were pre-registered before any run. With no zoom, our code is bit-identical to the released DA3.
- **Results [official, benchmark, DA3-Small]:**

  | | no zoom (ceiling) | 30% of views zoomed 2× |
  |---|---|---|
  | pose AUC@30 (all pairs) | 79.8 | **48.9** |
  | camera translation, zoomed vs normal pairs (AUC@30) | 81.0 | **19.3** |
  | depth scale, zoomed / normal views | 1.00 | **1.89** |
  | scene depth error (AbsRel) | 0.062 | 0.191 |

  - The depth-scale error follows zoom^0.92 at all three zooms: 1.45 at 1.5×, 1.89 at 2×, 2.74 at 3×.
  - DA3's camera head barely sees the zoom: it reads a 2× zoom as about 1.08×.
- **Figure:** `lens_da3-small.png` (left panel: depth-scale ratio per arm; right panel: AUC). Source:
  `C:\Users\alfon\Downloads\lens_results\lens\lens_da3-small.png`; copy it to `reports/figures/lens/`.
- **Say:**
  - The monocular version of this effect ("zoom read as moving closer") was published two weeks before our run
    (arXiv 2611.17903, cite it).
  - What is ours: the effect inside a multi-view reconstruction, where it moves camera poses and breaks consistency
    across views.

## Slide 5: What we tried, P1 "equal angular resolution"

- **Message:** if the patch footprint is the problem, give every photo the same angular size per patch.
- **How** (LENS.md §4):
  - Each photo is processed at its own resolution, r_i = 504 · κ_ref / κ_i, so that all photos have the same pixels
    per degree. κ = focal length / image size, from the known zoom or EXIF.
  - Example: a 2× photo goes in at 252 px, a 0.5× photo at about 864 px.
  - It runs in **one pass** with mixed resolutions (the routing we built in enhancement #2) and keeps each photo's
    native aspect ratio. It is training-free.
  - It is a no-op when all photos share one lens (bit-identical, checked on GPU).
- **Variants tested:**
  - *padded*: the same angular resolution, pasted on the full canvas;
  - *self-estimated*: zoom read from DA3's own camera head instead of the true value;
  - **D1 "nested detail"**: also use the zoomed photos' extra pixels, aligned with the paper's own robust
    scale/shift fit (Sec. 4.2, Eq. 8).
- **Figure:** diagram of three photos (0.5×, 1×, 2×), each resized to a different size so that the patch grid covers
  the same angle.

## Slide 6: Results on the benchmark

- **Message:** when the zoom is known, P1 fixes most of the failure, and the gain is confirmed on 4 protocols.
- **Table [official, benchmark, DA3-Small, 50 scenes, 95% CIs]** (enhancement_4_lens.md §4.1, §4.5):

  | | AUC@30 | depth scale (zoomed / normal) | scene AbsRel |
  |---|---|---|---|
  | released DA3 on the zoomed set | 48.9 | 1.89 | 0.191 |
  | P1, true zoom | 64.8 (+16.0 [14.7, 17.2]) | 1.17 | 0.090 |
  | P1 padded, true zoom | 68.1 (+19.3 [16.4, 21.8]) | 1.04 | 0.078 |
  | P1, zoom estimated by DA3 | 49.1 (+0.2) | 1.89 | 0.191 |
  | ceiling (no zoom) | 79.8 | 1.00 | 0.062 |

- **Confirmation (plan v2, pre-registered):** +14.7 to +18.3 AUC@30 at 1.5×, 3× and 70% zoomed views (V1 PASS ×3).
- **D1:** at 2× the fine-structure error of the zoomed views drops by 52%, with the cameras unchanged.
- **Honest limits:**
  - the gain needs the true zoom; DA3 cannot estimate it itself;
  - "padded vs plain" is undecided;
  - at 3× a few scenes break.
- **Figure:** `lens_da3-small_v2.png` (scale ratio and AUC for all four protocols, including D1). Source:
  `C:\Users\alfon\Downloads\lens_results_v2\lens\v2\lens_da3-small_v2.png`.

## Slide 7: Reality check on real photos

- **Message:** on real iPhone lenses DA3 is not fooled by zoom, and P1 does not improve the reconstruction.
- **Setup:**
  - 46 photos of a fountain in Trento, iPhone 16 Pro: 34 at 1×, 6 at 2×, 6 at 0.5×.
  - COLMAP registered all 46 and serves as pseudo ground truth.
  - DA3-Small, Base and Large; every arm uses the same model.
- **What we found:**
  1. DA3 reads a real 2× photo as about 2.1× (Small), 2.4× (Base) and 2.5× (Large). On the synthetic zoom it read
     1.08×.
     - The blurry crop-and-upsample zoom of the benchmark overstates the problem.
     - The remaining real error is on the ultrawide side, for the smaller models.
  2. P1 gives no visibly better reconstruction with any model, even after fixing a second issue we found: at equal
     angular resolution DA3's camera head gets the focal length wrong. With EXIF focal lengths the 0.5× / 2× photos
     fit better (K1 PASS), but the result stays less consistent than the original DA3 (K2 FAIL).
  3. DA3-Base looked better in the numbers, but P1 misplaces one photo (a ghost copy of the basin), which the metric
     silently skipped. The released DA3-Large was already the best reconstruction.
- **Figures:**
  - Blender renders, released vs P1 for DA3-Base: your screenshots, with the duplicated basin in the P1 render;
  - camera layout against COLMAP:
    `C:\Users\alfon\Downloads\lens_results_v5_finale_forse\lens\demo\da3-base\compare\cameras_topdown.png`.
- **Say:** we fixed the decision rules before each run, so this negative result was decided by the data, not by
  us.

## Slide 8: What we learned and what is next

- **Takeaways:**
  1. DA3 does have a multi-view lens failure under synthetic zoom, with a clear mechanism (patch footprint). P1 fixes
     most of it when the zoom is known: +15 to +19 AUC@30.
  2. Synthetic crop-and-upsample zoom strongly overstates the problem. Real phone lenses are read almost correctly,
     especially by larger models.
  3. Equal angular resolution misleads DA3's focal-length estimate. A fix has to keep the camera head's input
     natural.
  4. Evaluation lessons:
     - COLMAP overestimated the 2× focal length by about 30%; we checked it against EXIF with feature matching;
     - median scores can hide a single misplaced photo.
- **Status:** enhancement #4 is a documented attempt: a benchmark fix with a negative real-photo result.
- **Next:**
  - evaluate on real multi-lens data rather than synthetic zoom;
  - target the ultrawide side;
  - finish the baseline reproduction against the paper's Tab. 2 / Tab. 3.

---

## Backup slides (use only if asked)

- **B1, How we got to #4:** enhancements #1–#3 (Self-Audit, Foveated DA3, LoRA) failed their pre-registered gates. #4
  was built on a measured finding of #2. Rule: start from a measured weakness, gate it cheaply, be a no-op elsewhere.
- **B2, Gates overview** (LENS.md §6, §12):
  - v1: L1 PASS, L2 FAIL, L3 PASS but negligible, L4 FAIL;
  - v2: V1 PASS ×3, V2 INCONCLUSIVE ×3, V3 PASS / INCONCLUSIVE / FAIL, D1 PASS at 2× (overall n.a.);
  - photos: K1 PASS ×3, K2 FAIL ×3.
- **B3, The COLMAP check:** feature matching between same-spot 2× and 0.5× photos measured 3.39–3.61× magnification
  in 5 of 6 pairs, against 3.43× from EXIF. So EXIF is right, and COLMAP's 2× focal length is about 30% too long.
- **B4, Sky:** DA3-Small and Base have no sky head, so cloudy sky got a finite depth. A 50th-percentile confidence
  filter removes it; this affects the exports only.

## What not to claim

- Not "P1 improves real photo reconstructions". It does not, for any of the three models.
- Not "we discovered that DA3 confuses zoom with distance". The monocular effect is published (arXiv 2611.17903).
  Ours is the multi-view effect, the protocol, and the fix on the benchmark.
- Not "DA3 cannot handle zoom". On real lenses it mostly can.
- Benchmark numbers use the **true** zoom and **DA3-Small** only. The photo results come from **one scene**.

## Likely questions

- **"Why not just give DA3 the EXIF?"** We did. It fixes the focal length (K1), but the reconstruction is still not
  better than the original (K2).
- **"Why synthetic zoom on the benchmark?"** It keeps the ground truth exact. Our photo test shows that this is also
  why the benchmark overstates the problem.
- **"Is the negative result useful?"** Yes:
  - it tells others not to evaluate lens robustness with crop-and-upsample zoom;
  - it shows a trap of resolution-based fixes (the camera head's focal length);
  - it documents two evaluation pitfalls.
- **"How much compute?"** Everything ran on Kaggle (2× T4). The full benchmark took about 4 h; each photo-demo model
  about 15 min.
