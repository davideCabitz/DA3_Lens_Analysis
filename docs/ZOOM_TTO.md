# Enhancement #9: zoom_tto, per-scene test-time optimisation of the zoomed detail

Status 2026-12-10: **gate T0 FAIL -> #9 CLOSED** (§10; pre-registered stop). Fourth attempt of the four-attempt roadmap (#6 poisson_zoom ->
#7 zoom_residual -> #8 ray_lora -> **#9 zoom_tto**, strictly in order: no #9 run before #8 is decided). Constants:
`configs/zoom_tto_analysis.yaml` (draft; frozen in §11 before any #9 run). Notebook `18_zoom_tto`. Setting tag of every
number: **[official + test-time optimisation]** (released DA3-Small, no training; a per-scene optimisation).

## 1. Why (measured starting point)

| Finding | Source |
|---|---|
| The frozen network gives no extra detail on a zoomed view's own pixels: 1.005 [0.958, 1.063] | #5 Z1 diagnostic |
| A seam-free transfer of that pass: Poisson / level 1 0.968 [0.941, 0.995], real / virtual 1.003 (tokens, not pixels) | #6 P0, POISSON_ZOOM.md §12 |
| #7 / #8 ask whether a *trained* reader extracts the pixels (pending) | ZOOM_RESIDUAL.md, RAY_LORA.md |

#9 does not ask the network at all. The zoomed photo's real pixels, warped into the scene's other photos through the
frame's depth, say directly where that depth is wrong (multi-view photo-consistency). If the extra pixels carry
geometric information, a per-scene fit of a small depth residual to them must beat the same fit on a virtual zoom view.

## 2. Hypotheses

* **H_photo**: the real zoom pixels constrain the depth better than the frame's own pixels: Real < Virtual < level 1.
* **H_tok-free null**: no network tokens are involved, so Real ≈ Virtual means the extra pixels add no usable
  photo-consistency signal at this resolution (neighbours at 1008 px are the limit).
* **H_none**: the residual does not beat level 1: Real ≈ Virtual ≈ level 1.

Expectation stated before any run: H_none or the null are as likely as H_photo (the neighbours' resolution bounds what
a finer zoom view can match).

## 3. Method (`src/da3/enhancements/zoom_tto/`)

On #5's "+zoom" protocol, level 1 = the released pass over frames + zoomed photos (no level 2, `_Level1Spec`). For each
zoomed photo:

1. **Geometry** (exact, known intrinsics; `*_gtcam` arms: GT cameras, as #6's gate): the zoom view's map to its source
   frame `z2f` from the frame's GT K and the telephoto's rotation (the plan's affine maps); the zoom view's rays in the
   frame camera; initial depth `d_init` = level 1 of the frame sampled on the zoom grid (X = D · ray, no zoom pose).
2. **Neighbours**: the scene's other frames at 1008 px (their full-resolution photos, intrinsics from K_full), the top 4
   by visibility (> 5% of the zoom view's points project inside). Shared by both arms.
3. **Residual**: δ on a coarse grid (zoom grid / 4), bilinearly upsampled, δ = δ_max · tanh(c) · taper, δ_max = 0.1,
   taper = raised cosine over 32 px with the outer ring **exactly 0** (no seam where the zoom view ends: #5's loss).
   Depth = d_init · exp(δ).
4. **Cost** (`tto.optimize`): per pixel the minimum over neighbours of a soft census distance (radius 3, ε 0.02) +
   0.5 × the cosine distance of early DINOv2 features (patch + position embedding + first 2 blocks, `features.py`),
   plus a TV term (0.05) on δ. Adam, 60 iterations, lr 0.05. Optional per-neighbour SE(3) refinement (`pose_refine`:
   automatic, on with level-1 cameras, off with GT cameras).
5. **Transfer**: `zoom_residual.model.apply_delta` multiplies the frame's depth by exp(δ) only where the zoom view sees
   it; bit-identical elsewhere and when there is no zoomed photo (tested).

**Virtual control** (`zt_gtcam_virtual`): the zoom view rendered (bicubic) from the frame's level-1 image at the same
field of view and size: same tokens, same neighbours, same d_init; only the zoom pixels differ.

The meta file keeps `zt_src`, `zt_frame_to_zoom`, `zt_delta` (padded), `zt_delta_hw`, `zt_info` (cost before / after,
coverage, |δ|), `zt_spec`; `scripts/zoom_views_eval.py views` recomputes the exported depth from them at GT resolution.

## 4. Metrics

#5's per-(region, frame) metrics at GT resolution in the plans' footprints (`region_frame_metrics`): **grad** = log-depth
gradient error (roi_fine), **abs_rel**. Pairs: those whose frame is a zoomed photo's source (where #9 acts; pairs:
`own`). Per pair `level1` (the run's own level-1 depth) and `residual` (the exported depth); both runs' level 1 must be
identical (checked by `analyse`).

## 5. Arms

`zt` / `zt_virtual` (level-1 cameras, pose refinement on) and `zt_gtcam` / `zt_gtcam_virtual` (GT cameras; the gate).
`eval_bench.py --zoom-tto "arm=zt_gtcam,plan=plan_hiroom.json"`.

## 6. Gate T0 (ETH3D + HiRoom, DA3-Small; anything but PASS stops #9)

Scene-cluster bootstrap (4000, stratified by dataset, paired):

* **T0a**: real / level 1, grad, ratio CI upper bound ≤ 0.95.
* **T0b**: real / virtual, grad, ratio CI upper bound < 1.0.
* **T0c**: real < virtual < level 1 (point estimates of grad).
* **T0d**: real − level 1, abs_rel, CI upper bound ≤ +0.005 (non-inferior).
* **PASS iff a, b, d PASS and c holds**; FAIL if any of a, b, d FAILs or c fails; else INCONCLUSIVE.

## 7. Novelty check

Test-time photometric refinement of predicted depth is published (Consistent Video Depth Estimation, Luo et al.
SIGGRAPH 2020; Robust CVD, Kopf et al. CVPR 2021; classic census-cost multi-view stereo). What #9 can claim, if T0
passes: on a multi-view benchmark with mixed focal lengths, the real zoomed pixels give a residual a token-matched
virtual zoom view cannot. If it fails, the claim is the measured null with that control, closing the roadmap.

## 8. Risks and limits

* **Neighbour resolution**: the neighbours are seen at 1008 px; detail finer than their pixels cannot be matched.
* **Lambertian / texture**: census + early features fail on textureless or specular regions (HiRoom walls); the TV
  term and δ_max bound the damage, T0d tests it.
* **Occlusions**: the minimum over neighbours is a simple occlusion handling; no explicit visibility reasoning.
* **Runtime**: 60 iterations per zoomed photo on a T4; measured in the smoke test.

## 9. Code map and Kaggle recipe

* `src/da3/enhancements/zoom_tto/`: `tto.py` (`TTOConfig`, census, projection, `optimize`), `features.py` (early DINOv2
  features), `spec.py` (`ZoomTTOSpec`), `adapter.py` (`ZoomTTOAPI(ZoomNestAPI)`, `zoom_rays`).
* `scripts/zoom_views_eval.py` (views `--prefix zt|zr` / analyse with a config's `gate:` block; shared with #7's R1),
  `scripts/eval_bench.py --zoom-tto SPEC`, `src/da3/zoomtrain/gates.py`; `tests/test_zoom_tto.py` (10 tests, CPU).
* Notebook `18_zoom_tto`: 2× T4, Internet on, ~25 GB of `/tmp` for ETH3D; optional `ZN_FROM` (#5's plans). First
  `SMOKE_TEST = True` (first scene of each dataset; the draft config is accepted only then). Then freeze the config
  (§11), set `FROZEN_SHA`, `SMOKE_TEST = False`, Run All; resume with `RESUME_FROM`.

## 10. Results (gate T0, 2026-12-10) [official + test-time optimisation], DA3-Small, ETH3D + HiRoom

Notebook 18 (NB_VERSION 2026-12-10b, frozen config 7060a515a7c5), #5's protocol-v2 plans regenerated (seeded;
`REGENERATED_*.txt`), 41 scenes (ETH3D 11 + HiRoom 30), pairs whose frame is a zoomed photo's source. Level 1 identical
in the real and the virtual run (max |diff| 0).

| Gate | Estimate [95% CI] (n = 41 scenes) | Rule | Decision |
|---|---|---|---|
| T0a real / level 1, grad ratio | 1.814 [1.592, 2.112] | ≤ 0.95 | **FAIL** |
| T0b real / virtual, grad ratio | 0.987 [0.982, 0.992] | < 1 | PASS |
| T0c real < virtual < level 1 | real 0.00306, virtual 0.00310, level 1 0.00169 | order | does not hold |
| T0d real − level 1, AbsRel | +0.0034 [+0.0024, +0.0046] | ≤ +0.005 | PASS |

**T0 = FAIL -> #9 CLOSED.** The per-scene photometric fit almost doubles the fine-structure error where it acts
(ETH3D 0.00061 -> 0.00134, HiRoom 0.00208 -> 0.00369) and slightly worsens AbsRel: the census / feature cost at the
neighbours' resolution (1008 px) adds high-frequency error that the TV term and δ_max = 0.1 do not stop. The real
zoom pixels are again a little better than the virtual ones (1.3%, CI excludes 1), as in #8: the extra pixels carry a
small signal, but this method turns it into more error, not less. Records: `experiments/results/zoom_tto/`,
`reports/figures/zoom_tto/t0_da3-small/` (summary, analysis, views, plans, logs).

## 11. Freeze and deviations log

* 2026-12-09: draft written with the code.
* 2026-12-10: **frozen**, SHA-256 `7060a515a7c51c138dfaa5f1c573984cb3696d6c9fa67d2878d6109df7694796` (LF), before any #9 run. **Deviation from the roadmap order** (decided
  by the user): gate T0 runs in parallel with #7's R0 and #8's RL0 (separate Kaggle accounts). T0 compares only with
  level 1 and the virtual control, never with #7 / #8, so its decision does not depend on theirs. No smoke test before
  the freeze (the GPU path of the optimisation is untested; a crash is fixed in code, not in this config, and logged).
