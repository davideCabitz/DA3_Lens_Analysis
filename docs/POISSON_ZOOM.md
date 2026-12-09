# Enhancement #6: poisson_zoom, gradient-domain transfer of the zoomed detail

Status 2026-12-09: **plan frozen, gate P0 implemented, not run.** Training-free, released weights (setting
**[official]**), DA3-Small first. Constants: `configs/poisson_zoom_analysis.yaml`, frozen 2026-12-09 (SHA-256 in §11).
Notebook `15_poisson_zoom`. Code: `src/da3/enhancements/poisson_zoom/`, `scripts/poisson_zoom_eval.py`,
`tests/test_poisson_zoom.py`.

This is the first of four planned attempts (#6 poisson_zoom, #7 zoom_residual, #8 ray_lora, #9 zoom_tto), run strictly
in order, one change at a time. #7 starts only after #6 is decided.

## 1. Why: the measured starting point

#5 (ZoomNest, `docs/ZOOMNEST.md` §14) ran DA3 a second time on the regions the photographer zoomed on (level 2), at
one angular resolution, and replaced each frame's depth there by the nested level-2 depth. Gate Z1 (DA3-Small, GT
level-1 cameras) **failed**: ROI fine-structure error `zoomnest_gtcam` / `released` = **1.181 [1.107, 1.272]**.
The post-hoc diagnostic (`reports/figures/zoomnest/z1_da3-small/diagnostic.md`) split the loss:

| What | Measured | Reading for #6 |
|---|---|---|
| border (blend band / level 1 next to level 2) | 6.3% of gradient pairs, **60%** of the extra error, 3.3× level 1's error | a depth *step* where the levels meet: absolute level-2 depth ≠ level-1 depth |
| inside one level-2 view | 59% of the pairs, 27% of the extra error (+14%) | the level-2 gradients themselves are not better |
| seams between two level-2 views | 0.1% of the pairs, 13% of the extra error | different views, different offsets |
| **level-2 view on its own pixels vs level 1 along the same rays** | **1.005 [0.958, 1.063]**; better in 391 / 1258 views | **the second pass carries no extra detail** |
| DA3's level-2 focal (block nesting) | 0.78× true on HiRoom (0.995 on ETH3D) | the level-2 camera should not be used to place its depth |

The first three rows say the border and the seams were most of the *loss*. A transfer that uses only level-2
*differences*, with level 1 fixed on the boundary, removes the step by construction. The fourth row says what such a
transfer can *gain* at best: the level-2 gradients are on average as good as level 1's, so a perfect gradient transfer
lands near 1.0. The CI's lower bound (0.958) is above the 0.95 that P0a asks.

## 2. Hypotheses

- **H_border (the mission's):** #5 failed mainly because pasting the level-2 absolute depth created border
  discontinuities. Transferring only ∇D_zoom with level 1 fixed on ∂Ω removes them and keeps the level-2 relief, so
  the frames gain fine structure.
- **H_bound (from #5's diagnostic, the competing prediction):** the border explains why #5 was *worse* than released,
  not why it was not better. With no extra detail in the level-2 pass, the Poisson transfer returns to about level 1
  (ratio ≈ 1.0, between 0.96 and 1.06), and P0 FAILS or is INCONCLUSIVE.

P0 separates them: H_border predicts P0a PASS (≥ 5% less error, with confidence), H_bound predicts a ratio near 1.0.
**Our expectation, stated before the run: H_bound.** P0 is still worth its ~2 GPU hours: it turns "it was only the
border" into a number, and it is the cheapest of the four attempts.

## 3. Method (training-free)

Levels 1 and 2 are #5's frozen method, unchanged: released pass on frames + zoomed photos (level 1), ROI from the
zoomed frustum, level-2 virtual zoom views at one angular resolution from the full-resolution photos, block / per-view
nesting (`configs/zoomnest_analysis.yaml`, method block). What #6 replaces is #5's step 5b (`fusion.frame_depth`):

1. **Fine grid.** For each frame with its own nested level-2 views: its export pixels whose level-1 point lies in an
   ROI, plus one pixel around them, refined by u = min(round(f_level2 / f_frame), 4) (ETH3D 5×: 4; 2×: 2), at most
   1.5 M pixels. The level-2 sampling is not thrown away by fusing on the 504-px grid.
2. **D_wide** = level 1 bilinear on the fine grid. **D_zoom** = the nested level-2 depth read along the frame's rays
   through the views' **exact virtual cameras** (`cameras: exact`; DA3's own level-2 focal is not used), each pixel
   from the first view of its ROI that sees it (#5's rule).
3. **Ω** = fine pixels with D_wide and D_zoom, minus the grid's outer ring.
4. **Guidance** on each 4-neighbour edge: the D_zoom difference if both ends are in Ω, come from the same level-2 view,
   and the jump is ≤ τ = 5% of the depth (per fine pixel); otherwise the D_wide difference (occlusion edges, seams,
   the boundary).
5. **Screened Poisson solve:**
   min_D Σ_edges (D_q − D_p − g_pq)² + λ Σ_{p∈Ω} (D_p − D_wide,p)², with D = D_wide fixed outside Ω (the discrete
   Dirichlet condition D|∂Ω = D_wide|∂Ω). λ = 0.01 primary; 0 and 0.1 descriptive. Sparse direct solve up to 300 k
   unknowns, else Jacobi-preconditioned CG (relative tolerance 1e-10).
6. **Output:** the residual r = D − D_wide (0 outside Ω). The frame's depth at any point is level 1 there + bilinear r:
   bit-identical to level 1 wherever r = 0. On the export grid, r is averaged per export pixel.

**Why the absolute level-2 depth and focal cannot hurt:** only differences enter (a constant offset cancels exactly;
a scale error of the nested depth scales the transferred relief but cannot create a step at ∂Ω). Cameras are level 1's,
so pose metrics are exactly those of the base arm (no pose regression by construction).

## 4. Arms

| Arm | Level 1 cameras | Level-2 pixels | Role |
|---|---|---|---|
| `pz_gtcam` | GT (#5's `zoomnest_gtcam`, the Z1 setting) | real (full-resolution photos) | P0 test |
| `pz_gtcam_virtual` | GT | **virtual-zoom control**: every photo area-downsampled to its level-1 size / its zoom factor (the wide frames' angular resolution), bicubic back to full size; same views, same tokens, same level 1 | P0 control |
| `pz`, `pz_virtual` | DA3's own (deployable) | real / virtual | P1 only |

Inside each run, post hoc from the meta file: `level1` (reference, = released), `replace` (#5's rule, reproduces Z1's
arm), `poisson_l0.01` (primary), `poisson_l0`, `poisson_l0.1`, `poisson_nested` (λ = 0.01, DA3's nested level-2
cameras). One inference per arm serves every variant.

## 5. Protocol and metrics

- #5's "+zoom" protocol and its frozen protocol-v2 plans (ETH3D 11 scenes, 2× and 5×; HiRoom 30 scenes, 2×). P0 uses
  #5's Z1 datasets, ETH3D + HiRoom, DA3-Small.
- **Fine-structure error** = #5's metric (`zoomnest/metrics.py`): log-depth gradient error in each (region, frame)
  footprint at full GT resolution, per-pair median scale. **ROI AbsRel** likewise.
- **Pairs:** the (region, frame) pairs whose frame has its own level-2 views, where #6 acts. The Z1-comparable ratio
  over all pairs is reported (descriptive).
- Scene-clustered bootstrap (4000, seed 0), stratified by dataset; statistic = ratio of sums over scenes of the
  per-scene means (as Z1).

## 6. Gate P0 (pre-registered; constants in the config)

| Sub-gate | Test vs reference | Rule | Why |
|---|---|---|---|
| P0a | `poisson_l0.01` / `level1` (real run), fine structure | 95% CI upper bound ≤ **0.95** | a gain worth a method: ≥ 5% less error, with confidence |
| P0b | real / virtual-zoom control (both `poisson_l0.01`, pairs fused in both runs) | CI entirely **< 1.0** | the gain must come from the real zoomed pixels |
| P0c | order of point estimates | real < virtual < level 1 | the mission's "Real > Virtual > Wide" |
| P0d | `poisson_l0.01` − `level1`, ROI AbsRel | CI upper bound ≤ **+0.005** | no global-depth damage inside the ROI |

Three-way decisions as #5 (PASS / INCONCLUSIVE / FAIL from the CI). **P0 = PASS iff P0a PASS, P0b PASS, P0c holds,
P0d PASS. Anything else stops #6** (no P1, no Base, no demo); the result and the descriptive tables are written up and
the next attempt (#7) starts. Construction (tests + GPU `parity`, before the runs): every arm bit-identical to the
released adapter with no zoomed photo; level 1 and cameras identical in the real and virtual runs and to #5's arm.

Descriptive, no gate: λ = 0 and 0.1, nested cameras, per dataset and zoom; solver statistics (unknowns, fine-grid
factor, CG share, residual) and edge shares (level-2 / occlusion / seam); reproduction of Z1 per scene (`level1` vs
Z1's `released`, `replace` vs Z1's `zoomnest_gtcam`; expected to agree to float precision, GPU nondeterminism aside).

## 7. P1 (only after a P0 PASS; specified and frozen then, before it runs)

Planned content: the deployable arms `pz` / `pz_virtual` (DA3's own cameras) on ETH3D / HiRoom / DTU (DTU local
Chamfer distance with #5's ICP; surface-normal error from the fused depth), harness F1 / CD non-inferiority (HiRoom,
DTU) and pose AUC identical by construction; DA3-Base; Demo 3c (`docs/FAR_ZOOM.md`) once its photos exist. Not
specified further now, because P0 decides whether it is ever needed.

## 8. Novelty check (2026-12-09, quick search)

- **Poisson / gradient-domain fusion of high-resolution depth into a low-resolution depth map is published:** Dai et
  al., *Multi-resolution Monocular Depth Map Fusion by Self-supervised Gradient-based Composition*, AAAI 2023
  (arXiv 2212.01538): "adapt the core idea of Poisson fusion" to carry high-resolution depth gradients into the
  low-resolution estimate, monocular, one image at two input resolutions.
- Related: Miangoleh et al., *Boosting Monocular Depth*, CVPR 2021 (merging of low- and high-resolution patch
  estimates, GAN merger); PatchFusion (arXiv 2312.02284) and PRO (arXiv 2503.22351), patch-wise high-resolution
  monocular depth with explicit treatment of patch-boundary discontinuities.
- **What is not covered by these:** the multi-view, feed-forward setting with *real* zoomed photos (different focal
  lengths) nested through shared cameras, with level 1 fixed and the level-2 focal ignored. That is an application of
  a published operator, not a new one.

Per the project's strict novelty rule (CLAUDE.md), #6 cannot be claimed as a new method. It is run, with the user's
agreement (2026-12-09), as a cheap gate that tests the border explanation of #5. Any write-up cites Dai et al. and
presents #6 as "a published fusion operator applied to the zoomed-photo setting".

## 9. Risks, and what would stop us

- **The bound (§1):** the main risk, and the expected outcome. Stop rule: P0.
- **Wrong slants from the focal misread:** the level-2 depth was predicted with a 0.78× focal on HiRoom, so its
  gradients on slanted surfaces may be scaled. The exact-camera read fixes where a gradient lands, not its value.
  Descriptive check: `poisson_nested` vs `poisson_l0.01`.
- **Per-view nesting with a shift:** scale + shift nesting changes gradients only by the scale (a shift cancels in
  differences). Block nesting: pure scale.
- **Occlusion threshold τ:** frozen at 5% per fine pixel; reported edge shares show how often it fires.
- **RAM / time:** ETH3D GT maps are read one frame at a time; solves are cached per frame and λ. #5's ROI metrics took
  14–39 min per arm; P0 evaluates five extra variants of cheap bilinear reads, about 2× that.

## 10. Code map, and how to run

| Piece | Where |
|---|---|
| spec, arms | `src/da3/enhancements/poisson_zoom/spec.py` (`PoissonZoomSpec`, `ARMS`) |
| screened Poisson solver | `poisson_zoom/solver.py` (`screened_poisson`) |
| frame fusion | `poisson_zoom/fuse.py` (`fuse_frame`, `guidance`, `FrameFusion`, `poisson_depth_at`) |
| adapter, virtual control | `poisson_zoom/adapter.py` (`PoissonZoomAPI(ZoomNestAPI)`, `virtual_photo`); #5's adapter got one hook, `ZoomNestAPI.level2_photos` (default = the photos, bit-identical; §11) |
| harness | `scripts/eval_bench.py --poisson-zoom "arm=pz_gtcam,plan=..."` |
| P0 | `scripts/poisson_zoom_eval.py parity / views / analyse` |
| tests | `tests/test_poisson_zoom.py` (26; CPU, run locally) |
| notebook | `notebooks/15_poisson_zoom.ipynb` (generated by `notebooks/make_notebooks.py`) |

**Kaggle, P0 (2× T4, Internet on):**
1. Push the repo. Kaggle: File > Import Notebook > `notebooks/15_poisson_zoom.ipynb` from the pushed repo.
2. `ZN_FROM` is optional. With the 11_zoomnest version that ran Z1 attached (the partner's 2026-12-03 run), set it to
   its `zoomnest` folder: its plans are copied and Z1 is reproduced per scene. Left empty (no access to that run): the
   plans are regenerated by `zoomnest_eval.py protocol` (seeded, protocol v2: the same plans; a `REGENERATED_*.txt`
   marker is written) and `analyse` checks `level1` / `replace` against Z1's committed per-dataset means
   (`reports/figures/zoomnest/z1_da3-small/analysis.json`: released ETH3D 0.000614, HiRoom 0.001956;
   zoomnest_gtcam 0.000907, 0.002244). A match to float precision confirms the regenerated plans and the rerun.
3. **Smoke test first:** `SMOKE_TEST = True`, Run All (~30–40 min: tests, GPU parity, data, the first scene of ETH3D
   and HiRoom for both arms, views, a non-gate summary in `poisson_zoom/smoke/`). Check that `summary.md` shows
   finite ratios, the level-1 real-vs-virtual difference is 0, and the solver line shows residuals ≤ 1e-8.
4. Then `SMOKE_TEST = False`, Run All (~2 h). Send `poisson_zoom/summary.md` and `gates.json`.
5. A session stopped at `STOP_H` resumes with `RESUME_FROM` = that version's output.

## 11. Deviations log

- 2026-12-09: plan drafted from the user's four-attempt roadmap (#6–#9). Before building, the user was shown #5's
  bound (§1) and the novelty problem (§8) and chose "cheap gate first": P0 on #5's setting before anything else.
- 2026-12-09, **frozen** before any poisson_zoom run: `configs/poisson_zoom_analysis.yaml`, SHA-256
  `71caf8474836884484c47a78ed1ada5cd94501acd03568763ac57fea6125d4d0` (LF line endings, as committed; notebook 15
  refuses to run on any other content).
- 2026-12-09, **code change in #5's adapter (after #5's closure; no #5 result affected):** `ZoomNestAPI.level2_photos`,
  a hook returning the photos the level-2 views are rendered from (default: the photos themselves, so every #5 arm is
  unchanged; `tests/test_zoomnest.py` passes). #6's virtual control overrides it.
- 2026-12-09: #5's Z1 meta files were not kept (notebook 11, `KEEP_EXPORTS = False`), so P0 repeats Z1's arm
  (`zoomnest_gtcam`, deterministic) with the meta kept, instead of re-fusing stored outputs.
- 2026-12-09, before any run: the user has no access to the Z1 run's output, so `ZN_FROM` is optional and the
  reproduction check (descriptive) falls back to Z1's committed per-dataset means. No gate or constant changed.

## 12. Result: gate P0 (2026-12-09, DA3-Small, ETH3D + HiRoom, n = 41 scenes) -> **#6 CLOSED**

Setting **[official]**. Records: `experiments/results/poisson_zoom/`, `reports/figures/poisson_zoom/p0_da3-small/`
(summary.md, p0_analysis.json, views, logs). Plans regenerated (seeded) from #5's protocol v2; the reproduction checks
match Z1 exactly (level 1 vs Z1 `released`: max relative difference 4.6e-08; #5's replacement vs Z1 `zoomnest_gtcam`: 0).

| Gate | Estimate [95% CI] | Decision |
|---|---|---|
| P0a Poisson (λ = 0.01) / level 1, fine structure | 0.968 [0.941, 0.995] | INCONCLUSIVE (needs ≤ 0.95) |
| P0b real / virtual-zoom control | 1.003 [0.998, 1.009] | INCONCLUSIVE |
| P0c real < virtual < level 1 | real ≈ virtual (1.003), virtual / level 1 0.965 | does not hold |
| P0d ROI AbsRel, Poisson − level 1 | +0.0004 [−0.0001, +0.0009] | PASS |

**P0 not passed -> #6 stops (pre-registered).** What was learned:
* **H_border confirmed, H_bound confirmed.** The seam-free transfer removes #5's loss entirely (replacement 1.25 ->
  Poisson 0.97 of level 1), so #5's failure was the transfer, not the level-2 depth. But the small remaining gain
  (−3%) is **the same with the virtual-zoom control** (1.003 [0.998, 1.009]): it comes from the second pass / tokens,
  not from the real zoomed pixels. Consistent with #5's own-grid finding (1.005) and #4 v3.
* By dataset: HiRoom 0.963 [0.936, 0.994], ETH3D 1.008 [1.001, 1.021] (slightly worse); λ = 0 / 0.1 and the nested
  cameras are no better (descriptive, not selected).
* Solver healthy: residual ≤ 1e-10, 99.5% of edges took the level-2 difference, median |change| / depth 0.0016.

Consequence for the roadmap: the frozen DA3 gets no detail from real zoomed pixels in any training-free form tried
(#4 v3, #5, #6). #7 (a trained head that reads the pixels, docs/ZOOM_RESIDUAL.md) is the next attempt.
