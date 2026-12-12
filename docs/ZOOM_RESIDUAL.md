# Enhancement #7: zoom_residual, a trained head that reads the zoomed pixels

Status 2026-12-10: **gate R0 FAIL -> #7 CLOSED** (§12; pre-registered stop, R1 not run). Second attempt of the four-attempt roadmap (#6 poisson_zoom ->
**#7 zoom_residual** -> #8 ray_lora -> #9 zoom_tto, strictly in order). Constants: `configs/zoom_residual_analysis.yaml`
(draft; frozen in §11 after #6's gate P0 is decided and before any #7 run) and `configs/train/zoom_residual_t4.yaml`.
Notebook `16_zoom_residual`. Setting tag of every number: **[official + trained head]** (released DA3-Small, frozen;
only the head is ours).

## 1. Why (measured starting point)

| Finding | Source |
|---|---|
| DA3's depth detail follows patch tokens, not pixels: the real extra pixels explain −0.4% [−1.4%, +0.4%] of a token-matched gain | #4 v3, LENS.md §12 |
| A second frozen DA3 pass on zoomed views has no extra detail on its own pixels: 1.005 [0.958, 1.063] | #5 Z1 diagnostic, ZOOMNEST.md §14 |
| Replacing the frames' depth by that pass: Z1 FAIL 1.181 [1.107, 1.272], 60% of the extra error at the borders | #5 Z1 |
| #6 tests whether a seam-free (Poisson) transfer of the same pass helps; expected bounded by 1.005 | POISSON_ZOOM.md |

The frozen network never *uses* extra pixels. #7 asks the next question: can a small head, **trained** to read the
zoomed pixels, turn them into depth detail that the token-matched control (the same head, the same tokens, no real
extra pixels) cannot?

## 2. Hypotheses

* **H_read**: the zoomed view's real pixels carry depth detail a trained head can extract: Real < Virtual (error).
* **H_tok** (null, the #4 / #5 pattern): any gain comes from the extra tokens / extra view, not from the pixels:
  Real ≈ Virtual < Wide.
* **H_none**: the head does not beat the frozen wide depth at all: Real ≈ Virtual ≈ Wide.

Expectation stated before any run: H_tok or H_none are as likely as H_read. The synthetic data limit the real extra
detail (see §9: the native frames carry only ~2× the wide view's pixels), so a null on R0 says "not at 2×".

## 3. Method

Frozen released DA3-Small. For a zoomed view of a wide frame:

1. **Wide pass**: the released forward on the wide views (frames + zoomed photos on the benchmark, as #5's level 1),
   keeping the depth, confidence and the last DPT-level patch features (`frozen.wide_pass`).
2. **Zoom features**: the frozen backbone alone on the zoom view (monocular), last-level patch features.
3. **Exact zoom -> wide map** from known intrinsics (synthetic: a crop + scale, `K_wide K_zoom^-1`; benchmark: the
   frame's GT intrinsics and the telephoto's rotation, `A K_src R_v K_zoom^-1`). DA3's cameras are never used here
   (#5: DA3 reads a zoom's focal at 0.78×).
4. **Head** (`head.ResidualHead`, 1.28 M parameters, a 4-level U-Net) on the zoom grid. Inputs: zoom RGB; wide
   log-depth (minus its median) and log-confidence warped to the zoom grid; zoom and wide features (1×1 -> 32 each);
   log(f_zoom / f_wide). Output: δ = δ_max · tanh(h) · sigmoid(g) · taper, δ_max = 0.1, taper = raised cosine 0 -> 1
   over the outer 32 px (no step where the zoom view ends: #5's border loss).
5. **D_final = D_wide · exp(δ)** on the zoom grid (a log residual: DA3's depth has a free scale); on the benchmark the
   frame's depth is changed only where the zoom view sees it (`model.apply_delta`), bit-identically elsewhere.

Zero-initialised last convolution: an untrained head gives δ = 0, the released output bit-identically (tested; GPU
parity check in notebook 16). DA3's weights are never saved with the head.

## 4. Training (`trainer.py`, `configs/train/zoom_residual_t4.yaml`)

* **Data**: synthetic groups from TartanAir + vKitti2 (canonical format, as `02_train`), scene-level split
  (20% validation scenes, seeded). A group (`zoomtrain/pairs.py`): 2-4 wide views of a frame window, each resized as a
  whole to ~252² px (multiples of 14); a square box of side H_native / zoom in the first frame's native image, zoom
  log-uniform in [2, 5], ≥ 50% valid GT; **real** zoom view = the native box at 504², **virtual** zoom view = the same
  box rendered from the wide image at 504² (same field of view and tokens); GT depth at both grids (exact-centre
  nearest). Sampling is a pure function of (seed, index): both arms see the same groups.
* **Loss** (`loss.py`): GT scaled to the wide depth (median ratio, no gradient), then L1 of the log-depth error +
  α · multi-scale (4) L1 of its gradient, α = 1 (the paper's L_D / L_grad pattern, Sec. 3.3, Eq. 3).
* **Optimiser**: AdamW 3e-4, wd 1e-4, warm-up 200, cosine to 5%, clip 1.0, FP16 autocast + GradScaler, 4 groups per
  step (gradient accumulation: groups differ in shape).
* **Kaggle** (`zoomtrain/runtime.py`): single process per GPU (gate R0: real on GPU 0, virtual on GPU 1 in parallel)
  or DDP over both (torchrun; the full training after R0); checkpoint every 30 min (atomic `last.pt`), clean stop
  before the session budget, resume from `last.pt`. The frozen DA3 runs under `no_grad` (no activations kept), so
  gradient checkpointing is not needed.

## 5. Metrics

On the zoom grid of each validation group, scale-aligned as in the loss: **grad** = the multi-scale L1 of the
log-depth gradient error (fine structure; the analogue of #5's roi_fine), **l1** = L1 of the log-depth error. Arms:
`wide` (δ = 0, the released depth), `real` (real head on real pixels), `virtual` (virtual head on virtual views);
descriptive: `real_on_virtual`, `virtual_on_real` (does the real head need the real pixels?), zoom bins 2-3 / 3-5,
per source, mean |δ|, the native / wide pixel ratio.

## 6. Gate R0 (synthetic, cheap; anything but PASS stops #7)

300 fixed validation groups (validation scenes only), scene-cluster bootstrap (4000, stratified by source, paired):

* **R0a**: real / wide, grad, ratio CI upper bound ≤ 0.95.
* **R0b**: real / virtual, grad, ratio CI upper bound < 1.0.
* **R0c**: real < virtual < wide (point estimates of grad).
* **R0d**: real − wide, l1, CI upper bound ≤ +0.005 (non-inferior).
* Both arms trained the same number of steps (4000), else **INVALID**.
* **PASS iff a, b, d PASS and c holds**; FAIL if any of a, b, d FAILs or c fails; else INCONCLUSIVE.

R0 is a necessary condition only: it is in-distribution (synthetic) and its zoom views are exact crops.

## 7. R1 outline (only after R0 PASS; frozen with the config)

#5's +zoom protocol (plans v2) on ETH3D + HiRoom, DA3-Small, `eval_bench.py --zoom-residual
"arm=zr_gtcam,plan=...,ckpt=head.pt"` vs `zr_gtcam_virtual` vs level 1, #5's roi_fine at GT resolution in the plans'
footprints, the same a-d rules. A post-hoc `views` step (as #6) will read `zr_delta` / `zr_frame_to_zoom` from the
meta file; it is written only if R0 passes.

## 8. Novelty check

The operator is not new: RGB-guided depth refinement / super-resolution and patch-wise high-resolution depth fusion
are published (e.g. Boosting monocular depth, Miangoleh et al. CVPR 2021; PatchFusion, arXiv 2312.02284; PRO,
arXiv 2503.22351; guided depth SR). What #7 can claim, if R0 / R1 pass: inside a frozen multi-view model, real
zoomed pixels read by a trained residual beat a token-matched virtual-zoom control. If it fails, the claim is the
measured null (H_tok / H_none) with that control.

## 9. Risks and limits

* **Limited real detail in the synthetic data**: the zoom box comes from the prepared native frames (TartanAir
  640×480, vKitti2 1008×304), so the real view carries only ~1.9-2.2× the wide view's pixels of the box, whatever the
  zoom; above that it is upsampling. Logged per group (`native_over_wide`); R0 tests a ~2× detail gap.
* **Domain**: two synthetic datasets; R1 is the transfer test.
* **The virtual control learns too**: it may learn generic sharpening; that is what R0b separates.
* **Wide pass on the benchmark** includes the zoomed photos (as #5's level 1), training does not: a small input shift.
* **DDP** is implemented but runs only in the full training (R0 uses one process per GPU).

## 10. Code map and Kaggle recipe

* `src/da3/zoomtrain/` (shared with #8): `pairs.py` (groups, exact geometry, virtual control, split, sampler),
  `runtime.py` (DDP / single process, clock, atomic checkpoints).
* `src/da3/enhancements/zoom_residual/`: `frozen.py`, `head.py`, `model.py`, `loss.py`, `trainer.py`, `spec.py`
  (arms `zr`, `zr_virtual`, `zr_gtcam`, `zr_gtcam_virtual`), `adapter.py` (`ZoomResidualAPI(ZoomNestAPI)`, level 1
  only, head on each zoomed photo's source frame).
* `scripts/zoom_residual_train.py`, `scripts/zoom_residual_eval.py` (val / parity / analyse),
  `scripts/eval_bench.py --zoom-residual SPEC`; `tests/test_zoom_residual.py` (18 tests, CPU).
* Notebook `16_zoom_residual`: attach TartanAir (`pandrii000/dasvo-tartanair-rgb-d-validation-split`), Internet on,
  2× T4. First `SMOKE_TEST = True` (20 steps, 12 validation groups; prints s/step and the hours the gate's 4000 steps
  need). Then freeze the config (§11), set `FROZEN_SHA`, `SMOKE_TEST = False`, Run All; resume with `RESUME_FROM`.

## 11. Freeze and deviations log

* 2026-12-09: draft written with the code; not frozen (waits for #6's P0 decision, roadmap order).
* 2026-12-10: smoke test on Kaggle (2× T4, draft config; not the gate, never read by it): 18 unit tests pass, zero
  head = wide on the GPU (4 groups), data 32 TartanAir trajectories (8414 frames) + 5 vKitti2 scenes (1065 frames),
  training 0.55 s/step with 2 groups per step (20 steps; delta ≈ 0.0004, as expected so early), so the gate's 4000
  steps at 4 groups take ≈ 1.2-1.5 h per arm. Its R0 printout (FAIL, ratios 1.000) is the near-zero-init head after
  20 steps, not a result. Nothing in the config changed after the smoke test.
* 2026-12-10: **frozen**, SHA-256 `6cf4ed4e8a35e0a495da8bd6558853f43a32868b7573ed960ba120a07302dbd1` (LF), before the gate run. Notebook 16: `FROZEN_SHA` set,
  `SMOKE_TEST = False` by default. #8 and #9 run in parallel on other Kaggle accounts (user's choice; RAY_LORA.md /
  ZOOM_TTO.md §11): the three gates do not depend on each other and are read independently.
* 2026-12-10: gate run (notebook 16, NB_VERSION 2026-12-10a, frozen config 6cf4ed4e8a35): both arms 4000 steps
  (status done, ~1.0 h each on one T4), 300 validation groups, 7 validation scenes. Result in §12.

## 12. Results (gate R0, 2026-12-10) [official + trained head], DA3-Small, synthetic validation scenes

| Gate | Estimate [95% CI] (n = 7 scenes) | Rule | Decision |
|---|---|---|---|
| R0a real / wide, grad ratio | 1.036 [1.030, 1.044] | ≤ 0.95 | **FAIL** |
| R0b real / virtual, grad ratio | 1.002 [0.999, 1.003] | < 1 | INCONCLUSIVE |
| R0c real < virtual < wide | real 0.01804, virtual 0.01801, wide 0.01742 | order | does not hold |
| R0d real − wide, l1 | −0.0048 [−0.0064, −0.0033] | ≤ +0.005 | PASS |

**R0 = FAIL -> #7 CLOSED** (pre-registered stop; R1 not run). Reading: H_none, slightly worse. Both heads (real and
virtual) make the zoom view's fine structure 3-4% *worse* than the frozen wide depth while lowering the log-depth L1 a
little (−0.005): they learned a smooth level correction, not detail. No pixel effect: real ≈ virtual (1.002), and the
real head does as well on virtual inputs (real_on_virtual grad 0.01797). Same in both zoom bins and both sources.
Limit stated before the run (§9): the synthetic zoom boxes carry only ~2.1× the wide view's pixels
(`native_over_wide` 2.14), so the null is "not at ~2× real detail". Records: `experiments/results/zoom_residual/`,
`reports/figures/zoom_residual/r0_da3-small/` (summary, analysis, validation rows, logs, both `head.pt`).
