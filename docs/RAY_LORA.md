# Enhancement #8: ray_lora, LoRA + a ray-angle embedding for mixed-scale views

Status 2026-12-10: **gate RL0 INCONCLUSIVE -> #8 stopped** (§12; pre-registered: anything but PASS stops #8; RL1 not run). Third attempt of the four-attempt roadmap (#6 poisson_zoom ->
#7 zoom_residual -> **#8 ray_lora** -> #9 zoom_tto, strictly in order: no #8 run before #7's gate R0 is decided).
Constants: `configs/ray_lora_analysis.yaml` (draft; frozen in §11 before any #8 training run) and
`configs/train/ray_lora_t4.yaml`. Notebook `17_ray_lora`. Setting tag of every number: **[official + LoRA]** (released
DA3-Small, frozen; only the LoRA and the ray embedding are ours).

## 1. Why (measured starting point)

| Finding | Source |
|---|---|
| A zoomed view processed together with wide views gets a depth scale ≈ zoom^0.92 (it "moves closer"); pose AUC@30 79.8 -> 48.9 | #4, LENS.md |
| Telling DA3 the true zoom (P1, one angular resolution) fixes the benchmark (+16 AUC@30), but DA3 cannot estimate the zoom itself | #4 L4 FAIL |
| DA3 reads a zoom's focal at 0.78× even inside a joint pass | #5 diagnostic, ZOOMNEST.md §14 |
| Extra zoomed pixels give no extra detail in a frozen pass (1.005 [0.958, 1.063]); the gains seen were tokens | #4 v3, #5, #6 |

#4-#7 keep the network frozen. #8 asks whether the network itself, told each patch's ray angles and angular size from
**known intrinsics** and lightly adapted, can (i) place a zoomed view at the wide views' scale in one joint pass and
(ii) turn its real extra pixels into depth detail that a token-matched virtual zoom view cannot.

## 2. Hypotheses

* **H_ray**: with known rays the adapted network uses the zoomed pixels: Real < Virtual < Wide (fine-structure error)
  and the zoom view's scale matches the wide views.
* **H_scale**: the adapter fixes only the scale (l1), not the detail: Real ≈ Virtual on grad.
* **H_tok** (the #4-#6 pattern): any detail gain is from the extra view / tokens: Real ≈ Virtual < Wide.
* **C0 alternative**: DA3's own camera encoder E_c (posed mode, true FOV + poses) already fixes the scale with no
  training; then #8 must beat that too (descriptive, `joint_c0`).

Expectation stated before any run: H_scale or H_tok are as likely as H_ray (same ~2× real-detail limit of the
synthetic data as #7, ZOOM_RESIDUAL.md §9).

## 3. Method (`src/da3/enhancements/ray_lora/`)

Released DA3-Small (L_s = blocks 0-3, L_g = blocks 4-11, cross-view blocks 5 / 7 / 9 / 11), frozen. Added:

1. **Ray embedding** (`layers.RayEmbed`): per patch, from the view's intrinsics K and the image size: Fourier features
   (6 frequencies) of the patch centre's ray angles atan((u − c_x) / f_x), atan((v − c_y) / f_y), the raw angles, and
   the patch's angular size log(patch / f) + 3. A 2-layer MLP (hidden 128) maps them to the token width (384); its last
   layer is zero-initialised. It is added to the patch tokens at the input of the first L_g block (a forward pre-hook,
   within- or cross-view layout), so the L_s blocks are unchanged. A 3× zoom gives 3× smaller angles and a patch size
   lower by log 3 (tested).
2. **LoRA** (rank 16, α 16) on the attention and MLP linears of every L_g block (`da3.lora.inject_lora`, B = 0 at
   init), and a conv LoRA (`layers.LoRAConv1x1`) on the Dual-DPT 1×1 projections and the depth-fusion output convs.
3. **One image size per group**: the released mixed-resolution routing (`foveated_forward`) runs without gradients, so
   for training the zoom view takes the wide views' size (`PairConfig.zoom_like_wide`); its higher angular resolution
   is exactly what the ray embedding encodes.
4. Reference view "first" (the identity order), so each view's embedding stays on its own tokens.

Untrained (B = 0, zero MLP output) or switched off (`released()` context): the released outputs bit-identically
(tested on the CPU; `parity` on the GPU in notebook 17). Adapter files hold only the trainable tensors (format
`da3-ray-lora/1`).

## 4. Training (`trainer.py`, `configs/train/ray_lora_t4.yaml`)

* **Data**: #7's synthetic groups (TartanAir + vKitti2, canonical format, the same scene split): 2-4 wide views of a
  frame window at 336² px area (multiples of 14) plus one zoom view of the first frame (zoom log-uniform in [2, 5]),
  same size as the wide views; **real** = the native box, **virtual** = the same box rendered from the wide image.
  Sampling is a pure function of (seed, index): both arms see the same groups.
* **Loss** (`group.loss`): one shared scale per group = median GT / prediction over the **wide** views (no gradient);
  then log-depth L1 + α · multi-scale L1 of the log-depth gradient on every view (α = 1), the zoom view weighted by
  `w_zoom` = 1. A zoom view at the wrong scale is therefore penalised (l1), not hidden by its own alignment. Optional
  anchor to the released wide-only depth (`w_anchor`, 0).
* **Optimiser**: AdamW 2e-4, warm-up 300, cosine to 5%, clip 1.0, FP16 autocast + GradScaler, 4 groups per step,
  gradient checkpointing through the backbone. Only the adapter trains.
* **Kaggle**: gate RL0 trains `real` on GPU 0 and `virtual` on GPU 1 in parallel (same seed, groups, steps);
  `zoomtrain/runtime.py` checkpoints every 30 min, stops cleanly at the budget, resumes from `last.pt`.

## 5. Metrics

Per validation group, at the shared wide-view scale: **grad** = multi-scale L1 of the zoom view's log-depth gradient
error (scale-free, fine structure); **l1** = the zoom view's log-depth L1 (scale consistency with the wide views);
**wide_l1** = the wide views' log-depth L1 (no harm to them). Arms (`group.ARMS`): `wide` (released, wide views only,
view 0's depth read on the zoom grid), `joint` (released, wide + zoom view, unposed), `joint_c0` (released, posed with
the GT intrinsics and poses through E_c), `real`, `virtual`; descriptive `real_on_virtual`, `virtual_on_real`.

## 6. C0 and gate RL0 (synthetic; anything but PASS stops #8)

**C0** (zero training, runs first, descriptive): `joint_c0 / joint`, `joint_c0 / wide`, `joint / wide` on grad and l1
with CIs. If C0's zoom-view grad is already ≤ 0.95 × wide (CI), the trained arm must also beat `joint_c0`
(descriptive, stated here before any run).

**RL0**: 300 fixed validation groups (validation scenes only), scene-cluster bootstrap (4000, stratified by source,
paired):

* **RL0a**: real / wide, grad, ratio CI upper bound ≤ 0.95.
* **RL0b**: real / virtual, grad, ratio CI upper bound < 1.0.
* **RL0c**: real < virtual < wide (point estimates of grad).
* **RL0d**: real − wide, l1, CI upper bound ≤ +0.005 (the zoom view at the wide views' scale, non-inferior).
* **RL0e**: real − wide, wide_l1, CI upper bound ≤ +0.005 (the wide views not degraded).
* Both arms trained the same number of steps (4000), else **INVALID**.
* **PASS iff a, b, d, e PASS and c holds**; FAIL if any of them FAILs or c fails; else INCONCLUSIVE.

## 7. RL1 outline (only after RL0 PASS; frozen with the config)

#5's +zoom protocol (plans v2) on ETH3D + HiRoom, DA3-Small, `eval_bench.py --ray-lora
"arm=rl_gtcam,plan=...,ckpt=adapter.pt"` vs `rl_gtcam_virtual` vs released level 1, #5's roi_fine at GT resolution in
the plans' footprints, the same a-d rules. On the benchmark the adapter runs inside the released mixed-resolution
pass (no gradients needed); the rays come from the GT intrinsics transformed by the plan's affine maps.

## 8. Novelty check

Camera-aware ray / angle embeddings for depth are published (e.g. UniDepth's camera module, Piccinelli et al. CVPR
2024; canonical-camera metric depth, Metric3D, ICCV 2023), and so is LoRA fine-tuning of depth foundation models.
What #8 can claim, if RL0 / RL1 pass: in a multi-view model, known per-view rays let mixed-scale views share one scale
**and** real zoomed pixels beat a token-matched virtual-zoom control. If it fails, the claim is the measured null with
that control (and C0: whether E_c alone suffices).

## 9. Risks and limits

* **~2× real detail** in the synthetic zoom boxes (ZOOM_RESIDUAL.md §9); `native_over_wide` is logged per group.
* **One image size** in training vs the mixed-resolution pass on the benchmark: RL1 tests that transfer.
* **The virtual arm learns the scale fix too**; that is intended: RL0b separates pixels from geometry.
* **Memory**: gradient checkpointing through the backbone, 336² views, ≤ 5 views per group; s/step is measured in the
  smoke test before freezing `train_steps`.

## 10. Code map and Kaggle recipe

* `src/da3/enhancements/ray_lora/`: `layers.py` (`RayEmbed`, `LoRAConv1x1`), `attach.py` (`RayLoraConfig`, `attach`,
  `set_rays`, `released`, adapter save / load), `group.py` (tensors, forward, terms, loss, evaluate, summarise),
  `trainer.py`, `spec.py` (arms `rl`, `rl_virtual`, `rl_gtcam`, `rl_gtcam_virtual`), `adapter.py`
  (`RayLoraAPI(ZoomNestAPI)`, released when no ckpt or no zoomed photo).
* Shared: `src/da3/zoomtrain/pairs.py`, `runtime.py`, `gates.py` (bootstrap, decisions, markdown).
* `scripts/ray_lora_train.py`, `scripts/ray_lora_eval.py` (c0 / parity / val / analyse),
  `scripts/eval_bench.py --ray-lora SPEC`; `tests/test_ray_lora.py` (17 tests, CPU).
* Notebook `17_ray_lora`: attach TartanAir (`pandrii000/dasvo-tartanair-rgb-d-validation-split`) or #7's output with
  `canonical/` (`CANON_FROM`), Internet on, 2× T4. First `SMOKE_TEST = True` (20 steps, 12 groups; prints s/step and
  the hours of the gate's 4000 steps). Then freeze the config (§11), set `FROZEN_SHA`, `SMOKE_TEST = False`, Run All;
  resume with `RESUME_FROM`.

## 11. Freeze and deviations log

* 2026-12-09: draft written with the code.
* 2026-12-10: **frozen**, SHA-256 `6fbe003e0afa9be8800da9cabc813291da1757816aef72cd33c42a4bde11e03b` (LF), before any #8 run. **Deviation from the roadmap order** (decided
  by the user): #8's gate RL0 runs while #7's R0 is still undecided, to use free Kaggle time. RL0 compares only with the
  released model and the virtual control, never with #7, so its decision does not depend on R0; the two are read
  independently. `train_steps` (4000) was fixed without a smoke-test s/step measurement: if the training does not fit
  one session, it continues with `RESUME_FROM` (same steps, so not a deviation).
* 2026-12-10, **first gate run (commit ce25356): INVALID, no RL0 decision.** Both training processes crashed at step 0
  (`torch.utils.checkpoint` CheckpointError): the ray embedding was added by a forward pre-hook *inside* the first L_g
  block's gradient checkpoint, and `group.forward` cleared the rays before the backward pass, so the recomputed block
  differed. The trainer then wrote status "done" (step 0), the notebook took the runs as finished and scored the
  untrained adapters ("RL0 = FAIL" printed): that printout is not a result. **Fixes (code only, the frozen config is
  unchanged):** (1) the embedding is added by the backbone's block runner, outside the checkpoint
  (`attach._wrap_run_block`); the rays stay set until the next `set_rays`; `set_rays` / `enabled` / `released` accept
  a DDP-wrapped model; (2) a crashed run is status "error" (also in #7's trainer); (3) notebooks 16 / 17: an arm counts
  as trained only with status "done" and step = the gate's steps, a failed training stops the notebook with the log
  tail, and validation rows are reused only if they were made with adapters at the gate's steps; (4) new CPU tests:
  backward with gradient checkpointing in train mode (rays cleared before backward, two forwards per backward) and a
  crashed run's status. Rerun from scratch (no `RESUME_FROM`), notebook 17 `NB_VERSION` 2026-12-10c.
* 2026-12-10, **C0 from that run is valid** (released weights only, no adapter; 300 validation groups, 7 scenes):
  zoom-view scale error, l1 difference vs wide: joint (unposed) +0.809 [0.712, 0.888], joint_c0 (true FOV + poses
  through E_c) +0.283 [0.254, 0.310]; joint_c0 − joint −0.526 [−0.604, −0.436]. Fine structure, grad ratio vs wide:
  joint 0.978 [0.961, 1.008], joint_c0 0.975 [0.961, 0.992]; joint_c0 / joint 0.996 [0.978, 1.005]. Reading: DA3's own
  camera encoder removes ~2/3 of the zoom view's scale error but not all of it, and adds no detail; the C0 rule
  (grad ≤ 0.95 × wide) is not triggered, so RL0 is read as pre-registered. The 7 validation scenes are few for a
  scene-cluster bootstrap (as pre-registered; noted for the report).
* 2026-12-10: second gate run (notebook 17, NB_VERSION 2026-12-10c, frozen config 6fbe003e0afa, after the fixes
  above): both arms 4000 steps (status done, 1.42 h each, 1.28 s/step), 300 validation groups, 7 scenes. Result in §12.

## 12. Results (gate RL0, 2026-12-10) [official + LoRA], DA3-Small, synthetic validation scenes

| Gate | Estimate [95% CI] (n = 7 scenes) | Rule | Decision |
|---|---|---|---|
| RL0a real / wide, grad ratio | 0.969 [0.915, 1.008] | ≤ 0.95 | INCONCLUSIVE |
| RL0b real / virtual, grad ratio | 0.990 [0.982, 0.996] | < 1 | **PASS** |
| RL0c real < virtual < wide | real 0.0267, virtual 0.0270, wide 0.0276 | order | holds |
| RL0d real − wide, l1 (zoom-view scale) | −0.012 [−0.023, −0.002] | ≤ +0.005 | PASS |
| RL0e real − wide, wide_l1 (wide views) | −0.013 [−0.022, −0.005] | ≤ +0.005 | PASS |

**RL0 = INCONCLUSIVE -> #8 stopped** (pre-registered stop rule; RL1 not run). What the run shows:

* **Scale (H_scale holds, synthetic, in-distribution).** In a joint pass the released DA3 puts the zoom view at the
  wrong scale (zoom-view l1 0.94 vs 0.10 when read from the wide pass; C0); E_c with the true FOV + poses halves it
  (0.45); the trained adapter with known rays removes it (0.093, below the wide pass's 0.101; RL0d PASS). The wide
  views also improve (RL0e), in both arms: part of that is fine-tuning on the synthetic domain.
* **Pixels.** The real-pixel adapter beats the token-matched virtual control by 1.0% (CI 0.4-1.8%; RL0b PASS):
  the first real-vs-virtual effect with a CI excluding 1 in #4-#8. It is small, and the gain over the released wide
  depth is not established (RL0a upper bound 1.008, 7 scenes).
* Descriptive: each adapter loses its scale gain on the other arm's inputs (real_on_virtual l1 0.102, virtual_on_real
  0.101, vs 0.093 / 0.095 on their own): the adapters also key on image statistics, not only on the rays.

Claim allowed: "with known intrinsics, a LoRA + ray embedding fixes the joint-pass scale of zoomed views on synthetic
data; real zoomed pixels give a small (1%) detail gain over a virtual zoom, but no detail gain over the released wide
depth is shown". A follow-up (more validation scenes, RL1 on the benchmark) would be a new pre-registered experiment,
not a rescue of RL0. Records: `experiments/results/ray_lora/`, `reports/figures/ray_lora/rl0_da3-small/` (summary,
analysis, C0, validation rows, logs, both `adapter.pt`).
