# Enhancements #6-#9: the zoom roadmap — results and why each attempt failed

Date: 2026-12-10. Model: **DA3-Small**, released weights. Settings: #6 / #9 **[official]** (training-free), #7
**[official + trained head]**, #8 **[official + LoRA]**. Every gate was pre-registered and its config frozen by
SHA-256 before the run. Details: [POISSON_ZOOM.md](../docs/POISSON_ZOOM.md) §12, [ZOOM_RESIDUAL.md](../docs/ZOOM_RESIDUAL.md)
§12, [RAY_LORA.md](../docs/RAY_LORA.md) §12, [ZOOM_TTO.md](../docs/ZOOM_TTO.md) §10.

## 1. The question

A photo set mixes wide 1× views with zoomed 2-5× views of some details. The zoomed photos hold more pixels of those
details. **Can DA3 turn those extra pixels into better depth detail?**

What we knew before the roadmap:
- #4: a zoomed view in a joint pass gets the wrong depth scale (≈ zoom^0.92).
- #4 v3 and #5: the frozen DA3's depth detail follows patch tokens, not pixels. A second frozen pass on zoomed views
  has no extra detail on its own pixels (1.005 [0.958, 1.063]). #5 made things worse (1.181) when it replaced the
  frames' depth with that pass.

The roadmap tried four ways around this, in increasing order of intervention:

| # | Name | Idea | Training |
|---|---|---|---|
| 6 | poisson_zoom | keep #5's two passes; move only the zoomed pass's depth *differences* into the frame (screened Poisson, no seams) | none |
| 7 | zoom_residual | a small head (1.28 M parameters) reads the zoomed pixels and outputs a bounded depth correction | head only, synthetic |
| 8 | ray_lora | tell the network each patch's ray angles from known intrinsics; adapt it with a LoRA | LoRA + ray embedding, synthetic |
| 9 | zoom_tto | fit a depth correction per scene so the zoomed photo agrees with the other photos | none (per-scene optimisation) |

## 2. How every attempt was judged

- **Detail metric:** the error of the log-depth gradient (fine structure) on the zoomed region. Lower is better.
  Gates use the ratio method / reference.
- **Virtual-zoom control:** the same method with a fake zoomed view, rendered by enlarging the wide image: the same
  tokens and the same geometry, but no real extra pixels. A gain that the control also gets comes from the extra
  view or tokens, not from the zoomed pixels.
- **Pass rule (the same for all four):** detail ratio vs the reference with a CI upper bound ≤ 0.95 (a ≥ 5% gain),
  real better than virtual (CI < 1), the order real < virtual < reference, and no loss in depth accuracy.
  Anything but PASS stops the attempt.
- **Data:** #6 and #9 on #5's "+zoom" benchmark (ETH3D + HiRoom, 41 scenes, ground-truth depth). #7 and #8 first on
  held-out synthetic scenes (TartanAir + vKitti2, 300 groups from 7 validation scenes); the benchmark stage was to
  follow only after a PASS.

## 3. Results at a glance

| # | Gate | Detail vs reference (need ≤ 0.95) | Real vs virtual (need < 1) | Depth accuracy | Decision |
|---|---|---|---|---|---|
| 6 | P0 | 0.968 [0.941, 0.995] | 1.003 [0.998, 1.009] | PASS | INCONCLUSIVE, stopped |
| 7 | R0 | 1.036 [1.030, 1.044] (worse) | 1.002 [0.999, 1.003] | PASS | **FAIL**, closed |
| 8 | RL0 | 0.969 [0.915, 1.008] | **0.990 [0.982, 0.996]** | PASS (+ scale fixed) | INCONCLUSIVE, stopped |
| 9 | T0 | 1.814 [1.592, 2.112] (much worse) | **0.987 [0.982, 0.992]** | PASS (margin) | **FAIL**, closed |

No attempt improves the released model's fine structure by the pre-registered 5%.

## 4. Each attempt: what happened and why it failed

### #6 poisson_zoom (gate P0, n = 41 scenes)

- **What worked:** the seam-free transfer removes #5's loss entirely: #5's replacement scored 1.25 of level 1,
  Poisson 0.97. So #5 failed in *how* it moved the depth, not because the second pass was bad.
- **Why it still failed:** there was nothing to transfer. The remaining 3% gain is the same with the virtual control
  (1.003), so it comes from the second pass / tokens. That matches #5's measurement that the zoomed pass has no extra
  detail on its own pixels. On ETH3D it was slightly worse (1.008).

### #7 zoom_residual (gate R0, synthetic, 7 scenes)

- **What happened:** both trained heads, real and virtual, made fine structure 3-4% **worse** while slightly
  lowering the overall log-depth error (−0.005). They learned a smooth correction of the depth level, not detail.
- **No pixel effect:** real = virtual (1.002), and the real head does as well on virtual inputs (0.01797 vs 0.01804).
  It never learned to read the extra pixels.
- **Likely reasons** (not separately tested):
  - the synthetic zoom boxes hold only ~2.1× the wide view's pixels (TartanAir 640×480 / vKitti2 frames), so there
    is little real detail to find (stated as a risk before the run);
  - in the loss, the L1 term is about 7× larger than the gradient term (0.125 vs 0.018), so the head mainly reduced
    the level error;
  - the correction is bounded (±10%) and edge-tapered, which favours smooth outputs.

### #8 ray_lora (gate RL0, synthetic, 7 scenes)

- **What clearly worked: the scale.** In a joint pass the released DA3 places the zoomed view at the wrong depth
  scale. The zoom-view error is 0.94 (log-depth L1) vs 0.10 when read from the wide pass. DA3's own camera encoder,
  given the true FOV and poses, halves it (0.45; check C0, no training). The adapter with known rays removes it
  (0.093, slightly better than the wide pass). The wide views also improved (RL0e).
- **The first pixel effect:** the real-pixel adapter beats the virtual control by 1.0% (CI 0.4-1.8%). This is the
  first real-vs-virtual difference whose CI excludes 1 in the whole zoom line (#4-#8).
- **Why it stopped:**
  - the detail gain over the released model is not established: 0.969, CI up to 1.008, and the bar was 0.95;
  - only 7 validation scenes, so the interval is wide;
  - part of the 3% point gain is likely fine-tuning on the synthetic domain: the virtual adapter gets most of it too,
    and the wide views improve in both arms;
  - descriptively, each adapter loses its scale gain on the other arm's inputs, so it also keys on image
    appearance, not only on the rays.
- **Note:** the first gate run was invalid. Training crashed at step 0 (gradient checkpointing recomputed a block
  without the ray embedding), but the crash was recorded as "done" and the untrained adapters were scored. Both bugs
  were fixed, with tests, and the gate was rerun from scratch with the unchanged frozen config.

### #9 zoom_tto (gate T0, n = 41 scenes)

- **What happened:** the per-scene fit nearly **doubles** the fine-structure error where it acts (ETH3D 0.00061 ->
  0.00134, HiRoom 0.00208 -> 0.00369), and depth accuracy gets slightly worse (+0.0034, inside the margin).
- **Likely reasons** (not separately tested):
  - the zoomed photo is matched against the other photos at 1008 px, which are coarser than the detail it should
    recover, so the matching cost is noisy;
  - census and early DINOv2 features are unreliable on textureless surfaces such as HiRoom's walls;
  - the correction may move depth by up to ±10% on a quarter-resolution grid, and the smoothness term did not stop
    the resulting high-frequency bumps, which the detail metric penalises directly.
- **Pixel effect again:** real is 1.3% better than virtual (CI excludes 1). The extra pixels carry a small signal,
  but this method turns it into more error, not less.

## 5. What we learned

1. **The scale problem is solvable; the detail problem is not, with these tools.** The robust positive finding of the
   zoom line is about scale. With known intrinsics, a zoomed view can share the wide views' scale: #4's P1 on the
   benchmark (+16 AUC@30) and #8's adapter on synthetic data (error 0.94 -> 0.09). DA3's own camera input does about
   half of it.
2. **The frozen DA3 gets no detail from real zoomed pixels** in any training-free form tried (#4 v3, #5, #6). Its gains
   come from extra tokens or views, as the virtual control shows each time.
3. **The extra pixels do carry a small signal (~1%),** visible only in the geometry-aware attempts (#8, #9). That is
   far below the 5% bar, and neither method turns it into a net improvement.
4. **The virtual-zoom control was decisive.** Without it, #6 (−3%) and #8 (−3%) would have looked like small wins.
5. **Limits of these conclusions:**
   - DA3-Small only;
   - synthetic training data with only ~2× real detail (#7, #8);
   - 7 validation scenes for #7 / #8;
   - #8 never reached the benchmark.

   A null result here means "not with this model, these data and this budget", not "impossible".

## 6. What can and cannot be claimed

Can be claimed:
- Known intrinsics + a LoRA with a ray embedding fix the joint-pass scale of zoomed views on synthetic data [official + LoRA].
- Real zoomed pixels give a small (~1%) detail advantage over a virtual zoom in #8 and #9.
- A seam-free (Poisson) transfer removes #5's border loss [official].

Cannot be claimed:
- That any attempt improves DA3's depth detail.
- That #8 works on real photos or on the benchmark.
- That the detail gains seen against the released model come from the zoomed pixels.

## 7. Records

| # | Gate records | Full output |
|---|---|---|
| 6 | `experiments/results/poisson_zoom/` | `reports/figures/poisson_zoom/p0_da3-small/` |
| 7 | `experiments/results/zoom_residual/` | `reports/figures/zoom_residual/r0_da3-small/` (incl. both `head.pt`) |
| 8 | `experiments/results/ray_lora/` (incl. `c0.json`) | `reports/figures/ray_lora/rl0_da3-small/` (incl. both `adapter.pt`) |
| 9 | `experiments/results/zoom_tto/` | `reports/figures/zoom_tto/t0_da3-small/` |

Frozen configs (SHA-256 prefix):
- #6 `poisson_zoom_analysis.yaml` 71caf8474836
- #7 `zoom_residual_analysis.yaml` 6cf4ed4e8a35
- #8 `ray_lora_analysis.yaml` 6fbe003e0afa
- #9 `zoom_tto_analysis.yaml` 7060a515a7c5

Notebooks: 15-18.
