# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Project context

This is a research project (Advanced Computer Vision lab) on **Depth Anything 3 (DA3)**.

Goals:
1. **Reproduce** the paper [papers/DA3_Paper.pdf](papers/DA3_Paper.pdf): *Depth Anything 3: Recovering the Visual Space from Any Views* (Lin, Chen, Liew, Chen et al., ByteDance Seed, arXiv:2511.10647, Nov 2025). Project page: depth-anything-3.github.io.
2. **Find points of enhancement** and try to obtain a better model (or at least a well-documented attempt), with each change measured against the reproduced baseline.

When in doubt about a method detail, check the paper first (section references below) rather than guessing.

## Paper summary (what we are reproducing)

DA3 predicts spatially consistent geometry from an arbitrary number of images, with or without known camera poses. Two core claims:
- A **single plain transformer** (vanilla DINOv2 ViT) is enough as backbone, no architectural specialization.
- A **depth + ray** prediction target is a minimal, sufficient target set; no complex multi-task learning needed.

### Formulation (Sec. 3.1)
- Input: N_v images `I_i ∈ R^{H×W×3}`. N_v = 1 → monocular; N_v > 1 → multi-view / video.
- Outputs per view: depth map `D ∈ R^{H×W}` and ray map `M ∈ R^{H×W×6}` (ray origin `t ∈ R^3` + **unnormalized** direction `d = R K^{-1} p`).
- 3D point: `P = t + D(u,v) · d`.
- Camera recovery from the ray map: center = mean of ray origins (Eq. 1); `R` and `K` via homography `H = KR` solved with DLT (Eq. 2), then RQ decomposition.
- A lightweight **camera head D_C** on the camera tokens predicts FOV `f ∈ R^2`, quaternion `q ∈ R^4`, translation `t ∈ R^3` (cheap alternative to ray-map pose recovery at inference).

### Architecture (Sec. 3.2, Fig. 2–3)
- ViT with L blocks split into `L_s` (within-view self-attention only) and `L_g` (alternating cross-view / within-view attention via token reordering). Ratio `L_s : L_g = 2 : 1` (ablation in Tab. 7). With one image it reduces to monocular depth at no extra cost.
- **Camera condition injection**: each view gets a camera token `c_i`; from an MLP encoder `E_c(f_i, q_i, t_i)` if poses are known, else a shared learnable token. Tokens participate in all attention.
- **Dual-DPT head**: shared reassemble modules, two separate fusion stacks + output layers (depth branch and ray branch). Ray map is predicted at H/2 × W/2.

### Training (Sec. 3.3–3.4)
- Loss: `L = L_D(D̂, D) + L_M(R̂, M) + L_P(D̂ ⊙ d + t, P) + β L_C(ĉ, v) + α L_grad(D̂, D)`, α = β = 1, all ℓ1.
  - `L_D` is confidence-weighted: `(1/Z_Ω) Σ m_p (D_c,p |D̂_p − D_p| − λ_c log D_c,p)`.
  - `L_grad`: ℓ1 on horizontal/vertical finite-difference depth gradients (Eq. 3).
  - All GT normalized by a common scale = mean ℓ2 norm of valid reprojected points.
- 128×H100, 200k steps, 8k warm-up, peak LR 2e-4. Base res 504×504 (plus 504×378, 504×336, 504×280, 336×504, 896×504, 756×504, 672×504). Views sampled uniformly in [2, 18] at 504². Dynamic batch to keep token count constant.
- Supervision switches from GT depth to **teacher pseudo-labels at 120k steps**. Pose conditioning activated with p = 0.2.
- Training datasets: Tab. 1 (AriaDigitalTwin, AriaSyntheticENV, ARKitScenes, BlendedMVS, Co3Dv2, DL3DV, HyperSim, MapFree, MegaDepth, MegaSynth, MvsSynth, Objaverse, OmniObject, OmniWorld, PointOdyssey, ReplicaVMAP, ScanNet++ (scene-disjoint from test), ScenenetRGBD, TartanAir, Trellis, vKitti2, WildRGBD). All public/academic.

### Teacher–student learning (Sec. 4)
- **Teacher**: monocular relative-depth model (DINOv2 + DPT) trained **only on synthetic data** (large corpus listed in Sec. 4.1). Predicts scale-shift-invariant **exponential depth** (not disparity as in DA2). Also predicts sky mask and object mask.
  - Loss `L_T = α L_grad + L_gl + L_N + L_sky + L_obj`, α = 0.5; `L_gl` = ROE-aligned global-local loss; `L_N` = distance-weighted surface-normal loss (Eq. 4–6).
- **Teaching DA3** (Sec. 4.2): teacher relative depth aligned to sparse/noisy real GT via RANSAC least-squares scale/shift (Eq. 8).
- **Monocular student** (Sec. 4.3) and **metric model** (Sec. 4.4, canonical focal f^c = 300, 14 datasets, 160k iters, bs 64).

### Feed-forward 3DGS (Sec. 5)
- GS-DPT head predicting per-pixel Gaussians (opacity, rotation, scale, color/SH) + depth offset; DA3 backbone frozen. Trained on DL3DV (10,015 scenes), photometric (MSE + LPIPS) + depth loss. Pose-conditioned and pose-adaptive variants.

### Benchmark (Sec. 6)
- Pose-geometry datasets: HiRoom (synthetic, 30 scenes), ETH3D (11), DTU (22), 7Scenes (7), ScanNet++ (20). Up to 100 images/scene (fixed seed).
- **Pose metrics**: AUC over min(RRA, RTA), reported at thresholds 3 and 30.
- **Reconstruction**: align predicted poses to GT with evo + RANSAC, TSDF-fuse predicted depth, then Chamfer distance and F1 (thresholds: HiRoom/7Scenes/ScanNet++ 0.05 m, ETH3D 0.25 m; per-dataset TSDF voxel sizes in Sec. 6.3).
- **NVS**: DL3DV (140 scenes), Tanks and Temples (6), MegaDepth (19); PSNR / SSIM / LPIPS; 12 context views via farthest-point sampling, every 8th frame as target.
- Headline claims: vs. VGGT, +35.7% pose accuracy and +23.6% geometric accuracy; beats DA2 on monocular depth. Baselines to compare: VGGT, Pi3, DA2.

## Reproduction notes

- Full-scale training (128 H100s) is out of reach: plan for **reduced-scale reproduction** (smaller ViT, fewer datasets/steps, lower resolution) and/or evaluating released checkpoints on the benchmark. Always state which setting a result comes from.
- Keep evaluation protocol identical to Sec. 6 so numbers are comparable to the paper's tables.
- Record every experiment (config, seed, commit hash, metrics) so baseline vs. enhancement comparisons are reproducible.

## Enhancement directions (candidates, not commitments)

Ideas to explore; each needs an ablation against the reproduced baseline:
- Cross-view attention layout (ratio / placement of `L_g` layers, efficient attention for many views).
- Ray-map vs. camera-head pose recovery; robustness of the DLT step; ray map resolution.
- Loss design (confidence weighting, normal/gradient terms in the student, multi-view consistency losses).
- Teacher-label alignment (RANSAC thresholds, per-region alignment) and the 120k-step switch schedule.
- Dynamic scenes, which the paper lists as future work (Sec. 8).

Selected on 2026-11-19 by a multi-agent study (frozen DA3; strict novelty rule: anything already published is discarded):
see [docs/da3_enhancement_report.md](docs/da3_enhancement_report.md) §4–5.
Update 2026-11-26: #1-#3 failed their gates (their measured findings are kept); the current enhancement is #4,
lens-consistent DA3 (P1), derived from #2's finding that the depth scale follows the patch footprint:
[docs/LENS.md](docs/LENS.md). Rule from now on: start from a measured weakness, gate it cheaply, be a no-op elsewhere.
Result 2026-11-27 (DA3-Small): the problem is real (zoomed views at depth scale ≈ zoom^0.92; pose AUC@30 79.8 -> 48.9).
P1 with the true zoom gives +16 AUC@30, but DA3 cannot estimate the zoom itself (L4 FAIL), so the pre-registered deployable
arm is negligible. The monocular "zoom = moving closer" effect is published (arXiv 2611.17903, cite it). Next step under
discussion: zoomed photos as detail (LENS.md §13). Plan v2 run 2026-11-27 (`configs/lens_analysis_v2.yaml`, LENS.md §12):
true-zoom P1 beats released at every zoom (V1 PASS ×3); padded vs unpadded P1 undecided (V2 INCONCLUSIVE, trades rotation
for translation); H_ang fails at 3× on a few scenes; D1 nested detail (`nest_oracle`) PASS at 2×, decision n.a. (no 3×-eligible
scene). Token-matched D1 control run 2026-11-30 (arm `nestlow_oracle`, `configs/lens_analysis_v3.yaml`, notebook 10 part 3c,
DA3-Small, HiRoom 2×): C1 INCONCLUSIVE, descriptively a tight null: D1's gain is token count, the real extra pixels
explain −0.4% [−1.4%, +0.4%] of it (the DPT head reads only tokens: depth detail follows patches per object, like F1).
Photo demo arm `detail` (P1 + D1, `lens_demo.py`, EXIF check `--plan-only`).
Photo demo 2026-11-29 (fountain, 46 iPhone photos 0.5x/1x/2x, DA3-Base, COLMAP 46/46): P1 AUC@30 44.3 -> 55.3, camera error
-37%, gain from the 0.5x / 1x photos. Same photos with Small / Base / Large: P1 helps Base, mixed for Large, hurts Small;
`lens_up` dropped; D1 no gain on real photos. Blender: released Large looks better than detail (P1's head focal for 0.5x / 2x
is wrong) -> `lens_k` / `detail_k` (EXIF focal lengths): K1 PASS (fix works), K2 FAIL for Small and Large (Base's pass = artifact:
photo IMG_4871 misplaced and skipped by the metric; Blender shows a ghost basin) -> #4 CLOSED on real photos 2026-11-30
(P1 = benchmark fix; no visibly better real-photo reconstruction with any model). Correction: COLMAP's 2x focal is ~30% too long
(feature matching confirms EXIF), so real 2x is perceived ~2.1x / 2.4x / 2.5x (not under-read; synthetic 2x: 1.08x). LENS.md
§10 / §12. Next: enhancement #5 "ZoomNest" (training-free, plan drafted 2026-11-30: [docs/ZOOMNEST.md](docs/ZOOMNEST.md)):
where the photographer zoomed, a second DA3 pass at one shared angular resolution (virtual zoom cameras from the full-resolution
photos) nested into the released pass as one block; +zoom protocol on the paper's ETH3D / DTU / HiRoom; DA3-Small first, then
Base; config `configs/zoomnest_analysis.yaml` FROZEN 2026-11-30 (SHA-256 e6506c9aacd6); real photos = Fountain_Zoom with
held-out 2x photos IMG_4877 / IMG_4883 (+ their same-spot 0.5x partners). Session 1 2026-11-30: Z0 PASS; fixes before any
gate run (margin bug, protocol v2 for ETH3D's sparse GT, DTU regions from STL; ZOOMNEST.md §14); session 2 first attempt: Z0 v2 PASS (Small + Base), v2 plans; stopped in level-2 rendering on ETH3D (tile outside its photo; fix 6 + smoke run, part 1b); second attempt cancelled by Kaggle at 12 h (DTU local CD: unbounded KD-tree search, hours per scene; fix 7; notebook now stops itself at 11 h and resumes); third attempt 2026-12-01 stopped at the budget inside the DTU smoke (region metric still 1-3 h per scene: fix 8, sampled ICP / means; smoke off; failed arms skipped); smoke scenes (HiRoom, DTU scan1): level-2 arms worse than released, also with GT cameras; fourth attempt 2026-12-02: Z1's HiRoom half done (`zoomnest_gtcam` / `released` 1.15 [1.07, 1.24], worse in 28 / 30 scenes; the loss sits in frames whose depth level 2 replaced: block +41%, per-view +20%), ETH3D `released` reconstruction scoring killed for RAM twice (exit -9, also with 1 worker alone: fix 9, then fix 10 = ETH3D pose only; notebook cells now checked against the repo, `NB_VERSION`); post-hoc diagnostic added (part 4c, `views --diag`, `diagnose`). Sixth attempt 2026-12-03 (partner's account):
**Z1 FAIL 1.181 [1.107, 1.272] (DA3-Small, n = 41) -> #5 CLOSED** (pre-registered stop; Z2-Z5, Base, demo not run).
Diagnostic: the level-2 pass has no extra detail on its own pixels (1.005 [0.958, 1.063], real pixels); the loss is the
transfer (60% at the level-2 / level-1 borders, 27% inside, 13% seams); DA3 reads the level-2 focal at 0.78x; exact
cameras do not rescue it. With #4: "detail follows tokens" holds only against a token-starved (padded) view
(ZOOMNEST.md §14). Records `experiments/results/zoomnest/`, reports `reports/figures/zoomnest/z1_da3-small/`.
Next: reports/enhancement_5_zoomnest.md + slides. Then demos 3a / 3b (implemented 2026-12-03, not run; NOT enhancements,
all methods published): is the zoom detail usable *outside* DA3 with DA3 as the start? 3a = gsplat 3DGS from DA3-Large
with / without the 2x photos vs a COLMAP start (notebook 12_zoom_gs); 3b = COLMAP PatchMatch MVS with / without the 2x
photos vs DA3's cloud, GT-free warp test (13_zoom_mvs); same Fountain_Zoom hold-out; decision rules stated before the
runs: [docs/ZOOM_DETAIL.md](docs/ZOOM_DETAIL.md) §5. 3a run 2026-12-04: no clear gain (mixed signs); DA3 start −2.45 dB
vs COLMAP start (floaters: DA3-Large cameras ~1° / 12-18 px off, the zoomed photos make them worse -> comparison
confounded); records `reports/figures/zoom_detail/3a_gs/`, ZOOM_DETAIL.md §8. Exploratory 3a arms (§5b, rules stated
before running): §5b `gs_colmap_nozoom`, `gs_da3_po` / `gs_da3_nozoom_po` (strong per-photo camera correction); §5c
`gs_colmap_1x` / `gs_colmap_1x2x` / `gs_colmap_1xv2x` (no 0.5x photos; real 2x vs virtual 2x rendered from the same-spot
0.5x originals); run 2026-12-04 (NB_VERSION 2026-12-04c, commit fde5604): E1 / E3 / E4 / E5 no clear gain, E2 COLMAP
start better (−2.94 dB, strong camera correction does not rescue DA3); virtual 2x = real 2x; fine detail missing in every
arm (limit = the 3DGS reconstruction, not the photos) -> **3a closed on this photo set** (ZOOM_DETAIL.md §8). Photo
check: no Fountain_Zoom photo removed (none defective; all results use the 46). 3b second run 2026-12-04: all 4 clouds,
but the warp test is invalid (`warp.splat` draws MVS points as 1 px, DA3 as 3 x 3 -> common 7 x 7 windows 0-1917 px
per pair; §5 rule not evaluable); DA3 vs DA3 no gain, MVS vs MVS not measured (records
`reports/figures/zoom_detail/3b_mvs/run2_invalid/`). Renderer fixed after that run (labelled so): squares >= the
4th-neighbour spacing, checks fill >= 0.8 / >= 1000 common window px stated before the rerun. Third run (scoring only,
commit 0cb3599): checks pass; **MVS no gain** (2 / 8); **DA3's cloud "gain" by the §5 rule** (6 / 8 = threshold, −0.006
vs a 0.08 gap to MVS; likely more depth maps / tokens, no virtual control) -> **3a / 3b done** (ZOOM_DETAIL.md §8).
Next: reports/enhancement_5_zoomnest.md + slides (with 3a / 3b as a short demo section). Planned 2026-12-05: demo 3c
(a new capture: far 1x photos + 2x / 5x photos of 4 details from several spots + close-range reference photos;
3DGS / MVS / DA3 with / without the zoomed photos and with virtual "enlarged far photo" views; held-out zoomed photos +
geometry vs the reference; capture checklist, hold-out rule, gates G1-G4 and checks V1-V5 stated before the capture:
[docs/FAR_ZOOM.md](docs/FAR_ZOOM.md)); code + notebook `14_far_zoom` implemented, photos not taken yet.
2026-12-09: a four-attempt roadmap from the user (#6 poisson_zoom, #7 zoom_residual, #8 ray_lora, #9 zoom_tto; strictly
in order, each with a virtual-zoom control). **#6 poisson_zoom** ([docs/POISSON_ZOOM.md](docs/POISSON_ZOOM.md)): #5's
levels 1 / 2 unchanged, only the level-2 depth *differences* transferred into the frames by a screened Poisson solve
(level 1 fixed on the boundary). Bounded near zero by #5's own-grid finding (1.005) and published as an operator
(Dai et al., AAAI 2023), so the user chose a cheap gate first: P0 (DA3-Small, ETH3D + HiRoom, `pz_gtcam` vs level 1
and vs the virtual control `pz_gtcam_virtual`; anything but PASS stops #6). Config `configs/poisson_zoom_analysis.yaml`
FROZEN 2026-12-09 (SHA-256 71caf8474836); notebook `15_poisson_zoom`. **P0 run 2026-12-09: not passed -> #6 CLOSED**
(n = 41): Poisson / level 1 0.968 [0.941, 0.995] (INCONCLUSIVE vs 0.95), real / virtual 1.003 [0.998, 1.009] (the small
gain is tokens, not pixels), AbsRel PASS; the seam-free transfer removes #5's loss (replace 1.25 -> 0.97), so #5 failed
in the transfer (POISSON_ZOOM.md §12; records `experiments/results/poisson_zoom/`, `reports/figures/poisson_zoom/p0_da3-small/`).
**#7 zoom_residual** implemented 2026-12-09, not run ([docs/ZOOM_RESIDUAL.md](docs/ZOOM_RESIDUAL.md)): frozen DA3-Small +
a trained 1.28 M-parameter head on the zoom grid (bounded, gated, edge-tapered log-depth residual, zero-init = released
bit-identically), trained on synthetic TartanAir + vKitti2 wide / zoom groups; virtual-zoom control = the same head
trained on zoom views rendered from the wide image. Gate R0 (synthetic held-out scenes, real vs virtual vs wide) before
any benchmark; config `configs/zoom_residual_analysis.yaml` FROZEN 2026-12-10 (SHA-256 6cf4ed4e8a35, after a smoke test: 0.55 s/step); notebook `16_zoom_residual`.
**R0 run 2026-12-10: FAIL -> #7 CLOSED** (7 val scenes): real / wide grad 1.036 [1.030, 1.044] (the heads learn a
smooth level fix, l1 −0.005, and worsen detail), real / virtual 1.002 (no pixel effect); ZOOM_RESIDUAL.md §12.
**#8 ray_lora** and **#9 zoom_tto** implemented 2026-12-09, not run (2026-12-10, user's choice: gates R0 / RL0 / T0 run in parallel on separate Kaggle accounts,
read independently; logged in each doc's §11). #8 ([docs/RAY_LORA.md](docs/RAY_LORA.md)): released DA3-Small + a switchable LoRA (rank 16, L_g blocks + DPT
1x1 convs) + a zero-init ray-angle embedding from known intrinsics at the first L_g block (untrained = released
bit-identically), trained on #7's synthetic groups at one image size; zero-training check C0 (DA3's own E_c, posed);
gate RL0 (real vs virtual vs wide, + zoom-view scale and wide views non-inferior); `configs/ray_lora_analysis.yaml` FROZEN 2026-12-10 (SHA-256 6fbe003e0afa; RL0 run before #7's R0 is decided, by the user's choice, logged in RAY_LORA.md §11);
notebook `17_ray_lora`. #9 ([docs/ZOOM_TTO.md](docs/ZOOM_TTO.md)): training-free, per zoomed photo a bounded,
edge-tapered (exactly 0 on the border) log-depth residual on its source frame fitted to the scene's other photos
(census + early DINOv2 features, GT cameras in the gate arms); virtual control = the zoom view rendered from the frame;
gate T0 on #5's +zoom ETH3D + HiRoom; `configs/zoom_tto_analysis.yaml` FROZEN 2026-12-10 (SHA-256 7060a515a7c5); notebook `18_zoom_tto`.
**RL0 run 2026-12-10 (second run; the first was invalid: checkpoint crash, fixed): INCONCLUSIVE -> #8 stopped**
(pre-registered rule; 7 val scenes): real / wide grad 0.969 [0.915, 1.008]; real / virtual 0.990 [0.982, 0.996] PASS
(first real-vs-virtual effect with a CI excluding 1, ~1%); the known-ray adapter fixes the joint-pass zoom scale
(zoom-view l1 0.94 released joint, 0.45 with E_c (C0), 0.093 adapter); RAY_LORA.md §12. **T0 run 2026-12-10: FAIL ->
#9 CLOSED** (n = 41): the photometric residual nearly doubles the fine-structure error (1.81 [1.59, 2.11]); real /
virtual 0.987 PASS; ZOOM_TTO.md §10. Roadmap #6-#9 done: no attempt beats the released depth's fine structure by the
pre-registered 5%; the extra zoomed pixels show a small (~1%) signal only in the geometry-aware #8 / #9.
Records `experiments/results/{zoom_residual,ray_lora,zoom_tto}/`, `reports/figures/{zoom_residual,ray_lora,zoom_tto}/`.

## Repository layout

- [papers/](papers/): reference papers (DA3_Paper.pdf, DINOv2).
- [docs/PLAN.md](docs/PLAN.md): reproduction plan, official-release findings, and the paper-vs-official-code details we follow.
- [docs/BASELINE_RUNBOOK.md](docs/BASELINE_RUNBOOK.md): step-by-step Kaggle procedure for the baseline (pass criteria, what not to do).
- [docs/KAGGLE_EXAMPLES.md](docs/KAGGLE_EXAMPLES.md): examples and personal photos on Kaggle (multi-view, per-image depth + ray maps, Blender).
- [docs/DYNAMIC_SCENES.md](docs/DYNAMIC_SCENES.md): planned enhancement "motion-robust DA3" for dynamic scenes, with the prior-work check (Dyna3, VGGT4D, ...), what is still open, evaluation protocol and honest-claims list.
- [docs/da3_enhancement_report.md](docs/da3_enhancement_report.md): multi-agent enhancement study on a frozen DA3 (35 ideas, clusters and impact, novelty check with references; top 3 = Self-Audit, Foveated DA3, pose-conditioned self-distillation; interactions and implementation order).
- [docs/ENHANCEMENTS_RUNBOOK.md](docs/ENHANCEMENTS_RUNBOOK.md): how to run the enhancement notebooks (05_self_audit, 06_foveated, 09_compare_all), save the result records, and the record contract every enhancement follows.
- [docs/FOVEATED_ANALYSIS_PLAN.md](docs/FOVEATED_ANALYSIS_PLAN.md): pre-registered statistical analysis plan of enhancement #2 (constants in `configs/foveated_analysis.yaml`; do not edit after results; deviations are logged there).
- [docs/LORA.md](docs/LORA.md): LoRA platform / enhancement #3 (E3): repository status, expected results, alternatives, how the LoRA works inside DA3, Phase 5 (same photos incl. the fountain set, Blender side by side), open decisions.
- [docs/LORA_ANALYSIS_PLAN.md](docs/LORA_ANALYSIS_PLAN.md): pre-registered statistics of the LoRA vs the released DA3 (constants in `configs/lora_analysis.yaml`; do not edit after results).
- [docs/LENS.md](docs/LENS.md): enhancement #4 (P1), lens-consistent DA3, chosen 2026-11-26 after #1-#3 failed their gates: how we got here (failures -> measured findings), the problem (depth scale follows the patch footprint, so mixed-lens photo sets break), hypothesis H_ang vs H_grid, method (equal angular resolution in one pass, native aspect), mixed-lens Sec. 6 protocol, pre-registered gates L0-L4 (`configs/lens_analysis.yaml`; do not edit after results), novelty check, Trento photo demo recipe.
- [docs/ZOOMNEST.md](docs/ZOOMNEST.md): enhancement #5 (ZoomNest), drafted 2026-11-30 after #4's v3 (depth detail follows tokens, not pixels): measured starting point, hypotheses H_tok / H_eq / H_int, method (zoom recognition, ROI from the zoomed frustum, level-2 virtual zoom views at one angular resolution, block nesting, footprint fusion), arms, +zoom protocol on ETH3D / DTU / HiRoom with the paper's Tab. 2 / 3 numbers, gates Z0-Z5 (`configs/zoomnest_analysis.yaml`, frozen 2026-11-30; do not edit after results), real-photo recipe with 2x / 5x and criteria R1-R4, novelty check, risks, timeline, code map.
- [docs/ZOOM_DETAIL.md](docs/ZOOM_DETAIL.md): demos 3a / 3b after #5 (not enhancements): Gaussian Splatting started from DA3 and COLMAP multi-view stereo, each with / without the zoomed photos, on Fountain_Zoom with the fixed hold-out; arms, metrics (held-out 2x novel views; GT-free warp test), decision rules stated before the runs, what can be claimed, how to run 12 / 13.
- [docs/POISSON_ZOOM.md](docs/POISSON_ZOOM.md): enhancement #6 (poisson_zoom), 2026-12-09: measured starting point (#5's border / seam / own-grid split), hypotheses H_border vs H_bound, method (fine grid, exact-camera level-2 read, guidance rules, screened Poisson with D_wide fixed outside Omega), arms incl. the virtual-zoom control, gate P0 (a-d, stop rule), P1 outline, novelty check (Dai et al. AAAI 2023), risks, Kaggle smoke-test recipe, deviations log.
- [docs/ZOOM_RESIDUAL.md](docs/ZOOM_RESIDUAL.md): enhancement #7 (zoom_residual), 2026-12-09: why (#4 / #5: the frozen net never uses extra pixels), hypotheses H_read / H_tok / H_none, method (frozen wide pass + zoom features, exact zoom -> wide map from known intrinsics, residual head), training (synthetic groups, loss, Kaggle runtime), gate R0 (real vs virtual control vs wide), R1 outline, novelty, risks (synthetic real detail only ~2x), code map, freeze log.
- [docs/RAY_LORA.md](docs/RAY_LORA.md): enhancement #8 (ray_lora), 2026-12-09: why (#4: zoom views at the wrong scale, DA3 cannot read the zoom), hypotheses H_ray / H_scale / H_tok, method (ray embedding, LoRA on L_g + DPT convs, one image size), training, metrics (grad / l1 / wide_l1), C0 + gate RL0, RL1 outline, novelty (UniDepth camera module), risks, code map, freeze log.
- [docs/ZOOM_TTO.md](docs/ZOOM_TTO.md): enhancement #9 (zoom_tto), 2026-12-09: why (no network reads the pixels), hypotheses, method (exact zoom -> frame geometry, neighbours, coarse tapered residual, census + feature cost, optional pose refinement), virtual control, metrics, gate T0, novelty (CVD / RCVD), risks, code map, freeze log.
- [docs/FAR_ZOOM.md](docs/FAR_ZOOM.md): demo 3c (not an enhancement): a new capture with far photos, zoomed photos of details (ladder spots 1x / 2x / 5x) and close-range reference photos; questions, capture checklist, folder layout and roles, hold-out rule, arms (incl. virtual zoom controls), metrics (3DGS on held-out zoomed photos; F-score vs the reference per detail), checks V1-V5 and gates G1-G4 stated before the capture, expectations, claims, code map.
- [docs/KAGGLE_CLI.md](docs/KAGGLE_CLI.md): connecting this PC to Kaggle (CLI login) and `scripts/kaggle_run.py` (push one notebook with GPU T4 x2 + Internet; after 10 s, if not running: cancel and push again until it runs).
- [TODO.md](TODO.md): running task list for the phases.
- `src/da3/`: our implementation (installable with `pip install -e .`).
  - `backbone/`: DINOv2 ViT with within-view / cross-view token reordering, RoPE, QK-norm, camera tokens.
  - `heads/`: Dual-DPT (depth + conf, ray + conf).
  - `camera/`: camera encoder E_c, camera head D_C, pose encoding (t, quaternion, FOV).
  - `geometry/`: ray maps, P = t + D·d, Eq. 1 / Eq. 2 (DLT + RQ) pose recovery, unprojection.
  - `losses/`: L_D (confidence), L_M, L_P, L_C, L_grad, GT normalization.
  - `data/`: multi-view datasets (configurable root), view sampling, dynamic token-budget batching.
  - `eval/`: pose AUC, RANSAC pose alignment, TSDF fusion, Chamfer / F1, benchmark loaders.
  - `export/`: PLY, transforms.json (NeRF/COLMAP style), GLB.
  - `compare/`: standard result record (`experiments/results/<enhancement>/<tag>.json`, schema `da3-result/1`), comparison tables (differences to the original DA3, only within one protocol: same weights, datasets, scenes, frame sampling) and plots.
  - `enhancements/`: one sub-package per enhancement of the frozen DA3; `self_audit/` = enhancement #1 (signals, audit model, pose-source choice/fusion, triple-collocation calibration, dump hook for the benchmark adapter); `foveated/` = enhancement #2 (mixed per-view resolution routing, bit-identical to DA3 at equal resolution, attention-mass balancing, focus selection / token budgets, harness adapter, virtual zoom cameras); `lens/` = enhancement #4 (exact crop / zoom / resize affine geometry, angular-resolution plan, `LensAPI` harness adapter with the mixed-lens protocol and 5 arms, per-view metrics, GT-free reprojection consistency; every arm bit-identical to the released adapter when no view is zoomed).
  - `enhancements/zoomnest/` = enhancement #5 (ZoomNest, docs/ZOOMNEST.md): ROI from the zoomed frustum (`roi.py`), level-2 virtual zoom views at one angular resolution with tiling (`views.py`), block Sim(3) / per-view nesting (`nest.py`), frame-depth replacement and footprint-fused point cloud (`fusion.py`), +zoom protocol (exact virtual telephotos from the frozen plan, evaluation footprints; `protocol.py`), `ZoomNestAPI` harness adapter with 10 arms (bit-identical to the released adapter with no zoomed photo); `metrics.py` (fine structure at GT resolution, DTU local Chamfer with ICP); `scripts/zoomnest_eval.py` (inspect / protocol / parity / views / analyse), `scripts/eval_bench.py --zoomnest SPEC`.
  - `enhancements/poisson_zoom/` = enhancement #6 (docs/POISSON_ZOOM.md): `solver.py` (screened Poisson on a pixel grid, Dirichlet outside Omega), `fuse.py` (fine grid over a frame's ROI pixels, level-2 depth along the frame's rays, guidance with occlusion / seam fallback, residual on level 1), `adapter.py` (`PoissonZoomAPI(ZoomNestAPI)`, virtual-zoom control via the hook `ZoomNestAPI.level2_photos`, export level1 | poisson), `spec.py` (arms pz_gtcam / pz_gtcam_virtual / pz / pz_virtual); `scripts/poisson_zoom_eval.py` (parity / views / analyse), `scripts/eval_bench.py --poisson-zoom SPEC`.
  - `enhancements/zoom_residual/` = enhancement #7 (docs/ZOOM_RESIDUAL.md): `frozen.py` (released forward keeping patch features), `head.py` (U-Net residual head, taper), `model.py` (`ZoomResidual`, zoom -> wide warp, `apply_delta`), `loss.py`, `trainer.py` (train / evaluate), `spec.py` (arms zr / zr_virtual / zr_gtcam / zr_gtcam_virtual), `adapter.py` (`ZoomResidualAPI(ZoomNestAPI)`, level 1 only); `scripts/zoom_residual_train.py`, `scripts/zoom_residual_eval.py` (val / parity / analyse), `scripts/eval_bench.py --zoom-residual SPEC`.
  - `enhancements/ray_lora/` = enhancement #8 (docs/RAY_LORA.md): `layers.py` (`RayEmbed`, `LoRAConv1x1`), `attach.py` (`RayLoraConfig`, `attach`, `set_rays`, `released`, adapter files `da3-ray-lora/1`), `group.py` (group tensors, forward, scale-shared terms, loss, `evaluate` over ARMS), `trainer.py`, `spec.py` (rl / rl_virtual / rl_gtcam / rl_gtcam_virtual), `adapter.py` (`RayLoraAPI(ZoomNestAPI)`); `scripts/ray_lora_train.py`, `scripts/ray_lora_eval.py` (c0 / parity / val / analyse), `scripts/eval_bench.py --ray-lora SPEC`.
  - `enhancements/zoom_tto/` = enhancement #9 (docs/ZOOM_TTO.md): `tto.py` (`TTOConfig`, census, projection, `optimize`), `features.py` (early DINOv2 features), `spec.py` (zt / zt_virtual / zt_gtcam / zt_gtcam_virtual), `adapter.py` (`ZoomTTOAPI(ZoomNestAPI)`); `scripts/zoom_views_eval.py` (views `--prefix zt|zr` / analyse with a config's `gate:` block; also #7's R1), `scripts/eval_bench.py --zoom-tto SPEC`.
  - `zoomtrain/` = shared pieces of the trained zoom enhancements (#7, #8): `pairs.py` (synthetic wide + zoom groups from canonical scenes, exact geometry, virtual-zoom control, scene split, seeded sampler, `zoom_like_wide`), `runtime.py` (DDP or single process, wall-clock checkpoints, clean stop, resume), `gates.py` (scene-cluster bootstrap, gate decisions, order gates, markdown; #7 R1, #8, #9).
  - `zoomdetail/` = demos 3a / 3b (docs/ZOOM_DETAIL.md; not an enhancement): `photos` (working copies, EXIF intrinsics, hold-out, subsets), `geom` (Sim(3), camera paths, SE(3) deltas), `da3pass` (DA3 cameras + point cloud), `colmap_io` (pycolmap SfM with fixed EXIF intrinsics, dense MVS), `gs` (gsplat training, test-camera refinement, 3DGS PLY), `imagemetrics` (PSNR / SSIM / LPIPS), `warp` (splatting, GT-free warp test); CLI `scripts/zoom_detail.py` (prepare / sfm / dense / da3 / gs-train / gs-eval / gs-report / gs-video / mvs-eval). Demo 3c (docs/FAR_ZOOM.md) in the same package: the far + zoom layout (`photos`: roles from far/ zoom/<detail>/ reference/<detail>/, hold-out rule, virtual views `v` / `c`), `refgeom` (detail regions, F-score vs the close-range reference, region ICP, sign tests); CLI `virtual --kind`, `dense --only-subset reference --sources-by-detail`, `fz-report`, `geom-eval`.
  - `lora.py`: switchable LoRA (inserted by name into backbone blocks 4-11, off = bit-identical, merge/unmerge, adapter-only files tied to the base weights' SHA-256); `lora_train.py` (arm targets, gauge / scale alignment, anchor); `lora_stats.py` (pre-registered tests: sign-flip, cluster bootstrap, Holm, non-inferiority).
  - `data/kitti.py` (KITTI raw calib / OXTS poses / LiDAR depth, Eigen-test leakage guard, drive split) and `eval/clip_metrics.py` (clip-scale AbsRel, ATE / RPE).
  - `model.py`: full DA3 network; `config.py`: model/train configs.
- `configs/`: YAML configs (model size, resolution, views, pose conditioning, training).
- `scripts/`: entry points (train, eval, infer, parity, checkpoint conversion, Blender import, Blender turntable video).
- `tests/`: pytest unit tests (`pytest -q`).
- `notebooks/`: thin Kaggle notebooks (00_setup, 01_parity, 02_train, 03_eval, 04_demo_export (+ 04_demo_export_colab: the same demo on Google Colab), 05_self_audit (+ 05_self_audit_colab), 06_foveated, 07_lora (+ 07_lora_colab, Drive checkpoints; enhancement #3, parts A-I: checks, KITTI, go/no-go, training, KITTI test, Sec. 6, fountain comparison, analysis), 09_compare_all, 10_lens (enhancement #4: unit tests + GPU parity, mixed-lens Sec. 6 protocol on 2x T4, secondary protocols, gates, photo demo with COLMAP pseudo-GT), 11_zoomnest (enhancement #5: tests, gate Z0, data, frozen +zoom plans, Z1 (stop on FAIL), Z2-Z4, Z5; photo demo next), 12_zoom_gs / 13_zoom_mvs (demos 3a / 3b, docs/ZOOM_DETAIL.md; run in parallel), 14_far_zoom (demo 3c, docs/FAR_ZOOM.md; parts gs / geom, one per account if needed), 15_poisson_zoom (enhancement #6: tests, GPU parity, #5's plans via ZN_FROM, gate P0 runs real + virtual, analyse; SMOKE_TEST toggle), 16_zoom_residual (enhancement #7: tests, data prep, zero-head parity, real / virtual training in parallel on 2x T4, gate R0; SMOKE_TEST toggle), 17_ray_lora (enhancement #8: tests, data or CANON_FROM, untrained-adapter parity, C0, real / virtual training in parallel, gate RL0), 18_zoom_tto (enhancement #9: tests, #5's plans via ZN_FROM, zt_gtcam / zt_gtcam_virtual on 2 GPUs, views, gate T0), 19_photo_recon (no benchmark: one photo folder -> DA3-Small / DA3-Large, released and ZoomNest, infer.py-style folders + zips; `scripts/zoomnest_photos.py`; GIFs on the user's PC with Blender via `scripts/make_gifs.py`, copied into the output)); all logic stays in `src/` and `scripts/`. Lens scripts: `scripts/lens_eval.py` (parity / views / analyse), `scripts/lens_demo.py` (released vs orientation-only vs P1 on one photo set), `scripts/colmap_reference.py` (pycolmap pseudo ground truth); `scripts/eval_bench.py --lens SPEC`. Result records may carry `protocol.input` (e.g. "lens:zoom=2,fraction=0.3"); `da3.compare` only pairs records with the same input.
- `experiments/`: experiment registry (config, seed, commit, metrics per run); `experiments/results/` holds the standard result records (copied from the Kaggle outputs and committed by the user).
- `reports/`: write-ups (baseline.md, enhancement_1_self_audit.md, enhancement_2_foveated.md, enhancement_3_lora.md, enhancement_4_lens.md, enhancements_6_9_zoom_roadmap.md = summary of #6-#9: results, why each failed, claims); `slides_enhancement_4_lens.md` = slide-by-slide guide for presenting #4 (problem, evidence, method, results, what not to claim); `slides_enhancement_5_zoomnest.md` = text, figures and style for #5's Canva slides 18–23 (with the draft's errors listed), figures from `scripts/zoomnest_slide_figures.py` in `reports/figures/zoomnest/slides/`.

Setting tags for every reported number: **[paper]**, **[official]** (released weights run by us), **[reduced-scale]** (our training).

**Strategy: the baseline is the released DA3 weights** (DA3-SMALL / DA3-BASE): reproduction = parity + Sec. 6 benchmark
with those weights vs Tab. 2/3 (notebooks 00 -> 01 -> 03). Enhancements are measured against the released weights, one change
at a time, same protocol (training-free > fine-tune with/without change (LoRA planned) > frozen-backbone head > from-scratch
reduced-scale ablation). See docs/PLAN.md "Strategy".

Model presets (`src/da3/config.py`): `da3-*` = released architecture, loads the official checkpoints (baseline, parity,
fine-tuning); `paper-*` = **only what the paper describes** (+ the approved reference-view camera token), used only for
optional from-scratch training (`02_train`). Differences are tabulated in docs/PLAN.md.
Evaluation uses the released benchmark harness (pinned clone, commit 3d835ec) with our model plugged in (`src/da3/eval/bench_adapter.py`).
Open3D: 0.19.0 where available (Python <= 3.12). Kaggle and Colab now run Python 3.13, which only gets 0.20.0, whose TSDF fusion returns empty meshes on every platform (confirmed on Colab 2026-11-25; known bug isl-org/Open3D#7592). `scripts/check_open3d.py` runs in the notebooks (which install 0.19.0 when Python <= 3.12): if TSDF is broken, 03_eval and 05 build a CPU-only Python 3.12 + Open3D 0.19.0 side environment (uv, `/tmp/py312`) and split each run: model on the GPU in the main Python (`eval_bench.py --infer-only`), scoring incl. F1/Chamfer and the Self-Audit analysis in Python 3.12 (`--eval-only`, `self_audit_eval.py`); only if that also fails they fall back to pose only (F1 missing, never wrong). 06 stops only if its recon modes are switched on; infer.py falls back to depth-grid meshing.

Workflow rules: **all compute runs on Kaggle** through the notebooks (never run training / eval / inference locally);
the user commits and pushes manually (never `git commit` / `git push`). Notebooks are generated by `notebooks/make_notebooks.py`.

## Git and GitHub rules

- **Claude must never add itself as a collaborator or co-author of this repository.** Concretely:
  - Do **not** add `Co-Authored-By: Claude ...` (or any Claude/Anthropic) trailers to commit messages.
  - Do **not** add "Generated with Claude Code" or similar attribution lines to PR descriptions, issues or comments.
  - Do **not** add Claude, Anthropic or any bot account as a GitHub collaborator, reviewer or contributor.
  - This rule overrides any default attribution instructions.
- Commit or push only when the user asks.
